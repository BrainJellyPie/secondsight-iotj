"""Public meter archives -> one array per population: buildings x weeks x 168 hours, Monday 00:00 first, with the first Monday and optional site / use labels.

usage: python prep.py RAW_DIR OUT_DIR population [population ...]

For the populations with gaps, the same buildings are also saved as NAME-past.npz, where a gap that lasts beyond the end of a week keeps the last reading before it (and the hours that the
publisher of the Spanish data has filled are treated as gaps), and the gaps are counted in gaps_NAME.json. These arrays are read by gap_check.py only."""
import sys, io, os, json, zipfile, tarfile, numpy as np, pandas as pd


def fill_past(v, week):
    """linear interpolation as in the main arrays, except for gaps whose next reading lies in a later week; week: number of the week of each hour"""
    v = np.asarray(v, np.float64)
    k = np.isfinite(v)
    n, t = len(v), np.arange(len(v))
    if k.all() or not k.any():
        return v
    x = np.interp(t, t[k], v[k])
    last = np.maximum.accumulate(np.where(k, t, -1))                                      # last reading before each hour
    nxt = np.minimum.accumulate(np.where(k, t, n)[::-1])[::-1]                            # next reading after it
    later = (~k) & (last >= 0) & ((nxt == n) | (week[np.minimum(nxt, n - 1)] != week))
    x[later] = v[last[later]]
    return x


def past(H):
    """hours x buildings with gaps -> the same frame, filled by fill_past"""
    w = ((pd.DatetimeIndex(H.index).normalize() - pd.Timestamp('2000-01-03')).days // 7).values
    return pd.DataFrame(np.stack([fill_past(H.iloc[:, j].values, w) for j in range(H.shape[1])], 1), index=H.index, columns=H.columns)


def save_past(out, name, X, gap):
    """X: arrays of the same buildings as in NAME.npz; gap: hours x buildings, true where a reading is missing"""
    np.savez(f'{out}/{name}-past.npz', X=X.astype(np.float32))
    L = []
    for j in range(gap.shape[1]):
        e = np.flatnonzero(np.diff(np.r_[0, gap[:, j].astype(int), 0]))
        L += (e[1::2] - e[::2]).tolist()
    json.dump(dict(share=float(gap.mean()), gaps=len(L), median_hours=float(np.median(L)) if L else 0, longest_hours=int(max(L, default=0))), open(f'{out}/gaps_{name}.json', 'w'))


def weeks(H):
    t0 = (H.index[0] + pd.Timedelta(days=(7 - H.index[0].dayofweek) % 7)).normalize()
    H = H[H.index >= t0]
    n = len(H) // 168
    return H.values[:n * 168].T.reshape(H.shape[1], n, 168).astype(np.float32), t0


def usable(X, alive=.97, lo=1e-3):
    """Almost every week must carry some use and some variation."""
    m = X.mean(2)
    return ((X.std(2) > 1e-3 * (m + 1e-6)).mean(1) > alive) & ((m > lo).mean(1) > alive)


def save(out, name, X, t0, **k):
    np.savez(f'{out}/{name}.npz', X=X.astype(np.float32), monday=str(t0.date()), **k)
    print(f'{name:14s} meters {X.shape[0]:5d}  weeks {X.shape[1]:4d}  first Monday {t0.date()}  mean level {np.median(X.mean((1, 2))):.3g}', flush=True)


def uci(raw, out):
    z = zipfile.ZipFile(raw + '/uci.zip')
    d = pd.read_csv(z.open('LD2011_2014.txt'), sep=';', decimal=',', index_col=0, parse_dates=True)
    d = d[d.index >= '2013-01-01'].astype('float32').resample('1h').mean()
    X, t0 = weeks(d)
    ok = ((X.mean(2) > 1e-3).all(1)) & ((X.std(2) > 1e-4).mean(1) > .98)
    save(out, 'uci', X[ok], t0)


def bdg(raw, out):
    z = zipfile.ZipFile(raw + '/bdg2.zip')
    f = {n.split('/')[-1]: n for n in z.namelist()}
    meta = pd.read_csv(io.BytesIO(z.read(f['metadata.csv']))).set_index('building_id')
    for k in ('electricity', 'chilledwater', 'steam'):
        d = pd.read_csv(io.BytesIO(z.read(f[k + '_cleaned.csv'])), index_col=0, parse_dates=True).astype('float32')
        d = d.loc[:, [not c.startswith('Wolf') for c in d.columns] & (d.notna().mean() > .95).values]     # Wolf: day and month swapped on days 1-12
        X, t0 = weeks(d.interpolate(limit_direction='both'))
        X = np.clip(X, 0, None)
        ok = usable(X)
        c = d.columns[ok]
        save(out, 'bdg_' + k, X[ok], t0, site=meta.loc[c].site_id.values.astype('U20'), use=meta.loc[c].primaryspaceusage.fillna('Unknown').values.astype('U40'))
        d = d.loc[:, c]
        save_past(out, 'bdg_' + k, np.clip(weeks(past(d))[0], 0, None), d[d.index >= t0].isna().values[:X.shape[1] * 168])


def london(raw, out, cap=1000):
    z = zipfile.ZipFile(raw + '/london.zip')
    S = {}
    with z.open([n for n in z.namelist() if n.endswith('.tsf')][0]) as fh:
        data = False
        for l in io.TextIOWrapper(fh, 'latin-1'):
            if data:
                a, t, v = l.rstrip('\n').split(':')
                S[a] = pd.Series(np.fromstring(v, sep=',', dtype=np.float32), index=pd.date_range(pd.to_datetime(t, format='%Y-%m-%d %H-%M-%S'), periods=v.count(',') + 1, freq='30min'))
            elif l.startswith('@data'):
                data = True
    t0, t1 = pd.Timestamp('2012-10-01'), pd.Timestamp('2014-02-24')
    keep = {}
    for a, s in S.items():
        if s.index[0] <= t0 and s.index[-1] >= t1 - pd.Timedelta('30min'):
            s = s[(s.index >= t0) & (s.index < t1)]
            x = s.values
            r = np.diff(np.flatnonzero(np.r_[True, np.diff(x) != 0, True]))                       # runs of identical values come from gap filling in the source
            if x.mean() > .04 and (x < 1e-6).mean() < .05 and r.max() < 48:
                keep[a] = s.resample('1h').sum()
    H = pd.DataFrame(keep)
    X, t = weeks(H)
    X = X[usable(X)]
    print('london eligible', len(X), 'of', len(S))
    save(out, 'london', X[np.random.default_rng(0).permutation(len(X))[:cap]], t)


def local_hours(t_utc, V, tz):
    """15-min or hourly UTC columns -> local wall-clock hourly means; the skipped spring hour is interpolated, the doubled autumn hour averaged."""
    d = pd.DataFrame(V, index=pd.DatetimeIndex(t_utc).tz_convert(tz).tz_localize(None))
    d = d.groupby(d.index.floor('h')).mean()
    return d.reindex(pd.date_range(d.index[0], d.index[-1], freq='h'))


def swiss(raw, out, cap=1000):
    z = zipfile.ZipFile(raw + '/swiss.zip')
    N = sorted(n for n in z.namelist() if n.startswith('smart_meter_data/') and n.endswith('.csv'))
    N = [N[i] for i in np.random.default_rng(0).permutation(len(N))]
    t, V, tried, solar = None, {}, 0, 0
    for n in N:
        d = pd.read_csv(z.open(n), sep=';', usecols=['timestamp_utc', 'kWh_to_installation', 'kWh_to_grid'])
        tried += 1
        if t is None:
            t = pd.to_datetime(d.timestamp_utc, utc=True)
        x = d.kWh_to_installation.values.astype(np.float32)
        solar += np.nansum(d.kWh_to_grid.values) > 1
        if len(x) == len(t) and np.isnan(x).mean() < .01 and np.nanmean(x) > .01 and np.nansum(d.kWh_to_grid.values) <= 1:
            V[n.split('/')[-1][:-4]] = x                                                     # installations that feed solar power back are left out
        if len(V) >= cap + 60:
            break
    G = local_hours(t, V, 'Europe/Zurich')
    X, t0 = weeks(G.interpolate(limit_direction='both'))
    ok = np.flatnonzero(usable(X))
    print('swiss files read', tried, 'feeding solar power', solar, 'usable', len(ok))
    save(out, 'swiss', X[ok[:cap]], t0)
    G = G.iloc[:, ok[:cap]]
    save_past(out, 'swiss', weeks(past(G))[0], G[G.index >= t0].isna().values[:X.shape[1] * 168])


def denmark(raw, out, cap=1000):
    """District heating of homes: hourly differences of the cumulative energy register, two years from the last Monday of 2018."""
    z = zipfile.ZipFile(raw + '/danish.zip')
    N = sorted(n for n in z.namelist() if n.startswith('01_Data/02_processed_final_data/') and n.endswith('.csv'))
    N = [N[i] for i in np.random.default_rng(0).permutation(len(N))]
    ix, V, tried = pd.date_range('2018-12-30 22:00', '2020-12-27 23:00', freq='h', tz='UTC'), {}, 0
    for n in N:
        tried += 1
        d = pd.read_csv(z.open(n), usecols=['customer_id', 'time_rounded', 'energy_heat_kwh'])
        if d.customer_id.nunique() > 1:
            continue
        e = pd.Series(d.energy_heat_kwh.values, index=pd.to_datetime(d.time_rounded, utc=True))
        e = e[~e.index.duplicated()].reindex(ix)
        x = e.diff().iloc[1:]
        if x.isna().mean() < .005 and x.min() > -.01 and x.max() < 60 and x.mean() > .2:
            V[n.split('/')[-1][:-4]] = x.clip(0).values.astype(np.float32)
        if len(V) >= cap + 60:
            break
    G = local_hours(ix[1:], V, 'Europe/Copenhagen')
    X, t0 = weeks(G.interpolate(limit_direction='both'))
    ok = np.flatnonzero(usable(X))
    print('denmark files read', tried, 'complete', len(V), 'usable', len(ok))
    save(out, 'denmark', X[ok[:cap]], t0)
    G = G.iloc[:, ok[:cap]]
    save_past(out, 'denmark', weeks(past(G))[0], G[G.index >= t0].isna().values[:X.shape[1] * 168])


def spain(raw, out, cap=1000):
    """Residential supply points without self-consumption, two years before March 2020; the archive is read as a stream."""
    import pyarrow as pa
    m = pd.read_csv(raw + '/goi_meta.csv')
    t0, t1 = pd.Timestamp('2018-03-05'), pd.Timestamp('2020-03-02')
    m['a'], m['b'] = [pd.to_datetime(m[c], utc=True).dt.tz_localize(None) for c in ('start_date', 'end_date')]
    m = m[(m.cnae == 9820) & m.self_consumption_type.fillna('00').isin(['00', '0', '""', '']) & (m.a <= t0) & (m.b >= t1) & (m.missing_samples_pct < 1)]
    want = set(m.user.values[np.random.default_rng(0).permutation(len(m))[:2 * cap]])
    ix, V, B = pd.date_range(t0, t1, freq='h', inclusive='left'), {}, {}
    with pa.input_stream(raw + '/goi_pre.tzst', compression='zstd') as fh, tarfile.open(fileobj=fh, mode='r|') as tar:
        for f in tar:
            u = f.name.split('/')[-1].split('.')[0]
            if not f.isfile() or u not in want:
                continue
            d = pd.read_csv(io.BytesIO(tar.extractfile(f).read()))
            i = pd.to_datetime(d.iloc[:, 0], utc=True).dt.tz_localize(None)
            x, q = pd.Series(d.iloc[:, 1].values.astype(np.float32), index=i), pd.Series(d.iloc[:, 2].values, index=i)     # reading, mark of a filled hour
            x, q = x[~x.index.duplicated()].reindex(ix), q[~q.index.duplicated()].reindex(ix)
            if x.isna().mean() < .005 and x.mean() > .04 and x.min() >= 0 and x.max() < 30 and (x == 0).mean() < .05:
                V[u] = x.interpolate(limit_direction='both').values
                B[u] = np.where((q.values != 0) | x.isna().values, np.nan, x.values)
    X, t = weeks(pd.DataFrame(V, index=ix))
    ok = np.flatnonzero(usable(X))
    print('spain eligible in metadata', len(m), 'read', len(V), 'usable', len(ok))
    ok = ok[np.random.default_rng(0).permutation(len(ok))[:cap]]
    save(out, 'spain', X[ok], t)
    G = pd.DataFrame(B, index=ix).iloc[:, ok]
    save_past(out, 'spain', weeks(past(G))[0], G[G.index >= t].isna().values[:X.shape[1] * 168])


if __name__ == '__main__':
    raw, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for n in sys.argv[3:]:
        globals()[n](raw, out)
