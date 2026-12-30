"""Parts: plain (only traits that are easy to express in everyday words), single (ranking by the rate of a single sentence, pooled horizons, errors of the assumed later scores),
tariff5 (reports that are written for the tariff only, and random true sentences).

usage: python selection_details.py CACHE OUT part population split"""
import sys, os, pickle, numpy as np
cache, out, part, name, seed = sys.argv[1:5] + [int(sys.argv[5])]
from core import *
from writers import *
from lineup import score, compose, set_win, win_iid
from traits import NAMES, IX, tight
import useful as uf
K, M = 5, 50
R = {}
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
D = pickle.load(open(f'{cache}/main/main_{name}_{seed}.pkl', 'rb'))
rep = D['reports']
sc = lambda S, h, w: [score(S, h, w + l, P.T, P.test, M) for l in LAGS]

if part == 'plain':
    # no method may use traits that are hard to express in everyday words
    ban = [IX[n] for n in ('echo after 1 h', 'echo after 12 h', 'echo after 24 h', 'centre of the day', 'skewness', 'flatness of the day', 'hour-to-hour spread', 'hours above average')]
    P.T[:, :, np.isin(np.arange(8 * J) % J, ban)] = False
    V, sh = SecondVisit(P), Shared(P)
    sh.fix = [j for j in sh.fix if j not in ban]
    lev = D['levels']
    nets = {'Querier network': fit_net(P, 'sequential', seed=0), 'Speaker network': fit_net(P, 'speaker', seed=0)}
    for h, w in P.reports(100, 1):
        O = write_all(P, sh, h, w, K, rg(h, w), nets, which=(), ban=ban)
        O = {m.split('|')[0]: S for m, S in O.items() if '|' not in m or lev[m.split('|')[0]][0] == int(m.split('|')[1])}
        O['SecondSight'] = second_sight(P, V, h, w, K, rg(h, w))
        for m, S in O.items():
            R.setdefault(m, []).append(sc(S, h, w))
        for m in ('SecondSight', 'Querier network'):
            R.setdefault(('saving', m), []).append(uf.useful(P, h, w, O[m])[3:7])
elif part == 'single':
    V = SecondVisit(P)
    r = np.random.default_rng(31 + seed)
    G = {}
    for l, L in enumerate(LAGS):
        w0, g0 = r.integers(4, P.T1 - L, 6000), r.choice(P.ref, 6000)
        G[l] = (P.hm[g0, w0], P.Z[g0, w0], P.Z[g0, w0 + L])
    for b in rep[::4]:
        h, w = b['h'], b['w']
        on = np.flatnonzero(P.T[h, w])
        Tf, Tr = V.target(h, w, rg(h, w)), V.crowd(w)
        # one by one with the exact identification rate of a single sentence
        p, q = Tf[:, on].mean(0), Tr[:, on].mean(0)
        s = np.full(8 * J, -1e9)
        s[on] = [a * win_iid(1 - c, c, M) + (1 - a) * win_iid(0., 1 - c, M) for a, c in zip(p, q)]
        R.setdefault('single rate', []).append(sc(top_sentences(s, K), h, w))
        # pooled horizons against the mean of the four rates
        S = b['S']['SecondSight']
        nf, nr = len(Tf) // 4, len(Tr) // 4
        R.setdefault('pooled', []).append([set_win(Tf, Tr, S, M), np.mean([set_win(Tf[i * nf:(i + 1) * nf], np.asfortranarray(Tr[i * nr:(i + 1) * nr]), S, M) for i in range(4)])])
        # accuracy of the assumed later scores: mean absolute error
        e = []
        pr = V.predict(P.state(h, w))
        for l, L in enumerate(LAGS):
            z = P.Z[h, w + L]
            m0, z0, z1 = G[l]
            d = ((P.hm[h, w][None] - m0) ** 2).sum(1) + ((P.Z[h, w][None] - z0) ** 2).sum(1)
            i = np.argpartition(d, 100)[:100]
            e.append([np.abs(z - x).mean() for x in (P.Z[h, w], P.hm[h, w], P.hm[h, w] + (z1[i] - m0[i]).mean(0), pr[l][0][0])])
        R.setdefault('error', []).append(e)
elif part == 'tariff5':
    WD = [IX[f'workday share {3 * i:02d}-{3 * i + 3:02d}h'] for i in range(8)]
    WA = WD + [IX[f'weekend share {3 * i:02d}-{3 * i + 3:02d}h'] for i in range(8)]
    for b in rep:
        h, w = b['h'], b['w']
        m = np.abs(P.hm[h, w])
        for k, tr in (('workday hours', WD), ('all hours', WA)):
            js = [tr[i] for i in np.argsort(-m[tr])[:K]]
            for lo in (0, 1):
                S = [tight(P.U[h, w], j, lo) for j in js]
                R.setdefault((k, lo), []).append(uf.useful(P, h, w, S)[3:7])
                R.setdefault((k, lo, 'rate'), []).append(sc(S, h, w))
    if seed == 0 and name in ('uci', 'london', 'denmark'):
        for h, w in P.reports(100, 1):
            on = P.T[h, w]
            S = top_sentences(np.where(on, rg(h, w).random(8 * J), -1), K)
            R.setdefault('random', []).append(uf.useful(P, h, w, S)[3:7] + [np.mean([score(S, h, w + l, P.T, P.test, M)[0] for l in LAGS])])
R = {k: np.array(v) for k, v in R.items()}
pickle.dump(R, open(f'{out}/{part}_{name}_{seed}.pkl', 'wb'))
print(part, name, seed, {str(k): np.round(v.mean(0) if v.ndim < 3 else v[..., 0].mean() if k != 'error' else v.mean((0, 1)), 3).tolist() for k, v in R.items()}, flush=True)
