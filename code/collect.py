"""Gathers the results of all experiments in one file, which the figures, tables.py, and stated_values.py read.

usage: python collect.py CACHE OUT.npy"""
import sys, os, glob, json, pickle, numpy as np
from scipy.stats import wilcoxon
from core import Pop
from lineup import score
from traits import NAMES, J, LV, LAGS
C, out = sys.argv[1:3]
E = C + '/extra'
P8 = ['uci', 'bdg_electricity', 'bdg_chilledwater', 'bdg_steam', 'london', 'swiss', 'spain', 'denmark']
P3 = ('uci', 'london', 'denmark')
CAPS = (.02, .05, .1, .2, .3, .5, 1.)
rd = lambda f: pickle.load(open(f, 'rb'))
D = {'pops': P8}


def holm(p):
    k, o, m = sorted(p, key=p.get), {}, 0.
    for i, a in enumerate(k):
        m = max(m, min(1., p[a] * (len(k) - i)))
        o[a] = m
    return o


rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


# ---- main comparison -------------------------------------------------------------------------------------------------------------------
M = {(p, s): rd(f'{C}/main/main_{p}_{s}.pkl') for p in P8 for s in range(3)}
meth = list(M['uci', 0]['scores'])
comp = [m for m in meth if m not in ('Hindsight', 'SecondSight')]                         # Hindsight: report selected with the true later ranks, a reference and no compared method
S = {p: {m: np.concatenate([M[p, s]['scores'][m] for s in range(3)]) for m in meth} for p in P8}      # reports x horizons x (rate, among the five highest counts, still true, true for others)
H = {p: np.concatenate([[b['h'] for b in M[p, s]['reports']] for s in range(3)]) for p in P8}
D['size of data'] = {p: dict(buildings=M[p, 0]['n'], weeks=M[p, 0]['weeks'], reference=M[p, 0]['ref'], test=M[p, 0]['test'], reports=sum(len(M[p, s]['reports']) for s in range(3)), T1=M[p, 0]['T1']) for p in P8}
D['pick'] = {m: [float(S[p][m][:, :, 0].mean()) for p in P8] for m in meth}
D['splits'] = {p: {m: [float(M[p, s]['scores'][m][..., 0].mean()) for s in range(3)] for m in meth} for p in P8}
D['all'] = {m: [[float(S[p][m][:, :, k].mean()) for k in range(4)] for p in P8] for m in meth}
D['lag'] = {m: [[float(S[p][m][:, l, 0].mean()) for l in range(4)] for p in P8] for m in meth}
D['order'] = order = sorted([m for m in meth if m != 'Hindsight'], key=lambda m: -np.mean(D['pick'][m]))


def by_building(v, h):
    _, i = np.unique(h, return_inverse=True)
    return np.bincount(i, v) / np.bincount(i)


D['tests'] = {}
for p in P8:
    rate = {m: by_building(S[p][m][:, :, 0].mean(1), H[p]) for m in meth}
    a = rate['SecondSight']
    best = max(comp, key=lambda m: np.mean(S[p][m][:, :, 0]))
    D['tests'][p] = dict(holm=holm({m: float(wilcoxon(a, rate[m]).pvalue) for m in comp}), best=best, diff=boot(a - rate[best]), buildings=len(a))
D['levels_note'] = {m: [M[p, s]['levels'][m][0] for p in P8 for s in range(3)] for m in M['uci', 0]['levels']}
D['kept'] = {}                                                                            # reports with five and with at least four sentences that are still true
for m in meth:
    v = [np.round(5 * S[p][m][..., 2]) for p in P8]
    D['kept'][m] = np.concatenate([np.mean([(x == 5).mean(0) for x in v], 0), [np.mean([(x == 5).mean() for x in v])], np.mean([(x >= 4).mean(0) for x in v], 0), [np.mean([(x >= 4).mean() for x in v])]])
D['quarter'] = {m: {p: float(np.concatenate([M[p, s]['scores'][m][::4] for s in range(3)])[..., 0].mean()) for p in P8} for m in meth}      # the quarter of the reports in Table S17
D['cal'] = {p: dict(raw=np.concatenate([[b['p'] for b in M[p, s]['reports']] for s in range(3)]), real=S[p]['SecondSight'][:, :, 0].mean(1)) for p in P8}
D['cover'] = {c: [float(np.mean(D['cal'][p]['real'][np.argsort(-D['cal'][p]['raw'], kind='stable')[:max(1, int(c * len(D['cal'][p]['raw'])))]])) for p in P8] for c in (.1, .3, .5)}

# ---- traits and claims of SecondSight, and properties that need the ranks ---------------------------------------------------------------
use, flow = np.zeros((8, J)), np.zeros((4, 4))                                            # flow: strongest true claim (rows) and chosen claim (columns)
D['chosen'], median = {}, []
for i, p in enumerate(P8):
    ch, bad = [], {m: [] for m in comp}
    for s in range(3):
        P = Pop(f'{C}/pop/{p}.npz', seed=s)
        g, w = np.random.default_rng(1).choice(P.test, 6000), np.random.default_rng(2).integers(P.T1, P.W - 26, 6000)
        per = np.array([np.mean([np.corrcoef(P.hm[g, w, j], P.Z[g, w + l, j])[0, 1] for l in LAGS]) for j in range(J)])
        for b in M[p, s]['reports']:
            for x in b['S']['SecondSight']:
                j, q = x % J, (x // J) % 4
                u = P.U[b['h'], b['w'], j]
                r = u if x // J >= 4 else 1 - u
                t = max([k for k, v in enumerate(LV) if r < v], default=0)
                use[i, j] += 1
                flow[t, q] += 1
                ch.append((per[j], q, t))
            for m in comp:
                bad[m].append(np.mean(~P.T[b['h'], b['w']][b['S'][m]]))
    D['chosen'][p] = np.array(ch)
    median.append(max(np.mean(v) for v in bad.values()))
D['use'], D['flow'], D['not true now'] = use / use.sum(1, keepdims=True), flow, median

# ---- number of buildings, inverted judgments, tariffs ------------------------------------------------------------------------------------
R = {(p, s): rd(f'{C}/more/reread_{p}_{s}.pkl') for p in P8 for s in range(3)}
D['sizes'], D['flips'] = R['uci', 0]['sizes'], R['uci', 0]['flips']
D['size'] = {m: [np.concatenate([R[p, s]['size'][m] for s in range(3)]).mean((0, 1)).tolist() for p in P8] for m in meth}
D['flip'] = {m: [np.concatenate([R[p, s]['flip'][m] for s in range(3)]).mean(0).tolist() for p in P8] for m in R['uci', 0]['flip']}
U = {p: {m: np.concatenate([R[p, s]['use'][m] for s in range(3)])[:, 3:7] for m in meth} for p in P8}      # bill with the selected tariff, mean bill, lowest bill, bill with own readings
sv = lambda x: float((x[:, 1] - x[:, 0]).sum() / (x[:, 1] - x[:, 2]).sum())
D['saving'] = {m: [sv(U[p][m]) for p in P8] for m in meth}
D['own'] = [None, [float((U[p][meth[0]][:, 1] - U[p][meth[0]][:, 3]).sum() / (U[p][meth[0]][:, 1] - U[p][meth[0]][:, 2]).sum()) for p in P8]]
D['bill'] = [[float(1 - U[p]['SecondSight'][:, k].sum() / U[p]['SecondSight'][:, 1].sum()) for p in P8] for k in (0, 2)]
D['p_saving'] = {}
for p in P8:
    f = {m: by_building(U[p][m][:, 0], H[p]) for m in meth}
    D['p_saving'][p] = {m: float(wilcoxon(f[m], f['SecondSight']).pvalue) if np.any(f[m] != f['SecondSight']) else 1. for m in comp}

# ---- experiments with new reports ----------------------------------------------------------------------------------------------------------
G = lambda part, pops: {p: rd(f'{C}/more/{part}_{p}.pkl') for p in pops}
rate = lambda v: float(np.mean(np.array(v)[..., 0]))
ab = G('ablate', P8)
D['ablate'] = {c: {p: float(np.mean([rate(v) for v in ab[p][c].values()])) for p in P8} for c in ab['uci'] if c != 'meta'}
D['ablate_ci'] = {}
for c in D['ablate']:
    D['ablate_ci'][c] = boot(np.concatenate([np.concatenate([np.array(ab[p][c][s])[..., 0].mean(1) - np.array(ab[p]['Full'][s])[..., 0].mean(1) for s in ab[p][c]]) for p in P8]))
la, nl = G('lookalike', P8), G('nolevel', P8)
D['look'] = {m: {p: rate(la[p][m]) for p in P8} for m in la['uci']}
D['nolevel'] = {m: {p: rate(nl[p][m]) for p in P8} for m in nl['uci']}
for part, pops in (('length', P3), ('history', P3), ('library', ('london', 'swiss', 'denmark'))):
    D[part] = {p: {k: rate(v) for k, v in x.items()} for p, x in G(part, pops).items()}
T = rd(f'{C}/more/transfer_all.pkl')
D['transfer'] = np.array([[rate(T[a, b]) for b in P8] for a in P8])
dl = G('dial', P3)
D['dial'] = {p: {k[1]: np.array(v).mean((0, 1)).tolist() for k, v in dl[p].items() if k[0] == 'dial'} for p in P3}


def cat(part, splits=(0, 1, 2)):
    """arrays of one part, joined over the splits: {key: {population: array}}"""
    o = {}
    for p in P8:
        for s in splits:
            f = f'{E}/{part}_{p}_{s}.pkl'
            if os.path.exists(f):
                for k, v in rd(f).items():
                    if isinstance(v, np.ndarray):
                        o.setdefault(k, {}).setdefault(p, []).append(v)
    return {k: {p: np.concatenate(v[p]) for p in v} for k, v in o.items()}


R = cat('readers')
D['rules'] = {m: {p: R['rule', m][p].mean(0) for p in P8} for m in order}
D['near'] = {m: {p: R['near', m][p].mean(0) for p in P8} for m in order}
for k in ('lost', 'noise'):
    D[k] = {q: {m: {p: float(R[(k, q), m][p].mean()) for p in P8} for m in order} for q in sorted({a[0][1] for a in R if isinstance(a[0], tuple) and a[0][0] == k})}
w = [rd(f'{E}/readers_{p}_{s}.pkl')['wrong'] for p in P8 for s in range(3)]
D['wrong'] = [float(np.mean([x[s][0] for x in w])) for s in (.1, .2, .3, .5, .8)]
I = cat('indep')
D['indep'] = {m: [I[m][p].mean(0).tolist() for p in P8] for m in order}
T = cat('tariff')
D['weights'] = {l: {m: [sv(T[l, m][p]) for p in P8] for m in order} for l in (1., 2., 4.)}


def building_savings(m):                                                                  # pooled test over the test buildings of all populations
    o = []
    for p in P8:
        x = T[2., m][p]
        o.append(by_building(x[:, 1] - x[:, 0], T['h'][p]) / np.mean(x[:, 1] - x[:, 2]))
    return np.concatenate(o)


a = building_savings('SecondSight')
D['pooled'], D['pooled_n'] = holm({m: float(wilcoxon(a, building_savings(m)).pvalue) for m in comp}), len(a)
Q = cat('strongest')
D['strongest'] = {k: {p: rate(Q[k][p]) for p in P8} for k in ('strongest', 'half', 'free')}
V = cat('evidence')
D['evidence'] = {k: {p: rate(V[k][p]) for p in P8} for k in V if k not in ('h', 'groups all')}
D['lasting'] = [float(np.mean([V['lasting'][p][..., k].mean() for p in P8])) for k in (2, 3)]          # still true, true for others
D['repeats'] = {p: float(V['groups all'][p].mean()) for p in P8}
r3 = np.random.default_rng(3)


def change(x, y):
    d = [(x[p] - y[p]).mean(1) for p in P8]
    b = [np.mean([r3.choice(v, len(v)).mean() for v in d]) for _ in range(2000)]
    return float(np.mean([v.mean() for v in d])), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


z = lambda v: {p: v[p][..., 0] for p in P8}
D['change_ci'] = {k: change(z(V[k]), z(V['forecast', 'joint'])) for k in D['evidence'] if k != ('forecast', 'joint')}
for k in ('strongest', 'half'):
    D['change_ci'][k] = change(z(Q[k]), z(Q['free']))
F = cat('full')
D['full'] = {p: F['full'][p].mean(0).tolist() for p in P8}
D['fit'] = {k: {p: float(F[k][p].mean()) for p in P8} for k in F if isinstance(k, tuple)}
F = cat('fresh', (0,))
D['fresh'] = {k: {p: rate(F[k][p]) if F[k][p].ndim == 3 else float(F[k][p].mean()) for p in P8} for k in F if k != 'h'}
D['cap'], D['capsave'], D['checks'] = {}, {}, {}
for p in P3:
    x, y = rd(f'{E}/cap_{p}_0.pkl'), rd(f'{E}/capsave_{p}_0.pkl')
    D['cap'][p] = {c: (float(x[c, 'count'].mean()), float(x[c, 'likelihood'].mean())) for c in CAPS}
    D['capsave'][p] = {c: (sv(y[c]), float(y[c][:, 4].mean()), float(np.percentile(y[c][:, 4], 95))) for c in CAPS}
    q = rd(f'{E}/checks_{p}.pkl')
    D['checks'][p] = {**{c: float((q['cap', c][:, 0] > c + 1e-9).mean()) for c in CAPS}, 'with weekly changes': float(q['one week', 'with weekly changes'].mean()),
                      'without weekly changes': float(q['one week', 'without weekly changes'].mean()), 'changes used': int(q['changes used', 'with weekly changes'].sum())}
for part in ('library', 'history'):
    for f in glob.glob(f'{E}/panel_{part}_*.pkl'):
        p, v = os.path.basename(f)[len('panel_' + part) + 1:-4].rsplit('_', 1)
        for m, x in rd(f).items():
            if m in ('SHAP', 'Diverse extremes'):
                D[part][p][m, int(v)] = rate(x)
for part in ('similar', 'seasons', 'defect', 'site', 'gaps'):
    D[part] = {}
    for f in glob.glob(f'{E}/{part}/main_*.pkl'):
        x = rd(f)
        k = x['name'].replace('-defect', '').replace('site-', '').replace('-past', '')
        D[part][k] = dict(n=x['n'], test=x['test'], ref=x['ref'], reports=len(x['reports']), T1=x['T1'], rate={m: rate(v) for m, v in x['scores'].items()}, week=np.array([b['w'] for b in x['reports']]),
                          per={m: v[..., 0].mean(1) for m, v in x['scores'].items()})
Q = cat('strong', (0,))
D['strong'] = {k: {p: rate(Q[k][p]) for p in P8} for k in ('strong', 'single net')}
for p in P3:
    for k in (1, 2, 3, 5, 7, 10):
        D['length'][p]['Querier network', k] = rate(rd(f'{E}/length{k}_{p}_0.pkl')['sequential'])

# ---- details of the selection, reports for the tariff only, restricted traits, language models ------------------------------------------------
x = cat('tariff5')
D['tariff only'] = {(k, lo): [sv(x[k, lo][p]) for p in P8] for k in ('workday hours', 'all hours') for lo in (0, 1)}
D['tariff only rate'] = {lo: [rate(x['all hours', lo, 'rate'][p]) for p in P8] for lo in (0, 1)}
D['random'] = (np.mean([sv(x['random'][p]) for p in P3]), np.mean([x['random'][p][:, 4].mean() for p in P3]))
r, a, y = np.random.default_rng(0), [], {p: np.asarray(rd(f'{E}/capsave_{p}_0.pkl')[.1]) for p in P3}      # cap of 10 % against random true sentences about the same buildings
for _ in range(4000):
    v = []
    for p in P3:
        q = x['random'][p]
        i = r.integers(0, len(q), len(q))
        v.append([sv(y[p][i]) - sv(q[i]), y[p][i, 4].mean() - q[i, 4].mean()])
    a.append(np.mean(v, 0))
D['cap against random'] = np.percentile(a, [2.5, 50, 97.5], 0)                            # saving, identification rate
x = cat('single')
D['single rate'] = [rate(x['single rate'][p]) for p in P8]
D['pooled horizons'] = np.array([x['pooled'][p].mean(0) for p in P8])
D['error'] = np.array([x['error'][p].mean((0, 1)) for p in P8])
x = [[rd(f'{E}/loss_{p}_{s}.pkl') for s in range(3)] for p in P8]
D['loss'] = {k: np.array([np.concatenate([a[k] for a in q]).mean((0, 1)) for q in x]) for k in x[0][0] if isinstance(k, tuple)}
D['search'] = dict(sets=float(np.mean([a['sets'] for q in x for a in q])), parameters=x[0][0]['parameters'])
D['plain'] = {p: {m: rate(v) for m, v in rd(f'{E}/plain_{p}_0.pkl').items() if not isinstance(m, tuple)} for p in P8}
D['llm'] = {}
for f in sorted(glob.glob(f'{C}/more/llm_*.jsonl')):
    tag, p = os.path.basename(f)[4:-6].split('_', 1)
    P, ix = Pop(f'{C}/pop/{p}.npz', seed=0), {(b['h'], b['w']): i for i, b in enumerate(M[p, 0]['reports'])}
    q = [json.loads(a) for a in open(f)]
    for mode in ('plain', 'told'):
        y = [a for a in q if a['mode'] == mode]
        i = [ix[a['h'], a['w']] for a in y]
        D['llm'][tag, p, mode] = dict(n=len(y), per=np.array([np.mean([score(a['S'], a['h'], a['w'] + l, P.T, P.test)[0] for l in LAGS]) for a in y]), others={m: M[p, 0]['scores'][m][i][:, :, 0].mean(1) for m in meth})
D['gap statistics'] = {p: json.load(open(f'{C}/pop/gaps_{p}.json')) for p in P8 if os.path.exists(f'{C}/pop/gaps_{p}.json')}
D['theory'] = dict(np.load(f'{C}/theory.npz'))
D['settings'] = json.load(open(f'{C}/settings.json'))
np.save(out, D, allow_pickle=True)
print('identification rate, mean of the populations:', {m: round(100 * np.mean(D['pick'][m]), 1) for m in order})
