"""Analyses of the saved reports of the main comparison: number of buildings in the test, judgments that are inverted at random, and the selection of a tariff.

usage: python reread.py CACHE OUT"""
import sys, os, glob, pickle, numpy as np
from core import *
from lineup import score
from useful import useful, _L

cache, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
SIZES, FLIPS = (2, 5, 10, 20, 50, 100, 200, 400), (0., .05, .1, .15, .2, .3)
KEY = ('SecondSight', 'Querier network', 'Speaker network', 'SHAP', 'Track record', 'Anchors', 'Utility letter')


for f in sorted(glob.glob(f'{cache}/main/main_*.pkl')):
    _L.clear()
    d = pickle.load(open(f, 'rb'))
    o = f"{out}/reread_{d['name']}_{d['seed']}.pkl"
    if os.path.exists(o):
        continue
    P = Pop(f"{cache}/pop/{d['name']}.npz", seed=d['seed'])
    Rm, Rf, Ru = {}, {}, {}
    for b in d['reports']:
        h, w = b['h'], b['w']
        for m, S in b['S'].items():
            Rm.setdefault(m, []).append([[score(S, h, w + l, P.T, P.test, M)[0] for M in SIZES] for l in LAGS])
            e = []
            for ep in FLIPS if m in KEY else ():                                                             # each judgment is inverted with probability ep
                r = np.random.default_rng(h * 1000 + w)
                e.append(np.mean([[score(S, h, w + l, P.T, P.test, 50, flip=r.random((len(P.test), len(S))) < ep)[0] for l in LAGS] for _ in range(1 if ep == 0 else 5)]))
            if e:
                Rf.setdefault(m, []).append(e)
            Ru.setdefault(m, []).append(useful(P, h, w, S))
    pickle.dump(dict(name=d['name'], seed=d['seed'], sizes=SIZES, flips=FLIPS, size={m: np.array(v) for m, v in Rm.items()}, flip={m: np.array(v) for m, v in Rf.items()}, use={m: np.array(v) for m, v in Ru.items()}), open(o, 'wb'))
    g = {m: 1 - v[:, 0].mean() / v[:, 1].mean() for m, v in ((m, np.array(v)) for m, v in Ru.items())}
    print(d['name'], d['seed'], {m: round(g[m], 3) for m in ('SecondSight', 'Track record', 'Speaker network', 'SHAP', 'Utility letter', 'Weekly change')}, flush=True)
