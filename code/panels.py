"""Compared methods with other numbers of past weeks (part history) or reference buildings (part library).

usage: python panels.py CACHE OUT part population value"""
import sys, os, pickle, numpy as np
cache, out, part, name, v = sys.argv[1:5] + [int(sys.argv[5])]
from core import *
from writers import *
from lineup import score
K, M = 5, 50
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
lev = pickle.load(open(f'{cache}/main/main_{name}_0.pkl', 'rb'))['levels']
full = Pop(f'{cache}/pop/{name}.npz', seed=0)
P = Pop(f'{cache}/pop/{name}.npz', seed=0, **({'hist': v} if part == 'history' else {'nref': v}))
sh = Shared(P)
nets = None                                                                              # methods that need no training on the reference buildings
R = {}
for h, w in full.reports(100, 1):
    O = write_all(P, sh, h, w, K, rg(h, w), nets, which=())
    for m in ('SHAP', 'Track record', 'Anchors', 'Diverse extremes'):
        S = O[m if m in O else f'{m}|{lev[m][0]}']
        R.setdefault(m, []).append([score(S, h, w + l, P.T, P.test, M) for l in LAGS])
pickle.dump({m: np.array(x) for m, x in R.items()}, open(f'{out}/panel_{part}_{name}_{v}.pkl', 'wb'))
print(part, name, v, {m: round(float(np.array(x)[..., 0].mean()), 3) for m, x in R.items()}, flush=True)
