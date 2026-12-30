"""The main comparison (i) within groups of similar buildings (part similar) and (ii) with reports from 40 weeks (part seasons).

usage: python groups.py CACHE OUT part population group      (group: 0, 1, 2 for low, medium, high use; Education or Office; all for seasons)"""
import sys, os, pickle, numpy as np
cache, out, part, name, grp = sys.argv[1:6]
import core, run_main
from core import Pop

os.makedirs(f'{out}/gpop/pop', exist_ok=True)
if part == 'similar':
    d = np.load(f'{cache}/pop/{name}.npz', allow_pickle=False)
    X = d['X']
    if grp in ('0', '1', '2'):                                                           # thirds of the population by total use before the first report
        W = X.shape[1] - 1
        T1 = max(W // 2, W - 26 - 20)
        o = np.argsort(X[:, :T1].mean((1, 2)), kind='stable')
        ix = np.sort(np.array_split(o, 3)[int(grp)])
    else:                                                                                # one type of use
        ix = np.flatnonzero(d['use'] == grp)
    n = f'{name}-{grp}'
    np.savez(f'{out}/gpop/pop/{n}.npz', X=X[ix])
    os.makedirs(f'{out}/similar', exist_ok=True)
    run_main.main(f'{out}/gpop', f'{out}/similar', n, 0)
else:
    init = Pop.__init__

    def early(s, *a, **k):                                                               # 36 training weeks, as for London; reports in the 40 weeks after them
        init(s, *a, **k)
        s.T1 = s.W - 26 - 40
    Pop.__init__ = early
    os.makedirs(f'{out}/seasons', exist_ok=True)
    run_main.main(cache, f'{out}/seasons', name, 0)
