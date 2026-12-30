"""Reports whose predicted rate exceeds the cap (needs the part dial of run_more.py), and reports for a customer of whom only the current week is known.

usage: python caps_and_new_customers.py CACHE OUT population"""
import sys, pickle, numpy as np
cache, out, name = sys.argv[1:4]
from core import *
from writers import *
from lineup import score, set_win
from traits import IX, NAMES
K, M = 5, 50
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
R = {}
# cap: predicted rate of the saved sets
P = Pop(f'{cache}/pop/{name}.npz', seed=0)
V = SecondVisit(P)
d = pickle.load(open(f'{cache}/more/dial_{name}.pkl', 'rb'))
for (i, (h, w)) in enumerate(P.reports(100, 1)):
    Tf, Tr = V.target(h, w, rg(h, w)), V.crowd(w)
    for c in (.02, .05, .1, .2, .3, .5, 1.):
        S = [int(s) for s in d['sets', c][i][0][1:]]
        R.setdefault(('cap', c), []).append((set_win(Tf, Tr, S, M), np.mean([score(S, h, w + l, P.T, P.test, M)[0] for l in LAGS])))
# only the current week: past mean = current score, spread zero; the change traits are neither input nor sentences
sc = lambda P, S, h, w: [score(S, h, w + l, P.T, P.test, M)[0] for l in LAGS]
ch = [IX[n] for n in NAMES if n.startswith('change')]
for tag in ('with weekly changes', 'without weekly changes'):
    P = Pop(f'{cache}/pop/{name}.npz', seed=0, hist=0)
    if tag != 'with weekly changes':
        P.Z[:, :, ch] = 0
        P.hm, P.hs = history(P.Z, 0)
        P.T[:, :, np.isin(np.arange(8 * J) % J, ch)] = False
    V = SecondVisit(P)
    sh = Shared(P) if tag == 'with weekly changes' else None
    for h, w in P.reports(100, 1):
        S = second_sight(P, V, h, w, K, rg(h, w))
        R.setdefault(('one week', tag), []).append(sc(P, S, h, w))
        R.setdefault(('changes used', tag), []).append(np.isin(np.array(S) % J, ch).sum())
R = {k: np.array(v) for k, v in R.items()}
pickle.dump(R, open(f'{out}/checks_{name}.pkl', 'wb'))
print(name, {str(k): (np.round([(v[:, 0] > k[1] + 1e-9).mean(), v[:, 0].max(), v[:, 0].mean(), v[:, 1].mean()], 4).tolist() if k[0] == 'cap' else round(float(v.mean()), 4)) for k, v in R.items()}, flush=True)
