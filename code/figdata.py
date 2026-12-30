"""Data of Fig. 2 and Table III: reports of four methods on the same 50 test buildings in the same week, tested four weeks later.

usage: python figdata.py CACHE OUT.npy population"""
import sys, pickle, numpy as np
from core import *
from writers import *
from lineup import score
cache, out, name = sys.argv[1:4]
P = Pop(f'{cache}/pop/{name}.npz', seed=0)
V, sh = SecondVisit(P), Shared(P)
lev = pickle.load(open(f'{cache}/main/main_{name}_0.pkl', 'rb'))['levels']
net = {'Querier network': fit_net(P, 'sequential', seed=0)}
w, l = P.T1 + 6, 4
hs = np.random.default_rng(12).permutation(P.test)[:50]
W4 = ('Weekly change', 'Utility letter', 'Querier network', 'SecondSight')
S = {m: [] for m in W4}
pw = []
for h in hs:
    O = write_all(P, sh, h, w, 5, np.random.default_rng(h), net, which=())
    for m in W4[:3]:
        S[m].append([int(s) for s in (O[m] if m in O else O[f'{m}|{lev[m][0]}'])])
    s, p = second_sight(P, V, h, w, 5, np.random.default_rng(h), full=True)
    S['SecondSight'].append([int(x) for x in s]), pw.append(p)
C = {m: np.array([P.T[hs, w + l][:, S[m][i]].sum(1) for i in range(50)]) for m in W4}
for m in W4:
    d = np.diag(C[m])
    n = np.array([1 / (C[m][i] == d[i]).sum() if d[i] == C[m][i].max() else 0 for i in range(50)])
    print(m, 'picked', round(n.mean(), 3), 'still true', d.mean() / 5, 'in others', round((C[m].sum() - d.sum()) / 49 / 50 / 5, 3))
np.save(out, dict(name=name, w=w, l=l, hs=hs, S=S, C=C, pw=np.array(pw), U=P.U[hs, w], U2=P.U[hs, w + l], m=P.hm[hs, w], X=P.X[hs, w - 4:w + 1], X2=P.X[hs, w + 1:w + l + 1], ref=P.X[P.ref, w - 3:w + 1].reshape(len(P.ref), -1, 7, 24).mean(1)), allow_pickle=True)
