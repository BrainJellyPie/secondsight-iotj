"""Settings of SecondSight (Supplementary Table S5), examined with the first four populations and two random splits that are not part of the main comparison.

usage: python settings.py CACHE OUT.json"""
import sys, os, json, time, numpy as np
from core import *; from writers import *; from lineup import score
D = sys.argv[1] + '/pop/'
C = {'base': {}, 'crowd 2': dict(crowd=2), 'crowd 24': dict(crowd=24), 'n 50': dict(n=50), 'n 400': dict(n=400), 'floor 0': dict(floor=0.), 'floor .5': dict(floor=.5),
     'wide search': dict(beam=8, swaps=4), 'aim M=20': dict(M=20), 'aim M=200': dict(M=200)}
R = {}
for s in (100, 101):
    for n in ('uci', 'bdg_chilledwater', 'bdg_steam', 'bdg_electricity'):
        t = time.time(); P = Pop(D + n + '.npz', seed=s); V = SecondVisit(P)
        for c, kw in C.items():
            a = []
            for h, w in P.reports(100, 2, seed=5):
                S, pw = second_sight(P, V, h, w, 5, np.random.default_rng(h * 1000 + w), full=True, **kw)
                a.append((np.mean([score(S, h, w + l, P.T, P.test)[0] for l in LAGS]), pw))
            R[f'{n}|{s}|{c}'] = np.mean(a, 0).tolist()
        print(n, s, round(time.time() - t), {c: round(R[f'{n}|{s}|{c}'][0], 3) for c in C}, flush=True)
        json.dump(R, open(sys.argv[2], 'w'))
print({c: round(np.mean([v[0] for q, v in R.items() if q.split('|')[2] == c]), 4) for c in C})
