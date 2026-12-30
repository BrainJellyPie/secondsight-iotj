"""Thumbnails of the method diagram (Fig. 1): one home and eight reference homes of the London population. They illustrate the steps and carry no result.

usage: python thumbs.py CACHE OUT.npz"""
import sys, numpy as np
from scipy.special import ndtri
from traits import features, ranks, IX
cache, out = sys.argv[1:3]
X = np.load(f'{cache}/pop/london.npz')['X'][:60, 30:44]
F = features(X)
U = ranks(F, np.arange(60))
Z = ndtri(U)
js = [IX[n] for n in ('evening / morning', 'hour of the peak', 'weekend / workday', 'low tide level', 'workday share 18-21h', 'midday dip', 'day-to-day likeness', 'peak level', 'workday share 06-09h',
                      'echo after 24 h', 'flatness of the day', 'level')]
s = []
for i in range(60):                                                                      # a home with a regular pattern and clear ranks
    Y = X[i, -5:]
    s.append((Y.std(1).min() / Y.mean() > .5) * np.corrcoef(Y).mean() + ((U[i, -1, js] > .85) | (U[i, -1, js] < .15)).mean() * .5)
h = int(np.argmax(s))
rng = np.random.default_rng(0)
refz = Z[rng.permutation(60)[:26], -1][:, js + [3, 9, 20, 26]]
res = Z[:, -1] - Z[:, -9:-1].mean(1)
np.savez(out, cards=X[h, -5:].reshape(5, 7, 24), profiles=np.array([X[i, -4:].reshape(-1, 24).mean(0) for i in (3, 7, 12, 19, 25, 33, 41, 50)]), u=U[h, -1, js], m=U[h, -9:][:, js].mean(0),
         s=U[h, -9:][:, js].std(0), refz=refz, bank=res[rng.permutation(60)[:20]][:, js] / res.std())
