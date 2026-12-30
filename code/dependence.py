"""Loss by dependence for the four assumptions about the later weeks and the two ways to select the sentences, and the size of the search.

usage: python dependence.py CACHE OUT population split"""
import sys, pickle, numpy as np
cache, out, name, seed = sys.argv[1:4] + [int(sys.argv[4])]
import lineup
from core import *
from writers import *
from lineup import score, compose, win_iid
from scipy.special import ndtr
K, M = 5, 50
P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
rep = pickle.load(open(f'{cache}/main/main_{name}_{seed}.pkl', 'rb'))['reports']
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
V = SecondVisit(P)
r = np.random.default_rng(31 + seed)
G = {}
for l, L in enumerate(LAGS):
    w0, g0 = r.integers(4, P.T1 - L, 6000), r.choice(P.ref, 6000)
    G[l] = (P.hm[g0, w0], P.Z[g0, w0], P.Z[g0, w0 + L])


def analog(m, z, n):
    o = []
    for l in range(4):
        m0, z0, z1 = G[l]
        d = ((m[None] - m0) ** 2).sum(1) + ((z[None] - z0) ** 2).sum(1)
        i = np.argpartition(d, n)[:n]
        o.append(m + (z1[i] - m0[i]))
    return truth(ndtr(np.concatenate(o))).astype(np.uint8)


def one_by_one(on, Tf, Tr):
    p = Tf[:, on].mean(0)
    s = np.full(8 * J, -1e9)
    s[on] = p * np.log((p + .01) / (Tr[:, on].mean(0) + .01))
    return top_sentences(s, K)


def joint(on, Tf, Tr):
    p = Tf[:, on].mean(0)
    c = on[p > .35]
    return compose(c if len(np.unique(c % J)) > K else on, Tf.astype(np.uint8), Tr, K, J, M, 4, 2)


def rates(S, h, w):
    """identification rate as it is and with independent sentences, truth for the target, truth for others"""
    o = []
    for l in LAGS:
        t = P.T[:, w + l][:, S]
        c = int(t[h].sum())
        q = t[P.test[P.test != h]]
        d = np.bincount(q.sum(1), minlength=K + 1) / len(q)
        e = np.array([1.])
        for f in q.mean(0):
            e = np.convolve(e, [1 - f, f])
        o.append([win_iid(d[:c].sum(), d[c], M), win_iid(e[:c].sum(), e[c], M), c / K, q.mean()])
    return o


count = {'sets': 0, 'n': 0}
old = lineup.win_candidates


def counted(cf, Tf, cr, Tr, C, m, k):
    count['sets'] += len(C)
    return old(cf, Tf, cr, Tr, C, m, k)


R, An = {}, {}
for b in rep[::4]:
    h, w = b['h'], b['w']
    on = np.flatnonzero(P.T[h, w])
    real = P.strangers(w).astype(np.uint8)
    if w not in An:
        q = r.choice(P.ref, min(150, len(P.ref)), replace=False)
        An[w] = np.asfortranarray(np.concatenate([analog(P.hm[g, w], P.Z[g, w], 8) for g in q]))
    E = {'current': (np.repeat(P.T[h, w][None], 4, 0).astype(np.uint8), real), 'past': (P.T[h, w - 8:w + 1].astype(np.uint8), real),
         'similar': (analog(P.hm[h, w], P.Z[h, w], 100), An[w]), 'forecast': (V.target(h, w, rg(h, w)), V.crowd(w))}
    for k, (a, c) in E.items():
        R.setdefault((k, 'single'), []).append(rates(one_by_one(on, a, c), h, w))
        if k == 'forecast':
            lineup.win_candidates = counted
            count['n'] += 1
        R.setdefault((k, 'joint'), []).append(rates(joint(on, a, c), h, w))
        lineup.win_candidates = old
R = {k: np.array(v) for k, v in R.items()}
R['sets'] = count['sets'] / count['n']
R['weeks'] = (E['forecast'][0].shape[0], E['forecast'][1].shape[0], len(P.ref))
R['parameters'] = sum(p.numel() for p in V.M[0].parameters())
pickle.dump(R, open(f'{out}/loss_{name}_{seed}.pkl', 'wb'))
print(name, seed, R['sets'], R['weeks'], R['parameters'], {k: np.round(100 * v.mean((0, 1)), 1).tolist() for k, v in R.items() if isinstance(k, tuple)}, flush=True)
