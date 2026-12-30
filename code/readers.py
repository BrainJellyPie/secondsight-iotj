"""Reports of the main comparison with other scoring rules, with misjudged sentences, and with imperfect meter data in the later weeks (Supplementary Tables S19, S23, and S24).

usage: python readers.py CACHE OUT population split"""
import sys, os, pickle, numpy as np
from core import *
from lineup import score, _hyper, _LF
from traits import features, ranks, truth, J, LAGS
from scipy.special import ndtr
cache, out, name, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
D = pickle.load(open(f'{cache}/main/main_{name}_{seed}.pkl', 'rb'))
rep = D['reports']; meth = [m for m in rep[0]['S']]
R = {}

def pick(c, M=50):
    a, b, g = int((c[1:] < c[0] - 1e-9).sum()), int((np.abs(c[1:] - c[0]) <= 1e-9).sum()), int((c[1:] > c[0] + 1e-9).sum())
    return _hyper(_LF, a, b, g, min(M, len(c)), 1)

# (1) other scoring rules; the weights come from the reference buildings in the training weeks
rng = np.random.default_rng(77 + seed)
g, w0, l0, L0 = pairs(P, P.ref, 20000, rng)
A0, A1 = P.T[g, w0], P.T[g, w0 + L0]
p = ((A0 & A1).sum(0) + 1) / (A0.sum(0) + 2)                                            # chance that a sentence true now is true later
r = np.clip(P.T[P.ref][:, :P.T1].mean((0, 1)), .003, .997)                              # share of other buildings for which it is true
W1 = -np.log(r)
W2 = np.log(p * (1 - r) / (r * (1 - p)))
for b in rep:
    h, w = b['h'], b['w']
    o = P.test[P.test != h]; ix = np.r_[h, o]
    for m in meth:
        S = b['S'][m]
        q = []
        for l in LAGS:
            A = P.T[ix, w + l][:, S]
            q.append([pick(A.sum(1)), pick(A @ W1[S]), pick(A @ W2[S]), pick(A.all(1).astype(float)), pick((A.sum(1) >= 4).astype(float))])
        R.setdefault(('rule', m), []).append(np.mean(q, 0))

# (2) judgments that miss near the threshold: an error is added to every normal score
SIG = (.1, .2, .3, .5, .8)
wrong = {s: [] for s in SIG}
for b in rep:
    h, w = b['h'], b['w']
    o = P.test[P.test != h]; ix = np.r_[h, o]
    rr = np.random.default_rng(h * 1000 + w)
    e = {l: rr.standard_normal((3, len(ix), J)).astype(np.float32) for l in LAGS}
    v = {m: np.zeros(len(SIG)) for m in meth}
    for l in LAGS:
        for k in range(3):
            for i, s in enumerate(SIG):
                T = truth(ndtr(P.Z[ix, w + l] + s * e[l][k]))
                if k == 0:
                    wrong[s].append([(T[:, b['S'][m]] != P.T[ix, w + l][:, b['S'][m]]).mean() for m in ('SecondSight', 'Track record')])
                for m in meth:
                    v[m][i] += pick(T[:, b['S'][m]].sum(1)) / 12
    for m in meth:
        R.setdefault(('near', m), []).append(v[m])
R['wrong'] = {s: np.mean(v, 0) for s, v in wrong.items()}

# (3) imperfect meter data in the later weeks of all buildings
raw = np.load(f'{cache}/pop/{name}.npz')['X'].astype(np.float32)
N, Wk, _ = raw.shape
flat = raw.reshape(N, -1)
def lost(q, rr, run=6):
    """a share q of the hours is lost in runs of six hours and filled by linear interpolation"""
    X = flat.copy(); T_ = X.shape[1]; bl = T_ // run
    miss = np.repeat(rr.random((N, bl + 1)) < q, run, 1)[:, :T_]
    t = np.arange(T_)
    for i in range(N):
        k = miss[i]
        X[i, k] = np.interp(t[k], t[~k], X[i, ~k])
    return X
def noisy(s, rr):
    return flat * np.clip(1 + s * rr.standard_normal(flat.shape, dtype=np.float32), 0, None)
COND = {('lost', .1): lambda r_: lost(.1, r_), ('lost', .3): lambda r_: lost(.3, r_), ('lost', .5): lambda r_: lost(.5, r_), ('noise', .1): lambda r_: noisy(.1, r_), ('noise', .2): lambda r_: noisy(.2, r_), ('noise', .3): lambda r_: noisy(.3, r_)}
for c, f in COND.items():
    F_ = features(f(np.random.default_rng(5 + seed)).reshape(N, Wk, 168))[:, 1:]
    T = truth(ranks(F_, P.ref))
    for b in rep:
        h, w = b['h'], b['w']; ix = np.r_[h, P.test[P.test != h]]
        for m in meth:
            R.setdefault((c, m), []).append(np.mean([pick(T[ix, w + l][:, b['S'][m]].sum(1)) for l in LAGS]))
    del F_, T
R = {k: (np.array(v) if isinstance(v, list) else v) for k, v in R.items()}
R['h'] = np.array([b['h'] for b in rep])
pickle.dump(R, open(f'{out}/readers_{name}_{seed}.pkl', 'wb'))
print(name, seed, {k[0]: np.round(v.mean(0), 3).tolist() for k, v in R.items() if isinstance(k, tuple) and k[1] == 'SecondSight'}, flush=True)
