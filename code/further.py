"""Further analyses with the reports of the main comparison. Parts: strongest (restricted claims), indep (loss by dependence), tariff (weights of the adviser), fresh (second report for the
same building), cap (test of the reports with a cap; needs the part dial of run_more.py).

usage: python further.py CACHE OUT part population split"""
import sys, os, pickle, numpy as np
cache, out, part, name, seed = sys.argv[1:5] + [int(sys.argv[5])]
from core import *
from writers import *
from lineup import score, compose, set_win, win_iid, _hyper, _LF, win_candidates
K, M = 5, 50
P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
D = pickle.load(open(f'{cache}/main/main_{name}_{seed}.pkl', 'rb'))
rep = D['reports']
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
sc = lambda S, h, w: [score(S, h, w + l, P.T, P.test, M) for l in LAGS]
R = {}


def pick(c, m=50):
    a, b, g = int((c[1:] < c[0] - 1e-9).sum()), int((np.abs(c[1:] - c[0]) <= 1e-9).sum()), int((c[1:] > c[0] + 1e-9).sum())
    return _hyper(_LF, a, b, g, min(m, len(c)), 1)


if part == 'strongest':
    V = SecondVisit(P)
    for b in rep[::4]:
        h, w = b['h'], b['w']
        on = np.flatnonzero(P.T[h, w])
        st = np.array([tight(P.U[h, w], j) for j in range(J)])
        st = st[P.T[h, w][st]]
        Tf, Tr = V.target(h, w, rg(h, w)), V.crowd(w)
        S = compose(st, Tf, Tr, K, J, M, 4, 2)                                            # strongest true claim about every trait
        R.setdefault('strongest', []).append(sc(S, h, w)), R.setdefault('free', []).append(sc(b['S']['SecondSight'], h, w))
        hv = on[(on // J) % 4 == 0]
        R.setdefault('half', []).append(sc(compose(hv, Tf, Tr, K, J, M, 4, 2), h, w))      # only claims about the upper or lower half
elif part == 'indep':
    for b in rep:
        h, w = b['h'], b['w']
        o = P.test[P.test != h]
        for m, S in b['S'].items():
            q = []
            for l in LAGS:
                A = P.T[o, w + l][:, S]
                C = int(P.T[h, w + l][S].sum())
                r_ = A.mean(0)
                d = np.array([1.])
                for x in r_:
                    d = np.convolve(d, [1 - x, x])
                c = A.sum(1)
                q.append((win_iid((c < C).mean(), (c == C).mean(), M), win_iid(d[:C].sum(), d[C], M)))
            R.setdefault(m, []).append(np.mean(q, 0))
elif part == 'tariff':
    import useful as uf
    for lam in (1., 2., 4.):
        for b in rep:
            for m, S in b['S'].items():
                x = uf.useful(P, b['h'], b['w'], S, lam)
                R.setdefault((lam, m), []).append(x[3:7])
elif part == 'fresh':
    V = SecondVisit(P)
    prev = {}
    for b in sorted(rep, key=lambda b: (b['h'], b['w'])):
        h, w = b['h'], b['w']
        S = b['S']['SecondSight']
        if h in prev:
            w1, S1 = prev[h]
            R.setdefault('same sentences', []).append(len(set(S) & set(S1)) / K)
            R.setdefault('same traits', []).append(len({s % J for s in S} & {s % J for s in S1}) / K)
            R.setdefault('weeks', []).append(w - w1)
            on = np.flatnonzero(P.T[h, w])
            on = on[~np.isin(on % J, [s % J for s in S1])]
            Tf, Tr = V.target(h, w, rg(h, w)), V.crowd(w)
            c = on[Tf[:, on].mean(0) > .35]
            S2 = compose(c if len(np.unique(c % J)) > K else on, Tf, Tr, K, J, M, 4, 2)
            R.setdefault('free', []).append(sc(S, h, w)), R.setdefault('new traits', []).append(sc(S2, h, w))
        else:
            prev[h] = (w, S)
elif part == 'cap':
    g, w0, l0, L0 = pairs(P, P.ref, 20000, np.random.default_rng(77 + seed))
    A0, A1 = P.T[g, w0], P.T[g, w0 + L0]
    p = ((A0 & A1).sum(0) + 1) / (A0.sum(0) + 2)
    r = np.clip(P.T[P.ref][:, :P.T1].mean((0, 1)), .003, .997)
    W2 = np.log(p * (1 - r) / (r * (1 - p)))
    d = pickle.load(open(f'{cache}/more/dial_{name}.pkl', 'rb'))
    for c in (.02, .05, .1, .2, .3, .5, 1.):
        for (h, w), S in zip(P.reports(100, 1), d['sets', c]):
            S = np.array(S[0][1:], int)
            ix = np.r_[h, P.test[P.test != h]]
            R.setdefault((c, 'count'), []).append(np.mean([pick(P.T[ix, w + l][:, S].sum(1)) for l in LAGS]))
            R.setdefault((c, 'likelihood'), []).append(np.mean([pick(P.T[ix, w + l][:, S] @ W2[S]) for l in LAGS]))
R = {k: np.array(v) for k, v in R.items()}
R['h'] = np.array([b['h'] for b in rep])
pickle.dump(R, open(f'{out}/{part}_{name}_{seed}.pkl', 'wb'))
print(part, name, seed, {str(k): np.round(v[..., 0].mean() if v.ndim == 3 else v.mean(0), 3).tolist() for k, v in R.items() if k != 'h' and (part != 'indep' and part != 'tariff' or str(k).find('Second') >= 0 or str(k).find('Querier') >= 0 or str(k).find('Track') >= 0)}, flush=True)
