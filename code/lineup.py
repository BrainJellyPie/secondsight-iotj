"""The test in closed form: the probability that a program that counts true sentences picks the right building out of M.

If another building has fewer than v true sentences with probability a and exactly v with probability b, and ties are broken at random,
    P(win | target scores v) = sum_j C(M-1, j) b^j a^(M-1-j) / (1 + j) = ((a + b)^M - a^M) / (M b).
If the other buildings are taken without replacement from a finite group, the same expectation is a hypergeometric sum."""
import numpy as np
from math import lgamma
from numba import njit, prange

_LF = np.array([lgamma(i + 1) for i in range(200000)])


@njit(cache=True)
def win_iid(a, b, M):
    if b < 1e-12:
        return a ** (M - 1)
    return ((a + b) ** M - a ** M) / (M * b)


@njit(cache=True, parallel=False)
def win_candidates(cf, Tf, cr, Tr, cand, M, k1):
    """cf (S,), cr (R,): sentences already true; Tf (S, n), Tr (R, n): truth tables; cand: columns to try. k1 = largest possible count."""
    S, R, n = Tf.shape[0], Tr.shape[0], len(cand)
    out = np.empty(n)
    for i in range(n):
        c = cand[i]
        hf = np.zeros(k1 + 2)
        hr = np.zeros(k1 + 2)
        for s in range(S):
            hf[cf[s] + Tf[s, c]] += 1
        for r in range(R):
            hr[cr[r] + Tr[r, c]] += 1
        a = 0.
        w = 0.
        for v in range(k1 + 2):
            b = hr[v] / R
            if hf[v] > 0:
                w += hf[v] / S * win_iid(a, b, M)
            a += b
        out[i] = w
    return out


def set_win(Tf, Tr, S, M):
    """Identification rate of a fixed set S of sentences for two tables of truth values (target, other buildings)."""
    S = list(S)
    Tf, Tr = Tf.astype(np.uint8), Tr
    z = np.zeros((Tf.shape[0], 1), np.uint8), np.zeros((Tr.shape[0], 1), np.uint8)
    return float(win_candidates(Tf[:, S].sum(1).astype(np.int64), z[0], Tr[:, S].sum(1).astype(np.int64), z[1], np.zeros(1, np.int64), M, len(S))[0])


def compose(cand, Tf, Tr, k, J, M=50, beam=6, swaps=3, grow=True):
    """Search for the set of k sentences about different traits with the highest identification rate: partial sets grow by one sentence, then single sentences are exchanged."""
    cand = np.asarray(cand, np.int64)
    Tf, Tr = np.asfortranarray(Tf, dtype=np.uint8), np.asfortranarray(Tr, dtype=np.uint8)
    ms = np.unique(np.linspace(6, M, k).astype(int)) if (k > 1 and grow) else np.array([M])
    B = [((), np.zeros(Tf.shape[0], np.int64), np.zeros(Tr.shape[0], np.int64), 0.)]
    for i in range(k):
        N = {}
        for S, cf, cr, _ in B:
            used = np.array([s % J for s in S], np.int64)
            C = cand[~np.isin(cand % J, used)]
            if len(C) == 0:
                continue
            p = win_candidates(cf, Tf, cr, Tr, C, int(ms[min(i, len(ms) - 1)]), i + 1)
            for a in np.argsort(-p, kind='stable')[:beam]:
                key = tuple(sorted(S + (int(C[a]),)))
                if key not in N:
                    N[key] = (S + (int(C[a]),), cf + Tf[:, C[a]], cr + Tr[:, C[a]], p[a])
        if not N:
            break
        B = sorted(N.values(), key=lambda t: -t[3])[:beam]
    best, bw = None, -1.
    for S, _, _, _ in B[:1 if swaps == 0 else 2]:
        S = list(S)
        w = -1.
        for _ in range(swaps):
            old = list(S)
            for i in range(len(S)):
                R = S[:i] + S[i + 1:]
                C = cand[~np.isin(cand % J, np.array([s % J for s in R], np.int64))]
                p = win_candidates(Tf[:, R].sum(1).astype(np.int64), Tf, Tr[:, R].sum(1).astype(np.int64), Tr, C, M, k)
                S = R[:i] + [int(C[p.argmax()])] + R[i:]
                w = p.max()
            if S == old:
                break
        if swaps == 0:
            w = 1.
        if w > bw:
            best, bw = S, w
    return best


@njit(cache=True)
def _hyper(lf, nlt, neq, ngt, M, top):
    """P(target is among the `top` highest counts) if M-1 other buildings are taken without replacement and ties are broken at random."""
    N = nlt + neq + ngt
    d = M - 1
    tot = lf[N] - lf[d] - lf[N - d]
    p = 0.
    for g in range(0, min(ngt, top - 1, d) + 1):
        for e in range(0, min(neq, d - g) + 1):
            l = d - g - e
            if l > nlt:
                continue
            lp = lf[ngt] - lf[g] - lf[ngt - g] + lf[neq] - lf[e] - lf[neq - e] + lf[nlt] - lf[l] - lf[nlt - l] - tot
            p += np.exp(lp) * min(1., (top - g) / (e + 1.))
    return p


def score(S, h, wv, T, pool, M=50, flip=None, weights=None):
    """Test of report S about building h in week wv. pool: possible other buildings (h is removed). Returns the identification rate, the probability of being among the
    five highest counts, the share of sentences still true for h, and the share true for another building."""
    o = pool[pool != h]
    A = T[np.r_[h, o], wv][:, S]
    if flip is not None:
        A = A ^ flip
    c = A.sum(1) if weights is None else np.round(A @ weights, 6)
    a, b, g = int((c[1:] < c[0]).sum()), int((c[1:] == c[0]).sum()), int((c[1:] > c[0]).sum())
    m = min(M, len(o) + 1)
    return _hyper(_LF, a, b, g, m, 1), _hyper(_LF, a, b, g, m, 5), A[0].mean(), A[1:].mean()
