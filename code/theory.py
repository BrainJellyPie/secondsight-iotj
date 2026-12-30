"""Gaussian model of Fig. 4(a) and Supplementary Table S1: identification rate of k independent sentences, with a check by simulation.

A sentence is still true for its building with probability p and true for another building with probability q.
usage: python theory.py OUT.npz"""
import sys, numpy as np
from scipy.stats import binom, norm
from lineup import win_iid


def win(p, q, k, M):
    v = np.arange(k + 1)
    f, g = binom.pmf(v, k, p), binom.pmf(v, k, q)
    a = np.r_[0, np.cumsum(g)[:-1]]
    return float(sum(f[i] * win_iid(a[i], g[i], M) for i in v))


def keep(rho, z, c):
    """P(the trait still exceeds c | it stands at z now) when present and future normal scores have correlation rho"""
    return norm.sf((c - rho * z) / np.sqrt(1 - rho ** 2))


def kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


if __name__ == '__main__':
    r = np.random.default_rng(0)
    print('horoscope line, p = q: win rate x M =', [round(win(x, x, k, M) * M, 12) for x in (.2, .5, .9) for k in (1, 5, 10) for M in (10, 50)])
    for p, q, k, M in ((.85, .37, 5, 50), (.6, .2, 5, 50), (.9, .5, 8, 20)):
        t, s = r.binomial(k, p, 200000), r.binomial(k, q, (200000, M - 1))
        g = (s > t[:, None]).any(1)
        e = (s == t[:, None]).sum(1)
        print((p, q, k, M), 'exact', round(win(p, q, k, M), 4), 'simulated', round(float(np.where(g, 0, 1 / (1 + e)).mean()), 4), 'Fano bound', round(min(1, (k * kl(p, q) + np.log(2)) / np.log(M)), 3))
    P, Q = np.linspace(.01, .99, 99), np.linspace(.01, .99, 99)
    plane = np.array([[win(p, q, 5, 50) for q in Q] for p in P])
    rho, qs = np.linspace(.3, .99, 70), np.exp(np.linspace(np.log(.01), np.log(.8), 90))
    z = norm.isf(.05)                                                                    # the trait stands at the 95th percentile this week
    S = {k: np.array([[win(keep(a, z, norm.isf(q)), q, k, 50) for a in rho] for q in qs]) for k in (1, 3, 5, 10)}
    ridge = {k: qs[S[k].argmax(0)] for k in S}
    allowed = {k: qs[np.where(qs[:, None] >= .05, S[k], -1).argmax(0)] for k in S}       # a sentence must be true now, so it cannot claim more than the present rank
    print('best claimed share at correlation .5 .7 .8 .9 .95, true now:', {k: [round(float(np.interp(x, rho, allowed[k])), 3) for x in (.5, .7, .8, .9, .95)] for k in S})
    K = np.arange(1, 16)
    bound = {(p, q): [(win(p, q, k, 50), min(1, (k * kl(p, q) + np.log(2)) / np.log(50))) for k in K] for p, q in ((.85, .37), (.6, .2))}
    np.savez(sys.argv[1], P=P, Q=Q, plane=plane, rho=rho, qs=qs, K=K, **{f'S{k}': S[k] for k in S}, **{f'ridge{k}': allowed[k] for k in S}, b1=np.array(bound[.85, .37]), b2=np.array(bound[.6, .2]))
