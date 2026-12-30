"""Experiments with new reports. Parts: ablate (versions of SecondSight), length (number of sentences), history (past weeks), library (reference buildings), transfer (forecast model from
another population), lookalike (most similar buildings), nolevel (without the total use), dial (cap on the predicted rate).

usage: python run_more.py CACHE OUT part [population ...]"""
import sys, os, time, pickle, numpy as np
from core import *
from writers import *
from lineup import score, compose, set_win

cache, out, part = sys.argv[1:4]
ALL = ['uci', 'bdg_electricity', 'bdg_chilledwater', 'bdg_steam', 'london', 'swiss', 'spain', 'denmark']
pops = sys.argv[4:] or ALL
K, M = 5, 50
sc = lambda P, S, h, w, pool=None, m=M: [score(S, h, w + l, P.T, P.test if pool is None else pool, m) for l in LAGS]
rg = lambda h, w: np.random.default_rng(h * 1000 + w)


def dump(name, o):
    pickle.dump(o, open(f'{out}/{part}_{name}.pkl', 'wb'))
    print(part, name, {k: round(float(np.mean([np.mean(np.array(v)[..., 0]) for v in ([o[k]] if not isinstance(o[k], dict) else o[k].values())])), 3) for k in o if k != 'meta'}, flush=True)


def ablate(name, seeds=(0, 1, 2)):
    C = {'Full': {}, 'No second visit': dict(now=True, strangers='real'), 'No line-up': dict(lineup=False), 'Real strangers only': dict(strangers='real'), 'Independent surprises': dict(joint=False), 'Greedy search': dict(beam=1, swaps=0)}
    R = {c: {} for c in C}
    R['No learned correction'], R['No history'] = {}, {}
    for s in seeds:
        P = Pop(f'{cache}/pop/{name}.npz', seed=s)
        V = SecondVisit(P)
        rep = P.reports(150, 2)[::4]                                                     # every fourth report of the main comparison
        for c, kw in C.items():
            R[c][s] = [sc(P, second_sight(P, V, h, w, K, rg(h, w), **kw), h, w) for h, w in rep]
        V.cache.clear()
        V2 = SecondVisit(P, mlp=False)
        R['No learned correction'][s] = [sc(P, second_sight(P, V2, h, w, K, rg(h, w)), h, w) for h, w in rep]
        P0 = Pop(f'{cache}/pop/{name}.npz', seed=s, hist=0)
        V0 = SecondVisit(P0)
        R['No history'][s] = [sc(P0, second_sight(P0, V0, h, w, K, rg(h, w)), h, w) for h, w in rep]
        R['meta'] = R.get('meta', {})
        R['meta'][s] = rep
    dump(name, R)


def length(name, seeds=(0,)):
    """Number of sentences k. The compared methods select the same number. In this experiment, the Selection network is trained for 2,500 steps for each k."""
    R = {}
    for s in seeds:
        P = Pop(f'{cache}/pop/{name}.npz', seed=s)
        V, sh = SecondVisit(P), Shared(P)
        lev = pickle.load(open(f'{cache}/main/main_{name}_{s}.pkl', 'rb'))['levels']
        rep = P.reports(100, 1)
        for k in (1, 2, 3, 5, 7, 10):
            nets = {'Speaker network': fit_net(P, 'speaker', k=k, its=2500, seed=s)}
            for h, w in rep:
                O = write_all(P, sh, h, w, k, rg(h, w), nets, which=())
                for m in ('Track record', 'Anchors', 'Speaker network', 'Utility letter', 'SHAP', 'Diverse extremes'):
                    R.setdefault((m, k), []).append(sc(P, O[m if m in O else f'{m}|{lev[m][0]}'], h, w))
                R.setdefault(('SecondSight', k), []).append(sc(P, second_sight(P, V, h, w, k, rg(h, w)), h, w))
    dump(name, R)


def history_(name):
    R = {}
    for hh in (0, 1, 2, 4, 8, 16):
        P = Pop(f'{cache}/pop/{name}.npz', seed=0, hist=hh)
        V, sh = SecondVisit(P), Shared(P)
        for h, w in P.reports(100, 1):
            R.setdefault(('SecondSight', hh), []).append(sc(P, second_sight(P, V, h, w, K, rg(h, w)), h, w))
            O = write_all(P, sh, h, w, K, rg(h, w), None, which=())
            for m in ('Track record', 'Anchors'):
                R.setdefault((m, hh), []).append(sc(P, O[m], h, w))
    dump(name, R)


def library(name):
    """Number of reference buildings. Reports and tests rank the buildings among the same small reference group; the test buildings are the same."""
    R = {}
    full = Pop(f'{cache}/pop/{name}.npz', seed=0)
    for n in (25, 50, 100, 200, 400):
        if n > len(full.ref):
            continue
        P = Pop(f'{cache}/pop/{name}.npz', seed=0, nref=n)
        V, sh = SecondVisit(P), Shared(P)
        for h, w in full.reports(100, 1):
            R.setdefault(('SecondSight', n), []).append(sc(P, second_sight(P, V, h, w, K, rg(h, w)), h, w))
            O = write_all(P, sh, h, w, K, rg(h, w), None, which=())
            for m in ('Track record', 'Anchors'):
                R.setdefault((m, n), []).append(sc(P, O[m], h, w))
    dump(name, R)


def transfer():
    """Forecast model trained with one population, reports written for another one, whose reference buildings provide only their current states."""
    Ps = {n: Pop(f'{cache}/pop/{n}.npz', seed=0) for n in ALL}
    Vs = {n: SecondVisit(Ps[n]) for n in ALL}
    R = {}
    for b in ALL:
        P = Ps[b]
        for a in ALL:
            V = Vs[a]
            V.P, V.cache = P, {}
            R[a, b] = [sc(P, second_sight(P, V, h, w, K, rg(h, w)), h, w) for h, w in P.reports(60, 1)]
        print(b, {a: round(np.mean(np.array(R[a, b])[..., 0]), 3) for a in ALL}, flush=True)
    dump('all', R)


def lookalike(name, seeds=(0, 1, 2)):
    """The 49 other buildings are the test buildings whose past weeks resemble the target most. "aimed" simulates only similar reference buildings as other buildings."""
    R = {}
    for s in seeds:
        P = Pop(f'{cache}/pop/{name}.npz', seed=s)
        V = SecondVisit(P)
        main = pickle.load(open(f'{cache}/main/main_{name}_{s}.pkl', 'rb'))
        for b in main['reports'][::4]:
            h, w = b['h'], b['w']
            d = lambda g: ((P.hm[g, w] - P.hm[h, w]) ** 2).sum(1)
            o = P.test[P.test != h]
            pool = np.r_[h, o[np.argsort(d(o))[:M - 1]]]
            for m, S in b['S'].items():
                R.setdefault(m, []).append(sc(P, S, h, w, pool))
            near = P.ref[np.argsort(d(P.ref))[:max(60, len(P.ref) // 5)]]
            Tr = truth(ndtr(V.visits(P.state(near, np.full(len(near), w)), rg(h, w), 24))).astype(np.uint8)
            R.setdefault('SecondSight, aimed', []).append(sc(P, second_sight(P, V, h, w, K, rg(h, w), Tr=np.asfortranarray(Tr)), h, w, pool))
    dump(name, R)


def dial(name):
    """Cap c on the predicted identification rate: the sentences are exchanged one after the other until the predicted rate does not exceed the cap."""
    P = Pop(f'{cache}/pop/{name}.npz', seed=0)
    V = SecondVisit(P)
    R = {}
    for h, w in P.reports(100, 1):
        on = np.flatnonzero(P.T[h, w])
        Tf = V.target(h, w, rg(h, w))
        Tr = V.crowd(w)
        cand = on[Tf[:, on].mean(0) > .6]                                                # sentences that will probably last
        cand = cand if len(np.unique(cand % J)) > K else on
        for c in (.02, .05, .1, .2, .3, .5, 1.):
            r = rg(h, w)
            S = compose(cand, Tf, Tr, K, J, M, 4, 2) if c == 1. else capped(cand, Tf, Tr, c, r)
            R.setdefault(('dial', c), []).append(sc(P, S, h, w))
            R.setdefault(('sets', c), []).append([[0, *S]])
    pickle.dump(R, open(f'{out}/dial_{name}.pkl', 'wb'))
    print('dial', name, {c: np.round(np.array(R['dial', c]).mean((0, 1)), 3).tolist() for c in (.02, .05, .1, .2, .3, .5, 1.)}, flush=True)


def nolevel(name):
    """No method may use the total use, the most frequent trait."""
    P = Pop(f'{cache}/pop/{name}.npz', seed=0)
    P.T[:, :, np.arange(8 * J) % J == 0] = False                                         # such sentences count as false, so that no writer can choose them
    V, sh = SecondVisit(P), Shared(P)
    sh.fix = [j for j in sh.fix if j]
    lev = pickle.load(open(f'{cache}/main/main_{name}_0.pkl', 'rb'))['levels']
    nets = {'Querier network': fit_net(P, 'sequential', seed=0), 'Speaker network': fit_net(P, 'speaker', seed=0)}
    R = {}
    for h, w in P.reports(100, 1):
        O = write_all(P, sh, h, w, K, rg(h, w), nets, which=(), ban=(0,))
        O = {m.split('|')[0]: S for m, S in O.items() if '|' not in m or lev[m.split('|')[0]][0] == int(m.split('|')[1])}
        O['SecondSight'] = second_sight(P, V, h, w, K, rg(h, w))
        for m, S in O.items():
            assert all(s % J for s in S)
            R.setdefault(m, []).append(sc(P, S, h, w))
    dump(name, R)


def capped(cand, Tf, Tr, c, r):
    from lineup import win_candidates
    S = compose(cand, Tf, Tr, K, J, M, 1, 0)
    best = None
    for _ in range(6):
        for i in r.permutation(K):
            Q = S[:i] + S[i + 1:]
            C = cand[~np.isin(cand % J, [s % J for s in Q])]
            p = win_candidates(Tf[:, Q].sum(1).astype(np.int64), Tf, Tr[:, Q].sum(1).astype(np.int64), Tr, C.astype(np.int64), M, K)
            ok = p <= c
            j = int(np.where(ok, p, -1).argmax()) if ok.any() else int(p.argmin())
            S = Q[:i] + [int(C[j])] + Q[i:]
        best = p[j]
        if best <= c:
            break
    return S


if __name__ == '__main__':
    os.makedirs(out, exist_ok=True)
    f = {'ablate': ablate, 'length': length, 'history': history_, 'library': library, 'lookalike': lookalike, 'dial': dial, 'nolevel': nolevel}
    if part == 'transfer':                                                               # all populations together
        transfer()
    else:
        for n in pops:
            if not os.path.exists(f'{out}/{part}_{n}.pkl'):
                f[part](n)
