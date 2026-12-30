"""Versions of SecondSight and further comparisons. Parts: evidence (four assumptions about the later weeks x two ways to select the sentences), full (search with all 48 traits),
capsave (saving with a cap; needs the part dial of run_more.py), strong (Sequential network with more training), length1 ... length10 (Sequential network with other numbers of sentences),
site (one site of the large buildings; the population is the name of the site).

usage: python versions.py CACHE OUT part population split"""
import sys, os, pickle, numpy as np
cache, out, part, name, seed = sys.argv[1:5] + [int(sys.argv[5])]
from core import *
from writers import *
from lineup import score, compose, set_win, win_iid, _hyper, _LF, win_candidates
from traits import NAMES, IX
K, M = 5, 50
R = {}
if part == 'site':                                                                       # the main comparison with the electricity meters of one site
    import run_main
    os.makedirs(f'{out}/gpop/pop', exist_ok=True), os.makedirs(f'{out}/site', exist_ok=True)
    d = np.load(f'{cache}/pop/bdg_electricity.npz')
    np.savez(f'{out}/gpop/pop/site-{name}.npz', X=d['X'][d['site'] == name])
    run_main.main(f'{out}/gpop', f'{out}/site', f'site-{name}', seed)
    sys.exit()

P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
D = pickle.load(open(f'{cache}/main/main_{name}_{seed}.pkl', 'rb'))
rep = D['reports']
rg = lambda h, w: np.random.default_rng(h * 1000 + w)
sc = lambda S, h, w: [score(S, h, w + l, P.T, P.test, M) for l in LAGS]


def single(on, Tf, Tr, last=False):
    p = Tf[:, on].mean(0)
    s = np.full(8 * J, -1e9)
    s[on] = p - 1e-3 * Tr[:, on].mean(0) if last else p * np.log((p + .01) / (Tr[:, on].mean(0) + .01))
    return top_sentences(s, K)


def joint(on, Tf, Tr):
    p = Tf[:, on].mean(0)
    c = on[p > .35]
    return compose(c if len(np.unique(c % J)) > K else on, Tf.astype(np.uint8), Tr, K, J, M, 4, 2)


# traits that say nearly the same thing to a customer
SAME = [['hour-to-hour spread', 'typical step', 'echo after 1 h', 'largest jump', 'largest drop'], ['quietest hour level', 'low tide level', 'near-silent hours'], ['peak level', 'skewness'],
        ['day-to-day likeness', 'echo after 24 h'], ['centre of the day', 'evening / morning']]
GR = np.arange(J)
for g in SAME:
    GR[[IX[n] for n in g]] = IX[g[0]]


def joint_groups(on, Tf, Tr, beam=4, swaps=2):
    """the same search, with at most one sentence for every group of traits with the same meaning"""
    p = Tf[:, on].mean(0)
    c = on[p > .35]
    c = c if len(np.unique(GR[c % J])) > K else on
    Tf, Tr = np.asfortranarray(Tf, dtype=np.uint8), np.asfortranarray(Tr, dtype=np.uint8)
    ms = np.unique(np.linspace(6, M, K).astype(int))
    fr = lambda C, S: C[~np.isin(GR[C % J], [GR[s % J] for s in S])]
    B = [((), np.zeros(len(Tf), np.int64), np.zeros(len(Tr), np.int64), 0.)]
    for i in range(K):
        N = {}
        for S, cf, cr, _ in B:
            C = fr(c, S)
            q = win_candidates(cf, Tf, cr, Tr, C, int(ms[i]), i + 1)
            for a in np.argsort(-q, kind='stable')[:beam]:
                key = tuple(sorted(S + (int(C[a]),)))
                if key not in N:
                    N[key] = (S + (int(C[a]),), cf + Tf[:, C[a]], cr + Tr[:, C[a]], q[a])
        B = sorted(N.values(), key=lambda t: -t[3])[:beam]
    best, bw = None, -1
    for S, _, _, _ in B[:2]:
        S = list(S)
        for _ in range(swaps):
            old = list(S)
            for i in range(K):
                r_ = S[:i] + S[i + 1:]
                C = fr(c, r_)
                q = win_candidates(Tf[:, r_].sum(1).astype(np.int64), Tf, Tr[:, r_].sum(1).astype(np.int64), Tr, C, M, K)
                S = r_[:i] + [int(C[q.argmax()])] + r_[i:]
                w_ = q.max()
            if S == old:
                break
        if w_ > bw:
            best, bw = S, w_
    return best


if part == 'evidence':
    # what is known about later weeks (rows) x how the sentences are selected (columns)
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
    An = {}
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
            R.setdefault((k, 'single'), []).append(sc(single(on, a, c), h, w))
            R.setdefault((k, 'joint'), []).append(sc(joint(on, a, c), h, w))
        a, c = E['forecast']
        R.setdefault('lasting', []).append(sc(single(on, a, c, True), h, w))              # the five sentences that are most likely to stay true
        S = joint_groups(on, a, c)
        R.setdefault('groups', []).append(sc(S, h, w))
        R.setdefault('groups all', []).append([len(set(GR[[s % J for s in b['S']['SecondSight']]])) < K])
elif part == 'full':
    # a search with all 48 scores, scored by the likelihood of the forecast model against that of the population; and how many other buildings fit all five sentences
    V = SecondVisit(P)
    tr = P.Z[P.ref][:, :P.T1].reshape(-1, J)
    C0 = np.cov(tr.T) + .1 * np.eye(J)
    i0, l0, m0 = np.linalg.inv(C0), np.linalg.slogdet(C0)[1], tr.mean(0)
    Q = []
    for l in range(4):
        e = V.E[V.L == l]
        c = np.cov(e.T) + .1 * np.eye(J)
        Q.append((np.linalg.inv(c), e.mean(0)))
    for b in rep:
        h, w = b['h'], b['w']
        o = P.test[P.test != h]
        ix = np.r_[h, o]
        pr = V.predict(P.state(h, w))
        v = []
        for l, L in enumerate(LAGS):
            mu, sd = pr[l][0][0], np.exp(pr[l][1][0])
            z = P.Z[ix, w + L]
            e = (z - mu) / sd - Q[l][1]
            s = -.5 * np.einsum('ij,jk,ik->i', e, Q[l][0], e) + .5 * np.einsum('ij,jk,ik->i', z - m0, i0, z - m0)
            v.append(_hyper(_LF, int((s[1:] < s[0]).sum()), int((s[1:] == s[0]).sum()), int((s[1:] > s[0]).sum()), min(M, len(ix)), 1))
        R.setdefault('full', []).append(v)
        for m in ('SecondSight', 'Querier network', 'Utility letter', 'Weekly change'):
            S = b['S'][m]
            R.setdefault(('fit now', m), []).append(P.T[P.ref, w][:, S].all(1).mean())
            R.setdefault(('fit later', m), []).append(np.mean([P.T[o, w + L][:, S].all(1).mean() for L in LAGS]))
elif part == 'capsave':
    import useful as uf
    d = pickle.load(open(f'{cache}/more/dial_{name}.pkl', 'rb'))
    for c in (.02, .05, .1, .2, .3, .5, 1.):
        for (h, w), S in zip(P.reports(100, 1), d['sets', c]):
            S = [int(s) for s in S[0][1:]]
            R.setdefault(c, []).append(uf.useful(P, h, w, S)[3:7] + [np.mean([score(S, h, w + l, P.T, P.test, M)[0] for l in LAGS])])
elif part == 'strong':
    # the sequential network with more training: three networks on two thirds of the reference buildings each, 49 other buildings, twice the steps; their scores are averaged
    nets = []
    for i in range(3):
        P.folds = P.folds[1:] + P.folds[:1]
        nets.append(fit_net(P, 'sequential', seed=seed + 100 * i, m=49, its=8000, every=400))
    for b in rep:
        h, w = b['h'], b['w']
        x, t = torch.tensor(P.state(h, w))[None], torch.tensor(P.T[h, w])[None]
        a, S = torch.zeros(1, 8 * J), []
        with torch.no_grad():
            for _ in range(K):
                q = sum(torch.log_softmax(n(x, a).masked_fill(~t, -1e4), 1) for n in nets)
                q[0, [s for s in range(8 * J) if s % J in {u % J for u in S}]] = -1e9
                S.append(int(q.argmax()))
                a[0, S[-1]] = 1
        R.setdefault('strong', []).append(sc(S, h, w))
        R.setdefault('single net', []).append(sc(ask(nets[0], P, h, w, K), h, w))
    R['val'] = np.array([n.val for n in nets])
elif part.startswith('length'):
    k = int(part[6:])
    net = fit_net(P, 'sequential', k=k, seed=seed)
    for h, w in P.reports(100, 1):
        R.setdefault('sequential', []).append(sc(ask(net, P, h, w, k), h, w))
R = {k: np.array(v) for k, v in R.items()}
R['h'] = np.array([b['h'] for b in rep])
pickle.dump(R, open(f'{out}/{part}_{name}_{seed}.pkl', 'wb'))
print(part, name, seed, {str(k): (np.round(v[..., 0].mean(), 3) if v.ndim == 3 else np.round(v.mean(0), 3).tolist()) for k, v in R.items() if k != 'h'}, flush=True)
