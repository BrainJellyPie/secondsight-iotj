"""Random split of a population, forecast model, simulated later weeks, and the networks among the compared methods.

Buildings are split at random into reference (half) and test (half). Models see only reference buildings and only weeks before the first report week."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.special import ndtr, ndtri
from traits import features, ranks, truth, J, LV, LAGS

torch.set_num_threads(int(os.environ.get('NT', 2)))
H = 8                                                                                   # past weeks the writer can look back on


class Pop:
    def __init__(s, path, seed=0, hist=H, nref=None, npool=None):
        d = np.load(path, allow_pickle=False)
        s.name, s.seed, s.X, s.hist = os.path.basename(path)[:-4], seed, d['X'], hist
        s.meta = {k: d[k] for k in d.files if k != 'X'}
        c = path[:-4] + '_F.npy'
        if not os.path.exists(c):
            t = f'{c[:-4]}_{os.getpid()}.npy'                                           # complete file under its final name, also if several processes start together
            np.save(t, features(s.X)), os.replace(t, c)
        F_ = np.load(c)[:, 1:]                                                          # the first week has no "since last week"
        s.X = s.X[:, 1:]
        N, W, _ = F_.shape
        s.rng = np.random.default_rng(seed)
        p = s.rng.permutation(N)
        s.ref, s.test = p[:N // 2], p[N // 2:]
        if nref:
            s.ref = s.ref[:nref]
        s.T1 = max(W // 2, W - max(LAGS) - 20)                                          # training weeks are [0, T1); report weeks are [T1, W - 26)
        s.W, s.N = W, N
        s.U = ranks(F_, s.ref)
        s.Z = ndtri(s.U).astype(np.float32)
        s.T = truth(s.U)
        s.hm, s.hs = history(s.Z, hist)
        q = s.rng.permutation(len(s.ref))
        s.folds = [s.ref[q[i::3]] for i in range(3)]
        s._str = {}

    def state(s, h, w):
        return np.concatenate([s.Z[h, w], s.hm[h, w], s.hs[h, w]], -1)

    def reports(s, nh=150, nq=2, seed=None):
        r = np.random.default_rng(1000 + s.seed if seed is None else seed)
        hs = r.permutation(s.test)[:nh]
        return [(int(h), int(w)) for h in hs for w in np.sort(r.choice(np.arange(s.T1, s.W - max(LAGS)), nq, replace=False))]

    def strangers(s, w):
        """Truth of the sentences for the reference buildings in the last twelve weeks (what the compared methods know about other buildings)."""
        if w not in s._str:
            s._str[w] = np.asfortranarray(s.T[s.ref][:, max(w - 11, 0):w + 1].reshape(-1, 8 * J))
        return s._str[w]


def history(Z, h):
    """Mean and spread of every trait over the current week and the h weeks before it."""
    if h == 0:
        return Z.copy(), np.zeros_like(Z)
    c, c2 = np.cumsum(np.pad(Z, ((0, 0), (1, 0), (0, 0))), 1, dtype=np.float64), np.cumsum(np.pad(Z ** 2, ((0, 0), (1, 0), (0, 0))), 1, dtype=np.float64)
    W = Z.shape[1]
    a = np.maximum(np.arange(W) - h, 0)
    n = (np.arange(W) + 1 - a)[None, :, None]
    m = (c[:, 1:] - c[:, a]) / n
    v = (c2[:, 1:] - c2[:, a]) / n - m ** 2
    return m.astype(np.float32), np.sqrt(np.clip(v, 0, None)).astype(np.float32)


class Visit(nn.Module):
    """Center and log scale of every score l weeks later: a weighted mixture for each horizon and trait plus a small correction by a shared network."""

    def __init__(s, w=96, drop=.3, mlp=True):
        super().__init__()
        L = len(LAGS)
        s.a, s.b, s.v = nn.Parameter(torch.full((L, J), .25)), nn.Parameter(torch.full((L, J), .45)), nn.Parameter(torch.full((L, J), -.3))
        s.g = nn.Parameter(torch.zeros(L, J))
        s.n = nn.Sequential(nn.Linear(3 * J + L, w), nn.SiLU(), nn.Dropout(drop), nn.Linear(w, 2 * J))
        nn.init.zeros_(s.n[3].weight), nn.init.zeros_(s.n[3].bias)
        s.mlp = mlp

    def forward(s, x, l):
        z, m, sd = x[:, :J], x[:, J:2 * J], x[:, 2 * J:]
        mu, lv = s.a[l] * z + s.b[l] * m, s.v[l] + s.g[l] * sd
        if s.mlp:
            d, e = s.n(torch.cat([x, F.one_hot(l, len(LAGS)).float()], 1)).chunk(2, -1)
            mu, lv = mu + d, lv + .5 * torch.tanh(e)
        return mu, lv.clamp(-3, 1)


def pairs(P, homes, n, rng):
    l = rng.integers(0, len(LAGS), n)
    L = np.array(LAGS)[l]
    lo = min(P.hist, 4)
    w = lo + (rng.random(n) * (P.T1 - L - lo)).astype(int)
    g = rng.choice(homes, n)
    return g, w, l, L


class SecondVisit:
    """Three cross-fitted forecast models; their errors on the reference buildings that they have not seen are kept as vectors of all traits."""

    def __init__(s, P, its=1500, seed=0, mlp=True, **k):
        s.P, s.M, s.bank = P, [], []
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        for i in range(3):
            tr = np.concatenate([P.folds[j] for j in range(3) if j != i])
            m = Visit(mlp=mlp, **k)
            o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=3e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, its)
            for _ in range(its):
                g, w, l, L = pairs(P, tr, 256, rng)
                mu, lv = m(torch.tensor(P.state(g, w)), torch.tensor(l))
                loss = (.5 * (torch.tensor(P.Z[g, w + L]) - mu) ** 2 * torch.exp(-2 * lv) + lv).mean()
                o.zero_grad(), loss.backward(), o.step(), sch.step()
            m.eval()
            s.M.append(m)
            g, w, l, L = pairs(P, P.folds[i], 1600, rng)
            with torch.no_grad():
                mu, lv = m(torch.tensor(P.state(g, w)), torch.tensor(l))
            e = (P.Z[g, w + L] - mu.numpy()) / np.exp(lv.numpy())
            s.bank.append((e, l))
        s.E, s.L = [np.concatenate([b[i] for b in s.bank]) for i in range(2)]
        s.cache = {}

    def predict(s, x):
        x = torch.tensor(np.atleast_2d(x))
        out = []
        with torch.no_grad():
            for l in range(len(LAGS)):
                q = [m(x, torch.full((len(x),), l)) for m in s.M]
                out.append((np.mean([a.numpy() for a, _ in q], 0), np.mean([b.numpy() for _, b in q], 0)))
        return out                                                                      # per lag: mean, log scale

    def visits(s, X, rng, n, lags=range(len(LAGS)), joint=True, member=None):
        """n simulated later weeks per horizon for every state in X -> normal scores, (len(X) * n * horizons) x J. Each simulated week uses one of the models and one whole error vector."""
        t, N, out = torch.tensor(np.atleast_2d(X)), len(np.atleast_2d(X)), []
        for l in lags:
            with torch.no_grad():
                q = [m(t, torch.full((N,), l)) for m in s.M]
            mu, sd = np.stack([a.numpy() for a, _ in q]), np.exp(np.stack([b.numpy() for _, b in q]))
            i = np.flatnonzero(s.L == l)
            c, r = rng.integers(0, len(s.M), N * n) if member is None else np.full(N * n, member), np.tile(np.arange(N), n)
            e = s.E[rng.choice(i, N * n)] if joint else np.take_along_axis(s.E[i], rng.integers(0, len(i), (N * n, J)), 0)
            out.append(mu[c, r] + sd[c, r] * e)
        return np.concatenate(out)

    def target(s, h, w, rng, n=150, **k):
        return truth(ndtr(s.visits(s.P.state(h, w), rng, n, **k))).astype(np.uint8)

    def crowd(s, w, n=8, homes=None, **k):
        """Simulated later weeks of the reference buildings, which represent the other buildings of the test. Kept for each week of writing."""
        key = (w, n, None if homes is None else tuple(homes), tuple(sorted(k.items())))
        if key not in s.cache:
            hs = s.P.ref if homes is None else np.asarray(homes)
            s.cache[key] = np.asfortranarray(truth(ndtr(s.visits(s.P.state(hs, np.full(len(hs), w)), np.random.default_rng(w), n, **k))).astype(np.uint8))
        return s.cache[key]


class Speaker(nn.Module):
    """Self-retrieval and Selection network: one score for each of the 384 sentences."""

    def __init__(s, w=128, drop=.2):
        super().__init__()
        s.n = nn.Sequential(nn.Linear(3 * J, w), nn.SiLU(), nn.Dropout(drop), nn.Linear(w, w), nn.SiLU(), nn.Dropout(drop), nn.Linear(w, 8 * J))

    def forward(s, x):
        return s.n(x)


class Sequential(nn.Module):
    """Sequential network: sees the sentences selected so far and selects the next one."""

    def __init__(s, w=128, drop=.2):
        super().__init__()
        s.n = nn.Sequential(nn.Linear(11 * J, w), nn.SiLU(), nn.Dropout(drop), nn.Linear(w, w), nn.SiLU(), nn.Dropout(drop), nn.Linear(w, 8 * J))

    def forward(s, x, a):
        return s.n(torch.cat([x, a], 1))


_same = torch.eye(J).repeat(8, 8)                                                        # sentences about the same trait


def choose(net, x, t, k, noise=False, tau=.5):
    """Soft choice of k sentences during training; hard choice, one per trait, otherwise."""
    a = torch.zeros(len(x), 8 * J)
    gum = -torch.log(-torch.log(torch.rand_like(a) + 1e-9) + 1e-9) if noise else 0.
    seq = isinstance(net, Sequential)
    lo = None if seq else net(x)
    steps = []
    for _ in range(k):
        q = (net(x, a) if seq else lo).masked_fill(~t, -1e4) + gum
        if noise:
            p = F.softmax((q + torch.log(1 - (a @ _same).clamp(max=1 - 1e-4) + 1e-6)) / tau, 1)
            if seq:
                p = F.one_hot(p.argmax(1), 8 * J).float() + p - p.detach()                # straight-through, so that the next query sees a real sentence
        else:
            p = F.one_hot(q.masked_fill((a @ _same) > .5, -1e6).argmax(1), 8 * J).float()
        a = a + p
        steps.append(a)
    return steps


def fit_net(P, kind='speaker', k=5, its=4000, seed=0, later=True, m=24, every=200, w=384, lr=1e-3):
    """Training through a differentiable version of the test, which counts the true sentences of the target and of m other reference buildings. later=True uses the data of later weeks,
    False those of the week of writing (Self-retrieval network). The third group of reference buildings decides at which step the training ends."""
    rng = np.random.default_rng(seed + 7)
    torch.manual_seed(seed + 7)
    tr, va = np.concatenate(P.folds[:2]), P.folds[2]
    net = Speaker(w) if kind == 'speaker' else Sequential(w)
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, its)
    best, keep = -1, None
    vg, vw, vl, vL = pairs(P, va, 400, rng)
    vL = vL if later else 0 * vL
    vx, vt = torch.tensor(P.state(vg, vw)), torch.tensor(P.T[vg, vw])
    for it in range(its):
        g, wk, l, L = pairs(P, tr, 64, rng)
        L = L if later else 0 * L
        steps = choose(net, torch.tensor(P.state(g, wk)), torch.tensor(P.T[g, wk]), k, True)
        o_ = rng.choice(tr, m)
        Y = torch.tensor(np.concatenate([P.T[g, wk + L][:, None], P.T[o_[None], (wk + L)[:, None]]], 1), dtype=torch.float32)
        ls = steps[-1:] if kind == 'speaker' else steps
        loss = sum(F.cross_entropy(torch.einsum('bs,bcs->bc', a.clamp(max=1), Y) * 2., torch.zeros(len(g), dtype=torch.long)) for a in ls) / len(ls)
        o.zero_grad(), loss.backward(), o.step(), sch.step()
        if (it + 1) % every == 0:
            net.eval()
            with torch.no_grad():
                A = choose(net, vx, vt, k)[-1].numpy() > .5
            r = 0.
            for i in range(len(vg)):
                c = P.T[np.r_[vg[i], P.ref[P.ref != vg[i]]], vw[i] + vL[i]][:, A[i]].sum(1)
                a_, b_ = (c[1:] < c[0]).mean(), (c[1:] == c[0]).mean()
                r += ((a_ + b_) ** 50 - a_ ** 50) / (50 * b_) if b_ > 0 else a_ ** 49
            if r > best:
                best, keep = r, {q: v.clone() for q, v in net.state_dict().items()}
            net.train()
    net.load_state_dict(keep)
    net.eval()
    net.val = best / len(vg)
    return net


def ask(net, P, h, w, k):
    with torch.no_grad():
        st = choose(net, torch.tensor(P.state(h, w))[None], torch.tensor(P.T[h, w])[None], k)
    A, S = np.zeros(8 * J), []
    for a in st:
        S.append(int(np.argmax(a[0].numpy() - A)))
        A = a[0].numpy()
    return S


def top_sentences(score, k):
    S = []
    for s in np.argsort(-score, kind='stable'):
        if s % J not in {q % J for q in S}:
            S.append(int(s))
        if len(S) == k:
            break
    return S
