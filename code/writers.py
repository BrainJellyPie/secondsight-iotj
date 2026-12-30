"""SecondSight (second_sight) and the 17 compared methods (write_all). All of them receive the current week and the eight weeks before it for the building and the data of the reference buildings.
Every report holds k sentences about k different traits, all true in the week of writing."""
import warnings, numpy as np, torch, lightgbm as lgb
warnings.filterwarnings('ignore')
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import Ridge
from lime.lime_tabular import LimeTabularExplainer
from traits import *
from lineup import compose, set_win
from core import top_sentences, pairs, ask

LETTER = ['level', 'change of level since last week', 'evening / morning', 'weekend / workday', 'low tide level', 'hour of the peak', 'peak level', 'midday dip', 'day-to-day likeness', 'spread of daily totals']
CHANGE = [n for n in NAMES if n.startswith('change')]
CH = np.array([IX[n] for n in CHANGE])


class Shared:
    """Statistics of the reference buildings in the training weeks, which the rules use."""

    def __init__(s, P):
        rng = np.random.default_rng(P.seed + 11)
        g, w, l, L = pairs(P, P.ref, 20000, rng)
        a, b = P.Z[g, w], P.Z[g, w + L]
        s.icc = np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(J)])
        s.C = np.abs(np.corrcoef(a.T))
        s.fix = [int(s.icc.argmax())]                                                    # mRMR: persistence is the relevance, correlation the redundancy
        while len(s.fix) < 12:
            q = s.icc - s.C[:, s.fix].mean(1)
            q[s.fix] = -9
            s.fix.append(int(q.argmax()))
        T0, T1 = P.T[g, w], P.T[g, w + L]
        s.keep = (T0 & T1).sum(0) / np.maximum(T0.sum(0), 1)                             # population-wide chance that a sentence true now is true later
        s.pc = np.linalg.eigh(np.cov(P.Z[P.ref][:, :P.T1].reshape(-1, J).T))


def by_trait(order, u, k, loosen, ban=()):
    return [tight(u, j, loosen) for j in [j for j in dict.fromkeys(int(j) for j in order) if j not in ban][:k]]


def write_all(P, sh, h, w, k, rng, nets=None, which=None, ban=()):
    """Reports of all compared methods for building h in week w. Methods that select only traits return one report for each strength of the claims: name|0, |1, |2."""
    u, z, t, Ur = P.U[h, w], P.Z[h, w], P.T[h, w], P.U[P.ref, w]
    m = P.hm[h, w]
    on = np.flatnonzero(t)
    Tr = P.strangers(w)
    base = Tr.mean(0)
    own = np.arange(max(w - P.hist, 0), w + 1)
    ext = np.abs(m)                                                                      # extremeness of the trait over the look-back window
    R, O = {}, {}
    R['Weekly change'] = CH[np.argsort(-np.abs(z[CH]))]
    R['Utility letter'] = [IX[n] for n in LETTER]
    R['Most extreme'] = np.argsort(-ext)
    q, r = [], ext.copy()
    for _ in range(k):
        q.append(int(np.argmax(r - (1.5 * sh.C[:, q].max(1) if q else 0) - np.isin(np.arange(J), q) * 99)))
    R['Diverse extremes'] = q
    R['Fixed questions'] = sh.fix
    R['Extreme x reliable'] = np.argsort(-ext * sh.icc.clip(0))
    # one-against-the-rest classifier of this building, explained in four ways
    neg = np.concatenate([P.U[P.ref, v] for v in (w, max(w - 4, 0))])
    pos = P.U[h, own]
    Xs, ys = np.r_[np.repeat(pos, 6, 0), neg], np.r_[np.ones(6 * len(pos)), np.zeros(len(neg))]
    g = lgb.train(dict(objective='binary', num_leaves=7, learning_rate=.15, min_data_in_leaf=5, feature_fraction=.5, verbose=-1, num_threads=1, seed=1), lgb.Dataset(Xs, ys), 40)
    R['SHAP'] = np.argsort(-np.abs(g.predict(u[None], pred_contrib=True)[0, :-1]))
    if which is None or 'LIME' in which:
        e = LimeTabularExplainer(neg, mode='classification', discretize_continuous=False, sample_around_instance=True, random_state=int(rng.integers(1 << 30)))
        f = lambda x: np.stack([1 - g.predict(x, num_threads=1), g.predict(x, num_threads=1)], 1)
        c = dict(e.explain_instance(u, f, num_features=J, num_samples=1000).as_map()[1])
        R['LIME'] = np.argsort(-np.abs([c.get(j, 0) for j in range(J)]))
    dt = DecisionTreeClassifier(max_depth=k, random_state=0, class_weight='balanced').fit(Xs, ys)
    pa = [int(dt.tree_.feature[n]) for n in dt.decision_path(u[None]).indices if dt.tree_.feature[n] >= 0]
    R['LORE rule'] = pa + [int(j) for j in np.argsort(-ext)]
    for n, o in R.items():
        for L in range(3):
            O[f'{n}|{L}'] = by_trait(o, u, k, L, ban)
    O['Random facts'] = top_sentences(np.where(t, rng.random(8 * J), -1), k)
    # methods that select sentences
    past = P.T[h, own].mean(0)
    O['Track record'] = top_sentences(np.where(t, past * -np.log(base + .01), -1), k)     # rare here, and true in the past weeks
    S, left = [], np.ones(len(Tr), bool)
    for _ in range(k):                                                                    # Anchors: grow the rule that covers the fewest other buildings and holds in the building's own past
        c = np.array([s for s in on if s % J not in {q % J for q in S} and past[s] >= .5] or [s for s in on if s % J not in {q % J for q in S}])
        v = Tr[left][:, c].mean(0) + 1e-3 * base[c]
        S.append(int(c[int(np.argmin(v))]))
        left &= Tr[:, S[-1]]
        left = left if left.any() else np.ones(len(Tr), bool)
    O['Anchors'] = S
    S, lo = [], np.zeros(len(Tr))
    p_ = np.clip(sh.keep, .02, .98)
    for _ in range(k):                                                                    # information pursuit: next most informative sentence given the answers so far, noisy answers at the population's persistence
        ww = np.exp(lo - lo.max())
        ww /= ww.sum()
        qs = np.clip(ww @ Tr[:, on], .005, .995)
        kl = p_[on] * np.log(p_[on] / qs) + (1 - p_[on]) * np.log((1 - p_[on]) / (1 - qs))
        kl[np.isin(on % J, [q % J for q in S])] = -9
        s = int(on[kl.argmax()])
        S.append(s)
        lo += np.where(Tr[:, s], np.log(p_[s]), np.log(1 - p_[s]))
    O['Information pursuit'] = S
    O['Contrastive caption'] = compose(on, np.repeat(t[None], 4, 0), Tr, k, J)            # highest identification rate in the week of writing
    if nets:
        for n, net in nets.items():
            O[n] = ask(net, P, h, w, k)
    return O


def second_sight(P, V, h, w, k, rng, M=50, n=150, crowd=8, floor=.35, beam=4, swaps=2, lags=(0, 1, 2, 3), joint=True, strangers='imagined', Tr=None, now=False, lineup=True, full=False):
    """SecondSight: simulate later weeks of the building and of the other buildings, then search for the set of true sentences with the highest identification rate in these weeks.
    n, crowd: simulated weeks for each horizon of the target and of each reference building; floor: smallest share of the simulated weeks in which a candidate is true;
    beam: partial sets that are kept; swaps: passes of exchanges; now=True: the current week stands for the later weeks; lineup=False: individual selection;
    full=True also returns the predicted identification rate."""
    on = np.flatnonzero(P.T[h, w])
    Tf = V.target(h, w, rng, n, lags=lags, joint=joint, member=None) if not now else np.repeat(P.T[h, w][None], 4, 0).astype(np.uint8)
    if Tr is None:
        Tr = V.crowd(w, crowd, lags=lags, joint=joint) if strangers == 'imagined' else P.strangers(w).astype(np.uint8)
    p = Tf[:, on].mean(0)
    if lineup:
        c = on[p > floor]
        S = compose(c if len(np.unique(c % J)) > k else on, Tf, Tr, k, J, M, beam, swaps)
    else:
        s = np.full(8 * J, -1e9)
        s[on] = p * np.log((p + .01) / (Tr[:, on].mean(0) + .01))
        S = top_sentences(s, k)
    return (S, set_win(Tf, Tr, S, M)) if full else S
