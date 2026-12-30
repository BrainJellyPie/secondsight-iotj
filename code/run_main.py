"""Main comparison for one population and one random split. Saves every report (numbers of its sentences) and its scores, which the other experiments read.

usage: python run_main.py CACHE OUT population seed"""
import sys, os, time, json, pickle, numpy as np
from core import *
from writers import *
from lineup import score

K, M = 5, 50


def pick_level(P, sh, nets, n=80):
    """Methods that select only traits use the strength of the claims with the highest identification rate for reference buildings in the training weeks."""
    r = np.random.default_rng(500 + P.seed)
    acc = {}
    for h in r.permutation(P.ref)[:n]:
        w = int(r.integers(P.hist, P.T1 - max(LAGS)))
        for m, S in write_all(P, sh, h, w, K, np.random.default_rng(h * 1000 + w), None).items():
            if '|' in m:
                acc.setdefault(m, []).append(np.mean([score(S, h, w + l, P.T, P.ref, M)[0] for l in LAGS]))
    out = {}
    for m, v in acc.items():
        b, L = m.split('|')
        if b not in out or np.mean(v) > out[b][1]:
            out[b] = (int(L), float(np.mean(v)))
    return out


def main(cache, out, name, seed):
    t0 = time.time()
    P = Pop(f'{cache}/pop/{name}.npz', seed=seed)
    V = SecondVisit(P)
    t1 = time.time()
    nets = {'Self-retrieval captioner': fit_net(P, 'speaker', later=False, seed=seed), 'Speaker network': fit_net(P, 'speaker', seed=seed), 'Querier network': fit_net(P, 'sequential', seed=seed)}
    sh = Shared(P)
    t2 = time.time()
    lev = pick_level(P, sh, nets)
    t3 = time.time()
    rep = P.reports(150, 2)
    B, tw = [], 0.
    for h, w in rep:
        rng = np.random.default_rng(h * 1000 + w)
        O = write_all(P, sh, h, w, K, rng, nets)
        O = {m.split('|')[0]: S for m, S in O.items() if '|' not in m or lev[m.split('|')[0]][0] == int(m.split('|')[1])}
        q = time.time()
        O['SecondSight'], p = second_sight(P, V, h, w, K, np.random.default_rng(h * 1000 + w), M, full=True)
        tw += time.time() - q
        O['Hindsight'] = compose(np.flatnonzero(P.T[h, w]), P.T[h, [w + l for l in LAGS]], P.strangers(w), K, J, M, 4, 2)
        B.append(dict(h=h, w=w, p=p, S={m: [int(s) for s in S] for m, S in O.items()}))
    R = {m: np.array([[score(b['S'][m], b['h'], b['w'] + l, P.T, P.test, M) for l in LAGS] for b in B]) for m in B[0]['S']}
    pickle.dump(dict(name=name, seed=seed, n=P.N, weeks=P.W, T1=P.T1, ref=len(P.ref), test=len(P.test), levels=lev, reports=B, scores=R,
                     seconds=dict(forecast=t1 - t0, nets=t2 - t1, strength=t3 - t2, ours_per_report=tw / len(B), total=time.time() - t0), val={k: v.val for k, v in nets.items()}),
                open(f'{out}/main_{name}_{seed}.pkl', 'wb'))
    print(f'== {name} seed {seed} ref {len(P.ref)} test {len(P.test)} weeks {P.W} reports {len(B)} seconds {time.time() - t0:.0f} levels', {k: v[0] for k, v in lev.items()})
    for m, v in sorted(R.items(), key=lambda t: -t[1][:, :, 0].mean()):
        print(f'{m:26s} {v[:, :, 0].mean():.3f} | ' + ' '.join(f'{x:.3f}' for x in v[:, :, 0].mean(0)) + f' | five highest {v[:, :, 1].mean():.3f} | still true {v[:, :, 2].mean():.3f} | true for others {v[:, :, 3].mean():.3f}', flush=True)


if __name__ == '__main__':
    os.makedirs(sys.argv[2], exist_ok=True)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
