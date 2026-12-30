"""Table III: reports of three methods on the home of Fig. 2 whose results are closest to the averages of the three methods in the population, among the homes whose SecondSight report does not
contain two sentences of similar meaning.

usage: python example.py CACHE LINEUP.npy DATA.npy OUT.csv"""
import sys, csv, numpy as np
from core import Pop
from traits import IX, J, LAGS
from wording import words
cache, night, data, out = sys.argv[1:5]
N, D = np.load(night, allow_pickle=True).item(), np.load(data, allow_pickle=True).item()
P, hs, w = Pop(f"{cache}/pop/{N['name']}.npz", seed=0), np.array(N['hs']), int(N['w'])
MS = {'SecondSight': 'SecondSight', 'Utility letter': 'Utility letter', 'Weekly change': 'Weekly changes'}
z = D['pops'].index(N['name'])
mean = {m: (D['pick'][m][z], D['all'][m][z][2]) for m in MS}
SAME = [['hour-to-hour spread', 'typical step', 'echo after 1 h', 'largest jump', 'largest drop'], ['quietest hour level', 'low tide level', 'near-silent hours'], ['peak level', 'skewness'],
        ['day-to-day likeness', 'echo after 24 h'], ['centre of the day', 'evening / morning']]
gr = np.arange(J)
for g in SAME:
    gr[[IX[n] for n in g]] = IX[g[0]]


def test(m, i):
    """mean rate among the 50 homes, share of sentences still true, homes with at least as many true sentences"""
    r, t, n = [], [], []
    for l in LAGS:
        c = P.T[hs, w + l][:, N['S'][m][i]].sum(1)
        o = np.delete(c, i)
        r.append(0 if (o > c[i]).any() else 1 / (1 + (o == c[i]).sum())), t.append(c[i] / 5), n.append(int((o >= c[i]).sum()))
    return np.mean(r), np.mean(t), n


E = {i: {m: test(m, i) for m in MS} for i in range(50) if len({int(gr[s % J]) for s in N['S']['SecondSight'][i]}) == 5}
i = min(E, key=lambda i: sum(abs(E[i][m][0] - mean[m][0]) + abs(E[i][m][1] - mean[m][1]) for m in MS))
h, o = hs[i], P.test[P.test != hs[i]]
with open(out, 'w', newline='') as f:
    c = csv.writer(f)
    c.writerow(['Method', 'Sentence', '1 week', '4 weeks', '12 weeks', '26 weeks', 'True for other homes (%)'])
    for m, t in MS.items():
        for s in N['S'][m][i]:
            c.writerow([t, words(s, 'homes')] + ['true' if P.T[h, w + l, s] else 'false' for l in LAGS] + [f'{100 * P.T[o, w + 4, s].mean():.1f}'])
        c.writerow([t, 'Homes among the 49 others for which at least as many sentences are true', *E[i][m][2], ''])
