"""Independent check of the main comparison: traits, ranks, truth values and tests are computed with separate code from the hourly data; only the numbers of the sentences are read from the results.

usage: python verify.py CACHE"""
import sys, glob, pickle, numpy as np
cache = sys.argv[1]
LEVEL = [.5, .25, .1, .05]
rng = np.random.default_rng(2024)


def trait(week, last, j):
    """trait j of one week of 168 hours, written out one by one"""
    x = np.asarray(week, float)
    m = x.mean() + 1e-6
    z = x / m
    d = z.reshape(7, 24)
    p = d.mean(0)
    day = d.mean(1) + 1e-6
    c = z - 1
    v = np.mean(c ** 2) + 1e-6
    com = sum(h * p[h] for h in range(24)) / p.sum()
    if j == 0: return np.log(m)
    if 1 <= j <= 8: return d[:5, 3 * (j - 1):3 * j].mean()
    if 9 <= j <= 16: return d[5:, 3 * (j - 9):3 * (j - 8)].mean()
    if j == 17: return day[5:].mean() / day[:5].mean()
    if j == 18: return day[5] / day[6]
    if j == 19: return day[0] / day[4]
    s = sorted(z)
    if j == 20: return s[0]
    if j == 21: return s[8]
    if j == 22: return s[-2]
    if j == 23: return z.std()
    if j == 24: return com
    if j == 25: return int(np.argmax(p)) + .01 * com
    if j == 26: return int(np.argmin(p)) + .01 * com
    if j == 27:
        q = [(r - r.mean()) / (np.sqrt(((r - r.mean()) ** 2).sum()) + 1e-6) for r in d]
        return np.mean([(q[i] * q[i + 1]).sum() for i in range(6)])
    if j in (28, 29, 30):
        l = {28: 24, 29: 1, 30: 12}[j]
        return np.mean(c[l:] * c[:-l]) / v
    e = np.diff(z)
    if j == 31: return np.abs(e).mean()
    if j == 32: return e.max()
    if j == 33: return -e.min()
    g = [p[(h + 1) % 24] - p[h] for h in range(24)]
    if j == 34: return float(np.argmax(g))
    if j == 35: return float(np.argmin(g))
    if j == 36: return p[18:23].mean() / (p[6:11].mean() + 1e-6)
    if j == 37: return p[12:15].mean() / (p[9:12].mean() + 1e-6)
    if j == 38: return np.mean(c ** 3) / v ** 1.5
    if j == 39: return np.mean(z > 1)
    if j == 40:
        q = p / p.sum()
        return -np.sum(q * np.log(q + 1e-9))
    if j == 41: return day.std()
    if j == 42: return np.mean(z < .2)
    k = {43: 0, 44: 23, 45: 1, 46: 25, 47: 17}[j]
    return trait(week, None, k) - trait(last, None, k)


def holds(X, ref, who, w, s):
    """is sentence s true for the buildings `who` in week w (index into the full hourly array)?"""
    j, b = s % 48, s // 48
    r = np.sort(np.float32([trait(X[h, w], X[h, w - 1], j) for h in ref]))
    x = np.float32([trait(X[h, w], X[h, w - 1], j) for h in who])
    u = np.array([(np.sum(r < a) + np.sum(r <= a)) / 2 / len(r) for a in x]).clip(.003, .997)
    return u > 1 - LEVEL[b] if b < 4 else u < LEVEL[b - 4]


tot, dev, null, untrue = 0, [], [], 0
for f in sorted(glob.glob(f'{cache}/main/main_*_0.pkl')):
    d = pickle.load(open(f, 'rb'))
    X = np.load(f"{cache}/pop/{d['name']}.npz")['X']
    p = np.random.default_rng(d['seed']).permutation(len(X))
    ref, test = p[:len(X) // 2], p[len(X) // 2:]
    assert not set(ref) & set(test) and all(b['h'] in set(test) for b in d['reports'])
    assert min(b['w'] for b in d['reports']) >= d['T1']                                  # training stops before the first report week
    for i in rng.choice(len(d['reports']), 4, replace=False):
        b = d['reports'][i]
        for m in ('SecondSight', 'Track record', 'Weekly change'):
            S, l = b['S'][m], int(rng.integers(4))
            w = b['w'] + 1                                                               # the working arrays drop the first week
            now = [holds(X, ref, [b['h']], w, s)[0] for s in S]
            untrue += sum(not a for a in now)
            who = np.r_[b['h'], test[test != b['h']]]
            c = sum(holds(X, ref, who, w + (1, 4, 12, 26)[l], s).astype(int) for s in S)
            q = np.array([rng.choice(np.arange(1, len(who)), min(49, len(who) - 1), replace=False) for _ in range(6000)])
            g = c[q]
            r = np.where((g > c[0]).any(1), 0, 1 / (1 + (g == c[0]).sum(1))).mean()
            dev.append(r - d['scores'][m][i, l, 0])
            k = int(rng.integers(1, len(who)))                                           # the same report held against a wrong building
            o = np.delete(c, k)
            n = (o < c[k]).mean(), (o == c[k]).mean()
            null.append(((n[0] + n[1]) ** 50 - n[0] ** 50) / (50 * n[1]) if n[1] > 0 else n[0] ** 49)
            tot += 1
    print(d['name'], 'checked', flush=True)
dev = np.array(dev)
print(f'{tot} report readings recomputed from the hourly data: largest difference {np.abs(dev).max():.4f}, mean {dev.mean():+.4f} (6,000 random line-ups each, Monte Carlo error up to .0065)')
print('sentences not true in the week of writing:', untrue)
print('same reports held against a random wrong building: win rate', round(float(np.mean(null)), 4), '(chance .02)')
