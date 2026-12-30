"""Weekly traits of a meter, their ranks among the reference buildings of the same week, and the 384 sentences whose truth can be checked.

A sentence is (side, level, trait): "trait j lies in the upper / lower fraction q of the reference buildings", q in LV.
Sentence id = block * J + j, blocks 0-3 = upper side (q = .5, .25, .1, .05), blocks 4-7 = lower side."""
import numpy as np
from scipy.special import ndtr, ndtri

LV = (.5, .25, .1, .05)
LAGS = (1, 4, 12, 26)
NAMES = (['level'] + [f'workday share {3 * i:02d}-{3 * i + 3:02d}h' for i in range(8)] + [f'weekend share {3 * i:02d}-{3 * i + 3:02d}h' for i in range(8)]
         + ['weekend / workday', 'Saturday / Sunday', 'Monday / Friday', 'quietest hour level', 'low tide level', 'peak level', 'hour-to-hour spread', 'centre of the day',
            'hour of the peak', 'hour of the trough', 'day-to-day likeness', 'echo after 24 h', 'echo after 1 h', 'echo after 12 h', 'typical step', 'largest jump', 'largest drop',
            'hour of steepest rise', 'hour of steepest fall', 'evening / morning', 'midday dip', 'skewness', 'hours above average', 'flatness of the day', 'spread of daily totals',
            'near-silent hours', 'change of level since last week', 'change of spread since last week', 'change of night share since last week', 'change of peak hour since last week',
            'change of weekend share since last week'])
J = len(NAMES)
IX = {n: i for i, n in enumerate(NAMES)}


def features(X):
    """X: homes x weeks x 168 hours, Monday 00:00 first -> homes x weeks x 48 traits (Supplementary Table S2)."""
    X = np.asarray(X, np.float64)
    m = X.mean(2, keepdims=True) + 1e-6
    Z = X / m
    D = Z.reshape(*Z.shape[:2], 7, 24)
    wd, we = D[:, :, :5].mean(2), D[:, :, 5:].mean(2)
    day = D.mean(3) + 1e-6
    h = np.arange(24)
    P = D.mean(2)
    S = np.sort(Z, 2)
    f = [np.log(m[..., 0])]
    f += [wd[..., 3 * i:3 * i + 3].mean(2) for i in range(8)] + [we[..., 3 * i:3 * i + 3].mean(2) for i in range(8)]
    com = (P * h).sum(2) / P.sum(2)
    f += [day[..., 5:].mean(2) / day[..., :5].mean(2), day[..., 5] / day[..., 6], day[..., 0] / day[..., 4], S[..., 0], S[..., 8], S[..., -2], Z.std(2)]
    f += [com, P.argmax(2) + .01 * com, P.argmin(2) + .01 * com]
    C = D - D.mean(3, keepdims=True)
    C = C / (np.sqrt((C ** 2).sum(3, keepdims=True)) + 1e-6)
    c = Z - 1
    v = (c ** 2).mean(2) + 1e-6
    ac = lambda l: (c[..., l:] * c[..., :-l]).mean(2) / v
    f += [(C[:, :, 1:] * C[:, :, :-1]).sum(3).mean(2), ac(24), ac(1), ac(12)]
    d = np.diff(Z, axis=2)
    dp = np.diff(np.concatenate([P, P[..., :1]], 2), axis=2)
    p = P / P.sum(2, keepdims=True)
    f += [np.abs(d).mean(2), d.max(2), -d.min(2), dp.argmax(2) + 0., dp.argmin(2) + 0., P[..., 18:23].mean(2) / (P[..., 6:11].mean(2) + 1e-6),
          P[..., 12:15].mean(2) / (P[..., 9:12].mean(2) + 1e-6), (c ** 3).mean(2) / v ** 1.5, (Z > 1).mean(2), -(p * np.log(p + 1e-9)).sum(2), day.std(2), (Z < .2).mean(2)]
    F = np.stack(f, 2)
    ch = lambda j: np.concatenate([np.zeros_like(F[:, :1, j]), np.diff(F[:, :, j], axis=1)], 1)
    G = np.stack([ch(IX[n]) for n in ('level', 'hour-to-hour spread', 'workday share 00-03h', 'hour of the peak', 'weekend / workday')], 2)
    return np.nan_to_num(np.concatenate([F, G], 2)).astype(np.float32)


def ranks(F, ref):
    """Mid-rank of every trait among the reference buildings of the same week, kept off 0 and 1."""
    U = np.empty_like(F)
    for w in range(F.shape[1]):
        S = np.sort(F[ref, w], 0)
        for j in range(F.shape[2]):
            a = np.searchsorted(S[:, j], F[:, w, j], 'left')
            b = np.searchsorted(S[:, j], F[:, w, j], 'right')
            U[:, w, j] = (a + b) / 2 / len(ref)
    return np.clip(U, .003, .997).astype(np.float32)


def truth(U):
    """ranks (..., J) -> truth of the 8J sentences"""
    return np.concatenate([U > 1 - q for q in LV] + [U < q for q in LV], -1)


def tight(u, j, loosen=0):
    """The strongest true sentence about trait j, weakened by `loosen` levels."""
    hi = u[j] >= .5
    r = 1 - u[j] if hi else u[j]
    q = max([i for i, l in enumerate(LV) if r < l], default=0)
    return (0 if hi else 4) * J + max(q - loosen, 0) * J + j


# ---- wording of the facts that run_llm.py gives to a language model; the wording of the reports is in wording.py -------------------------------
_H = lambda n: f'{int(n[-6:-4])}:00 and {int(n[-3:-1])}:00'
_AMT = {.5: 'most', .25: 'three in four', .1: 'nine in ten', .05: 'nineteen in twenty'}
_PH = {
    'level': ('uses more energy', 'uses less energy'),
    'weekend / workday': ('keeps more of its weekday use at weekends', 'cuts its use more at weekends'),
    'Saturday / Sunday': ('is busier on Saturday relative to Sunday', 'is busier on Sunday relative to Saturday'),
    'Monday / Friday': ('leans more toward Monday than Friday', 'leans more toward Friday than Monday'),
    'quietest hour level': ('has a higher overnight floor', 'drops to a lower floor in its quietest hour'),
    'low tide level': ('keeps a higher base load', 'keeps a lower base load'),
    'peak level': ('has a sharper weekly peak', 'has a milder weekly peak'),
    'hour-to-hour spread': ('swings more over the week', 'stays steadier over the week'),
    'centre of the day': ('has its day centred later', 'has its day centred earlier'),
    'hour of the peak': ('peaks later in the day', 'peaks earlier in the day'),
    'hour of the trough': ('has its quietest hour later', 'has its quietest hour earlier'),
    'day-to-day likeness': ('repeats the same day more closely', 'varies more from day to day'),
    'echo after 24 h': ('follows a stronger 24-hour rhythm', 'follows a weaker 24-hour rhythm'),
    'echo after 1 h': ('changes more slowly from hour to hour', 'changes more abruptly from hour to hour'),
    'echo after 12 h': ('has more alike mornings and evenings', 'has less alike mornings and evenings'),
    'typical step': ('takes larger steps between hours', 'takes smaller steps between hours'),
    'largest jump': ('has a larger sudden jump', 'has a smaller sudden jump'),
    'largest drop': ('has a larger sudden drop', 'has a smaller sudden drop'),
    'hour of steepest rise': ('ramps up later in the day', 'ramps up earlier in the day'),
    'hour of steepest fall': ('winds down later in the day', 'winds down earlier in the day'),
    'evening / morning': ('favours evenings over mornings more', 'favours mornings over evenings more'),
    'midday dip': ('holds up better after noon', 'dips more after noon'),
    'skewness': ('has rarer, taller peaks', 'has broader, flatter peaks'),
    'hours above average': ('spends more hours above its average', 'spends fewer hours above its average'),
    'flatness of the day': ('has a flatter day', 'has a more shaped day'),
    'spread of daily totals': ('differs more between days in total use', 'differs less between days in total use'),
    'near-silent hours': ('has more near-silent hours', 'has fewer near-silent hours'),
    'change of level since last week': ('rose more since last week', 'fell more since last week'),
    'change of spread since last week': ('became more variable since last week', 'became steadier since last week'),
    'change of night share since last week': ('shifted more toward the night since last week', 'shifted more away from the night since last week'),
    'change of peak hour since last week': ('moved its peak later since last week', 'moved its peak earlier since last week'),
    'change of weekend share since last week': ('shifted more toward the weekend since last week', 'shifted more away from the weekend since last week'),
}
for n in NAMES:
    if 'share' in n and n[-1] == 'h':
        d = 'workdays' if n.startswith('work') else 'weekends'
        _PH[n] = (f'uses a larger share between {_H(n)} on {d}', f'uses a smaller share between {_H(n)} on {d}')


def words(s):
    j, b = int(s) % J, int(s) // J
    return f'It {_PH[NAMES[j]][0 if b < 4 else 1]} than {_AMT[LV[b % 4]]} comparable buildings.'
