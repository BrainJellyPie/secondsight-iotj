"""The adviser of the tariff experiment: load shape of a building estimated from five sentences and the data of the reference buildings, and the tariff selected with it."""
import numpy as np

# six time-of-use tariffs: one block of four hours costs three times the other hours; prices are scaled such that the average reference building pays the same for all of them
BLOCKS = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]


def day(P, g, a, b):
    """workday and weekend hourly shape, mean 1, averaged over weeks a..b-1 -> len(g) x 48 with weights 5 and 2"""
    X = P.X[np.atleast_1d(g)][:, a:b]
    Z = X / (X.mean((2,), keepdims=True) + 1e-9)
    D = Z.reshape(*Z.shape[:2], 7, 24).mean(1)
    return np.concatenate([D[:, :5].mean(1), D[:, 5:].mean(1)], 1)


WT = np.r_[np.full(24, 5.), np.full(24, 2.)] / 168


_L = {}


def useful(P, h, w, S, lam=2.):
    """The adviser knows the five sentences S and the reference buildings, but no reading of building h. lam: exponent of the weights.
    Returns the error of the estimated shape, of the mean shape and of the building's own past month, then the bill with the selected tariff, the mean bill, the lowest bill,
    and the bill with the tariff selected from the readings of the past month."""
    c = P.T[P.ref, w][:, S].sum(1).astype(float)
    q = np.exp(lam * (c - c.max()))
    q /= q.sum()
    if (P.name, P.seed, w) not in _L:
        _L[P.name, P.seed, w] = day(P, P.ref, w - 3, w + 1)
    if (P.name, P.seed, w, h) not in _L:
        _L[P.name, P.seed, w, h] = day(P, h, w + 1, w + 5)[0], day(P, h, w - 3, w + 1)[0]
    lib = _L[P.name, P.seed, w]
    act, own = _L[P.name, P.seed, w, h]
    err = lambda p: float((WT * np.abs(p - act)).sum())
    pred, none = q @ lib, lib.mean(0)
    price = []
    for a, b in BLOCKS:
        in_ = np.zeros(48, bool)
        in_[a:b] = in_[24 + a:24 + b] = True
        s = float((WT * none)[in_].sum())
        lo = 1 / (1 + 2 * s)                                                             # dear hours cost three times the cheap ones
        price.append(np.where(in_, 3 * lo, lo))
    bill = np.array([(WT * act * p).sum() for p in price])
    pick = lambda prof: bill[int(np.argmin([(WT * prof * p).sum() for p in price]))]
    return [err(pred), err(none), err(own), pick(pred), bill.mean(), bill.min(), pick(own)]
