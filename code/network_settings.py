"""Training length and width of the networks among the compared methods, examined with Portugal and one random split that is not part of the main comparison.

usage: python network_settings.py CACHE [population ...]"""
import sys, time, numpy as np
from core import *; from lineup import score
D = sys.argv[1] + '/pop/'
for n in sys.argv[2:] or ['uci']:
    P = Pop(D + n + '.npz', seed=100)
    for kind in ('speaker', 'sequential'):
        for its, w, lr in ((1500, 128, 2e-3), (4000, 128, 2e-3), (4000, 384, 1e-3), (10000, 128, 1e-3)):
            t = time.time(); net = fit_net(P, kind, its=its, w=w, lr=lr)
            r = np.mean([[score(ask(net, P, h, wk, 5), h, wk + l, P.T, P.test)[0] for l in LAGS] for h, wk in P.reports(100, 2, seed=5)])
            print(n, kind, its, w, lr, 'val', round(net.val, 3), 'pick', round(r, 3), round(time.time() - t), flush=True)
