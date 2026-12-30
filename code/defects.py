"""Defects in all weeks (Supplementary Table S15): 30 % of all hours are lost in gaps of six hours, and the other readings contain noise of 20 %. Gaps within a week are interpolated, and a
gap that lasts beyond the end of a week keeps the last reading before it. The main comparison is then repeated with these data.

usage: python defects.py CACHE OUT population"""
import sys, os, numpy as np
import run_main
from prep import fill_past
cache, out, name = sys.argv[1:4]
X = np.load(f'{cache}/pop/{name}.npz')['X'].astype(np.float32)
N, W, _ = X.shape
X = X.reshape(N, -1)
r = np.random.default_rng(5)
n = X.shape[1]
miss = np.repeat(r.random((N, n // 6 + 1)) < .3, 6, 1)[:, :n]
X = X * np.clip(1 + .2 * r.standard_normal(X.shape, dtype=np.float32), 0, None)
X[miss] = np.nan
week = np.arange(n) // 168
Y = np.stack([fill_past(x, week) for x in X]).astype(np.float32)
os.makedirs(f'{out}/gpop/pop', exist_ok=True), os.makedirs(f'{out}/defect', exist_ok=True)
np.savez(f'{out}/gpop/pop/{name}-defect.npz', X=Y.reshape(N, W, 168))
run_main.main(f'{out}/gpop', f'{out}/defect', f'{name}-defect', 0)
