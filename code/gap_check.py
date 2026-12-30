"""The main comparison, first split, for the arrays in which a gap that lasts beyond the end of a week keeps the last reading before it (NAME-past.npz of prep.py; Supplementary Section S3).

usage: python gap_check.py CACHE OUT population"""
import sys, os
import run_main
cache, out, name = sys.argv[1:4]
os.makedirs(f'{out}/gaps', exist_ok=True)
run_main.main(cache, f'{out}/gaps', f'{name}-past', 0)
