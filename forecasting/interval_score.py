"""Interval score of the 80% interval [q0.1, q0.9] for Table 10, on the same rows as kfold_eval.py.
IS = (u - l) + (2/alpha)(l - y)+ + (2/alpha)(y - u)+, alpha = 0.2 (Gneiting & Raftery 2007), the formula used in
chronos2_zeroshot.py. Per fold and scope, then averaged over the 3 folds. Also MPIW and coverage (1e-6 tolerance).
Usage: python interval_score.py --runs runs/kfold --data data/office279 --chronos name=path ...
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kfold_eval_sensitivity import build

A = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--chronos', nargs='*', default=[])
    a = ap.parse_args()
    r = build(a)
    r = r[r['q0.1'].notna()]
    l, u, y = r['q0.1'], r['q0.9'], r.y
    r = r.assign(IS=(u - l) + (2 / A) * (l - y).clip(lower=0) + (2 / A) * (y - u).clip(lower=0), MPIW=u - l,
                 cov80=((y >= l - 1e-6) & (y <= u + 1e-6)).astype(float))
    pf = r.groupby(['name', 'scope', 'fold'])[['IS', 'MPIW', 'cov80']].mean().reset_index()
    avg = pf.groupby(['name', 'scope'])[['IS', 'MPIW', 'cov80']].mean().reset_index()
    pf.to_csv(os.path.join(a.runs, 'eval', 'interval_score_per_fold.csv'), index=False)
    avg.to_csv(os.path.join(a.runs, 'eval', 'interval_score.csv'), index=False)
    pd.set_option('display.width', 200)
    print(avg.sort_values(['scope', 'IS']).round(5).to_string(index=False))


if __name__ == '__main__':
    main()
