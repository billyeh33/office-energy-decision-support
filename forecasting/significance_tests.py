"""Significance of the differences between TFT and every other model.

Same scored rows as kfold_eval.py (imports its metric constants and the row-building of kfold_eval_sensitivity.py).
Losses per row: AE = |point - y|, SE = (point - y)^2, CRPS_q = 2 x mean pinball over the 7 quantiles
(for point models CRPS_q = AE, as in kfold_eval).

unseen scope: every building is unseen in exactly one fold, so the unseen rows of the 3 folds are pooled
              (279 buildings x 92 origins x 24 h).
seen scope:   every building is seen in 2 folds; its loss per row is first averaged over those 2 folds.

Two complementary tests per pair (TFT vs other), loss differential d = loss(other) - loss(TFT), d > 0 means TFT better:
  1. Diebold-Mariano: d averaged over buildings and the 24 horizons for each forecast day -> 92 daily values;
     t = mean / Newey-West s.e. (Bartlett, lag = floor(92^(1/3)) = 4), with the Harvey-Leybourne-Newbold
     small-sample correction, two-sided p from t(91). Averaging over buildings handles cross-sectional correlation.
  2. Building level: per-building mean loss, Wilcoxon signed-rank over the 279 buildings (two-sided) and
     the share of buildings where TFT has the lower loss.
Also the reverse comparison is implied (sign of the mean). Holm correction over all pairs within each loss/scope.

Usage: python significance_tests.py --runs runs/kfold --data data/office279 --chronos name=path ...
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kfold_eval import Q, QC
from kfold_eval_sensitivity import build

REF = 'tft_quantile_encoder'


def losses(r):
    e = r.point.values - r.y.values
    out = pd.DataFrame({'AE': np.abs(e), 'SE': e ** 2})
    if r[QC[0]].notna().all():
        diff = r.y.values[:, None] - r[QC].values; a = np.array(Q)
        out['CRPS'] = 2 * np.maximum(a * diff, (a - 1) * diff).mean(axis=1)
    else:
        out['CRPS'] = out.AE
    return out


def nw_dm(d, lag):
    d = np.asarray(d, float); n = len(d); m = d.mean(); u = d - m
    s = u @ u / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    t = m / np.sqrt(s / n)
    h = 1  # one-day-ahead forecast days; HLN correction
    t *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(run, 1)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--chronos', nargs='*', default=[])
    a = ap.parse_args()
    allr = build(a)
    key = ['building_id', 'origin', 'target_timestamp']
    res = []
    for scope in ('unseen', 'seen'):
        s = allr[allr.scope == scope]
        per = {}
        for name, g in s.groupby('name'):
            L = losses(g); L[key] = g[key].values
            per[name] = L.groupby(key).mean()   # seen: average over the 2 folds; unseen: one fold per building
        ref = per[REF]
        for name, L in per.items():
            if name == REF:
                continue
            L = L.reindex(ref.index)
            for loss in ('AE', 'SE', 'CRPS'):
                d = (L[loss] - ref[loss]).rename('d').reset_index()
                daily = d.groupby(d.origin).d.mean()
                t, p = nw_dm(daily.values, lag=int(len(daily) ** (1 / 3)))
                bld = d.groupby('building_id').d.mean()
                w = stats.wilcoxon(bld.values)
                res.append(dict(scope=scope, loss=loss, model=name, mean_other=L[loss].mean(), mean_tft=ref[loss].mean(),
                                rel_diff_pct=100 * (L[loss].mean() - ref[loss].mean()) / ref[loss].mean(),
                                dm_t=t, dm_p=p, n_days=len(daily), wilcoxon_p=w.pvalue,
                                tft_better_buildings_pct=100 * (bld > 0).mean(), n_buildings=len(bld)))
    r = pd.DataFrame(res)
    for col in ('dm_p', 'wilcoxon_p'):
        r[col + '_holm'] = r.groupby(['scope', 'loss'])[col].transform(holm)
    r['verdict'] = np.where((r.dm_p_holm < 0.05) & (r.rel_diff_pct > 0), 'TFT better',
                            np.where((r.dm_p_holm < 0.05) & (r.rel_diff_pct < 0), 'TFT worse', 'n.s.'))
    out = os.path.join(a.runs, 'eval', 'significance_vs_tft.csv')
    r.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    for (scope, loss), g in r.groupby(['scope', 'loss'], sort=False):
        print(f'\n== {scope} / {loss} (other - TFT; >0 = TFT better) ==')
        print(g[['model', 'mean_other', 'mean_tft', 'rel_diff_pct', 'dm_t', 'dm_p_holm', 'wilcoxon_p_holm',
                 'tft_better_buildings_pct', 'verdict']].sort_values('rel_diff_pct').to_string(index=False,
                 float_format=lambda v: f'{v:.4g}'))
    print('\nsaved', out)


if __name__ == '__main__':
    main()
