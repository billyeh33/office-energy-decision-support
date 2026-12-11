"""Rule 3 (peer underperformance) threshold sensitivity (Section 4.3.4; the 0.75 percentile flags 34.1% of buildings).

Rule 3 exactly as in Section 4.3.3: EUI = sum of training-period (< 2017-06-01) load intensity;
peer group = site x floor-area quartile; percentile rank (pandas rank pct=True) within the group, groups with < 4
buildings fall back to the site-level percentile; flag when percentile >= threshold.
Sweep threshold in 0.75 / 0.80 / 0.85 / 0.90 / 0.95.
Synthetic labels: 10% of buildings, drawn from those NOT flagged at that threshold, EUI x lambda,
50 draws per (threshold, lambda), seed 42 per threshold so every threshold sees the same random stream.
Usage: python rule3_sweep.py --data data/office279 --out runs/kfold/eval/rule3_sweep
"""
import argparse, json, os
import numpy as np, pandas as pd

THRS = [0.75, 0.80, 0.85, 0.90, 0.95]
LAMS = [1.7, 2.3, 5.0]


def pct(e):
    e = e.copy()
    e['q'] = pd.qcut(e.sqm, 4, labels=False)
    e['grp'] = e.site_id + '_' + e.q.astype(str)
    pp = e.groupby('grp').EUI.rank(pct=True)
    size = e.grp.map(e.groupby('grp').size())
    fp = e.groupby('site_id').EUI.rank(pct=True)
    return pd.Series(np.where(size < 4, fp, pp), index=e.index), e, size


ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
d = pd.read_parquet(a.data, columns=['building_id', 'timestamp', 'load_intensity', 'sqm', 'site_id'])
tr = d[d.timestamp < '2017-06-01']
eui = tr.groupby('building_id').agg(EUI=('load_intensity', 'sum'), sqm=('sqm', 'first'), site_id=('site_id', 'first'))
p0, e0, size0 = pct(eui)

rows = []
for t in THRS:
    f0 = p0 >= t
    row = dict(threshold=t, flagged=int(f0.sum()), flagged_share=float(f0.mean()))
    rng = np.random.default_rng(42)
    for lam in LAMS:
        acc = np.zeros(4, int)
        cand = eui.index[~f0.values]
        for _ in range(50):
            inj = rng.choice(cand, int(0.10 * len(eui)), replace=False)
            e = eui.copy(); e.loc[inj, 'EUI'] *= lam
            f = (pct(e)[0] >= t).values; lab = e.index.isin(inj)
            acc += [(f & lab).sum(), (f & ~lab).sum(), (~f & lab).sum(), (~f & ~lab).sum()]
        TP, FP, FN, TN = acc
        row[f'precision_x{lam}'] = TP / max(TP + FP, 1)
        row[f'recall_x{lam}'] = TP / max(TP + FN, 1)
        row[f'FPR_x{lam}'] = FP / max(FP + TN, 1)
    rows.append(row); print(row, flush=True)

df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, 'rule3_sweep.csv'), index=False)
# why 0.75 flags 34%: with small groups, rank pct jumps in steps of 1/n (n=4 -> 0.25,0.5,0.75,1.0 -> half flagged)
gs = e0.assign(n=size0).groupby('grp').n.first()
info = dict(buildings=len(eui), groups=int(len(gs)), group_size_quantiles=gs.quantile([0, .25, .5, .75, 1]).to_dict(),
            groups_below_4=int((gs < 4).sum()), buildings_in_groups_below_4=int(gs[gs < 4].sum()))
json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1, default=float)
print(info)
