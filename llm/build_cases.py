"""Stratified case set for the LLM ablation and blind expert evaluation (Rule 2, Rule 3, normal).
Rule 1 cases need TFT prediction intervals and are added later (placeholder count in the summary).
Values are on the paper's scale (kWh per ping) so prompts look like the original cases.
Cases identical to the few-shot examples inside the fixed context (15.62x off-hour, 75th / 100th percentile) are excluded.
"""
import sys, json, numpy as np, pandas as pd
PING = 3.305785; rng = np.random.default_rng(7)
d = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]
d['li'] = d.load_intensity * PING
d['is_offpeak'] = (d.is_weekend == 1) | (d.hour < 9) | (d.hour >= 17)
tr = d[d.timestamp < '2017-06-01']; te = d[d.timestamp >= '2017-10-01'].copy()
def bl(g):
    v = g.loc[g.is_offpeak, 'li']; q1, q3 = v.quantile([.25, .75]); return v.median() + 1.5 * (q3 - q1)
base = tr.groupby('building_id').apply(bl); te['base'] = te.building_id.map(base)
te['ratio'] = te.li / te.base
eui = tr.groupby('building_id').agg(EUI=('li', 'sum'), sqm=('sqm', 'first'), site_id=('site_id', 'first'))
eui['q'] = pd.qcut(eui.sqm, 4, labels=False); eui['grp'] = eui.site_id + '_' + eui.q.astype(str)
size = eui.grp.map(eui.groupby('grp').size())
eui['pct'] = np.where(size < 4, eui.groupby('site_id').EUI.rank(pct=True), eui.groupby('grp').EUI.rank(pct=True))
cases = []
used_b = set()
def pick(df, n):
    df = df[~df.building_id.isin(used_b)].sample(frac=1, random_state=int(rng.integers(1e6)))
    df = df.drop_duplicates('building_id').head(n); used_b.update(df.building_id); return df
r2 = te[te.is_offpeak & (te.li > te.base)]
for lo, hi, n in [(1.0, 1.01, 3), (1.01, 1.3, 3), (1.3, 2.0, 3), (2.0, 4.0, 3), (4.0, 1e9, 3)]:
    for _, r in pick(r2[(r2.ratio > lo) & (r2.ratio <= hi) & ((r2.ratio - 15.62).abs() > 0.05)], n).iterrows():
        cases.append(dict(type='schedule', building_id=r.building_id, site_id=r.site_id, sqm=round(r.sqm, 1),
            timestamp=str(r.timestamp)[:16], is_weekend=bool(r.is_weekend), load_intensity=round(r.li, 4),
            baseline=round(r.base, 4), ratio=round(r.ratio, 2), stratum=f'ratio {lo}-{hi}'))
fl = eui[(eui.pct >= 0.75)].reset_index()
for lo, hi, n in [(0.75, 0.80, 5), (0.80, 0.90, 5), (0.90, 1.01, 5)]:
    sub = fl[(fl.pct >= lo) & (fl.pct < hi) & (~np.isclose(fl.pct, 0.75)) & (~np.isclose(fl.pct, 1.0) | (hi < 1))]
    if len(sub) < n: sub = fl[(fl.pct >= lo) & (fl.pct < hi)]
    for _, r in pick(sub, n).iterrows():
        cases.append(dict(type='peer', building_id=r.building_id, site_id=r.site_id, sqm=round(r.sqm, 1),
            EUI=round(r.EUI, 1), percentile=round(float(r.pct), 3), stratum=f'pct {lo}-{hi}'))
ok = te[~te.building_id.isin(eui.index[eui.pct >= 0.75]) & ~(te.is_offpeak & (te.li > te.base))]
for lab, sub, n in [('normal off-peak', ok[ok.is_offpeak], 5), ('normal working hours', ok[~ok.is_offpeak], 5)]:
    for _, r in pick(sub, n).iterrows():
        cases.append(dict(type='normal', building_id=r.building_id, site_id=r.site_id, sqm=round(r.sqm, 1),
            timestamp=str(r.timestamp)[:16], is_weekend=bool(r.is_weekend), load_intensity=round(r.li, 4),
            baseline=round(r.base, 4), stratum=lab))
for i, c in enumerate(cases):
    c['case_id'] = f"{ {'schedule':'S','peer':'P','normal':'N'}[c['type']] }{i+1:02d}".replace(' ', '')
json.dump(cases, open(OUT, 'w'), ensure_ascii=False, indent=1)
print(len(cases), pd.Series([c['type'] for c in cases]).value_counts().to_dict())
