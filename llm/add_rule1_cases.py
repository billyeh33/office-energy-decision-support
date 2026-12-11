"""Add Rule 1 (prediction-interval exceedance) cases to the case set of build_cases.py, from the K=3 TFT forecasts.

cases_v1.json (build_cases.py) has 15 Rule 2, 15 Rule 3 and 10 normal cases; Rule 1
needs TFT intervals and is added here. This adds 10 Rule 1 cases on unseen buildings (the deployment setting), 80% interval
[q0.1, q0.9] as in Eqs. (29)-(30), values on the paper's scale (kWh per ping = model scale x 3.305785, as build_cases.py).
Strata by severity: above q0.9 with y/q0.9 in (1, 1.1], (1.1, 1.5], (1.5, 3], > 3 (2 each); below q0.1 with
y/q0.1 in [0.5, 1) and < 0.5 (1 each). One case per building, buildings already in cases_v1 excluded, rows where the
interval is degenerate (constant meters, q0.9 - q0.1 < 1e-6) excluded. Seed 7.
NOTE: the predictions written by kfold_retrain.py are already in kWh per ping, so multiplying by PING again makes the
load and both bounds of the ten Rule 1 cases too large by the same factor (3.31). The relative exceedance is unaffected.
The code is kept as it was run, so that it reproduces cases_v2.json exactly; see Section 4.4.1 of the paper.
Usage: python add_rule1_cases.py cases_v1.json <kfold predictions dir> office279.parquet cases_v2.json
"""
import sys, glob, json, os
import numpy as np, pandas as pd

PING = 3.305785
src, pdir, data, out = sys.argv[1:5]
cases = json.load(open(src, encoding='utf-8'))
used = {c['building_id'] for c in cases}
te = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(pdir, 'tft_quantile_encoder_fold*.parquet')))])
te = te[(te.scope == 'unseen') & ~te.building_id.isin(used) & (te['q0.9'] - te['q0.1'] > 1e-6)].copy()
meta = pd.read_parquet(data, columns=['building_id', 'site_id', 'sqm']).drop_duplicates('building_id').set_index('building_id')
te['hi_r'] = te.y / te['q0.9']; te['lo_r'] = te.y / te['q0.1']
rng = np.random.default_rng(7)
new = []
strata = [('above q0.9, ratio 1-1.1', (te.hi_r > 1.0) & (te.hi_r <= 1.1), 2),
          ('above q0.9, ratio 1.1-1.5', (te.hi_r > 1.1) & (te.hi_r <= 1.5), 2),
          ('above q0.9, ratio 1.5-3', (te.hi_r > 1.5) & (te.hi_r <= 3), 2),
          ('above q0.9, ratio > 3', te.hi_r > 3, 2),
          ('below q0.1, ratio 0.5-1', (te.lo_r >= 0.5) & (te.lo_r < 1.0), 1),
          ('below q0.1, ratio < 0.5', te.lo_r < 0.5, 1)]
for lab, m, n in strata:
    sub = te[m & ~te.building_id.isin(used)].sample(frac=1, random_state=int(rng.integers(1e6)))
    sub = sub.drop_duplicates('building_id').head(n)
    assert len(sub) == n, lab
    used.update(sub.building_id)
    for _, r in sub.iterrows():
        new.append(dict(type='interval', building_id=r.building_id, site_id=meta.site_id[r.building_id],
                        sqm=round(float(meta.sqm[r.building_id]), 1), timestamp=str(r.target_timestamp)[:16],
                        is_weekend=bool(pd.Timestamp(r.target_timestamp).dayofweek >= 5),
                        load_intensity=round(r.y * PING, 4), q10=round(r['q0.1'] * PING, 4), q90=round(r['q0.9'] * PING, 4),
                        fold=int(r.fold), horizon=int(r.horizon), stratum=lab))
for i, c in enumerate(new):
    c['case_id'] = f'I{i + 1:02d}'
allc = new + cases
json.dump(allc, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(allc), pd.Series([c['type'] for c in allc]).value_counts().to_dict())
for c in new:
    print(c['case_id'], c['building_id'], c['timestamp'], c['load_intensity'], c['q10'], c['q90'], c['stratum'])
