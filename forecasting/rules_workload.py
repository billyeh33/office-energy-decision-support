"""Alert workload and labelled synthetic test of Rule 2 (off-hour) and Rule 3 (peer underperformance): the Rule 2 and
Rule 3 rows of Tables 13 and 14. The Rule 1 rows come from rule1_cqr.py.

Rule definitions follow the original notebook (model_evaluation.ipynb):
  off-peak = weekend or hour < 9 or hour >= 17
  Rule 2 baseline = median + 1.5*IQR of the building's own off-peak load intensity in the training period (2016-01..2017-05)
  Rule 3: EUI = sum of training-period load intensity; peer group = site x floor-area quartile, percentile >= 0.75,
          groups with < 4 buildings fall back to site-level percentile.
Both rules are scale-invariant, so the unit (kWh/m2 or kWh per ping) does not affect the results.
No forecasting model is needed, so all 279 buildings are used (no fold split).
Usage: python rules_workload.py data/office279 runs/rules23_results.json
"""
import sys, json, numpy as np, pandas as pd
rng = np.random.default_rng(42)
d = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]
d['is_offpeak'] = (d.is_weekend == 1) | (d.hour < 9) | (d.hour >= 17)
tr = d[d.timestamp < '2017-06-01']
te = d[d.timestamp >= '2017-10-01'].copy()
def bl(g):
    v = g.loc[g.is_offpeak, 'load_intensity']; q1, q3 = v.quantile([.25, .75]); return v.median() + 1.5 * (q3 - q1)
base = tr.groupby('building_id').apply(bl)
te['base'] = te.building_id.map(base)
te['r2'] = te.is_offpeak & (te.load_intensity > te.base)
res = {}
nb = te.building_id.nunique(); ndays = te.timestamp.dt.normalize().nunique()
def events(df, flag):
    df = df.sort_values(['building_id', 'timestamp'])
    f = df[flag].values; b = df.building_id.values
    start = f & ~np.r_[False, f[:-1] & (b[1:] == b[:-1])]
    return int(start.sum())
r2_ev = events(te, 'r2')
res['rule2_test'] = dict(buildings=nb, days=ndays,
    hourly_trigger_rate_all_hours=float(te.r2.mean()),
    hourly_trigger_rate_offpeak=float(te.loc[te.is_offpeak, 'r2'].mean()),
    triggered_hours=int(te.r2.sum()), alert_events=r2_ev,
    events_per_building_day=r2_ev / (nb * ndays),
    buildings_with_any_alert=int(te.groupby('building_id').r2.any().sum()))
# min-duration filter: event counted only if >= 2 consecutive hours
te = te.sort_values(['building_id', 'timestamp'])
g = (te.r2 != te.groupby('building_id').r2.shift()).cumsum()
run = te.groupby(g).r2.transform('size') * te.r2
te['r2_2h'] = te.r2 & (run >= 2)
ev2 = events(te, 'r2_2h')
res['rule2_test_min2h'] = dict(triggered_hours=int(te.r2_2h.sum()), alert_events=ev2, events_per_building_day=ev2 / (nb * ndays))

# ---- Rule 2 synthetic labelled set: inject into 5% of off-peak building-hours of the test period
def r2_synth(kind, lam, prev=0.05):
    t = te[['building_id', 'timestamp', 'load_intensity', 'base', 'is_offpeak']].copy().reset_index(drop=True)
    off = np.flatnonzero(t.is_offpeak.values)
    lab = np.zeros(len(t), bool)
    if kind == 'spike':
        idx = rng.choice(off, int(prev * len(off)), replace=False); lab[idx] = True
    else:  # sustained: 36 h windows starting at random off-peak hours, injected only on off-peak hours of the window
        target = int(prev * len(off)); bidx = t.building_id.values
        while lab[off].sum() < target:
            s = rng.choice(off); w = np.arange(s, min(s + 36, len(t)))
            w = w[bidx[w] == bidx[s]]; lab[w] = True
        lab &= t.is_offpeak.values
    y = t.load_intensity.values.copy(); y[lab] *= lam
    pred = t.is_offpeak.values & (y > t.base.values)
    m = t.is_offpeak.values
    TP = int((pred & lab)[m].sum()); FP = int((pred & ~lab)[m].sum()); FN = int((~pred & lab)[m].sum()); TN = int((~pred & ~lab)[m].sum())
    return dict(kind=kind, lam=lam, prevalence=float(lab[m].mean()), TP=TP, FP=FP, FN=FN, TN=TN,
                precision=TP / max(TP + FP, 1), recall=TP / max(TP + FN, 1), FPR_upper_bound=FP / max(FP + TN, 1))
res['rule2_synthetic'] = [r2_synth(k, l) for k in ['spike', 'sustained'] for l in [1.7, 2.3, 5.0]]

# ---- Rule 3
def rule3(eui_df):
    e = eui_df.copy()
    e['q'] = pd.qcut(e.sqm, 4, labels=False)
    e['grp'] = e.site_id + '_' + e.q.astype(str)
    e['pp'] = e.groupby('grp').EUI.rank(pct=True)
    size = e.grp.map(e.groupby('grp').size())
    e['fp'] = e.groupby('site_id').EUI.rank(pct=True)
    e['pct'] = np.where(size < 4, e.fp, e.pp)
    return e.pct >= 0.75, e
eui = tr.groupby('building_id').agg(EUI=('load_intensity', 'sum'), sqm=('sqm', 'first'), site_id=('site_id', 'first'))
flag3, e3 = rule3(eui)
res['rule3'] = dict(buildings=len(eui), flagged=int(flag3.sum()), flagged_share=float(flag3.mean()),
                    note='Rule 3 is evaluated once per building per review period; share flagged is fixed by the 0.75 percentile threshold')
def r3_synth(lam, prev=0.10, reps=50):
    out = []
    for _ in range(reps):
        cand = eui.index[~flag3.values]
        inj = rng.choice(cand, int(prev * len(eui)), replace=False)
        e = eui.copy(); e.loc[inj, 'EUI'] *= lam
        f, _ = rule3(e); lab = e.index.isin(inj)
        TP = int((f & lab).sum()); FP = int((f & ~lab).sum()); FN = int((~f & lab).sum()); TN = int((~f & ~lab).sum())
        out.append((TP, FP, FN, TN))
    TP, FP, FN, TN = np.array(out).sum(0)
    return dict(lam=lam, prevalence=prev, reps=reps, precision=TP / (TP + FP), recall=TP / (TP + FN), FPR_upper_bound=FP / (FP + TN))
res['rule3_synthetic'] = [r3_synth(l) for l in [1.7, 2.3, 5.0]]
json.dump(res, open(OUT, 'w'), indent=2, default=float)
print(json.dumps(res, indent=1, default=float))
