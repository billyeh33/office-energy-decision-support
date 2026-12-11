"""CQR calibration of the TFT 80% interval (Table 11) and Rule 1 alert workload / labelled synthetic test
(Tables 13 and 14), on the K=3 TFT (quantile, EncoderNormalizer) forecasts.

Rule 1 (manuscript Eqs. 29-30): trigger when y > q0.9 (high) or y < q0.1 (low).
CQR (Romano et al., 2019; Section 4.2.3): score s_i = max(q0.1_i - y_i, y_i - q0.9_i) on a calibration set,
  Q = ceil((n+1)(1-alpha))-th smallest score, alpha = 0.2, calibrated interval [q0.1 - Q, q0.9 + Q].
  One Q per fold, computed from that fold's model; applied to that fold's seen and unseen test rows.
Calibration sets (validation period 2017-06-01..2017-09-30, daily 00:00 origins, from tft_predict_val.py):
  cal_seen_val   : seen buildings of the fold (the period was also used for early stopping / checkpoint choice)
  cal_unseen_val : unseen buildings of the fold (never used for training or model selection; needs ~4 months of
                   history of the new building before deployment)
Workload (uninjected test data): hourly trigger rate, alert events (consecutive triggered hours of a building merged),
  events per building per day; also with a >= 2 consecutive hours filter. Unseen scope pools the 3 folds
  (each building is unseen exactly once -> 279 buildings x 92 days).
Combined Rules 1+2 on unseen buildings: Rule 2 (off-peak = weekend or hour < 9 or >= 17,
  baseline = median + 1.5 IQR of the building's training-period off-peak load intensity).
Labelled synthetic set (Table 13): y multiplied by lambda at a random 5% of unseen test building-hours (seed 42, same
  positions for every interval). Forecasts are kept as made at the 00:00 origin (an injected hour does not enter the
  encoder of later forecasts). Precision is a lower bound and FPR an upper bound (BDG2 has unlabelled anomalies).

Usage: python rule1_cqr.py --runs runs/kfold --data data/office279
"""
import argparse, glob, json, math, os
import numpy as np, pandas as pd

ALPHA = 0.2
# Ties: on 8 buildings whose meter value is constant over the whole test quarter (and in other long constant runs),
# TFT returns q0.1 = q0.5 = q0.9 = y up to float32 rounding, so y can sit ~1e-8 below q0.1 and would count as a
# Rule 1 trigger. Bounds are therefore compared with a tolerance of 1e-6 kWh/ping (far below any meaningful load).
EPS = 1e-6
LAMS = [('spike x1.7', 1.7), ('spike x2.3', 2.3), ('spike x5', 5.0),
        ('drop 80%', 0.2), ('drop 90%', 0.1), ('drop 95%', 0.05)]


def cqr_q(cal, scaled=False):
    """scaled=False: standard CQR (additive offset in kWh/ping).
    scaled=True : normalized CQR, score divided by the interval width (Romano et al. 2019 / Sesia & Candes 2020 style
                  scale-adaptive variant); the interval is then widened by Q x width, i.e. proportionally per row."""
    # same tolerance as the trigger: a calibration row is "inside" iff its raw score <= EPS
    s = np.maximum(cal['q0.1'].values - cal.y.values, cal.y.values - cal['q0.9'].values) - EPS
    if scaled:
        s = s / np.maximum(cal['q0.9'].values - cal['q0.1'].values, 1e-9)
    n = len(s); r = math.ceil((n + 1) * (1 - ALPHA))
    return float(np.sort(s)[min(r, n) - 1])


def events(df, flag):
    df = df.sort_values(['building_id', 'target_timestamp'])
    f = df[flag].values; b = df.building_id.values
    t = df.target_timestamp.values
    cont = np.r_[False, (b[1:] == b[:-1]) & (t[1:] - t[:-1] == np.timedelta64(1, 'h'))]
    start = f & ~(np.r_[False, f[:-1]] & cont)
    return int(start.sum())


def min_run(df, flag, k=2):
    df = df.sort_values(['building_id', 'target_timestamp']).copy()
    g = (df[flag] != df.groupby('building_id')[flag].shift()).cumsum()
    run = df.groupby(g)[flag].transform('size') * df[flag]
    df[flag + '_2h'] = df[flag] & (run >= k)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
    a = ap.parse_args()
    te = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.runs, 'predictions', 'tft_quantile_encoder_fold*.parquet')))])
    va = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.runs, 'predictions_val', 'tft_quantile_encoder_fold*_val.parquet')))])
    out = os.path.join(a.runs, 'eval', 'rule1_cqr'); os.makedirs(out, exist_ok=True)

    # ---- CQR offsets per fold
    Qs = {}
    for k in (0, 1, 2):
        v = va[va.fold == k]
        Qs[k] = {'uncalibrated': 0.0,
                 'cqr_cal_seen_val': cqr_q(v[v.scope == 'seen']),
                 'cqr_cal_unseen_val': cqr_q(v[v.scope == 'unseen']),
                 'ncqr_cal_seen_val': cqr_q(v[v.scope == 'seen'], scaled=True),
                 'ncqr_cal_unseen_val': cqr_q(v[v.scope == 'unseen'], scaled=True)}
    variants = list(Qs[0])
    for vname in variants:
        off = te.fold.map({k: Qs[k][vname] for k in Qs})
        if vname.startswith('ncqr'):
            off = off * (te['q0.9'] - te['q0.1'])
        te[f'lo_{vname}'] = te['q0.1'] - off; te[f'hi_{vname}'] = te['q0.9'] + off
        te[f'r1_{vname}'] = (te.y > te[f'hi_{vname}'] + EPS) | (te.y < te[f'lo_{vname}'] - EPS)

    # ---- Table 11: coverage, MPIW, trigger rate (per fold, averaged over folds, as kfold_eval)
    r3 = []
    for vname in variants:
        for (scope, k), g in te.groupby(['scope', 'fold']):
            r3.append(dict(interval=vname, scope=scope, fold=k, Q=Qs[k][vname],
                           coverage=1 - g[f'r1_{vname}'].mean(), MPIW=(g[f'hi_{vname}'] - g[f'lo_{vname}']).mean(),
                           trigger_rate=g[f'r1_{vname}'].mean(), trigger_high=(g.y > g[f'hi_{vname}'] + EPS).mean(),
                           trigger_low=(g.y < g[f'lo_{vname}'] - EPS).mean(),
                           coverage_no_tolerance=((g.y >= g[f'lo_{vname}']) & (g.y <= g[f'hi_{vname}'])).mean()))
    r3 = pd.DataFrame(r3)
    r3.to_csv(f'{out}/table_R3_per_fold.csv', index=False)
    r3a = r3.groupby(['interval', 'scope']).mean(numeric_only=True).drop(columns='fold').reset_index()
    # building-level spread of coverage (unseen)
    u = te[te.scope == 'unseen']
    spread = {v: (1 - u.groupby('building_id')[f'r1_{v}'].mean()).describe(percentiles=[.1, .25, .5, .75, .9]).to_dict()
              for v in variants}
    r3a.to_csv(f'{out}/table_R3.csv', index=False)

    # ---- Table 14: workload on uninjected data, unseen buildings (279 x 92 days)
    nb, nd = u.building_id.nunique(), u.target_timestamp.dt.normalize().nunique()
    d = pd.read_parquet(a.data, columns=['timestamp', 'building_id', 'load_intensity', 'hour', 'is_weekend'])
    d['off'] = (d.is_weekend == 1) | (d.hour < 9) | (d.hour >= 17)
    tr = d[d.timestamp < '2017-06-01']
    def bl(g):
        v = g.loc[g.off, 'load_intensity']; q1, q3 = v.quantile([.25, .75]); return v.median() + 1.5 * (q3 - q1)
    base = tr.groupby('building_id').apply(bl)
    w = u.merge(d[['timestamp', 'building_id', 'load_intensity', 'off']].rename(columns={'timestamp': 'target_timestamp'}),
                on=['building_id', 'target_timestamp'], how='left')
    w['r2'] = w.off & (w.load_intensity > w.building_id.map(base))
    r5 = []
    for vname in variants + ['rule2']:
        flag = 'r2' if vname == 'rule2' else f'r1_{vname}'
        x = min_run(w, flag)
        e, e2 = events(x, flag), events(x, flag + '_2h')
        r5.append(dict(rule=('Rule 2' if vname == 'rule2' else f'Rule 1 ({vname})'), buildings=f'unseen {nb}',
                       trigger_rate=x[flag].mean(), alert_events=e, events_per_building_day=e / (nb * nd),
                       alert_events_min2h=e2, events_per_building_day_min2h=e2 / (nb * nd)))
        if vname != 'rule2':
            w[f'c_{vname}'] = w[flag] | w.r2
            x = min_run(w, f'c_{vname}')
            e, e2 = events(x, f'c_{vname}'), events(x, f'c_{vname}_2h')
            r5.append(dict(rule=f'Rules 1+2 combined ({vname})', buildings=f'unseen {nb}', trigger_rate=x[f'c_{vname}'].mean(),
                           alert_events=e, events_per_building_day=e / (nb * nd), alert_events_min2h=e2,
                           events_per_building_day_min2h=e2 / (nb * nd)))
    r5 = pd.DataFrame(r5); r5.to_csv(f'{out}/table_R5.csv', index=False)

    # ---- Table 13: labelled synthetic set, unseen buildings, 5% of building-hours
    rng = np.random.default_rng(42)
    lab = np.zeros(len(u), bool); lab[rng.choice(len(u), int(0.05 * len(u)), replace=False)] = True
    r4 = []
    for name, lam in LAMS:
        y = u.y.values.copy(); y[lab] *= lam
        for vname in variants:
            pred = (y > u[f'hi_{vname}'].values + EPS) | (y < u[f'lo_{vname}'].values - EPS)
            TP = int((pred & lab).sum()); FP = int((pred & ~lab).sum()); FN = int((~pred & lab).sum()); TN = int((~pred & ~lab).sum())
            r4.append(dict(injection=name, interval=vname, prevalence=lab.mean(), TP=TP, FP=FP, FN=FN, TN=TN,
                           precision=TP / max(TP + FP, 1), recall=TP / max(TP + FN, 1), FPR_upper_bound=FP / max(FP + TN, 1)))
    r4 = pd.DataFrame(r4); r4.to_csv(f'{out}/table_R4.csv', index=False)

    json.dump(dict(alpha=ALPHA, Q_per_fold=Qs, coverage_by_building_unseen=spread,
                   n_cal=dict({f'fold{k}': dict(seen=int(((va.fold == k) & (va.scope == 'seen')).sum()),
                                                unseen=int(((va.fold == k) & (va.scope == 'unseen')).sum())) for k in Qs})),
              open(f'{out}/info.json', 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    print('Q per fold:', json.dumps(Qs, indent=0))
    print('\nTable 11 (mean over folds)\n', r3a.round(4).to_string(index=False))
    print('\nUnseen coverage by building\n', pd.DataFrame(spread).round(3).to_string())
    print('\nTable 14 (unseen, uninjected)\n', r5.round(4).to_string(index=False))
    print('\nTable 13 (unseen, 5% injected)\n', r4[['injection', 'interval', 'precision', 'recall', 'FPR_upper_bound']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
