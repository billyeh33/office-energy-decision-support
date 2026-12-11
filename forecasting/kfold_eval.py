"""Unified evaluation of the K=3 retraining runs plus the naive and Chronos-2 baselines on identical rows.

Reads every predictions/*.parquet written by kfold_retrain.py, adds
  naive_lag24  : y(t - 24 h), known at the 00:00 origin
  chronos2     : zero-shot predictions from runs/chronos2_predictions.parquet
on exactly the same (fold, scope, building_id, origin, target_timestamp) rows, and reports
  MAE, RMSE, R2 on the point forecast (median for probabilistic models)
  CRPS_q  = 2 x mean pinball loss over the 7 quantiles 0.05..0.95 (quantile-based CRPS approximation,
            same formula as the released compute_crps; for point forecasts it reduces to MAE)
  pinball = mean pinball loss over the 7 quantiles
  cov80, width80 = share of y inside [q0.1, q0.9] and mean width; Rule 1 alert rate = 1 - cov80
Metrics are computed per fold and averaged over the 3 folds (manuscript Table 4 note), pooled values are also given.

Usage: python kfold_eval.py --runs runs/kfold --data data/office279
                            --chronos runs/chronos2_predictions.parquet
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

PING = 3.305785
Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
QC = [f'q{q}' for q in Q]
KEY = ['building_id', 'origin', 'target_timestamp']


def metrics(g):
    y, p = g.y.values, g.point.values
    r = dict(n=len(g), MAE=np.mean(np.abs(p - y)), RMSE=np.sqrt(np.mean((p - y) ** 2)),
             R2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    if all(c in g for c in QC) and g[QC[0]].notna().all():
        qs = g[QC].values; diff = y[:, None] - qs; a = np.array(Q)
        pin = np.maximum(a * diff, (a - 1) * diff)
        r.update(pinball=pin.mean(), CRPS_q=2 * pin.mean(),
                 cov80=np.mean((y >= g['q0.1'].values) & (y <= g['q0.9'].values)),
                 # same with a 1e-6 tolerance, so that y equal to a bound up to float32 rounding
                 # (constant-meter buildings, where TFT returns q0.1 = q0.9 = y) counts as covered
                 cov80_tol=np.mean((y >= g['q0.1'].values - 1e-6) & (y <= g['q0.9'].values + 1e-6)),
                 width80=np.mean(g['q0.9'].values - g['q0.1'].values))
    else:
        r.update(pinball=np.nan, CRPS_q=r['MAE'], cov80=np.nan, cov80_tol=np.nan, width80=np.nan)
    return pd.Series(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
    # one or more Chronos files, each 'path' (named chronos2_zeroshot) or 'name=path'
    ap.add_argument('--chronos', nargs='*', default=[])
    a = ap.parse_args()
    if isinstance(a.chronos, str):
        a.chronos = [a.chronos]
    runs = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.runs, 'predictions', '*.parquet')))]
    if not runs:
        raise SystemExit('no prediction files found')
    r = pd.concat(runs, ignore_index=True)
    r['name'] = r.model + '_' + r.loss + ('_' + r.normalizer if 'normalizer' in r else '')
    tag_norm = sorted({os.path.basename(f).split('_')[-2] for f in glob.glob(os.path.join(a.runs, 'predictions', '*.parquet'))})
    rows = r[['fold', 'scope'] + KEY + ['horizon', 'y']].drop_duplicates(['fold', 'scope'] + KEY)

    d = pd.read_parquet(a.data, columns=['timestamp', 'building_id', 'load_intensity'])
    s = d.set_index(['timestamp', 'building_id']).load_intensity * PING
    nv = rows.copy(); nv['name'] = 'naive_lag24'
    nv['point'] = s.reindex(pd.MultiIndex.from_arrays([nv.target_timestamp - pd.Timedelta(hours=24), nv.building_id])).values
    extra = [nv]
    for spec in a.chronos:
        cname, path = spec.split('=', 1) if '=' in spec else ('chronos2_zeroshot', spec)
        c = pd.read_parquet(path).rename(columns={'item_id': 'building_id', 'timestamp': 'target_timestamp'})
        c = c[KEY + [str(q) for q in Q]].rename(columns={str(q): f'q{q}' for q in Q})
        ch = rows.merge(c, on=KEY, how='inner'); ch['name'] = cname; ch['point'] = ch['q0.5']
        extra.append(ch)
    allr = pd.concat([r] + extra, ignore_index=True)

    # every model must be scored on the same rows: keep keys present for all names
    cnt = allr.groupby(['fold', 'scope'] + KEY).name.nunique()
    full = cnt[cnt == allr.name.nunique()].index
    allr = allr.set_index(['fold', 'scope'] + KEY).loc[full].reset_index()

    per_fold = allr.groupby(['name', 'scope', 'fold']).apply(metrics).reset_index()
    avg = per_fold.groupby(['name', 'scope']).mean(numeric_only=True).drop(columns='fold').reset_index()
    pooled = allr.groupby(['name', 'scope']).apply(metrics).reset_index()
    hz = allr.assign(ae=(allr.point - allr.y).abs()).pivot_table(index='horizon', columns=['scope', 'name'], values='ae')

    out = os.path.join(a.runs, 'eval'); os.makedirs(out, exist_ok=True)
    per_fold.to_csv(f'{out}/metrics_per_fold.csv', index=False)
    avg.to_csv(f'{out}/metrics_fold_average.csv', index=False)
    pooled.to_csv(f'{out}/metrics_pooled.csv', index=False)
    hz.to_csv(f'{out}/mae_by_horizon.csv')
    json.dump(dict(rows_scored=int(len(full)), normalizers=tag_norm,
                   dropped_rows=int(len(cnt) - len(full))), open(f'{out}/coverage_of_rows.json', 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(avg.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
