"""Sensitivity analysis: same evaluation as kfold_eval.py, but with a list of buildings removed
from the scored rows for ALL models (both scopes, every fold). Nothing is retrained.

Writes <runs>/eval_sensitivity/: metrics_fold_average_{full,excl}.csv, metrics_per_fold_excl.csv,
comparison.csv (full vs excluded side by side) and info.json.

Usage: python kfold_eval_sensitivity.py --runs runs/kfold --data data/office279
          --chronos runs/chronos2_predictions.parquet
          --exclude Gator_office_Merle Gator_office_Hunter
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kfold_eval import metrics, PING, Q, KEY  # identical metric definitions


def build(a):
    r = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.runs, 'predictions', '*.parquet')))],
                  ignore_index=True)
    r['name'] = r.model + '_' + r.loss + ('_' + r.normalizer if 'normalizer' in r else '')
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
    cnt = allr.groupby(['fold', 'scope'] + KEY).name.nunique()
    full = cnt[cnt == allr.name.nunique()].index
    return allr.set_index(['fold', 'scope'] + KEY).loc[full].reset_index()


def evaluate(allr):
    pf = allr.groupby(['name', 'scope', 'fold']).apply(metrics).reset_index()
    return pf, pf.groupby(['name', 'scope']).mean(numeric_only=True).drop(columns='fold').reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--chronos', nargs='*', default=[], help="'path' or 'name=path', one or more")
    ap.add_argument('--exclude', nargs='+', required=True)
    a = ap.parse_args()
    allr = build(a)
    missing = [b for b in a.exclude if b not in set(allr.building_id)]
    if missing:
        raise SystemExit(f'not in scored rows: {missing}')
    where = allr[allr.building_id.isin(a.exclude)].groupby(['building_id', 'fold', 'scope']).size()
    _, avg_full = evaluate(allr)
    ex = allr[~allr.building_id.isin(a.exclude)]
    pf_ex, avg_ex = evaluate(ex)

    out = os.path.join(a.runs, 'eval_sensitivity'); os.makedirs(out, exist_ok=True)
    avg_full.to_csv(f'{out}/metrics_fold_average_full.csv', index=False)
    avg_ex.to_csv(f'{out}/metrics_fold_average_excl.csv', index=False)
    pf_ex.to_csv(f'{out}/metrics_per_fold_excl.csv', index=False)
    cols = ['MAE', 'RMSE', 'R2', 'CRPS_q', 'cov80', 'width80']
    cmp_ = avg_full[['name', 'scope'] + cols].merge(avg_ex[['name', 'scope'] + cols], on=['name', 'scope'],
                                                    suffixes=('_full', '_excl'))
    cmp_.to_csv(f'{out}/comparison.csv', index=False)
    json.dump(dict(excluded=a.exclude, rows_full=int(len(allr) // allr.name.nunique()),
                   rows_excl=int(len(ex) // ex.name.nunique()),
                   excluded_rows_by_fold_scope={f'{b}|fold{f}|{s}': int(n) for (b, f, s), n in where.items()}),
              open(f'{out}/info.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(where.to_string())
    for sc in ('unseen', 'seen'):
        print(f'\n== {sc} ==')
        print(cmp_[cmp_.scope == sc].drop(columns='scope').round(5).sort_values('MAE_excl').to_string(index=False))


if __name__ == '__main__':
    main()
