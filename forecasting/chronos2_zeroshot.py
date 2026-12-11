"""Zero-shot Chronos-2 baseline on the rebuilt 279-building dataset.

Setup mirrors the TFT evaluation as far as possible: 168 h context, 24 h horizon, test period 2017-10-01..2017-12-31,
known-future covariates = calendar features + observed weather (as TFT used observed weather as known inputs).
Forecast origins: every day at 00:00 (TFT used every hourly window; daily origins are a subset).
Target is reported on the paper's scale (kWh per ping = kWh / (m2 / 3.305785)) so numbers are comparable with Tables 6-8.
CRPS = 2 x mean pinball loss over quantiles 0.05..0.95, as in the released compute_crps().
Usage: python chronos2_zeroshot.py data.parquet out_dir [n_origins] [device]
"""
import sys, time, json, numpy as np, pandas as pd, torch
from chronos import Chronos2Pipeline
PING = 3.305785
Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
d = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]
n_orig = int(sys.argv[3]) if len(sys.argv) > 3 else 999
dev = sys.argv[4] if len(sys.argv) > 4 else ('cuda' if torch.cuda.is_available() else 'cpu')
d['target'] = d.load_intensity * PING
COV = ['hour', 'weekday', 'is_weekend', 'airTemperature', 'dewTemperature', 'windSpeed', 'windDirection']
d = d.sort_values(['building_id', 'timestamp'])
origins = pd.date_range('2017-10-01', '2017-12-31', freq='D')[:n_orig]
origins = [o for o in origins if o + pd.Timedelta(hours=23) <= d.timestamp.max()]
pipe = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map=dev)
piv = {c: d.pivot(index='timestamp', columns='building_id', values=c) for c in ['target'] + COV}
bids = list(piv['target'].columns)
rows = []
t0 = time.time()
for o in origins:
    ctx_idx = pd.date_range(o - pd.Timedelta(hours=168), o - pd.Timedelta(hours=1), freq='h')
    fut_idx = pd.date_range(o, o + pd.Timedelta(hours=23), freq='h')
    past = []; fut = []
    for b in bids:
        p = pd.DataFrame({'item_id': b, 'timestamp': ctx_idx, 'target': piv['target'].loc[ctx_idx, b].values})
        f = pd.DataFrame({'item_id': b, 'timestamp': fut_idx})
        for c in COV:
            p[c] = piv[c].loc[ctx_idx, b].values.astype(float); f[c] = piv[c].loc[fut_idx, b].values.astype(float)
        past.append(p); fut.append(f)
    pred = pipe.predict_df(pd.concat(past), future_df=pd.concat(fut), prediction_length=24, quantile_levels=Q,
                           id_column='item_id', timestamp_column='timestamp', target='target', batch_size=256)
    truth = piv['target'].loc[fut_idx].stack().rename('y').reset_index(); truth.columns = ['timestamp', 'item_id', 'y']
    m = pred.merge(truth, on=['item_id', 'timestamp']); m['origin'] = o
    rows.append(m)
    print(o.date(), f'{time.time()-t0:.0f}s', flush=True)
r = pd.concat(rows)
r.to_parquet(f'{OUT}/chronos2_predictions.parquet')
y = r.y.values; qs = np.stack([r[str(q)].values for q in Q], 1); med = r['0.5'].values
diff = y[:, None] - qs; pin = np.maximum(np.array(Q) * diff, (np.array(Q) - 1) * diff)
res = dict(n_points=int(len(r)), n_origins=len(origins), n_buildings=len(bids),
           RMSE=float(np.sqrt(np.mean((med - y) ** 2))), MAE=float(np.mean(np.abs(med - y))),
           R2=float(1 - np.sum((y - med) ** 2) / np.sum((y - y.mean()) ** 2)),
           CRPS=float(2 * pin.mean()),
           coverage80=float(np.mean((y >= r['0.1']) & (y <= r['0.9']))),
           MPIW=float(np.mean(r['0.9'] - r['0.1'])),
           interval_score=float(np.mean((r['0.9'] - r['0.1']) + (2 / 0.2) * np.maximum(r['0.1'] - y, 0) + (2 / 0.2) * np.maximum(y - r['0.9'], 0))),
           unit='kWh per ping (paper scale); divide by 3.305785 for kWh/m2', device=dev, seconds=time.time() - t0)
json.dump(res, open(f'{OUT}/chronos2_metrics.json', 'w'), indent=2)
print(json.dumps(res, indent=1))
