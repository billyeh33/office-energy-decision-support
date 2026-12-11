"""Rule 2 recall with and without the >= 2 consecutive hours filter (Section 4.3.4).

Rule 2 (as in rule1_cqr.py): off-peak = weekend or hour < 9 or >= 17; baseline = median + 1.5 IQR of the building's
training-period (< 2017-06-01) off-peak load intensity; trigger when an off-peak hour exceeds the baseline.
Test period: 2017-10-01 .. 2017-12-31, all 279 buildings (Rule 2 does not use the forecasting model).

Two injection protocols, both seed 42, 5% of off-peak test building-hours, y multiplied by lambda:
  single : the basic protocol (random isolated hours) -> used to check this reimplementation against the
           manuscript recall (0.557 / 0.767 / 0.921 for x1.7 / x2.3 / x5). With isolated hours the 2 h filter
           can only keep an injected hour whose neighbour triggers by itself, so its recall is a lower bound.
  block  : anomalies injected as runs of 2-4 consecutive off-peak hours (length uniform), until 5% of off-peak
           hours are covered -> the setting the 2 h filter is meant for (persistent equipment left on).
Recall is per injected hour; a filtered hour counts as detected only if it belongs to a triggered run >= 2 h.
Usage: python rule2_min2h.py --data data/office279 --out runs/kfold/eval/rule2_min2h
"""
import argparse, json, os
import numpy as np, pandas as pd

LAMS = [('spike x1.7', 1.7), ('spike x2.3', 2.3), ('spike x5', 5.0)]


def run_len(flag, cont):
    """length of the run of consecutive True each position belongs to (0 where False)"""
    n = len(flag); start = np.r_[True, ~(cont[1:] & flag[:-1])] & flag
    rid = np.cumsum(start) * flag
    sizes = np.bincount(rid)
    out = sizes[rid]; out[~flag] = 0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_parquet(a.data, columns=['timestamp', 'building_id', 'load_intensity', 'hour', 'is_weekend'])
    d['off'] = (d.is_weekend == 1) | (d.hour < 9) | (d.hour >= 17)
    tr = d[d.timestamp < '2017-06-01']

    def bl(g):
        v = g.loc[g.off, 'load_intensity']; q1, q3 = v.quantile([.25, .75]); return v.median() + 1.5 * (q3 - q1)
    base = tr.groupby('building_id').apply(bl)
    te = d[(d.timestamp >= '2017-10-01') & (d.timestamp < '2018-01-01')].sort_values(['building_id', 'timestamp']).reset_index(drop=True)
    b = te.building_id.values; t = te.timestamp.values; off = te.off.values
    cont = np.r_[False, (b[1:] == b[:-1]) & (t[1:] - t[:-1] == np.timedelta64(1, 'h'))]
    thr = te.building_id.map(base).values
    y0 = te.load_intensity.values
    offidx = np.flatnonzero(off); n_target = int(0.05 * len(offidx))

    rng = np.random.default_rng(42)
    lab_single = np.zeros(len(te), bool); lab_single[rng.choice(offidx, n_target, replace=False)] = True

    rng = np.random.default_rng(42)
    lab_block = np.zeros(len(te), bool)
    # positions where a run of L off-peak hours of the same building can start
    while lab_block.sum() < n_target:
        L = int(rng.integers(2, 5)); s = int(rng.choice(offidx))
        idx = np.arange(s, min(s + L, len(te)))
        if len(idx) == L and off[idx].all() and cont[idx[1:]].all() and not lab_block[idx].any():
            lab_block[idx] = True

    rows = []
    base_flag = off & (y0 > thr)
    for proto, lab in [('single', lab_single), ('block', lab_block)]:
        for name, lam in LAMS:
            y = y0.copy(); y[lab] *= lam
            f = off & (y > thr)
            f2 = run_len(f, cont) >= 2
            for filt, ff in [('none', f), ('min2h', f2)]:
                TP = int((ff & lab).sum()); FP = int((ff & ~lab & off).sum()); FN = int((~ff & lab).sum())
                TN = int((~ff & ~lab & off).sum())
                rows.append(dict(protocol=proto, injection=name, filter=filt, injected_hours=int(lab.sum()),
                                 precision=TP / max(TP + FP, 1), recall=TP / max(TP + FN, 1), FPR_upper_bound=FP / max(FP + TN, 1)))
    r = pd.DataFrame(rows); r.to_csv(f'{a.out}/rule2_min2h.csv', index=False)
    info = dict(buildings=int(te.building_id.nunique()), offpeak_hours=int(off.sum()),
                normal_trigger_rate_offpeak=float(base_flag[off].mean()), injected_target=n_target)
    json.dump(info, open(f'{a.out}/info.json', 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(json.dumps(info)); print(r.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
