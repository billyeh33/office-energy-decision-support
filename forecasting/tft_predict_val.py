"""TFT (quantile, EncoderNormalizer) predictions on the VALIDATION period 2017-06-01..2017-09-30,
used as the calibration set for CQR. No training: the best checkpoint of each fold is loaded and predicted
exactly as kfold_retrain.py predicts the test period (same dataset definition, fixed 168 h encoder, daily 00:00
origins, unknown building -> mean embedding).

Output: <out>/predictions_val/tft_quantile_encoder_fold{k}_val.parquet (seen + unseen buildings).
Kept outside predictions/ so kfold_eval.py never mixes it with test rows.
--check re-predicts the TEST period of each fold and compares with predictions/ (pipeline sanity check).

Usage: python tft_predict_val.py --data data/office279 --out runs/kfold --check
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kfold_retrain as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--check', action='store_true'); ap.add_argument('--batch', type=int, default=1024)
    a = ap.parse_args()
    d = K.load(a.data, False)
    folds = K.make_folds(d)
    saved = pd.read_csv(os.path.join(a.out, 'folds.csv')).set_index('building_id').fold.to_dict()
    assert saved == folds, 'fold assignment differs from folds.csv'
    od = os.path.join(a.out, 'predictions_val'); os.makedirs(od, exist_ok=True)
    acc = 'gpu' if torch.cuda.is_available() else 'cpu'
    report = {}
    for k in (0, 1, 2):
        tag = f'tft_quantile_encoder_fold{k}'
        log = json.load(open(os.path.join(a.out, 'logs', tag + '.json')))
        ck = log['best_ckpt']
        if not os.path.exists(ck):
            ck = os.path.join(a.out, 'checkpoints', os.path.basename(ck))
        unseen_ids = [b for b, f in folds.items() if f == k]
        assert sorted(unseen_ids) == log['unseen_ids']
        seen = d[~d.building_id.isin(unseen_ids)]; unseen = d[d.building_id.isin(unseen_ids)]
        tr = K.build_train(seen, 'encoder')
        best = K.TemporalFusionTransformer.load_from_checkpoint(ck, weights_only=False)
        K.patch_unknown_embedding(best)
        best.eval()

        def pred(data, start, end, scope):
            ds = K.daily_eval_set(tr, data, start, end)
            dl = ds.to_dataloader(train=False, batch_size=a.batch, num_workers=0)
            p = best.predict(dl, mode='quantiles', return_index=True, return_y=True,
                             trainer_kwargs=dict(accelerator=acc, devices=1, logger=False))
            f = K.to_frame(p, data, k, scope, 'tft', 'quantile'); f['normalizer'] = 'encoder'
            return f

        v = pd.concat([pred(seen, K.TRAIN_END, K.VAL_END, 'seen'), pred(unseen, K.TRAIN_END, K.VAL_END, 'unseen')],
                      ignore_index=True)
        v.to_parquet(os.path.join(od, f'{tag}_val.parquet'))
        report[k] = dict(ckpt=os.path.basename(ck), val_rows=len(v), val_origins=int(v.origin.nunique()),
                         val_first=str(v.origin.min()), val_last=str(v.origin.max()))
        if a.check:
            t = pred(unseen, K.VAL_END, K.TEST_END, 'unseen')
            s = pd.read_parquet(os.path.join(a.out, 'predictions', tag + '.parquet'))
            s = s[s.scope == 'unseen']
            m = t.merge(s, on=['building_id', 'origin', 'horizon'], suffixes=('', '_saved'))
            report[k]['check_rows'] = f'{len(m)} of {len(s)}'
            report[k]['check_max_abs_diff_q'] = float(max((m[c] - m[c + '_saved']).abs().max() for c in
                                                        ['q0.1', 'q0.5', 'q0.9']))
        print(k, report[k], flush=True)
    json.dump(report, open(os.path.join(od, 'predict_val_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
