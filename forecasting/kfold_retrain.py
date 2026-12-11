"""K=3 building-level cross-validation retraining (TFT, LSTM, GRU, DeepAR-LSTM, DeepAR-GRU).

Implements the split described in Section 3.1.2 / Table 4 of the manuscript:
  279 buildings stratified by site into 3 groups, each group is the unseen set once.
  Seen buildings: train 2016-01..2017-05, val 2017-06..2017-09, test 2017-10..2017-12.
  Unseen buildings: test 2017-10..2017-12 (same window), never used for training.

Fixes relative to the released notebooks:
  * one global time_idx (hours since 2016-01-01 00:00) for seen and unseen buildings
  * target normalisation from each window's own encoder history (EncoderNormalizer, softplus),
    so unseen buildings are not scaled with the median of the training buildings
    (use --normalizer group to reproduce the original GroupNormalizer behaviour)
  * zero readings already treated as missing and interpolated in office279.parquet
  * unknown building_id -> NaN class, whose embedding is set to the mean of the trained embeddings
  * evaluation on daily 00:00 origins x 24 h, the same rows as the Chronos-2 and naive baselines

Target is on the manuscript's scale (kWh per ping = kWh/m2 x 3.305785) so errors are comparable with Tables 6-8.

Usage:
  python kfold_retrain.py --data data/office279 --out runs/kfold \
      --model tft --fold 0            # one model, one fold
  python kfold_retrain.py ... --model all --fold all
Options: --loss quantile|rmse  --normalizer encoder|group  --max-epochs 30  --lr 1e-3  --batch 512
         --smoke (few buildings, 1 epoch, few batches: checks the pipeline on a laptop)
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, RecurrentNetwork, DeepAR
from pytorch_forecasting.data import EncoderNormalizer, GroupNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss, RMSE, NormalDistributionLoss

PING = 3.305785
Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
T0 = pd.Timestamp('2016-01-01 00:00')
TRAIN_END, VAL_END, TEST_END = pd.Timestamp('2017-06-01'), pd.Timestamp('2017-10-01'), pd.Timestamp('2018-01-01')
ENC, PRED = 168, 24
CATS = ['building_id', 'site_id', 'hour', 'weekday', 'is_weekend', 'month']
SEED = 42


def make_folds(d, k=3, seed=SEED):
    """Site-stratified group split: buildings of each site are shuffled and dealt round-robin to k folds."""
    rng = np.random.default_rng(seed)
    b = d[['building_id', 'site_id']].drop_duplicates().sort_values(['site_id', 'building_id'])
    fold, start = {}, 0
    for _, g in b.groupby('site_id'):
        ids = g.building_id.tolist(); rng.shuffle(ids)
        for i, x in enumerate(ids):
            fold[x] = (start + i) % k
        start += len(ids)          # continue dealing where the previous site stopped -> balanced fold sizes
    return fold


def load(path, smoke):
    d = pd.read_parquet(path)
    d['timestamp'] = pd.to_datetime(d.timestamp)
    d = d[(d.timestamp >= T0) & (d.timestamp < TEST_END)].copy()
    d['load_intensity'] = d.load_intensity * PING
    d['time_idx'] = ((d.timestamp - T0) / pd.Timedelta(hours=1)).astype(int)
    for c in CATS:
        d[c] = d[c].astype(str)
    d['sqm'] = d.sqm.astype(float)
    if smoke:
        keep = d.groupby('site_id').building_id.unique().apply(lambda a: list(a[:3])).sum()
        d = d[d.building_id.isin(keep)]
    return d.sort_values(['building_id', 'time_idx']).reset_index(drop=True)


def idx(ts):
    return int((ts - T0) / pd.Timedelta(hours=1))


def build_train(seen, normalizer):
    norm = (EncoderNormalizer(transformation='softplus') if normalizer == 'encoder'
            else GroupNormalizer(groups=['building_id'], transformation='softplus'))
    return TimeSeriesDataSet(
        seen[seen.timestamp < TRAIN_END], time_idx='time_idx', target='load_intensity', group_ids=['building_id'],
        min_encoder_length=ENC // 2, max_encoder_length=ENC, min_prediction_length=1, max_prediction_length=PRED,
        static_categoricals=['building_id', 'site_id'], static_reals=['sqm'],
        time_varying_known_categoricals=['hour', 'weekday', 'is_weekend', 'month'],
        time_varying_known_reals=['time_idx', 'airTemperature', 'dewTemperature', 'windSpeed', 'windDirection'],
        time_varying_unknown_reals=['load_intensity'],
        categorical_encoders={'building_id': NaNLabelEncoder(add_nan=True)},
        target_normalizer=norm, add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )


def daily_eval_set(train_ds, data, start, end):
    """Fixed 168 h encoder, full 24 h decoder, origins at 00:00 between start and end."""
    ds = TimeSeriesDataSet.from_dataset(train_ds, data[data.timestamp < end], predict=False, stop_randomization=True,
                                        min_prediction_idx=idx(start), min_prediction_length=PRED,
                                        min_encoder_length=ENC)
    return ds.filter(lambda x: (x.time_idx_first_prediction % 24 == 0))


class PaddedNormalDistributionLoss(NormalDistributionLoss):
    """Same Gaussian NLL as NormalDistributionLoss. Training windows shorter than 24 h (min_prediction_length=1) are
    zero-padded, and torch rejects 0 as outside the softplus support before pytorch-forecasting masks the padded steps.
    Padded steps get a dummy positive value here; they are masked out afterwards, so the loss is unchanged.
    All real targets are > 0 (min 3.4e-7), so they pass through untouched."""
    def loss(self, y_pred, y_actual):
        y_actual = torch.where(y_actual > 0, y_actual, torch.ones_like(y_actual))
        return super().loss(y_pred, y_actual)


MODELS = {'tft': TemporalFusionTransformer, 'lstm': RecurrentNetwork, 'gru': RecurrentNetwork,
          'deepar_lstm': DeepAR, 'deepar_gru': DeepAR}
# Quantile-trained LSTM / GRU / Vanilla Transformer, same QuantileLoss as TFT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantile_models import QuantileRNN, QuantileTransformer
MODELS.update({'qlstm': QuantileRNN, 'qgru': QuantileRNN, 'qtransformer': QuantileTransformer})
QUANTILE_BASELINES = ('qlstm', 'qgru', 'qtransformer')
# Vanilla Transformer point baseline of Tables 5-7: same network as qtransformer, RMSE loss, 1 output
MODELS['transformer'] = QuantileTransformer
NEW_BASELINES = QUANTILE_BASELINES + ('transformer',)


def loss_kind(name, loss):
    """TFT follows --loss. LSTM/GRU are the manuscript's RMSE point baselines (RecurrentNetwork has no quantile loss).
    deepar_lstm / deepar_gru are the probabilistic LSTM / GRU baselines (Gaussian output -> quantiles)."""
    if name == 'tft':
        return loss
    if name in QUANTILE_BASELINES:
        return 'quantile'
    if name == 'transformer':
        return 'rmse'
    return 'rmse' if name in ('lstm', 'gru') else 'distribution'


def make_model(name, train_ds, loss, lr):
    if name == 'tft':          # Table 5 architecture
        L = QuantileLoss(quantiles=Q) if loss == 'quantile' else RMSE()
        return TemporalFusionTransformer.from_dataset(
            train_ds, hidden_size=32, lstm_layers=1, attention_head_size=1, hidden_continuous_size=16, dropout=0.1,
            learning_rate=lr, loss=L, optimizer='adam', reduce_on_plateau_patience=4, log_interval=-1)
    if name in ('qlstm', 'qgru'):  # Table 5 architecture, quantile output
        return QuantileRNN.from_dataset(
            train_ds, cell_type=name[1:].upper(), hidden_size=32, rnn_layers=2, dropout=0.1, learning_rate=lr,
            loss=QuantileLoss(quantiles=Q), optimizer='adam', reduce_on_plateau_patience=4)
    if name == 'transformer':  # Table 5 Vanilla Transformer, RMSE point forecast
        return QuantileTransformer.from_dataset(
            train_ds, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1,
            max_encoder_length=ENC, max_prediction_length=PRED, learning_rate=lr,
            loss=RMSE(), optimizer='adam', reduce_on_plateau_patience=4)
    if name == 'qtransformer':  # Table 5 Vanilla Transformer, quantile output
        return QuantileTransformer.from_dataset(
            train_ds, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1,
            max_encoder_length=ENC, max_prediction_length=PRED, learning_rate=lr,
            loss=QuantileLoss(quantiles=Q), optimizer='adam', reduce_on_plateau_patience=4)
    if name in ('lstm', 'gru'):  # Table 5 architecture
        return RecurrentNetwork.from_dataset(
            train_ds, cell_type=name.upper(), hidden_size=32, rnn_layers=2, dropout=0.1, learning_rate=lr, loss=RMSE(),
            reduce_on_plateau_patience=4)
    return DeepAR.from_dataset(
        train_ds, cell_type=name.split('_')[1].upper(), hidden_size=32, rnn_layers=2, dropout=0.1, learning_rate=lr,
        loss=PaddedNormalDistributionLoss(quantiles=Q), reduce_on_plateau_patience=4)


def patch_unknown_embedding(model):
    """Unknown building_id maps to the NaN class (index 0), which never appears in training.
    Give it the mean of the trained building embeddings (same idea as the released notebook)."""
    emb = model.input_embeddings if hasattr(model, 'input_embeddings') else model.embeddings
    w = emb['building_id'].weight.data
    w[0] = w[1:].mean(0)


def to_frame(pred, data, fold, scope, model_name, loss):
    out = pred.output.detach().cpu().numpy()                       # (n, 24, nq) or (n, 24)
    y = pred.y[0].detach().cpu().numpy()
    ix = pred.index.reset_index(drop=True)
    n = len(ix)
    origin = T0 + pd.to_timedelta(ix.time_idx.values, unit='h')
    rows = pd.DataFrame({
        'building_id': np.repeat(ix.building_id.values, PRED),
        'origin': np.repeat(origin.values, PRED),
        'horizon': np.tile(np.arange(1, PRED + 1), n),
        'y': y.reshape(-1)})
    rows['target_timestamp'] = rows.origin + pd.to_timedelta(rows.horizon - 1, unit='h')
    if out.ndim == 3:
        for j, q in enumerate(Q):
            rows[f'q{q}'] = out[..., j].reshape(-1)
        rows['point'] = rows['q0.5']
    else:
        rows['point'] = out.reshape(-1)
    rows['fold'] = fold; rows['scope'] = scope; rows['model'] = model_name; rows['loss'] = loss
    return rows


def run(d, folds, k, name, a):
    pl.seed_everything(SEED, workers=True)
    lk = loss_kind(name, a.loss)
    # --monitor val_MAE: early stopping + checkpoint selection on validation MAE.
    # Such runs get '_valmae' in their tag / loss label so they never overwrite the val_loss-selected runs.
    sel = '' if a.monitor == 'val_loss' else '_valmae'
    tag = f'{name}_{lk}{sel}_{a.normalizer}_fold{k}'
    if os.path.exists(os.path.join(a.out, 'logs', tag + '.json')):
        print(f'[skip] {tag} already finished', flush=True)
        return
    unseen_ids = [b for b, f in folds.items() if f == k]
    seen = d[~d.building_id.isin(unseen_ids)]
    unseen = d[d.building_id.isin(unseen_ids)]
    tr = build_train(seen, a.normalizer)
    va = daily_eval_set(tr, seen, TRAIN_END, VAL_END)
    nw = a.workers
    tl = tr.to_dataloader(train=True, batch_size=a.batch, num_workers=nw, persistent_workers=nw > 0)
    vl = va.to_dataloader(train=False, batch_size=a.batch * 2, num_workers=nw, persistent_workers=nw > 0)
    m = make_model(name, tr, a.loss, a.lr)
    ckdir = os.path.join(a.out, 'checkpoints')
    ck = ModelCheckpoint(dirpath=ckdir, filename=tag + '-{epoch:02d}-{' + a.monitor + ':.5f}',
                         monitor=a.monitor, mode='min', save_top_k=1, save_last=True)
    ck.CHECKPOINT_NAME_LAST = tag + '-last'
    # Pause/resume: continue from this fold's last finished epoch if a previous run was stopped.
    # Older runs (before save_last existed) only have the best checkpoint, so fall back to that.
    resume = os.path.join(ckdir, tag + '-last.ckpt')
    if not os.path.exists(resume):
        olds = sorted(glob.glob(os.path.join(ckdir, glob.escape(tag) + '-epoch=*.ckpt')), key=os.path.getmtime)
        resume = olds[-1] if olds else None
    if resume:
        print(f'[resume] {tag} from {os.path.basename(resume)}', flush=True)
    trainer = pl.Trainer(
        max_epochs=1 if a.smoke else a.max_epochs, accelerator=a.accelerator, devices=1, gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor=a.monitor, min_delta=1e-5, patience=3, mode='min'), ck],
        limit_train_batches=5 if a.smoke else 1.0, limit_val_batches=3 if a.smoke else 1.0,
        logger=pl.loggers.CSVLogger(os.path.join(a.out, 'logs'), name=tag), enable_model_summary=False,
        deterministic=False)
    t0 = time.time()
    trainer.fit(m, train_dataloaders=tl, val_dataloaders=vl, ckpt_path=resume, weights_only=False)
    # checkpoint was written by this run; PyTorch>=2.6 defaults weights_only=True, which rejects pytorch-forecasting normalizers
    best = MODELS[name].load_from_checkpoint(ck.best_model_path, weights_only=False)
    patch_unknown_embedding(best)
    mode = 'prediction' if lk == 'rmse' else 'quantiles'
    frames = []
    for scope, data in [('seen', seen), ('unseen', unseen)]:
        ds = daily_eval_set(tr, data, VAL_END, TEST_END)
        dl = ds.to_dataloader(train=False, batch_size=a.batch * 2, num_workers=0)
        p = best.predict(dl, mode=mode, return_index=True, return_y=True,
                         trainer_kwargs=dict(accelerator=a.accelerator, devices=1, logger=False))
        frames.append(to_frame(p, data, k, scope, name, lk + sel))
    r = pd.concat(frames, ignore_index=True)
    r['normalizer'] = a.normalizer
    os.makedirs(os.path.join(a.out, 'predictions'), exist_ok=True)
    r.to_parquet(os.path.join(a.out, 'predictions', tag + '.parquet'))
    log = dict(tag=tag, fold=k, n_seen=int(seen.building_id.nunique()), n_unseen=len(unseen_ids),
               unseen_ids=sorted(unseen_ids), best_val_loss=float(ck.best_model_score),
               best_ckpt=ck.best_model_path, epochs=int(trainer.current_epoch), minutes=(time.time() - t0) / 60,
               lr=a.lr, batch=a.batch, normalizer=a.normalizer, loss=lk + sel, monitor=a.monitor,
               mae_seen=float((r[r.scope == 'seen'].point - r[r.scope == 'seen'].y).abs().mean()),
               mae_unseen=float((r[r.scope == 'unseen'].point - r[r.scope == 'unseen'].y).abs().mean()))
    json.dump(log, open(os.path.join(a.out, 'logs', tag + '.json'), 'w'), indent=1)
    print(json.dumps({k_: v for k_, v in log.items() if k_ != 'unseen_ids'}, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--model', default='all',
                   help='tft | lstm | gru | deepar_lstm | deepar_gru | qlstm | qgru | qtransformer | all '
                        '(all = the original five; the quantile baselines are run by name)')
    p.add_argument('--fold', default='all', help='0 | 1 | 2 | all')
    p.add_argument('--loss', default='quantile', choices=['quantile', 'rmse'])
    p.add_argument('--normalizer', default='encoder', choices=['encoder', 'group'])
    p.add_argument('--monitor', default='val_loss', choices=['val_loss', 'val_MAE'],
                   help='metric for early stopping and best-checkpoint selection (val_MAE: DeepAR rerun)')
    p.add_argument('--max-epochs', type=int, default=30); p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch', type=int, default=512); p.add_argument('--workers', type=int, default=0)
    p.add_argument('--accelerator', default='gpu' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, 'logs'), exist_ok=True)
    d = load(a.data, a.smoke)
    folds = make_folds(d)
    fdf = pd.Series(folds, name='fold').rename_axis('building_id').reset_index()
    fdf.to_csv(os.path.join(a.out, 'folds.csv'), index=False)
    print('fold sizes', fdf.fold.value_counts().sort_index().to_dict(), flush=True)
    models = [m for m in MODELS if m not in NEW_BASELINES] if a.model == 'all' else [a.model]
    ks = [0, 1, 2] if a.fold == 'all' else [int(a.fold)]
    for name in models:
        for k in ks:
            run(d, folds, k, name, a)


if __name__ == '__main__':
    main()
