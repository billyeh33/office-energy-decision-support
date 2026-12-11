"""Quantile-trained baselines: LSTM, GRU and the Vanilla Transformer trained with the same
QuantileLoss as TFT (7 quantiles 0.05..0.95), on the same TimeSeriesDataSet / EncoderNormalizer pipeline.

pytorch-forecasting's RecurrentNetwork refuses QuantileLoss (it is autoregressive and feeds its point prediction back,
see rnn/_rnn.py: "QuantileLoss does not work with recurrent network"), so the quantile RNN is written here:

QuantileRNN (cell LSTM or GRU, Table 5: hidden 32, 2 layers, dropout 0.1)
    encoder: the RNN reads the 168 h history (all inputs incl. the normalised target);
    decoder: the same RNN continues from the encoder state over the 24 h of known future inputs
             (weather, calendar, time index; the target column is set to 0, so no future target is seen);
    output : linear layer hidden -> 7 quantiles at every horizon step (direct multi-horizon, not autoregressive).

QuantileTransformer (the released Vanilla Transformer, Optuna.ipynb `VanillaTransformerNet`, Table 5:
    d_model 64, 4 heads, 2 encoder layers, feed-forward 128, dropout 0.1)
    encoder-only, as released: embeddings + continuous inputs of the history -> linear -> + sinusoidal position
    encoding -> TransformerEncoder -> representation of the last history step -> linear -> 24 x 7 quantiles.
    Differences to the released code: (1) 7-quantile output and QuantileLoss instead of a 24-value RMSE output;
    (2) output in the normalised space and de-normalised by the dataset's EncoderNormalizer like every other model
    (the released model regressed raw values); (3) the representation is taken at the last VALID history step and
    padded steps are masked (the released code took position -1, which is padding when the history is < 168 h);
    (4) categorical embedding sizes follow pytorch-forecasting's heuristic.
"""
from copy import copy
import math

import torch
import torch.nn as nn

from pytorch_forecasting.metrics import MAE, MAPE, RMSE, SMAPE, QuantileLoss
from pytorch_forecasting.models.base import BaseModelWithCovariates
from pytorch_forecasting.models.nn import MultiEmbedding, get_rnn



class _QuantileBase(BaseModelWithCovariates):
    @classmethod
    def from_dataset(cls, dataset, **kwargs):
        new_kwargs = copy(kwargs)
        new_kwargs.update(cls.deduce_default_output_parameters(dataset=dataset, kwargs=kwargs, default_loss=QuantileLoss()))
        new_kwargs.setdefault('target', dataset.target)   # needed by target_positions (decoder target is zeroed)
        return super().from_dataset(dataset, **new_kwargs)

    def _inputs(self, x_cat, x_cont, zero_target):
        cont = x_cont.clone()
        if zero_target:
            cont[..., self.target_positions] = 0.0
        emb = self.embeddings(x_cat)
        return torch.cat([cont] + list(emb.values()), dim=-1)


class QuantileRNN(_QuantileBase):
    def __init__(self, cell_type='LSTM', hidden_size=32, rnn_layers=2, dropout=0.1,
                 static_categoricals=None, static_reals=None, time_varying_categoricals_encoder=None,
                 time_varying_categoricals_decoder=None, categorical_groups=None, time_varying_reals_encoder=None,
                 time_varying_reals_decoder=None, embedding_sizes=None, embedding_paddings=None, embedding_labels=None,
                 x_reals=None, x_categoricals=None, output_size=7, target=None, loss=None, logging_metrics=None,
                 **kwargs):
        static_categoricals = static_categoricals or []; static_reals = static_reals or []
        time_varying_categoricals_encoder = time_varying_categoricals_encoder or []
        time_varying_categoricals_decoder = time_varying_categoricals_decoder or []
        time_varying_reals_encoder = time_varying_reals_encoder or []
        time_varying_reals_decoder = time_varying_reals_decoder or []
        categorical_groups = categorical_groups or {}; embedding_sizes = embedding_sizes or {}
        embedding_paddings = embedding_paddings or []; embedding_labels = embedding_labels or {}
        x_reals = x_reals or []; x_categoricals = x_categoricals or []
        loss = QuantileLoss() if loss is None else loss
        logging_metrics = nn.ModuleList([SMAPE(), MAE(), RMSE(), MAPE()]) if logging_metrics is None else logging_metrics
        self.save_hyperparameters()   # incl. loss, so load_from_checkpoint restores the same 7 quantiles
        super().__init__(loss=loss, logging_metrics=logging_metrics, **kwargs)
        h = self.hparams
        self.embeddings = MultiEmbedding(embedding_sizes=h.embedding_sizes, embedding_paddings=h.embedding_paddings,
                                         categorical_groups=h.categorical_groups, x_categoricals=h.x_categoricals)
        input_size = len(h.x_reals) + sum(self.embeddings.output_size.values())
        self.rnn = get_rnn(cell_type)(input_size=input_size, hidden_size=hidden_size, num_layers=rnn_layers,
                                      dropout=dropout if rnn_layers > 1 else 0, batch_first=True)
        self.output_projector = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        enc = self._inputs(x['encoder_cat'], x['encoder_cont'], zero_target=False)
        _, state = self.rnn(enc, lengths=x['encoder_lengths'], enforce_sorted=False)
        dec = self._inputs(x['decoder_cat'], x['decoder_cont'], zero_target=True)
        out, _ = self.rnn(dec, state, lengths=x['decoder_lengths'], enforce_sorted=False)
        pred = self.transform_output(self.output_projector(out), target_scale=x['target_scale'])
        return self.to_network_output(prediction=pred)


class QuantileTransformer(_QuantileBase):
    def __init__(self, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1,
                 max_encoder_length=168, max_prediction_length=24,
                 static_categoricals=None, static_reals=None, time_varying_categoricals_encoder=None,
                 time_varying_categoricals_decoder=None, categorical_groups=None, time_varying_reals_encoder=None,
                 time_varying_reals_decoder=None, embedding_sizes=None, embedding_paddings=None, embedding_labels=None,
                 x_reals=None, x_categoricals=None, output_size=7, target=None, loss=None, logging_metrics=None,
                 **kwargs):
        static_categoricals = static_categoricals or []; static_reals = static_reals or []
        time_varying_categoricals_encoder = time_varying_categoricals_encoder or []
        time_varying_categoricals_decoder = time_varying_categoricals_decoder or []
        time_varying_reals_encoder = time_varying_reals_encoder or []
        time_varying_reals_decoder = time_varying_reals_decoder or []
        categorical_groups = categorical_groups or {}; embedding_sizes = embedding_sizes or {}
        embedding_paddings = embedding_paddings or []; embedding_labels = embedding_labels or {}
        x_reals = x_reals or []; x_categoricals = x_categoricals or []
        loss = QuantileLoss() if loss is None else loss
        logging_metrics = nn.ModuleList([SMAPE(), MAE(), RMSE(), MAPE()]) if logging_metrics is None else logging_metrics
        self.save_hyperparameters()   # incl. loss, so load_from_checkpoint restores the same 7 quantiles
        super().__init__(loss=loss, logging_metrics=logging_metrics, **kwargs)
        h = self.hparams
        self.embeddings = MultiEmbedding(embedding_sizes=h.embedding_sizes, embedding_paddings=h.embedding_paddings,
                                         categorical_groups=h.categorical_groups, x_categoricals=h.x_categoricals)
        input_size = len(h.x_reals) + sum(self.embeddings.output_size.values())
        self.input_projection = nn.Linear(input_size, d_model)
        n = max_encoder_length + 1
        pe = torch.zeros(n, d_model)
        pos = torch.arange(n).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pos_encoding', pe)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_projection = nn.Linear(d_model, max_prediction_length * output_size)

    def forward(self, x):
        z = self.input_projection(self._inputs(x['encoder_cat'], x['encoder_cont'], zero_target=False))
        L = z.size(1)
        z = z + self.pos_encoding[:L].unsqueeze(0)
        lengths = x['encoder_lengths']
        pad = torch.arange(L, device=z.device).unsqueeze(0) >= lengths.unsqueeze(1)   # sequences are right-padded
        z = self.encoder(z, src_key_padding_mask=pad)
        last = z[torch.arange(z.size(0), device=z.device), lengths - 1]
        out = self.output_projection(last).view(z.size(0), self.hparams.max_prediction_length, self.hparams.output_size)
        out = out[:, :x['decoder_cont'].size(1)]
        if self.hparams.output_size == 1:   # point loss (RMSE): (batch, horizon)
            out = out[..., 0]
        pred = self.transform_output(out, target_scale=x['target_scale'])
        return self.to_network_output(prediction=pred)
