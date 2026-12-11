"""Figures 5-7: coverage of the 80% interval before and after calibration, and 24-hour forecasts of one seen and one
unseen building on 2017-11-14. Run kfold_eval.py and rule1_cqr.py first.
Usage: python make_figures.py runs/kfold"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = sys.argv[1]
EV = os.path.join(RUNS, 'eval'); PRED = os.path.join(RUNS, 'predictions')
OUT = os.path.join(RUNS, 'figures'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'Actual': '#0b0b0b', 'LSTM': '#008300', 'GRU': '#6250d6', 'Vanilla Transformer': '#eda100', 'TFT': '#2a78d6'}

# ---- Fig 5
r3 = pd.read_csv(os.path.join(EV, 'rule1_cqr', 'table_R3.csv')).set_index(['interval', 'scope'])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
x = np.arange(2); w = 0.36
for j, (iv, lab, c) in enumerate([('uncalibrated', 'Uncalibrated', '#86b6ef'), ('cqr_cal_unseen_val', 'CQR-calibrated', '#2a78d6')]):
    vals = [100 * r3.loc[(iv, s), 'coverage'] for s in ('seen', 'unseen')]
    b = ax.bar(x + (j - 0.5) * w, vals, w, color=c, label=lab, edgecolor='white')
    for xi, v in zip(x + (j - 0.5) * w, vals):
        ax.text(xi, v + 1, f'{v:.2f}%', ha='center', fontsize=10)
ax.axhline(80, color='#52514e', ls='--', lw=1, label='Nominal 80%')
ax.set_xticks(x); ax.set_xticklabels(['Temporal generalization\n(seen buildings)', 'Building generalization\n(unseen buildings)'])
ax.set_ylabel('Empirical coverage (%)'); ax.set_ylim(0, 100); ax.legend(loc='lower right', frameon=False)
ax.set_title('TFT 80% prediction interval, mean over three folds', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig5_coverage_k3.png'), dpi=200); plt.close(fig)

# ---- Fig 6 / 7
CASES = {'Bobcat_office_Justine': ('seen', 'fig6_seen_case_k3.png'), 'Bobcat_office_Melody': ('unseen', 'fig7_unseen_case_k3.png')}
models = [('LSTM', 'lstm_rmse_encoder'), ('GRU', 'gru_rmse_encoder'), ('Vanilla Transformer', 'transformer_rmse_encoder'), ('TFT', 'tft_quantile_encoder')]
frames = {}
for lab, tag in models:
    fs = glob.glob(os.path.join(PRED, f'{tag}_fold*.parquet'))
    if fs:
        frames[lab] = pd.concat([pd.read_parquet(f, filters=[('building_id', 'in', list(CASES))]) for f in fs])
for b, (scope, fn) in CASES.items():
    t = frames['TFT']; t = t[(t.building_id == b) & (t.scope == scope)]
    fold = sorted(t.fold.unique())[0]; t = t[t.fold == fold]
    best = pd.Timestamp('2017-11-14')
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    tt = t[t.origin == best].sort_values('horizon')
    hrs = np.arange(24)
    ax.fill_between(hrs, tt['q0.1'], tt['q0.9'], color=COL['TFT'], alpha=0.15, lw=0, label='TFT 80% interval')
    ax.plot(hrs, tt.y.values, color=COL['Actual'], lw=2.2, marker='o', ms=4, label='Actual')
    for lab, _ in models:
        if lab not in frames:
            continue
        g = frames[lab]; g = g[(g.building_id == b) & (g.scope == scope) & (g.fold == fold) & (g.origin == best)].sort_values('horizon')
        if len(g) != 24:
            print('  missing', lab, 'fold', fold); continue
        ax.plot(hrs, g.point.values, color=COL[lab], lw=1.8, ls='--' if lab != 'TFT' else '-', label=lab)
    ax.set_xlabel('Hour'); ax.set_ylabel('Load intensity (kWh per ping)')
    ax.set_title(f'{b}, {pd.Timestamp(best):%Y-%m-%d} ({scope} building, fold {fold})', fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=3); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fn), dpi=200); plt.close(fig)
    print(fn, b, scope, 'fold', fold, 'day', best)
print('fig5 ok')
