# Office building energy decision support: revision code

Code for the experiments in the paper *A Decision Support Framework for Office Building Energy Management Integrating
Cross-Building Electricity Forecasting and LLM-Assisted Recommendations*: cross-validated load forecasting, interval calibration, rule-based
anomaly detection, and the structured two-stage LLM pipeline.

The notebooks of the original study are at
[dzkptn666/Office-Energy-Decision-Support-with-Forecasting-and-AI-Agents](https://github.com/dzkptn666/Office-Energy-Decision-Support-with-Forecasting-and-AI-Agents).
The fixed reference context (`llm/fixed_context_C_fixed.txt`) and the design of the Vanilla Transformer baseline come from
that repository. The scripts here were written for the revised experiments; the use of AI tools is declared in the paper.

## Contents

| Path | Purpose | Paper |
|---|---|---|
| `data/office279/` | Prepared hourly data of 279 office buildings, 2016-2017 | 3.1, 4.1 |
| `forecasting/kfold_retrain.py` | Training with site-stratified three-fold building cross-validation | 4.1, 4.2 |
| `forecasting/quantile_models.py` | Quantile LSTM, GRU and Vanilla Transformer | 4.2.3 |
| `forecasting/chronos2_zeroshot.py` | Zero-shot Chronos-2 with the same 168 h history | 4.2.1 |
| `forecasting/kfold_eval.py`, `interval_score.py` | MAE, RMSE, R2, CRPS, coverage, width, interval score | Tables 8, 10 |
| `forecasting/significance_tests.py` | Diebold-Mariano and Wilcoxon tests | 4.2 |
| `forecasting/tft_predict_val.py`, `rule1_cqr.py` | Conformal calibration; Rule 1 precision and alert workload | Tables 11, 13, 14 |
| `forecasting/rule2_min2h.py`, `rule3_sweep.py` | Rule 2 and Rule 3: injection tests, filter, threshold | 4.3.4 |
| `forecasting/rules_workload.py` | Rule 2 and Rule 3: labelled synthetic set and alert workload | Tables 13, 14 |
| `forecasting/make_figures.py` | Figures 5-7 | Figures 5-7 |
| `llm/run_ablation.py` | **LangGraph pipeline** and the configurations G1-G4 | 3.3, 3.4, 4.4.1 |
| `llm/cases_v2.json` | The 50 cases | 4.4.1 |
| `llm/build_cases.py`, `add_rule1_cases.py`, `check_cases.py` | Case selection and check against the data | 4.4.1 |
| `evaluation/config_summary.py` | Unsupported savings figures and tokens per case, G1-G4 | Table 15 |
| `evaluation/expert_ratings.py` | Expert ratings: means, Wilcoxon tests, weighted kappa, preferences | Tables 15, 16 |
| `evaluation/bertscore_expert.py` | BERTScore of the rated outputs and its agreement with the ratings | 3.5.3, 4.4.2 |

## Setup

Python 3.11 or later; a CUDA GPU is recommended for training.

```
pip install -r requirements.txt
```

## Two-stage LLM pipeline

`llm/run_ablation.py` builds both variants with LangGraph:

- single call (G1, G2): `suggestion_generation`
- two stages (G3, G4): `decision_reasoning` -> `suggestion_generation`

G2 and G4 use the fixed reference context; G1 and G3 do not. The first node stores a `rationale` and passes an
`instruction` to the second node.

```
# show the prompts without calling a model
python llm/run_ablation.py llm/cases_v2.json llm/fixed_context_C_fixed.txt out.jsonl --dry-run

# GPT-4o-mini, G1-G4 (set OPENAI_API_KEY in the environment first)
python llm/run_ablation.py llm/cases_v2.json llm/fixed_context_C_fixed.txt out_gpt4omini.jsonl --model gpt-4o-mini

# Qwen3-14B, local
ollama create qwen3-14b-16k -f llm/Modelfile_qwen3_14b_16k
python llm/run_ablation.py llm/cases_v2.json llm/fixed_context_C_fixed.txt out_qwen3.jsonl --provider ollama --model qwen3-14b-16k --configs G2,G4
```

Prompts and outputs are in Chinese; the paper shows translations. LLM outputs vary between runs.

## Forecasting experiments

```
python forecasting/kfold_retrain.py --data data/office279 --out runs/kfold --model tft --fold 0 --smoke   # quick test (use another --out)
python forecasting/kfold_retrain.py --data data/office279 --out runs/kfold --model tft --fold all
# repeat with --model lstm, gru, transformer, qlstm, qgru, qtransformer, and with --model tft --normalizer group
python forecasting/chronos2_zeroshot.py data/office279 runs
python forecasting/kfold_eval.py         --runs runs/kfold --data data/office279 --chronos chronos2_original=runs/chronos2_predictions.parquet
python forecasting/interval_score.py     --runs runs/kfold --data data/office279 --chronos chronos2_original=runs/chronos2_predictions.parquet
python forecasting/significance_tests.py --runs runs/kfold --data data/office279 --chronos chronos2_original=runs/chronos2_predictions.parquet
python forecasting/tft_predict_val.py    --data data/office279 --out runs/kfold
python forecasting/rule1_cqr.py          --runs runs/kfold --data data/office279
python forecasting/rule2_min2h.py        --data data/office279 --out runs/kfold/eval/rule2_min2h
python forecasting/rule3_sweep.py        --data data/office279 --out runs/kfold/eval/rule3_sweep
python forecasting/rules_workload.py       data/office279 runs/rules23_results.json
python forecasting/make_figures.py runs/kfold
```

## Evaluation of the recommendations

```
python evaluation/config_summary.py out_gpt4omini.jsonl out_qwen3.jsonl
python evaluation/expert_ratings.py ratings.csv
python evaluation/bertscore_expert.py out_gpt4omini.jsonl ratings.csv llm/cases_v2.json llm/fixed_context_C_fixed.txt
```

The `.jsonl` files are written by `llm/run_ablation.py`. The columns of `ratings.csv` are described in `expert_ratings.py`.

## Notes

- Load intensity in `data/` is in kWh/m2; results are in kWh per ping (1 ping = 3.305785 m2).
- GPU training is not fully deterministic, so retrained metrics differ slightly from the paper.
- The Holm adjustment depends on the number of models compared. The paper adjusts over all evaluated models, including
  additional ones not listed above, so adjusted p values from the commands above can be smaller.
- `rule2_min2h.py` and `rule3_sweep.py` draw their own random injections; precision and recall can differ from Table 13 in
  the third decimal, or by up to about 0.01 for Rule 3.
- In the ten Rule 1 cases the unit conversion was applied twice (see `add_rule1_cases.py` and Section 4.4.1).
- The synthetic injection test sets, the LLM input-output logs and the expert rating sheets are not included; they are
  available from the corresponding author upon reasonable request (data availability statement of the paper).
- The Rule 2 and Rule 3 recalls of Table 12 come from the notebooks of the original study.

## Data source and license

The data are derived from the [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2)
(Miller et al., 2020, *Scientific Data* 7, 368), licensed under CC BY-SA 4.0. Changes: office buildings selected, electricity
converted to load intensity, zero and missing readings interpolated, outliers winsorized, weather and calendar variables
joined. The files in `data/` are shared under the same CC BY-SA 4.0 license.
