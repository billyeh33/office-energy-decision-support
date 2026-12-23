"""Automatic measures of the LLM configurations (Table 15), from the output files of llm/run_ablation.py.

For each model and configuration: share of outputs that cite at least one savings percentage that is not in the fixed
reference material, and mean tokens per case.
Usage: python evaluation/config_summary.py out_gpt4omini.jsonl out_qwen3.jsonl
"""
import sys, json
import pandas as pd

d = pd.DataFrame([json.loads(l) for f in sys.argv[1:] for l in open(f, encoding='utf-8')])
d['unsupported'] = d.citation_violations.map(len) > 0
t = d.groupby(['model', 'config']).agg(cases=('case_id', 'nunique'), unsupported_savings_pct=('unsupported', 'mean'),
                                       tokens_per_case=('tokens', 'mean'))
t['unsupported_savings_pct'] = (100 * t.unsupported_savings_pct).round(1)
print(t.round(0).astype({'tokens_per_case': int}).to_string())
