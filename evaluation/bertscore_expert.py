"""BERTScore of the expert-rated outputs and its agreement with the ratings (Sections 3.5.3 and 4.4.2).

Reference of each output = the case data shown to the raters + the fixed reference material. Backbone bert-base-chinese
(the bert-score default for lang='zh': 8th layer, no idf), reported raw and rescaled with the published baseline.
As a comparison, each output is also scored against the material of the other cases (--mismatched, slower).

Inputs: the output file of llm/run_ablation.py and the ratings CSV described in expert_ratings.py. Both are not in this
repository; see the data availability statement of the paper.
Usage: python evaluation/bertscore_expert.py out_gpt4omini.jsonl ratings.csv llm/cases_v2.json llm/fixed_context_C_fixed.txt
"""
import argparse, json
import numpy as np, pandas as pd
from bert_score import score
from scipy.stats import binomtest, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument('outputs'); ap.add_argument('ratings'); ap.add_argument('cases'); ap.add_argument('fixed')
ap.add_argument('--mismatched', action='store_true')
a = ap.parse_args()


def case_text(c):
    """case data as shown to the raters"""
    if c['type'] == 'interval':
        return f"預測區間超出｜{c['timestamp']}｜用電強度 {c['load_intensity']}｜80% 區間 {c['q10']}–{c['q90']}"
    if c['type'] == 'schedule':
        return f"時段違常｜{c['timestamp']}｜用電強度 {c['load_intensity']}｜離峰基線 {c['baseline']}｜{c['ratio']} 倍"
    if c['type'] == 'peer':
        return f"同儕落後｜EUI {c['EUI']}｜同儕第 {c['percentile'] * 100:.1f} 百分位"
    return f"正常（三條規則皆未觸發）｜{c['timestamp']}｜用電強度 {c['load_intensity']}"


R = pd.read_csv(a.ratings)
fixed = open(a.fixed, encoding='utf-8').read()
case = {c['case_id']: case_text(c) for c in json.load(open(a.cases, encoding='utf-8'))}
text = {}
for l in open(a.outputs, encoding='utf-8'):
    r = json.loads(l); text[(r['case_id'], r['config'])] = r['output']
ids = sorted(set(zip(R.case_id, R.config)))
cand = [text[i] for i in ids]; ref = [case[i[0]] + '\n' + fixed for i in ids]

CR = ['evidence', 'appropriateness', 'actionability']
expert = R.groupby(['case_id', 'config'])[CR].mean().loc[ids]
for rescale in (False, True):
    P, Rc, F = (x.numpy() for x in score(cand, ref, lang='zh', rescale_with_baseline=rescale))
    print('\nrescaled' if rescale else '\nraw')
    for n, x in (('precision', P), ('recall', Rc), ('F1', F)):
        rho = [spearmanr(x, expert[c]) for c in CR]
        print(f'  {n:9s} mean {x.mean():.3f} SD {x.std(ddof=1):.3f} range {x.min():.3f}-{x.max():.3f}  Spearman ' +
              ', '.join(f'{c} {s.statistic:.2f} (p = {s.pvalue:.3f})' for c, s in zip(CR, rho)))
    if not rescale: f1 = dict(zip(ids, F))

pref = R.drop_duplicates(['rater', 'case_id'])
pref = pref[pref.preferred_config.isin(['G2', 'G4'])]
hit = sum((f1[(c, 'G4')] > f1[(c, 'G2')]) == (p == 'G4') for c, p in zip(pref.case_id, pref.preferred_config))
print(f'\npreferred output has the higher F1: {hit} of {len(pref)}, binomial p = {binomtest(hit, len(pref)).pvalue:.2f}')

if a.mismatched:
    cs = sorted({i[0] for i in ids}); pairs = [(i, k) for i in ids for k in cs if k != i[0]]
    F = score([text[i] for i, _ in pairs], [case[k] + '\n' + fixed for _, k in pairs], lang='zh')[2].numpy()
    print(f'mean F1 against the material of the other cases: {F.mean():.3f}')
