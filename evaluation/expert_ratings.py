"""Statistics of the blind expert evaluation (Table 16, the expert columns of Table 15, Section 4.4.2).

Input: a CSV with one row per rater and rated output:
  rater, case_id, case_type (interval / schedule / peer / normal), config (G2 / G4),
  evidence, appropriateness, actionability (1-5, empty = not rated), preferred_config (G2 / G4 / tie)
The ratings themselves are not in this repository; see the data availability statement of the paper.
Usage: python evaluation/expert_ratings.py ratings.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

CR = ['evidence', 'appropriateness', 'actionability']
d = pd.read_csv(sys.argv[1])


def kappa(m):
    """quadratic-weighted Cohen's kappa of the two raters, five-point scale"""
    w = d.pivot(index=['case_id', 'config'], columns='rater', values=m).dropna().astype(int) - 1
    O = np.zeros((5, 5))
    for a, b in w.values: O[a, b] += 1
    O /= O.sum(); i, j = np.indices((5, 5)); W = (i - j) ** 2
    return 1 - (W * O).sum() / (W * np.outer(O.sum(1), O.sum(0))).sum()


print('Mean by case type and configuration (Table 16)')
t = d.groupby(['case_type', 'config'])[CR].mean()
print(t.loc[['interval', 'schedule', 'peer', 'normal']].round(2).to_string())
print('\nOverall\n' + d.groupby('config')[CR].mean().round(2).to_string())
print('\nG4 - G2 on case means of the raters (Wilcoxon signed-rank), and inter-rater agreement')
for m in CR:
    q = d.groupby(['case_id', 'config'])[m].mean().unstack(); x = (q.G4 - q.G2).dropna()
    print(f'  {m:16s} diff {x.mean():+.2f}  p = {wilcoxon(x).pvalue:.3f}  weighted kappa = {kappa(m):.2f}')
d['mean3'] = d[CR].mean(axis=1)
d['triggered'] = np.where(d.case_type == 'normal', 'normal', 'triggered')
print('\nMean of the three criteria\n' + d.groupby(['triggered', 'config']).mean3.mean().round(2).to_string())
print('\nPreferences', d.drop_duplicates(['rater', 'case_id']).preferred_config.value_counts().to_dict())
