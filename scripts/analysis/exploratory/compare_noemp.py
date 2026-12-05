#!/usr/bin/env python3
"""
Robustness 2026-11-26: LASSO without labor variables (spec N) vs the main LASSO (spec B).

Labor variables (head employed, share of adults employed, head self-employed) are measured in the
census by one main-activity question and in CASEN by the labor module; census employment is 1-13 pp
lower (2002 heads 0.62 vs 0.75). Spec N drops them. Compares, by census year:
  held-out-comuna R2 and census/CASEN mean-income ratio (B_inter/models/model_performance*.csv),
  poverty gaps vs the non-indigenous (results/tables/poverty_by_people.csv vs
  B_inter/simulations/poverty_by_people_N.csv).
Output: B_inter/models/compare_noemp.md (printed too).
"""
import os
import pandas as pd
from scripts.directories import data_inter, results_tables

MOD = os.path.join(data_inter, 'models'); SIM = os.path.join(data_inter, 'simulations')
perf = pd.concat([pd.read_csv(os.path.join(MOD, 'model_performance.csv')),
                  pd.read_csv(os.path.join(MOD, 'model_performance_variant.csv'))])
perf = perf[perf.spec.isin(['A', 'B', 'N'])].pivot_table(index='year', columns='spec', values=['r2_cv', 'ratio'])
b = pd.read_csv(os.path.join(results_tables, 'poverty_by_people.csv'))
n = pd.read_csv(os.path.join(SIM, 'poverty_by_people_N.csv'))
key = ['year', 'label']
g = b[key + ['poor', 'diff', 'lo95', 'hi95']].merge(n[key + ['poor', 'diff', 'lo95', 'hi95']], on=key, suffixes=('_B', '_N'))
g['d_diff'] = g.diff_N - g.diff_B
for c in g.columns:
    if c not in key:
        g[c] = (100 * g[c]).round(1)
out = ['# LASSO without labor variables (N) vs main LASSO (B)', '', '## Fit and census/CASEN mean income', '',
       '```\n' + perf.round(3).to_string() + '\n```', '', '## Poverty (%) and gap vs non-indigenous (pp); d_diff = N - B', '',
       '```\n' + g.to_string(index=False) + '\n```']
txt = '\n'.join(out)
open(os.path.join(MOD, 'compare_noemp.md'), 'w').write(txt + '\n')
print(txt)
