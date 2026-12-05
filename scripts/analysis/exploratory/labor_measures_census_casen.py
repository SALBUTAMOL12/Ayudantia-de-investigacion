#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Which labor variables are measured alike in the census and CASEN? (option 1, 2026-11-27)

(a) Person employment rate by sex x age group, CASEN (weighted) vs census.
(b) Household-level candidate labor variables, CASEN (household weights) vs census.

CASEN 1992 persons are rebuilt from the raw file (01 does not save them), as in harmonize_1992.
The 2002 census is compared with CASEN 2003 (casen_2002_* files).
Output: B_inter/models/labor_measures.md
"""
import os
import numpy as np
import pandas as pd

from scripts.directories import data_inter

HARM = os.path.join(data_inter, 'harmonized'); MOD = os.path.join(data_inter, 'models')
AGE = [14, 24, 59, 200]; AGEL = ['15-24', '25-59', '60+']


def casen_1992_per():
    # pandas cannot read this Stata 110 file and pyreadstat is not installed: columns exported with R haven
    d = pd.read_csv(os.environ.get('CASEN1992_PER_CSV', '/tmp/claude-1000/-home-fj-research-eii/f72652e5-e3c0-49a2-a0b1-81cfd43e16f8/scratchpad/casen1992_per.csv'))
    d['hh_id'] = d.f.astype('int64'); d['age'] = d.edad.astype(float); d['female'] = (d.sexo == 2).astype(float)
    d['head'] = (d.pco1 == 1).astype(int); d['weight'] = d.expr.astype(float)
    d['employed'] = np.where(d.age < 15, np.nan, (d.o21 == 1).astype(float))
    return d[['hh_id', 'weight', 'female', 'age', 'head', 'employed']]


def load(src, year):
    if src == 'casen' and year == 1992:
        return casen_1992_per()
    p = pd.read_parquet(os.path.join(HARM, f'{src}_{year}_per.parquet'), columns=['hh_id', 'weight', 'female', 'age', 'head', 'employed'])
    if src == 'census':
        p['weight'] = 1.0
    return p


def hh_vars(p):
    p = p.copy()
    a = p.age >= 15; pm = (p.age.between(25, 59)) & (p.female == 0); pf = (p.age.between(25, 59)) & (p.female == 1)
    e = p.employed.fillna(0)
    p['ad'] = a.astype(float); p['emp'] = e * a
    p['pm'] = pm.astype(float); p['pm_emp'] = e * pm
    p['pf'] = pf.astype(float); p['pf_emp'] = e * pf
    p['m_emp'] = e * a * (p.female == 0); p['f_emp'] = e * a * (p.female == 1)
    p['head_emp'] = e * p['head']; p['is_head'] = p['head'].astype(float)
    p['head_male_emp'] = e * p['head'] * (p.female == 0)
    p['head_prime'] = p['head'] * p.age.between(25, 59)
    p['head_prime_emp'] = e * p['head_prime']
    g = p.groupby('hh_id')
    h = g[['ad', 'emp', 'pm', 'pm_emp', 'pf', 'pf_emp', 'm_emp', 'f_emp', 'head_emp', 'is_head', 'head_male_emp', 'head_prime', 'head_prime_emp']].sum()
    h['w'] = g.weight.first()
    out = pd.DataFrame({'w': h.w})
    out['head_employed'] = np.where(h.is_head > 0, h.head_emp, np.nan)
    out['frac_employed_adults'] = np.where(h.ad > 0, h.emp / h.ad.clip(lower=1), np.nan)
    out['any_adult_employed'] = (h.emp > 0).astype(float)
    out['two_plus_employed'] = (h.emp >= 2).astype(float)
    out['any_man_employed'] = (h.m_emp > 0).astype(float)
    out['any_woman_employed'] = (h.f_emp > 0).astype(float)
    out['any_primeman_employed'] = (h.pm_emp > 0).astype(float)
    out['frac_primemen_employed'] = np.where(h.pm > 0, h.pm_emp / h.pm.clip(lower=1), np.nan)
    out['frac_primewomen_employed'] = np.where(h.pf > 0, h.pf_emp / h.pf.clip(lower=1), np.nan)
    out['head_prime_employed'] = np.where(h.head_prime > 0, h.head_prime_emp, np.nan)
    out['emp_per_capita'] = h.emp / g.size()
    return out


def wmean(x, w):
    ok = x.notna(); return np.average(x[ok], weights=w[ok])


rows_p, rows_h = [], []
for year in [1992, 2002, 2017, 2024]:
    res = {}
    for src in ['casen', 'census']:
        p = load(src, year)
        q = p[p.age >= 15].copy()
        q['ag'] = pd.cut(q.age, AGE, labels=AGEL)
        for (f, ag), s in q.groupby(['female', 'ag'], observed=True):
            rows_p.append(dict(year=year, src=src, sex='F' if f == 1 else 'M', age=ag, rate=wmean(s.employed, s.weight)))
        h = hh_vars(p)
        for c in h.columns.drop('w'):
            rows_h.append(dict(year=year, src=src, var=c, mean=wmean(h[c], h.w)))
    print(year, 'done', flush=True)

P = pd.DataFrame(rows_p).pivot_table(index=['sex', 'age'], columns=['year', 'src'], values='rate')
H = pd.DataFrame(rows_h).pivot_table(index='var', columns=['year', 'src'], values='mean')
for y in [1992, 2002, 2017, 2024]:
    P[(y, 'diff')] = P[(y, 'census')] - P[(y, 'casen')]
    H[(y, 'diff')] = H[(y, 'census')] - H[(y, 'casen')]
P = P.sort_index(axis=1); H = H.sort_index(axis=1)
with open(os.path.join(MOD, 'labor_measures.md'), 'w') as f:
    f.write('# Labor measures, census vs CASEN (diff = census - CASEN)\n\n## Employment rate by sex x age\n\n```\n')
    f.write(P.round(3).to_string() + '\n```\n\n## Household variables\n\n```\n' + H.round(3).to_string() + '\n```\n')
print(P.round(3).to_string()); print(H.round(3).to_string())
