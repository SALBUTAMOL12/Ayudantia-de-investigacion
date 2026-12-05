#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exhibit 1: performance of the three first stages (OLS on the Agostini list, LASSO on all shared
variables, gradient boosting on the same variables) in each census year.

For each year and model:
  - R^2 of log per-capita household income in comunas held out of estimation: 5-fold
    cross-validation with folds that hold out whole comunas (out-of-fold predictions for every
    CASEN household), weighted by the CASEN expansion factor.
  - (csv only, not in the table since the 2026-11-30 calibration) Mean per-capita income of persons in
    the census, predicted by the model fitted on all of CASEN, relative to the CASEN mean. Prediction of E[y|x] = exp(x'b) * E[exp(u) | decile of the
    fitted value], with u the out-of-fold residuals (they include the comuna effect, since the
    comuna is held out), so the three models are treated identically.

LASSO uses the penalty chosen in 03_first_stage; boosting uses the 03 hyperparameters.
Output: results/tables/model_performance.tex, B_inter/models/model_performance.csv, macros.

Usage: python -m scripts.analysis.table_model_performance [--year 1992 2002 2017 2024]
"""
import argparse
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from scripts.directories import data_inter, results_tables
from scripts.tools.features import design_matrix
from scripts.tools.paper_results import write_macro

HARM = os.path.join(data_inter, 'harmonized'); MOD = os.path.join(data_inter, 'models')
SPECS = ['A', 'B', 'G']
CASEN_YEAR = {1992: 1992, 2002: 2003, 2017: 2017, 2024: 2024}
WORD = {1992: 'nineteen', 2002: 'twothousandtwo', 2017: 'seventeen', 2024: 'twentyfour'}


def fit_kw(spec, w):
    if spec in ('B', 'N'):
        return {'lasso__sample_weight': w}
    return {'sample_weight': w}


def smear(yhat_oof, resid, w, yhat_new):
    """E[exp(u) | decile of the fitted value], deciles defined on the out-of-fold fitted values."""
    edges = np.quantile(yhat_oof, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges[1:-1], yhat_oof, side='right'), 0, 9)
    f = np.array([np.average(np.exp(resid[dec == k]), weights=w[dec == k]) for k in range(10)])
    dnew = np.clip(np.searchsorted(edges[1:-1], yhat_new, side='right'), 0, 9)
    return f[dnew]


def run(year, k=5, specs=SPECS):
    d = pd.read_parquet(os.path.join(HARM, f'casen_{year}_hh.parquet'))
    d = d[(d.ypc > 0) & d.ypc.notna()].reset_index(drop=True)
    y = np.log(d.ypc.to_numpy()); w = d.weight.to_numpy(float); npers = d.n_people.to_numpy(float)
    g = (d['comuna'] if 'comuna' in d else d['comuna_old']).to_numpy()
    casen_mean = np.sum(w * npers * d.ypc) / np.sum(w * npers)
    hh = pd.read_parquet(os.path.join(HARM, f'census_{year}_hh.parquet'))
    hh['region13'] = (hh.comuna // 1000).replace({15: 1, 14: 10, 16: 8}).astype(float)   # as in 04_simulate_poverty
    hn = hh.n_people.to_numpy(float)
    folds = list(GroupKFold(n_splits=k).split(d, y, g))
    rows = []
    for spec in specs:
        if spec == 'G':
            # the saved boosting model does not unpickle across numpy versions: refit with the 03 hyperparameters
            X = design_matrix(d, year, spec); cols = list(X.columns)
            full = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=42)
            full.fit(X, y, sample_weight=w); m = {'estimator': full}
        else:
            m = joblib.load(os.path.join(MOD, f'{year}_{spec}.joblib'))
            cols = m['columns']
            X = design_matrix(d, year, spec)[cols]
        oof = np.empty(len(d))
        for tr, te in folds:
            est = clone(m['estimator'])
            est.fit(X.iloc[tr], y[tr], **fit_kw(spec, w[tr]))
            oof[te] = est.predict(X.iloc[te])
        r2 = r2_score(y, oof, sample_weight=w)
        resid = y - oof
        Xc = design_matrix(hh, year, spec)[cols]
        yc = m['estimator'].predict(Xc)
        inc = np.exp(yc) * smear(oof, resid, w, yc)
        census_mean = np.sum(hn * inc) / np.sum(hn)
        rows.append(dict(year=year, spec=spec, r2_cv=r2, casen_mean=casen_mean, census_mean=census_mean,
                         ratio=census_mean / casen_mean, n_casen=len(d), n_census=len(hh)))
        print(f'[{year} {spec}] R2 (5-fold, held-out comunas) {r2:.3f} | mean income census {census_mean:,.0f} '
              f'vs CASEN {casen_mean:,.0f} (ratio {census_mean / casen_mean:.3f})', flush=True)
    return rows


def table(df):
    """Held-out R^2 only (2026-11-30): census predictions are calibrated to the CASEN official poverty rate in
    04_simulate_poverty, so the census/CASEN mean-income ratio is no longer a test of the model (kept in the csv)."""
    t = ['\\begin{tabular}{lccc}', '\\toprule',
         'Census (CASEN) & OLS (Agostini) & LASSO & Boosting \\\\',
         ' & (1) & (2) & (3) \\\\', '\\midrule']
    for yr, s in df.groupby('year'):
        s = s.set_index('spec')
        t.append(f'{yr} ({CASEN_YEAR[yr]}) & ' + ' & '.join(f'{s.loc[p, "r2_cv"]:.3f}' for p in SPECS) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(results_tables, 'model_performance.tex'), 'w').write('\n'.join(t) + '\n')


def calibration_macros():
    """Size of the calibration shift of the LASSO (04_simulate_poverty): raw and official poverty, shift in %."""
    f = os.path.join(MOD, 'calibration.csv')
    if not os.path.exists(f):
        return
    for _, r in pd.read_csv(f).query("spec == 'B'").iterrows():
        w = WORD[int(r.year)]
        write_macro(f'calRawPov{w}', f'{100 * r.raw:.1f}')
        write_macro(f'calOffPov{w}', f'{100 * r.official:.1f}')
        write_macro(f'calShift{w}', f'{100 * (np.exp(r["shift"]) - 1):.1f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, nargs='*', default=[1992, 2002, 2017, 2024])
    ap.add_argument('--specs', nargs='*', default=None,
                    help='variant run (e.g. A B N): writes model_performance_variant.csv only, no table or macros')
    a = ap.parse_args()
    if a.specs:
        rows = [r for yr in a.year for r in run(yr, specs=a.specs)]
        pd.DataFrame(rows).to_csv(os.path.join(MOD, 'model_performance_variant.csv'), index=False)
        raise SystemExit
    out = os.path.join(MOD, 'model_performance.csv')
    rows = [r for yr in a.year for r in run(yr)]
    df = pd.DataFrame(rows)
    if os.path.exists(out):
        old = pd.read_csv(out); df = pd.concat([old[~old.year.isin(a.year)], df])
    df = df.sort_values(['year', 'spec']); df.to_csv(out, index=False)
    table(df)
    for _, r in df.iterrows():
        write_macro(f'rtwoCV{r.spec}{WORD[r.year]}', f'{r.r2_cv:.3f}')
    calibration_macros()
