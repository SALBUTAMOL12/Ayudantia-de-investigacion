#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Census predicted poverty rate vs CASEN official poverty rate (persons) for specs A (OLS Agostini),
B (LASSO) and N (LASSO without labor variables), 1992/2002/2017/2024.

All specs are treated identically (as in table_model_performance): model fitted on all of CASEN;
u drawn from the out-of-fold residuals (5-fold, held-out comunas, so they include the comuna
effect) of the household's fitted-value decile; census lines as in 04_simulate_poverty (renter
status drawn for 2017, urban/rural lines for 1992/2002). R draws, person-weighted.
Also reports the same procedure applied to CASEN itself (should reproduce the official rate).

Output: B_inter/models/compare_poverty_rate.{csv,md}
Usage: python -m scripts.analysis.exploratory.compare_poverty_rate [--specs A B N] [--R 20]
"""
import argparse
import importlib
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from scripts.directories import data_inter
from scripts.tools.features import design_matrix

sim = importlib.import_module('scripts.data_processing.04_simulate_poverty')
HARM = os.path.join(data_inter, 'harmonized'); MOD = os.path.join(data_inter, 'models')


def fit_kw(spec, w):
    return {'lasso__sample_weight': w} if spec in ('B', 'N') else {'sample_weight': w}


def deciles(edges, yhat):
    return np.clip(np.searchsorted(edges[1:-1], yhat, side='right'), 0, 9)


def draw_poor(rng, yhat, dec, pools, n, line, R, line_fn=None):
    out = np.zeros((R, len(yhat)), np.float32)
    for r in range(R):
        u = np.empty(len(yhat))
        for k in range(10):
            mk = dec == k
            u[mk] = rng.choice(pools[k], mk.sum(), replace=True)
        ln = line_fn(rng) if line_fn else line
        out[r] = np.exp(yhat + u) * n < ln
    return out


def run(year, specs, R, k=5, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.read_parquet(os.path.join(HARM, f'casen_{year}_hh.parquet'))
    d = d[(d.ypc > 0) & d.ypc.notna()].reset_index(drop=True)
    y = np.log(d.ypc.to_numpy()); w = d.weight.to_numpy(float)
    nc = d.numper.to_numpy(float) if 'numper' in d else d.n_people.to_numpy(float)
    wp = w * nc
    g = (d['comuna'] if 'comuna' in d else d['comuna_old']).to_numpy()
    ok = d.poor_official.notna().to_numpy()
    official = np.average(d.poor_official[ok], weights=wp[ok])
    off_urb = {u: np.average(d.poor_official[ok & (d.urban == u)], weights=wp[ok & (d.urban == u)]) for u in (0, 1)}
    hh = pd.read_parquet(os.path.join(HARM, f'census_{year}_hh.parquet'))
    hh['region13'] = (hh.comuna // 1000).replace({15: 1, 14: 10, 16: 8}).astype(float)
    hn = hh.n_people.to_numpy(float); hurb = hh.urban.fillna(0).to_numpy() == 1
    cl = sim.census_lines(hh, year)
    if isinstance(cl[0], dict):
        lines_by, p = cl
        def line_fn(rg):
            draw = rg.random(len(hh)) < p
            return np.where(draw, lines_by['rent'][0], lines_by['own'][0])
        line = None
    else:
        line, line_fn = cl[0], None
    folds = list(GroupKFold(n_splits=k).split(d, y, g))
    rows = []
    for spec in specs:
        m = joblib.load(os.path.join(MOD, f'{year}_{spec}.joblib'))
        cols = m['columns']
        X = design_matrix(d, year, spec)[cols]
        oof = np.empty(len(d))
        for tr, te in folds:
            est = clone(m['estimator']); est.fit(X.iloc[tr], y[tr], **fit_kw(spec, w[tr]))
            oof[te] = est.predict(X.iloc[te])
        resid = y - oof
        edges = np.quantile(oof, np.linspace(0, 1, 11))
        dec_o = deciles(edges, oof)
        pools = {q: resid[dec_o == q] for q in range(10)}
        # CASEN check: out-of-fold fit + residual draws vs official
        pc = draw_poor(rng, oof, dec_o, pools, d.ypc.to_numpy() * 0 + nc, d.line_hh.to_numpy(), R)
        casen_sim = np.average(pc.mean(0), weights=wp)
        # census
        yc = m['estimator'].predict(design_matrix(hh, year, spec)[cols])
        pcen = draw_poor(rng, yc, deciles(edges, yc), pools, hn, line, R, line_fn)
        rates = pcen @ hn / hn.sum()
        rurb = {u: (pcen[:, hurb == u] @ hn[hurb == u]) / hn[hurb == u].sum() for u in (0, 1)}
        row = dict(year=year, spec=spec, official=official, casen_sim=casen_sim, census=rates.mean(),
                   census_sd=rates.std(ddof=1), off_urban=off_urb[1], census_urban=rurb[1].mean(),
                   off_rural=off_urb[0], census_rural=rurb[0].mean())
        rows.append(row)
        print(f'[{year} {spec}] official {official:.3f} | CASEN oof-sim {casen_sim:.3f} | census {rates.mean():.3f} '
              f'(urban {rurb[1].mean():.3f} vs {off_urb[1]:.3f}; rural {rurb[0].mean():.3f} vs {off_urb[0]:.3f})', flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, nargs='*', default=[1992, 2002, 2017, 2024])
    ap.add_argument('--specs', nargs='*', default=['A', 'B', 'N'])
    ap.add_argument('--R', type=int, default=20)
    a = ap.parse_args()
    df = pd.DataFrame([r for yr in a.year for r in run(yr, a.specs, a.R)])
    df.to_csv(os.path.join(MOD, 'compare_poverty_rate.csv'), index=False)
    t = df.assign(gap_pp=100 * (df.census - df.official))
    with open(os.path.join(MOD, 'compare_poverty_rate.md'), 'w') as f:
        f.write('# Census predicted poverty vs CASEN official (persons), specs A/B/N, identical residual treatment\n\n```\n')
        f.write(t.round(3).to_string(index=False) + '\n```\n')
    print(t.round(3).to_string(index=False))
