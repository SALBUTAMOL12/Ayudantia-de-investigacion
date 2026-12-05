#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Design matrices for the first-stage income models. The same function is applied to the
CASEN file (estimation) and to the census file (prediction) of a given year, so columns
are identical by construction.

spec 'A' : Agostini-Brown-Román (2010) style list restricted to what the year's census has.
spec 'B' : everything the year's census and CASEN share, plus urban interactions and
           squares (LASSO selects).
spec 'N' : spec B without the labor variables (head employed, share of adults employed, head
           self-employed), whose census measurement (one main-activity question) differs from CASEN's
           labor module; robustness variant (2026-11-26).
spec 'K' : core set common to 1992, 2002 and 2024 (for the historical comparison).
"""
import numpy as np
import pandas as pd

# Functional forms are chosen so that the model is safe to extrapolate to census households outside
# the survey's range (e.g. census 'households' of 40-104 persons): every count enters as a log
# (household size as log n; other counts as log(1 + count)) and squares are kept only for bounded
# variables (age, schooling). A quadratic in household size turns up after ~9 members and sends
# such households to absurd incomes (decided 2026-11-26).
LOG_N = {'ln_people': 'n_people'}
LOG1P = {'ln1_kids': 'n_kids', 'ln1_old': 'n_old', 'ln1_employed': 'n_employed', 'ln1_dep_ratio': 'dep_ratio',
         'ln1_bedrooms': 'n_bedrooms', 'ln1_rooms': 'n_rooms'}
# Household size enters once (log n) and composition as shares; counts of children, elderly and employed
# and the dependency ratio (an exact function of the shares of children and elderly) are not used.
DEMOG = ['ln_people', 'frac_kids', 'frac_old', 'mean_age',
         'head_female', 'head_age', 'head_schooling', 'mean_schooling_adults', 'max_schooling',
         'head_employed', 'frac_employed_adults', 'head_literate',
         'frac_literate_adults', 'head_indep']
DWELL = ['dw_apt', 'dw_precarious', 'wall_solid', 'wall_precarious', 'roof_good', 'roof_precarious',
         'floor_good', 'floor_dirt', 'water_public', 'water_inside', 'sanit_sewer', 'sanit_none',
         'elec_public', 'elec_none', 'ln1_bedrooms', 'tenure_owned', 'tenure_rented']
ASSETS = {
    2024: ['a_internet_fixed', 'a_internet_mobile', 'a_internet_sat', 'fuel_wood', 'heat_wood'],
    2017: [],
    1992: ['ln1_rooms'],
    2002: ['ln1_rooms', 'a_washer', 'a_fridge', 'a_phone', 'a_video', 'a_microwave', 'a_computer', 'a_calefont', 'a_internet', 'a_cable_tv', 'a_cellphone'],
}
# variables the year's census does not have (dropped from every spec)
UNAVAILABLE = {
    2017: ['head_literate', 'frac_literate_adults', 'head_indep', 'water_inside', 'sanit_sewer', 'sanit_none',
           'elec_public', 'elec_none', 'tenure_owned', 'tenure_rented'],
}
# Agostini et al. (2010) first stage: durable goods, head schooling, female head, fraction of
# children, number of children, household size and its square, roof, rooms, urban, walls, water.
AGOSTINI = {
    2024: ['a_internet_fixed', 'a_internet_mobile', 'a_internet_sat', 'head_schooling', 'head_female',
           'frac_kids', 'ln1_kids', 'ln_people', 'roof_good', 'roof_precarious', 'ln1_bedrooms',
           'wall_solid', 'wall_precarious', 'water_public', 'water_inside', 'elec_none', 'sanit_sewer',
           'head_employed', 'head_age'],
    1992: ['head_schooling', 'head_female', 'frac_kids', 'ln1_kids', 'ln_people',
           'roof_good', 'roof_precarious', 'ln1_rooms', 'ln1_bedrooms', 'wall_solid', 'wall_precarious',
           'water_public', 'water_inside', 'elec_none', 'sanit_sewer', 'head_employed', 'head_age'],
    2017: ['head_schooling', 'head_female', 'frac_kids', 'ln1_kids', 'ln_people',
           'roof_good', 'roof_precarious', 'ln1_bedrooms', 'wall_solid', 'wall_precarious',
           'water_public', 'head_employed', 'head_age'],
    # Agostini et al. (2010) list as published (internet, washer, calefont, cell/fixed phone, cable TV, microwave, ...)
    2002: ['a_internet', 'a_washer', 'a_calefont', 'a_cellphone', 'a_phone', 'a_cable_tv', 'a_microwave', 'head_schooling', 'head_female',
           'frac_kids', 'ln1_kids', 'ln_people', 'roof_zinc', 'roof_precarious', 'ln1_rooms', 'wall_solid', 'wall_precarious',
           'water_public', 'water_inside', 'elec_none', 'sanit_sewer', 'head_employed', 'head_age'],
}
CORE_K = DEMOG + DWELL
LABOR = ['head_employed', 'frac_employed_adults', 'head_indep']
REGIONS13 = list(range(1, 14))


def spec_vars(year, spec):
    if spec == 'A':
        v = list(AGOSTINI[year])
    elif spec in ('B', 'G'):
        v = DEMOG + DWELL + ASSETS[year]
    elif spec == 'N':
        v = [x for x in DEMOG + DWELL + ASSETS[year] if x not in LABOR]
    elif spec == 'K':
        v = list(CORE_K)
    else:
        raise ValueError(spec)
    return [x for x in v if x not in UNAVAILABLE.get(year, [])]


def add_transforms(df):
    """Add the log forms of the count variables (LOG_N, LOG1P) when their source column exists."""
    df = df.copy()
    for k, v in LOG_N.items():
        if v in df:
            df[k] = np.log(df[v].astype(float).clip(lower=1))
    for k, v in LOG1P.items():
        if v in df:
            df[k] = np.log1p(df[v].astype(float).clip(lower=0))
    return df


def design_matrix(df, year, spec, region_col='region13'):
    """Return (X DataFrame, column list). Missing values are imputed with the column
    median of the *given* frame (small share), after which an indicator is added."""
    base = spec_vars(year, spec)
    df = add_transforms(df)
    X = df[base].astype(float).copy()
    # region dummies (13-region system of 1992, drop one)
    reg = df[region_col].astype(float)
    for r in REGIONS13[1:]:
        X[f'reg_{r}'] = (reg == r).astype(float)
    X['urban'] = df['urban'].astype(float)
    if spec in ('B', 'K', 'G', 'N'):
        # squares of continuous variables and urban interactions
        cont = [c for c in ['head_age', 'head_schooling', 'mean_schooling_adults', 'mean_age'] if c in X]   # bounded only
        for c in cont:
            X[f'{c}_sq'] = X[c] ** 2
        for c in base:
            X[f'{c}_x_urban'] = X[c] * X['urban']
    # impute
    miss = X.isna()
    for c in X.columns[miss.any()]:
        X[c] = X[c].fillna(X[c].median())
    X['any_missing'] = miss.any(axis=1).astype(float)
    return X
