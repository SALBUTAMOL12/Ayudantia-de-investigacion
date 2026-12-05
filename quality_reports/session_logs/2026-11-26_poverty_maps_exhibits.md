# 2026-11-26 — Poverty maps 1992–2024: three first stages, Exhibits 1–2, labor-variable robustness

## Decisions

- **Paper reframed around the simplest poverty map; the contribution is the prediction model.** No images, no zone
  attributes, no ethnicity in x. Three first stages per census year (1992, 2002, 2017, 2024): OLS on the Agostini list
  (benchmark), LASSO on all shared variables, gradient boosting (HGB, 600 iter, lr 0.05, 31 leaves).
- **Poverty simulations use the LASSO only** (spec B): comuna-bootstrap β, normal η, empirical residuals by decile of
  the fitted value. Boosting is reported for fit only.
- **Exhibit 1** (`results/tables/model_performance.tex`, `scripts/analysis/table_model_performance.py`): R² of log
  per-capita income in held-out comunas (5-fold GroupKFold by comuna) and census mean income / CASEN mean
  (persons; smearing by decile of the out-of-fold fitted value, same for all models).
- **Exhibit 2** (`results/figures/poverty_by_people.{pdf,png}`, `scripts/analysis/figure_poverty_by_people.py`): top
  panel poverty by group × census; bottom 3×4 panels, gap vs non-indigenous with 90/95% intervals from joint replicas
  (`B_inter/simulations/{year}_B_reps.npz`, written by 04).
- **Safe-to-extrapolate functional forms** (Felipe: "I don't want the clips"): census "households" of 40–100 persons
  made the quadratic in size explode (e^100). Now ln(n_people); composition as shares (counts and dep_ratio dropped,
  redundant with shares); ln(1+count) for rooms/bedrooms; squares only for bounded variables (head age, head
  schooling, mean adult schooling, mean age). The Agostini benchmark also uses ln size and ln(1+kids). No clipping.
- **Shared assets** (all already in): 1992 rooms only (CASEN 1992 has no durables); 2002 ten durables + rooms; 2017 none;
  2024 internet (fixed/mobile/satellite) + wood for cooking/heating.
- **Satellite imagery to predict the 2024 census asset list for 2017: no.** Images only give zone-level shares, which
  need the E[F|x,c] machinery we set aside; 2024 zone shares on 2017 zones already exist; image tests added nothing.
  A better candidate addition is occupation/industry (2024), not started.
- 04 bootstrap now uses `Lasso(precompute=True)` (identical coefficients, max diff 1e-13; ~6–40× faster). Before, the
  bootstrap stalled for 4 hours.

## Results (log-size specification, final run today)

| Census | R² OLS | R² LASSO | R² Boost | Income ratio OLS / LASSO / Boost |
|---|---|---|---|---|
| 1992 | 0.463 | 0.596 | 0.616 | 0.843 / 0.837 / 0.864 |
| 2002 | 0.582 | 0.687 | 0.706 | 0.912 / 0.873 / 0.901 |
| 2017 | 0.420 | 0.573 | 0.592 | 0.967 / 0.937 / 0.957 |
| 2024 | 0.426 | 0.585 | 0.616 | 0.940 / 0.924 / 0.940 |

Gap vs non-indigenous (pp, 95%): all indigenous 2.8 (2.2–3.6), 10.1 (9.0–11.2), 7.1 (6.3–7.8), 6.3 (5.6–7.0);
Mapuche 3.1, 11.0, 8.0, 7.0. Aymara +5–6 from 2002; Quechua 2.0 → 3.7 → 10.9; Rapa Nui, Lickanantay, Chango ≈ 0.
1992 rates are for persons 14+ (only ones asked about ethnicity).

Overleaf: commits `3cfb5c8` (restructure) and `f642bc7` (results text for Exhibits 1–2, new table/figure/numbers).
Still placeholders: tracking section (old Part 2 inside `\iffalse`), conclusion, end of intro paragraph on
self-identification. Appendix tables (poverty_head_wrap, direct_wrap) are stale.

## Open issue: labor variables are not measured the same way (PICK UP HERE)

Felipe asked why the census/CASEN income ratio is further from 1 for the LASSO than for OLS. Decomposition of
census − CASEN mean predicted log income (person-weighted): OLS −0.133/−0.062/−0.029/−0.052, LASSO
−0.143/−0.090/−0.053/−0.078 (1992/2002/2017/2024). The extra LASSO shortfall comes mainly from
`frac_employed_adults` (−0.06 in 1992 and 2002, −0.03 in 2024) and schooling squares (−0.02 to −0.04).

Census vs CASEN means (CASEN / census): share of adults employed 0.52/0.46 (1992), 0.53/0.46 (2002), 0.59/0.58
(2017), 0.59/0.56 (2024); head employed 0.75/0.62 in 2002; head self-employed 0.178/0.234 in 2024 (opposite sign).

Why: the census asks one "what did you do last week" main-activity question (working sits next to housework,
studying, retired), answered by one household member, in April/June; CASEN uses an LFS sequence (o1 worked ≥1 hour;
o2 probe "any activity for pay"; o3 absent from a job) in Nov–Jan. Recoding CASEN to a census-like definition does
not fix it: in 2017/2024 the o2 probe adds only 0.6/1.0 pp (o1|o3 = 0.567/0.566 vs activ 0.573/0.576); CASEN 2003
has no probe at all (o1 worked, o2 absent) and 2002 has the largest gap. So the mismatch is the census instrument.

**Exercise launched (tmux session `noemp`, `bash scripts/run_noemp.sh`):** spec **N** = spec B without
`head_employed`, `frac_employed_adults`, `head_indep` (`LABOR` in `scripts/tools/features.py`). It runs 03 (N, four
years), 04 (N, 200 reps), the poverty-by-people estimates for N, the model-performance variant (N only) and
`scripts/analysis/exploratory/compare_noemp.py`. Writes only N files; B results, table, figure and macros untouched.

To review next time:
1. `cat data/B_inter/logs/noemp_status.log` (each step prints done/FAILED; logs `data/B_inter/logs/noemp_*.log`).
2. `cat data/B_inter/models/compare_noemp.md`: R² and income ratio for A, B, N by year; poverty and gaps B vs N by
   group and year (`d_diff` = N − B, pp).
3. Decide: if the R² loss is small and the income ratio moves toward 1, drop the labor variables from the main LASSO
   (rename N → B or edit `spec_vars`), rerun 04 B + figure + table, and add a sentence on it to the harmonization
   paragraph of the paper; otherwise keep B and report N as a robustness check. Check whether to also drop
   `head_employed` from the Agostini list for consistency.
4. Pending diagnostic (offered, not run): employment rate by sex × age group, census vs CASEN, per year. Predicts the
   gap concentrated among women, young and 60+ if it is main-activity/proxy reporting.

## Other open items

- 2024 Rapa Nui count 4,321 vs 9,185 in 2017: unexplained.
- Part 2 (groups panel, pair DiD) must be rerun with the new B spec before it is used again.
- Occupation/industry for 2024 (and other years) as additional shared predictors: offered, not approved.
- Nothing committed in the research repo this session (Overleaf only).
