# 2026-11-26/30 — Labor variables: N robustness, poverty-rate check, calibration of spec B

## Decisions

- **Spec B (LASSO with labor variables) stays the main first stage.** Dropping `head_employed`,
  `frac_employed_adults`, `head_indep` (spec N) costs 0.10–0.12 of held-out R² every year (Felipe: not acceptable).
- **Census predictions are calibrated** (`04_simulate_poverty.py`, default on; `--no-calibrate` for the raw model):
  one constant κ added to log income of every census household so that the national person poverty rate equals the
  CASEN official rate. κ = weighted quantile of log(line/y) over 20 calibration draws, then applied to all 200
  replications. Written to `B_inter/models/calibration.csv`; macros `calRawPov*`, `calOffPov*`, `calShift*`.
- **Table 1 (`model_performance.tex`) is held-out R² only** (OLS, LASSO, boosting). The census/CASEN income ratio is
  still computed in `model_performance.csv` but is no longer a test after calibration. `incRatio*` macros removed.
- Paper (Overleaf, pushed 9241b4d): κ in the ELL equation; the "columns (4)–(6)" paragraph replaced by the
  calibration paragraph (raw vs official poverty, employment-measurement reason, size of the shift); Table 1 and
  Figure 2 notes updated; Aymara/Quechua prose updated to the calibrated numbers.

## Evidence

Census − CASEN official poverty (pp), identical residual treatment
(`scripts/analysis/exploratory/compare_poverty_rate.py` → `B_inter/models/compare_poverty_rate.md`):

| year | official | A | B | N |
|---|---|---|---|---|
| 1992 | 32.7 | +4.9 | +5.4 | +3.0 |
| 2002 | 18.5 | +2.9 | +3.4 | +0.5 |
| 2017 | 22.3 | +1.7 | +2.2 | +2.2 |
| 2024 | 17.0 | +1.2 | +2.1 | +0.8 |

Labor measures census vs CASEN (`labor_measures_census_casen.py` → `B_inter/models/labor_measures.md`): the census
shortfall is a level shift in every sex × age group and every coarse household variable in 1992/2002 (prime-age men
−8 to −10 pp; share adults employed −5.9/−6.6), small in 2017/2024 (−1.5/−3.0). Census coding checked against the
1992 questionnaire (codes 1–3 = working) and 2002 codes (1, 2, 4): correct. Coarsening does not help.
CASEN 1992 persons for that script come from a CSV exported with R haven into the session scratchpad (Stata 110
file; pandas cannot read it, pyreadstat not installed).

Calibration shifts (log income): +0.120 (1992), +0.103 (2002), +0.058 (2017), +0.068 (2024); raw B poverty
38.3/22.1/24.8/19.3 → 32.7/18.5/22.3/17.0.

Mapuche gap (pp): uncalibrated B 3.1/11.0/8.0/7.0; calibrated B 2.7/9.8/7.5/6.5; N (uncalibrated) 3.1/8.5/7.1/6.0.
All indigenous, calibrated B: 2.5/9.1/6.7/5.8.

Uncalibrated B simulations backed up in `B_inter/simulations/uncalibrated_B_2026-11-26/`.

## Pending

- Part 2 (groups panel `05_build_groups`, pair DiD, self-id exhibits) still uses pre-calibration inputs: rerun
  `bash scripts/run_final.sh` from the groups step.
- Calibration is national only; region × area benchmarking not done (would leave less to validate).
