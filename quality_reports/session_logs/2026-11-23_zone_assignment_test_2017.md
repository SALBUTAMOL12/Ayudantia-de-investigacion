# 2026-11-23: mock-2024 test of the household -> zone assignment (2017)

Scripts: `scripts/eo_ml/test_zone_assignment_2017.py` (P(z|x) quality), `scripts/eo_ml/test_zone_features_2017.py`
(pseudo-outcome). Outputs in `B_inter/eo/2017/zone_assignment_test/`.

Design: random 80% of 2017 households give zone aggregates (variables also published in 2024: dwelling, size, age, sex,
schooling, work, sector, ethnicity, migration; 2017 has no assets/tenure/fuel); the other 20% are scored within
comuna x area. Hyperparameters tuned on 103 comunas, results on the rest (799,257 scored households; the pseudo-outcome
uses 780,251 in 241 comunas).

## P(z|x)  (perplexity / top-1 / R2 of E[F|x] for the 13 out-of-fold image predictions / calibration slope)
prior 33.3 / .098 / 0 / - ; plain naive Bayes 29.7 / .163 / .148 / .66 ; naive Bayes tau=(.7 household, .35 person)
23.1 / .169 / .204 / .89 ; **logit 21.3 / .181 / .240 / 1.03** ; random forest with zone labels 22.1 / .179 / .236 / 1.15.
- The logit is fit from comuna microdata + zone totals only (its score equations involve just the totals): feasible in
  2024. Beats naive Bayes by .078 log-lik (95% CI .069-.087) and .036 R2 (.031-.041), comuna bootstrap. Ridge s2 = .03.
- Indigenous households: R2 .215 logit, .182 naive Bayes.
- 2024 check: all 637 comuna x area cells exist in both microdata and Zonal + Localidades aggregates; household counts
  differ (microdata/aggregates: median 1.005, p95 1.045, max 1.27), so totals must be rescaled before the logit (urban
  aggregates = 98.4% of microdata households, rural 99.3%).

## Pseudo-outcome: head schooling | x without schooling, within comuna x area (R2 gain, linear / boosted trees)
x only: R2 .273 / .334. img = 13 image predictions, agg = zone means.
| | img | agg | img no-schooling | agg no-schooling | both no-schooling |
|---|---|---|---|---|---|
| true zone | .0254 / .0284* | .0552 / .0419* | .0234 / .0293* | .0494 / .0380* | .0499 / .0394* |
| logit | .0108 / .0015 | .0192 / .0033 | .0096 / .0021 | .0169 / .0021 | .0172 / .0024 |
| naive Bayes | .0100 / .0010 | .0177 / .0029 | .0086 / .0013 | .0154 / .0018 | - |
\* trees use zone features as zone identifiers: shuffled-zone placebo gains .017 (img) / .025 (agg). Linear placebos <= .002.
- Assigned zones: most of the linear gain is nonlinearity in x that trees get without location.
- Aggregates >= images in every comparison except assigned zones without schooling, boosted (equal, .0021); images on top
  of aggregates add ~0 (true zone, linear: .0000 with schooling, .0005 without).

## Caveats
Schooling is a stand-in for income. Only the 13 predictions were tested, not the 512-d embeddings (those come from the
full model, in sample). 2024 has richer assignment variables.

## Not decided (Felipe)
Whether spec C for 2024 uses images, published aggregates, or neither if INE denies the crosswalk (request AH007T0014633).
