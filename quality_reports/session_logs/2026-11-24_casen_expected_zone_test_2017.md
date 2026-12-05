# 2026-11-24: CASEN 2017 income with expected zone attributes (census attributes only)

Target design (Felipe): estimate income in CASEN with the zone unknown, predict in the census with the exact zone. Validation has to be on CASEN.
Replicas attenuate the zone coefficients, so CASEN uses E[F|x,c] = sum_z P(z|x,c) F_z. Images held, not yet tested in this design.

`scripts/eo_ml/test_casen_expected_zone_2017.py` -> `B_inter/eo/2017/casen_expected_zone_test/` (log: `B_inter/eo/2017/casen_expected_zone_test.log`).
P: logit within comuna x area on 90% of the census (other 10%: perplexity 21.6 vs 32.4 prior, top-1 .169). 70,481 households, 324 comunas, R2 of ln y in
held-out comunas; LASSO 10 random 5-fold splits, boosting 5 splits; 95% comuna bootstrap (predictions fixed).

| | LASSO R2 | gain | boosting R2 | gain |
|---|---|---|---|---|
| x (spec B) | .577 | | .596 | |
| + comuna x area means | .587 | .010 (.004, .016) | .600 | .004 (-.001, .010) |
| + E[F|x,c] | .595 | .017 (.011, .025) | .607 | .011 (.005, .017) |
| + E[F|x,c], ethnicity not in P | .594 | .017 (.011, .024) | | |
| + cell means and E[F|x,c] - cell | .594 | .016 (.010, .024) | .599 | .003 (-.002, .009) |
| + cell means and placebo (F shuffled in cell) | .586 | .009 (.003, .015) | .598 | .002 (-.004, .008) |
| + F on 10 replicas (predicted at E[F]) | .589 | .011 (.008, .016) | | |

- E[F] over cell means: LASSO +.008 (.005, .010), boosting +.007 (.002, .012); but boosting with cell + deviation: -.001 (-.002, .001). E[F] over replicas: +.006 (.003, .009).
- Comuna residual sd (with sampling noise) .127 -> .091 (LASSO). Mean residual of indigenous households -.031 -> -.011 (-.023 if ethnicity is not in P).
- Attenuation: sd of the zone term F_true'gamma .230 with E[F], .106 with replicas.
- Model-implied extra R2 from the true zone in the census: .024 (E[F]), .036 (within-cell coefficients), .004 (replicas). NOT validated.
- Caveat: in CASEN E[F|x,c] is a function of (x, c), so part of the LASSO gain is nonlinearity in x (boosting on x alone has .596). If gamma picks that up, applying it to
  the true F in the census would be wrong. Not checked yet: hide zones in the census, estimate with E[F], predict a census outcome with the true F.

## Images on top of the expected zone attributes (same day)
`scripts/eo_ml/test_casen_expected_images_2017.py` -> `casen_expected_zone_test/images_results.csv` (log: `B_inter/eo/2017/casen_expected_zone_test_images.log`).
img = E[I|x,c] = sum_z P(z|x,c) I_z: img13, emb512 (held-out fold from the CNN that did not see its comunas; CNN partition only), ben2048 (no fine-tuning).
Ridge (block penalties, full features), LASSO and boosting (30 PCs of emb512 / ben2048, img13 as is).

R2 gain over x + zone attributes (CNN partition, 95% comuna bootstrap, predictions fixed):
| | ridge | LASSO | boosting |
|---|---|---|---|
| emb512 | +.0014 (.0001, .0025) | +.0013 (-.0002, .0027) | -.0017 (-.0032, .0000) |
| ben2048 | +.0016 (.0002, .0032) | +.0008 (-.0006, .0021) | -.0041 (-.0069, -.0017) |
| img13 | -.0005 (-.0022, .0006) | -.0006 (-.0029, .0011) | -.0013 (-.0027, .0001) |
Random splits (10; 5 for boosting and for ridge ben2048): img13 -.0001 / -.0003 / .0000; ben2048 +.0011 (-.0001, .0023) / +.0001 / -.0028 (-.0039, -.0018).
- Placebo (images shuffled across zones within the cell), ridge: emb512 +.0007, ben2048 +.0013. True minus placebo: .0007 (-.0004, .0018) and .0003 (-.0011, .0016).
  Exception: LASSO emb512 .0029 (.0004, .0056), but there the placebo is below x + zone attributes.
- Images without zone attributes: ridge +.008 img13, +.014 emb512, +.011 ben2048 over x, against +.016 for zone attributes.
- Model-implied extra from the true zone (ridge, fold 0, not validated): zone attributes .024; with img13 .023; with emb512 .021.
- Not tested: end-to-end training on income, 2024, images at finer resolution. emb512 rests on one partition.

## Daoud et al. (2023) head: CNN frozen, two fully connected layers (same day)
`scripts/eo_ml/test_daoud_head_2017.py` -> `casen_expected_zone_test/daoud_head_{comuna,household}.csv`. 512-d layer, CNN's 5 folds, Adam (decoupled weight decay) 1e-3, early stopping on
inner validation comunas (our addition; the paper gives neither width nor regularization), 12 (comuna) / 8 (household) networks averaged.
- Comuna level, household-weighted average, R2 held-out comunas, NN / ridge / census means: ln y .690/.708/.739 (ceiling .839); poverty .541/.557/.600 (.758);
  residual after x + zone attributes -.000 (-.030, .030) / -.009 / - (ceiling .668 uses the sampling variance of the x-only residual, approximate).
- Household level, NN on E[emb|x,c] added to x + zone attributes (.5943): +.0006 (.0001, .0011); placebo +.0001; img minus placebo +.0006 (-.0000, .0012).
- Joint NN(x, zone attributes) .610 (LASSO .594, boosting .608); adding images .598 (-.012), placebo images .596.
Felipe decided NOT to fine-tune the CNN end to end.

## No ethnicity anywhere (same day, rerun; log `casen_expected_zone_test_ne.log`)
`x+exp_ne` / `x+cell_ne`: ethnicity not in P, indigenous share not in F. LASSO R2 .5945 (gain over x +.0172 [.0108, .0245]); boosting .6066 (+.0104 [.0049, .0159]).
Against the version with ethnicity in both: LASSO -.0001 (-.0002, .0001), boosting -.0007 (-.0015, .0000). Over `x+cell_ne`: LASSO +.0074 (.0049, .0102), boosting +.0064 (.0023, .0111).
Model-implied extra R2 of the true zone .0236, not validated. Numbers from the first run reproduced for LASSO; boosting differs by <= .0008 (GPU logit).
Decision (Felipe): column (c) = x + expected zone attributes, no ethnicity, no images. See the plan. Images also tested with exact zones: `2026-11-24_images_2024_aggregates_test.md`.
