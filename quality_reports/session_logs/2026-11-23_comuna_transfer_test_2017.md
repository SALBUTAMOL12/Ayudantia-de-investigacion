# 2026-11-23: comuna-level transfer learning to CASEN 2017 income (Daoud, Jordán et al. 2023 design)

`scripts/eo_ml/test_comuna_transfer_2017.py` -> `B_inter/eo/2017/comuna_transfer_test/` (results.csv, predictions.parquet).
CASEN is used at comuna level only. Zone features averaged to the comuna with census households; ridge head; 324 comunas
(Ñuble matched via COMUNA_15R), held out from both the CNN and the head (the 5 CNN folds); penalties by inner CV on the
training comunas; weights 1/(tau2+s2). Ceiling = 1 - sampling noise of the CASEN comuna means (segmento-clustered, smoothed).

R2 held-out comunas (ceiling): census means / images alone (img13, emb512, ben2048) / census + images (same order)
- mean log income (.84): .739 / .643 .696 .671 / .746 .738 .754
- poverty rate (.76):    .600 / .535 .554 .529 / .593 .612 .597
- first-stage residual (.69): .131 / .092 .189 .163 / .171 .172 .182
Gain of census + images over census, 95% comuna bootstrap: largest lny +.015 (-.005, .037), poor +.012 (-.006, .031),
resid +.052 (-.018, .118). None of the nine excludes zero. ben2048 = BigEarthNet without any fine-tuning on Chile.

Caveats: one fold partition; the bootstrap holds predictions fixed; emb512 of training comunas is in-sample for the CNN's
census targets (head may over-trust it; ben2048 and img13 do not have this problem); ridge head, not the paper's two-layer net.
Not run: end-to-end fine-tuning on comuna income (the agreed condition was a gain from images).
Cluster-based location (`test_cluster_assignment_2017.py`) was run by mistake, not used: CASEN is comuna level only.
