# 2026-11-24: do 2017 images carry wealth information within comuna that the 2017 zone attributes do not?

Script: `scripts/eo_ml/test_images_2024_aggregates.py` -> `B_inter/eo/2017/images_2024_aggregates/` (results.csv, preds.pkl; ~490 s). Exact zones, no P(z|x).

- Reason: CASEN cannot show within-comuna image signal (E[I|x,c] averages over ~22 effective zones). Between comunas images add 0.00 (-.03, .03) to the residual after x + zone attributes (Daoud test).
- Outcomes: 2024 census aggregates (blocks + entidades) rebuilt on the 2017 zones by location (98.3% of urban and 99.6% of rural 2024 households matched). 8,123 zones
  (>= 50 households in both years, 2024/2017 household ratio .5-2, at least 2 zones per cell) = 95% of households of the matched zones; 4,586 urban, 3,537 rural; 532 comuna x area cells.
- `inc_index`: predicted mean log income pc of the zone = household regression in CASEN 2024 (R2 .516, all variables the aggregates share) applied to 2024 zone means.
  `wealth`: the same using only occupation, internet, wood fuel, tenure (absent from 2017 x/F). Also single shares.
- F = 2017 zone means of spec-B variables + squares + urban interactions, no ethnicity. Images: img13, emb512 (fold CNN), ben2048. All demeaned by cell; held-out comunas (CNN folds); placebo = shuffled in the cell.
- Reading rule agreed before the run: drop images unless they clearly beat F and the placebo.

Within-cell R2 (ridge): F / F + emb512 / gain (95% comuna bootstrap); F+img13 and F+ben2048 similar or smaller
- inc_index .8069 / .8073 / .0004 (-.0009, .0018); boosting: img13 +.0015 (-.0010, .0043), emb512 -.0003, ben2048 -.0011.
- wealth .8941 / .8959 / .0017 (.0003, .0031); boosting -.0010 (-.0027, .0005).
- professionals .928, +.0008 (-.0010, .0026); elementary occ. +.0018 (-.0006, .0044).
- Real gains in ridge only for narrow outcomes: commuting by car +.0206 (.0124, .0302); wood heating +.0776 (.0489, .1142); fixed internet +.0082 (.0022, .0150). Boosting: car ben2048 +.0118 (.0049, .0200), emb512 not; wood emb512 +.0346 (.0014, .0729), internet none.
- Urban / rural / south (8, 9, 10, 14, 16) inc_index, emb512 ridge: +.0003 (-.0011, .0018) / +.0017 (-.0018, .0063) / +.0015 (-.0017, .0056).
- Size: within-cell sd of inc_index .195, left after F .086; images explain an sd of .004. Implied household R2 of ln y: .00002; if images explained everything left after F, .009.

Caveats: the outcome is an index of observed 2024 variables, not income; income differences given those variables are not tested. 2017 features, 2024 outcome. Household regression weights applied to zone means.

## Rural Araucanía (saved national predictions, 565 zones, 32 comunas, 67,526 households; gain over F, within cell, 95% comuna bootstrap)
- inc_index (F .725, sd .133): ridge img13 +.0076 (.0035, .0140), emb512 +.0127 (-.0005, .0313), ben2048 +.0023 (-.0019, .0061); boosting +.0036 (-.0088, .0126), -.0022 (-.0242, .0177), +.0082 (-.0040, .0214). Ridge placebos ~0.
- wealth (F .728): ridge +.0065 (.0025, .0121), +.0079 (-.0075, .0250), +.0030; boosting img13 +.0067 (-.0005, .0128), emb512 -.0040, ben2048 0.
- Rural 8, 9, 10, 14, 16 (1,797 zones) inc_index: ridge img13 +.0041 (.0016, .0068), emb512 +.0026 (-.0041, .0094), ben2048 -.0014; boosting -.0020 / -.0080 / +.0001. Other rural, not 9: ridge +.0015 / +.0006 / -.0013; boosting -.0017 / -.0036 / -.0078.
- Larger single-outcome gains in rural Araucanía: car emb512 ridge +.060 (.020, .097), boosting +.048 (.012, .081); fixed internet boosting img13 +.029 (.012, .050).
- Size: sd left after F .070; emb512 .015, img13 .012 log points (ridge). Models fit nationally, not for the region.

## Error vs the zone's indigenous share (`test_images_2024_mapuche_share.py` -> mapuche_share.csv; same predictions, no refit)
gap = mean within-cell zone error (actual - predicted) weighted by 2017 indigenous persons minus weighted by non-indigenous persons; log points x 100; 95% comuna bootstrap.
- Rural Araucanía (share .651), inc_index itself -8.3 (-10.0, -6.4). Left after F: ridge -1.6 (-2.5, -0.7), boosting -1.0 (-2.1, 0.0).
  With images, ridge: img13 -1.5 (change +0.13 [.06, .21]), emb512 -1.2 (change +0.38 [.11, .67]), ben2048 -1.6; placebos no change. Boosting: changes +0.19 (-.05, .39), +0.14 (-.28, .46), -0.12 (-.35, .10).
- wealth: itself -6.1; after F ridge -0.35 (-1.2, 0.5), emb512 -0.2; no significant change from images.
  So most of the gap left in inc_index is not in occupation/internet/fuel/tenure; it is in the demographic and dwelling-type terms (2017 -> 2024 change is one reading, not tested).
- Rural 8, 9, 10, 14, 16: inc_index -4.7; after F ridge -1.1 (-1.6, -0.7), emb512 change +0.16 (.07, .27), boosting +0.04 (-.11, .16). All Chile: -3.4; after F -0.16; images change it by <= 0.03.
