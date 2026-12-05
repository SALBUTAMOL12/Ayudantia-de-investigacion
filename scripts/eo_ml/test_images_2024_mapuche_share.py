"""
Is the error left after the 2017 zone attributes related to the zone's indigenous share, and do images reduce that? (predictions of test_images_2024_aggregates.py, no refit)
Zone error e = y - prediction, within comuna x area (y = 2024 outcome on the 2017 zone, so no CASEN indigenous sample is used). slope: e on the 2017 indigenous share (within cell).
gap: mean error where indigenous persons live minus where non-indigenous persons of the same cells live (both weighted by 2017 persons, within-cell error), in outcome units.
    python -m scripts.eo_ml.test_images_2024_mapuche_share   -> B_inter/eo/2017/images_2024_aggregates/mapuche_share.csv
"""
import numpy as np, pandas as pd
from scripts.eo_ml.test_zone_assignment_2017 import B
D = f'{B}/eo/2017/images_2024_aggregates'; p = pd.read_pickle(f'{D}/preds.pkl'); Z, YD, PR, W, yc, cell = p['Z'], p['YD'], p['PR'], p['W'], p['ycols'], p['cell']
h = pd.read_parquet(f'{B}/harmonized/census_2017_hh.parquet', columns=['zone_id', 'n_people', 'n_indigenous']); g = h.groupby('zone_id').sum().reindex(Z.index)
NI = g.n_indigenous.values.astype(float); NN = np.clip(g.n_people.values - NI, 0, None); sh = NI / (NI + NN); nc = cell.max() + 1
dm = lambda a: a - (np.bincount(cell, W * a, nc) / np.bincount(cell, W, nc))[cell]; S = dm(sh); cm = Z.comuna.values; reg = Z.region.values; u = Z.u.values; rows = []
for sn, s in (('rural Araucania', (reg == 9) & (u == 0)), ('rural 8,9,10,14,16', np.isin(reg, [8, 9, 10, 14, 16]) & (u == 0)), ('urban Araucania', (reg == 9) & (u == 1)), ('all', np.ones(len(Z), bool))):
    uc, ci = np.unique(cm[s], return_inverse=True); bs = np.random.default_rng(1).multinomial(len(uc), np.ones(len(uc)) / len(uc), 4000); by = lambda a: np.bincount(ci, a[s], len(uc))
    xx = by(W * S ** 2); ni, nn = by(NI), by(NN)
    def stats(e):
        a, i, n = by(W * S * e), by(NI * e), by(NN * e); f = lambda m: np.stack([(m @ a) / (m @ xx), (m @ i) / (m @ ni) - (m @ n) / (m @ nn)], -1); return f(np.ones((1, len(uc))))[0], f(bs)
    print(f'\n{sn}: zones {s.sum()}, indigenous share {NI[s].sum() / (NI + NN)[s].sum():.3f}, within-cell sd of share {np.sqrt(np.average(S[s] ** 2, weights=W[s])):.3f}')
    for yn in ('inc_index', 'wealth'):
        t = yc.index(yn); y0, yb = stats(YD[:, t]); print(f'{yn}: outcome itself slope {y0[0]:+.4f} gap {y0[1]:+.4f} ({np.percentile(yb[:, 1], 2.5):+.4f},{np.percentile(yb[:, 1], 97.5):+.4f})')
        for est in ('ridge', 'boost'):
            b0, bb0 = stats(YD[:, t] - PR[est, 'F'][:, t])
            for nm in ('F', 'F+img13', 'F+emb512', 'F+ben2048', 'F+img13~', 'F+emb512~', 'F+ben2048~'):
                q, bq = stats(YD[:, t] - PR[est, nm][:, t]); o = dict(sample=sn, outcome=yn, model=est, features=nm)
                for j, k in enumerate(('slope', 'gap')):
                    o.update({k: q[j], k + '_lo': np.percentile(bq[:, j], 2.5), k + '_hi': np.percentile(bq[:, j], 97.5), f'd_{k}': q[j] - b0[j], f'd_{k}_lo': np.percentile(bq[:, j] - bb0[:, j], 2.5), f'd_{k}_hi': np.percentile(bq[:, j] - bb0[:, j], 97.5)})
                rows.append(o)
        R = pd.DataFrame(rows); print(R[(R['sample'] == sn) & (R.outcome == yn)].drop(columns=['sample', 'outcome']).round(4).to_string(index=False))
R.to_csv(f'{D}/mapuche_share.csv', index=False)
