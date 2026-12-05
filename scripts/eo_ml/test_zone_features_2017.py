"""
Pseudo-outcome check for `test_zone_assignment_2017.py`: what do zone features add to head schooling given x (no schooling)
and the cell (comuna x area), when the zone is known / assigned by logit or naive Bayes?
Zone features: img = 13 out-of-fold image predictions; agg = zone means of x + head schooling built from the 80% sample
(published in 2024). Placebo: the same features shuffled across zones within the cell. Linear (pooled, within cell) and
boosted trees. Evaluation comunas only; models are fit on half of the scored households and R2 is on the other half.
    python -m scripts.eo_ml.test_zone_features_2017
"""
import os, time
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from scripts.eo_ml.test_zone_assignment_2017 import build_features, blocks, nb_loglik, fit_logit, B, OUT, DEV

g = build_features(); rng = np.random.default_rng(7); g['train'] = rng.random(len(g)) < .8
com = np.sort(g.comuna.unique()); tune = set(rng.permutation(com)[:int(.3 * len(com))])
oof = pd.read_parquet(os.path.join(B, 'eo/2017/cnn/oof_predictions.parquet')).set_index('zone_id')
Fc = [c for c in oof.columns if c.startswith('pred_')]; oof = (oof[Fc] - oof[Fc].mean()) / oof[Fc].std()
meta = ['hh_id', 'comuna', 'urban', 'zone_id', 'head_schooling', 'n_indigenous', 'train']
c = [q for q in g.columns if q not in meta and q != 'n_people' and not q.startswith('p_edu_')] + ['n_people']
pos = {q: i for i, q in enumerate(c)}; blk = [(n, [pos[q] for q in l], p) for n, l, p in blocks(c, True)]
gi = g.groupby(['comuna', 'urban']).indices; ns = np.random.default_rng(3); S = {}
add = lambda k, v: S.setdefault(k, []).append(v)
for ic, (cell, ix) in enumerate(gi.items()):
    if cell[0] in tune: continue
    s = g.iloc[ix]; tr, te = s[s.train], s[~s.train]; zs = np.sort(tr.zone_id.unique())
    zm = {z: i for i, z in enumerate(zs)}; te = te[te.zone_id.isin(zm)]
    if len(zs) < 2 or len(te) < 5: continue
    ye = te.zone_id.map(zm).values; yt = torch.tensor(tr.zone_id.map(zm).values, device=DEV)
    Xtr, Xte = (torch.tensor(d[c].values, device=DEV) for d in (tr, te))
    nz = torch.bincount(yt, minlength=len(zs)).float()
    A = torch.zeros(len(zs), len(c), device=DEV).index_add_(0, yt, Xtr); lp = torch.log(nz / nz.sum())
    F = oof.reindex(zs).values; ok = ~np.isnan(F).any(1)
    # zone means (shrunk to the cell) + zone mean head schooling, standardized later by the regressions
    sc = tr.groupby('zone_id').head_schooling.agg(['sum', 'count']).reindex(zs).values; m0 = tr.head_schooling.mean()
    msch = (sc[:, 0] + 10 * m0) / (sc[:, 1] + 10)
    G = np.c_[((A + 10 * A.sum(0) / nz.sum()) / (nz[:, None] + 10)).cpu().numpy(), msch]
    pm = ns.permutation(len(zs)); Lh, Lp = nb_loglik(Xte, A, nz, blk)
    P = {'logit': fit_logit(Xtr, A, nz, .03)(Xte).exp().cpu().numpy(), 'nb': torch.softmax(lp + .7 * Lh + .35 * Lp, 1).cpu().numpy()}
    k = ok[ye] & te.head_schooling.notna().values
    nos = [i for i, q in enumerate(Fc) if 'schooling' not in q]   # imgx / aggx: no schooling among the zone features
    for fn, M in (('img', np.nan_to_num(F)), ('agg', G), ('imgx', np.nan_to_num(F)[:, nos]), ('aggx', G[:, :-1])):
        add(f'{fn}_true', M[ye][k].astype('f4')); add(f'{fn}_trueplacebo', M[pm][ye][k].astype('f4'))
        add(f'{fn}_logit', (P['logit'] @ M)[k].astype('f4')); add(f'{fn}_nb', (P['nb'] @ M)[k].astype('f4'))
        add(f'{fn}_logitplacebo', (P['logit'] @ M[pm])[k].astype('f4'))
    add('X', te[c].values[k]); add('y', te.head_schooling.values[k]); add('cell', np.full(k.sum(), ic)); add('com', np.full(k.sum(), cell[0]))
S = {k: np.concatenate(v) for k, v in S.items()}; cid = S['cell']
dm = lambda a: (a - pd.DataFrame(a).groupby(cid).transform('mean').values)
y = dm(S['y'][:, None].astype(float))[:, 0]; X = dm(S['X'].astype(float)); half = np.random.default_rng(1).random(len(y)) < .5
tst = ~half; sst = (y[tst] ** 2).sum()
def lin(Z):
    Z = Z[:, Z.std(0) > 1e-8]; Z = Z / Z.std(0)
    b = np.linalg.solve(Z[half].T @ Z[half] + 1e-6 * half.sum() * np.eye(Z.shape[1]), Z[half].T @ y[half]); return Z[tst] @ b
def gb(Z):
    return HGB(max_iter=300, learning_rate=.08, max_leaf_nodes=63, min_samples_leaf=50, random_state=0).fit(Z[half], y[half]).predict(Z[tst])
names = ['none'] + [f'{f}_{m}' for f in ('img', 'agg', 'imgx', 'aggx') for m in ('true', 'trueplacebo', 'logit', 'nb', 'logitplacebo')] + ['agg_true+img_true', 'agg_logit+img_logit', 'aggx_true+imgx_true', 'aggx_logit+imgx_logit']
R = []; SE = {}
for nm in names:
    Z = [X] + ([] if nm == 'none' else [dm(S[q].astype(float)) for q in nm.split('+')]); Z = np.hstack(Z)
    for mn, fun in (('linear', lin), ('boosted', gb)):
        e = (y[tst] - fun(Z)) ** 2; SE[nm, mn] = e; R.append(dict(features=nm, model=mn, R2=1 - e.sum() / sst))
R = pd.DataFrame(R).pivot(index='features', columns='model', values='R2').loc[names]
# comuna-cluster bootstrap of the gain over x only
ct = S['com'][tst]; uc, inv = np.unique(ct, return_inverse=True); br = np.random.default_rng(0); W = br.multinomial(len(uc), np.ones(len(uc)) / len(uc), 500)
yy = np.bincount(inv, y[tst] ** 2)
for mn in ('linear', 'boosted'):
    q = {n: W @ np.bincount(inv, SE['none', mn] - SE[n, mn]) / (W @ yy) for n in names}
    R[f'gain_{mn}'] = R[mn] - R.loc['none', mn]
    R[f'lo_{mn}'] = [np.percentile(q[n], 2.5) for n in names]; R[f'hi_{mn}'] = [np.percentile(q[n], 97.5) for n in names]
R.to_csv(os.path.join(OUT, 'zone_features_pseudo_outcome.csv')); print(len(y), len(uc)); print(R.round(4).to_string())
