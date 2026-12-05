"""
Do images add to CASEN 2017 income on top of the expected zone census attributes? Same design as test_casen_expected_zone_2017.py:
agg = E[F|x,c] census attributes; img = E[I|x,c] = sum_z P(z|x,c) I_z. Image sets: img13 (13 out-of-fold CNN predictions), emb512 (penultimate
layer), ben2048 (BigEarthNet, no fine-tuning). emb512 of a held-out fold comes from the CNN that did not see its comunas (CNN's 5 folds = 'cnn'
partition); img13 and ben2048 also on 10 random 5-fold splits ('rand'). placebo: image features shuffled across zones within the cell.
Estimators: ridge with one penalty per block (x, agg, images; the image penalty may be infinite = no images; grouped CV on training comunas);
LASSO and boosting with 30 principal components of emb512 / ben2048 (img13 as is).
    python -m scripts.eo_ml.test_casen_expected_images_2017     -> B_inter/eo/2017/casen_expected_zone_test/images_*.csv
"""
import time, itertools
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.linear_model import lasso_path
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from scripts.tools.features import design_matrix, spec_vars
from scripts.eo_ml.test_zone_assignment_2017 import fit_logit, DEV, B, ROOT

OUT = f'{B}/eo/2017/casen_expected_zone_test'; C = f'{B}/eo/2017/cnn'; S2 = .03; NPC = 30; t0 = time.time(); rng = np.random.default_rng(0)
sv = [v for v in spec_vars(2017, 'B') if not v.endswith('_sq')]
h = pd.read_parquet(f'{B}/harmonized/census_2017_hh.parquet', columns=sv + ['urban', 'comuna', 'zone_id', 'frac_indigenous'])
v = pd.read_csv(f'{ROOT}/data/A_raw/raw/INE/census_2017/Microdato_Censo2017-Viviendas.csv', sep=';', usecols=['COMUNA', 'COMUNA_15R']).drop_duplicates().set_index('COMUNA').COMUNA_15R
h['k'] = h.comuna.astype(int).map(v); h['u'] = h.urban.round().astype(int)
d = pd.read_parquet(f'{B}/harmonized/casen_2017_hh.parquet'); d = d[(d.ypc > 0) & d.ypc.notna()].reset_index(drop=True)
d['k'] = d.comuna.astype(int); d['u'] = d.urban.round().astype(int); med = h[sv].median()
# image features by zone
im = pd.read_csv(f'{C}/stack_index.csv'); em = np.load(f'{B}/eo/2017/comuna_transfer_test/zone_embeddings.npz'); oof = pd.read_parquet(f'{C}/oof_predictions.parquet').set_index('zone_id')
pc = [c for c in oof.columns if c.startswith('pred_')]; zpos = pd.Series(range(len(im)), index=im.zone_id); nzh = im.zone_id.map(h.zone_id.value_counts()).fillna(0).values
zfold = im.zone_id.map(oof.fold); zk = im.zone_id.map(h.drop_duplicates('zone_id').set_index('zone_id').k)
cfold = pd.Series(zfold.values, index=zk.values).dropna(); cfold = cfold[cfold.index.notna()].groupby(level=0).agg(lambda s: s.mode()[0])
std = lambda M: (M - np.average(M, axis=0, weights=nzh)) / np.sqrt(np.average((M - np.average(M, axis=0, weights=nzh)) ** 2, axis=0, weights=nzh)).clip(1e-6)
def pcs(M, k):
    Z = std(M) * np.sqrt(nzh / nzh.mean())[:, None]; e, U = np.linalg.eigh(Z.T @ Z); return std(M) @ U[:, ::-1][:, :k] / np.sqrt(e[::-1][:k] / len(M)), e[::-1][:k].sum() / e.sum()
I = {'img13': std(oof.loc[im.zone_id, pc].values), 'ben2048': std(em['ben'].astype('f8')), **{f'emb512_{k}': std(em[f'f{k}'].astype('f8')) for k in range(5)}}
for q in list(I):
    if q != 'img13': I['pc_' + q], s_ = pcs(I[q], NPC); print(f'{q}: {NPC} PCs keep {s_:.3f} of variance', flush=True)
names = list(I); widths = [I[q].shape[1] for q in names]; off = np.r_[0, np.cumsum(widths)]; IM = np.hstack([I[q] for q in names]).astype('f4'); SL = {q: slice(off[i], off[i + 1]) for i, q in enumerate(names)}; print('image columns', IM.shape)


def phi(a):
    x = a[sv].fillna(med); o = [x.values]
    for q, e in (('head_schooling', [0, 7, 8, 11, 12, 16]), ('n_people', [1, 2, 3, 4, 5]), ('head_age', [30, 45, 60, 75]), ('n_bedrooms', [1, 2, 3])):
        z = x[q].values; o.append(np.stack([(z > l).astype(float) for l in e], 1))
    o.append(np.c_[a.frac_indigenous.fillna(0).values > 0, a.frac_indigenous.fillna(0).values]); return np.hstack(o).astype('f4')


h['tr'] = rng.random(len(h)) < .9
Fn = sv + ['frac_indigenous', 'ln_zone_hh']; p = len(Fn); AG = np.full((len(d), p), np.nan); EI = np.full((len(d), IM.shape[1]), np.nan, 'f4'); PL = np.full((len(d), IM.shape[1]), np.nan, 'f4')
Fx = h[sv].fillna(med).assign(frac_indigenous=h.frac_indigenous.fillna(0)).values.astype('f4'); gi = h.groupby(['k', 'u']).indices; ci = d.groupby(['k', 'u']).indices; mz, dM, dm, dW = 0, 0., 0., 0.
IS = np.r_[SL['img13'], SL['emb512_0']] if False else np.r_[np.arange(SL['img13'].start, SL['img13'].stop), np.arange(SL['emb512_0'].start, SL['emb512_0'].stop)]
for n_, (cell, jx) in enumerate(ci.items()):
    if cell not in gi: continue
    ix = gi[cell]; s = h.iloc[ix]; tr = s.tr.values; zs, zi = np.unique(s.zone_id.values, return_inverse=True); Z = len(zs); nz = np.bincount(zi[tr], minlength=Z).astype(float)
    A = np.stack([np.bincount(zi[tr], Fx[ix][tr, j], Z) for j in range(p - 1)], 1); cm = A.sum(0) / nz.sum(); F = np.c_[(A + 10 * cm) / (nz[:, None] + 10), np.log(nz + 1)]
    zp = zpos.reindex(zs).values; has = ~np.isnan(zp); G = np.zeros((Z, IM.shape[1]), 'f4'); mz += nz[~has].sum()
    if has.any(): G[has] = IM[zp[has].astype(int)]; G[~has] = np.average(G[has], axis=0, weights=nz[has] + 1e-9)
    pm = rng.permutation(Z); keep = nz > 0; tes = np.where(~tr & keep[zi])[0]; tes = rng.choice(tes, 400, False) if len(tes) > 400 else tes; yt = zi[tes]
    if Z > 1:
        X = torch.tensor(phi(s[tr]), device=DEV); nzt = torch.tensor(nz, device=DEV, dtype=torch.float32).clamp(min=1e-6)
        Az = torch.zeros(Z, X.shape[1], device=DEV).index_add_(0, torch.tensor(zi[tr], device=DEV), X); f = fit_logit(X, Az, nzt, S2)
        Pn = f(torch.tensor(phi(d.iloc[jx]), device=DEV)).exp().cpu().numpy(); Pt = f(torch.tensor(phi(s.iloc[tes]), device=DEV)).exp().cpu().numpy()
    else: Pn = np.ones((len(jx), 1), 'f4'); Pt = np.ones((len(tes), 1), 'f4')
    AG[jx] = Pn @ F; EI[jx] = Pn @ G; PL[jx] = Pn @ G[pm]
    H_ = np.c_[F, G[:, IS]]; df = H_[yt] - Pt @ H_; wt = len(ix) / max(len(tes), 1); dM = dM + wt * df.T @ df; dm = dm + wt * df.sum(0); dW += wt * len(tes)
    if n_ % 150 == 0: print(n_, f'{time.time() - t0:.0f}s', flush=True)
print('census households in zones without an image: %.4f' % (mz / h.tr.sum()))
VD = dM / dW - np.outer(dm / dW, dm / dW)
ok = ~np.isnan(AG).any(1) & d.k.isin(cfold.index).values; print('CASEN households used', ok.sum(), 'of', len(d)); d = d[ok].reset_index(drop=True); AG, EI, PL = AG[ok], EI[ok], PL[ok]
lny = np.log(d.ypc.values); w = d.weight.values / d.weight.mean(); g = d.k.values; X = design_matrix(d, 2017, 'B').values.astype(float); cu = np.unique(g); gx = np.searchsorted(cu, g); com = lambda a: np.bincount(gx, a, len(cu))
sst = w * (lny - np.average(lny, weights=w)) ** 2; cnnf = cfold.loc[g].values.astype(int); assert not np.isnan(EI).any()
part = {('cnn', 0): cnnf, **{('rand', r): pd.Series(np.random.default_rng(100 + r).permutation(len(cu)) % 5, index=cu).loc[g].values for r in range(10)}}
XA = np.c_[X, AG]; nx = X.shape[1]
MODELS = {'x': (), 'x+agg': ('agg',), **{f'x+{i}': (i,) for i in ('img13', 'emb512', 'ben2048')}, **{f'x+agg+{i}': ('agg', i) for i in ('img13', 'emb512', 'ben2048')}, **{f'x+agg+{i}(placebo)': ('agg', i, 'pl') for i in ('img13', 'emb512', 'ben2048')}}


def imgblock(nm, k, pcv):
    src = PL if 'pl' in MODELS[nm] else EI
    i = [q for q in MODELS[nm] if q not in ('agg', 'pl')]
    if not i: return None
    q = i[0] if i[0] != 'emb512' else f'emb512_{k}'
    return src[:, SL[('pc_' + q) if pcv and i[0] != 'img13' else q]].astype('f8')


def build(nm, k, pcv):
    b = [X] + ([AG] if 'agg' in MODELS[nm] else []); i = imgblock(nm, k, pcv); sz = [nx] + ([p] if 'agg' in MODELS[nm] else []) + ([i.shape[1]] if i is not None else [])
    return np.hstack(b + ([i] if i is not None else [])), sz


mom = lambda Z, ww: (Z * ww[:, None]).T @ Z
def cen(M): n = M[0, 0]; m = M[0] / n; return M / n - np.outer(m, m), m
def sse(M, b, a): v_ = np.r_[a, b, -1.]; return v_ @ M @ v_
LI = (1e-2, 3e-2, .1, .3, 1, 3, 10, 100, np.inf); LA = (1e-3, 1e-2, .1)


def ridge_fit(Mk, tr, sz):
    """block ridge; penalties by leave-one-training-fold-out; x block 1e-3"""
    hasagg = len(sz) > 1 and sz[1] == p; hasimg = len(sz) > 1 + hasagg; tot = sum(Mk[k] for k in tr); q = sum(sz)
    grid = list(itertools.product(LA if hasagg else (None,), LI if hasimg else (None,))); err = np.zeros(len(grid))
    def sol(M, lam):
        Cc, m = cen(M); pen = np.r_[np.full(nx, 1e-3), np.full(p, lam[0]) if hasagg else [], np.full(sz[-1], lam[1]) if hasimg else []]; kp = np.isfinite(pen); G = Cc[1:1 + q, 1:1 + q][np.ix_(kp, kp)]; G = G + np.diag(pen[kp])
        b = np.zeros(q); b[kp] = np.linalg.solve(G, Cc[1:1 + q, -1][kp]); return b, m[-1] - m[1:1 + q] @ b
    for k in tr:
        for i, lam in enumerate(grid): err[i] += sse(Mk[k], *sol(tot - Mk[k], lam))
    lam = grid[err.argmin()]; return (*sol(tot, lam), lam)


def lasso_fit(Mk, tr):
    al = np.logspace(-2, -4, 8); err = np.zeros(8); tot = sum(Mk[k] for k in tr)
    def sol(M, al_):
        Cc, m = cen(M); G, c = Cc[1:-1, 1:-1], Cc[1:-1, -1]; ev, U = np.linalg.eigh(G); r = ev > 1e-9 * ev.max(); L = (U[:, r] * np.sqrt(ev[r])).T
        b = lasso_path(L, (U[:, r].T @ c) / np.sqrt(ev[r]), alphas=al_ / L.shape[0], max_iter=4000, tol=1e-4)[1]; return b, m[-1] - m[1:-1] @ b
    for k in tr:
        b, a = sol(tot - Mk[k], al); err += [sse(Mk[k], b[:, i], a[i]) for i in range(8)]
    i = err.argmin(); b, a = sol(tot, al[:i + 1]); return b[:, -1], a[-1], al[i]


def job(pk, est, nm):
    f = part[pk]; pv = np.zeros(len(lny)); lam = []; cf = None
    with threadpool_limits(2):
        same = 'emb512' not in nm; cache = None
        for k in range(5):
            if cache is None or not same:
                Z, sz = build(nm, k, est != 'ridge'); sc = np.sqrt(np.average((Z - np.average(Z, axis=0, weights=w)) ** 2, axis=0, weights=w)); sc = np.where(sc > 1e-8, sc, 1); Z = Z / sc
                cache = True
                if est != 'boost': Mk = [mom(np.c_[np.ones((f == j).sum()), Z[f == j], lny[f == j]], w[f == j]) for j in range(5)]
            tr = [j for j in range(5) if j != k]; te = f == k
            if est == 'ridge': b, a, l = ridge_fit(Mk, tr, sz); pv[te] = a + Z[te] @ b; lam.append(l)
            elif est == 'lasso': b, a, l = lasso_fit(Mk, tr); pv[te] = a + Z[te] @ b; lam.append(l)
            else: pv[te] = HGB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=0).fit(Z[~te], lny[~te], sample_weight=w[~te]).predict(Z[te])
            if est == 'ridge' and k == 0: cf = (b / sc)[nx:]
    return (pk, est, nm), pv, lam, cf


jobs = []
for pk in part:
    for est in ('ridge', 'lasso', 'boost'):
        if est == 'boost' and pk[0] == 'rand' and pk[1] >= 5: continue
        for nm in MODELS:
            if 'emb512' in nm and pk[0] == 'rand': continue
            if pk[0] == 'rand' and 'ben2048' in nm and est == 'ridge' and pk[1] >= 5: continue
            if 'placebo' in nm and est == 'boost' and pk[0] == 'rand': continue
            jobs.append((pk, est, nm))
jobs.sort(key=lambda j: -('ben2048' in j[2]) * (j[1] == 'ridge')); print(len(jobs), 'jobs', f'{time.time() - t0:.0f}s', flush=True)
RES = {}
for key, pv, lam, cf in Parallel(n_jobs=12, backend='multiprocessing', verbose=1)(delayed(job)(*j) for j in jobs): RES[key] = (pv, lam, cf)
ind = d.frac_indigenous.values > 0; bt = np.random.default_rng(1).multinomial(len(cu), np.ones(len(cu)) / len(cu), 2000); SS = bt @ com(sst); rows = []
for pt in ('cnn', 'rand'):
    for est in ('ridge', 'lasso', 'boost'):
        for nm in MODELS:
            rs = [pk for pk in part if pk[0] == pt and (pk, est, nm) in RES]
            if not rs: continue
            o = dict(partition=pt, model=est, features=nm, splits=len(rs), R2=np.mean([1 - (w * (lny - RES[pk, est, nm][0]) ** 2).sum() / sst.sum() for pk in rs]))
            for ref in ('x', 'x+agg'):
                dl = sum(com(w * ((lny - RES[pk, est, ref][0]) ** 2 - (lny - RES[pk, est, nm][0]) ** 2)) for pk in rs) / len(rs); bb = (bt @ dl) / SS; t_ = 'x' if ref == 'x' else 'agg'
                o.update({f'gain_{t_}': dl.sum() / sst.sum(), f'lo_{t_}': np.percentile(bb, 2.5), f'hi_{t_}': np.percentile(bb, 97.5)})
            e = np.stack([lny - RES[pk, est, nm][0] for pk in rs]); cr = np.stack([com(w * q) / com(w) for q in e]); o['comuna_sd'] = np.sqrt(np.average(cr ** 2, axis=1, weights=com(w))).mean()
            o['res_ind'] = np.average(e.mean(0)[ind], weights=w[ind]); o['res_non'] = np.average(e.mean(0)[~ind], weights=w[~ind]); o['lam'] = str(RES[rs[0], est, nm][1])[:130]; rows.append(o)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/images_results.csv', index=False); pd.set_option('display.width', 300, 'display.max_colwidth', 90); print(R.round(4).to_string(index=False))
# images vs their placebo
for pt in ('cnn', 'rand'):
    for est in ('ridge', 'lasso', 'boost'):
        for i in ('img13', 'emb512', 'ben2048'):
            a, b = f'x+agg+{i}', f'x+agg+{i}(placebo)'; rs = [pk for pk in part if pk[0] == pt and (pk, est, a) in RES and (pk, est, b) in RES]
            if rs: dl = sum(com(w * ((lny - RES[pk, est, b][0]) ** 2 - (lny - RES[pk, est, a][0]) ** 2)) for pk in rs) / len(rs); bb = (bt @ dl) / SS; print(f'{pt} {est} {i}: true minus placebo {dl.sum() / sst.sum():.4f} [{np.percentile(bb, 2.5):.4f}, {np.percentile(bb, 97.5):.4f}]')
# model-implied gain from the true zone in the census (fold-0 coefficients, ridge)
vy = sst.sum() / w.sum(); ia = np.arange(p); i13 = p + np.arange(13); ie = p + 13 + np.arange(512); key = lambda nm: RES[('cnn', 0), 'ridge', nm][2]
for nm, ixs in (('x+agg', ia), ('x+agg+img13', np.r_[ia, i13]), ('x+agg+emb512', np.r_[ia, ie]), ('x+img13', i13), ('x+emb512', ie)):
    c = key(nm); print(f'{nm}: model-implied extra R2 from the true zone (ridge, fold 0, not validated) {c @ VD[np.ix_(ixs, ixs)] @ c / vy:.4f}')
print(f'done {time.time() - t0:.0f}s')
