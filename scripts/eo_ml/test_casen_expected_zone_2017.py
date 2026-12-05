"""
CASEN 2017 income with expected zone attributes: E[F|x,c] = sum_z P(z|x,c) F_z, census attributes only (no images).
P(z|x,c): logit within comuna x area fit on the 2017 census (90% of households; the other 10% score P), on variables CASEN and the
census share. F_z: zone means of the spec-B variables + indigenous share (90% sample, shrunk to the cell). CASEN is located at comuna x area only.
Income model: ln y on spec B (x) plus zone attributes; LASSO (grouped CV) and boosting; scored on CASEN in held-out comunas, 10 random 5-fold splits.
  cell     comuna x area mean of F (no household-specific information)
  exp      E[F|x,c]                         exp_ni: same, ethnicity not used in P
  exp_ne / cell_ne: no ethnicity anywhere (not in P, indigenous share not in F) = the specification chosen on 24 Nov 2026
  cell+exp both                             placebo: F shuffled across zones within the cell
  rep      10 replicas per household, z ~ P (the expansion; estimation on replicas, prediction at E[F|x,c])
Also: model-implied gain in the census with the TRUE zone = var((F_true - E[F|x,c])'gamma), from the 10% census households. It relies on the estimated gamma.
    python -m scripts.eo_ml.test_casen_expected_zone_2017     -> B_inter/eo/2017/casen_expected_zone_test/
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.linear_model import lasso_path
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from scripts.tools.features import design_matrix, spec_vars
from scripts.eo_ml.test_zone_assignment_2017 import fit_logit, DEV, B, ROOT

OUT = f'{B}/eo/2017/casen_expected_zone_test'; os.makedirs(OUT, exist_ok=True)
SPLITS = 10; K = 10; S2 = .03; t0 = time.time(); rng = np.random.default_rng(0)
sv = [v for v in spec_vars(2017, 'B') if not v.endswith('_sq')]
h = pd.read_parquet(f'{B}/harmonized/census_2017_hh.parquet', columns=sv + ['urban', 'comuna', 'zone_id', 'frac_indigenous', 'region'])
v = pd.read_csv(f'{ROOT}/data/A_raw/raw/INE/census_2017/Microdato_Censo2017-Viviendas.csv', sep=';', usecols=['COMUNA', 'COMUNA_15R']).drop_duplicates().set_index('COMUNA').COMUNA_15R
h['k'] = h.comuna.astype(int).map(v); h['u'] = h.urban.round().astype(int)
d = pd.read_parquet(f'{B}/harmonized/casen_2017_hh.parquet'); d = d[(d.ypc > 0) & d.ypc.notna()].reset_index(drop=True)
d['k'] = d.comuna.astype(int); d['u'] = d.urban.round().astype(int); lny = np.log(d.ypc.values); w = d.weight.values / d.weight.mean(); g = d.k.values
med = h[sv].median()


def phi(a, ind):
    """assignment features (census and CASEN); a: raw frame"""
    x = a[sv].fillna(med); o = [x.values]
    for q, e in (('head_schooling', [0, 7, 8, 11, 12, 16]), ('n_people', [1, 2, 3, 4, 5]), ('head_age', [30, 45, 60, 75]), ('n_bedrooms', [1, 2, 3])):
        z = x[q].values; o.append(np.stack([(z > l).astype(float) for l in e], 1))
    if ind: o.append(np.c_[a.frac_indigenous.fillna(0).values > 0, a.frac_indigenous.fillna(0).values])
    return np.hstack(o).astype('f4')


h['tr'] = rng.random(len(h)) < .9
print('mean of shared variables, census / CASEN (weighted):'); print(pd.DataFrame({'census': h[sv + ['urban', 'frac_indigenous']].mean(), 'casen': [np.average(d[q].fillna(med.get(q, 0)), weights=w) for q in sv + ['urban', 'frac_indigenous']]}).round(3).T.to_string())
Fn = sv + ['frac_indigenous', 'ln_zone_hh']; p = len(Fn)
EF = {m: np.full((len(d), p), np.nan) for m in ('cell', 'exp', 'exp_ni', 'placebo')}; REP = np.full((len(d), K, p), np.nan, 'f4'); diag = []; T_true, T_exp, T_cell, T_key, T_ni = [], [], [], [], []
Fx = h[sv].fillna(med).assign(frac_indigenous=h.frac_indigenous.fillna(0)).values.astype('f4'); gi = h.groupby(['k', 'u']).indices; ci = d.groupby(['k', 'u']).indices
miss = [c for c in ci if c not in gi]; print('CASEN cells without census:', len(miss), sum(len(ci[c]) for c in miss), 'households', flush=True)
torch.manual_seed(0)
for n_, (cell, jx) in enumerate(ci.items()):
    if cell not in gi:
        continue
    ix = gi[cell]; s = h.iloc[ix]; tr = s.tr.values; zs, zi = np.unique(s.zone_id.values, return_inverse=True); Z = len(zs)
    nz = np.bincount(zi[tr], minlength=Z).astype(float); A = np.stack([np.bincount(zi[tr], Fx[ix][tr, j], Z) for j in range(p - 1)], 1); cm = A.sum(0) / nz.sum()
    F = np.c_[(A + 10 * cm) / (nz[:, None] + 10), np.log(nz + 1)]; keep = nz > 0; pr = nz / nz.sum(); pm = rng.permutation(Z); S = {}
    S['cell'] = np.tile(pr @ F, (len(jx), 1)); te = ~tr & keep[zi]; tes = np.where(te)[0]
    if len(tes) > 3000: tes = rng.choice(tes, 3000, False)
    if Z > 1:
        for m, ind in (('exp', True), ('exp_ni', False)):
            X = torch.tensor(phi(s[tr], ind), device=DEV); nzt = torch.tensor(nz, device=DEV, dtype=torch.float32)
            Az = torch.zeros(Z, X.shape[1], device=DEV).index_add_(0, torch.tensor(zi[tr], device=DEV), X); nzt = nzt.clamp(min=1e-6)
            f = fit_logit(X, Az, nzt, S2); Pc = f(torch.tensor(phi(d.iloc[jx], ind), device=DEV)).exp(); Pn = Pc.cpu().numpy(); S[m] = Pn @ F
            if m == 'exp_ni': T_ni.append(f(torch.tensor(phi(s.iloc[tes], ind), device=DEV)).exp().cpu().numpy() @ F)
            if m == 'exp':
                S['placebo'] = Pn @ F[pm]; dr = torch.multinomial(Pc, K, replacement=True).cpu().numpy(); REP[jx] = F[dr]
                lt = f(torch.tensor(phi(s.iloc[tes], ind), device=DEV)).cpu().numpy(); Pt = np.exp(lt); yt = zi[tes]
                diag.append(dict(cell=str(cell), u=cell[1], n=len(tes), N=len(ix), Z=Z, ll=lt[np.arange(len(tes)), yt].mean(), ll0=np.log(pr[yt]).mean(), top1=(lt.argmax(1) == yt).mean()))
                T_true.append(F[yt]); T_exp.append(Pt @ F); T_cell.append(np.tile(pr @ F, (len(tes), 1))); T_key.append(np.full(len(tes), len(ix) / len(tes)))
    else:
        for m in ('exp', 'exp_ni', 'placebo'): S[m] = S['cell']
        REP[jx] = np.tile(F[0], (len(jx), K, 1))
        T_true.append(np.tile(F[0], (len(tes), 1))); T_exp.append(T_true[-1]); T_ni.append(T_true[-1]); T_cell.append(T_true[-1]); T_key.append(np.full(len(tes), len(ix) / max(len(tes), 1)))
    for m in EF: EF[m][jx] = S[m]
    if n_ % 100 == 0: print(n_, len(ci), f'{time.time() - t0:.0f}s', flush=True)
ok = ~np.isnan(EF['exp']).any(1); print('CASEN households used', ok.sum(), 'of', len(d)); d, lny, w, g = d[ok].reset_index(drop=True), lny[ok], w[ok], g[ok]; EF = {m: a[ok] for m, a in EF.items()}; REP = REP[ok]
D = pd.DataFrame(diag); W = D.N; print('P(z|x): log-lik gain over prior %.3f, perplexity %.1f (prior %.1f), top-1 %.3f' % (np.average(D.ll - D.ll0, weights=W), np.exp(-np.average(D.ll, weights=W)), np.exp(-np.average(D.ll0, weights=W)), np.average(D.top1, weights=W)))
Tt, Te, Tc, Tw, Tni = np.vstack(T_true), np.vstack(T_exp), np.vstack(T_cell), np.concatenate(T_key), np.vstack(T_ni)
wv = lambda a: (Tw[:, None] * (a - np.average(a, axis=0, weights=Tw)) ** 2).sum(0) / Tw.sum()
print('zone attributes, census 10%: R2 of E[F|x,c] within cell, share of var(F) between cells'); print(pd.DataFrame({'within_R2': 1 - wv(Tt - Te) / np.maximum(wv(Tt - Tc), 1e-12), 'between': wv(Tc) / wv(Tt)}, index=Fn).round(3).T.to_string())
X = design_matrix(d, 2017, 'B'); Xn = list(X.columns); X = X.values.astype(float); E_ = EF['exp'] - EF['cell']; P_ = EF['placebo'] - EF['cell']
MD = {'x': X, 'x+cell': np.c_[X, EF['cell']], 'x+exp': np.c_[X, EF['exp']], 'x+exp_ni': np.c_[X, EF['exp_ni']], 'x+cell+exp': np.c_[X, EF['cell'], E_], 'x+cell+placebo': np.c_[X, EF['cell'], P_]}
ne = np.array([j for j, q in enumerate(Fn) if q != 'frac_indigenous']); MD['x+cell_ne'] = np.c_[X, EF['cell'][:, ne]]; MD['x+exp_ne'] = np.c_[X, EF['exp_ni'][:, ne]]
REPX = REP.mean(1)
cu = np.unique(g); sst = (w * (lny - np.average(lny, weights=w)) ** 2); AL = np.logspace(-4, -2, 8)
mom = lambda Z, ww: (Z * ww[:, None]).T @ Z


def solve(M, sc, al):
    """LASSO path from moments M of [1, X/sc, y]; returns betas (p, len(al)) and intercepts"""
    n = M[0, 0]; m = M[0] / n; C = M / n - np.outer(m, m); q = C.shape[0] - 2; G = C[1:1 + q, 1:1 + q]; c = C[1:1 + q, -1]
    ev, U = np.linalg.eigh(G); r = ev > 1e-9 * ev.max(); L = (U[:, r] * np.sqrt(ev[r])).T; yt = (U[:, r].T @ c) / np.sqrt(ev[r]); n2 = L.shape[0]
    b = lasso_path(L, yt, alphas=np.sort(al)[::-1] / n2, max_iter=4000, tol=1e-4)[1]; return b, m[-1] - m[1:1 + q] @ b


def sse(M, b, a):
    v_ = np.vstack([a[None], b, -np.ones((1, b.shape[1]))]); return np.einsum('ij,ik,kj->j', v_, M, v_)


def cv_fit(Mk, sc, folds):
    al = np.sort(AL)[::-1]; e = np.zeros(len(al)); tot = sum(Mk[k] for k in folds)
    for k in folds: b, a = solve(tot - Mk[k], sc, al); e += sse(Mk[k], b, a)
    i = e.argmin(); b, a = solve(tot, sc, al[:i + 1]); return b[:, -1], a[-1], al[i]


preds, coefs, alph = {}, {}, {}


def one_split(r):
    P, C = {}, {}
    f = pd.Series(np.random.default_rng(100 + r).permutation(len(cu)) % 5, index=cu).loc[g].values
    with threadpool_limits(2):
        for nm, M in list(MD.items()) + [('x+rep', None)]:
            pv = np.zeros(len(lny))
            if M is None:
                base = MD['x+exp']; sc = np.r_[X.std(0), REP.reshape(-1, p).std(0)]; sc = np.where(sc > 1e-8, sc, 1); Mk = []
                for k in range(5):
                    a = f == k; Zx = np.c_[np.ones(a.sum()), X[a] / sc[:X.shape[1]]]; S_ = 0
                    for q in range(K): S_ = S_ + mom(np.c_[Zx, REP[a, q] / sc[X.shape[1]:], lny[a]], w[a]) / K
                    Mk.append(S_)
            else:
                base = M; sc = M.std(0); sc = np.where(sc > 1e-8, sc, 1); Mk = [mom(np.c_[np.ones((f == k).sum()), M[f == k] / sc, lny[f == k]], w[f == k]) for k in range(5)]
            for k in range(5):
                b, a, al = cv_fit(Mk, sc, [q for q in range(5) if q != k]); pv[f == k] = a + base[f == k] @ (b / sc)
            P[r, 'lasso', nm] = pv; C[nm] = cv_fit(Mk, sc, list(range(5)))[0] / sc
        for nm in (['x', 'x+cell', 'x+exp', 'x+exp_ni', 'x+cell_ne', 'x+exp_ne', 'x+cell+exp', 'x+cell+placebo'] if r < 5 else []):
            pv = np.zeros(len(lny))
            for k in range(5): a = f != k; pv[~a] = HGB(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=0).fit(MD[nm][a], lny[a], sample_weight=w[a]).predict(MD[nm][~a])
            P[r, 'boost', nm] = pv
    print('split', r, f'{time.time() - t0:.0f}s', flush=True)
    return P, C


for P_r, C_r in Parallel(n_jobs=10, backend='multiprocessing')(delayed(one_split)(r) for r in range(SPLITS)):
    preds.update(P_r)
    for nm, c_ in C_r.items(): coefs.setdefault(nm, []).append(c_)
ind = d.frac_indigenous.values > 0; bt = np.random.default_rng(1).multinomial(len(cu), np.ones(len(cu)) / len(cu), 2000); gx = np.searchsorted(cu, g); rows = []
com = lambda a: np.bincount(gx, a, len(cu))
for mod in ('lasso', 'boost'):
    ref = {r: preds[r, mod, 'x'] for r, m, n in preds if m == mod and n == 'x'}
    for nm in [n for n in list(MD) + ['x+rep'] if (0, mod, n) in preds]:
        gl, dl, res, cr = [], 0, [], []
        for r in ref:
            e2, e0 = w * (lny - preds[r, mod, nm]) ** 2, w * (lny - ref[r]) ** 2; gl.append((1 - e2.sum() / sst.sum(), (e0 - e2).sum() / sst.sum())); dl = dl + com(e0 - e2) / len(ref)
            rr = lny - preds[r, mod, nm]; res.append((np.average(rr[ind], weights=w[ind]), np.average(rr[~ind], weights=w[~ind]))); cr.append(com(w * rr) / com(w))
        gl = np.array(gl); bb = (bt @ dl) / (bt @ com(sst)); nc = com(w > 0); cr = np.array(cr)
        rows.append(dict(model=mod, features=nm, R2=gl[:, 0].mean(), gain=gl[:, 1].mean(), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5), gain_min_split=gl[:, 1].min(), gain_max_split=gl[:, 1].max(),
                         comuna_resid_sd=np.sqrt(np.average(cr ** 2, weights=com(w), axis=1)).mean(), resid_indig=np.mean([q[0] for q in res]), resid_non=np.mean([q[1] for q in res])))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/results.csv', index=False); pd.set_option('display.width', 250); print(R.round(4).to_string(index=False))
# pairwise: exp over cell, placebo
for mod in ('lasso', 'boost'):
    for a, b in (('x+exp', 'x+cell'), ('x+cell+exp', 'x+cell'), ('x+cell+exp', 'x+cell+placebo'), ('x+exp', 'x+rep'), ('x+exp_ne', 'x+cell_ne'), ('x+exp_ne', 'x+exp'), ('x+exp_ne', 'x+exp_ni')):
        if (0, mod, a) in preds and (0, mod, b) in preds:
            rs = [r for r in range(SPLITS) if (r, mod, a) in preds]; dl = sum(com(w * ((lny - preds[r, mod, b]) ** 2 - (lny - preds[r, mod, a]) ** 2)) for r in rs) / len(rs); bb = (bt @ dl) / (bt @ com(sst))
            print(f'{mod}: {a} minus {b}: {dl.sum() / sst.sum():.4f} [{np.percentile(bb, 2.5):.4f}, {np.percentile(bb, 97.5):.4f}]')
# model-implied gain with the true zone in the census, and attenuation of replicas
vy = sst.sum() / w.sum(); q = X.shape[1]; print('var ln y', vy)
for nm, sel in (('x+exp', slice(q, q + p)), ('x+rep', slice(q, q + p)), ('x+cell+exp', slice(q + p, q + 2 * p))):
    c = np.array(coefs[nm])[:, sel]; out = [np.average((((Tt - Te) @ c_) - np.average((Tt - Te) @ c_, weights=Tw)) ** 2, weights=Tw) / vy for c_ in c]
    tot = [np.average(((Tt @ c_) - np.average(Tt @ c_, weights=Tw)) ** 2, weights=Tw) ** .5 for c_ in c]
    print(f'{nm}: implied R2 gain from true zone over E[F] = {np.mean(out):.4f} (range over splits {np.min(out):.4f}-{np.max(out):.4f}); sd of zone term F_true*gamma = {np.mean(tot):.3f}')
c = np.array(coefs['x+exp_ne'])[:, q:]; o_ = [((Tt - Tni)[:, ne] @ c_, Tt[:, ne] @ c_) for c_ in c]; va = lambda a: np.average((a - np.average(a, weights=Tw)) ** 2, weights=Tw)
print(f'x+exp_ne: implied R2 gain from true zone over E[F] = {np.mean([va(a) / vy for a, _ in o_]):.4f} (range {min(va(a) / vy for a, _ in o_):.4f}-{max(va(a) / vy for a, _ in o_):.4f}); sd of zone term = {np.mean([va(b) ** .5 for _, b in o_]):.3f}')
pd.DataFrame({n: np.array(coefs[n])[:, q:q + p].mean(0) for n in ('x+exp', 'x+rep')}, index=Fn).to_csv(f'{OUT}/zone_coefs.csv'); print(f'done {time.time() - t0:.0f}s')
