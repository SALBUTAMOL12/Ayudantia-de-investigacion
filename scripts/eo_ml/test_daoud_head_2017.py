"""
Daoud, Jordan et al. (2023) head on CASEN 2017 income: CNN frozen, penultimate 512-d layer averaged, then a network with two fully connected
layers (512 -> H -> 1, ReLU; Adam 1e-3). The CNN of a held-out fold never saw its comunas (CNN's 5 folds).
  comuna level (as in the paper): average over zones with household weights -> mean ln y, poverty rate, residual after x + zone attributes.
  household level: E[emb|x,c] -> residual of ln y after x + expected zone census attributes (LASSO fit on the training folds); placebo: images shuffled
  across zones within the cell; 'joint': network on (x, zone attributes[, images]).
Early stopping and weight decay / H chosen on inner validation comunas; output layer starts at zero, so epoch 0 = no images; predictions averaged over
4 inner folds x 3 seeds.
    python -m scripts.eo_ml.test_daoud_head_2017     -> B_inter/eo/2017/casen_expected_zone_test/daoud_head_*.csv
"""
import time, itertools, copy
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
I = {'img13': std(oof.loc[im.zone_id, pc].values), **{f'emb512_{k}': std(em[f'f{k}'].astype('f8')) for k in range(5)}}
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

mom = lambda Z, ww: (Z * ww[:, None]).T @ Z
XA = np.c_[X, AG]; sc = XA.std(0); sc = np.where(sc > 1e-8, sc, 1); XA = XA / sc; nxa = XA.shape[1]
MA = [mom(np.c_[np.ones((cnnf == j).sum()), XA[cnnf == j], lny[cnnf == j]], w[cnnf == j]) for j in range(5)]
def lasso_fit(Mk, tr):
    al = np.logspace(-2, -4, 8); err = np.zeros(8); tot = sum(Mk[k] for k in tr)
    def sol(M, al_):
        n = M[0, 0]; m = M[0] / n; Cc = M / n - np.outer(m, m); G, c = Cc[1:-1, 1:-1], Cc[1:-1, -1]; ev, U = np.linalg.eigh(G); r = ev > 1e-9 * ev.max(); L = (U[:, r] * np.sqrt(ev[r])).T
        b = lasso_path(L, (U[:, r].T @ c) / np.sqrt(ev[r]), alphas=al_ / L.shape[0], max_iter=4000, tol=1e-4)[1]; return b, m[-1] - m[1:-1] @ b
    for k in tr:
        b, a = sol(tot - Mk[k], al); err += [(lambda v_: v_ @ Mk[k] @ v_)(np.r_[a[i], b[:, i], -1.]) for i in range(8)]
    i = err.argmin(); b, a = sol(tot, al[:i + 1]); return b[:, -1], a[-1]
base = {}                                     # base[k]: x + zone attributes prediction for everybody, fit without fold k
for k in range(5): b, a = lasso_fit(MA, [j for j in range(5) if j != k]); base[k] = a + XA @ b
print('x + zone attributes, R2', 1 - sum((w * (lny - base[k]) ** 2)[cnnf == k].sum() for k in range(5)) / sst.sum(), f'{time.time() - t0:.0f}s', flush=True)
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)


def train(Xa, ya, wa, Xv, yv, wv, Xt, H, wd, seed, bs, epochs, patience):
    torch.manual_seed(seed); net = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], H), torch.nn.ReLU(), torch.nn.Linear(H, 1)).to(DEV); torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd); ev = lambda: ((wv * (net(Xv)[:, 0] - yv) ** 2).sum() / wv.sum()).item()
    with torch.no_grad(): best, st, be = ev(), copy.deepcopy(net.state_dict()), 0
    for e in range(1, epochs + 1):
        pm = torch.randperm(len(ya), device=DEV)
        for i in range(0, len(ya), bs):
            q = pm[i:i + bs]; opt.zero_grad(); l = (wa[q] * (net(Xa[q])[:, 0] - ya[q]) ** 2).sum() / wa[q].sum(); l.backward(); opt.step()
        with torch.no_grad(): v_ = ev()
        if v_ < best: best, st, be = v_, copy.deepcopy(net.state_dict()), e
        elif e - be >= patience: break
    net.load_state_dict(st)
    with torch.no_grad(): return net(Xt)[:, 0].cpu().numpy(), best, be


def head(Xtr, ytr, wtr, gtr, Xte, seed, bs, epochs, patience, reps=3):
    """inner 4 folds by comuna; (H, wd) by mean validation loss; average of 4 x reps networks"""
    m = np.average(Xtr, axis=0, weights=wtr); s_ = np.sqrt(np.average((Xtr - m) ** 2, axis=0, weights=wtr)); kp = s_ > 1e-6; Xa = T(((Xtr - m) / s_.clip(1e-6))[:, kp]); Xb = T(((Xte - m) / s_.clip(1e-6))[:, kp]).clamp(-8, 8)
    mu = np.average(ytr, weights=wtr); sd = np.sqrt(np.average((ytr - mu) ** 2, weights=wtr)); y = T((ytr - mu) / sd); ww = T(wtr); u = np.unique(gtr); inn = np.random.default_rng(seed).permutation(len(u)) % 4; fi = inn[np.searchsorted(u, gtr)]; out = {}
    for H, wd in ((32, 1e-2), (128, 1e-2), (32, 1.), (128, 1.)):
        P, L, E = [], [], []
        for j in range(4):
            a_, v_ = T(np.where(fi != j)[0]).long(), T(np.where(fi == j)[0]).long()
            for r in range(reps): q, l, e = train(Xa[a_], y[a_], ww[a_], Xa[v_], y[v_], ww[v_], Xb, H, wd, 1000 * seed + 10 * j + r, bs, epochs, patience); P.append(q); L.append(l); E.append(e)
        out[H, wd] = (np.mean(L), np.mean(P, 0) * sd + mu, np.mean(E))
    k_ = min(out, key=lambda q: out[q][0]); return out[k_][1], k_, out[k_][2]


bt = np.random.default_rng(1).multinomial(len(cu), np.ones(len(cu)) / len(cu), 2000); rows = []
# --- comuna level, as in the paper
cf = cfold.loc[cu].values.astype(int); W_ = pd.DataFrame({'k': zk.values, 'n': nzh, 'i': np.arange(len(im))}).dropna(); W_ = W_[(W_.n > 0) & W_.k.isin(cu)]; ki = np.searchsorted(cu, W_.k.values); den = np.bincount(ki, W_.n, len(cu))
def cmean(M): o = np.zeros((len(cu), M.shape[1])); np.add.at(o, ki, M[W_.i.values] * W_.n.values[:, None]); return o / den[:, None]
EC = {k: cmean(I[f'emb512_{k}']) for k in range(5)}; assert den.min() > 0
prev = pd.read_parquet(f'{B}/eo/2017/comuna_transfer_test/predictions.parquet').set_index('c15').loc[cu]; cw = com(w)
tgt = {'lny': ({k: prev.lny.values for k in range(5)}, prev.lny_s2.values, prev.lny_census.values), 'poor': ({k: prev.poor.values for k in range(5)}, prev.poor_s2.values, prev.poor_census.values),
       'resid': ({k: com(w * (lny - base[k])) / cw for k in range(5)}, prev.resid_s2.values, None)}
for t, (yk, s2, cen_) in tgt.items():
    own = np.array([yk[cf[i]][i] for i in range(len(cu))]); w0 = 1 / s2; mu = np.average(own, weights=w0); tau2 = max(((w0 * (own - mu) ** 2).sum() - (len(cu) - 1)) / (w0.sum() - (w0 ** 2).sum() / w0.sum()), 1e-8); wc = 1 / (tau2 + s2)
    pv, b0, pr, ch = np.zeros(len(cu)), np.zeros(len(cu)), np.zeros(len(cu)), []
    for k in range(5):
        a, te = cf != k, cf == k; pv[te], h_, e_ = head(EC[k][a], yk[k][a], wc[a], cu[a], EC[k][te], 10 + k, 10000, 600, 60); ch.append((h_, round(e_))); b0[te] = np.average(yk[k][a], weights=wc[a])
        # ridge benchmark, penalty by inner 5-fold
        m = np.average(EC[k][a], axis=0, weights=wc[a]); Z = (EC[k] - m) / EC[k][a].std(0).clip(1e-6); sq = np.sqrt(wc[a] / wc[a].mean()); fi = np.random.default_rng(k).permutation(a.sum()) % 5
        def rr(A, y_, sq_, Bm, l): A_ = A * sq_[:, None]; m_ = np.average(y_, weights=sq_ ** 2); return m_ + Bm @ (A_.T @ np.linalg.solve(A_ @ A_.T + l * np.eye(len(y_)), (y_ - m_) * sq_))
        ls = np.logspace(1, 6, 16); er = [sum((sq[fi == j] ** 2 * (yk[k][a][fi == j] - rr(Z[a][fi != j], yk[k][a][fi != j], sq[fi != j], Z[a][fi == j], l)) ** 2).sum() for j in range(5)) for l in ls]; pr[te] = rr(Z[a], yk[k][a], sq, Z[te], ls[int(np.argmin(er))])
    ss = wc * (own - b0) ** 2
    for nm, q in [('NN head, 512-d', pv), ('ridge, 512-d', pr)] + ([('census means (ridge, 23 Nov)', cen_)] if cen_ is not None else []):
        e = wc * (own - q) ** 2; bb = 1 - (bt @ e) / (bt @ ss); rows.append(dict(level='comuna', target=t, features=nm, R2=1 - e.sum() / ss.sum(), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5), ceiling=1 - (wc * s2).sum() / ss.sum(), chosen=str(ch) if 'NN' in nm else ''))
    print(t, f'{time.time() - t0:.0f}s', flush=True)
R1 = pd.DataFrame(rows); R1.to_csv(f'{OUT}/daoud_head_comuna.csv', index=False); pd.set_option('display.width', 250, 'display.max_colwidth', 120); print(R1.drop(columns='chosen').round(3).to_string(index=False)); print(R1[R1.chosen != ''][['target', 'chosen']].to_string(index=False), flush=True)
# --- household level
PV = {'base': np.zeros(len(lny))}; ch = {}
for k in range(5): PV['base'][cnnf == k] = base[k][cnnf == k]
for nm in ('+NN(img)', '+NN(placebo)', 'joint NN(x,agg)', 'joint NN(x,agg,img)', 'joint NN(x,agg,placebo)'):
    pv = np.zeros(len(lny))
    for k in range(5):
        a, te = cnnf != k, cnnf == k; img = (PL if 'placebo' in nm else EI)[:, SL[f'emb512_{k}']].astype('f8'); joint = nm.startswith('joint'); Z = img if not joint else XA if nm.endswith('agg)') else np.c_[XA, img]
        y = lny if joint else lny - base[k]; q, h_, e_ = head(Z[a], y[a], w[a], g[a], Z[te], 20 + k, 2048, 40, 6, reps=2); pv[te] = q if joint else base[k][te] + q; ch.setdefault(nm, []).append((h_, round(e_, 1)))
    PV[nm] = pv; print(nm, ch[nm], f'{time.time() - t0:.0f}s', flush=True)
SS = bt @ com(sst); rows = []
for a, b in (('base', None), ('+NN(img)', 'base'), ('+NN(placebo)', 'base'), ('+NN(img)', '+NN(placebo)'), ('joint NN(x,agg)', 'base'), ('joint NN(x,agg,img)', 'joint NN(x,agg)'), ('joint NN(x,agg,placebo)', 'joint NN(x,agg)'), ('joint NN(x,agg,img)', 'joint NN(x,agg,placebo)')):
    o = dict(features=a, against=b, R2=1 - (w * (lny - PV[a]) ** 2).sum() / sst.sum())
    if b: dl = com(w * ((lny - PV[b]) ** 2 - (lny - PV[a]) ** 2)); bb = (bt @ dl) / SS; o.update(gain=dl.sum() / sst.sum(), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5))
    rows.append(o)
R2 = pd.DataFrame(rows); R2.to_csv(f'{OUT}/daoud_head_household.csv', index=False); print(R2.round(4).to_string(index=False)); print(f'done {time.time() - t0:.0f}s')
