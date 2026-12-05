"""
Do 2017 images carry wealth information, within comuna x area, that the 2017 zone census attributes do not? (exact zones, no P(z|x))
Outcomes: 2024 census aggregates rebuilt for the 2017 zones (2024 blocks / entidades assigned by location):
  inc_index = predicted mean log income pc: household regression in CASEN 2024 on variables that the 2024 aggregates have, applied to zone means
  wealth    = inc_index using only what 2017 x/F lack (occupation, internet, fuel, tenure); plus single shares.
Features: F = 2017 zone means of the spec-B variables (+ squares + ln households), no ethnicity; images = img13 / emb512 / ben2048;
placebo = images shuffled across zones within the cell. All demeaned by comuna x area. Held-out comunas (CNN's 5 folds).
    python -m scripts.eo_ml.test_images_2024_aggregates   -> B_inter/eo/2017/images_2024_aggregates/
"""
import os, time, numpy as np, pandas as pd, geopandas as gpd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from scripts.tools.features import spec_vars
from scripts.eo_ml.test_zone_assignment_2017 import B, ROOT

t0 = time.time(); OUT = f'{B}/eo/2017/images_2024_aggregates'; os.makedirs(OUT, exist_ok=True); C = f'{B}/eo/2017/cnn'
R17 = f'{ROOT}/data/A_raw/raw/INE/census_2017'; R24 = f'{ROOT}/data/A_raw/raw/INE/Cartografia_censo2024_Pais/Cartografia_censo2024_Pais_'
KEY = ['comuna', 'dc', 'area', 'zc_loc']; num = lambda s: pd.to_numeric(s, errors='coerce').fillna(0).astype(int); U = 32719
AGE = ['n_edad_0_5', 'n_edad_6_13', 'n_edad_14_17', 'n_edad_60_mas']; CI = [f'n_ciuo_{k}' for k in range(10)]
TR = ['auto', 'publico', 'camina', 'bicicleta', 'motocicleta', 'cab_lan_bote', 'otros']
V = ['n_per', 'n_hog', 'n_vp_ocupada', 'n_jefatura_mujer', 'n_ocupado', 'n_serv_internet_fija', 'n_serv_internet_satelital', 'n_serv_compu', 'n_comb_cocina_lena', 'n_comb_calefaccion_lena',
     'n_tenencia_propia_pagada', 'n_tenencia_propia_pagandose', 'n_tipo_viv_depto', 'n_tipo_viv_mediagua'] + AGE + CI + [f'n_transporte_{q}' for q in TR]


def zones24():
    """2024 counts on 2017 zones"""
    f = f'{OUT}/zones2017_counts2024.parquet'
    if os.path.exists(f): return pd.read_parquet(f)
    zid = pd.read_csv(f'{R17}/Microdato_Censo2017-Viviendas.csv', sep=';', usecols=['COMUNA', 'DC', 'AREA', 'ZC_LOC', 'ID_ZONA_LOC']).drop_duplicates('ID_ZONA_LOC'); zid.columns = KEY + ['zone_id']
    m = gpd.read_file(f'{R17}/Microdatos_Manzana.shp', columns=['CUT', 'CODIGO_DIS', 'ZONA_CENSA'])
    m = gpd.GeoDataFrame(dict(comuna=num(m.CUT), dc=num(m.CODIGO_DIS), area=1, zc_loc=num(m.ZONA_CENSA)), geometry=m.geometry).to_crs(U).merge(zid, on=KEY)
    e = gpd.read_file(f'{R17}/Microdatos_Entidad.shp', columns=['COD_COMUNA', 'DISTRITO', 'AREA', 'CODIGO_LOC'])
    e = gpd.GeoDataFrame(dict(comuna=num(e.COD_COMUNA), dc=num(e.DISTRITO), area=num(e.AREA), zc_loc=num(e.CODIGO_LOC)), geometry=e.geometry).to_crs(U).merge(zid, on=KEY)
    a = gpd.read_parquet(R24 + 'Manzanas.parquet', columns=V + ['AREA_C', 'SHAPE']); b = gpd.read_parquet(R24 + 'Entidades.parquet', columns=V + ['SHAPE'])
    a = a.set_geometry('SHAPE').to_crs(U); b = b.set_geometry('SHAPE').to_crs(U); a[V] = a[V].fillna(0); b[V] = b[V].fillna(0)
    out = []
    for nm, q, base, dist in (('urban', a[a.AREA_C == 'URBANO'], m, 60), ('rural', pd.concat([a[a.AREA_C != 'URBANO'], b]), e, 300)):
        q = gpd.GeoDataFrame(q[V].reset_index(drop=True), geometry=gpd.GeoSeries(q.geometry.representative_point().values, crs=U), crs=U)
        j = gpd.sjoin_nearest(q, base[['zone_id', 'geometry']], max_distance=dist); j = j[~j.index.duplicated()]
        print(nm, f'2024 units matched {len(j)}/{len(q)}, households {j.n_hog.sum() / q.n_hog.sum():.3f}', flush=True); out.append(j[['zone_id'] + V])
    z = pd.concat(out).groupby('zone_id').sum().reset_index(); z.to_parquet(f); return z


# ---- CASEN 2024 income weights
c = pd.read_parquet(f'{B}/harmonized/casen_2024_hh.parquet'); raw = pd.read_stata(f'{ROOT}/data/A_raw/raw/MDS/casen/casen_2024.dta', columns=['folio', 'edad', 'oficio1_08'], convert_categoricals=False)
for k in range(10): raw[f'ci{k}'] = (raw.oficio1_08 == k).astype(int)
raw['a05'] = raw.edad.between(0, 5) * 1; raw['a613'] = raw.edad.between(6, 13) * 1; raw['a1417'] = raw.edad.between(14, 17) * 1; raw['a60'] = (raw.edad >= 60) * 1
p = raw.groupby('folio')[[q for q in raw if q not in ('folio', 'edad', 'oficio1_08')]].sum(); c['folio'] = c.hh_id.astype(str).str.replace(r'\.0$', '', regex=True); p.index = p.index.astype('int64').astype(str)
print('CASEN hh matched to persons', c.folio.isin(p.index).mean()); c = c.merge(p, left_on='folio', right_index=True, how='inner'); c = c[c.ypc > 0]
CX = {'per': 'n_people', 'a05': 'a05', 'a613': 'a613', 'a1417': 'a1417', 'a60': 'a60', 'jm': 'head_female', **{f'ci{k}': f'ci{k}' for k in range(10)}, 'fija': 'a_internet_fixed', 'sat': 'a_internet_sat', 'coc': 'fuel_wood', 'cal': 'heat_wood', 'prop': 'tenure_owned', 'depto': 'dw_apt', 'med': 'dw_precarious'}
WK = [f'ci{k}' for k in range(10)] + ['fija', 'sat', 'coc', 'cal', 'prop']
X = c[list(CX.values())].fillna(0).astype(float).values; X1 = np.c_[np.ones(len(X)), X]; w = c.weight.values; y = np.log(c.ypc.values); bt = np.linalg.solve(X1.T @ (X1 * w[:, None]), X1.T @ (w * y)); bt = dict(zip(CX, bt[1:]))
r2 = 1 - np.average((y - X1 @ np.r_[np.linalg.solve(X1.T @ (X1 * w[:, None]), X1.T @ (w * y))]) ** 2, weights=w) / np.cov(y, aweights=w); print('CASEN 2024 R2', round(float(r2), 3)); print({k: round(v, 3) for k, v in bt.items()})

# ---- outcomes by 2017 zone
z = zones24(); z = z[z.n_hog > 0].set_index('zone_id'); H = z.n_hog
ZM = {'per': z.n_per / H, 'a05': z.n_edad_0_5 / H, 'a613': z.n_edad_6_13 / H, 'a1417': z.n_edad_14_17 / H, 'a60': z.n_edad_60_mas / H, 'jm': z.n_jefatura_mujer / H, **{f'ci{k}': z[f'n_ciuo_{k}'] / H for k in range(10)},
      'fija': z.n_serv_internet_fija / H, 'sat': z.n_serv_internet_satelital / H, 'coc': z.n_comb_cocina_lena / H, 'cal': z.n_comb_calefaccion_lena / H, 'prop': (z.n_tenencia_propia_pagada + z.n_tenencia_propia_pagandose) / H,
      'depto': z.n_tipo_viv_depto / z.n_vp_ocupada.clip(1), 'med': z.n_tipo_viv_mediagua / z.n_vp_ocupada.clip(1)}
occ = z.n_ocupado.clip(1); Y = pd.DataFrame({'inc_index': sum(bt[k] * ZM[k] for k in CX), 'wealth': sum(bt[k] * ZM[k] for k in WK), 'prof': (z.n_ciuo_1 + z.n_ciuo_2) / occ, 'elem': z.n_ciuo_9 / occ, 'internet_fija': ZM['fija'],
     'compu': z.n_serv_compu / H, 'auto': z.n_transporte_auto / z[[f'n_transporte_{q}' for q in TR]].sum(axis=1).clip(1), 'lena_cal': ZM['cal'], 'mortgage': z.n_tenencia_propia_pagandose / H})
# ---- F and images
sv = [q for q in spec_vars(2017, 'B') if not q.endswith('_sq')]; h = pd.read_parquet(f'{B}/harmonized/census_2017_hh.parquet', columns=sv + ['urban', 'comuna', 'zone_id']); h[sv] = h[sv].fillna(h[sv].median())
g = h.groupby('zone_id'); Z = g[sv].mean(); Z['n17'] = g.size(); Z['comuna'] = g.comuna.first().astype(int); Z['u'] = (g.urban.mean() > .5).astype(int); Z['region'] = Z.comuna // 1000
im = pd.read_csv(f'{C}/stack_index.csv'); em = np.load(f'{B}/eo/2017/comuna_transfer_test/zone_embeddings.npz'); oof = pd.read_parquet(f'{C}/oof_predictions.parquet').set_index('zone_id'); pc = [q for q in oof.columns if q.startswith('pred_')]
row = pd.Series(range(len(im)), index=im.zone_id); row = row[~row.index.duplicated()]
Z = Z.join(Y, how='inner').join(z.n_hog.rename('n24')); Z = Z[Z.index.isin(row.index) & Z.index.isin(oof.index)]; Z['ratio'] = Z.n24 / Z.n17; tot = len(Z), Z.n17.sum()
Z = Z[(Z.n17 >= 50) & (Z.n24 >= 50) & Z.ratio.between(.5, 2)]; Z = Z.dropna(subset=list(Y)); Z['cell'] = Z.comuna * 10 + Z.u; Z = Z[Z.groupby('cell').comuna.transform('size') >= 2]
print(f'zones {len(Z)} of {tot[0]}, households {Z.n17.sum() / tot[1]:.3f}, cells {Z.cell.nunique()}, urban {(Z.u == 1).sum()}; hh ratio 2024/2017 p10-p50-p90', Z.ratio.quantile([.1, .5, .9]).round(2).tolist(), flush=True)
W = Z.n17.values.astype(float); W = W / W.mean(); cell = pd.factorize(Z.cell)[0]; nc = cell.max() + 1; sw = np.bincount(cell, W)
def dm(M):
    M = np.asarray(M, float); M = M[:, None] if M.ndim == 1 else M; mu = np.stack([np.bincount(cell, W * M[:, j], nc) for j in range(M.shape[1])], 1) / sw[:, None]; return M - mu[cell]
def sc(M): return M / np.sqrt(np.average(M ** 2, axis=0, weights=W)).clip(1e-6)
zi = row.reindex(Z.index).values; cf = Z.index.map(oof.fold).values; cm = Z.comuna.values; cfold = pd.Series(cf, index=cm).groupby(level=0).agg(lambda s: s.mode()[0]); fold = pd.Series(cm).map(cfold).values.astype(int)
F0 = np.c_[Z[sv].values, np.log(Z.n17.values)]; Fs = (F0 - np.average(F0, axis=0, weights=W)) / np.sqrt(np.cov(F0.T, aweights=W).diagonal()).clip(1e-6); F = sc(dm(np.c_[Fs, Fs ** 2, Fs * Z.u.values[:, None]]))
IM = {'img13': [oof.loc[Z.index, pc].values] * 5, 'emb512': [em[f'f{k}'][zi].astype(float) for k in range(5)], 'ben2048': [em['ben'][zi].astype(float)] * 5}
rng = np.random.default_rng(0); perm = np.arange(len(Z))
for i in range(nc): ix = np.where(cell == i)[0]; perm[ix] = rng.permutation(ix)
ycols = list(Y); YD = dm(Z[ycols].values); LF = [1e-4, 1e-3, 1e-2, 1e-1]; LI = [1e-2, 3e-2, .1, .3, 1, 3, 10, 30, np.inf]
def solve(G, b, pF, lf, li):
    keep = np.arange(len(G)) if np.isfinite(li) else np.arange(pF); D = np.r_[np.full(pF, lf), np.full(len(G) - pF, li)][keep]
    B_ = np.zeros((len(G), b.shape[1])); B_[keep] = np.linalg.solve(G[np.ix_(keep, keep)] + np.diag(D), b[keep]); return B_
def ridge(k, blocks):
    """blocks = (F or None, I or None); returns test predictions, chosen penalties per outcome"""
    M = np.hstack([q for q in blocks if q is not None]); pF = 0 if blocks[0] is None else blocks[0].shape[1]; tr = fold != k; te = ~tr
    grp = np.random.default_rng(k).permutation(nc)[cell] % 5; cg = pd.factorize(cm)[0]; grp = np.random.default_rng(k).permutation(cg.max() + 1)[cg] % 5
    G = lambda s: ((M[s].T * W[s]) @ M[s], (M[s].T * W[s]) @ YD[s], W[s].sum()); gs = [G(tr & (grp == q)) for q in range(5)]; GA = sum(a[0] for a in gs); bA = sum(a[1] for a in gs); nA = sum(a[2] for a in gs)
    lfs = LF if pF else [1e-3]; lis = LI if blocks[1] is not None else [1.]; E = np.zeros((len(lfs), len(lis), YD.shape[1]))
    for q in range(5):
        v = tr & (grp == q); n = nA - gs[q][2]; g_, b_ = (GA - gs[q][0]) / n, (bA - gs[q][1]) / n
        for i, lf in enumerate(lfs):
            for j, li in enumerate(lis): E[i, j] += (W[v][:, None] * (YD[v] - M[v] @ solve(g_, b_, pF, lf, li)) ** 2).sum(0)
    P = np.zeros((te.sum(), YD.shape[1])); ch = []
    for t in range(YD.shape[1]):
        i, j = np.unravel_index(E[:, :, t].argmin(), E[:, :, t].shape); ch.append((lfs[i], lis[j])); P[:, t] = M[te] @ solve(GA / nA, bA[:, [t]] / nA, pF, lfs[i], lis[j])[:, 0]
    return P, ch
def imgs(nm, k, pl):
    M = IM[nm][k]; M = M[perm] if pl else M; return sc(dm(M))
def pcs(M, n=30):
    e, V_ = np.linalg.eigh((M.T * W) @ M); return M if M.shape[1] <= n else M @ V_[:, ::-1][:, :n]
FB = np.c_[dm(F0), F0, Z.u.values]
def job(est, nm, k):
    with threadpool_limits(4):
        s = nm.split('+'); hasF = s[0] == 'F'; iname = s[-1] if s[-1] != 'F' else None; pl = bool(iname) and iname.endswith('~'); I = imgs(iname.rstrip('~'), k, pl) if iname else None
        if est == 'ridge': P, ch = ridge(k, (F if hasF else None, I)); return (est, nm, k), P, ch
        M = np.hstack(([FB] if hasF else []) + ([pcs(I)] if iname else [])); tr = fold != k; P = np.zeros(((~tr).sum(), YD.shape[1]))
        for t in range(YD.shape[1]): P[:, t] = np.mean([HGB(max_iter=250, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5, random_state=r).fit(M[tr], YD[tr, t], sample_weight=W[tr]).predict(M[~tr]) for r in range(2)], axis=0)
        return (est, nm, k), P, None
NM = ['F', 'img13', 'emb512', 'ben2048', 'F+img13', 'F+emb512', 'F+ben2048', 'F+img13~', 'F+emb512~', 'F+ben2048~']
jobs = [(e, n, k) for e in ('ridge', 'boost') for n in NM for k in range(5)]
res = {}
for key, P, ch in Parallel(n_jobs=7, backend='multiprocessing', verbose=1)(delayed(job)(*j) for j in jobs): res[key] = (P, ch)
PR = {(e, n): np.zeros_like(YD) for e in ('ridge', 'boost') for n in NM}
for (e, n, k), (P, ch) in res.items(): PR[e, n][fold == k] = P - 0
for q in PR: PR[q] = dm(PR[q])                                   # within-cell predictions
# ---- results: within-cell R2, comuna bootstrap
uc, ci_ = np.unique(cm, return_inverse=True); bs = np.random.default_rng(1).multinomial(len(uc), np.ones(len(uc)) / len(uc), 2000); rows = []
sub = {'all': np.ones(len(Z), bool), 'urban': Z.u.values == 1, 'rural': Z.u.values == 0, 'south (8,9,14,10)': np.isin(Z.region.values, [8, 9, 10, 14, 16])}
for sn, sm in sub.items():
    by = lambda e: np.bincount(ci_[sm], e[sm], len(uc))
    for t, yn in enumerate(ycols):
        tt = by(W * YD[:, t] ** 2); BT = bs @ tt
        for est in ('ridge', 'boost'):
            er = {n: by(W * (YD[:, t] - PR[est, n][:, t]) ** 2) for n in NM}
            for n in NM:
                o = dict(sample=sn, outcome=yn, model=est, features=n, R2=1 - er[n].sum() / tt.sum(), sd_y=np.sqrt(tt.sum() / W[sm].sum()))
                for ref, tag in (('F', 'F'), (n + '~', 'placebo')):
                    if ref in er and n != ref and n.startswith('F+'): dl = er[ref] - er[n]; q = (bs @ dl) / BT; o.update({f'gain_{tag}': dl.sum() / tt.sum(), f'lo_{tag}': np.percentile(q, 2.5), f'hi_{tag}': np.percentile(q, 97.5)})
                rows.append(o)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/results.csv', index=False); pd.set_option('display.width', 250, 'display.max_rows', 500)
pd.to_pickle(dict(Z=Z, YD=YD, PR=PR, W=W, ycols=ycols, fold=fold, cell=cell, chosen={k: v[1] for k, v in res.items()}), f'{OUT}/preds.pkl')
for sn in sub: print('\n==', sn, 'zones', sub[sn].sum()); print(R[(R['sample'] == sn) & (R.outcome.isin(ycols if sn == 'all' else ['inc_index', 'wealth']))].drop(columns='sample').round(4).to_string(index=False))
print(f'done {time.time() - t0:.0f}s')
