"""
Comuna-level transfer learning to CASEN 2017 income (as Daoud, Jordan et al. 2023): zone CNN features averaged to the comuna with
census household weights, then a ridge head on the comuna's CASEN outcome. Tested in comunas held out from BOTH the CNN and the head
(the 5 CNN folds), against and on top of comuna means of the census variables.

Targets (comuna, CASEN 2017): lny = mean log income per capita; poor = poverty rate (persons); resid = mean first-stage residual (spec B
LASSO re-fit without the fold's comunas), i.e. the location effect that household variables miss.
Feature blocks: census = comuna means of the spec-B census variables + urban, indigenous share, log households, region dummies;
  img13 = 13 out-of-fold predictions; emb512 = penultimate layer of the fold's own CNN (its training comunas are in-sample for the CNN's
  census targets, so the head can over-trust it); ben2048 = BigEarthNet encoder without fine-tuning.
Weights 1/(tau2 + s2_c), s2_c = sampling variance of the CASEN comuna mean (clusters = segmento, smoothed as sigma2/n).

    python -m scripts.eo_ml.test_comuna_transfer_2017          -> B_inter/eo/2017/comuna_transfer_test/
"""
import os, itertools
import numpy as np, pandas as pd, torch
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.tools.features import design_matrix, spec_vars
from scripts.eo_ml.train_zone_cnn import ZoneCNN, predict, BEN_MEAN, BEN_STD, TARGETS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = f'{ROOT}/data/B_inter'; C = f'{B}/eo/2017/cnn'; OUT = f'{B}/eo/2017/comuna_transfer_test'
os.makedirs(OUT, exist_ok=True)


def embeddings():
    f = f'{OUT}/zone_embeddings.npz'
    if os.path.exists(f): return dict(np.load(f))
    stack = np.ascontiguousarray(np.load(f'{C}/stack.npy', mmap_mode='r')); idx = np.arange(len(stack))
    mean = torch.tensor(BEN_MEAN, device='cuda')[None, :, None, None]; std = torch.tensor(BEN_STD, device='cuda')[None, :, None, None]
    o = {}
    m = ZoneCNN(len(TARGETS)).cuda()
    class Enc(torch.nn.Module):
        def __init__(s, e): super().__init__(); s.e = e
        def forward(s, x, embed=False): return s.e(x)
    o['ben'] = predict(Enc(m.enc), stack, idx, mean, std); print('ben', o['ben'].shape, flush=True)
    for k in range(5):
        m = ZoneCNN(len(TARGETS)).cuda(); m.load_state_dict(torch.load(f'{C}/fold{k}.pt')); o[f'f{k}'] = predict(m, stack, idx, mean, std, embed=True)
        print('fold', k, o[f'f{k}'].shape, flush=True)
    np.savez(f, **o); return o


def wmean(df, cols, w, by):
    t = df[cols].multiply(df[w], axis=0).where(df[cols].notna()); d = df[cols].notna().multiply(df[w], axis=0)
    return t.groupby(df[by]).sum() / d.groupby(df[by]).sum()


def ridge(Xa, y, w, Xb, lam):
    mu = np.average(y, weights=w); s = np.sqrt(w / w.mean()); A = Xa * s[:, None]; yy = (y - mu) * s
    K = A @ A.T; a = np.linalg.solve(K + lam * np.eye(len(y)), yy); return mu + Xb @ (A.T @ a)


def prep(blocks, gam, tr, te, w):
    A, T = [], []
    for X, g in zip(blocks, gam):
        if g == 0: continue
        m = np.average(X[tr], axis=0, weights=w[tr]); s = X[tr].std(0); k = s > 1e-8
        A.append(np.sqrt(g / k.sum()) * ((X[tr] - m) / np.where(k, s, 1))[:, k]); T.append(np.sqrt(g / k.sum()) * ((X[te] - m) / np.where(k, s, 1))[:, k])
    return np.hstack(A), np.hstack(T)


LAM = np.logspace(-2, 3, 11)


def fit_predict(blocks, y, w, tr, te, seed):
    """ridge with one penalty per block; penalties by inner 5-fold CV on the training comunas"""
    grid = [(1.,)] if len(blocks) == 1 else [(1., g) for g in (0, .03, .1, .3, 1, 3, 10)]
    inner = np.random.default_rng(seed).permutation(len(tr)) % 5; best = (np.inf, None)
    for gam in grid:
        err = np.zeros(len(LAM))
        for j in range(5):
            a, b = tr[inner != j], tr[inner == j]; Xa, Xb = prep(blocks, gam, a, b, w)
            for i, l in enumerate(LAM): err[i] += (w[b] * (y[b] - ridge(Xa, y[a], w[a], Xb, l)) ** 2).sum()
        i = err.argmin()
        if err[i] < best[0]: best = (err[i], (gam, LAM[i]))
    gam, l = best[1]; Xa, Xb = prep(blocks, gam, tr, te, w); return ridge(Xa, y[tr], w[tr], Xb, l), gam


def main():
    emb = embeddings()
    im = pd.read_csv(f'{C}/stack_index.csv'); oof = pd.read_parquet(f'{C}/oof_predictions.parquet').set_index('zone_id')
    cols = [c for c in spec_vars(2017, 'B')]
    h = pd.read_parquet(f'{B}/harmonized/census_2017_hh.parquet', columns=list(dict.fromkeys(cols + ['zone_id', 'comuna', 'urban', 'frac_indigenous', 'region'])))
    v = pd.read_csv(f'{ROOT}/data/A_raw/raw/INE/census_2017/Microdato_Censo2017-Viviendas.csv', sep=';', usecols=['COMUNA', 'COMUNA_15R']).drop_duplicates().set_index('COMUNA').COMUNA_15R
    h['c15'] = h.comuna.astype(int).map(v)
    zc = h.groupby('zone_id').agg(n=('c15', 'size'), c15=('c15', 'first')); im['n'] = im.zone_id.map(zc.n).fillna(0); im['c15'] = im.zone_id.map(zc.c15)
    fold_of = pd.Series(im.zone_id.map(oof.fold).values, index=im.c15).dropna(); fold_of = fold_of[fold_of.index.notna()].groupby(level=0).agg(lambda s: s.mode()[0])
    # census block
    S = h.groupby('c15')[cols + ['urban', 'frac_indigenous']].mean(); S['ln_hh'] = np.log(h.groupby('c15').size())
    # CASEN
    d = pd.read_parquet(f'{B}/harmonized/casen_2017_hh.parquet'); d = d[(d.ypc > 0) & d.ypc.notna()].copy()
    seg = pd.read_stata(f'{ROOT}/data/A_raw/raw/MDS/casen/casen_2017.dta', columns=['folio', 'segmento'], convert_categoricals=False).drop_duplicates('folio')
    d['seg'] = d.hh_id.map(pd.Series(seg.segmento.values, index=seg.folio.astype('int64'))); d['c15'] = d.comuna.astype(int); d['lny'] = np.log(d.ypc)
    d['wp'] = d.weight * d.numper; X = design_matrix(d, 2017, 'B'); d['fold'] = d.c15.map(fold_of)
    print('casen hh', len(d), 'comunas', d.c15.nunique(), 'without CNN fold:', d.fold.isna().sum())
    com = np.sort(d.c15.unique()); pos = pd.Series(range(len(com)), index=com)
    reg = pd.get_dummies(d.groupby('c15').region13.first().reindex(com)).values.astype(float)
    blocks = {'census': np.hstack([S.reindex(com).values, reg])}
    def agg(M):
        k = (im.n > 0) & im.c15.notna(); wz = im.n[k].values; c = im.c15[k].astype(int).values; df = pd.DataFrame(M[k.values]); df['w'] = wz
        num = df.drop(columns='w').multiply(wz, axis=0).groupby(c).sum(); return (num.div(pd.Series(wz).groupby(c).sum(), axis=0)).reindex(com).values
    pc = [f'pred_{t}' for t in TARGETS]; blocks['img13'] = agg(oof.loc[im.zone_id, pc].values); blocks['ben2048'] = agg(emb['ben'])
    E5 = {k: agg(emb[f'f{k}']) for k in range(5)}
    assert not any(np.isnan(b).any() for b in blocks.values()) and not np.isnan(E5[0]).any()
    fold = fold_of.reindex(com).values
    # targets: residual is fold specific (first stage fit without the fold)
    yfix = {'lny': d.groupby('c15').apply(lambda g: np.average(g.lny, weights=g.weight), include_groups=False).reindex(com).values,
            'poor': d.groupby('c15').apply(lambda g: np.average(g.poor_official, weights=g.wp), include_groups=False).reindex(com).values}
    R = {}
    for k in range(5):
        tr = (d.fold != k).values; m = make_pipeline(StandardScaler(), Lasso(alpha=3.562e-4, max_iter=5000)).fit(X[tr], d.lny[tr], lasso__sample_weight=d.weight[tr].values)
        r = d.lny.values - m.predict(X); R[k] = pd.DataFrame({'c': d.c15, 'r': r, 'w': d.weight})
    rescom = {k: (q.r * q.w).groupby(q.c).sum().div(q.w.groupby(q.c).sum()).reindex(com).values for k, q in R.items()}
    roof = np.array([rescom[int(f)][i] for i, f in enumerate(fold)])           # each comuna's residual from the first stage that did not see it
    n = d.groupby('c15').size().reindex(com).values
    def samp(val, wt):   # cluster-robust variance of a comuna mean, smoothed to sigma2/n
        q = pd.DataFrame({'c': d.c15.values, 's': d.seg.values, 'v': val, 'w': wt}); q['e'] = q.v - q.c.map((q.v * q.w).groupby(q.c).sum() / q.w.groupby(q.c).sum())
        z = (q.e * q.w).groupby([q.c, q.s]).sum(); z = z.groupby(level=0).agg(lambda a: (a ** 2).sum() * len(a) / (len(a) - 1) if len(a) > 1 else np.nan)
        s2 = (z / q.w.groupby(q.c).sum() ** 2).reindex(com).values; ok = ~np.isnan(s2); return np.average((s2 * n)[ok], weights=n[ok] ** .5) / n
    rr = np.zeros(len(d))
    for k in range(5):
        a = (d.fold == k).values; rr[a] = R[k].r.values[a]
    tgt = {'lny': (yfix['lny'], samp(d.lny.values, d.weight.values)), 'poor': (yfix['poor'], samp(d.poor_official.values, d.wp.values)), 'resid': (roof, samp(rr, d.weight.values))}
    models = {'census': ['census'], 'img13': ['img13'], 'emb512': ['emb512'], 'ben2048': ['ben2048'], 'census+img13': ['census', 'img13'],
              'census+emb512': ['census', 'emb512'], 'census+ben2048': ['census', 'ben2048']}
    rows, P = [], {'c15': com, 'fold': fold, 'n': n}
    for t, (y, s2) in tgt.items():
        w0 = 1 / s2; mu = np.average(y, weights=w0); q = (w0 * (y - mu) ** 2).sum(); tau2 = max((q - (len(y) - 1)) / (w0.sum() - (w0 ** 2).sum() / w0.sum()), 1e-8)
        w = 1 / (tau2 + s2); base = np.zeros(len(y)); pr = {}
        for m, bl in models.items():
            pr[m] = np.zeros(len(y)); g = []
            for k in range(5):
                tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
                ytr = y if t != 'resid' else np.where(fold == k, roof, rescom[k])   # training comunas: residual from the stage fit without fold k
                pr[m][te], gam = fit_predict([E5[k] if b == 'emb512' else blocks[b] for b in bl], ytr, w, tr, te, 10 + k); g.append(gam[-1]); base[te] = np.average(ytr[tr], weights=w[tr])
            pr[m + '_gam'] = g
        sse0 = (w * (y - base) ** 2); ceil = 1 - (w * s2).sum() / sse0.sum()
        bt = np.random.default_rng(0).multinomial(len(y), np.ones(len(y)) / len(y), 2000)
        for m in models:
            e = w * (y - pr[m]) ** 2; r2 = 1 - e.sum() / sse0.sum(); dif = 1 - (bt @ e) / (bt @ sse0)
            cmp_ = (bt @ (w * (y - pr['census']) ** 2)) / (bt @ sse0) - (bt @ e) / (bt @ sse0)
            rows.append(dict(target=t, model=m, R2=r2, R2_lo=np.percentile(dif, 2.5), R2_hi=np.percentile(dif, 97.5), gain_vs_census=r2 - (1 - (w * (y - pr['census']) ** 2).sum() / sse0.sum()),
                             gain_lo=np.percentile(cmp_, 2.5), gain_hi=np.percentile(cmp_, 97.5), ceiling=ceil, R2_unweighted=1 - ((y - pr[m]) ** 2).sum() / ((y - base) ** 2).sum(),
                             tau=np.sqrt(tau2), gamma=str(pr[m + '_gam']))); P[f'{t}_{m}'] = pr[m]
        P[t] = y; P[t + '_s2'] = s2
    r = pd.DataFrame(rows); r.to_csv(f'{OUT}/results.csv', index=False); pd.DataFrame(P).to_parquet(f'{OUT}/predictions.parquet')
    pd.set_option('display.width', 250); print(r.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
