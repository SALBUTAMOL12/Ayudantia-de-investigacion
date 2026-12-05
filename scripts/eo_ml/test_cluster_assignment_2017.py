"""
How much does knowing that K households share a zone (CASEN segmento / cod_upm) sharpen P(z|x)? 2017 census, logit fit on
zone totals from 80% of households; the held-out 20% are grouped at random into K households of the same zone. Combined
log posterior = log pi_z + t * sum_k [log P(z|x_k) - log pi_z], t tuned on the 30% tune comunas. Optimistic for CASEN:
real clusters are one block/section, more alike than random households of a zone, and survey answers differ from census.
"""
import numpy as np, pandas as pd, torch
from scripts.eo_ml.test_zone_assignment_2017 import build_features, fit_logit, B, OUT, DEV
g = build_features(); rng = np.random.default_rng(7); g['train'] = rng.random(len(g)) < .8
com = np.sort(g.comuna.unique()); tune = set(rng.permutation(com)[:int(.3 * len(com))])
oof = pd.read_parquet(f'{B}/eo/2017/cnn/oof_predictions.parquet').set_index('zone_id'); Fc = [c for c in oof if c.startswith('pred_')]
oof = (oof[Fc] - oof[Fc].mean()) / oof[Fc].std()
meta = ['hh_id', 'comuna', 'urban', 'zone_id', 'head_schooling', 'n_indigenous', 'train']
c = [q for q in g.columns if q not in meta and q != 'n_people'] + ['n_people']; r2 = np.random.default_rng(5); R = []
for cell, ix in g.groupby(['comuna', 'urban']).indices.items():
    s = g.iloc[ix]; tr, te = s[s.train], s[~s.train]; zs = np.sort(tr.zone_id.unique()); zm = {z: i for i, z in enumerate(zs)}
    te = te[te.zone_id.isin(zm)]
    if len(zs) < 2 or len(te) < 5: continue
    yt = torch.tensor(tr.zone_id.map(zm).values, device=DEV); ye = te.zone_id.map(zm).values
    Xtr, Xte = (torch.tensor(d[c].values, device=DEV) for d in (tr, te)); nz = torch.bincount(yt, minlength=len(zs)).float()
    A = torch.zeros(len(zs), len(c), device=DEV).index_add_(0, yt, Xtr); lp = torch.log(nz / nz.sum())
    D = fit_logit(Xtr, A, nz, .03)(Xte) - lp; F = torch.tensor(np.nan_to_num(oof.reindex(zs).values), device=DEV, dtype=torch.float32)
    prm = r2.permutation(len(te)); o = prm[np.argsort(ye[prm], kind='stable')]; yo = ye[o]
    first = np.r_[True, yo[1:] != yo[:-1]]; rank = np.arange(len(yo)) - np.maximum.accumulate(np.where(first, np.arange(len(yo)), 0))
    for K in (1, 5, 10, 15):
        gid = pd.factorize(yo.astype(np.int64) * 100000 + rank // K)[0]; n = np.bincount(gid); full = n == K
        S = torch.zeros(len(n), len(zs), device=DEV).index_add_(0, torch.tensor(gid, device=DEV), D[torch.tensor(o, device=DEV)])
        yg = np.zeros(len(n), int); yg[gid] = yo; m = torch.tensor(full, device=DEV); S = S[m]; y = torch.tensor(yg[full], device=DEV)
        if len(y) == 0: continue
        for t in (.3, .5, .7, .85, 1.):
            L = torch.log_softmax(lp + t * S, 1); EF = L.exp() @ F; f0 = lp.exp() @ F
            R.append((cell[0], cell[1], cell[0] in tune, K, t, len(y), L.gather(1, y[:, None]).clamp(min=-20).sum().item(),
                      lp[y].sum().item(), (L.argmax(1) == y).sum().item(), ((F[y] - EF) ** 2).sum().item(), ((F[y] - f0) ** 2).sum().item()))
R = pd.DataFrame(R, columns='com urban tune K t n ll ll0 top1 sse sse0'.split())
T = R[R.tune].groupby(['K', 't'])[['ll', 'n']].sum(); T['m'] = T.ll / T.n; b = T.reset_index().sort_values('m').groupby('K').tail(1)[['K', 't']]
E = R[~R.tune].merge(b, on=['K', 't'])
for by in (['K', 't'], ['urban', 'K', 't']):
    q = E.groupby(by)[['n', 'll', 'll0', 'top1', 'sse', 'sse0']].sum()
    q = pd.DataFrame(dict(clusters=q.n, prior_perplexity=np.exp(-q.ll0 / q.n), perplexity=np.exp(-q.ll / q.n), top1=q.top1 / q.n, R2_F=1 - q.sse / q.sse0)); print(q.round(3).to_string())
    q.to_csv(f"{OUT}/cluster_{'_'.join(by)}.csv")
