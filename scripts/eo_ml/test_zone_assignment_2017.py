"""
Mock-2024 test of the household -> census-zone assignment on the 2017 census, where the true zone is known.

In 2024 we observe (i) household microdata with comuna x area but no zone and (ii) published zone aggregates. Here a
random 80% of the 2017 households play "the 2024 census": their zone labels are used ONLY to build zone aggregates
(variables that also exist in the 2024 cartography). The other 20% are scored (so a household never contributes to
the aggregates of its own zone; they are also the analogue of CASEN households).

Methods, all within comuna x area (urban zones / rural localidades):
  prior  P(z) = zone share of households
  nb1    naive Bayes, all attributes independent (tau = 1)
  nb     naive Bayes with temperatures (tau_h household/dwelling block, tau_p person block)
  logit  multinomial logit by MLE. Its score equations only involve sum_i x_i P(z|x_i) = zone totals, so it is estimable
         from comuna microdata + zone aggregates (no household zones): ridge prior beta ~ N(0, s2)
  rf     random forest trained on the 80% WITH zone labels (infeasible in 2024; benchmark)
Tuning (tau, s2, rf/nb smoothing) uses 30% of the comunas; everything reported is on the other 70%.

Attribute sets: 'full'; 'noedu' drops schooling so head_schooling can act as a pseudo-income outcome.

    python -m scripts.eo_ml.test_zone_assignment_2017 [--limit_cells 20]
Output: B_inter/eo/2017/zone_assignment_test/{features.parquet,*.csv}
"""
import argparse, os, time
import numpy as np, pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'data/A_raw/raw/INE/census_2017')
B = os.path.join(ROOT, 'data/B_inter')
OUT = os.path.join(B, 'eo/2017/zone_assignment_test')
DEV = 'cuda'
TAUS = [(1., 1.), (.7, .7), (.5, .5), (.35, .35), (.25, .25), (.7, .5), (.7, .35), (.5, .35), (.5, .25), (.35, .25), (1., .5),
        (1., .25)]
S2S = [.003, .01, .03, .1, .3, 1.]
RF_EPS = [.02, .05, .1, .2, .4]
KAPPA = 10.
# hyperparameters whose E[F|x] is stored for the pseudo-outcome regressions (checked against the tuned choice at the end)
FIX = {'nb': '0.7,0.35', 'logit': '0.03', 'rf': '0.1', 'nb1': '1.0,1.0', 'prior': ''}


def build_features():
    f = os.path.join(OUT, 'features.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    t = time.time()
    p = pd.read_csv(os.path.join(RAW, 'Microdato_Censo2017-Personas.csv'), sep=';', dtype={'P18': str}, usecols=[
        'ID_ZONA_LOC', 'NVIV', 'NHOGAR', 'P07', 'P08', 'P09', 'P12', 'P13', 'P15', 'P16', 'P17', 'P18', 'ESCOLARIDAD'])
    p = p[~p.P07.isin([17, 18, 19])]
    p['hh_id'] = (p.ID_ZONA_LOC.astype('int64') * 1_000_000 + p.NVIV) * 100 + p.NHOGAR
    d = {}
    d['p_female'] = p.P08 == 2; d['p_male'] = p.P08 == 1
    for a, b in [(0, 5), (6, 13), (14, 17), (18, 24), (25, 44), (45, 59), (60, 120)]:
        d[f'p_age_{a}'] = p.P09.between(a, b)
    d['p_indig'] = p.P16 == 1; d['p_nonindig'] = p.P16 == 2
    d['p_foreign'] = p.P12.between(3, 8); d['p_native'] = p.P12.isin([1, 2])
    ad = p.P09 >= 18
    d['p_edu_none'] = ad & (p.P15.between(1, 4) | (p.P13 == 3)); d['p_edu_pri'] = ad & p.P15.isin([5, 6])
    d['p_edu_sec'] = ad & p.P15.between(7, 10); d['p_edu_ter'] = ad & p.P15.between(11, 14)
    w = p.P09 >= 15
    d['p_emp'] = w & p.P17.isin([1, 2, 3]); d['p_unemp'] = w & (p.P17 == 4); d['p_olf'] = w & p.P17.between(5, 8)
    for c in 'ABCDEFGHIJKLMNOPQRST':
        d[f'p_ind_{c}'] = p.P18 == c
    x = pd.DataFrame(d, index=p.index).astype('float32'); x['hh_id'] = p.hh_id.values
    g = x.groupby('hh_id').sum()
    # household-level dummies
    sz = p.groupby('hh_id').size().reindex(g.index)
    g['h_solo'] = (sz == 1).astype('float32'); g['h_notsolo'] = 1 - g.h_solo
    g['h_old'] = (g.p_age_60 > 0).astype('float32'); g['h_noold'] = 1 - g.h_old
    g['h_kid'] = ((g.p_age_0 + g.p_age_6 + g.p_age_14) > 0).astype('float32'); g['h_nokid'] = 1 - g.h_kid
    hd = p[p.P07 == 1].drop_duplicates('hh_id').set_index('hh_id')
    g['h_headf'] = (hd.P08 == 2).reindex(g.index).fillna(False).astype('float32'); g['h_headm'] = 1 - g.h_headf
    g['n_people'] = sz.astype('float32')
    v = pd.read_csv(os.path.join(RAW, 'Microdato_Censo2017-Viviendas.csv'), sep=';', usecols=[
        'ID_ZONA_LOC', 'NVIV', 'P01', 'P02', 'P03A', 'P03B', 'P03C', 'P04', 'P05'])
    v = v[(v.P02 == 1) & (v.P01 <= 7)].copy()
    v['viv_id'] = v.ID_ZONA_LOC.astype('int64') * 1_000_000 + v.NVIV
    v = v.drop_duplicates('viv_id').set_index('viv_id')
    vid = g.index.values // 100
    for c, n, k in [('P01', 'type', 7), ('P03A', 'wall', 6), ('P03B', 'roof', 7), ('P03C', 'floor', 5), ('P04', 'bed', 6),
                    ('P05', 'water', 4)]:
        s = v[c].reindex(vid).values
        if c == 'P04':
            s = np.where(s < 98, np.minimum(s, 6), np.nan)
        for j in range(0 if c == 'P04' else 1, k + 1):
            g[f'd_{n}_{j}'] = (s == j).astype('float32')
    h = pd.read_parquet(os.path.join(B, 'harmonized/census_2017_hh.parquet'),
                        columns=['hh_id', 'comuna', 'urban', 'zone_id', 'head_schooling', 'n_indigenous']).set_index('hh_id')
    g = g.join(h, how='inner').reset_index()
    g.to_parquet(f, index=False)
    print(f'features: {g.shape} in {time.time() - t:.0f}s', flush=True)
    return g


# attribute blocks: (name, [columns], person-level?). Each is a categorical distribution for naive Bayes.
def blocks(cols, noedu):
    pre = lambda s: [c for c in cols if c.startswith(s)]
    b = [(n, pre(f'd_{n}_'), False) for n in ('type', 'wall', 'roof', 'floor', 'bed', 'water')]
    b += [('solo', ['h_solo', 'h_notsolo'], False), ('old', ['h_old', 'h_noold'], False),
          ('kid', ['h_kid', 'h_nokid'], False), ('headf', ['h_headf', 'h_headm'], False)]
    b += [('sex', ['p_female', 'p_male'], True), ('age', pre('p_age_'), True), ('indig', ['p_indig', 'p_nonindig'], True),
          ('foreign', ['p_foreign', 'p_native'], True), ('work', ['p_emp', 'p_unemp', 'p_olf'], True), ('ind', pre('p_ind_'), True)]
    if not noedu:
        b += [('edu', pre('p_edu_'), True)]
    return b


def nb_loglik(X, A, nz, blk):
    """X [n,k] features, A [Z,k] zone totals -> household-block and person-block log-likelihoods [n,Z]"""
    Lh = torch.zeros(X.shape[0], A.shape[0], device=DEV); Lp = torch.zeros_like(Lh)
    for _, idx, person in blk:
        a = A[:, idx]; tot = a.sum(0)
        q = (tot + 1e-3) / (tot + 1e-3).sum()                         # cell share
        th = (a + KAPPA * q) / (a.sum(1, keepdim=True) + KAPPA)       # Dirichlet shrinkage to the cell
        L = X[:, idx] @ torch.log(th).T
        if person: Lp += L
        else: Lh += L
    # household size: Poisson on n-1 with the zone mean household size
    k = X.shape[1] - 1
    m = (A[:, k] + KAPPA * A[:, k].sum() / nz.sum()) / (nz + KAPPA) - 1
    m = m.clamp(min=.05)
    Lh += X[:, k:k + 1].sub(1) @ torch.log(m)[None] - m[None]
    return Lh, Lp


def fit_logit(X, A, nz, s2):
    """penalized MLE from microdata X [n,k] (no zones) and zone totals A [Z,k] only"""
    n, k = X.shape; Z = A.shape[0]
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-4)
    keep = X.std(0) > 1e-4
    Xs = ((X - mu) / sd)[:, keep]
    As = ((A - nz[:, None] * mu) / sd)[:, keep]
    lp = torch.log(nz / nz.sum())
    b = torch.zeros(Z, Xs.shape[1], device=DEV, requires_grad=True)
    a0 = torch.zeros(Z, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([b, a0], max_iter=150, history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-6,
                            tolerance_change=1e-8)

    def clo():
        opt.zero_grad()
        # exact: N * mean NLL = sum_i logsumexp - sum_z (beta_z . A_z + (a0+lp)_z n_z)
        l = (torch.logsumexp(Xs @ b.T + a0 + lp, 1).sum() - (b * As).sum() - ((a0 + lp) * nz).sum()) / n
        l = l + (b ** 2).sum() / (2 * s2 * n) + (a0 ** 2).sum() / (2 * 10. * n)
        l.backward(); return l
    opt.step(clo)
    b, a0 = b.detach(), a0.detach()
    return lambda Xn: torch.log_softmax((((Xn - mu) / sd)[:, keep]) @ b.T + a0 + lp, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit_cells', type=int, default=0)
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--rf_trees', type=int, default=100)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    g = build_features()
    rng = np.random.default_rng(args.seed)
    g['train'] = rng.random(len(g)) < .8
    com = np.sort(g.comuna.unique()); tune = set(rng.permutation(com)[:int(.3 * len(com))])
    oof = pd.read_parquet(os.path.join(B, 'eo/2017/cnn/oof_predictions.parquet')).set_index('zone_id')
    Fc = [c for c in oof.columns if c.startswith('pred_')]
    oofs = (oof[Fc] - oof[Fc].mean()) / oof[Fc].std()
    meta = ['hh_id', 'comuna', 'urban', 'zone_id', 'head_schooling', 'n_indigenous', 'train']
    cols = [c for c in g.columns if c not in meta and c != 'n_people'] + ['n_people']

    rows = []; store = {k: [] for k in list(FIX) + ['true', 'X', 'y', 'cell', 'tune']}
    cells = [k for k, v in g.groupby(['comuna', 'urban']).zone_id.nunique().items() if v > 1]
    if args.limit_cells:
        cells = [cells[i] for i in rng.permutation(len(cells))[:args.limit_cells]]
    gi = g.groupby(['comuna', 'urban']).indices
    print(f'{len(g)} households, {len(cells)} cells with >1 zone, tune comunas {len(tune)}', flush=True)
    t0 = time.time()
    for ic, cell in enumerate(cells):
        s = g.iloc[gi[cell]]
        tr, te = s[s.train], s[~s.train]
        zs = np.sort(tr.zone_id.unique())
        zmap = {z: i for i, z in enumerate(zs)}
        te = te[te.zone_id.isin(zmap)]
        if len(zs) < 2 or len(te) < 5: continue
        ytr = tr.zone_id.map(zmap).values; yte = te.zone_id.map(zmap).values
        Fz = oofs.reindex(zs).values; okF = ~np.isnan(Fz).any(1)
        Fz0 = np.where(np.isnan(Fz), 0, Fz)
        ist = cell[0] in tune
        for aset in ('full', 'noedu'):
            c = [q for q in cols if not (aset == 'noedu' and q.startswith('p_edu_'))]
            pos = {q: i for i, q in enumerate(c)}
            blk = [(n, [pos[q] for q in l], pp) for n, l, pp in blocks(c, aset == 'noedu')]
            Xtr = torch.tensor(tr[c].values, device=DEV); Xte = torch.tensor(te[c].values, device=DEV)
            yt = torch.tensor(ytr, device=DEV); ye = torch.tensor(yte, device=DEV)
            nz = torch.bincount(yt, minlength=len(zs)).float()
            A = torch.zeros(len(zs), len(c), device=DEV).index_add_(0, yt, Xtr)      # the "published" aggregates
            lp = torch.log(nz / nz.sum())
            P = {('prior', ''): lp.expand(len(te), -1)}
            Lh, Lp = nb_loglik(Xte, A, nz, blk)
            for th, tp in TAUS:
                P[('nb', f'{th},{tp}')] = torch.log_softmax(lp + th * Lh + tp * Lp, 1)
            for s2 in S2S:
                P[('logit', str(s2))] = fit_logit(Xtr, A, nz, s2)(Xte)
            if True:
                rf = RandomForestClassifier(args.rf_trees, min_samples_leaf=5, n_jobs=24, random_state=0)
                rf.fit(tr[c].values, ytr)
                pr = torch.tensor(rf.predict_proba(te[c].values), device=DEV, dtype=torch.float32)
                for e in RF_EPS:
                    P[('rf', str(e))] = torch.log((1 - e) * pr + e * lp.exp()[None])
                del rf
            F = torch.tensor(Fz0, device=DEV, dtype=torch.float32)
            okh = torch.tensor(okF, device=DEV)[ye]
            F_true = F[ye]
            ind = torch.tensor((te.n_indigenous.values > 0), device=DEV)
            for (m, hp), logp in P.items():
                pp = logp.exp(); ll = logp.gather(1, ye[:, None])[:, 0].clamp(min=np.log(1e-9))
                EF = pp @ F
                ent = -(pp * logp.clamp(min=-30)).sum(1)
                fb = (P[('prior', '')].exp() @ F)
                ii = ind & okh
                e2 = ((F_true - EF) ** 2)[okh].sum(0); b2 = ((F_true - fb) ** 2)[okh].sum(0)
                dv, dt = (EF - fb)[okh], (F_true - fb)[okh]
                rows.append(dict(comuna=cell[0], urban=cell[1], tune=ist, aset=aset, method=m, hp=hp, n=len(te), Z=len(zs),
                                 ll=ll.sum().item(), top1=(logp.argmax(1) == ye).sum().item(),
                                 ptrue=ll.exp().sum().item(), ent=ent.sum().item(), nF=int(okh.sum()),
                                 sse=e2.mean().item(), sse0=b2.mean().item(),
                                 sxy=(dv * dt).sum().item(), sxx=(dv ** 2).sum().item(),
                                 sse_sch=e2[0].item(), sse0_sch=b2[0].item(),
                                 n_ind=int(ind.sum()), ll_ind=ll[ind].sum().item(),
                                 sse_ind=((F_true - EF) ** 2)[ii].sum(0).mean().item(),
                                 sse0_ind=((F_true - fb) ** 2)[ii].sum(0).mean().item()))
                if aset == 'noedu':
                    for lab, v in FIX.items():
                        if v == hp and m == lab.replace('nb1', 'nb'):
                            store[lab].append(EF[okh].cpu().numpy())
            if aset == 'noedu':
                store['true'].append(F_true[okh].cpu().numpy()); k = okh.cpu().numpy()
                store['X'].append(te[c].values[k]); store['y'].append(te.head_schooling.values[k])
                store['cell'].append(np.full(k.sum(), ic)); store['tune'].append(np.full(k.sum(), ist))
        if ic % 25 == 0:
            print(f'{ic}/{len(cells)} cells, {time.time() - t0:.0f}s', flush=True)
    r = pd.DataFrame(rows); r.to_parquet(os.path.join(OUT, 'cell_results.parquet'), index=False)

    # choose hyperparameters on tune comunas (held-out log-likelihood), report on the rest
    T = r[r.tune].groupby(['aset', 'method', 'hp'])[['ll', 'n']].sum(); T['mll'] = T.ll / T.n
    best = T.reset_index().sort_values('mll').groupby(['aset', 'method']).tail(1)[['aset', 'method', 'hp']]
    print('chosen on tune comunas:\n', best.to_string(index=False))
    T.reset_index().to_csv(os.path.join(OUT, 'tuning.csv'), index=False)
    best['label'] = best.method
    extra = pd.DataFrame([dict(aset=a, method='nb', hp='1.0,1.0', label='nb1') for a in ('full', 'noedu')])
    E = r[~r.tune].merge(pd.concat([best, extra]), on=['aset', 'method', 'hp'])

    def summ(d):
        s = d[['n', 'll', 'top1', 'ptrue', 'ent', 'nF', 'sse', 'sse0', 'sxy', 'sxx', 'sse_sch', 'sse0_sch',
               'n_ind', 'll_ind', 'sse_ind', 'sse0_ind']].sum()
        return pd.Series(dict(n=s.n, mll=s.ll / s.n, perplexity=np.exp(-s.ll / s.n), top1=s.top1 / s.n, p_true=s.ptrue / s.n,
                              entropy=s.ent / s.n, R2_F=1 - s.sse / s.sse0, R2_F_schooling=1 - s.sse_sch / s.sse0_sch,
                              slope=s.sxy / s.sxx if s.sxx > 0 else np.nan, mll_indig=s.ll_ind / s.n_ind,
                              R2_F_indig=1 - s.sse_ind / s.sse0_ind))
    for nm, by in [('summary', []), ('by_area', ['urban'])]:
        o = E.groupby(['aset'] + by + ['label']).apply(summ, include_groups=False)
        o.to_csv(os.path.join(OUT, f'{nm}.csv')); print(nm); print(o.round(4).to_string())
    best.to_csv(os.path.join(OUT, 'chosen.csv'), index=False)

    # bootstrap over evaluation comunas: differences with naive Bayes
    S = E[E.aset == 'full'].groupby(['label', 'comuna'])[['n', 'll', 'sse', 'sse0']].sum()
    lab = ['prior', 'nb1', 'nb', 'logit', 'rf']; cs = np.sort(E.comuna.unique())
    W = {l: S.loc[l].reindex(cs).values for l in lab}; br = np.random.default_rng(0); D = []
    for _ in range(1000):
        i = br.integers(0, len(cs), len(cs)); q = {l: W[l][i].sum(0) for l in lab}
        D.append({l: (q[l][1] / q[l][0] - q['nb'][1] / q['nb'][0], (1 - q[l][2] / q[l][3]) - (1 - q['nb'][2] / q['nb'][3])) for l in lab})
    bo = pd.DataFrame([dict(label=l, d_mll=np.mean([d[l][0] for d in D]), mll_lo=np.percentile([d[l][0] for d in D], 2.5),
                            mll_hi=np.percentile([d[l][0] for d in D], 97.5), d_R2F=np.mean([d[l][1] for d in D]),
                            R2F_lo=np.percentile([d[l][1] for d in D], 2.5), R2F_hi=np.percentile([d[l][1] for d in D], 97.5)) for l in lab])
    bo.to_csv(os.path.join(OUT, 'bootstrap_vs_nb.csv'), index=False); print('difference with nb (full), comuna bootstrap'); print(bo.round(4).to_string(index=False))

    # pseudo-outcome: head schooling ~ x (no schooling) + zone features, within comuna x area; fit on half, R2 on the other
    st = {k: np.concatenate(v) for k, v in store.items()}
    ok = ~np.isnan(st['y']) & ~st['tune']; cell_id = pd.Series(st['cell'][ok])
    dm = lambda a: a - pd.DataFrame(a).groupby(cell_id.values).transform('mean').values
    y = dm(st['y'][ok][:, None].astype(float))[:, 0]; X = dm(st['X'][ok].astype(float))
    half = np.random.default_rng(1).random(len(y)) < .5
    def r2(Z):
        Z = Z[:, Z.std(0) > 1e-8]; Z = Z / Z.std(0)
        b = np.linalg.lstsq(Z[half].T @ Z[half] + 1e-6 * half.sum() * np.eye(Z.shape[1]), Z[half].T @ y[half], rcond=None)[0]
        return 1 - ((y[~half] - Z[~half] @ b) ** 2).sum() / (y[~half] ** 2).sum()
    res = [('x only', r2(X))] + [(f'x + {l}', r2(np.hstack([X, dm(st[l][ok].astype(float))]))) for l in ('nb1', 'nb', 'logit', 'rf', 'true')]
    res = pd.DataFrame(res, columns=['model', 'R2_within']); res['gain'] = res.R2_within - res.R2_within[0]
    res['share_of_true_gain'] = res.gain / res.gain.iloc[-1]; res['n'] = len(y)
    res.to_csv(os.path.join(OUT, 'pseudo_outcome.csv'), index=False); print(res.round(5).to_string(index=False)); print('FIX used:', FIX)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
