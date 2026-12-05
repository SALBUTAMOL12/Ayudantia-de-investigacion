"""
Fine-tune BigEarthNet v2 ResNet-50 (Sentinel-2, 10 bands) on census zone means (generalizes the RA's
`pilot_2017_notebooks/modelo_1_CNN.ipynb`).

Design (2017, v2 boxes: one 2.56 km UTM box per zone, 10 m, uint8 = reflectance*255):
  - Targets: household means per census zone of harmonized census variables (TARGETS), standardized.
  - Input: bands B02..B12 (same order as BigEarthNet 10m_20m), rescaled to reflectance*10000 and normalized with the
    BigEarthNet v2 band means/stds.
  - Backbone layer3+layer4 trainable, MLP head 2048 -> 1024 -> 512 -> K (as the pilot), MSE weighted by n/(n+20)
    (zone means of a handful of households are noisy). Flips/rot90 augmentation, AdamW, warm-up + cosine, AMP.
  - Cross-fitting: comunas split into 5 folds; each fold model is trained on the other 4 (10% of their comunas held
    out for early stopping) and predicts its own fold. Out-of-fold predictions are the zone image features for the
    first stage (aligned across folds, unlike the 512-d embeddings). A final model on all comunas gives the 512-d
    embeddings and the model to apply to 2024.

Outputs (B_inter/eo/{year}/cnn/):
    stack.npy / stack_index.csv     uint8 image cache [N,10,256,256]
    fold{k}.pt, full.pt             weights
    oof_predictions.parquet         zone_id, fold, pred_* (original scale), target_*, n_hh
    embeddings_full.parquet         zone_id, e0..e511 (full model)
    metrics.csv                     out-of-fold R2 per target (unweighted and household-weighted)
    train_log.csv                   epoch-level losses

    python -m scripts.eo_ml.train_zone_cnn --year 2017                 # cache + 5 folds + full
    python -m scripts.eo_ml.train_zone_cnn --year 2017 --folds 0 --epochs 2   # smoke test
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BEN_MEAN = np.array([438., 614., 588., 943., 1770., 2050., 2193., 2236., 1568., 998.], dtype=np.float32)
BEN_STD = np.array([607., 603., 685., 738., 1100., 1276., 1369., 1357., 1070., 814.], dtype=np.float32)
TARGETS = ['head_schooling', 'mean_schooling_adults', 'head_employed', 'frac_employed_adults', 'head_female',
           'n_people', 'mean_age', 'dep_ratio', 'crowding', 'wall_solid', 'floor_good', 'water_public', 'urban']
SHRINK = 20.0


def edir(year):
    return os.path.join(ROOT, 'data', 'B_inter', 'eo', str(year))


def zone_targets(year):
    h = pd.read_parquet(os.path.join(ROOT, 'data', 'B_inter', 'harmonized', f'census_{year}_hh.parquet'),
                        columns=[t for t in TARGETS if t != 'crowding'] + ['n_bedrooms', 'zone_id', 'comuna'])
    h['crowding'] = h['n_people'] / h['n_bedrooms'].clip(lower=1)
    g = h.groupby('zone_id')
    z = g[TARGETS].mean()
    z['n_hh'] = g.size()
    z['comuna'] = g['comuna'].first()
    return z.reset_index()


def build_cache(year):
    d = os.path.join(edir(year), 'cnn'); os.makedirs(d, exist_ok=True)
    f, fi = os.path.join(d, 'stack.npy'), os.path.join(d, 'stack_index.csv')
    if os.path.exists(f) and os.path.exists(fi):
        return np.load(f, mmap_mode='r'), pd.read_csv(fi)
    import rasterio
    im = pd.read_csv(os.path.join(edir(year), 'zone_images_v2.csv'))
    assert not im.zone_id.duplicated().any(), 'several boxes per zone: add weighted pooling'
    im = im.sort_values('zone_id').reset_index(drop=True)
    arr = np.lib.format.open_memmap(f + '.tmp', mode='w+', dtype=np.uint8, shape=(len(im), 10, 256, 256))

    def load(i):
        with rasterio.open(os.path.join(edir(year), im.path[i])) as r:
            a = r.read()
        assert a.shape == (10, 256, 256), (im.path[i], a.shape)
        arr[i] = a
    t = time.time()
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(load, range(len(im))))
    arr.flush(); del arr
    os.replace(f + '.tmp', f)
    im[['zone_id', 'path', 'w_hh', 'empty_share']].to_csv(fi, index=False)
    print(f'cache: {len(im)} images in {time.time() - t:.0f}s')
    return np.load(f, mmap_mode='r'), im


class ZoneCNN(nn.Module):
    def __init__(self, k, hidden=1024, p_drop=0.3):
        super().__init__()
        from reben_publication.BigEarthNetv2_0_ImageClassifier import BigEarthNetv2_0_ImageClassifier
        bb = BigEarthNetv2_0_ImageClassifier.from_pretrained('BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0')
        enc = bb.model.vision_encoder
        enc.fc = nn.Identity()
        self.enc = enc
        for n, p in self.enc.named_parameters():
            p.requires_grad = ('layer3' in n) or ('layer4' in n)
        self.head = nn.Sequential(nn.Linear(2048, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(p_drop),
                                  nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.ReLU())
        self.drop = nn.Dropout(p_drop)
        self.out = nn.Linear(hidden // 2, k)

    def forward(self, x, embed=False):
        e = self.head(self.enc(x))
        return e if embed else self.out(self.drop(e))


def to_input(xb, mean, std):
    x = xb.cuda(non_blocking=True).float() * (10000. / 255.)
    return (x - mean) / std


def augment(x):
    # per-sample flips and rot90 (dihedral group), on GPU
    b = x.shape[0]
    f1 = torch.rand(b, device=x.device) < .5
    x = torch.where(f1[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (b,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, (2, 3))
    return out


def batches(idx, bs, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        yield np.sort(idx[i:i + bs])


def predict(model, stack, idx, mean, std, bs=64, embed=False):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for b in batches(idx, bs, False, None):
            x = to_input(torch.from_numpy(np.ascontiguousarray(stack[b])), mean, std)
            out.append(model(x, embed=embed).float().cpu().numpy())
    return np.concatenate(out)


def wr2(y, p, w):
    """per-column (weighted) R2"""
    w = w[:, None] / w.sum()
    mu = (w * y).sum(0)
    return 1 - (w * (y - p) ** 2).sum(0) / (w * (y - mu) ** 2).sum(0)


def train(stack, Y, W, tr, va, args, tag, log):
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    mean = torch.tensor(BEN_MEAN, device='cuda')[None, :, None, None]
    std = torch.tensor(BEN_STD, device='cuda')[None, :, None, None]
    model = ZoneCNN(Y.shape[1]).cuda()
    bb = [p for p in model.enc.parameters() if p.requires_grad]
    hd = list(model.head.parameters()) + list(model.out.parameters())
    opt = torch.optim.AdamW([{'params': bb, 'lr': args.lr_bb}, {'params': hd, 'lr': args.lr_head}],
                            weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_bb, args.lr_head], total_steps=steps,
                                                pct_start=min(.3, 2 / args.epochs) if args.epochs > 2 else .3)
    scaler = torch.amp.GradScaler()
    Yt, Wt = torch.tensor(Y, dtype=torch.float32), torch.tensor(W, dtype=torch.float32)
    best, best_state, bad = np.inf, None, 0
    for ep in range(args.epochs):
        model.train(); t = time.time(); run = 0.
        # keep BatchNorm statistics of the frozen part fixed
        for n, m in model.enc.named_modules():
            if isinstance(m, nn.BatchNorm2d) and not ('layer3' in n or 'layer4' in n):
                m.eval()
        for b in batches(tr, args.bs, True, rng):
            x = augment(to_input(torch.from_numpy(np.ascontiguousarray(stack[b])), mean, std))
            y, w = Yt[b].cuda(), Wt[b].cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                p = model(x)
            loss = ((p.float() - y) ** 2).mean(1).mul(w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(b)
        pv = predict(model, stack, va, mean, std)
        vl = float(((pv - Y[va]) ** 2).mean(1) @ W[va] / W[va].sum())
        r2 = wr2(Y[va], pv, W[va])
        log.append({'model': tag, 'epoch': ep + 1, 'train_loss': run / len(tr), 'val_loss': vl,
                    'val_r2_mean': float(r2.mean()), 'sec': time.time() - t})
        print(f'[{tag}] ep {ep + 1:2d} train {run / len(tr):.4f} val {vl:.4f} R2 {r2.mean():.3f} '
              f'({time.time() - t:.0f}s)', flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2017)
    ap.add_argument('--folds', default='all', help="'all', or comma list of folds to run (e.g. 0)")
    ap.add_argument('--n_folds', type=int, default=5)
    ap.add_argument('--no_full', action='store_true')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr_bb', type=float, default=1e-4)
    ap.add_argument('--lr_head', type=float, default=5e-4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    d = os.path.join(edir(args.year), 'cnn'); os.makedirs(d, exist_ok=True)

    stack, im = build_cache(args.year)
    stack = np.ascontiguousarray(stack)  # into RAM (~10 GB)
    z = zone_targets(args.year)
    im = im.merge(z, on='zone_id', how='left')
    lab = im['n_hh'].notna() & im[TARGETS].notna().all(1)
    ymu, ysd = im.loc[lab, TARGETS].mean().values, im.loc[lab, TARGETS].std().values
    Y = ((im[TARGETS].values - ymu) / ysd).astype(np.float32)
    Y[~lab.values] = 0
    W = np.where(lab, im['n_hh'].fillna(0) / (im['n_hh'].fillna(0) + SHRINK), 0).astype(np.float32)
    print(f'{len(im)} images, {lab.sum()} with census targets')

    # comuna folds (comuna of the zone from the census; zones without households get the zone-point comuna)
    zp = pd.read_parquet(os.path.join(edir(args.year), 'zone_points.parquet'), columns=['zone_id', 'comuna'])
    im['comuna'] = im['comuna'].fillna(im.zone_id.map(zp.set_index('zone_id').comuna))
    com = np.sort(im.comuna.dropna().unique())
    perm = np.random.default_rng(12345).permutation(com)
    cfold = {c: i % args.n_folds for i, c in enumerate(perm)}
    im['fold'] = im.comuna.map(cfold).fillna(0).astype(int)
    rng = np.random.default_rng(1)
    json.dump({'targets': TARGETS, 'mean': ymu.tolist(), 'sd': ysd.tolist(), 'shrink': SHRINK, 'args': vars(args)},
              open(os.path.join(d, 'config.json'), 'w'), indent=1)

    log = []
    folds = range(args.n_folds) if args.folds == 'all' else [int(f) for f in args.folds.split(',')]
    oof_f = os.path.join(d, 'oof_predictions.parquet')
    oof = pd.read_parquet(oof_f) if os.path.exists(oof_f) else pd.DataFrame()
    for k in folds:
        trc = [c for c in com if cfold[c] != k]
        vac = set(rng.choice(trc, size=max(1, len(trc) // 10), replace=False))
        tr = np.where(lab & (im.fold != k) & ~im.comuna.isin(vac))[0]
        va = np.where(lab & im.comuna.isin(vac))[0]
        te = np.where(im.fold == k)[0]
        print(f'fold {k}: train {len(tr)}, early-stop {len(va)}, predict {len(te)}', flush=True)
        model, mean, std = train(stack, Y, W, tr, va, args, f'fold{k}', log)
        torch.save(model.state_dict(), os.path.join(d, f'fold{k}.pt'))
        p = predict(model, stack, te, mean, std) * ysd + ymu
        o = pd.DataFrame(p, columns=[f'pred_{t}' for t in TARGETS])
        o.insert(0, 'zone_id', im.zone_id.values[te]); o.insert(1, 'fold', k)
        oof = pd.concat([oof[oof.fold != k] if len(oof) else oof, o], ignore_index=True)
        oof.to_parquet(oof_f, index=False)
        pd.DataFrame(log).to_csv(os.path.join(d, 'train_log.csv'), index=False)
        del model; torch.cuda.empty_cache()

    # out-of-fold metrics
    m = oof.merge(im[['zone_id', 'n_hh'] + TARGETS], on='zone_id').dropna(subset=['n_hh'] + TARGETS)
    yt, yp = m[TARGETS].values, m[[f'pred_{t}' for t in TARGETS]].values
    met = pd.DataFrame({'target': TARGETS, 'r2_zone': wr2(yt, yp, np.ones(len(m))),
                        'r2_hh_weighted': wr2(yt, yp, m.n_hh.values.astype(float)),
                        'n_zones': len(m), 'folds': len(m.fold.unique())})
    met.to_csv(os.path.join(d, 'metrics.csv'), index=False)
    print(met.round(3).to_string(index=False))

    if not args.no_full and args.folds == 'all':
        trc = list(com)
        vac = set(rng.choice(trc, size=len(trc) // 10, replace=False))
        tr = np.where(lab & ~im.comuna.isin(vac))[0]
        va = np.where(lab & im.comuna.isin(vac))[0]
        model, mean, std = train(stack, Y, W, tr, va, args, 'full', log)
        torch.save(model.state_dict(), os.path.join(d, 'full.pt'))
        e = predict(model, stack, np.arange(len(im)), mean, std, embed=True)
        e = pd.DataFrame(e, columns=[f'e{i}' for i in range(e.shape[1])])
        e.insert(0, 'zone_id', im.zone_id.values)
        e.to_parquet(os.path.join(d, 'embeddings_full.parquet'), index=False)
        pd.DataFrame(log).to_csv(os.path.join(d, 'train_log.csv'), index=False)
    print('done')


if __name__ == '__main__':
    main()
