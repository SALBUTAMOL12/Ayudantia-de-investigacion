"""
Cut one SIZE x SIZE image per box (several per zone) from the v2 batch mosaics exported by gee/s2_export.py.
The mosaics are in the batch's UTM CRS on a 10 m grid anchored at 0 and the box centres are on that grid,
so each box is read exactly, without resampling.

    rclone copy gdrive-personal:eii_s2_2017_v2 data/B_inter/eo/2017/s2_batches_v2      # fetch from Drive
    python -m scripts.eo_ml.cut_zone_images --year 2017

Output: data/B_inter/eo/{year}/zones_v2/{zone_id}_{box}.tif (10-band uint8, deflate) and
        data/B_inter/eo/{year}/zone_images_v2.csv (zone_id, box, batch, path, w_hh, empty_share).
        Pool CNN features within a zone with weights w_hh. Batches not yet downloaded are skipped;
        rerunning only cuts what is missing.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('PROJ_DATA', str(Path(sys.prefix) / 'share' / 'proj'))

import pandas as pd
import rasterio as rio
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[2]
EO = ROOT / 'data' / 'B_inter' / 'eo'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2017)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--scale', type=float, default=10)
    a = ap.parse_args()
    d = EO / str(a.year)
    out = d / 'zones_v2'
    out.mkdir(exist_ok=True)
    bx = pd.read_parquet(d / 'zone_boxes.parquet')
    h = a.size * a.scale / 2
    rows, missing = [], []
    for b, g in bx.groupby('batch'):
        src = d / 's2_batches_v2' / f'S2_{a.year}_V2_B{b:04d}.tif'
        if not src.exists():
            missing.append(b)
            continue
        with rio.open(src) as r:
            assert str(r.crs) == g.crs.iloc[0], (b, r.crs, g.crs.iloc[0])
            for z in g.itertuples():
                dst = out / f'{z.zone_id}_{z.box}.tif'
                win = from_bounds(z.x - h, z.y - h, z.x + h, z.y + h, r.transform).round_offsets().round_lengths()
                arr = r.read(window=win, boundless=True, fill_value=0)
                assert arr.shape[1:] == (a.size, a.size), (b, z.zone_id, arr.shape)
                if not dst.exists():
                    prof = dict(driver='GTiff', height=a.size, width=a.size, count=r.count, dtype='uint8',
                                crs=r.crs, transform=r.window_transform(win), compress='deflate')
                    with rio.open(dst, 'w', **prof) as w:
                        w.write(arr)
                        w.descriptions = r.descriptions
                rows.append(dict(zone_id=z.zone_id, box=z.box, batch=b, path=str(dst.relative_to(d)),
                                 w_hh=z.w_hh, empty_share=float((arr.sum(0) == 0).mean())))
    res = pd.DataFrame(rows)
    res.to_csv(d / 'zone_images_v2.csv', index=False)
    print(f'boxes cut: {len(res):,} of {len(bx):,} ({res.zone_id.nunique() if len(res) else 0:,} zones); '
          f'batches missing: {len(missing)}')
    if len(res):
        print(f'empty share: mean {res.empty_share.mean():.4f}; boxes with >5% empty: {(res.empty_share > .05).sum()}')


if __name__ == '__main__':
    main()
