"""
Image boxes per census zone, placed to cover the most households (2017).

For each zone (ID_ZONA_LOC) we build a household mass on a 40 m grid in the zone's UTM zone:
  - urban: each manzana's households (CANTIDAD_H) at its centroid;
  - rural: each entidad's households spread over the entidad polygon in proportion to Open Buildings density of
    the census year (gee/buildings_export.py); entidades with no detected buildings put their households at
    a point inside the polygon.
The box (SIZE*10 m square, centre snapped to the 10 m grid) goes where it covers the most households: filter the
mass with a square kernel of the box's size (the filtered value at a cell = households a box centred there would
cover) and take the argmax. Ties (plateaus, e.g. inside a large town) are broken by a Gaussian of the mass
(sigma, default 400 m), i.e. towards the densest core. Decision 2026-11-17: ONE box per zone (MAX_BOXES=1).
With MAX_BOXES > 1 the same rule runs greedily on the uncovered mass, with centres whose box overlaps an existing
box by more than MAX_OVERLAP excluded; it stops at COVER of the zone's households, after MAX_BOXES, or when the
next box would add less than MIN_GAIN of the zone.
Each box's weight w_hh = households covered by it, plus uncovered households assigned to their nearest box, so
the weights add up to the zone total (used to pool CNN features: sum w f / sum w; with one box, w = zone total).

    python -m scripts.eo_ml.zone_boxes --year 2017 [--max_boxes 1] [--batches 258 289]   # --batches: test, no file

Inputs:  B_inter/eo/{year}/zone_points.parquet, zone_batches.csv, buildings/BLDG_{year}_B####.tif
Output:  B_inter/eo/{year}/zone_boxes.parquet: zone_id, box, batch, crs, x, y, lon, lat, w_hh, covered_hh,
         zone_hh, area, bldg (False when the rural zone had no building raster or no buildings).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('PROJ_DATA', str(Path(sys.prefix) / 'share' / 'proj'))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'A_raw' / 'raw' / 'INE' / 'census_2017'
EO = ROOT / 'data' / 'B_inter' / 'eo'
KEY = ['comuna', 'dc', 'area', 'zc_loc']
GRID = 40.0        # metres, mass grid
SIZE, SCALE = 256, 10


def batch_crs(lon):
    return f'EPSG:{32700 + int((lon + 180) // 6) + 1}'


def num(s):
    return pd.to_numeric(s, errors='coerce').fillna(0)


def _zones(year):
    d = EO / str(year)
    zp = pd.read_parquet(d / 'zone_points.parquet')
    zb = pd.read_csv(d / 'zone_batches.csv')[['zone_id', 'batch']]
    z = zp.merge(zb, on='zone_id')
    crs = z.groupby('batch').lon.mean().map(batch_crs).rename('crs')
    return z.merge(crs, left_on='batch', right_index=True)


def rural_entidades(year=2017):
    e = gpd.read_file(RAW / 'Microdatos_Entidad.shp', columns=['COD_COMUNA', 'DISTRITO', 'AREA', 'CODIGO_LOC', 'CANTIDAD_H'])
    e = gpd.GeoDataFrame(dict(comuna=num(e.COD_COMUNA).astype(int), dc=num(e.DISTRITO).astype(int),
                              area=num(e.AREA).astype(int), zc_loc=num(e.CODIGO_LOC).astype(int),
                              hh=num(e.CANTIDAD_H)), geometry=e.geometry).to_crs(4326)
    e = e[e.hh > 0].merge(_zones(year)[KEY + ['zone_id', 'batch', 'crs']], on=KEY)
    return e.reset_index(drop=True)


def urban_manzanas(year=2017):
    m = gpd.read_file(RAW / 'Microdatos_Manzana.shp', columns=['CUT', 'CODIGO_DIS', 'ZONA_CENSA', 'CANTIDAD_H'])
    m = gpd.GeoDataFrame(dict(comuna=num(m.CUT).astype(int), dc=num(m.CODIGO_DIS).astype(int), area=1,
                              zc_loc=num(m.ZONA_CENSA).astype(int), hh=num(m.CANTIDAD_H)),
                         geometry=m.geometry.representative_point()).to_crs(4326)
    return m[m.hh > 0].merge(_zones(year)[KEY + ['zone_id', 'batch', 'crs']], on=KEY).reset_index(drop=True)


# ----------------------------------------------------------------------------- household mass

def mass_points(year):
    """DataFrame zone_id, x, y (zone CRS), m (households), bldg flag."""
    out = []
    m = urban_manzanas(year)
    for crs, g in m.groupby('crs'):
        p = g.geometry.to_crs(crs)
        out.append(pd.DataFrame(dict(zone_id=g.zone_id.values, x=p.x.values, y=p.y.values, m=g.hh.values, bldg=True)))
    e = rural_entidades(year)
    bdir = EO / str(year) / 'buildings'
    for (b, crs), g in e.groupby(['batch', 'crs']):
        g = g.to_crs(crs)
        f = bdir / f'BLDG_{year}_B{b:04d}.tif'
        r = rio.open(f) if f.exists() else None
        for row in g.itertuples():
            pts = None
            if r is not None and str(r.crs) == crs:
                win = from_bounds(*row.geometry.bounds, transform=r.transform).round_offsets().round_lengths()
                if win.width > 0 and win.height > 0:
                    a = r.read(1, window=win, boundless=True, fill_value=0).astype(float)
                    tr = r.window_transform(win)
                    inside = ~geometry_mask([row.geometry], a.shape, tr, all_touched=True)
                    a = np.where(inside & np.isfinite(a), a, 0)
                    if a.sum() > 0:
                        ii, jj = np.nonzero(a)
                        xs, ys = rio.transform.xy(tr, ii, jj)
                        pts = pd.DataFrame(dict(zone_id=row.zone_id, x=xs, y=ys, m=row.hh * a[ii, jj] / a.sum(), bldg=True))
            if pts is None:
                q = row.geometry.representative_point()
                pts = pd.DataFrame(dict(zone_id=[row.zone_id], x=[q.x], y=[q.y], m=[row.hh], bldg=[False]))
            out.append(pts)
        if r is not None:
            r.close()
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- greedy cover

def cover_zone(x, y, m, sigma, cover, max_boxes, min_gain, max_overlap):
    half = SIZE * SCALE / 2
    k = int(round(2 * half / GRID))          # square kernel = the box, in grid cells (64 x 40 m = 2,560 m)
    total = m.sum()
    pad = max(half, 3 * sigma) + 2 * GRID
    x0, y1 = x.min() - pad, y.max() + pad
    nx = int(np.ceil((x.max() + pad - x0) / GRID)) + 1
    ny = int(np.ceil((y1 - (y.min() - pad)) / GRID)) + 1
    jj = ((x - x0) / GRID).astype(int)
    ii = ((y1 - y) / GRID).astype(int)
    left = m.astype(float).copy()
    owner = np.full(len(m), -1)
    # uniform_filter with an even size k covers cells [i - k/2, i + k/2 - 1], so the box centre is the cell's
    # upper-left corner: x0 + j*GRID, y1 - i*GRID
    gx = x0 + np.arange(nx) * GRID
    gy = y1 - np.arange(ny) * GRID
    side = 2 * half
    boxes = []
    while len(boxes) < max_boxes:
        g = np.zeros((ny, nx))
        np.add.at(g, (ii, jj), left)
        s = uniform_filter(g, k, mode='constant') * k * k
        s = s + 1e-6 * gaussian_filter(g, sigma / GRID, mode='constant') / max(total, 1e-9)   # tie-break
        for bx_, by_, _ in boxes:   # forbid centres whose box would overlap an existing box by > max_overlap
            ov = (np.clip(side - np.abs(gy[:, None] - by_), 0, None) *
                  np.clip(side - np.abs(gx[None, :] - bx_), 0, None)) / side ** 2
            s[ov > max_overlap] = -np.inf
        if not np.isfinite(s).any() or s.max() <= 0:
            break
        pi, pj = np.unravel_index(np.argmax(s), s.shape)
        cx = np.round(gx[pj] / SCALE) * SCALE
        cy = np.round(gy[pi] / SCALE) * SCALE
        inside = (np.abs(x - cx) <= half) & (np.abs(y - cy) <= half) & (owner < 0)
        gain = m[inside].sum()
        if boxes and gain < min_gain * total:
            break
        owner[inside] = len(boxes)
        left[inside] = 0
        boxes.append([cx, cy, gain])
        if m[owner >= 0].sum() >= cover * total:
            break
    b = np.array(boxes)
    w = b[:, 2].copy()
    rest = owner < 0
    if rest.any():   # uncovered households go to the nearest box, so weights add up to the zone total
        near = np.argmin((x[rest, None] - b[None, :, 0]) ** 2 + (y[rest, None] - b[None, :, 1]) ** 2, axis=1)
        np.add.at(w, near, m[rest])
    return b[:, 0], b[:, 1], w, b[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2017)
    ap.add_argument('--sigma', type=float, default=400, help='Gaussian for tie-breaking (m)')
    ap.add_argument('--cover', type=float, default=.90)
    ap.add_argument('--max_boxes', type=int, default=1)
    ap.add_argument('--min_gain', type=float, default=.05)
    ap.add_argument('--max_overlap', type=float, default=.25, help='max share of a new box overlapping an existing one')
    ap.add_argument('--batches', type=int, nargs='*', default=None, help='only these batches (for tests; no file written)')
    a = ap.parse_args()

    z = _zones(a.year)
    mp = mass_points(a.year)
    if a.batches:
        mp = mp[mp.zone_id.isin(z.zone_id[z.batch.isin(a.batches)])]
        z = z[z.batch.isin(a.batches)]
    rows = []
    for zid, g in mp.groupby('zone_id', sort=False):
        bx, by, w, cov = cover_zone(g.x.values, g.y.values, g.m.values, a.sigma, a.cover, a.max_boxes, a.min_gain,
                                     a.max_overlap)
        for k in range(len(bx)):
            rows.append(dict(zone_id=zid, box=k, x=bx[k], y=by[k], w_hh=w[k], covered_hh=cov[k],
                             zone_hh=g.m.sum(), bldg=bool(g.bldg.all())))
    bx = pd.DataFrame(rows)
    # zones without households: one box at the zone point, weight 1
    nohh = z[~z.zone_id.isin(bx.zone_id)]
    for crs, g in nohh.groupby('crs'):
        p = gpd.GeoSeries(gpd.points_from_xy(g.lon, g.lat), crs=4326).to_crs(crs)
        bx = pd.concat([bx, pd.DataFrame(dict(zone_id=g.zone_id.values, box=0,
                                              x=np.round(p.x.values / SCALE) * SCALE, y=np.round(p.y.values / SCALE) * SCALE,
                                              w_hh=1.0, covered_hh=0.0, zone_hh=0.0, bldg=False))])
    bx = bx.merge(z[['zone_id', 'batch', 'crs', 'area']], on='zone_id')
    bx['lon'], bx['lat'] = np.nan, np.nan
    for crs, g in bx.groupby('crs'):
        p = gpd.GeoSeries(gpd.points_from_xy(g.x, g.y), crs=crs).to_crs(4326)
        bx.loc[g.index, 'lon'], bx.loc[g.index, 'lat'] = p.x.values, p.y.values
    bx = bx.sort_values(['batch', 'zone_id', 'box']).reset_index(drop=True)
    out = EO / str(a.year) / 'zone_boxes.parquet'
    if not a.batches:
        bx.to_parquet(out, index=False)

    # diagnostics
    zs = bx[bx.zone_hh > 0].groupby('zone_id').agg(n=('box', 'size'), cov=('covered_hh', 'sum'), hh=('zone_hh', 'first'),
                                                   area=('area', 'first'), bldg=('bldg', 'first'))
    print(f'max boxes {a.max_boxes}, cover {a.cover:.0%}, min gain {a.min_gain:.0%}, max overlap {a.max_overlap:.0%}: {len(bx):,} boxes for {bx.zone_id.nunique():,} zones -> {out}')
    for ar, g in zs.groupby('area'):
        print(f'  area {ar}: zones {len(g):,}, boxes {g.n.sum():,} (per zone: ' +
              ', '.join(f'{k}: {v}' for k, v in g.n.value_counts().sort_index().items()) +
              f'), households covered {g["cov"].sum() / g.hh.sum():.1%}, zones without building data {(~g.bldg).sum()}')


if __name__ == '__main__':
    main()
