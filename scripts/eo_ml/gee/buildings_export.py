"""
Building density rasters (Open Buildings 2.5D Temporal, census year) over the rural entidades, for placing
image boxes at density peaks (scripts/eo_ml/zone_boxes.py).

  - Source: GOOGLE/Research/open-buildings-temporal/v1, band building_fractional_count, images of the census year.
    The band is on a 0.5 m grid but constant in 4 m blocks; we average it to 40 m and multiply by (40/0.5)^2, so a
    pixel holds the 0.5 m sum over 40 m x 40 m. Only relative density is used downstream (households come from the
    census), so the absolute scale does not matter.
  - Extent: entidades with households (Microdatos_Entidad.shp, CANTIDAD_H > 0), buffered 200 m, grouped by the
    imagery batch of their zone (zone_batches.csv); one raster per batch in the batch's UTM zone.

    python -m scripts.eo_ml.gee.buildings_export submit --year 2017 [--batches 0-4]
    python -m scripts.eo_ml.gee.buildings_export status --year 2017
    rclone copy gdrive-personal:eii_buildings_2017 data/B_inter/eo/2017/buildings

Run with the lbn-chile environment.
"""
import argparse
import time

import pandas as pd

from scripts.eo_ml.gee.s2_export import EO, ee_init, expand
from scripts.eo_ml.zone_boxes import rural_entidades, batch_crs

OB_ID = 'GOOGLE/Research/open-buildings-temporal/v1'
SCALE = 40


def density(ee, year):
    ic = ee.ImageCollection(OB_ID).filter(ee.Filter.calendarRange(year, year, 'year'))
    proj = ic.first().select(0).projection()
    im = ic.mosaic().select('building_fractional_count').setDefaultProjection(proj).reproject(proj.atScale(4))
    return im.reduceResolution(ee.Reducer.mean(), False, 1024).multiply((SCALE / 0.5) ** 2).rename('bldg')


def submit(year, tokens, folder):
    ee = ee_init()
    d = EO / str(year)
    ent = rural_entidades(year)                       # GeoDataFrame EPSG:4326 with zone_id, batch, hh
    log = d / 'buildings_tasks.csv'
    done = set()
    if log.exists():
        last = pd.read_csv(log).drop_duplicates('batch', keep='last')
        st = {t['id']: t['state'] for t in ee.data.getTaskList()}
        done = set(last.batch[~last.task_id.map(st).isin(['FAILED', 'CANCELLED'])])
    todo = [b for b in expand(tokens, sorted(ent.batch.unique())) if b not in done]
    print(f'submitting {len(todo)} building batches (already submitted: {len(done)})')
    img = density(ee, year)
    for b in todo:
        e = ent[ent.batch == b]
        crs = batch_crs(e.geometry.union_all().centroid.x)
        geom = e.to_crs(crs).buffer(200).simplify(40).union_all().buffer(0).simplify(40)
        geom = pd.Series([geom]).pipe(lambda s: __import__('geopandas').GeoSeries(s, crs=crs).to_crs(4326).iloc[0])
        region = ee.Geometry(geom.__geo_interface__, None, False)
        desc = f'BLDG_{year}_B{b:04d}'
        task = ee.batch.Export.image.toDrive(image=img.clip(region).toFloat(), description=desc, folder=folder,
                                             fileNamePrefix=desc, region=region.bounds(1, ee.Projection(crs)),
                                             crs=crs, crsTransform=[SCALE, 0, 0, 0, -SCALE, 0], maxPixels=1e10)
        task.start()
        pd.DataFrame([dict(batch=b, task_id=task.id, description=desc, crs=crs, n_entidades=len(e),
                           submitted_at=time.strftime('%Y-%m-%d %H:%M:%S'))]).to_csv(
            log, mode='a', header=not log.exists(), index=False)
        print(f'  {desc}: {len(e)} entidades, {crs}, task {task.id}')


def status(year):
    ee = ee_init()
    log = pd.read_csv(EO / str(year) / 'buildings_tasks.csv').drop_duplicates('batch', keep='last')
    st = {t['id']: t for t in ee.data.getTaskList()}
    log['state'] = log.task_id.map(lambda i: st.get(i, {}).get('state', 'UNKNOWN'))
    log['error'] = log.task_id.map(lambda i: st.get(i, {}).get('error_message', ''))
    print(log.state.value_counts().to_string())
    bad = log[log.state.isin(['FAILED', 'CANCELLED'])]
    if len(bad):
        print(bad[['batch', 'description', 'state', 'error']].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['submit', 'status'])
    ap.add_argument('--year', type=int, default=2017)
    ap.add_argument('--batches', nargs='*', default=None)
    ap.add_argument('--folder', default=None)
    a = ap.parse_args()
    if a.cmd == 'submit':
        submit(a.year, a.batches, a.folder or f'eii_buildings_{a.year}')
    else:
        status(a.year)


if __name__ == '__main__':
    main()
