#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Geography of every 2002 census enumeration area (`portafolio`) from INE's CPV2002_PORTAFOLIOS table
(transparency request AH007T0014632, delivered 2026-11-19). Replaces the reconstruction from enumeration-area
ordering (reconstruct_2002_geography.py, deleted), which had failed validation.

  - comuna     : INE code as delivered (2007-2017 codes, Ñuble 84xx = the pipeline's "Origen 3" codes).
  - comuna92   : the comuna merged into its 1992 parent (scripts/tools/comuna_xwalk.to_parent1992).
  - comuna_old : 2002-vintage code (13 regions), as in CASEN 2003, matched by name; used for the 13-region
                 code and for joins with CASEN 2003.
  - urban      : Area == 1 (urbano), 2 rural.
  - distrito, zona, manzana, cod_loc, cod_ent, cod_cat (INE codes; zona/manzana urban, localidad/entidad rural).

Input : raw/INE/census_2002/ine_AH007T0014632/Censo 2002 CSV/2002/CPV2002_{PORTAFOLIOS,COMUNAS}.csv.zip,
        C_final/casen2003_comuna_labels.csv (2002-vintage codes -> names)
Output: C_final/census2002_portafolio_comuna.parquet
"""
import os
import re
import unicodedata
import zipfile

import pandas as pd

from scripts.directories import census_2002, data_final
from scripts.tools.comuna_xwalk import to_parent1992, to_origen3

CSV = os.path.join(census_2002, 'ine_AH007T0014632', 'Censo 2002 CSV', '2002')
# INE name -> CASEN 2003 label where the spelling differs
FIX = {'PAIGUANO': 'PAIHUANO', 'DONIHUE': 'DONIHUE', 'TREGUACO': 'TREHUACO', 'NUEVA IMPERIAL': 'IMPERIAL',
       'TEODORO SCHMIDT': 'TEODORO SCHIMDT', 'COIHAIQUE': 'COYHAIQUE', 'AISEN': 'PUERTO AISEN',
       'CABO DE HORNOS': 'CABO DE ORNOS NAVARINO'}


def norm(s):
    return re.sub(r'[^A-Z ]', '', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().upper()).strip()


def read_zip(name):
    z = zipfile.ZipFile(os.path.join(CSV, f'CPV2002_{name}.csv.zip'))
    return pd.read_csv(z.open(z.namelist()[0]), sep=';')


def comuna_old_map(com):
    """INE (current) code -> 2002-vintage code, by name."""
    old = pd.read_csv(os.path.join(data_final, 'casen2003_comuna_labels.csv'))
    old['key'] = old.name.map(norm)
    com = com.assign(key=com.Nombre.map(norm).map(lambda x: FIX.get(x, x)))
    m = com.merge(old[['key', 'old']], on='key', how='left')
    miss = m[m.old.isna()]
    if len(miss):
        # second pass: drop spaces (e.g. "LA CALERA" vs "CALERA", "TEODORO SCHIMDT")
        alt = {k.replace(' ', ''): v for k, v in zip(old.key, old.old)}
        m.loc[m.old.isna(), 'old'] = m.loc[m.old.isna(), 'key'].str.replace(' ', '').map(alt)
    miss = m[m.old.isna()]
    assert len(miss) == 0, f'unmatched INE comunas:\n{miss[["Codigo", "Nombre", "key"]].to_string()}'
    assert m.old.is_unique and len(m) == len(com), 'name match is not one-to-one'
    # the 2002 code's region must be the region of the current code (Arica-Parinacota, Los Ríos were split later)
    return dict(zip(m.Codigo, m.old.astype(int)))


def main():
    p = read_zip('PORTAFOLIOS').rename(columns=str.lower).rename(columns={'portafolios': 'portafolio'})
    com = read_zip('COMUNAS')
    to_old = comuna_old_map(com)
    out = pd.DataFrame({'portafolio': p.portafolio.astype('int64'),
                        'comuna': to_origen3(p.comuna).astype(int)})
    out['comuna_old'] = p.comuna.map(to_old).astype(int)
    out['comuna92'] = to_parent1992(out.comuna).astype(int)
    out['urban'] = (p.area == 1).astype(int)
    for c in ['distrito', 'zona', 'manzana', 'cod_loc', 'cod_ent', 'cod_cat']:
        out[c] = p[c].astype('int32')
    assert out.portafolio.is_unique
    out.to_parquet(os.path.join(data_final, 'census2002_portafolio_comuna.parquet'), index=False)
    print(f'{len(out):,} portafolios, {out.comuna.nunique()} comunas ({out.comuna92.nunique()} in 1992 partition, '
          f'{out.comuna_old.nunique()} 2002-vintage); urban share of portafolios {out.urban.mean():.3f}')


if __name__ == '__main__':
    main()
