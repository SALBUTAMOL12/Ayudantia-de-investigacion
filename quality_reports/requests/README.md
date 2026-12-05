# Information requests (Ley 20.285, Portal de Transparencia)

| Receipt | Filed | Organism | Request | Due / status |
|---|---|---|---|---|
| `Recibo-SAI-AH007T0014632.pdf` | 2026-11-07 | INE | 2002 census microdata **with the portafolio (enumeration-area) table** that locates each observation geographically | **Answered 2026-11-19**: full 2002 census via INE SFTP incl. `CPV2002_PORTAFOLIOS` (comuna, area, distrito, zona, manzana, localidad, entidad); in `raw/INE/census_2002/ine_AH007T0014632/` |
| `Recibo-SAI-AH007T0014633.pdf` | 2026-11-07 | INE | Crosswalk `id_vivienda` (public 2024 microdata) -> census geography (ID_ZONA / ID_ENTIDAD / ID_LOCALIDAD; if possible MANZENT, ID_DISTRITO; fallback distrito) | **Partial access**, resolution signed 2026-12-04 (`Respuesta-AH007T0014633_Rex_acceso_parcial_censo2024.pdf`): crosswalk and any sub-comuna microdata denied (art. 21 N.º 5, secreto estadístico; INE reports 5-anonymity risk of 15.3% at distrito, 41.9% at zona-localidad, 92.0% at manzana-entidad). Offered instead: the public Base Manzana-Entidad (aggregates, 189 variables, CSV + XLSX dictionary). Appeal to the Consejo para la Transparencia possible within 15 working days of notification. Downloaded 2026-12-05 to `_ddbb/raw/INE/census_2024/ine_AH007T0014633/` |
| AH007T0014666 (receipt not filed here) | 2026-11-20 | INE | 2002 census digital cartography (rural entidad, urban zona/manzana) with keys to `CPV2002_PORTAFOLIOS` (text: `2026-11-20_solicitud_INE_cartografia_censo2002.md`) | Pending, due 2026-12-21 (+10 working days possible) |
| AH007T0014634 (acuse de recibo kept with the data, not here: it carries a phone number) | 2026-11-07 | INE | 1982 census microdata, including the portafolios | **Granted**, ORD. N.º 1557 of 2026-12-04 (`Respuesta-AH007T0014634_ORD-1557-2026_censo1982.pdf`): `Microdatos_Censo_1982.zip` (viviendas, hogares, personas; geography down to manzana), variable dictionary, census form and 1982 DPA code book, on INE's SFTP in the folder named after the request. Downloaded 2026-12-05 to `_ddbb/raw/INE/census_1982/ine_AH007T0014634/` (row counts match the letter); INE asks to confirm the download to transparencia@ine.gob.cl |

Text of the 2024 request: `2026-11-07_solicitud_INE_geografia_censo2024.md`.

While the answers are pending: the 2002 census stays out of the paper (the reconstruction of comuna blocks from the
enumeration-area ordering, `scripts/tools/reconstruct_2002_geography.py`, failed validation against CASEN 2003 comuna
means, see `scripts/tools/validate_2002_geography.py`; decision 2026-11-07: wait for INE). The 2024 zone assignment
will go through the published zone aggregates (naive Bayes / matching model, validated on 2017) if the crosswalk is denied.

The receipts carry the requester's name and e-mail (no RUT); they are kept here as the record of what was asked and when.
