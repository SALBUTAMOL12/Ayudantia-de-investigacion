# Solicitud INE (Ley 20.285): cartografía digital Censo 2002 — 2026-11-20

Text (one plain paragraph, the portal breaks lists):

Estimados,
Solicito la cartografía digital del Censo de Población y Vivienda 2002, idealmente a nivel de entidad en áreas rurales y de zona censal (o manzana, si está disponible) en áreas urbanas, o al nivel más desagregado que tengan disponible, en cualquier formato vectorial (shapefile, geopackage u otro). Es fundamental que los datos vectoriales contengan los atributos que permitan asociarlos a la tabla CPV2002_PORTAFOLIOS entregada en respuesta a la solicitud AH007T0014632 (Comuna, Distrito, Zona, Manzana, Cod_Loc y Cod_Ent). La solicitud se enmarca en el contexto de una investigación académica.

Purpose: locate 2002 census units (entidades rural, zonas urban) to attach Landsat 7 imagery to the 2002 first stage.
Fallback while pending: match 2002 entidad/localidad names (`CPV2002_ENTIDADES`, `CPV2002_LOCALIDADES`) to the
2017/2024 entidad polygons within comuna; urban units at distrito level.
1992: separate request later (no name tables in the 1992 delivery; PORTAFOLIOS has codes only).
