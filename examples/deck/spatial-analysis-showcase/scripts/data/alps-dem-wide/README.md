# alps-dem-wide

Terrarium DEM of the whole Gornergrat view (Zermatt, Matterhorn, Monte Rosa, Weisshorn, Dom), spanning 2331 x 2181 pixels at Web Mercator zoom 12 (about 13.3 m ground resolution at 46° N). The showcase fetches live Mapterhorn tiles and reconstructs the raster using the window in `public/data/alps-dem-wide/manifest.json`.

- Window: lon 7.58 to 7.98, lat 45.86 to 46.12, snapped outward to whole Mercator pixels (manifest `bounds` / `boundsMercator`).
- Source: Mapterhorn terrain tiles, `https://tiles.mapterhorn.com/12/{x}/{y}.webp` (tile size 512, Terrarium). Elevations are quantised to 0.25 m.
- Licence and attribution, from `https://mapterhorn.com/attribution/` (the page loads `https://download.mapterhorn.com/attribution.json`, 151 sources):
  - swissALTI3D, swisstopo, licence "Open Government Data" (free use, attribution required), Switzerland.
  - COPERNICUS GLO-30, "provided under COPERNICUS by the European Union and ESA. All rights reserved", licence "COPERNICUS full, free and open license".
  - Italian regional models in the catalogue that can cover the Italian side of the window: Valle d'Aosta DTM (`itaosta`, CC BY 4.0, 2 m) and Regione Piemonte DTM 5 (`itpiemonte`, CC BY 4.0, 5 m); also TINITALY (`tinitaly`, INGV, CC BY 4.0, 10 m).
  - Not verified: which source Mapterhorn actually serves at each pixel. The attribution page lists the sources, not their footprints (the coverage map is a vector tileset that was not decoded). The Swiss side is swissALTI3D; the Italian side is one of the sources above. The listed attributions are all carried in the dataset attribution.
- To compare a local rebuild against the data lock, run `yarn fetch-data --refresh alps-dem-wide` from the repository root.
