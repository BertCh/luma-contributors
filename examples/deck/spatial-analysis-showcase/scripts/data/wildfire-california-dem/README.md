# wildfire-california-dem

Terrarium DEM of northern and central California (lon -123.30 to -120.10, lat 36.40 to 41.00) for the wildfire terrain scene. The showcase fetches live AWS Terrain Tiles (Mapzen/Tilezen) and reconstructs the raster using the window in `public/data/wildfire-california-dem/manifest.json`.

- Source: AWS Open Data `elevation-tiles-prod` (Mapzen/Tilezen Terrain Tiles), no key. Tiles are
  `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/9/{x}/{y}.png`.
- Licence: public domain and open source inputs (USGS NED, SRTM, GMTED2010, ETOPO1 and others); attribution required, see
  https://github.com/tilezen/joerd/blob/master/docs/attribution.md
- The 1166 x 2148 raster has 1 m vertical quantisation and a ground resolution of about 239 m at 38.7° N. Elevations more than 500 m from their 3 x 3 neighbourhood median are replaced by that median. Cells at or below 0 m are then set to noData (-9999).
- To compare a local rebuild against the data lock, run `yarn fetch-data --refresh wildfire-california-dem` from the repository root.
