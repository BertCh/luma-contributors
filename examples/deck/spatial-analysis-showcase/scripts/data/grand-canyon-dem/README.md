# grand-canyon-dem

Terrarium DEM of the central Grand Canyon at about 15.5 m ground resolution (2048 x 2048, Web Mercator), covering the rims, side canyons and the Colorado River gorge. The showcase fetches live AWS Terrain Tiles (Mapzen/Tilezen) and reconstructs the raster using the window in `public/data/grand-canyon-dem/manifest.json`.

- Licence: AWS Open Data Terrain Tiles (public bucket); underlying USGS 3DEP/NED is public domain, other sources require attribution per Tilezen list
- Attribution: Terrain Tiles on AWS (Mapzen/Tilezen): USGS 3DEP/NED, SRTM and other sources; see https://github.com/tilezen/joerd/blob/master/docs/attribution.md
- Source: https://registry.opendata.aws/terrain-tiles/
- To compare a local rebuild against the data lock, run `yarn fetch-data --refresh grand-canyon-dem` from the repository root.
