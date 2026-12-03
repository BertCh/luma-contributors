# alps-dem

Terrarium DEM of the Matterhorn, Gornergrat and Gorner Glacier at 6.6 m ground resolution (2048 x 2048, Web Mercator, 0.25 m quantisation). The showcase fetches live Mapterhorn tiles and reconstructs the raster using the window in `public/data/alps-dem/manifest.json`.

- Licence: Mapterhorn terrain tiles built from swisstopo swissALTI3D (OGD, free use with attribution) and Copernicus GLO-30
- Attribution: (c) swisstopo (swissALTI3D), (c) Mapterhorn; contains modified Copernicus data
- Source: https://mapterhorn.com/
- To compare a local rebuild against the data lock, run `yarn fetch-data --refresh alps-dem` from the repository root.
