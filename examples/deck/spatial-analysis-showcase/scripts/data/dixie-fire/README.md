# Dixie Fire

The display uses a 620 × 560 UTM zone 10N grid at 200 m across the final burn
perimeter. Preparation mosaics pinned Sentinel-2 L2A tiles for July 13 and September
21. It averages reflectance from roughly 160 m COG overviews and samples the 16×
SCL overview by nearest neighbour. The DEM uses zoom 10 AWS Terrain Tiles.
WorldCover uses the approximately 30–40 m Planetary Computer overview with
modal resampling.

The browser downloads only the compressed inputs each scene needs. Its first map
image uses Sentinel-2's 8-bit TCI. Generate the display downloads from the showcase
directory with `node scripts/prepare-sentinel-display.mjs`. Vite includes the separate
files in static deployments. Local preparation artifacts live under the repository's
`.data-cache/showcase-display/`.

The locked test extract is 750 × 750 at 20 m. Pass `extent: 'test'` to rebuild the original
bands, z13 terrain and native WorldCover window from the live providers.

To compare a local rebuild against the data lock, run `yarn fetch-data --refresh dixie-fire` from the
repository root. Tests read the checked-in fixtures. The Python builder uses the ESA archive and accepts `OUT` and `RAW` directories.

- Contains modified Copernicus Sentinel data 2021, free, full and open. [Sentinel-2 L2A archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
- © ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021), processed by the WorldCover consortium. CC BY 4.0. [ESA WorldCover on Planetary Computer](https://planetarycomputer.microsoft.com/dataset/esa-worldcover)
- Mapzen / Tilezen Terrain Tiles on AWS and USGS 3DEP. [Terrain Tiles attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)
