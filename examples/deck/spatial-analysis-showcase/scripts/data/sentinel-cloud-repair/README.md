# Sentinel-2 cloud repair pairs

Two aligned natural-colour target/prior pairs and cloud and shadow masks from the public Element 84
Earth Search Sentinel-2 Level-2A Collection 1 archive. The public manifest pins the four STAC items
and both extents. By default the browser reads 20 m RGB overviews of each 40.96 km square at
2048 × 2048. The 1024 × 1024 mask and repair grids use 40 m cells over the same area. Decode uses a
two-worker GeoTIFF pool and caches compressed ranges. The scene loads each pair on first use and
reports progress as its three rasters finish.

- Hamersley Range, Pilbara (MGRS 50KPA): 4 February 2026 target, 30 January 2026 prior.
- Colorado Plateau, Utah (MGRS 12SWF): 29 July 2026 target, 27 July 2026 prior.

The two locked test extracts both use 1536 × 1536 cells. They span 25.6 km in Pilbara and 20.48 km
in Utah and fit inside their corresponding display windows. Request `extent: 'test'` to rebuild
either extract live.

Mask values are 0 clear, 1 cloud, 2 cloud shadow, built on the 20 m grid with the s2cloudless-style recipe:
Sen2Cor cloud probability (`CLD_20m`) ≥ 50 %, shadow where NIR is dark inside the cloud footprint projected
away from the sun for cloud tops up to 8 km, 40 m erosion and 100 m buffer. Two multitemporal checks against the
clear prior (as in MAJA and Tmask) catch thin fringes (blue reflectance up more than 0.06 within 600 m of a
probability cloud) and keep naturally dark terrain out of the shadow class (target NIR below 70 % of the prior).
The build and live test recipe reject a prior with more than 0.1% masked pixels. In the larger
display window, mask class 4 identifies missing observations or an obscured prior. Those cells keep
the target observation in both repair modes and are excluded from the colour fit. SCL also supplies
the water and no-data checks.

The Pilbara PNGs inherit a rasterio/GDAL read that used nearest sampling of the 20 m red overview.
The browser reconstructs that band from 2 × 2 red blocks in the same source window as green and
blue, saving a second set of range requests.

From this directory, with a Python environment that has `numpy`, `scipy`, `rasterio`, `pyproj` and `Pillow`:

```bash
GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR python -I build.py
```

Sources:

- Earth Search catalog and public Sentinel COGs: <https://element84.com/earth-search/>
- Sentinel-2 Level-2A, SCL and cloud probability:
  <https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html>
- s2cloudless cloud and shadow recipe:
  <https://developers.google.com/earth-engine/tutorials/community/sentinel-2-s2cloudless>
