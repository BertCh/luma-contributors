# Greenville NDVI time series

The display covers the final Dixie Fire perimeter at 200 m on a 620 × 560 UTM
grid. Preparation reads bounded windows from the 16× red, NIR and SCL COG
overviews for all 16 pinned dates. The northwest September 2, 2017 tile is
unavailable. Unsampled cells remain missing.

The browser first shows the September 21, 2021 NDVI image, then streams the
individual compressed dates with progress before replacing the preview with the
selected analysis. Generate the display downloads from the showcase directory
with `node scripts/prepare-sentinel-display.mjs`. The display decodes to a
5,555,200-byte time-major uint8 stack. The unchanged test stack is 256 × 256 per
date and rebuilds with `extent: 'test'`. Both use the same 32-byte date index and
1–255 quantisation, with zero reserved for missing observations.

To compare a local rebuild against the data lock, run `yarn fetch-data --refresh ndvi-timeseries` from the
repository root. Tests read the checked-in fixtures. The Python builder accepts `OUT` and `RAW` directories.

Contains modified Copernicus Sentinel data 2017–2024, served by Element 84 Earth Search.
Copernicus Sentinel data are free, full and open. [Sentinel-2 L2A archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
