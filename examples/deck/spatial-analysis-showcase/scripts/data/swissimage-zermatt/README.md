# swissimage-zermatt

The live display covers the upper Zermatt valley and the Matterhorn over approximately 13.6 km per
side. It mosaics 64 Web Mercator zoom 14 tiles per year at their native 256-pixel tile size, for a
2048 × 2048 grid at about 6.6 m per pixel. The display contains the 424 m central Zermatt test extract.

The locked test extract uses the 2018 and 2024 zoom 18 tiles `x=136711..136714`, `y=93237..93240`.
An explicit `extent: 'test'` live read uses three-lobe Lanczos to downsample the 1024 × 1024 mosaic to
512 × 512. The fixed display and test windows and years are in the public dataset manifest.

- Source: swisstopo SWISSIMAGE Journey through time WMTS
- Licence: swisstopo Open Government Data (OGD), free use with attribution
- Attribution: © swisstopo
- Rebuild and verify from the repository root with `yarn fetch-data --refresh swissimage-zermatt`
  (requires `curl` and `ffmpeg`). Verified PNGs go to `.data-cache/showcase/swissimage-zermatt/`.
- Running `bash build.sh` directly places the legacy PNGs and manifest under
  `.data-cache/showcase-rebuilds/swissimage-zermatt/` by default.

For test parity the browser filters decoded RGB, while FFmpeg scales the JPEG luma and subsampled
chroma with libswscale. This can produce colour differences. A WMTS layer year fixes the requested
vintage, and swisstopo can revise tiles for that vintage. The cache's SHA-256 check detects revisions.
