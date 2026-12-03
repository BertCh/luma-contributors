# Live showcase recipes

Each dataset's `public/data/<id>/manifest.json` maps runtime filenames to recipes under `remote`.
The existing raster declarations still specify dimensions, encoding and georeferencing.
A filename with no recipe is read from the dataset directory.

A tile-only DEM can declare its full recipe in the manifest:

```json
{
  "remote": {
    "dem.png": {
      "kind": "xyz-mosaic",
      "provider": "mapterhorn",
      "zoom": 13,
      "originPixel": [2186329, 1491401],
      "width": 2048,
      "height": 2048,
      "quantisation": 0.25
    }
  }
}
```

Both `mapterhorn` and `aws-terrarium` use Terrarium encoding. Pixel coordinates are global in
the provider's tile grid at the stated zoom. Quantisation uses NumPy's nearest-even rounding.
`spikeThreshold` optionally repairs differences greater than the stated metre threshold from
the edge-padded 3×3 median. `water: {"threshold": 0, "noData": -9999}` replaces elevations at or
below the threshold after repair. The no-data value must agree with the raster declaration.

Each file requiring custom processing declares `{"kind":"module","providers":["earth-search"]}`,
optionally with a `parameters` object. Add `recipes/<dataset-id>.ts` with a default export of
type `RemoteRecipeModule` from `./index`. The registry finds those files by dataset ID.
The function receives `{manifest, file, recipe, signal}` and returns one result per call:

- For PNGs, return `{width, height, pixels}` with interleaved RGBA bytes as they would appear
  when the bundled PNG is decoded. Store mask classes in the red channel. Use opaque alpha
  for mask and elevation pixels.
- For binaries or text, return an `ArrayBuffer` with the same contents as the original file.
  Binary arrays use the manifest's dtype and little-endian layout. Return only the requested
  bytes if a typed array or view shares a larger buffer.

An imagery recipe that uses a larger live display grid declares `display` on the recipe with its
`width`, `height`, `bounds` and `cellSizeGroundM`. The raster declaration continues to describe the
locked extract. The module receives `extent`, which defaults to `'display'`. Use
`fetchRasterSource(url, {extent: 'test'})` or pass `{extent: 'test'}` after the signal to
`loadRemoteFile` for the live parity extract. The catalog applies the display geometry when it
decodes that grid.

Use one or more provider IDs from `../providers.ts` for the credits in Sources & provenance.
Pass `signal` to the provider helpers and use pinned item IDs or layer years when reproducing a
fixed dataset. `fetchXyzMosaic(provider, zoom, [x, y, width, height], {signal, year})` returns
native pixels. `readCogWindow(url, [left, top, right, bottom], options)` takes a full-resolution
source window with exclusive right and bottom edges. Band indices are zero-based. Explicit
overview indices round the source window out to overview pixel edges. Automatic selection
uses an aligned overview when its native pixels meet the requested output dimensions.
Use `fetchStacItem` with `{endpoint: PLANETARY_COMPUTER, signal}` for WorldCover metadata,
then append the token from `getPlanetaryComputerToken('esa-worldcover', signal)` to the blob URL.

Tiles and pinned STAC metadata use the browser Cache API when available. COGs use HTTP range
requests and GeoTIFF.js's per-read block cache. Recipes should name their provider and source
URL in errors and allow a failed request to be retried.
