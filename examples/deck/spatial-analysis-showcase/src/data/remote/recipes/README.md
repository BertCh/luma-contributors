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
native pixels. Use `fetchStacItem` with `{endpoint: PLANETARY_COMPUTER, signal}` for WorldCover
metadata, then append the token from `getPlanetaryComputerToken('esa-worldcover', signal)` to the
blob URL.

`readCogWindow(url, [left, top, right, bottom], options)` takes a full-resolution source window
with exclusive right and bottom edges. Band indices are zero-based and samples follow the
requested band order. The default is TIFF image 0. An explicit overview uses that image's
measured per-axis scale and rounds the source window outward to its pixel edges. Automatic
selection without an output size uses image 0. With an output size, it chooses the smallest
reduced image whose unrounded window edges align on both axes and whose native window covers
the requested output dimensions before padding. `result.nativeGrid` reports the measured
scale and both fractional and enclosing integer bounds. `result.raster` carries ordered
samples and validity for resident upload. The reader fills out-of-source pixels before
resampling and marks the fill invalid. The native and output windows are each limited to
16 million cells, with a 256 MiB decoded sample and validity budget. Sparse blocks without
a usable native tile matrix are subject to the pixel decoder's zero-byte-block support.

Tiles and pinned STAC metadata use the browser Cache API when available. The COG reader uses
loaders.gl to schedule byte-range reads and decode exact native tiles or pixel windows.
`displayCache: true` persists validated provider byte ranges in the browser Cache API when
available. The reader sends the signed URL to the provider and removes its credentials from
cache keys and diagnostics. Pass `signal` to cancel range reads and CPU resampling. Recipes
should name their provider and source URL in errors and allow a failed request to be retried.

### Search Earth Search for Sentinel scenes

Use `searchSentinelScenes(query, signal)` from `../sentinel` to find scenes for the existing
COG window recipes. The loaders.gl `STACLoader` discovers the Earth Search search endpoint and
yields Items in provider page and item order. The `collection` defaults to `sentinel-2-l2a`.
The adapter also supports `sentinel-2-c1-l2a`. Supply item `ids`, a `bbox` or a `datetime` to
restrict the search. An empty `ids` list omits the ID filter. The adapter checks the collection
and any requested IDs against each result. `limit` requests a page size. Break out of iteration
to stop requesting more pages. Abort `signal` to cancel catalog discovery and page requests.
Search requests stay on the Earth Search origin and reject redirects.

Each `scene.item` retains the full STAC Item, including links, extension fields and the original
asset map. Keep `scene.credit` with derived outputs for Earth Search and Copernicus attribution.
`scene.getAsset('red')` and `scene.getAsset('nir')` select named COG bands. The accessor accepts
HTTPS `.tif` URLs under the collection's configured origin and path. Each band inherits
`proj:shape` and `proj:transform` independently when it omits either field. A CRS declaration on
the band takes precedence over the Item default. `readSentinelWindow` requires EPSG:32610 from
`proj:code` or legacy `proj:epsg`, and an aligned, north-up pixel window within the asset bounds.
It rejects unsupported geometry before requesting COG pixels. Pass the same signal to the read.

```ts
for await (const scene of searchSentinelScenes({ids: [sceneId], limit: 1}, signal)) {
  const red = await readSentinelWindow(scene.getAsset('red'), grid, signal);
  // Use the window with scene.item and scene.credit.
}
```

Set `parameters.searchDisplayItems` to `true` on the primary raster's module recipe to search
for the acquisition's pinned `displayItems` when the live display recipe runs. Mosaic assembly
restores manifest tile order for overlap precedence and rejects missing or repeated search
results before yielding tiles. Without the opt-in, the recipe looks up each pinned Item directly.
Locked extracts use pinned Item lookups and retain the original metadata bytes where needed.
NDVI and regional dNBR apply each aligned reflectance band's scale and offset. The defaults are
`0.0001` for a missing scale and zero for a missing offset.
