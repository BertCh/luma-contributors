# Bounded remote-sensing contributors

These contributors are exported by `@luma-contributors/analysis/raster-analysis`. `GPURasterTexture`, `GPURasterRegistration` and `GPURasterRegionGraph` accept `grid: GPURasterMetadata`; image indexing uses its width and height, and registration shifts remain in column/row pixels. They produce native WebGPU graph nodes with caller-owned output views. They never read observations to the CPU or submit work themselves. Scalars use packed `float32`/`uint32` views; lengths, grid dimensions and model options are graph topology. Observation values and QA buffers can change between executions. Float outputs with no defined answer are NaN, accompanied by counts or status words.

## `GPURasterWindow`

Use `GPURasterWindow` to publish a decoded `NumericRasterData` payload from loaders.gl, for
example a result of `GeoTIFFRasterSource.getRasterForRegion`. Loaders.gl handles file parsing,
predictor reversal and sample decoding. Call `describeRasterWindow(raster, window)` first to
get the clipped grid, pixel count, band order and formats.

Allocate one packed values view and one matching `uint32` validity view of exactly
`description.pixelCount` rows per band, plus one `uint32` row for `output.status.complete`.
All destination buffers need `STORAGE | COPY_DST`, and all views must belong to one graph.
Use one graph handle for disjoint writable views of the same physical buffer. Add the producer
before consumers of its `raster.bands` and `raster.metadata`. The raster borrows the destinations.

### `GPURasterWindow` parameters

| Field | Type | Description |
| --- | --- | --- |
| `raster` | `NumericRasterData` | Decoded samples and metadata, including a finite invertible affine. |
| `window.bands` | `readonly number[]` | Distinct zero-based payload band positions in output order. Defaults to payload order. |
| `window.pixelBounds` | `GPURasterPixelBounds` | Half-open `[left, top, right, bottom]` in payload pixels, including any requested halo. Defaults to the full payload. |
| `window.corePixelBounds` | `GPURasterPixelBounds` | Optional half-open core contained in the requested window and intersecting the payload. |
| `window.alphaBand` | `number` or `null` | Zero-based alpha payload position. Defaults to the uniquely declared alpha band when present. `null` disables alpha gating. |
| `output` | `GPURasterWindowOutput` | Exact-length destination bands and the completion word. |
| `id` | `string` | Optional contributor ID. Defaults to `raster-window`. |

Separate planar typed arrays can use mixed storage types. A single homogeneous array may be
pixel-interleaved or band-sequential. The adapter preserves row order, original source band
indices and raw calibration metadata. Integers widen losslessly to 32 bits. Float64 rounds to
float32, and float64 values that overflow float32 have zero validity. Nodata is compared in the
source representation, including float32 sentinel rounding and a per-band `null` override.
Applicable masks are combined with their declared byte offsets and strides. Mask band indices
refer to payload positions, and cells outside a mask's declared extent are invalid for that mask.
Other bands require positive, source-valid alpha when gating is enabled.

Read `description.availablePixelBounds` for the clipped window in payload coordinates.
`description.corePixelBounds` gives the clipped core in resident coordinates when requested.
For a crop offset `(left, top)`, affine `[a, b, c, d, e, f]` translates its origin to
`[c + a*left + b*top, f + d*left + e*top]`. The grid preserves the payload's CRS and
pixel registration. GeoTIFF region reads normalize PixelIsPoint to an area affine, so use the
registration on the decoded payload. The four extremal sample centers must remain finite under
`GPURaster` world-coordinate arithmetic. The description carries the supplied overview level,
native spacing and overzoom, and derives effective spacing from the affine vectors. The input
must supply any separate level-zero placement needed by downstream callers.

The adapter accepts up to 16,000,000 input cells and 256 input bands. The selected staging
snapshot is capped at 134,217,728 bytes, including values, validity and the status word. Device
buffer and storage binding limits also apply. Construction produces an immutable CPU snapshot.
Each encoding copies it into the current graph-mapped destinations. The compiled graph owns
the GPU copy source, and the caller owns destination buffers. `complete = 1` certifies publication
of the clipped window and can accompany an all-invalid window or clipped halo. Use the validity
views to identify usable samples and the available bounds to assess coverage.

The raster-window fixtures share GDAL expectations for original area, point and overview TIFFs.
The headless spec reads the resident band views, and `verify-gdal-window.py` reads the same
fixtures with GDAL.

{/* lens:GPURasterWindow */}

## `GPURasterExportTiles`

Use this async iterator to feed a tile writer from one resident result band. It builds
overviews with the published luma.gl `GPURasterOverview` and `GPURasterCategoricalOverview`
passes. GeoTIFF and COG encoding, compression, GeoKeys, nodata tags and file validation
belong to the writer integration.

Submit the result producer first and keep its borrowed buffers alive and stable until iteration
ends. The band format must match its packed values view. Construction captures the band storage
once and requires buffer storage. The views give the element counts and byte offsets. Pass the
concrete buffers used by the producer with `Buffer.COPY_SRC` usage on the same WebGPU device.
Pass `validityBuffer` exactly when the band has a validity view. Two views of the same graph
buffer must be backed by the same concrete buffer.

A crop is a standalone export. Its level-zero origin is `[0, 0]` in the export lattice, with
the source world affine, CRS and pixel interpretation retained. To match an external parent
pyramid, supply a grid covering the required parent footprints. Each overview halves axes that
still have more than one cell, including partial footprints at odd edges. Point-pixel overviews
shift their affine origin to the center of the nominal footprint.

The iterator visits level zero first and visits each level in row-major order. Each tile carries
its level, half-open core pixel rectangle in that level, affine at the tile origin, native typed
values and a packed `Uint32Array` mask with one zero or one word per value. The arrays share one
CPU snapshot. All tile GPU resources are released before yielding it. One iterator may be active
on an instance, and the instance can be used again after exhaustion, `break` or rejection.
The tile submission copies its completion word last and readback checks it before yielding.
An error rejects the iterator and may leave a prefix already delivered. Natural exhaustion
means every planned tile was delivered.

```ts
import {
  GPURasterExportTiles,
  type GPURasterExportTile,
  type GPURasterExportTilesProps
} from '@luma-contributors/analysis/raster-analysis';

async function writeRasterTiles(
  props: GPURasterExportTilesProps,
  writeTile: (tile: GPURasterExportTile) => Promise<void>
) {
  const exporter = new GPURasterExportTiles({...props, maximumLevels: 4});
  for await (const tile of exporter) {
    await writeTile(tile);
  }
}
```

**Constructor parameters**

| Field | Type | Contract |
| --- | --- | --- |
| `grid` | `GPURasterMetadata` | Affine grid at level zero or with `level` omitted. |
| `input` | `GPURasterBufferBand` | One packed `float32`, `uint32` or `sint32` band with optional raw nodata and validity. |
| `valuesBuffer` | `Buffer` | Concrete `COPY_SRC` storage of the band's values view. |
| `validityBuffer` | `Buffer` | Concrete `COPY_SRC` storage when the band has a validity view. |
| `maximumByteLength` | `number` | Positive safe integer byte budget for one tile's working storage and snapshot. |
| `maximumCoreWidth`, `maximumCoreHeight` | `number` | Positive uint32 core size caps in level pixels. Each defaults to 256. |
| `maximumLevels` | `number` | Additional levels, from 0 to 32. Defaults to 0 and stops at 1 × 1. |
| `policy` | `'mode'` or `'nearest'` | Defaults to `'mode'` for integer bands. Omit for floats. |
| `id` | `string` | Optional identifier for diagnostics. Defaults to `raster-export-tiles`. |

Read `levels` for the selected level metadata, core dimensions and tile counts, and
`estimatedCommandNodeCount` for the maximum number of compute passes per tile.
`reservedByteLength` is the largest conservative per-tile reservation. It accounts for the
packed working copy of the source footprint, all owned pass buffers, mappable staging and
one copied CPU tile. The status word adds twelve bytes across GPU source storage, staging and
the CPU copy. Borrowed buffers, retained CPU tiles and driver overhead are outside the budget.
The input cell count and the nominal continuous coverage per output cell must fit in uint32.
Construction preflights 8 × 8 workgroup support, device storage bindings, backing buffers and
dispatch limits against the selected layout. Smaller tile caps or fewer levels can reduce the
largest footprint.

Float32 output is calibrated even at level zero. The preparation pass excludes zero-validity,
raw nodata and nonfinite samples before aggregation. Invalid output slots are NaN. Continuous
overviews carry sums and valid source counts across passes, so partial footprints and missing
samples are weighted by their usable base-pixel counts. An overview tile rejects a usable
calibrated magnitude above `2^127 / maximumCoverage`, where `maximumCoverage` is that level's
nominal footprint area in base pixels. This bounds intermediate sums. Level-zero tiles use the
finite float32 calibration range.

Integer labels preserve signedness and exact bits and require identity calibration. Each `'mode'`
pass chooses the most frequent valid label in the previous level and breaks ties toward the
smallest label. `'nearest'` picks the upper-left center on ties and preserves its validity. An
invalid integer slot contains zero with a zero mask word.

The fixture oracle compares odd-grid pyramid reassembly with CPU expectations and includes a
GDAL 3.11 and NumPy check for level shapes, geotransforms and reads. The GDAL check uses padded
integer footprints with independent axis factors, continuous averaging from the base and
progressive mode with smallest-label ties.

{/* lens:GPURasterExportTiles */}

Computation lens coverage is deferred to an export scenario with a tile consumer and recorded
readbacks (CG-IO-03).

## `GPURasterOrthorectification`

Orthorectify one resident sensor band onto a caller-specified geographic grid using a
caller-decoded RPC00B camera and an elevation raster. Pass the band as `input` with
`imageWidth` and `imageHeight`. For a cropped image, provide the full-image integer
`imageOrigin` in line, sample order when packing the parameters, and include the image halo
required by the sampling method. The packer accepts RPC `pixelInterpretation: 'point'`
(default, pixel centers) or `'area'` (pixel corners). Both map to the same tile-relative sample
centers before the warp coefficients are packed.

The destination and DEM affines map column and row to WGS84 longitude and latitude in
degrees on one continuous longitude branch. Both grids can omit CRS metadata. If declared,
both must resolve to WGS84 geographic degrees. EPSG:4326 and OGC:CRS84 are equivalent under
the affine’s longitude-first convention, even when the authority lists latitude first.
Supplementary geographic WKT or PROJJSON may accompany the resolved authority, including
WKT2 GEODCRS and GEODETICCRS with two ellipsoidal axes in degrees. Any explicit datum in
`spatialContext` must resolve to WGS84. Use a nonsingular affine. North- or south-going rows,
rotation and shear are accepted. Area grids use half-cell offsets when composing destination
centers into DEM index coordinates. Point-grid affines already describe the centers.

Declare `elevationVerticalDatum: 'ellipsoidal'` for calibrated DEM heights in ellipsoidal
meters. For orthometric heights in meters, pass the named datum and a `geoid` on the same
longitude branch with matching `sourceVerticalDatum`. Supply packed `[0, 0, N]` sample
triples with `N` equal to ellipsoidal minus orthometric height, and a uint32 validity view.
`GPUDatumGridTransform` interpolates the signed undulation using all four valid corners.
The RPC uses ellipsoidal height `h = H + N`. An invalid corner or a point outside the geoid
lattice invalidates the result. If the DEM band also declares a vertical datum, it must
match `elevationVerticalDatum`.

DEM sampling is bilinear. Image `method` is `nearest`, `bilinear` (default), or `cubic`
with the shared Keys filter. Zero-weight DEM and image taps are skipped. Any out-of-bounds,
masked, nodata or nonfinite participating tap invalidates the result. Cubic may overshoot and
requires participating calibrated magnitudes at most 2^122. Sampling uses strict stencil
support without edge clamping. Each destination cell has one caller-owned float32
`output.values` entry and one uint32 `output.validity` entry. Failure of DEM coverage,
datum coverage, RPC evaluation or image sampling writes NaN and zero validity. Use distinct
input and output buffers.

Pack exactly 149 float32 words with `getGPURasterOrthorectificationParameterValues`. Repack
earlier 145-word payloads. Add the contributor with `graph.add(contributor)`, then compile
and submit the graph. Update buffer contents for replay. Repack the entire payload when
changing the camera, image origin, source pixel convention or affine at fixed grid shapes.
Keep band descriptors, datum lattice and binding layouts fixed for the compiled graph.

The host composes the affine and local RPC frame in binary64 from one validated snapshot of
the camera. The geoid stage uses split first-center and affine-step words for geographic
evaluation near decimal lattice boundaries. Use local tiles for subpixel work. Precision
also depends on affine conditioning, DEM precision, image tile size and camera coefficients.
Split any destination spanning an RPC longitude branch cut into separate grids. Projected
ground grids, occlusion correction, automatic grid selection and camera fitting remain open.

The destination and geoid grids allow up to 11,184,789 cells each. Image and DEM axes allow
up to 2^24 cells and each band allows up to 33,554,368 cells. Device buffer, binding and
conversion-dispatch limits may be lower. Both input conversions and the final binding count
are checked before scratch is declared. The orthometric path uses four graph-owned 12-byte
position planes and one 4-byte datum status plane per destination cell. Band conversion may
add two 4-byte planes per converted input cell. The final pass uses seven or eight storage
bindings, up to four DEM taps, the fixed RPC00B expansion and up to sixteen image taps
per destination cell.

### Synthetic fixture provenance

The tilted-camera and sloped-DEM fixture records six GDAL 3.12.4 `GDALWarp` results with
`gdalwarp -rpc -to RPC_DEM=...` options and Rasterio 1.5.1 in-memory GeoTIFFs. The signed
fixture adds 12 m to the DEM supplied to GDAL. The GPU route starts from the original
DEM and a synthetic +12 m geoid grid. GDAL values cover the common interpolation support and
outside-image cases. An independent binary64 camera and stencil reference covers the strict
edge and missing-tap rules. The implementation uses repository and published luma.gl
components. The cuGeo orthorectification capability informed scope.
[GDAL RPC transformer options](https://gdal.org/en/stable/api/gdal_alg.html) · [NOAA height convention](https://geodesy.noaa.gov/GEOID/GPSonBM96/gpsbms.html)

{/* lens:GPURasterOrthorectification */}

{/* parameters: GPURasterOrthorectification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterOrthorectification` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterOrthorectification`.

- Packer: `getGPURasterOrthorectificationParameterValues(options)`, writes `GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH` `float32` values.

Parameter-buffer settings packed by `getGPURasterOrthorectificationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `pixelInterpretation` (optional) | `'area' \| 'point'` | 'point' gives pixel-center indices. 'area' gives GDAL's pixel-corner coordinates. |
| `imageOrigin` (optional) | `RPC00BLineSample` | Full-image integer indices of the first tile pixel, in line/sample order. Defaults to [0, 0]. |
| `denominatorTolerance` (optional) | `number` | An axis fails when \|denominator\| <= tolerance * sum(abs(denominator terms)). Defaults to 1e-6. The GPU also rejects denominators within its float32 roundoff bound, even when the requested tolerance is zero. |
| `model` | `RPC00BModel` | - |
| `elevationGrid` | `GPURasterMetadata` | - |
| `destinationGrid` | `GPURasterMetadata` | - |

{/* /parameters */}

## `GPURasterBandCalibration`

Materialize dimensionless reflectance and per-cell validity on the input grid. Check native
nodata and any source validity flag before scaling. A nonzero validity flag admits the source
sample. Invalid cells publish quiet NaN and validity zero. Finite negative, zero and
above-one reflectance remains valid when the source flags and nodata value admit it.

### `GPURasterBandCalibration` parameters

Import `GPURasterBandCalibration` from `@luma-contributors/analysis/raster-analysis`.

| Prop | Type | Meaning |
| --- | --- | --- |
| `grid` | `GPURasterMetadata` | Original grid. The output preserves its row order, affine and CRS. |
| `input` | `GPURasterBand` | One buffer-backed or sampleable texture band, with optional packed validity and native nodata. |
| `encoding` | `GPURasterBandCalibrationEncoding` | The radiometric encoding of the samples actually stored. |
| `output` | `GPURasterBandCalibrationOutput` | Caller-owned packed `float32` values, `uint32` validity and optional one-row `uint32` `status.invalidCount`. |
| `id` (optional) | `string` | Graph contributor ID. Defaults to `raster-band-calibration`. |

| `encoding.kind` | Stored samples | Conversion |
| --- | --- | --- |
| `'sentinel-2-l2a-dn'` | Original Sentinel-2 L2A SAFE DN in `uint32`. Supply `processingBaseline` in `NN.NN` form. | Zero DN is nodata. Before `04.00`, divide by 10,000. From `04.00` onward, subtract 1,000 in the DN domain before applying the reciprocal quantification. DN 1,000 then gives valid zero reflectance. |
| `'asset-scale-offset'` | Native `uint32`, `sint32` or `float32` samples with explicit `input.scale` and `input.offset` that round to finite float32. | Apply the asset's `raw * scale + offset` once. Supply its native nodata value, including `noDataValue: 0` for Sentinel-derived assets that reserve zero DN. |
| `'harmonized-reflectance'` | Already decoded `float32` reflectance. | Identity calibration. Source validity, native nodata and nonfinite samples still determine validity. |

Raw SAFE and harmonized modes accept omitted or identity scale and offset metadata. Use asset
mode with the actual stored coefficients for provider-shifted DN or product-specific coefficients.
The processing baseline alone cannot tell whether a provider has already applied the BOA offset.
[Copernicus Sentinel-2 L2A product guidance](https://sentiwiki.copernicus.eu/web/s2-products)

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPURasterBandCalibration,
  type GPURasterBandCalibrationProps
} from '@luma-contributors/analysis/raster-analysis';

declare const graph: GPUCommandGraph;
declare const bands: Pick<GPURasterBandCalibrationProps, 'grid' | 'input' | 'output'>;

const calibration = new GPURasterBandCalibration({
  ...bands,
  encoding: {kind: 'sentinel-2-l2a-dn', processingBaseline: '04.00'}
});
graph.add(calibration);
```

Pass `calibration.outputBand` to `GPURasterNBR`, `GPURasterEVI` or a
`GPURasterMosaicSource.bands` array on the matching grid. The band keeps the source band ID and
borrows the caller's values and validity views. It carries no source scale, offset or raw nodata
sentinel, so the next stage reads the published reflectance directly. `calibration.grid` captures
the source grid. The Sentinel-2 showcase composes calibration with masking, alignment, indices and
a mosaic. Its **Copy computation record** action includes effective coefficients, source windows,
graph node IDs and the Copernicus attribution. [Sentinel-2 showcase source](https://github.com/visgl/luma-contributors/tree/master/examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a)

### Limits

Both storage routes require an invertible affine and a nonnegative integer overview level if
supplied. The grid has positive dimensions and at most 4,294,967,295 cells. Each packed buffer
view has exactly `width * height` elements except the optional one-element invalid count. A
texture view's sampled dimensions must match the grid. Nonzero aligned buffer offsets are
supported. Device storage, sampleable texture and dispatch limits also apply. Construction fixes
grid and band metadata, encoding and view bindings. Replay can replace samples and flags in the
captured input views.

Conversion uses one node, with an extra in-place gain node for raw `04.00` and later textures.
Requesting the invalid count adds two nodes. Work and output bytes scale linearly with cell count,
with no raster-sized scratch. Asset calibration requires finite float32 multiply and add
intermediates. Float32 nodata matches the stored float32 value exactly. Integer assets subtract a
native integer origin before conversion to float32. Float32 assets use a representable float32
origin where cancellation can occur. The residual at the origin uses the original metadata in
binary64 before rounding for the GPU. With scale `0.0001` and offset `-0.1`, both asset input
formats used by the Sentinel fixture (`uint32` and `float32`) publish exactly zero for DN 1,000.

{/* lens:GPURasterBandCalibration */}

## `GPURasterMosaic`

Use `GPURasterReprojection` or `GPURasterTileReprojection` to resample each scene to the same
target grid before calling `graph.add(new GPURasterMosaic(props))`. For tiled scenes,
`GPURasterTileReprojection` assembles tiles on their source lattice and samples the assembly
onto the destination grid. Preserve the resulting affine, row order and validity in the mosaic inputs.

Pass the same ordered set of continuous bands for every source. Supply a nonzero clear `mask`
where a scene can contribute and zero for cloud or shadow. A source contributes only inside
its half-open `pixelBounds` and where every calibrated band is finite and valid.

| `rule.kind` | Selection |
| --- | --- |
| `first-valid` | First eligible source in input order. |
| `highest-quality` | Largest finite, valid calibrated score from each source's `quality` band. |
| `closest-date` | Closest finite source date to `targetDate`, comparing the exact encoded float32 ticks in the same epoch and unit. |
| `median` | Componentwise median across eligible sources. An even count uses the average of the middle pair. |

Ranking ties go to the lowest source index. The crisp seam map in `output.sourceIndex` is
preserved through feathering. For a median it identifies the first eligible source equal to
either middle first-band value. Cells without an eligible source have `output.validity` zero,
NaN in every output band and source index `GPU_RASTER_MOSAIC_NO_SOURCE` (`0xffffffff`).
In closest-date mode, `rule.dates` holds one packed date per source and `rule.temporalContext`
declares the shared epoch and unit.

Pack the live settings with `getGPURasterMosaicParameterValues(grid, sourceCount, settings)`.
The float32 view has `GPU_RASTER_MOSAIC_PARAMETER_LENGTH` words. Omitted footprint bounds cover
the entire grid, and zero `featherWidth` disables blending. A positive width enables blending
where an eligible source edge is within that distance of the pixel center. The operation
normalizes all eligible sources' clamped distance ramps and falls back to the crisp value when
their sum is zero. Supply an `edgeDistance` band for irregular footprints or holes. Invalid or
negative supplied distances have zero weight. Widths and distances are in target-grid pixels.

To balance scenes, set `balance: true` and provide `output.balance`. The reference defaults to
source zero. For each source and band the fit uses direct clear, valid overlap with that reference.
The operation accumulates anchored, power-of-two-scaled float32 moments in fixed-order tiles and
evaluates residuals for the published correction. Each fit row `sourceIndex * bandCount + bandIndex`
has two consecutive float32 coefficients (gain, offset), a uint32 overlap count, a float32 RMS
residual and a uint32 status. The reference's identity fit reports its own valid pixel count.

| Fit status | Meaning |
| --- | --- |
| `0` | Successful fit or the identity reference. |
| `1` | Fewer valid overlap pixels than `minimumOverlapCount` (default 2). |
| `2` | Predictor scatter is zero at float32 precision. |
| `3` | Unrepresentable gain, offset, overlap correction or RMS, or an invalid reference or overlap threshold written directly to the parameter view. A nonzero gain that rounds to zero is unrepresentable. |

Refused fits publish identity coefficients and a NaN residual while retaining the overlap count.
The mosaic applies corrections before selection and blending. A correction outside finite float32
range excludes the whole source observation at that pixel. The affine, source and band counts and
order, rule kind, date context, balancing mode and optional bindings are fixed on construction.
Replay can change borrowed buffer and texture contents, including the packed settings.
The caller owns all input and output views. The graph owns scratch. Output band, validity and
source-index views can have extra capacity, and their trailing words stay untouched.

The operation accepts 1–16 sources and 1–16 continuous bands per source, up to 16,777,216 cells,
and at most 4,294,967,295 packed source-band cells before device limits. The fitted-reduction
dispatch also needs a uint32 index after padding to 64-lane tiles. Scratch and aligned views
are subject to the device's storage and allocation limits. Calibrated and texture-band conversion
uses published 8-by-8 passes subject to device dispatch limits.

### Numerical limits

- Very small relative feather weights can round or flush to zero before multiplication by
  a band value. A finite contribution can therefore be lost across an extreme dynamic range.
- Near-cancelling radiometric corrections can lose low bits. Separate and fused multiply-add
  evaluation can differ across backends. For gain `1 + 2^-23`, offset `-2^46` and a source-only
  pixel value of `2^46 - 2^23`, the corrected value can be `-1` or `0`.
  Float32 significands can also lose fit sensitivity across very large ranges.

{/* lens:GPURasterMosaic */}

{/* parameters: GPURasterMosaic generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterMosaic` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterMosaic`.

- Packer: `getGPURasterMosaicParameterValues(grid, sourceCount, settings?)`, writes `GPU_RASTER_MOSAIC_PARAMETER_LENGTH` `float32` values.
  - `grid` (`Pick<GPURasterMetadata, 'width' | 'height'>`)
  - `sourceCount` (`number`)

Parameter-buffer settings packed by `getGPURasterMosaicParameterValues`:

| Field | Type | Description |
|---|---|---|
| `featherWidth` (optional) | `number` | Target-grid pixels. Zero disables feathering. Default 0. |
| `targetDate` (optional) | `number` | Target date in ticks relative to the acquisition dates' epoch. Default 0. |
| `minimumOverlapCount` (optional) | `number` | Valid common pixels required per nonreference fit, in [2, 16777216]. Default 2. |
| `referenceSourceIndex` (optional) | `number` | Zero-based index of the scene that defines the radiometric scale. Default 0. |
| `pixelBounds` (optional) | `readonly (readonly [number, number, number, number])[]` | Half-open [left, top, right, bottom] per source. Unspecified entries cover the whole grid. |

{/* /parameters */}

## `GPURasterTopographicCorrection`

Apply local solar illumination correction to one aligned band of unitless reflectance per
instance. Pass slope and downslope aspect from `GPUTerrainDerivatives` with
`slopeUnits: 'degrees'`. Use the terrain producer's ground cell-size mode for the DEM.
Pass geometric solar azimuth and altitude from `GPUSolarPosition` with `refraction: false`.
Use one row for both solar angles for scene-wide sun, or one row per cell for both angles.
Slope is in [0°, 90°] and altitude is in [−90°, 90°]. Aspect and solar azimuth are
clockwise bearings in [0°, 360°) and must use the same north reference. A flat slope may
use aspect −1. Align grid north to the solar bearing frame on rotated or projected grids.

Let `horizontal = sin(altitude)` and
`local = cos(slope) * horizontal + sin(slope) * cos(altitude) * cos(azimuth - aspect)`,
with angles converted to radians. For a usable cell the result is
`reflectance * (horizontal + C) / (local + C)`. Zero C gives cosine correction.
For C-correction, supply a band-specific intercept-to-slope ratio that is finite in
float32. A signed C is accepted when the magnitude of the shifted denominator exceeds
`minimumCosine`. Corrected reflectance can be negative or greater than one. Supply a
cast-shadow mask on the source band to exclude occlusion by distant terrain.

The input band mask and exact raw nodata apply before calibration. A nonzero optional
`terrain.validity` word marks a usable terrain sample. The outputs are caller-owned packed
views with one row per pixel. Inspect the status word using
`GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS`. More than one bit can be set.

| Output | Meaning |
| --- | --- |
| `incidenceCosine` | Signed float32 local incidence in [−1, 1] wherever the terrain and sun angles are usable, including shadow, grazing and missing reflectance. Invalid geometry yields NaN. |
| `values` | Corrected float32 reflectance, or NaN at an invalid pixel. |
| `validity` | uint32 one for a usable correction and zero otherwise. |
| `status` | uint32 bitmask. Zero indicates a usable correction. |

| Bit | Meaning |
| --- | --- |
| `invalidGeometry` (1) | Terrain is masked or a required angle is missing or outside its range. |
| `shadow` (2) | The sun is below the horizon or local incidence is below the negative cutoff. Night is reported even with missing terrain. |
| `grazing` (4) | With usable geometry and the sun on or above the horizon, the local cosine magnitude or horizontal cosine is at or below the cutoff. |
| `invalidParameters` (8) | C is nonfinite or the packed cutoff is out of range. |
| `invalidReflectance` (16) | The input is masked, nodata or nonfinite before or after calibration. |
| `undefinedCorrection` (32) | The shifted denominator is too small, or the corrected magnitude is unsafe in float32. |

Shadow and grazing use the unshifted cosines. The GPU reduces bearing differences to
the shortest arc and folds angles into [0°, 45°] for float32 polynomial evaluation.
Classification near a cutoff is sensitive to float32 rounding. The amplified-product
guard leaves a small margin below the maximum finite float32 for division rounding.

The grid cell count must fit uint32. Packed bindings and backing allocations must fit
device limits. Direct float32 buffer input with identity calibration and no raw nodata
uses two passes and one scratch word per pixel. Other supported scalar buffers and
sampleable textures use one additional calibration or gather pass and two additional
scratch words per pixel. The conversion dispatch also has device-specific axis limits.
Each dispatch uses at most eight storage bindings. Writable byte ranges must be
disjoint from other inputs and outputs. Disjoint ranges can share a backing buffer
when their read and write bindings are in separate passes.

Add each band with a distinct contributor ID and place producers before their consumers.
`correctedBand` borrows the published value and validity views for a consumer such as
`GPURasterSAVI` or `GPURasterMosaic`. Write new angles and packed settings to the existing
buffers to replay the graph.

{/* lens:GPURasterTopographicCorrection */}

### `GPURasterTopographicCorrectionOperation`

For a named `GPUGraph` operation, bind one packed buffer band, the terrain and sun views,
the packed settings, and all four output views by logical value name. The operation
allocates one row per pixel for each output. Use the direct contributor for texture-backed
input or to borrow its `correctedBand` property.

{/* parameters: GPURasterTopographicCorrection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterTopographicCorrection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterTopographicCorrection`.

- Packer: `getGPURasterTopographicCorrectionParameterValues(settings?)`, writes `GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPURasterTopographicCorrectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cCoefficient` (optional) | `number` | Finite band-specific C (regression intercept divided by slope). Zero selects cosine correction. |
| `minimumCosine` (optional) | `number` | Minimum usable cosine. Defaults to 0.0001 and must be in [1e-6, 1) after float32 rounding. |

{/* /parameters */}

## `addRasterStackAlignmentRecipe`

Import `addRasterStackAlignmentRecipe` and `getGPURasterStackAlignmentPixelBounds`
from `@luma-contributors/analysis/raster-analysis`. Add the recipe to a caller-owned graph
to put an ordered set of resident raster bands on one destination grid before compositing.

Continuous measurements use strict bilinear by default. Every nonzero-weight tap must be
valid. The GDAL 3.12.4 bilinear fixture includes a masked tap for which GDAL still returns a
value and the recipe marks the sample invalid. With `method: 'average'`, the recipe uses a
published overview on a shared integer lattice or a covered-area mean on supported off-lattice
grids. Categorical bands use native integer mode by default, with ties choosing the smallest
label. Use `method: 'nearest'` for upsampling, off-lattice grids or reprojection.

Choose `kind: 'total'` for extensive measurements. Each valid source-cell total is distributed
by the fraction of its area overlapping each destination cell. Average and total require
`cellSizeMode: 'uniform'`, so overlap is measured in square grid units, including square degrees
for a geographic affine. Use a suitable planar grid when fractions must represent physical area.
Conservative routes require same-CRS, axis-aligned area grids with matching axis directions.
Positive overlaps are retained at exact rational or 2⁻³² source-cell fixed-point precision.
Windowing and clipping operate on the destination after remapping and can reduce the retained total.

{/* lens:addRasterStackAlignmentRecipe */}

### Parameters

| Field | Description |
|---|---|
| `destinationGrid` | Output dimensions, affine, pixel interpretation and CRS metadata. |
| `bands` | Ordered source grids, packed bands, kinds and methods. Float32, uint32 and sint32 measurements apply scale and offset once after native validity and nodata checks. Categorical bands require identity calibration and preserve uint32 or sint32 labels. |
| `pixelBounds` | Optional packed uint32 `[left, top, right, bottom)` in destination pixels. Use `getGPURasterStackAlignmentPixelBounds(destinationGrid, bounds)` to validate and pack the edges. Write new words before submission to move the window. Invalid bounds invalidate the entire destination. |
| `clip` | Optional destination-aligned polygon zone rows. `0xffffffff` means outside and row zero is a valid feature. Forward the rasterizer's `status.overflow` to invalidate incomplete rasterizations. |
| `output.bands` | One destination per input. Each needs packed values, packed uint32 validity and a one-word uint32 `status.invalidCount`. Give each writable view a separate buffer disjoint from input buffers. Use `id` to distinguish repeated source-local band IDs. |

Each submission writes the full destination prefix, including invalid padding. Measurements
publish calibrated float32 values. Invalid floats are NaN and invalid integer words are all ones.
Use validity to distinguish missing cells from valid values. `result.outputs.grid` and
`result.outputs.bands` can be passed to `GPURaster`. The returned band views retain the caller's
byte offsets and describe exactly the destination grid, leaving spare capacity untouched.
Conservative routes also return graph-owned pre-clip `coveredArea` and `rowStatus` views.
Status codes are 0 for a usable result, 1 for no usable overlap at remapper precision and 2 for
nonfinite arithmetic. Destroy the compiled graph before calling `result.destroy()` to release
reprojection parameter buffers.

Limits are 128 bands, 2²⁴ cells per axis, and a uint32-addressable cell count, subject to device
storage and dispatch limits. Cross-CRS bilinear and nearest need a caller-supplied compiled
destination-to-source inverse projection. Projected area grids allow at most 2²³ cells per axis,
and float32 projection input error must stay below half a destination pixel. Aligned overview
scales range from 1 to 8 per axis. A continuous overview footprint's sum of absolute calibrated
samples must fit in float32. Nonfinite accumulation invalidates the result and increments
`invalidCount`. Conservative remapping admits at most 256 candidate source cells per destination
cell.

## Conservative remapping (RS03)

`GPURasterConservativeRemapping` takes axis-aligned Cartesian source and destination grids, each with positive spacing and a lower-left corner origin. Source values are row-major. The GPU generates rectangular overlap areas in bounded graph scratch and accumulates them per destination cell. Each destination may examine at most `MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS` (256) source candidates. Unsupported ratios fail at construction.

For each axis, the planner computes the spacing ratio and relative origin offset in source-cell units using host double precision. It prefers an exact common denominator of at most 4096 when the resulting integer edges fit the signed 32-bit range. A tolerance in source-cell units also recovers intended alignments for decimal spacings such as `0.1` into `0.3`. Translating both grids leaves the weights unchanged when the represented relative offset is preserved. In the rational plan, every edge is an integer number of units, so a destination cell assigns zero weight to source cells it only touches. Otherwise, the plan uses whole cells plus a `2^-32` fraction. Those fixed-point edge positions are within `(destination axis cell count + 1) * 2^-33` source cells of the positions defined by the binary64 ratio and offset. The plan drops overlaps of at most `max(1e-6 of the smaller cell, destination axis cell count * 2^-31)` source cells. Overlap areas and the accumulated value use float32.

Construction captures both grids, the normalization and weight modes, and the view bindings. The `props` property exposes the read-only snapshot. To change these settings or bind different views, construct a new contributor. The contents of the captured source values and mask views can change between executions.

`normalization` is required:

- `destination-area`: divide the valid overlap-weighted sum by the full destination cell area. Uncovered and invalid source area contribute zero to the numerator.
- `covered-area`: divide by valid covered area, preserving a constant intensive field on partially covered cells.
- `extensive`: treat values as source-cell totals and redistribute the fraction of each source cell's area.

`output.values`, `output.coveredArea` and `output.status` have one row per destination cell. Status is 0 for a finite result, 1 for no valid overlap, or 2 for nonfinite arithmetic. A dynamic `mask` buffer and nonfinite input values exclude observations from both numerator and covered area. By default geometry weights are graph-owned scratch rebuilt each execution. To retain them, supply `preparedWeights: {indices, areas}` with packed uint32/float32 views, each of length `destination.width * destination.height * stride`, where `stride = (ceil(destination.spacing[0]/source.spacing[0])+1) * (ceil(destination.spacing[1]/source.spacing[1])+1)`. `weightMode: 'prepare'` writes them and applies the current values. After that graph submission completes, import the same caller-owned buffers into another graph and use `weightMode: 'reuse'`: this emits only the sparse accumulation kernel. Both grids, ordering, stride and area units must remain identical; rebuild after geometry changes. Observation values, finite filtering and masks are reread on every application, so QA changes do not invalidate geometry weights. No hidden cache, preparation submission or CPU readback occurs. Curvilinear grids, spherical areas and geographic reprojection are outside this operator.


For per-cell source corners, use [curvilinear conservative remapping](#gpurastercurvilinearconservativeremapping).

## `GPURasterCurvilinearConservativeRemapping`

Import `GPURasterCurvilinearConservativeRemapping` from
`@luma-contributors/analysis/raster-analysis` and add it with `graph.add(producer)`. It maps
a row-major scalar field on curvilinear quadrilaterals to a rectilinear Cartesian grid.
Provide four cyclic `float32x2` corners per source cell. Either winding works, including for
concave simple quadrilaterals of positive area. Convert a world corner `(x, y)` to
`((x - originX) / spacingX, (y - originY) / spacingY)` before packing it. Destination
`origin` is the lower-left cell edge and both spacings are positive. The destination affine
defines the coordinate frame and output row order, increasing y by row. Each normalized
corner coordinate must be finite and within ±4,194,304. Use local windows where float32
coordinates cannot resolve source edges. Supply disjoint source interiors for union coverage.

`spatialContext` defaults to native planar coordinates. An explicit context must use a
native planar area metric. Supply a one-word `float32` `parameters` view with the positive
normal physical area of a destination cell. Pack it with
`getGPURasterCurvilinearConservativeRemappingParameterValues(destination)`. Writing a new
parameter updates the scale of `output.coveredArea` on replay. Corners and bounds stay in the
same destination cell frame.

The GPU indexes source bounds, splits each candidate quad along an interior diagonal, and
clips the two triangles to the destination cell. Exact orientation over represented
coordinates classifies the diagonal and rejects boundary-only contact. Determinants are accumulated
exactly over the represented clipped vertices. Clipping intersections, rounded areas and
application use float32. This implements the first-order area-weight formula of
[Jones (1999)](https://journals.ametsoc.org/view/journals/mwre/127/9/1520-0493_1999_127_2204_fasocr_2.0.co_2.xml)
for constant source-cell values and straight planar edges. Spherical area, CRS conversion and
higher-order reconstruction are outside its scope.

- `destination-area` divides the overlap-weighted sum by the full destination cell area.
- `covered-area` divides the overlap-weighted sum by valid covered area.
- `extensive` redistributes a source total by the fraction of that source cell that overlaps.

Nonfinite values and zero `mask` words contribute to neither the numerator nor covered area.
The three output views have one row per destination cell. `output.coveredArea` is in squared
destination coordinate units. Decode `output.status` with `GPU_RASTER_CURVILINEAR_REMAP_STATUS`.

| Code | Meaning |
| --- | --- |
| 0 | Finite value and covered area. |
| 1 | No valid overlap. Value is NaN and covered area is zero. |
| 2 | Arithmetic outside the supported range. Value is NaN and covered area is retained when it is safely representable. |
| 3 | Candidate or BVH visit budget exhausted. Value and covered area are NaN. |
| 4 | Invalid source geometry. Preparation withholds all destination values and covered areas. |

Exact predicates accept normal float32 coordinates and zero. Unsupported determinant exponents
and unrepresentable positive-overlap metrics can produce status 2. Potentially subnormal
products or intermediate signed-sum overflow can produce status 2 even when the final result
would fit.

`maximumCandidates` defaults to 16 and accepts 1–256. It caps the positive overlaps and sets
the weight stride per destination. `maximumNodeVisits` defaults to 4,096 and accepts
1–4,096. Broad or spatially disordered cells can exhaust it even when few cells overlap.
The source cell count and each destination axis are capped at 1,048,576. The destination
cell count times the stride is capped at 2^30 rows, subject to device binding limits.

By default the graph prepares weights in scratch each execution. For retention, bind
caller-owned `preparedWeights.indices` (`uint32`) and `preparedWeights.areas`
(`float32x2`) with destination cell count times stride rows, and `preparedWeights.status`
(`uint32x2`) with destination cell count rows. Each area row is
`[overlap / destinationArea, overlap / sourceArea]`. Each status row is
`[livePrefixLength, geometryCode]`. Only the prefix of each destination's weights is readable.
After the prepare graph completes, import those same buffers with `weightMode: 'reuse'` and
the same source row order, normalized grid geometry and stride. Reuse needs no corners.
Values, mask, normalization and the physical area scale can differ. Prepare again whenever
geometry in the destination cell frame changes.

{/* lens:GPURasterCurvilinearConservativeRemapping */}

{/* parameters: GPURasterCurvilinearConservativeRemapping generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterCurvilinearConservativeRemapping` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterCurvilinearConservativeRemapping`.

- Packer: `getGPURasterCurvilinearConservativeRemappingParameterValues(destination)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPURasterCurvilinearConservativeRemappingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `spacing` | `readonly [number, number]` | - |

{/* /parameters */}

## GLCM texture (RS04)

`GPURasterTexture` processes one supplied integer `offset` direction at a time. It quantizes to 2–32 levels using a supplied finite increasing `range`, clamps out-of-range values, and builds a private histogram for a square window with radius 1–8. Both endpoints must be inside the clipped window and pass the per-cell `mask` and finite-value checks. Symmetric mode inserts the reverse pair too, including diagonal pairs, and `pairCount` includes those reverse insertions.

Construction captures the grid, quantization settings, window settings, and view bindings. To change the number of levels, range, radius, offset, or symmetry setting, create a new contributor.

`features` has seven floats per cell: contrast, dissimilarity, homogeneity, angular second moment, energy, correlation and natural-log entropy. All properties use normalized pair frequencies. Correlation is 1 when either marginal variance is effectively zero; no pairs produces seven NaNs. `requiredHalo` equals the radius because no pair endpoint outside the window is read. Evaluate on a halo-expanded source and retain only core outputs to avoid tile seams. Multiple directions are separate calls; there is no implicit direction averaging.
Range endpoints must remain finite, strictly increasing and have a finite positive span after
float32 conversion. The captured float32 endpoints define equally spaced internal boundaries,
computed on the host and rounded upward to the smallest float32 value at least as large as each
boundary. The shader compares each sample directly against these boundaries: equality enters the upper bin.
Values outside the range clamp to the first or last bin; the high endpoint belongs to the last bin.
Distinct host endpoints that collapse in float32 are rejected. No shader quotient determines a bin.

For range `[0, 25]` and five levels, boundaries are `[5, 10, 15, 20]`; samples `[0, 5]`
occupy bins `[0, 1]`, giving contrast 1 for their pair. With four levels and host range
`[10000000.49, 10000002.51]`, the captured endpoints are `[10000000, 10000003]`.
The three upward-rounded boundaries are `[10000001, 10000002, 10000003]`; samples
`[10000000, 10000002]` occupy bins `[0, 2]`, giving contrast 4. Both examples use a two-cell
row, radius 1 and offset `[1, 0]`, so each cell's window contains that one directed pair.

Range `[0, 77]` with 11 levels has boundaries at exact multiples of 7. Samples `[56, 63]`
land on boundaries and enter bins `[8, 9]`. In the same two-cell setup, their single directed
pair gives contrast `(9 - 8)^2 = 1` in both cells' windows.

## `GPURasterStructureTensor`

Import `GPURasterStructureTensor` from `@luma-contributors/analysis/raster-analysis`. Pass one
scalar `input` band backed by a packed buffer or sampled texture, its `grid`, packed `parameters`,
and caller-owned `output` views. Submit it with `graph.add(new GPURasterStructureTensor(props))`.
Use `getGPURasterStructureTensorParameterValues(settings, grid)` with a six-word float32
`GPUParameterBuffer`. The packer writes the four coefficients of the inverse transpose of the
affine's linear basis, followed by `harrisK` (default 0.05) and `minimumResponse` (default 0).
Repack for the active affine when replaying. The grid shape, band metadata, stencil, integration
scale, boundary mode, corner window and response, and view shapes are fixed at construction.

The default `gradientOperator: 'sobel'` uses raw weights, so a unit interior pixel ramp yields a
derivative of eight. `'central-difference'` yields one. Paired taps subtract native samples before
multiplying by the band's scale. The additive calibration offset cancels. Integer nodata comparison
and sample subtraction use the native integer domain. The inverse transpose transforms the two
pixel derivatives into a world-space gradient before its outer product. Rotation, shear, unequal
pixel sizes and reversed axes are supported in native planar units.

Gaussian integration is separable with radius `floor(4 * integrationSigma + 0.5)`. The default
sigma is one pixel and zero gives pointwise products. `'reflect'` repeats the edge sample at
reflection and `'nearest'` clamps. A valid center needs both derivatives, including every nonzero
stencil tap. Unusable neighbor gradients contribute no weight. One normalization after both
Gaussian passes gives a shared two-dimensional masked denominator.

| Dense output | Format | Meaning |
| --- | --- | --- |
| `tensor` | `float32x3` | Packed `[Axx, Axy, Ayy]` in the world x/y basis. |
| `eigenvalues` | `float32x2` | `[largest, smallest]`. The smallest is the Shi–Tomasi response. |
| `coherence` | `float32` | Eigenvalue gap divided by the trace, or zero for a zero tensor. |
| `orientation` | `float32` | Principal gradient axis in radians from world +x toward +y, modulo π. |
| `harrisResponse` | `float32` | Determinant of the tensor minus `harrisK * trace²`. |
| `validity` | `uint32` | One for a usable cell. Zero accompanies NaNs in the dense float views. |

All dense views retain the input affine and row order and have one row per cell. Use a separate
buffer for every writable view, disjoint from the inputs. Orientation lies in [−π/2, π/2], with +π/2
for a vertical axis and zero for an exactly isotropic tensor. A zero integration radius uses the
rank-one identities for a zero determinant and smallest eigenvalue. Constant valid fields publish
finite zeros. The encoded affine basis must remain finite and nonsingular. An invalid basis
invalidates every cell and clears corner status. Dense results outside the float32 range are invalid.

With `output.corners`, select `'harris'` (default) or `'shi-tomasi'` as `cornerResponse`. A peak
must exceed `minimumResponse` and win within a clipped square of radius `cornerSuppressionRadius`
(default 1). For ties within the window, the earlier row-major cell wins. The compact `uint32` ID
list contains zero-based cell indices in row-major order. Its three one-row `uint32` status views
report `requiredCount` before truncation, `count` clamped to the list capacity, and `overflow` when
any peaks were dropped. Capacity zero still reports all three status words. The list tail is unspecified.

Grid axes range from 1 to 65,535 with at most 2³⁰ cells. The largest scratch binding uses 16 bytes
per cell, so a 128 MiB binding allows at most 8,388,608 cells. Gaussian sigma is 0–8, giving a maximum
radius of 32 pixels. Corner suppression radius is an integer from 0 to 8 pixels and corner capacity
ranges from zero to the cell count. `harrisK` is in [0, 1] and `minimumResponse` must be finite in
float32. An unsmoothed outer product outside float32 range invalidates every output that assigns it
positive Gaussian weight, even when the exact Gaussian average fits. Integrated Harris determinants
within the radius-dependent float32 rounding bound are treated as zero. Subnormal results follow the
device's float32 behavior.

On fully valid identity-affine inputs, compare the default Sobel route to scikit-image with
`order='rc'`, the same boundary mode and sigma, and calibrated physical intensities supplied as a
floating-point array. scikit-image rescales integer arrays before taking derivatives. Its
`[Arr, Arc, Acc]` maps to `[Ayy, Axy, Axx]`. For border comparisons, evaluate the Harris and
Shi–Tomasi formulas on the tensor produced with the same boundary mode.

{/* lens:GPURasterStructureTensor */}

### `GPURasterStructureTensorOperation`

Add the operation to a `GPUGraph` with logical names for a packed buffer band's `values`,
optional input `validity`, `parameters`, and each output view. Set `output.corners.capacity`
when binding a corner list. Dense layout, corner order and status meanings match the direct
contributor. Use the direct contributor for texture-backed bands.

{/* parameters: GPURasterStructureTensor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterStructureTensor` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterStructureTensor`.

- Packer: `getGPURasterStructureTensorParameterValues(settings, grid)`, writes `GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterStructureTensorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `harrisK` (optional) | `number` | Harris penalty in [0, 1]. Defaults to 0.05. |
| `minimumResponse` (optional) | `number` | Exclusive lower bound in the selected response's units. Defaults to 0. |

{/* /parameters */}

## Temporal stacks (RS06)

`GPURasterTemporal` accepts a cell-major regular-time stack of up to 256 slices, with optional **per-observation** QA. Nonfinite observations or zero QA are omitted without compressing original date indices.

`operation` selects `mean`, `minimum`, `maximum`, `median` or `savitzky-golay`. Composites write one result per cell. Extrema use the earliest original slice on ties. The median is the middle stable-sorted observation for odd counts, or the average of the two middle observations for even counts. `chosenSlice` reports the actual selected acquisition; means, even medians and smoothing write `0xffffffff`. `validCount` reports accepted observations per cell or fitting window.

Savitzky–Golay writes one result for every original observation. `windowLength` is odd, 3–15, no longer than the stack; `polynomialOrder` is 0–3 and less than the window length. `edgeMode: 'interp'` (default) shifts a full-width window inward at edges and evaluates the fitted polynomial at the target date; `'truncate'` clips the centered window. Missing observations trigger an actual QR refit on the remaining original time coordinates. Signed coefficients are never renormalized. Status is 0 for a fit, 1 for fewer than degree+1 valid samples, or 2 for rank/nonfinite failure. For composites, status is 0 or 1 for empty support. With `dateAxis` ([irregular date axis](./raster-time-series.md#irregular-date-axis)) the polynomial is fitted on real elapsed time across the same window of neighbouring acquisitions; without it the fit uses slot indices. Composites ignore the dates. There is no implicit resampling.

### NDVI to temporal mean

Date images concatenated as `[date0 cell0, date0 cell1, date1 cell0, date1 cell1]` are
period-major. `GPURasterTemporal` expects `[cell0 date0, cell0 date1, cell1 date0, cell1 date1]`.
Transpose both the values and their per-observation validity before reducing:

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPURasterNDVI, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {GPUCubeLayoutTranspose} from '@luma-contributors/analysis/dataframe-analysis';
import {GPURasterTemporal} from '@luma-contributors/analysis/raster-analysis';

declare const acquisitions: readonly [
  {nearInfrared: GPURasterBufferBand; red: GPURasterBufferBand},
  {nearInfrared: GPURasterBufferBand; red: GPURasterBufferBand}
];
// Each date has two cells (width 2, height 1); stack buffers have four rows.
declare const dateMajorNDVI: GraphDataView<'float32'>;
declare const dateMajorQA: GraphDataView<'uint32'>;
declare const cellMajorNDVI: GraphDataView<'float32'>;
declare const cellMajorQA: GraphDataView<'uint32'>;
// All four composite output ports have two rows, one per cell, in separate buffers.
declare const values: GraphDataView<'float32'>;
declare const validCount: GraphDataView<'uint32'>;
declare const chosenSlice: GraphDataView<'uint32'>;
declare const status: GraphDataView<'uint32'>;
declare const graph: GPUCommandGraph;
const cellCount = 2;
const sliceCount = 2;
acquisitions.forEach((bands, dateIndex) => {
  const output = graph.createDataView(dateMajorNDVI.buffer, {
    format: 'float32', length: cellCount,
    byteOffset: dateMajorNDVI.byteOffset + dateIndex * cellCount * 4
  });
  const outputValidity = graph.createDataView(dateMajorQA.buffer, {
    format: 'uint32', length: cellCount,
    byteOffset: dateMajorQA.byteOffset + dateIndex * cellCount * 4
  });
  new GPURasterNDVI({
    id: `ndvi-date-${dateIndex}`, width: 2, height: 1, ...bands, output, outputValidity
  }).addToGraph(graph);
});
graph.add(new GPUCubeLayoutTranspose({
  id: 'ndvi-layout', values: dateMajorNDVI, from: 'period-major',
  cellCount, periodCount: sliceCount, output: cellMajorNDVI
}));
graph.add(new GPUCubeLayoutTranspose({
  id: 'qa-layout', values: dateMajorQA, from: 'period-major',
  cellCount, periodCount: sliceCount, output: cellMajorQA
}));
graph.add(new GPURasterTemporal({
  cellCount, sliceCount, values: cellMajorNDVI, mask: cellMajorQA,
  operation: 'mean', output: {values, validCount, chosenSlice, status}
}));
```

For NIR `[1,3]`, red `[1,2]` on date 0 and NIR `[4,2]`, red `[1,0]` on date 1,
the date outputs are `[0,0.2]` and `[0.6,1]`. The transpose gives `[0,0.6,0.2,1]`, so
means are `[0.3,0.6]`, counts `[2,2]`, chosen slices `[0xffffffff,0xffffffff]` and status
`[0,0]` (within float32 tolerance for means). Reading the concatenation directly as cell-major
would instead produce the wrong means `[0.1,0.8]`.

Externally supplied cloud/QA flags must first intersect the source validity (or the NDVI validity)
and use the same period-major layout before the matching uint32 transpose. Zero means missing;
nonzero means usable. Texture acquisitions need the explicit gather or texture-capable zero-adjustment SAVI
route in [spectral indices](./spectral-indices.md). Keep all per-date views on the same graph;
do not import the same physical buffer separately for each date.

## Translation registration (RS07)

Registration captures options, grid metadata and the output map at construction. Later edits to
the caller's map cannot redirect checked output bindings; graph view identities are retained and
their buffer contents remain the per-execution inputs.

`GPURasterRegistration` defaults to `mode: 'periodic'`, computing unmasked phase correlation between finite scalar images. Both dimensions are powers of two from 2 to 2048. Graph-native FFT2D produces the spectra; normalized cross-power rejects DC and products at or below `max(1e-20, 1e-6 * maximumProductMagnitude)` so numerically empty spectral bins do not become arbitrary unit phases. An inverse FFT locates the integer peak, with the peak, the secondary peak and the spectral scale found by parallel two-pass argmax reductions (a 256-wide workgroup tree per group, then one workgroup folding the group maxima); the lowest cell index wins ties, as a serial strict-greater scan would. Input screening counts nonfinite and non-varying values with exact integer counting nodes. A separable localized inverse DFT refines the shift with spacing `1 / upsampleFactor` (integer 1–32, default 20).

`output.shift` is one `float32x2` **(column, row)** translation to apply to the moving image to align it with the reference. For example, an image shifted right by 1.25 pixels should return a column shift near -1.25. `output.peak` is the normalized refined correlation. Status is 0 for an accepted shift, 1 for flat/nonfinite input or an unusable common spectrum (including arithmetic overflow), or 2 for a nonadjacent competing peak within relative `ambiguityTolerance` (default `1e-4`); rejected shifts and peaks are NaN. Optional `output.secondPeakRatio` is one float32 scalar: the nonadjacent **coarse second/first peak ratio**, clamped to [0,1]. The second peak excludes the wrapped 3×3 neighborhood of the primary peak. A nonpositive second peak or no nonadjacent candidate gives zero; a tie gives one, including rejected ambiguous alignments. Invalid/flat input or no positive primary evidence gives NaN. It compares coarse peaks, not the refined `output.peak`. Neighbor comparisons use periodic distances. Wrap-equivalent shifts differ by the image dimensions.

`mode: 'masked-linear'` accepts arbitrary dimensions 2–512 and optional `referenceMask` / `movingMask` views. Nonfinite observations are also treated as missing. It pads each dimension to the next power of two covering the full linear correlation. Six FFT correlations compute paired count, each side's sum and sum of squares, and cross-products. The score is centered normalized cross-correlation over paired-valid support. Full-image valid means are subtracted before transformation to reduce cancellation. Local variances must exceed both `1e-12` and `1e-6` times the corresponding squared-value sum.

`maximumShift` bounds the integer column/row search, defaulting to the full linear range. `minimumOverlapCount` defaults to 3; `minimumOverlapFraction` defaults to 0.3 times the smaller whole-image valid count. Both support requirements must be met. `minimumCorrelation` defaults to zero. Nonadjacent score competition uses the same relative ambiguity tolerance. Optional `output.overlap` records the accepted refined pair count, or zero on failure. Masked status is 0 for accepted, 2 for ambiguity, and 3 for insufficient overlap, constant local support, or no score meeting the minimum. Nonfinite pixels are missing rather than invalidating an entire masked image. Masked mode also supports `output.secondPeakRatio`, using coarse NCC peaks outside the unwrapped 3×3 neighborhood. It returns NaN when no coarse score is accepted or the best score is nonpositive; otherwise the same clamped second/first convention applies, even for ambiguous alignment. The ratio describes coarse evidence even if subsequent bilinear refinement fails.

Masked refinement evaluates local shifts at spacing `1 / upsampleFactor` using **bilinear interpolation of moving values and centered paired moments**. Every interpolation corner with positive weight must be in the image and pass its mask; reference cells must pass theirs. There is no wrap, missing-weight renormalization or cross-gap interpolation. Subpixel support can therefore differ from integer support. `upsampleFactor: 1` returns the integer NCC maximum without refinement. Unlike the periodic mode's band-limited DFT refinement, masked refinement maximizes this explicit bilinear NCC objective; the two modes do not promise identical subpixel accuracy. Refined candidates remain inside `maximumShift`.

Window apodization and nonrigid alignment are not provided. The ambiguity diagnostic is an explicit peak rule, not a statistical confidence probability. Accuracy depends on image bandwidth, noise and repeated texture; refinement spacing alone is not a universal error guarantee.

Frequency-domain low/high/band-pass, Gaussian and paired-notch raster filtering is documented in [GPURasterSpectralFilter](./spectral-filter.md).

## `GPURasterDenseDisplacement`

Add `GPURasterDenseDisplacement` to a command graph with `graph.add(producer)`. Supply the common
`grid`, calibrated single-band buffer rasters `reference` and `moving`, and caller-owned `output`
views. The rasters must already share the input lattice. Each reference cell at `(row, column)`
maps to `(row + deltaRow, column + deltaColumn)` in the moving raster. Raster rows and the affine
follow the input grid. Use nonoverlapping output ranges in buffers separate from the inputs.
`output.confidence` and `output.validity` also need separate physical buffers. Band samples and
optional validity masks can change on replay.

Input bands accept packed `float32`, `uint32` or `sint32` values, optional validity masks and native
nodata. Calibration subtracts a shared intensity offset while preserving differences between band
offsets. Equal-scale integer pairs can subtract a shared raw origin before conversion to float32.

Each raster output has `grid.width * grid.height` row-major rows. Status views have one row each.

| Output | Format | Meaning |
| --- | --- | --- |
| `pixelDisplacement` | `float32x2` | `[deltaRow, deltaColumn]` in input-grid pixels. |
| `worldDisplacement` | `float32x2` | `[a * deltaColumn + b * deltaRow, d * deltaColumn + e * deltaRow]` for affine `[a, b, c, d, e, f]`. |
| `confidence` | `float32` | Smaller eigenvalue of the normalized local gradient normal matrix at the published flow, in squared calibrated intensity per squared pixel. Values above the float32 maximum saturate there. |
| `validity` | `uint32` | One when the frame is within range, the reference center and warped moving sample are valid, and affine displacement is finite. |
| `status.iterationCount` | `uint32` | Executed warps summed across levels, including rounds that detect convergence. |
| `status.converged` | `uint32` | One when the frame is within range and all processed levels met the update criterion. |
| `status.iterationLimitReached` | `uint32` | One when any processed level used its entire budget without meeting the update criterion. |

The grid affine must be invertible before and after packing its linear coefficients as float32.
The world output is a delta in the grid's coordinate units and includes negative row axes,
rotation and shear. Invalid cells publish NaN vectors and zero confidence. Finite textureless
cells have zero or near-zero confidence and their motion may be underconstrained. Confidence
measures local texture strength and its scale changes with band calibration.

- `radius` defaults to 7 and accepts integers from 1 to 15. Uniform integration uses width
  `2 * radius + 1`. Set `gaussian` to use sigma `(2 * radius + 1) / 4` and truncate at four
  sigma. Integration mirrors the raster edge and normalizes by usable support.
- `prefilter` defaults to false. It applies a componentwise 3×3 median with clamped neighbors
  before each warp.
- `maximumPyramidLevels` accepts integers from 1 to 10 and defaults to 10, including the
  original grid. The pyramid stops halving when either side is at most 32. The published
  `GPURasterGaussianBlur` smooths with sigma 2/3 and radius 3. Bilinear cell-center resizing
  halves each axis and rounds its length up. Flow expands with endpoint-aligned nearest
  sampling and scales each displacement component by its fine-to-coarse axis ratio.
- `maximumIterations` accepts integers from 0 to 64 and defaults to 10 per level. A zero budget
  publishes zero motion with finest-level diagnostics and an exhaustion flag. Budget-limited
  estimates remain available with their status.
- `parameters` is an optional packed five-word float32 `GPUParameterBuffer` view in the order
  `[tolerance, a, b, d, e]`. Initialize and update it with
  `getGPURasterDenseDisplacementParameterValues({tolerance, affine})`. Pass the active raster
  affine on replay if the grid's affine changes, including a change to pixel size. The packer
  defaults to the identity affine. Without a parameter view the contributor uses the
  construction grid affine. Tolerance defaults to 0.01 level pixels and accepts values in
  [0, 1]. A level stops when no cell changes either component by more than the tolerance.
  Raw finite tolerance words are clamped to the range and nonfinite words select the default.

The moving image is warped by bilinear interpolation with edge clamping. Missing corners
invalidate a sample when their interpolation weights are positive. Invalid gradients or
products are omitted from integration. The solver equilibrates the two axes and removes the
fitted dominant component for nearly parallel gradients before applying the absolute iLK
determinant cutoff. Local power-of-two scaling protects moment products. Confidence uses its own
gradient support, independent of the photometric right-hand side. Motion components are bounded
by the corresponding axis span at each level. Brightness changes, repeated patterns, occlusion
and large displacements can produce wrong estimates even when the update criterion is met.

### Known limits

The raster supports 2 to 16,384 cells per side and up to 4,194,304 cells total, subject to device
resource limits. Moment scratch uses 28 bytes per cell in each moment buffer. On a multilevel
pyramid a finite centered calibrated sample with magnitude above 2^127 in either input invalidates
the whole frame to guard the Gaussian tap sums. All validity and confidence words are zero,
both displacement vectors contain NaNs and convergence is zero. The iteration count and budget
flag describe the executed warps.

A common gradient exponent can erase the smaller eigenvalue when axis magnitudes differ greatly,
even when it is representable. For example, confidence can round to zero beside a 2^120 impulse
where the exact smaller eigenvalue is 1/36. Nonfinite affine arithmetic produces invalid output,
including cancellation cases where individual products overflow and the exact sum fits float32.

The headless tests compare GPU results with an independent float64 implementation on known
translations, spatially varying rotation and flat texture. The pinned scikit-image 0.24.0
float64 rotation fixture uses a 0.004-pixel tolerance. Whole-sample mirroring in the upstream
Gaussian blur gives a difference below 0.00157 pixels at the eight sampled cells.

{/* lens:GPURasterDenseDisplacement */}

{/* parameters: GPURasterDenseDisplacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterDenseDisplacement` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterDenseDisplacement`.

- Packer: `getGPURasterDenseDisplacementParameterValues({
  tolerance = DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,
  affine = [1, 0, 0, 0, 1, 0]
}?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPURasterDenseDisplacementParameterValues({
  tolerance = DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,
  affine = [1, 0, 0, 0, 1, 0]
}?)`:

| Field | Type | Description |
|---|---|---|
| `tolerance` (optional) | `number` | - |
| `affine` (optional) | `readonly [number, number, number, number, number, number]` | - |

{/* /parameters */}

## `GPURasterSimilarityRegistration`

Construct `GPURasterSimilarityRegistration` with the common reference `grid`, calibrated
`reference` and `moving` float32 buffer bands, named `tiles`, and caller-owned `output` views.
Add it with `graph.add(producer)`. Supply exact-length, 32-bit-aligned packed views. The graph
borrows the views and allocates its own transient scratch. Reuse one graph import per physical
buffer with disjoint writable ranges. Tile rows follow the supplied ID order. Tile bounds can
overlap and are expressed in reference pixel indices.

| Output | Format and rows | Meaning |
| --- | --- | --- |
| `transform` | `float32x4`, 1 | Scale, clockwise rotation in row-down radians in [−π, π), and post-rotation column and row shifts in pixels. |
| `affine` | `float32`, 6 | Moving pixel-to-world coefficients in `GPURasterMetadata.affine` order, using the original moving pixel coordinates and area/point convention. |
| `confidence` | `float32`, 1 | Winning refined spatial phase peak in [0, 1]. |
| `validity` | `uint32`, 1 | One for a usable global estimate. |
| `tiles.displacement` | `float32x2`, one per tile | Additional column and row shift in reference pixels. |
| `tiles.confidence` | `float32`, one per tile | Accepted tile phase peak in [0, 1]. |
| `tiles.overlap` | `uint32`, one per tile | Number of paired valid cells after the proposed local shift, or zero if no shift was proposed. |
| `tiles.residualError` | `float32`, one per tile | Sum of absolute calibrated differences divided by total paired absolute calibrated intensity, in [0, 1]. |
| `tiles.validity` | `uint32`, one per tile | One when the tile has sufficient phase confidence and nonwrapped paired support. |
| `status.approximation` | `uint32`, 1 | One when a sampled global fit is published. |
| `status.unresolvedCount` | `uint32`, 1 | Number of tiles without an accepted displacement. |
| `status.converged` | `uint32`, 1, required for the Gaussian route | One for a valid fit if the finest level met tolerance and no level exhausted its budget without meeting tolerance. |
| `status.iterationLimitReached` | `uint32`, 1, required for the Gaussian route | One for a valid fit if any level used its full refinement budget without meeting tolerance. The fit remains available. |

An indexed moving pixel center `p` maps to `C + scale * R(rotation) * (p - C) + shift` in the
reference, where `C = ((width - 1) / 2, (height - 1) / 2)`. The output affine composes that map
with the reference affine and adjusts the origin for the half-pixel offset of area grids. The
input affine must remain finite and nonsingular after float32 packing. Publication also checks the
rounded output affine and clears global validity if it is singular or nonfinite. Retain the relative
`transform` for subpixel precision at large world origins.

With `maximumPyramidLevels` omitted or set to one, the pipeline applies a positive-floor raised
cosine in normalized
raster coordinates. Published `GPUFFT2D` supplies the spectra for a high-pass-weighted 128 × 256
log-polar annulus covering a half turn. Periodic `GPURasterRegistration` fits the polar shift
and then the translation after each candidate derotation. If the direct fit has insufficient
support or confidence, a half-resolution fit provides scale, rotation and a translation seed.
Full-resolution phase refinement on reconstructed low-pass bands supplies the final translation
and peak. Each half-resolution cell requires four valid input samples.

For each spatial phase result, four wrap-equivalent shifts compete on nonwrapped support from
the original moving footprint under the composed transform. The score uses matched horizontal and
vertical intensity differences, with a centered intensity correlation when differences have zero
energy. A candidate needs paired support, variation and distinguishable positive correlation.
The higher spatial phase peak selects the orientation. Peaks within 0.1% leave it unresolved.
Tile crops are normalized locally for the phase fit. Residual evaluation samples the calibrated
moving band after the composed global and local shift, using only paired support inside the tile.
The largest magnitude of those paired samples and their moving interpolation corners stabilizes
the ratio. Blank footprints are unresolved. A tile can align with a strong peak and retain a
large residual from illumination, interpolation, or scene differences.

The canonicalizer excludes pixels with zero validity, raw nodata, or nonfinite samples and fills
missing phase samples with the neutral centered value. Failed global or tile estimates write NaN
to their floating outputs. Each execution rewrites support, validity and status. Use
`getGPURasterSimilarityRegistrationParameterValues` to fill the optional three-word `parameters`
view on replay. The defaults are global peak ≥ 0.12, tile peak ≥ 0.2 and paired-valid fraction ≥ 0.5.
The confidence thresholds are in [0, 1] and the overlap fraction is in (0, 1].

Grid sides must be powers of two from 32 to 512. Tile sides must be powers of two from 16 to their
corresponding raster side, with 1–16 named tiles. Device buffer, FFT and graph limits also apply.
Supported moving-to-reference scales are 0.5–2. Estimates within half a radial refinement step
beyond those bounds are clamped to the endpoint. Repeated or rotationally symmetric texture,
limited shared texture, large gaps and severe cropping can make a fit unreliable or unresolved.
The phase peak reports normalized alignment evidence.

The independent NumPy oracle in `modules/analysis/test/gpu-raster/similarity-registration/`
fits fine shifts with a zero-padded inverse FFT and scores nonwrapped support. The GPU suite
covers known rotation and scale, pure translation, half-turn ambiguity, tile displacement and
radiometric change, masks and calibrated nodata, scale endpoints, coarse recovery, and
float32 affine validity. See [Reddy and Chatterji](https://pubmed.ncbi.nlm.nih.gov/18285214/)
and [scikit-image's log-polar registration example](https://scikit-image.org/docs/stable/auto_examples/registration/plot_register_rotation.html).

### Optional Gaussian pyramid

Set the construction prop `maximumPyramidLevels` above one to enable coarse-to-fine fitting.
The integer range is 1 through `1 + log2(min(grid.width, grid.height) / 32)`, capped at
`MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS` (5), including the input grid. Supply one packed
`uint32` row each for `output.status.converged` and `output.status.iterationLimitReached`.
Omitting the prop or setting it to one selects the full-resolution route with a half-resolution
box fallback.

The Gaussian route normalizes each calibrated float32 band by its finite contrast before the
first blur. Contrast lost during float32 calibration is unavailable to the solver. The pyramid
shares its blur, decimation and valid finite-difference stencil with dense Lucas–Kanade. Each
reduction uses a separable Gaussian with radius three, sigma two-thirds of a source pixel and
reflection excluding the edge pixel. The blur requires a valid center and renormalizes over
available taps. Center-aligned bilinear decimation requires every corner with positive weight
to be valid.

The coarsest level initializes from a Fourier–Mellin estimate. The graph also schedules seed
searches at finer levels so a finer estimate can initialize the fit when the previous fit is
unusable. Each level makes up to six damped Gauss–Newton corrections to translation, rotation
and log scale, fitting intensity gain and offset. The stopping check measures the bounded
update actually applied. An insufficient or ill-conditioned local system carries its current
fit to the next stage. Translation is carried in input-grid pixels.

The final full-resolution phase pass composes the residual shift with the seed before scoring
period-equivalent shifts whose projected footprints can overlap. Its phase inputs map each band's
lower contrast endpoint to zero so that padding extends that endpoint across the warp boundary.
The Gaussian route schedules
at most 72 candidate slots. A winner needs positive, distinguishable correlation and sufficient
nonwrapped support. Global confidence is the refined full-resolution phase peak. Repeated or
symmetric texture, missing overlap and a poor seed can leave the fit unresolved or inaccurate.

An unresolved result writes zero to both iteration words. A valid result with both words zero
means the finest level could not establish convergence, for example when a checkerboard mask
leaves too few valid gradients for the local system.

{/* lens:GPURasterSimilarityRegistration */}

{/* parameters: GPURasterSimilarityRegistration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterSimilarityRegistration` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSimilarityRegistration`.

- Packer: `getGPURasterSimilarityRegistrationParameterValues({
  minimumGlobalConfidence = 0.12,
  minimumTileConfidence = 0.2,
  minimumOverlapFraction = 0.5
}?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPURasterSimilarityRegistrationParameterValues({
  minimumGlobalConfidence = 0.12,
  minimumTileConfidence = 0.2,
  minimumOverlapFraction = 0.5
}?)`:

| Field | Type | Description |
|---|---|---|
| `minimumGlobalConfidence` (optional) | `number` | Minimum winning spatial phase peak, in [0, 1]. Defaults to 0.12. |
| `minimumTileConfidence` (optional) | `number` | Minimum tile phase peak, in [0, 1]. Defaults to 0.2. |
| `minimumOverlapFraction` (optional) | `number` | Minimum paired-valid fraction of full raster or tile area, in (0, 1]. Defaults to 0.5. |

{/* /parameters */}

## `GPURasterInterferometricCoherence`

Call `graph.add(new GPURasterInterferometricCoherence(props))` with two already co-registered
images on the same `grid`. Each image has `real` and `imaginary` packed float32
`GPURasterBufferBand`s. The centered square window clips at raster edges and includes a pixel
when all four component observations are valid and finite after calibration. A zero mask word
marks a missing sample. `noDataValue` is compared in the stored sample domain before applying
scale and offset. A missing center can receive a result from its valid neighbors.

For the paired pixels in a window, let `S = sum(reference * conjugate(secondary))`,
`P_reference = sum(|reference|²)` and `P_secondary = sum(|secondary|²)`. All three sums use the
same pairs. Each caller-owned output view has one written row per source cell, in grid order.

| Output | Format | Meaning |
| --- | --- | --- |
| `magnitude` | `float32` | `abs(S) / sqrt(P_reference * P_secondary)`, clamped to [0, 1] when valid. |
| `validCount` | `uint32` | Number of paired-valid pixels, including finite zero and subnormal values. |
| `validity` | `uint32` | 1 when each image has at least one normal nonzero component among the paired pixels, 0 otherwise. |
| `phase` (optional) | `float32` | `arg(S)`, wrapped to [−π, π] radians. Positive secondary rotation gives negative phase. |

Empty windows and windows in which either image has only zero or subnormal components publish
NaN magnitude and phase. When the cross sum is zero and both images have usable power, magnitude
is 0, validity is 1 and phase is NaN. A single pair with usable power gives magnitude 1 within
float32 roundoff.

With fixed band `scale` or `offset`, the published raster conversion may fuse the multiply and
add. For raw value 4097, scale 4097 and offset −16785408, separate round-to-nearest operations
give zero while fusion gives 1. This difference can change validity, magnitude and phase.

For replayable calibration, omit `scale` and `offset` on all four bands and supply `parameters`.
Pack eight float32 words with `getGPURasterInterferometricCoherenceParameterValues`, using one
scale–offset pair each for `referenceReal`, `referenceImaginary`, `secondaryReal` and
`secondaryImaginary`, in that order. Scale defaults to 1 and offset to 0. A caller-owned
`GPUParameterBuffer` can hold these words and be updated between submissions. The scaling command
stores each rounded product before the focal command adds its offset, which prevents fusion
across commands. Rounding follows the device's float32 behavior. Nonfinite calibration words or
calibrated results exclude the affected pair.

The integer `radius` ranges from 0 to 8 pixels. Each of the two focal walks visits at most 289
candidate pairs per output cell. For tiled execution supply a halo of `radius` pixels and keep
the tile core. The grid, radius, buffer layouts, band metadata and optional port presence are
fixed at construction. Samples, masks and parameter contents may change between submissions.
All views must belong to the target graph. Outputs must cover the grid in disjoint writable
ranges and use buffers separate from the inputs. Output padding beyond the result prefix stays
untouched.

The first focal walk counts pairs and finds a separate power-of-two scale for each image. The
second accumulates normalized powers and recovers addition rounding errors in the real and
imaginary cross sums separately. Contributions close to float32 precision or subnormal limits
and phase near complex cancellation remain device-sensitive. The graph uses one focal command,
up to four published radius-zero `GPURasterNeighborhood` commands for metadata-bearing bands,
and one optional calibration scaling command. The coherence kernel uses at most eight storage
bindings. Grid indexing must fit uint32, as must the four-component calibration scratch indexing
when enabled, limiting that route to 1,073,741,823 cells before device limits. The bindings,
dispatch and two-dimensional canonicalization must also fit the device. The contributor performs
no readback. Goldstein wrapped-phase filtering and qualification on real co-registered pairs
remain research.

{/* lens:GPURasterInterferometricCoherence */}

{/* parameters: GPURasterInterferometricCoherence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterInterferometricCoherence` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterInterferometricCoherence`.

- Packer: `getGPURasterInterferometricCoherenceParameterValues(calibration?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPURasterInterferometricCoherenceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `referenceReal` (optional) | `ComponentCalibration` | - |
| `referenceImaginary` (optional) | `ComponentCalibration` | - |
| `secondaryReal` (optional) | `ComponentCalibration` | - |
| `secondaryImaginary` (optional) | `ComponentCalibration` | - |

{/* /parameters */}

## Region adjacency and merging (RS08)

`GPURasterRegionGraph` is a **reference-tier** contributor: the dense `regionCount²` matrices are always allocated, the GPU dense and adaptive routes are limited to `MAXIMUM_REGION_GRAPH_REGION_COUNT` (256 regions), the fixed-linkage Boruvka route accepts up to 65,535 regions (`MAXIMUM_BORUVKA_REGION_GRAPH_REGION_COUNT`, subject to device bindings for the `4 * regionCount²`-byte matrices), and GPU `maximumIterations` is at most `MAXIMUM_REGION_GRAPH_ITERATIONS` (256) on every route. Constructors reject larger values with a message that names the prop. It consumes complete-domain row-major labels and scalar observations, with region IDs `0..regionCount-1`; all other IDs are background. It counts shared four-neighbor boundaries into a symmetric dense `regionCount²` `adjacency` matrix, computes each original region's finite-value mean, and writes absolute mean differences into `weights`. Absent edges and edges touching regions without valid values receive NaN weights.

`mergeMode: 'fixed'` (default) uses `mergeThreshold` to select static edges whose weights are no greater than the threshold. The meaning of one iteration depends on the selected GPU route:

- Dense fixed linkage performs one synchronous label-propagation round with one invocation per region. Each region reads the previous round's neighbor labels. Graph scratch is ping-ponged between dispatches; only the final diagnostic uses one invocation.
- Fixed Borůvka performs one component-merging phase, selecting eligible component edges and joining their roots. A phase can collapse more than one hop, so its partial mapping differs from dense propagation.
- Adaptive linkage performs one closest-pair merge, updating component means before the next iteration.

`mapping` preserves original-region indexing. On complete fixed linkage it contains the smallest source ID in each reachable component. Partial mappings are route-specific: for the chain with values `[0,0,10,10,20,20,30,30]`, threshold 10 and one Borůvka phase, the mapping is `[0,0,2,2,4,4,6,6]`; one dense round instead gives `[0,0,1,2,3,4,5,6]`. The single word `output.status.iterationLimitReached` is 1 when another eligible join remains, otherwise 0. `mergeMode: 'adaptive'` instead performs one global closest eligible pair merge per round. Component means are recomputed from original finite sample counts and means after each merge, and adjacency is the quotient of original boundaries under the current source mapping. Equal distances choose the lexicographically smallest pair of source roots; the smaller root survives. `maximumIterations` is therefore a merge budget in adaptive mode, with at most `regionCount - 1` meaningful merges. No eligible pair leaves the mapping unchanged. The final `output.status.iterationLimitReached` checks whether another eligible adaptive merge remains; final `weights` describe current component-mean differences at original source-edge positions and are NaN for edges whose endpoints have merged. `adjacency` retains original boundary counts and `mapping` retains stable original-region indexing.

Use `contributor.getExecutionPlan(device)` before declaring work to inspect the actual route,
resource byte bounds and command-node estimate. Record
`contributor.getExecutionPlan(device).selectedSearchStructure` for execution provenance.
Auto can fall back to dense for at most 256 regions
when Borůvka boundary scratch exceeds device limits; an explicit Borůvka request does not silently
fall back. Admission checks include mandatory input label/value planes, output matrices, scratch
byte bounds and the selected route's storage-binding count; instance plans also check aligned
caller binding ranges. Dense public matrices remain allocated on every route. Only the first
`grid.width * grid.height` values set the region fixed-point scale: value padding beyond the grid
does not change means, weights or threshold decisions. A plan does not certify labels.
When the source partition may be unfinished, pass its nonzero-complete word as `labelsComplete`
and request `output.status.complete`. The output complete word forwards that source evidence;
`iterationLimitReached` separately diagnoses the local merge budget. Incumbent matrices and mappings
remain available for inspection when source completeness is zero and must not be presented as a
complete partition. Without `labelsComplete`, the caller promises a complete source partition;
zero is a real region ID here, unlike dense patch labels' background zero.

Adaptive distances use observation-count-weighted scalar means, matching this declared graph objective. Custom merge callbacks, vector color metrics and arbitrary linkage definitions are outside the API. Cross-tile labels and seam adjacency must be reconciled before this complete-domain call.

The direct contributor and both operation wrappers capture the merge budget, route, threshold, grid metadata and output maps at construction. Later caller edits cannot add rounds or change output bindings. Bound graph views retain their identities and their per-frame contents remain caller-controlled. CRS metadata is captured through its declared fields, accepting transparent proxy descriptors and copying nested projection JSON.

The CPU helper selects its route before reading cells. Dense and adaptive routes retain no raster boundary list; Boruvka retains only the first raster occurrence of each distinct undirected region pair, bounded by `regionCount * (regionCount - 1) / 2`. Duplicate boundaries still contribute to `adjacency`. Adaptive execution does not allocate the fixed-route float64 weight matrix.

`CPURasterRegionGraphOperation` honors the same explicit iteration budget: one dense propagation round, one Boruvka phase, or one adaptive merge per iteration. Its `searchStructure` accepts `auto`, `dense` and `boruvka`, with Boruvka restricted to fixed linkage. An unfinished mapping is accompanied by `iterationLimitReached: 1`. The CPU drops GPU region/round caps and uses float64 means; its auto route has no device-dependent sparse-scratch fallback. Select `dense` explicitly when matching a GPU that falls back because its sparse boundary storage does not fit.

The pure CPU helper `computeRasterRegionGraphOnCPU(labels, values, options)` accepts optional
`options.labelsComplete` as a `Uint32Array` holding exactly one element. Zero means incomplete;
any nonzero word means complete. Its returned one-element `complete` array forwards that
evidence independently of `iterationLimitReached`. Omitting the certificate promises complete
input and returns `complete = [1]`; a graph value name or another typed-array format is not CPU evidence.

```typescript
import {computeRasterRegionGraphOnCPU} from '@luma-contributors/analysis/raster-analysis';
import type {CPURasterRegionGraphOptions} from '@luma-contributors/analysis/raster-analysis';

const options: CPURasterRegionGraphOptions = {
  grid: {width: 3, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
  regionCount: 3,
  searchStructure: 'dense',
  mergeThreshold: 0,
  maximumIterations: 1
};
const labels = Uint32Array.of(0, 1, 2);
const values = Float32Array.of(0, 0, 0);
const provisional = computeRasterRegionGraphOnCPU(labels, values, {
  ...options,
  labelsComplete: Uint32Array.of(0)
});
provisional.complete; // Uint32Array [0]: retain the incumbent as incomplete.
const omitted = computeRasterRegionGraphOnCPU(labels, values, options);
omitted.complete; // Uint32Array [1]: omission promises complete input.
omitted.iterationLimitReached; // Uint32Array [1]: the dense chain still needs another round.
```

`addRasterRegionGraphTiles(graph, props)` explicitly assembles a complete partition of disjoint tile cores on the GPU before applying the same region operation. Each tile provides `grid`, integer global `origin`, `labels`, `values`, and optional `sourceRegionIds` mapping local labels to stable global IDs. Core rectangles must cover the destination exactly without overlaps; halos must be excluded. Out-of-range local labels map to background. Supply equivalence IDs from cross-tile components or caller topology: this recipe does not infer them from radiometry. Repeated source IDs combine observations before mean calculation, and seam edges are counted once in the assembled domain. Tile `labelsComplete` words and the recipe-level `labelsComplete` word are combined by logical
AND into `output.status.complete`; supplying any certificate requires that output. Omitting a
certificate promises completeness for that source. Geometry coverage alone cannot certify a
finished label partition. `getRasterRegionGraphExecutionPlan(props, device)` checks the device
route and matrix/scratch byte bounds without declaring work; the returned recipe's
`estimatedRecipeCommandNodeCount` includes region reduction, tile assembly and certificate nodes.
Use that estimate for the whole recipe rather than the inner contributor's command-node estimate.
Before adding work, recipe admission checks mandatory input/output bindings, assembly bindings,
route-specific scratch and command-node bounds, and logical input/output overlap. Tile cores must
not overlap; writable outputs must remain separated under each dispatch's logical and physical
binding rules. A failed admission leaves the graph unchanged for a corrected retry.
Direct scikit-image hierarchical partitions and tiled/untiled edge counts are tested.

## `addRasterObjectClassificationRecipe`

Call `addRasterObjectClassificationRecipe(graph, props)` from
`@luma-contributors/analysis/raster-analysis` to classify watershed segments and trace
contiguous regions of each predicted class. A submission builds one ascending map of the
sparse uint32 segment IDs and reuses it for the feature columns and class raster.

| Prop | Contract |
| --- | --- |
| `grid`, `input`, `markers` | The affine raster grid, elevation band and row-major uint32 marker raster. Each texture must match the grid dimensions. Values in a buffer and validity planes each have one row per cell. Marker IDs 1 through `0xfffffffd` are eligible. |
| `watershed` | Four-neighbor scikit-image priority ordering by default. Select `fifo` for FIFO priority flooding or `minimum-spanning-forest` for larger rasters with a different plateau order. Supply `maximumSteps` for a priority flood or `maximumIterations` for the spanning forest. |
| `bands` | One to 16 co-registered feature bands in model feature order. Each contributes its unweighted mean of finite, calibrated, valid samples per segment. |
| `forest` | Caller-owned packed classification forest shape, nodes, trees, leaf values and parameters. Its feature count is `bands.length + 2`. |
| `polygonParameters`, `localOrigin` | Either borrow a float32 placement view packed by `getGPURasterMaskPolygonsParameterValues` or use the grid affine with an optional fixed origin. The recipe preserves the affine placement words and sets the polygonizer's missing class to `0xffffffff`. |
| `output` | Caller-owned raster, feature, compact polygon and status views. `segmentIds.length` sets the segment capacity, from one to the cell count. |

The reference floods accept up to 16,384 cells. The minimum-spanning-forest route accepts
up to 262,144 cells, subject to device, aggregation and forest work limits. The feature-major
matrix has one plane of segment capacity per band, followed by cell count and exposed
four-neighbor face count in pixel units. Exposed faces include grid edges and boundaries with
holes or other segment IDs. The feature rows retain the lowest IDs if capacity is exhausted.
Padding contains `0xffffffff` IDs, NaN features and predictions, and zero validity.

A band with no valid support contributes NaN and uses the forest's declared missing route.
Supported values use float32 summation followed by division. Keep the sum of absolute calibrated
values per segment and band below the float32 limit with room for rounding. A nonfinite mean
with positive support suppresses that segment's prediction even if its tree traversal would
skip the feature. The `features` stage publishes the count of these means through
`output.status.features.invalidCount` when supplied or a graph-owned word otherwise.

The raw watershed raster is `segmentLabels`. Each retained segment has at most one prediction
in the original class order. The class index is gathered to all valid cells in the segment.
`classIds` uses `0xffffffff` for unclassified cells, with zero `validity`. Class zero is valid.
Polygonization joins four-connected cells of the same predicted class across segment boundaries.
`polygonClassValue` uses the same class index and `sourceFeatureRows` identifies the first
occupied raster cell of each polygon. Positions use the affine coordinate system with the
selected origin subtracted and areas use square CRS units. Read the live compact counts and
the terminal entries of both offset planes. Capacities retain whole polygons.

The result exposes `contributors`, `outputs`, `intermediates.segmentRows`,
`estimatedCommandNodeCount` and `status.stages`. The named stages report watershed convergence
and iteration exhaustion, segment counts and overflow, nonfinite supported means, invalid
forest traversals and polygon capacity. An unresolved watershed suppresses classification
and geometry. The recipe's `output.status.complete` requires converged watershed, all segment
rows, finite supported means, valid predictions for those rows and complete polygonization.
A converged empty mask is complete. Polygon status certifies the class mask supplied to
polygonization. Use distinct physical buffers for read-only and writable bindings in a dispatch,
and disjoint aligned ranges for simultaneous writes. Status words written by different passes
can share a buffer when they are only bound together as reads.

Replay may change elevation, markers, band values and validity, packed forest contents and
borrowed polygon placement. Keep the grid shape and pixel interpretation fixed for changed
placement. Reconstruct the graph for changes to shapes, watershed options, band metadata or
order, model shape, view layouts, fixed placement or capacities.

{/* lens:addRasterObjectClassificationRecipe */}

## Spectral unmixing (RS10)

`GPURasterSpectralUnmixing` accepts pixel-major spectra and **endmember-major** supplied spectra, with at most 256 bands and 8 endmembers, and at least as many bands as endmembers. A band is omitted when the pixel observation, any corresponding endmember coefficient, or the optional pixel-band QA is invalid. No calibration or endmember discovery is inferred.

Band and endmember limits are joint: with `b` bands and `m` endmembers, unconstrained fits require `max(b*(m+1)+m+64, b*m+m*m+2*m+32) <= 2048`; constrained fits require `b*(m+2)+4*m+64 <= 2048`. These conservative limits keep explicit working arrays and scalar locals within an 8 KiB per-function budget, not a guarantee about total compiler-generated private memory. Thus 256-band inputs support six unconstrained or five constrained endmembers; eight endmembers support 219 unconstrained or 195 constrained bands. The complete OTB fixture (224 bands, five endmembers) fits within these limits.

`constraint` selects:

- `unconstrained` (default): reorthogonalized modified Gram–Schmidt QR and triangular solve.
- `nonnegative`: projected-gradient NNLS with a conservative Frobenius-norm step bound.
- `simplex`: projected-gradient least squares with exact Euclidean projection onto nonnegative abundances summing to one.

`maximumIterations` is 1–4096 (default 256), and positive `tolerance` defaults to `1e-5`. Constrained solves jointly normalize the pixel spectra and endmember spectra by the maximum
absolute endmember coefficient before forming products. Convergence compares the infinity norm
of the projected-gradient mapping with `tolerance` times the gradient infinity norm at the
actual starting coefficients: zero for nonnegative fitting, and uniform `1 / endmemberCount`
for simplex fitting. It does not use a floor of one or the gradient of a different initial fit. `abundances` is pixel-major; `residual` is the sum of squared errors over valid bands in the original input units squared; `iterationCounts` is zero for direct QR. Status is 0 for solved, 1 for insufficient bands, 2 for rank/nonfinite failure, or 4 for exhausted iteration budget. Exhausted constrained fits retain feasible abundances and residuals. There is no condition-number certificate or automatic regularization; nearly collinear endmembers may fail QR or exhaust constrained iterations.

### GPURasterEndmemberDiscovery

Pass 2–128 candidate cells with 1–32 bands and request 2–4 endmembers. The request must fit the cell count and can exceed the band count by at most one. Supply pixel-major `float32` spectra. A zero in the optional pixel-band `uint32` mask or a nonfinite band excludes the whole cell. Signed finite observations are allowed.

The full-band N-FINDR variant selects a Philox-seeded anchor and greedily adds vertices. Each round tests every vertex substitution and applies the one with the greatest squared-volume improvement. It compares log Gram determinants and screens a relative Cholesky pivot ratio of `1e-6`. If the first vertex gives a poorly conditioned score, the search tries the other vertices of the same simplex. Convergence means no substitution improves the squared volume by more than `tolerance`. The iteration budget is 0–32, with 16 by default. Zero rounds publish the initial simplex and report budget exhaustion. The search is local, so any usable result sets `status.approximation` to one.

The largest absolute usable spectral value scales all edges, including when it comes from a constant band. A nonzero relative edge component below `2^-63` can lose its square in float32. Large common offsets can therefore cause zero validity even when a nondegenerate simplex exists.

`output.endmembers` holds `endmemberCount * bandCount` values in endmember-major order. `output.sourceCellRows` gives one original pixel row per signature. `output.validity` is a `uint32` scalar. An invalid result writes NaNs and `0xffffffff` row IDs. `output.status` contains five one-row `uint32` views: `iterationCount`, `converged`, `iterationLimitReached`, `invalidCount`, and `approximation`. A completed round counts even if it only checks convergence. `invalidCount` counts excluded input cells. A valid result can feed a supplied-endmember solver subject to that solver's spectral requirements.

{/* parameters: GPURasterEndmemberDiscovery generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterEndmemberDiscovery` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEndmemberDiscovery`.

- Packer: `getGPUSpectralUnmixingParameterValues(settings?)`, writes `GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH` (2) `uint32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUSpectralUnmixingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Unsigned 32-bit seed, default 0. ISRA has a deterministic nonrandom start. |
| `tolerance` (optional) | `number` | Relative stopping threshold, default 1e-5. The comparison is solver-specific. |

{/* /parameters */}

### GPURasterSpectralISRA

Supply pixel-major spectra and endmember-major reference signatures with 1–256 bands and 1–8 endmembers. The number of bands must be at least the number of endmembers. Binding and uint32 index limits bound the number of cells. The optional pixel-band mask and nonfinite observations or signature coefficients omit that band from the pixel's fit. A negative value in a remaining observation or signature invalidates the cell. Each pixel requires at least `endmemberCount` usable bands and a nonzero design. Rank deficiency can make a fit nonunique.

ISRA applies simultaneous multiplicative updates `a ← a ⊙ (Eᵀx) / (EᵀEa)` to fit nonnegative coefficients. The normalized start is one for each supported coefficient, with a zero start for dark pixels. The stop test compares the projected-gradient mapping with `tolerance` times the largest normalized `Eᵀx` entry. The budget is 0–512, with 128 by default. A zero budget publishes the initial fit. The seed word is ignored.

`output.abundances` is pixel-major. `output.residual` contains the sum of squared reconstruction errors over active bands, in the original spectral units squared. A nonzero normalized residual component below `2^-63` invalidates the fit because the square can flush to zero. Outputs also include `validity`, `iterationCount`, `converged`, and `iterationLimitReached`, each with one `uint32` entry per cell. Invalid cells publish NaN abundances and residual and zero validity.

{/* parameters: GPURasterSpectralISRA generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterSpectralISRA` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSpectralISRA`.

- Packer: `getGPUSpectralUnmixingParameterValues(settings?)`, writes `GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH` (2) `uint32` values.
  - Input port: `parameters`.
  - This consumer reads only `tolerance`; other settings in the shared layout are ignored.

Parameter-buffer settings packed by `getGPUSpectralUnmixingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `tolerance` (optional) | `number` | Relative stopping threshold, default 1e-5. The comparison is solver-specific. |

{/* /parameters */}

### GPURasterSpectralNMF

Fit a rank of 1–8 with up to 128 cells and 32 bands. Rank must fit both the cell and band counts. A zero in the pixel-band mask, a negative observation or a nonfinite value excludes the entire cell. At least `endmemberCount` usable cells are required.

The Euclidean Lee–Seung update alternates between abundances from the old basis and basis from the new abundances. Philox initializes both factors. The stop test compares absolute objective change with `tolerance` times the input energy. A zero-energy tile has zero factors. The sweep budget is 0–128, with 64 by default. Zero sweeps publish the seeded initialization. Factor order and scale depend on the seed, and coefficients need not sum to one.

`output.endmembers` uses endmember-major order and original spectral units. `output.abundances` is pixel-major. `output.residual` is one float32 squared Frobenius error over usable cells in the original spectral units squared. Factors and residual must be finite in original float32 units at initialization and after each sweep. An overflowing seed residual stops the fit even when a later result could be representable. `output.validity` is one `uint32` per cell. Excluded rows get NaN abundances and zero validity. A failed whole-tile fit also writes NaN endmembers and residual. The scalar `output.status` views are `iterationCount`, `converged`, `iterationLimitReached`, and `invalidCount`.

{/* parameters: GPURasterSpectralNMF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterSpectralNMF` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSpectralNMF`.

- Packer: `getGPUSpectralUnmixingParameterValues(settings?)`, writes `GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH` (2) `uint32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUSpectralUnmixingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Unsigned 32-bit seed, default 0. ISRA has a deterministic nonrandom start. |
| `tolerance` (optional) | `number` | Relative stopping threshold, default 1e-5. The comparison is solver-specific. |

{/* /parameters */}

### Spectral fit execution

For all three methods, use a caller-owned `GPUParameterBuffer` with format `uint32` and length `GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH`. `getGPUSpectralUnmixingParameterValues` packs a uint32 `seed` (default 0) and a relative `tolerance` in `[1e-7, 1]` (default `1e-5`). Counts, the budget, view shapes and optional mask presence are fixed at construction. Buffer contents can change on replay. Supply packed caller-owned outputs and add the contributor with `graph.add(contributor)`. Simultaneously bound views must satisfy the raster binding rules. Usable budget exits retain the latest result and set `iterationLimitReached`. The operation rewrites live output prefixes and status words on each submission. No spatial coordinate conversion is required.

## `GPURasterSpectralClassification`

Fit a mean spectrum per labelled zone and classify every complete spectrum in the same scene,
including training cells. Use one aligned resident raster grid in row-major order. Each band
can come from a packed scalar buffer or a sampled scalar texture channel. The contributor
checks NoData in the stored format and accepts nonzero validity flags. It applies
`raw * scale + offset` and accepts finite calibrated samples. One missing band excludes the
whole spectrum from fitting and classification.

Minimum distance is the Euclidean norm of the residual in calibrated band units. Spectral
angle compares directions in radians from 0 to π. Positive rescaling of the query preserves
its angle within float32 precision. For example, with class means `(1, 0)` and `(8, 2)`,
changing a query from `(3, 0)` to `(8, 0)` switches the nearest Euclidean class from 0 to 1.
Both queries have angle zero to class 0. Equal computed scores select the smallest class ID.

Class means sum calibrated float32 components exactly using signed integer digits before
division by the training count and rounding to float32. An absent class has a zero count
and NaN mean components and is skipped. Zero means and zero query spectra participate in
minimum distance. Spectral angle skips zero means and leaves zero query spectra unresolved.
Calibration or scoring can flush subnormal components on the device. Euclidean ranking
precedes conversion to float32. A distance beyond the finite float32 range publishes positive
infinity with the winning label and validity intact. Published infinite distances cannot
distinguish the underlying scores.

### `GPURasterSpectralClassification` parameters

Import `GPURasterSpectralClassification` from `@luma-contributors/analysis/raster-analysis`
and add it with `graph.add(new GPURasterSpectralClassification(props))`.

| Prop | Contract |
| --- | --- |
| `id` | Optional contributor ID. |
| `grid` | One raster grid with up to 1,048,576 cells. Bands and zones must already be aligned. |
| `bands` | Ordered stack of 1–16 scalar bands with optional validity, NoData, scale and offset. |
| `zones` | One packed uint32 per cell. IDs below `classCount` supply training labels. Higher IDs, including `0xffffffff`, mark unlabelled cells. |
| `classCount` | Number of dense class rows, from 1 to 32. |
| `method` | `minimum-distance` or `spectral-angle`. |
| `output` | Separate caller-owned storage views, disjoint from the inputs and each other. |

The grid, band descriptors, class count, method and view layouts are fixed at graph
construction. Update band values, band validity and zone IDs in place on replay. Each supplied
output is overwritten on replay. All graph buffer ports require `Buffer.STORAGE`, and texture
bands require `Texture.SAMPLE`. The packed float32 spectral planes must fit one storage binding
(up to 64 MiB at the three documented maxima). Routed band calibration uses an 8 × 8 workgroup
and a dispatch that must fit on both axes. Grouped training counts need 256 lanes.
Classification binds seven storage buffers, or eight when `status.unresolvedCount` is supplied.

| Output | Layout |
| --- | --- |
| `labels` | Packed uint32 class ID per cell. |
| `distance` | Packed float32 distance or angle per cell. |
| `validity` | Packed uint32 per cell, set to one for a classified cell. |
| `mean` | Packed float32, indexed by `classIndex * bands.length + bandIndex`. |
| `classCounts` | Packed uint32 complete training count per class. |
| `status.invalidCount` | Optional one-row uint32 count of incomplete spectra. |
| `status.unresolvedCount` | Optional one-row uint32 count of complete spectra with no eligible assignment. |

Invalid and unresolved cells receive label `0xffffffff`, NaN distance and zero validity.
Pass `labels` and `validity` as the prediction views for classification agreement. Use separate
evaluation labels and an evaluation mask for out-of-sample accuracy.

For quantized scene-to-scene histogram matching, add
[`GPURasterContrastEqualization`](./contrast-equalization.md) with `mode: 'match-histograms'`
once per band that needs matching. Set matching domains in calibrated units. Feed each matched
`output.values` and `output.validity` into the classifier as a float32 buffer band with identity
calibration. Matching publishes in the reference domain. Both stages can share a command graph.
Retain the histogram approximation status in the pipeline.

The binary64 reference fixtures cover differently scaled spectra, missing and zero-length
spectra, and absent classes. The headless spec also exercises same-graph histogram matching.
[Binary64 oracle](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/spectral-classification-oracle.ts) · [Headless spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.spec.ts) · [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.node.spec.ts)

## Seasonal decomposition, breaks and monitoring (RS11)

For multiple retrospective breaks on irregular dates, use
[`GPURasterBFASTBreakpoints`](./raster-change-monitoring.md#gpurasterbfastbreakpoints).
For fixed-history MOSUM monitoring with optional intercept-only p-values, use
[`GPURasterBFASTMonitor`](./raster-change-monitoring.md#gpurasterbfastmonitor).

`GPURasterSeasonalBreak` preserves the harmonic default: intercept, normalized linear time, one cosine and sine with `period > 2` slices, comparing no break against one level jump at each eligible acquisition boundary. `seasonality: 'dummy'` instead fits phase indicators 1 through `period-1`, with phase zero as reference and integer periods 3–12. Every acquisition keeps its original regular-time slot. Each break side requires `minimumSegmentLength >= 3` elapsed slots **and** supported training observations.

The BIC score is `n * log(max(SSE, max(1e-20, observationEnergy * 1e-12)) / n) + k * log(n)`. With `p` baseline coefficients, `k=p` for no break and `k=p+2` for a jump plus its selected date. The best strict improvement above `minimumBICGain` wins; exact ties retain the earliest boundary. This float32 stabilization floor is part of the model.

`fitMethod: 'joint'` uses reorthogonalized QR. `fitMethod: 'iterative'` performs cyclic least-squares updates of trend, seasonal terms and jump, starting from zero and recomputing residuals after every sweep. A separate QR rank check rejects unidentifiable models. `maximumIterations` is 1–256 (default 128), and `tolerance` defaults to `1e-5`. Convergence requires the largest coefficient update to be at most `tolerance * (1 + largest absolute coefficient)`. Every eligible candidate is fitted; any valid but exhausted candidate makes the overall result incomplete, even when the selected incumbent converged. The iteration count reports the largest sweep count across candidates.

`missingPolicy` is `omit` by default, `reject` for any missing training observation, or `interpolate` for linear interpolation of interior training gaps. Interpolation never extrapolates leading/trailing gaps or uses observations beyond the training window. Filled observations participate in regression support and BIC; their reported residuals remain NaN to preserve acquisition QA. Interpolation across seasonal transitions changes the fitted model and is explicitly selected by the caller. Irregular acquisition dates are declared through `dateAxis` (see [Raster time series](./raster-time-series.md)), in which case `period` is in fractional years and the trend is in years; without it, slices are regular slots and timestamps are never compressed.

Optional `monitoring: {historyLength, threshold, minimumConsecutive}` fits only the initial history, then scores subsequent observations against that fixed historical model. The scale is the selected historical residual standard deviation, using the BIC residual floor and at least one residual degree of freedom. The first run of `minimumConsecutive` same-sign standardized residuals at or beyond `threshold` produces an alarm at the run's **first original acquisition index**. Missing observations reset persistence; later observations never update or interpolate historical data. Re-encode an extended supplied stack to update monitoring explicitly. This is a deterministic residual monitor, not a calibrated BFAST significance boundary or a hidden stateful stream.

`coefficients` has five floats per harmonic cell (intercept, slope per `sliceCount` slots, cosine, sine, jump), or `period+2` for dummy seasons (intercept, slope, phase 1 through phase `period-1`, jump). `components` retains interleaved trend including jump, seasonality and observed residual. `breakIndex` and `improvement` describe the **historical/offline** BIC break, not the monitoring alarm. The optional `diagnostics` output is required for iterative or monitoring modes and has six floats per cell: maximum iterations, convergence flag, supported training count, historical residual scale, monitoring alarm index (`-1` absent), maximum absolute monitoring score. Exhausted fits retain finite incumbent coefficients/components but cannot certify complete breakpoint selection.

Status is 0 for fit, 1 for insufficient support, 2 for rank/nonfinite failure, 4 for a rejected training gap, or 8 for exhausted iterations. The stack limit is 256 slots. With `h` training slots and `c` coefficients including jump, `h*c + c*c + 2*c + 8 <= 2048` bounds private QR storage, and `h*c + h + ceil(h/32) + c + 64 <= 2048` bounds the main fit workspace, each within an 8 KiB explicit working-array budget per kernel function (for example 128 training slots and 12 dummy phases). Iterative work additionally requires `h*c*(h-2*minimumSegmentLength+2)*maximumIterations <= 16,777,216`. Compiler temporaries, helper arguments and total driver private memory are hardware dependent. The equivalent pinned NumPy references verify these selected models; multiple trend/seasonal break counts, automatic period estimation, calibrated inferential p-values and full BFAST equivalence are not claimed.

The largest accepted period-12 dummy-season history remains 129 training slots (14 coefficients).
Its QR helper uses exactly 8,192 bytes of declared function-local storage, including the mutable
design copy, arrays, result and scalar locals. A single accumulator is reused for the original
column norm, each orthogonal projection and the final norm; their lifetimes do not overlap, and
the two orthogonalization passes and arithmetic order are unchanged.

## Evidence and scaling limits

### Named limits and remaining serial steps

Construction rejects out-of-range props with a message that starts with the contributor ID and names the prop and the accepted range. The limits are exported constants: `MAXIMUM_PERIODIC_REGISTRATION_DIMENSION` (2048), `MAXIMUM_MASKED_REGISTRATION_DIMENSION` (512), `MAXIMUM_REGISTRATION_UPSAMPLE_FACTOR` (32), `MAXIMUM_TEMPORAL_SLICE_COUNT` (256), `MAXIMUM_SEASONAL_BREAK_SLICE_COUNT` (256), `MAXIMUM_UNMIXING_BAND_COUNT` (256), `MAXIMUM_UNMIXING_ENDMEMBER_COUNT` (8), `UNMIXING_WORKING_MEMORY_FLOAT_COUNT` (2048 floats, 8 KiB), `MAXIMUM_UNMIXING_ITERATIONS` (4096), `MAXIMUM_TEXTURE_LEVELS` (32), `MAXIMUM_TEXTURE_RADIUS` (8), `MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS` (256), `MAXIMUM_REGION_GRAPH_REGION_COUNT` and `MAXIMUM_REGION_GRAPH_ITERATIONS` (256 each; the fixed-linkage Boruvka route allows 65,535 regions, `MAXIMUM_BORUVKA_REGION_GRAPH_REGION_COUNT`).

Masked registration computes its image means and the refinement moments with 256-lane workgroup reductions (per-group partials folded by one workgroup), and the peak search over the search window runs as parallel argmax reductions. Two bounded single-invocation steps remain: reading the coarse peak and the final choice among at most 33 x 33 refinement candidates (the tie rule prefers the candidate nearest the coarse peak); neither loops over raster cells.

The focused remote-sensing specs check independent analytic conservation, exact GLCM counts, polynomial reproduction through QA gaps, original-date provenance, known fractional periodic translations, independent masked linear interpolation/NCC fixtures, ambiguous/flat images, incomplete merge propagation, adaptive mean-updating merges, constrained/unconstrained abundances and known seasonal jumps. Pinned NumPy 2.2.6 / SciPy 1.15.3 fixtures independently verify Savitzky–Golay interpolation, least squares, NNLS and simplex-constrained optimization; regenerate with `modules/analysis/test/oracles/raster-remote-sensing.py`. Independent SciPy 1.15.3 `map_coordinates` plus direct centered correlation and NetworkX 3.5 quotient-graph fixtures cover masked registration and adaptive region updates; regenerate with `modules/analysis/test/oracles/raster-registration-regions.py`. Static graph tests parse all shader variants and audit WGSL identifiers/bindings.

`raster-round-two.py` directly executes scikit-image 0.25.2 `graycomatrix` / `graycoprops`, `phase_cross_correlation` and `rag_mean_color` / `merge_hierarchical`; SciPy entropy supplies the seventh texture measure. Its independent NumPy least-squares model selects seasonal breaks using the exact documented BIC floor and penalty, including noisy no-break series and QA gaps. `raster-terra.R` directly executes terra 1.9.50 focalPairs/focalReg and temporal mean/min/max/median, pinned with R 4.4.3. `raster-esmf.py` directly executes ESMPy/ESMF 8.9.1 Cartesian `CONSERVE` with `DSTAREA` and `FRACAREA`: nine coarsened/masked/partial/disjoint cases each reuse the reference route for a second date. Extensive totals use explicit source-density and destination-area conversion. The GPU comparison checks both prepared and reused weights, values, covered areas and absent-overlap status. `raster-seasonal-extended.py` pins NumPy 2.2.6 and independently solves dummy/harmonic regressions, BIC candidates and historical residual monitors; GPU cases additionally verify cyclic convergence against the joint solution, exhausted incumbents, rank-deficient phases, QA gaps and future-data isolation. These fixtures are consumed by GPU tests, not only generated.

| Executed acceptance workload | Verified invariant |
| --- | --- |
| 16,384 exact zonal observations | Weighted mean, support and inverse-CDF endpoints/median; 256 partials and a fixed reduction tree limit float32 accumulation drift. |
| 32,768 categorical IDs | Every class area/proportion, majority/minority ties and conservation. The allocation limit is 65,534 classes subject to the 65,535 total-group budget. |
| 128², 256² and 512² remapping sources | Persistent weights imported into a second graph, three changing dates/QA masks, mass conservation, identical retained weights, one apply kernel per reuse. |
| 128² texture, 32 levels, radius 8 | Exact checkerboard properties and paired counts at maximum documented histogram/window settings. |
| Three masked texture directions, including diagonal symmetry | Whole-image versus halo-expanded tile cores and direct scikit-image properties. |
| Four region tiles with local label maps | Whole-domain/scikit-image hierarchical partition and seam edges; repeated source-region identities across horizontal seams. |
| 128² raster with 64 regions | Every adjacency entry, stable source mapping and bounded convergence. |

These are tested workload sizes, not hardware-independent throughput promises. Region means scan the raster per region; seasonal fitting scans eligible dates per pixel; local GLCM uses private levels-squared storage. Automatic equivalence discovery uses the separate cross-tile component API. Curvilinear remapping here uses planar straight-sided cells. Spherical conservative overlap and nonrigid registration remain separate models. The time-series contributors include bounded retrospective break search and fixed-history monitoring. Direct ESMF 8.9.1 Cartesian parity is verified for the documented bounded normalization modes. Direct OTB execution is unavailable on this native Apple Silicon host. The supplied-endmember UCLS route compares every abundance against the published OTB 9.1.1 golden image. Supplied-index formulas and constrained least-squares checks use pinned Spyndex and SciPy. Separate simplex and factor-update fixtures cover `GPURasterEndmemberDiscovery`, `GPURasterSpectralISRA`, and `GPURasterSpectralNMF`.

### Published OTB unmixing reference

`raster-otb-unmixing.py` downloads and SHA256-verifies the three original OTB 9.1.1 Git LFS objects at commit `154726b379fdb39b481ee8fd793fbd3d584884e6`: the synthetic `hsi_cube.tif`, `endmembers.tif`, and published `apTvHyHyperspectralUnmixing_UCLS.tif` baseline. The [pinned upstream test](https://github.com/orfeotoolbox/OTB/blob/154726b379fdb39b481ee8fd793fbd3d584884e6/Modules/Hyperspectral/Applications/test/CMakeLists.txt) runs `HyperspectralUnmixing -ua ucls` and writes double abundances. The checked-in fixture retains all 256 pixels, all 224 bands and all five endmembers. Inputs are converted to float32 for normal GPU upload; expected coefficients retain upstream float64 precision. The GPU test compares all 1,280 abundances with absolute tolerance `2e-5`, including negative coefficients and noisy residuals. It does not regenerate expected abundances with the implementation under test.

This is parity with **published OTB output**, not a claim that OTB was executed locally. The generator records source hashes and encoding, and preserves upstream Apache-2.0 license and notice files. NNLS and simplex constraints continue to use the independent SciPy references; they are not claimed equivalent to OTB's finite-iteration ISRA or MDMD-NMF algorithms. Separate GPU tests exercise both ends of the joint workspace bounds for unconstrained, nonnegative and simplex solves, including 256-band inputs, eight-endmember inputs and changed signed coefficients. Static audits cover the boundary and rejection immediately beyond it for five through eight endmembers. Each pixel uses private QR or projected-gradient working arrays; work grows with band count and endmember count, and the limit does not promise constant throughput.

## Executable GPU examples

Each lens executes its public contributor on explicit synthetic inputs and exposes real graph and output captures. The seasonal lens fits six historical dummy-season cycles and exposes the first persistent monitoring alarm, with historical fit and monitoring diagnostics separate.

### GPURasterConservativeRemapping

Construct `GPURasterConservativeRemapping` using the [Inputs, outputs and limits](#conservative-remapping-rs03).

{/* lens:GPURasterConservativeRemapping */}

::lens{scenario=gpu-raster.raster-conservative-remapping rung=graph}

### GPURasterTexture

Construct `GPURasterTexture` using the [Quantization, masks and features](#glcm-texture-rs04).

{/* lens:GPURasterTexture */}

::lens{scenario=gpu-raster.raster-texture rung=graph}

### GPURasterTemporal

Construct `GPURasterTemporal` using the [Stack layout, outputs and limits](#temporal-stacks-rs06).

{/* lens:GPURasterTemporal */}

::lens{scenario=gpu-raster.raster-temporal rung=graph}

### GPURasterRegistration

Construct `GPURasterRegistration` using the [Translation modes and diagnostics](#translation-registration-rs07).

{/* lens:GPURasterRegistration */}

::lens{scenario=gpu-raster.raster-registration rung=graph}

### GPURasterRegionGraph

Auto selects fixed Boruvka for larger fixed-count requests, supporting 65,535 regions subject to
device bindings. Dense and adaptive routes retain 256 regions.

This example assembles two tile cores with different local label numbering through `addRasterRegionGraphTiles`, then captures actual adaptive-merge results and assembly kernels.

{/* lens:GPURasterRegionGraph */}

::lens{scenario=gpu-raster.raster-region-graph rung=graph}

### GPURasterSpectralUnmixing

Construct `GPURasterSpectralUnmixing` using the [Constraints, stopping and residuals](#spectral-unmixing-rs10).

{/* lens:GPURasterSpectralUnmixing */}

::lens{scenario=gpu-raster.raster-spectral-unmixing rung=graph}

### GPURasterSeasonalBreak

Construct `GPURasterSeasonalBreak` using the [Fitting and monitoring contracts](#seasonal-decomposition-breaks-and-monitoring-rs11).

{/* lens:GPURasterSeasonalBreak */}

::lens{scenario=gpu-raster.raster-seasonal-break rung=graph}

### Measured execution phases

The opt-in raster phase harness (`modules/analysis/test/gpu-raster/remote-sensing/raster-performance-README.md`) measures small and larger RS02–RS04/RS06–RS11 workloads, including both mean and Savitzky–Golay temporal operations. It separates preparation, upload, compilation, first execution, resident repetitions, changed-input repetitions and readback; GPU timestamp runs are recorded separately when available. Graph physical transient bytes are measured from compiled allocations. Independent CPU and analytic checks validate initial, repeated and updated outputs. These bounded structured workloads do not certify every option or worst-case performance. The recorded native run retains all twenty measured cases, raw samples and source hashes. Earlier RS01/RS05 measurements remain in the tranche-one record.

## `GPURasterPansharpen`

Align and resample the multispectral bands to the panchromatic (PAN) grid before construction.
The fused bands use that affine and preserve storage row order. Supply two to four uniquely
named multispectral bands in output order and, for metrics, reference bands on the same grid
with the same IDs in the same order. Packed buffer bands and single raster texture views are
supported. Native nodata and zero validity exclude samples before calibration. Offset integer
radiometry is centered in the native representation before converting to float32.

Use `getGPURasterPansharpenParameterValues` with the ordered band IDs to write six float32
values to a caller-owned `GPUParameterBuffer`. Pass its graph view as `parameters` and register
the contributor with `graph.add`. Supply a packed grid-sized float32 view per fused band and
one separate packed grid-sized uint32 `output.validity` view. Give each output view its own physical buffer and keep output buffers separate from
inputs. Import each physical backing buffer once. Reuse the graph when raster contents, masks, band weights, gain or resolution ratio
change. Method, box size, grid and bindings are set at construction.

The simulated intensity `I` is the weighted mean of calibrated multispectral bands. The
`bandWeights` settings name a nonnegative weight for every band ID, with at least one positive
weight. The default gives all bands equal weight. The packer scales all weights by a common
power of two. For each multispectral band value `M` and PAN value `P`:

| Method | Fusion |
| --- | --- |
| `brovey` | `M × (P / I)`. Preserves the valid input spectrum when the weighted numerator is zero or within four float32 epsilons times the sum of absolute weighted terms. |
| `fast-ihs` | `M + (P − I)`, generalized additive intensity substitution. |
| `gram-schmidt` | Mode 1. Matches PAN mean and standard deviation to the simulated intensity, then injects the matched PAN minus intensity with gain `cov(M,I) / var(I)`. A fixed reduction tree builds the moments over jointly valid cells. Zero PAN or intensity variance preserves the input spectrum. |
| `hpf` | `M + injectionGain × (P − boxMean(P))`. A clipped odd box includes in-bounds valid PAN values only. Constant PAN gives exactly zero detail. The box side defaults to 3 and the gain defaults to 1. |

Fusion requires a valid PAN center and every multispectral band. An invalid or nonrepresentable
fused spectrum writes NaN in every band and clears the shared validity. A one-row uint32
`output.status.validCount` counts valid fused cells, including preserved spectra.

Supply `reference` and `output.metrics` together. Metrics use only complete valid pairs.
`rmse` uses a population divisor. ERGAS is
`100 × resolutionRatio × sqrt(mean((RMSE_band / mean(reference_band))²))`. The ratio is
the native fine PAN pixel spacing divided by the native coarse multispectral pixel spacing,
for example 0.25 for 1 m PAN and 4 m multispectral. An exactly matched zero-mean band contributes
zero, and an unmatched zero-mean band makes ERGAS undefined. `meanSpectralAngle` (SAM) averages
angles in degrees over pairs with two nonzero spectra.

`uiqi` averages each band's luminance and centered covariance agreement over nonempty sliding
8 × 8 windows at stride one. An axis shorter than eight cells uses the full axis extent.
`meanUiqi` averages the band scores. The optional four-band `q4` uses quaternion covariance
along with contrast and mean-vector norm factors. It averages nonempty 32 × 32 nonoverlapping
blocks anchored in the top left, with clipped right and bottom edge blocks. Windows and blocks
carry equal weight regardless of how many valid pairs they contain. Coincident zero denominators
in the luminance or contrast terms use a neutral factor of one. Empty support and unrepresentable
arithmetic yield NaN for the affected score.

| Output | Format and shape |
| --- | --- |
| `output.metrics.rmse`, `output.metrics.uiqi` | One float32 per band, in input band order. |
| `output.metrics.meanUiqi`, `output.metrics.meanSpectralAngle`, `output.metrics.ergas`, `output.metrics.q4` | One float32 per metric. Q4 is optional and requires four bands. |
| `output.metrics.status.validCount` | One uint32 counting complete valid fused and reference pairs. |
| `output.metrics.status.spectralAngleValidCount` | One uint32 counting valid pairs with two nonzero spectra. |

The grid may hold up to 16,777,216 cells. Device storage binding, backing allocation and
raster conversion dispatch limits can lower that bound. The metric publication pass uses
seven storage bindings, or eight with Q4. The HPF box side is an odd integer from 1 through
17. Stage any degradation and resampling before running a reduced-resolution evaluation.

Brovey invalidates the spectrum if its PAN-to-intensity ratio overflows float32, even when
the fused values would fit. With positive PAN variance, Gram–Schmidt invalidates the supported
spectra if nonzero intensity contrast yields a centered sum of squares below the normal
float32 range.

The GPU fixtures compare all four fusion methods and the quality metrics with a float64
oracle. They cover matched degradation, a known Brovey ratio, constant and masked scenes,
and the extreme-magnitude limits.

- Tu et al. (2001), fast IHS and Brovey, equations (34)–(36). [Image fusion with saturation compensation](https://doi.org/10.1117/1.1355956)
- Laben and Brower (2000), Gram–Schmidt PAN simulation and matching. [US6011875A](https://patents.google.com/patent/US6011875A/en)
- Chavez, Sides and Anderson (1991), high-pass filtering. [USGS publication](https://pubs.usgs.gov/publication/70016614)
- Wald (2000), fine-to-coarse resolution ratio and normalized synthesis error. [ERGAS](https://hal.science/hal-00395027)
- Wang and Bovik (2002), scalar universal image quality index. [UIQI](https://www.ece.uwaterloo.ca/~z70wang/publications/uqi.html)
- Alparone et al. (2004), quaternion quality index, equation (13). [Q4](https://doi.org/10.1109/LGRS.2004.836784)

{/* lens:GPURasterPansharpen */}

{/* parameters: GPURasterPansharpen generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterPansharpen` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterPansharpen`.

- Packer: `getGPURasterPansharpenParameterValues(bandIds, settings?)`, writes `GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH` (6) `float32` values.
  - `bandIds` (`readonly string[]`)

Parameter-buffer settings packed by `getGPURasterPansharpenParameterValues`:

| Field | Type | Description |
|---|---|---|
| `bandWeights` (optional) | `Readonly<Record<string, number>>` | Nonnegative weights keyed by multispectral band ID. Supply every band exactly once and at least one positive weight. Defaults to equal weights. Used by Brovey, fast IHS and GS. |
| `injectionGain` (optional) | `number` | Nonnegative finite multiplier for the high-pass residual. Defaults to 1. |
| `resolutionRatio` (optional) | `number` | Fine PAN ground sample distance divided by native coarse MS ground sample distance, in (0, 1]. For example, use 0.25 for 1 m PAN and 4 m MS. Defaults to 1. |

{/* /parameters */}

## `GPURasterDarkObjectCorrection`

Select candidate dark pixels on the calibrated top-of-atmosphere (TOA) band grid. Use a
homogeneous dark target in a suitable band and screen clouds, cloud shadows, saturation and bad
pixels. The model assumes zero clear reflectance at the darkest usable selected cell and a constant
additive path contribution over the supplied window. It estimates `max(0, minimum selected TOA
reflectance)` from cells with a nonzero mask, finite reflectance and nonzero input validity when
that view is supplied. It subtracts the estimate from every usable input cell. Corrected
reflectance may be negative or greater than one.

An unusable dark selection publishes NaN path reflectance and clears all output validity. A
missing or nonfinite source value or a residual outside finite float32 range publishes quiet NaN
with validity zero. A residual exactly at the float32 limit remains eligible. Rounding and
subnormal flushing can affect in-range results. The optional `output.status.approximation` word
is one when the model publishes a path estimate and zero when the selection is unusable.
[WGSL floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation)

Use an invertible grid affine and one packed buffer-backed band with identity calibration and
no native nodata sentinel. Pass nodata through input validity or NaN. All views must belong
to the same graph and use `Buffer.STORAGE`. Keep writable views in separate physical buffers
disjoint from the inputs. The operation preserves the source cell order, affine and CRS.
Device storage binding, alignment, allocation and dispatch limits apply. The published
`GPURasterStatistics` uses an 8 × 8 preparation workgroup and 256-thread reductions in luma.gl
10.0.0. Scratch scales with the window cell count, including parallel reduction storage.
Grid shape, view layouts and optional ports are fixed at construction. Input reflectance,
input validity and mask contents can change on replay.

### `GPURasterDarkObjectCorrection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterDarkObjectCorrection`.

| Field | Type | Description |
|---|---|---|
| `id` (optional) | `string` | Node ID prefix. Defaults to `raster-dark-object-correction`. |
| `grid` | `GPURasterMetadata` | Common grid for the calibrated band and dark mask. |
| `input` | `GPURasterBufferBand<'float32'>` | Packed, dimensionless, calibrated L1C TOA reflectance, with optional packed uint32 validity of the same length. |
| `mask` | `GraphDataView<'uint32'>` | One word per cell. Nonzero selects a dark candidate for path estimation. |
| `output` | `GPURasterDarkObjectCorrectionOutput` | Packed float32 `values` and uint32 `validity` with one element per cell, one float32 `pathReflectance`, and optional one-row uint32 `status.approximation`. |

### Calibrate and compose spectral indices

For original Sentinel-2 SAFE L1C DN, map the asset metadata to `noDataValue: 0`,
`scale = 1 / QUANTIFICATION_VALUE` and `offset = RADIO_ADD_OFFSET / QUANTIFICATION_VALUE`
for the band. Use zero offset for older unshifted DN. Honor the stored encoding when the
provider has already changed the coefficients. [Sentinel-2 products](https://sentiwiki.copernicus.eu/web/s2-products)

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPURasterBandCalibration,
  GPURasterDarkObjectCorrection,
  type GPURasterBandCalibrationProps,
  type GPURasterDarkObjectCorrectionProps
} from '@luma-contributors/analysis/raster-analysis';

declare const graph: GPUCommandGraph;
declare const nativeBand: GPURasterBandCalibrationProps['input'];
declare const grid: GPURasterDarkObjectCorrectionProps['grid'];
declare const darkPixelMask: GPURasterDarkObjectCorrectionProps['mask'];
declare const calibratedOutput: GPURasterBandCalibrationProps['output'];
declare const correctedOutput: GPURasterDarkObjectCorrectionProps['output'];

const calibration = new GPURasterBandCalibration({
  id: `${nativeBand.id}-calibrate`,
  grid,
  input: nativeBand,
  encoding: {kind: 'asset-scale-offset'},
  output: calibratedOutput
});
graph.add(calibration);

const correction = new GPURasterDarkObjectCorrection({
  id: `${nativeBand.id}-correct`,
  grid,
  input: calibration.outputBand,
  mask: darkPixelMask,
  output: correctedOutput
});
graph.add(correction);
```

Repeat with unique graph IDs and a band-specific dark mask and path estimate for each
co-registered band. Pass the resulting `outputBand` views, which borrow corrected values and
validity, to `GPURasterNBR` or another spectral index. Submit the composed graph to keep
calibration, correction and spectral indexing on the GPU. The `grid` property retains the
source grid.

### Arithmetic acceptance

The binary64 fixture injects haze of `0.08` and `0.04` into known clear NIR and SWIR2
values. It encodes synthetic native DN with a nonzero radiometric offset and decodes the DN
in binary64. The headless cases specify absolute tolerances of `2e-7` for path reflectance
and corrected values and `3e-6` for NBR, with exact validity and approximation flags.
Additional cases exercise multiple reduction workgroups, empty and negative path estimates,
changing input validity, distinct view offsets and finite float32 range boundaries.
A Node regression checks that inspecting the command declarations before `graph.add(correction)`
reuses the correction and delegated statistics nodes on the same graph.

### Paired L2A comparison protocol

Pair L1C and L2A granules from the same spacecraft, sensing time and MGRS tile. Record product
IDs, timestamps, processing baselines, exact windows and source metadata. Compare the same
spectral band at matching native resolution, such as B8A and B12 at 20 m. Calibrate L1C to TOA
and L2A to bottom-of-atmosphere (BOA) reflectance with their respective coefficients. Match the
affine, CRS, pixel interpretation and window. If grids differ, record the resampling method or
exclude the pair from the native-grid comparison. Load the bands and quality classifications
through loaders.gl. [Sentinel-2 processing](https://sentiwiki.copernicus.eu/web/s2-processing)

Choose the dark mask before examining L2A reflectance. In a held-out window, use quality and
scene classification flags to exclude clouds, cirrus, cloud shadows, snow, saturation and
nodata. Record sample count, valid overlap, dark selections and path reflectance. By scene,
band and surface type, report the median signed error, median absolute error and 95th percentile
absolute error for both corrected and original TOA compared with paired L2A BOA. Proposed
qualification targets are median absolute error at most `0.02` and 95th percentile absolute
error at most `0.05` in dimensionless reflectance for each declared clear-data band and scene.
Paired-scene qualification remains open across scenes and haze regimes. Sen2Cor and atmospheric
lookup tables remain follow-up work.

The arithmetic fixtures and live run use synthetic reflectance. Retain source metadata,
acquisition year and provider notices for published scene comparisons. Credit modified imagery
with “Contains modified Copernicus Sentinel data (YEAR)” and follow the provider's redistribution
terms. [Copernicus terms](https://dataspace.copernicus.eu/terms-and-conditions) · [Attribution guidance](https://documentation.dataspace.copernicus.eu/FAQ.html)

{/* lens:GPURasterDarkObjectCorrection */}

## `GPURasterCloudMask`

Import `GPURasterCloudMask`, `planRasterCloudMaskWeights` and `packRasterCloudMaskWeights` from
`@luma-contributors/analysis/raster-analysis`. Supply aligned packed float32 bands in
`input: [red, green, nearInfrared]` order and a common affine `grid`. Use 10–50 m ground sampling
for V2 or 5–50 m for V3 and V4. The contributor preserves the source affine basis, row order and
pixel interpretation. Omit `outputBounds` for the full raster, or pass half-open column and row
bounds `[left, top, right, bottom]`. The resulting `window.inputGrid` and `window.outputGrid`
identify the required input coverage and output window. [OmniCloudMask model card](https://huggingface.co/NickWright/OmniCloudMask)

Select `modelVersion` 2, 3 or 4. V2 and V3 use the fastai Dynamic U-Net decoder. V4 uses the
segmentation-models-pytorch U-Net decoder. Supply a RegNetY-004 or EdgeNeXt-Small checkpoint
from that version, or supply both distinct encoders to average their logits in each tile.
`planRasterCloudMaskWeights({modelVersion, encoder})` gives the packed shard lengths and layer
offsets. `packRasterCloudMaskWeights({modelVersion, encoder, safetensors})` takes the official
Safetensors state dictionary and folds evaluation batch normalization into float32 weights
and biases. Upload the returned shards as storage buffers and import them into the command
graph in shard order. Use the same `maximumWeightBufferByteLength` when planning, packing and
binding a model if you override the 32 MiB default. The caller supplies the checkpoints.
Supported V2–V4 weights are MIT licensed. [Official checkpoint list](https://github.com/DPIRD-DMA/OmniCloudMask/blob/main/omnicloudmask/model_download_links.csv) · [Per-file model-weight licences](https://huggingface.co/NickWright/OmniCloudMask/blob/main/LICENSES.md)

Each tile normalizes each band using the mean and population standard deviation of its finite,
valid calibrated samples. Missing samples and constant bands contribute zero to the model.
A pixel is eligible if any input band is valid. A raw sample of zero is treated as missing by
default. Use `noDataValue: NaN` to retain finite zeros with static metadata, or use the optional
four-word calibration view with its raw nodata enable flag cleared.

Set `tileWidth`, `tileHeight`, `halo` and `maximumTileBatchByteLength`. Effective tile axes must
be at least 32 pixels. Requested axes are capped at 2,048 and device storage binding, backing
buffer, dispatch and tile byte limits can lower the usable sizes. The tile byte budget covers
the reusable tile workspace and mosaic correction. Weights and resident input and output buffers
consume additional device memory. The tile stride per axis is the requested size minus twice
`halo`. The final tile shifts inward to meet the raster edge. At an
internal edge, the shared tiler applies `min(1, (distance + 1) / (halo + 1))` along each axis.
Logits from eligible tiles are blended before softmax. The overlap taper can change class
labels compared with OmniCloudMask on the same tile lattice. Tile-local normalization and
global network context can change predictions over the full scene.
`output.status.approximation` is one for a multi-tile lattice.

| Output view | Layout and meaning |
| --- | --- |
| `output.probabilities` | Four channel-major float32 softmax planes in clear, thick cloud, thin cloud and cloud shadow order. Valid cells sum to one within float32 rounding. |
| `output.labels` | One uint32 per cell containing the winning class index. The first class wins ties. |
| `output.validity` | One uint32 per cell, set to one when an eligible tile contributes finite predictions. |
| `output.weightSum` | One float32 per cell summing eligible tile weights. |
| `output.status` | One uint32 per field for `complete`, `approximation`, `tileCount`, `batchCount` and `budgetLimitedBatchCount`. |

Missing cells have label `0xffffffff`, NaN probabilities and zero validity and weight.
Failed convolutions and nonfinite EdgeNeXt covariance moments or scores exclude the affected
tile. Extreme finite query and key values can overflow the float32 covariance products.
EdgeNeXt uses a float32 approximation to Gaussian-CDF GELU.

Add the contributor using `graph.add(new GPURasterCloudMask(props))`. The
`estimatedCommandNodeCount` includes the final softmax when present. Use `graphPartitionCount`
to size a multiple-graph submission. Set `graphPartition.index` and import the same correction,
mosaic and status storage across partitions. Submit partitions in order and replay from
partition zero. A partial checkpoint exposes blended logits at cells with positive
`output.weightSum`.
`output.status.complete` becomes one at the final checkpoint after softmax publishes the
probabilities. The caller owns all public buffers.

{/* lens:GPURasterCloudMask */}

### Cloud-mask tile blending

In the synthetic V4 fixture, column 16 receives thick-cloud logits of −1 and +12 with weights
1 and 1/9. Their weighted mean is +0.3 and selects thick cloud after stitching. The left tile
alone selects clear, as does a weighted mean of the two tiles' softmax probabilities. The
regression compares the stitched mosaic with independently evaluated tiles and checks probability,
class and validity words at cells covered by only one tile. The fixture uses illustrative
weights. Large-image memory qualification and trained-checkpoint comparisons remain open.

To assemble a cloud mosaic from cached artifacts, retain each full tile's four pre-softmax logit
planes and validity. Use the same global tile lattice, exclude invalid predictions when
replaying through `GPUTiledInference`, and apply softmax once to the stitched logits. The
WebGPU regression captures standalone tile logits at a progressive checkpoint before
`GPURasterCloudMask` softmax-normalizes `output.probabilities` in place. It compares a mosaic
stitched from one resident and one newly evaluated tile with a fully recomputed mosaic.
A dedicated production logit output and cache-serving integration remain open.
[Viewport cache API](./raster-embeddings.md#tiledinferenceviewportcache) · [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/cloud-mask-tiled-adapter.node.spec.ts) · [WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/cloud-mask-tiled-adapter.spec.ts)

## `GPURasterBackscatter`

Import the radar contributors from `@luma-contributors/analysis/raster-analysis` and add each
contributor to a command graph with `graph.add(contributor)`. For `GPURasterBackscatter`, set
`encoding` to `'intensity'` for already-linear power or `'decibels'` for power dB. The dB
path computes 10 to the power of dB/10. Linear zero is valid. Negative intensity, nonfinite
values, masked cells and inputs above 385.318359375 dB on the dB path produce NaN and zero
validity. The ceiling allows for float32 exponent rounding. Very small powers may underflow
to zero on the GPU.

Provide a packed row-major float32 buffer band with identity scale and offset. The band can
supply a uint32 validity view and a native float32 nodata marker. All radar contributors use
the declared pixel order. The grid requires a finite affine with a finite nonzero determinant.
An overview level must be a nonnegative safe integer, and an optional level-zero origin must
contain two finite coordinates. The caller aligns every grid and band.

The converter, Lee filter and Galileo normalizer each take 1–16,777,216 cells. Their output
`values` and `validity` views have exactly one row per cell, and `status.complete` has one
uint32 word. The caller owns the views. Keep writable views disjoint from inputs and one
another. The converter and Galileo use one dispatch with up to six storage bindings. The
Lee filter uses one dispatch with up to seven. Each packed view must fit the device's
binding and alignment limits.

A supplied `inputComplete` word other than one invalidates all cells and clears
`output.status.complete`. Otherwise, one certifies that the whole grid was classified,
including intentional nodata. Each contributor exposes a borrowed `band` over its output
values and validity and a `grid` retaining the source affine and pixel orientation. Update
the source views and resubmit the compiled graph to process a new frame.

{/* lens:GPURasterBackscatter */}

## `GPURasterLeeSpeckleFilter`

Pass `converter.band` or an already calibrated linear-power band. With the converter, bind
its `output.status.complete` as `inputComplete` to propagate a failed frame. Supply a one-word
float32 parameter view and write `getGPURasterLeeSpeckleFilterParameterValues(noiseVariance)` before
submission. The parameter is the dimensionless variance of unit-mean multiplicative speckle,
equal to 1/ENL for a caller-supplied equivalent number of looks. Negative or nonfinite
replayed variance clears completeness and invalidates the whole output.

For a valid center p, the filter uses the mean μ and sample variance s² of the valid
window taps, dividing by n−1. If s² is positive, the estimate is
μ + max(0, 1 − noiseVariance × μ²/s²) × (p − μ). Flat windows retain their value. A
one-tap window, zero radius or zero noise variance preserves the valid center. The kernel
rescales powers before accumulating centered moments to avoid overflowing squared powers.

The square `radius` is fixed for the compiled graph and ranges from zero to eight source
pixels. Each of the two window walks has at most 289 taps. The default `borderMode: 'nodata'`
clips at the grid edge. `'clamp'` repeats edge and corner samples. Both modes skip invalid
taps and preserve an invalid center as nodata. For an interior tile, pass `requiredHalo`
to the raster halo planner and retain the processed core.

The binary64 fixture covers constant power, an isolated bright pixel and nodata windows.
A direct SNAP comparison can use `Speckle-Filter`, `filter=Lee`, `filterSizeX=3`,
`filterSizeY=3`, `estimateENL=false` and `enl=4` on linear intensity with clipped edges
and the same finite nodata marker. Compare valid centers with identical participating samples.
Translate masked centers explicitly because SNAP's branches can report a mean or involve
the nodata sentinel at those locations. Direct SNAP and public GRD comparisons remain open.
[SNAP Speckle Filter](https://step.esa.int/main/wp-content/help/versions/11.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html)

{/* lens:GPURasterLeeSpeckleFilter */}

{/* parameters: GPURasterLeeSpeckleFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterLeeSpeckleFilter` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterLeeSpeckleFilter`.

- Packer: `getGPURasterLeeSpeckleFilterParameterValues(noiseVariance)`, writes the `float32` parameter view.
  - `noiseVariance` (`number`)

{/* /parameters */}

## `GPUTesseraRadarPack`

Filter VV and VH separately for each acquisition. Lee preserves the caller's radiometric
reference and calibrated linear units. Supply terrain correction and co-registration upstream
as required by the checkpoint. For TESSERA Nano, pass aligned linear RTC VV and VH to the
`'linear-rtc'` route. It writes continuous float32 codes using
`clamp((20 * log10(power) + 50) * 200, 0, 32767)`, with valid zero power encoded as zero.
Unit power gives 10000 before encoder standardization. The `'prepared'` route passes through
model-ready values, including prestandardized values when the encoder has `standardize: false`.
[Copernicus TESSERA preprocessing](https://documentation.dataspace.copernicus.eu/APIs/openEO/openeo-community-examples/python/60_geospatial-embeddings/tessera/tessera-embedding.html)

One instance packs one orbit, with 1–64 pixels and 1–512 acquisitions. Supply one uint32
ordinal day per acquisition in `dayOfYear`. Days outside 1–365 and unusable VV or VH mask the
slot and write a zero triplet. Failed producers must publish zero validity on their bands.
The output is a packed float32 `[pixel, acquisition, (VV, VH, day)]` view and a uint32
`[pixel, acquisition]` mask. The last dispatch writes `status.complete` after every slot has
been classified, even when some slots are masked. The operation has one dispatch per
acquisition and up to eight bindings, subject to device ranges and alignment.

Bind the borrowed `packer.stream` record as `sentinel1Ascending` or `sentinel1Descending`.
The encoder admits at most 512 observations across both orbit inputs combined.

{/* lens:GPUTesseraRadarPack */}

## `GPUGalileoRadarNormalize`

For each filtered polarization, supply positive calibrated linear power in the checkpoint's
radiometric reference and set `polarization` to `'VV'` or `'VH'`. The contributor converts
power to 10 log10(power) and maps the polarization-specific pretraining mean ± two standard
deviations to [0, 1] without clamping. Zero power is nodata. With `timeCount: 1`, bind the
two borrowed bands to `groups.S1` in VV, VH order and supply the month separately. Prepared
normalized bands can go straight to `groups.S1`. For multiple acquisitions, supply one
band per polarization with pixel-major, acquisition-contiguous values and validity.
[Galileo normalization formula](https://github.com/nasaharvest/galileo/blob/main/src/data/dataset.py#L102-L163) · [Galileo pretraining statistics](https://github.com/nasaharvest/galileo/blob/main/config/normalization.json)

{/* lens:GPUGalileoRadarNormalize */}

### Focal statistics and terrain flattening follow-up

`GPUFocalStatistics` supplies a clipped focal mean, population standard deviation and
count for diagnostics. Multiply its population variance by n/(n−1) for n > 1 to obtain
the sample variance used here. A matching Lee result also needs the center mask, chosen
edge rule and variance-dependent gain. `GPURasterNeighborhood` provides a linear stencil.

For a future local-incidence calculation, use the affine-aware slope, aspect and validity
from `GPUTerrainDerivatives` with the DEM-to-sensor look vector on the same grid.
`GPUReliefShading` illustrates the terrain normal convention. SNAP-style radiometric
terrain flattening also needs illuminated-area normalization in radar geometry, with
DEM facets, visibility, shadow, layover and the supplied radiometric reference.
[SNAP Terrain Flattening](https://step.esa.int/main/wp-content/help/versions/9.0.0/snap-toolboxes/org.esa.s1tbx.s1tbx.op.sar.processing.ui/operators/TerrainFlatteningOp.html)

## `RPC00BTransform`

Import the three CPU point-transform classes from `@luma-contributors/analysis/raster-analysis`.
Construct `new RPC00BTransform({model, imageOrigin})` with caller-decoded RPC00B coefficients.
The class captures one camera at construction. Call `geographicToPixel([longitude, latitude, height])`
or `pixelToGeographic([line, sample], height)` for binary64 point results. Longitude and latitude
are in degrees in the camera datum. Height is ellipsoidal meters.

Pixels use tile-relative `[line, sample]` coordinates. `imageOrigin` is the full-image integer
index of the first pixel of the tile. Choose `pixelInterpretation: 'point'` for integer pixel
centers or `'area'` for GDAL's pixel-corner coordinates. For example, the first pixel center is
`[0.5, 0.5]` in the area convention. Both CPU graph operations use the same option.

The inverse starts at the camera's ground longitude and latitude offsets. It holds height fixed
and uses the analytic RPC00B Jacobian in normalized ground coordinates. It tries one full Newton
step and up to seven successive halvings per update, accepting only a strict decrease in Euclidean
pixel residual. A pivot ratio below `1e-6` after row scaling and equilibration indicates a
singular or numerically ill-conditioned Jacobian. Convergence requires a usable Jacobian
and a residual at or below `maximumReprojectionResidual`.

| Result | Meaning |
| --- | --- |
| `validity` | One if a finite candidate and residual are available. |
| `status.converged` | One if the solve meets the residual and Jacobian criteria. Require this flag to accept a solved point. |
| `status.iterationCount` | Accepted Newton updates, excluding rejected trials. |
| `status.iterationLimitReached` | The update budget ended before convergence. |
| `status.singularJacobian` | The local Jacobian was singular or too ill-conditioned. |
| `status.stalled` | The solve could not make a usable improving step or certify the derivative arithmetic. |

An invalid inverse request or an unavailable seed projection returns NaN coordinates and
residual with zero validity and diagnostics. A finite estimate can survive a budget exit or
singularity. The solver finds a local root on the camera's longitude branch. A singular seed,
multiple roots or a query outside the calibration footprint can prevent recovery of the
intended point. Apply the calibration footprint and any longitude wrapping in the caller.
Polynomial sums and the unscaled rational quotient must stay finite in binary64, even when
the mathematical pixel coordinate is finite. Nonfinite derivative arithmetic prevents
inverse certification.

### `RPC00BTransform` parameters

| Property | Type | Default and contract |
| --- | --- | --- |
| `model` | `RPC00BModel` | Required, decoded RPC00B camera. |
| `imageOrigin` | `RPC00BLineSample` | `[0, 0]`, full-image integer origin in line/sample order. |
| `pixelInterpretation` | `'point' \| 'area'` | `'point'`, integer pixel centers. Use `'area'` for pixel-corner coordinates. |
| `spatialContext` | `GPUSpatialContext` | Longitude/latitude context with ellipsoidal height. |
| `denominatorTolerance` | `number` | `1e-6`, in `[0, 1)`. Rejects cancellation relative to the sum of absolute denominator contributions. A zero tolerance still rejects exact poles. |
| `maximumIterations` | `number` | `20`, integer from 0 through 64. |
| `maximumReprojectionResidual` | `number` | `1e-6` pixels, finite and nonnegative. |
| `id` | `string` | `rpc-transform`, used in validation errors. |

### `CPURPCGeographicToPixelOperation`

For a mixed graph, construct `CPURPCGeographicToPixelOperation` with the same camera options
except the two inverse limits. Supply `pointCount` and a named `ground` vector of packed
`float32x3` rows. Provide names for `output.lineSample` (`float32x2`) and `output.validity`
(`uint32`). Invalid or unrepresentable pixels are NaN with zero validity. The default operation
ID is `rpc-geographic-to-pixel`.

### `CPURPCPixelToGeographicOperation`

Construct `CPURPCPixelToGeographicOperation` with the camera options, inverse limits and
`pointCount`. Supply distinct names for the `lineSample` (`float32x2`) and `ellipsoidalHeights`
(`float32`) inputs. The tile-relative line/sample output of `GPURPC00BForward` can feed this
operation at the same image origin. Provide names for `output.ground` (`float32x3`),
`output.reprojectionResidual` (`float32`), `output.validity` (`uint32`) and the five
`output.status` columns listed above, each a point-aligned `uint32` vector. The default
operation ID is `rpc-pixel-to-geographic`.

Both named operations return one dense output row per input row in the original order.
`pointCount` is an integer from 0 through `CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT` (1,048,576).
At that cap the inverse result uses 40 MiB before executor copies. The two inverse bounds
have the same defaults as the host class. Construction rejects unsupported writable
status destinations.

After a host solve converges, the inverse graph operation rechecks the Jacobian at the
published float32 location. A singular published Jacobian clears convergence and sets
`singularJacobian`. The binary64 residual at that location and its stored float32 value must
both satisfy the tolerance. A nonfinite Jacobian, an excessive residual or a lost converged
candidate sets `stalled` and clears convergence. If rounded coordinates cannot be reprojected
or the residual cannot be represented, the row publishes NaN coordinates and residual, zero
validity, and retains the existing iteration count and host failure flags. Prefer the binary64
point class for precise absolute longitude and latitude.

Convert the resulting geographic point to the shared local Cartesian frame before using
it alongside pinhole intrinsics and world-to-camera extrinsics in two-view triangulation.
That conversion is a downstream caller responsibility.

The original fixtures use standalone analytic equations and forward/inverse values captured
with Rasterio 1.5.1 and GDAL 3.12.4. The mixed graph spec supplies the GPU forward stage and the
CPU inverse in one graph. Computation lens coverage is deferred until a fixed-height camera
scenario can show a converged estimate, an iteration-budget exit and a singular Jacobian.
[Fixture provenance](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-transform/rpc-transform-oracle.ts) · [Mixed graph spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.spec.ts)
