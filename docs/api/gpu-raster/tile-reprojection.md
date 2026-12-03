# GPURasterTileReprojection

Import from `@luma-contributors/analysis/raster-analysis`.

`GPURasterTileReprojection` explicitly assembles resident source tiles on the GPU, then delegates
projection and sampling to `GPURasterReprojection`. It implements `GPUCommandNodeProducer` and can
be added to a `GPUCommandGraph`. It does not fetch tiles or read source data back to the CPU.

### `GPURasterTileReprojection`

Pass `parameters` packed by `getGPURasterReprojectionParameterValues` to change source and
destination affines between encodings. Tile bounds remain fixed in source pixel coordinates;
resolution, rotation and origin can change while both grid shapes and pixel interpretations stay
fixed. The sampler composes same-CRS destination-to-source sample transforms in float64 before
packing, preserving identical grids on wide sheared lattices. It also supports double-single
projection output. Manual parameter buffers must use [reprojection layout version 3](./expansion.md#gpurasterreprojection),
which anchors same-CRS evaluation near source support to preserve large scale/translation cancellation.

## Source contract

Supply `sourceGrid`, `destinationGrid`, `sources`, `output`, and the existing reprojection options
`inverseProjection`, `method` and `noDataPolicy`. Each source has a borrowed `input: GPURasterBand` and
half-open integer `pixelBounds: [left, top, right, bottom]` relative to the top-left sourceGrid pixel.
Its packed row-major storage covers exactly that rectangle, including any supplied halo.
Bounds must be nonempty and contained in sourceGrid. Empty source lists are supported.
Construction captures both grids' dimensions and affine arrays as well as the tile routing plan.
Declared options, grid fields, tile descriptors and output bindings are read once, including
inherited fields and non-enumerable getters, before validation.
Each grid's CRS authority, well-known text and nested projection JSON are copied as JSON values
at construction. Later edits to either caller-owned CRS cannot change the sampler's same-CRS
comparison. CRS object members are compared by value regardless of member order, recursively;
array order remains significant (for example, axis arrays `[x, y]` and `[y, x]` differ).
Construct a new contributor to change CRS metadata. Incompatible projection input formats are
rejected before mosaic allocation. The affine packer compares source CRS against destination CRS
when `inverseProjection` is absent; it does not compare either grid with the compiled contributor.
Supplying an inverse projection permits different source and destination CRS. Changing both CRS
together to another matching pair also passes the unprojected packer's check. Between submissions,
the caller must keep both grids and the inverse projection consistent with the compiled contributor.
A rejected affine or unprojected source/destination CRS mismatch leaves the previous packet intact.
Changing the original grid objects afterward cannot shrink the mosaic, move validated bounds
outside its allocation, or change the sampler's initial geometry. Construct a new contributor
for a different grid shape; supported affine updates still go through the explicit parameter
buffer described above. GPU views and their contents remain borrowed.

Each input may be a buffer band or a selected channel of a texture band; the two forms may be
mixed in one source list. Texture extents equal the tile rectangle's width and height, rather than
the whole sourceGrid. Textures select one 2D mip/layer with `r32float`/`rgba32float`,
`r32uint`/`rgba32uint` or `r32sint`/`rgba32sint` matching the scalar band format. RGBA channels are
zero-based (default zero); single-channel textures require zero. Construction validates texture
shape, format, channel and the optional band validity mask through the published raster contract.
Texture handles must include `Texture.SAMPLE` usage. Supplied tile `input.scale` and `input.offset`
must remain finite after float32 conversion; invalid usage or calibration is rejected at construction.
Every source's graph ownership is checked before the mosaic clear or any scratch allocation.

Buffer bands are validated at construction against their own tile extent. Values and optional
validity each have one row per tile cell. Buffer-band calibration must remain finite in float32.
Float32 nodata accepts a finite float32 value or NaN. Integer nodata must fit the native format.

The sourceGrid declares one shared CRS, pixel interpretation, affine lattice and resolution for all
source tiles. Bounds select cells on that lattice. Mixed overviews, resolutions or CRS require
separate explicit alignment passes. Rotated and sheared affine lattices are supported. With
full-grid packing, use the selected finite window as `sourceGrid`. When adapting
`GPURasterTile` or `GPURasterTileHaloSource`, subtract that window's origin from their available
pixel bounds and use its affine. Use one overview level for all bounds. In automatic mode, keep
resident tile bounds in the supplied source grid's coordinates.

## Automatic source windows

Pass `maximumSourceWindowCellCount` and a one-row `uint32` view at
`output.status.candidateOverflow` together. Capacity is a positive integer up to the number of
`sourceGrid` cells. Omit both to assemble the full `sourceGrid` as before.

On every submission, the GPU maps all destination sample centers into source sample coordinates,
expands them by the selected filter's support and clips to `sourceGrid`. It reduces the result to
one rectangular window. This includes interior extrema and skips invalid projection results.
The sampler reuses the same projected positions. Writing a new affine packet changes the window
on the next encoding. Tile writes are clipped to that window and preserve source priority.

Supply resident tiles for the desired support, including any neighbors the filter needs. Tile
discovery and fetching remain caller responsibilities. Disjoint footprints still consume the
area of their enclosing rectangle. If the rectangle exceeds capacity, `candidateOverflow` is
1 and every destination value is NaN with validity zero. Empty support gives the same invalid
output with `candidateOverflow` set to 0. The flag is rewritten each submission.

## Priority, coverage and interpolation

Sources are ordered from low to high priority. Later sources overwrite earlier samples, including
invalid samples. This rule is stable across overlapping cores and halos; put authoritative cores
after lower-priority halo sources. Each band resolves its own raw nodata, validity, finite-value
checks, scale and offset before copying. Missing coverage and invalid samples produce output
validity zero and NaN values. Invalid higher-priority samples do not fall back to older tiles.

All interpolation taps resolve from the assembled mosaic and can cross tile seams. Both
contributors accept `method: 'nearest' | 'bilinear' | 'cubic' | 'lanczos-3'` (default
`'bilinear'`) and `noDataPolicy: 'propagate' | 'renormalize'` (default `'propagate'`). Unknown
options reject at construction. See [interpolation and nodata](./expansion.md#interpolation-and-nodata)
for the signed weights, magnitude limits and validity rules. When manually dividing work into
independent windows, include filter support as needed around the required sample centers. Bilinear
can need one neighboring cell per axis, Keys cubic two and Lanczos-3 three.
Nearest sampling compares the fractional coordinate to 0.5 before incrementing the integer part.
Exact half-cell ties select the higher index; representable coordinates just below a tie select
the lower index without rounding an added 0.5.

Projection remains destination driven. An explicit inverse projection is required when destination
and source CRS differ. Projection-domain invalidity propagates to output validity. Coordinates and
samples are float32; double-single inverse projections are supported by the sampler. The adapter adds no longitude wrapping.
Use local coordinates and bounded windows when large world origins would lose pixel precision.

## Continuous values and native integer labels

`method: 'nearest'` alone still returns calibrated **continuous float32** `output.values`.
Integers beyond 2^24 may round, so do not use that output to recover categorical IDs.
For exact labels, additionally request `output.labels` with format `uint32` or `sint32`, matching
every source band. This route requires explicit `method: 'nearest'`, integer inputs of one common
format, and identity calibration (`scale: 1`, `offset: 0`). Native nodata is compared before any
float conversion, and mosaic assembly preserves label bits.

Always request/read `output.validity` alongside labels: zero means the label word is unspecified;
nonzero makes that destination label usable. For uint32 input `[16777216, 16777217]` and identity geometry,
`method: 'nearest', output: {values, validity, labels}` preserves both exact label words with
validity `[1, 1]`, while continuous float32 values are `[16777216, 16777216]`.
With unit cells, shifting the destination origin by half a source cell in the positive X
direction selects exact ID `16777217` then outside support: validity `[1, 0]`, and the second
label word is unspecified. Nearest ties select the higher source index; no extrapolation occurs.
`output.values` remains required alongside optional native labels. A missing tile or native nodata
makes validity zero. A supplied native nodata sentinel must be an integer in the selected uint32
or sint32 domain. This is the same
[integer-label route as single-grid reprojection](./expansion.md#gpurasterreprojection).

## Resources and reuse

The two mosaic planes use eight bytes per sourceGrid cell by default or per configured capacity
cell in automatic mode. The full-grid continuous route can need two extra canonicalization
planes. Automatic planning adds up to 24 bytes per destination cell across five planes, plus
reduction partials. Tile conversion can process and allocate for a complete resident tile even
when its copy is clipped to the window. Every allocation and storage binding must fit the
device. Automatic selection and the signed filters limit source axes to `2^24` cells.
Automatic selection allows at most `2^31 - 1` destination cells before device limits because
it stores an interleaved coordinate pair per cell.

`estimatedCommandNodeCount` is `3 + 2 * sources.length` with full-grid packing, with an extra
22 reserved in automatic mode. Each route binds its own tile and the mosaic planes. The
automatic route also binds the computed window. Full-grid native-label sampling uses one fewer
node and avoids the two full-grid canonicalization planes. Construction checks the estimate
against 32,768 nodes before reading tile metadata. It accepts at most **16,382 source tiles**
with full-grid packing or **16,371** with automatic selection. Compile size and dispatch overhead
grow with tile count.

Changing borrowed input buffer or texture contents and executing the same compiled graph recomputes the mosaic
and output. Tile metadata and source order are graph topology: rebuild the contributor and graph when
they change. Routes use a private construction-time snapshot of the list, bounds, band calibration
and input bindings, retaining GPU view identities. Band and storage fields supplied through inherited
or non-enumerable properties are captured with the same calibration and channel meanings as own
enumerable properties. Replacing `contributor.props.sources`, changing
borrowed tile bounds or replacing borrowed bindings does not change an existing plan; updates to
the contents of the captured GPU buffers remain visible. After destroying the compiled graph,
call `contributor.destroy()` to release optional
projection resources. Borrowed input buffers remain caller-owned.

## Reference evidence

`test/oracles/raster-tile-reprojection.py` generates the checked-in JSON using NumPy 2.2.6 and
Rasterio 1.4.3 / GDAL 3.9.3. Rasterio directly checks interior horizontal and corner-seam bilinear
samples. Missing-support propagation, renormalization, and nodata-overwriting overlap priority are
explicit NumPy compositions; they are not claims of matching GDAL's edge-clamping behavior.

The focused tests cover shader parsing and eight-storage-binding limits with 32 source tiles, real
WebGPU core-device seam and corner-seam sampling, missing tiles, overlap priority, nodata, empty
coverage, and changed borrowed inputs on a reused compiled graph.

The signed-filter and window specs compare against a CPU sampling oracle. They cover projected
interior extrema, priority across resident tiles, overflow and empty support on affine replay,
integer-center support, and exact native nearest labels through a selected window.

{/* parameters: GPURasterTileReprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

## `GPURasterTileReprojection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterTileReprojection`.

- Packer: `getGPURasterReprojectionParameterValues(settings)`, writes `GPU_RASTER_REPROJECTION_PARAMETER_LENGTH` (20) `float32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPURasterReprojectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sourceGrid` | `GPURasterMetadata` | Input grid whose affine maps source pixel coordinates into its CRS. |
| `destinationGrid` | `GPURasterMetadata` | Output grid whose affine maps destination pixel coordinates into its CRS. |
| `inverseProjection` (optional) | `CompiledProjection` | Same compiled inverse projection used by the contributor. |

{/* /parameters */}
