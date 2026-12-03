---
title: Geospatial analysis
description: Datum-grid transforms, point buffers and spatial-context helpers layered on luma.gl GPU Project.
---

# Geospatial analysis

`@luma-contributors/analysis/geospatial-analysis` adds geospatial contributors that luma.gl does not
provide. Projection, distance, point-in-polygon, nearest-feature, grid-index and spatial-query
kernels are owned by luma.gl: see [`@luma.gl/graph/geospatial`](https://luma.gl/docs/api-reference/experimental/geospatial)
and [`@luma.gl/graph/gpu-project`](https://luma.gl/docs/api-reference/experimental/gpu-project).

| Export | Use it for |
| --- | --- |
| `GPUDatumGridTransform` | Bilinear horizontal and vertical datum corrections from caller-decoded grids, with optional velocity and paging. |
| `GPUGeoParquetTable` | GPU decoding of framed GeoParquet pages into packed XY geometry and row-aligned scalar columns. |
| `GPUPointBuffer` | Inscribed circle vertices around points in geographic or planar coordinates. |
| `CPUA5PointToCellOperation`, `computeA5PointToCellOnCPU` | Reference A5 0.8 keys and validity from WGS84 longitude and latitude. |
| `GPUA5PointToCell`, `GPUA5PointToCellOperation` | GPU lookup of A5 0.8 keys with row validity, flags and batch status. |
| `GPUA5CellAggregation`, `GPUA5CellAggregationOperation` | Counts and optional numeric statistics per native A5 cell. |
| `createA5DGGSJSON`, `createOGCHealpixDGGSJSON` | Numeric zone data for a caller-defined A5 DGGRS or OGC HEALPix. |
| `GPUAdaptiveS2PredicateFilter` | Certifies orientation and proper minor-arc crossing in packed direction rows. |
| `createAdaptiveS2PredicateOperations`, `CPUAdaptiveS2PredicateOperation`, `computeAdaptiveS2PredicatesOnCPU` | Resolves uncertain spherical predicates and reports validity and fallback counts. |
| `CPUS2CoveringMinimizationOperation`, `computeS2CoveringMinimizationOnCPU` | Coarsens a complete S2 cell union within a cell budget. |
| `GPUS2CoveringMinimization`, `GPUS2CoveringMinimizationOperation` | Normalizes and coarsens a complete S2 cell union on the GPU. |
| `getGeographicViewportBounds` | Padded geographic viewport bounds from explicitly packed XY or XYZ batches. |

Contributors implement `GPUCommandNodeProducer`. `graph.add(contributor)` declares their work on a
caller-owned `GPUCommandGraph`; it does not compile the graph, submit commands, or read results
back.

Source implementations live in the `a5-cells`, `datum-grid-transform`, `geoparquet-table`,
`point-buffer` and
`viewport-bounds` family folders. The package entry exposes their public exports.

## `GPUDatumGridTransform`


Shifts longitude, latitude and height with ordered regular grids. For unpaged grids, coverage
extends `1e-5` beyond the bounds in grid coordinates. Covered positions outside the bounds are
clamped to the grid edge for interpolation. The first covering grid wins, including on shared
edges and within that margin. Nodata in the selected grid fails the row. Each row gets a status
word from `GPU_DATUM_GRID_TRANSFORM_STATUS` (`success`, `invalid`, `noCoverage`, `nodata`,
`inverseExhausted`) or `GPU_DATUM_GRID_TILE_NOT_RESIDENT` for a paged miss.

The horizontal inverse can apply up to `maximumIterations` updates (default 16, maximum 1024)
to bring the residual `forward(result) - input` within `tolerance` degrees (default `5e-9`,
about 0.56 mm, with a minimum of four float32 spacings of the shift itself). The inverse always
takes at least one update, so a shift smaller than the tolerance is still applied. Pass
`positionsLow` and `output.positionsLow` to retain detail below the float32 spacing of a
coordinate. Packed position and status views or identically chunked rows are supported.

The constructor copies and validates the ordered grid records. Each origin and spacing tuple must
contain two components. Samples and masks are borrowed packed GPU views, decoded by the caller.

```ts
import {Buffer, type Device} from '@luma.gl/core';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUDatumGridTransform,
  decodeGPUDatumGridTransformPositions
} from '@luma-contributors/analysis/geospatial-analysis';

declare const graph: GPUCommandGraph;
declare const device: Device;
declare const positions: GraphDataView<'float32x3'>; // longitude/latitude degrees, height in metres
declare const positionsLow: GraphDataView<'float32x3'>; // residuals aligned with positions
declare const samples: GraphDataView<'float32x3'>; // shifts in degrees/degrees/metres
declare const mask: GraphDataView<'uint32'>; // one nodata flag per grid sample
const outputUsage = Buffer.STORAGE | Buffer.COPY_SRC;
const shiftedPositionsBuffer = device.createBuffer({
  id: 'shifted', byteLength: Math.max(1, positions.length) * 12, usage: outputUsage
});
const shiftedPositionsLowBuffer = device.createBuffer({
  id: 'shifted-low', byteLength: Math.max(1, positions.length) * 12, usage: outputUsage
});
const statusBuffer = device.createBuffer({
  id: 'datum-status', byteLength: Math.max(1, positions.length) * 4, usage: outputUsage
});
const shiftedPositions = graph.createDataView(
  graph.importBuffer({id: 'shifted', byteLength: shiftedPositionsBuffer.byteLength, usage: outputUsage}, shiftedPositionsBuffer),
  {format: 'float32x3', length: positions.length}
);
const shiftedPositionsLow = graph.createDataView(
  graph.importBuffer({id: 'shifted-low', byteLength: shiftedPositionsLowBuffer.byteLength, usage: outputUsage}, shiftedPositionsLowBuffer),
  {format: 'float32x3', length: positions.length}
);
const statusWords = graph.createDataView(
  graph.importBuffer({id: 'datum-status', byteLength: statusBuffer.byteLength, usage: outputUsage}, statusBuffer),
  {format: 'uint32', length: positions.length}
);

graph.add(
  new GPUDatumGridTransform({
    positions, // GraphDataView<'float32x3'>: longitude, latitude, height
    positionsLow,
    samples, // GraphDataView<'float32x3'>: longitude, latitude, height shifts
    mask, // GraphDataView<'uint32'>: zero marks nodata
    grids: [{width: 3, height: 3, sampleOffset: 0, origin: [-1, -1], spacing: [1, 1]}],
    operation: 'combined',
    direction: 'forward',
    // Replace these IDs with the vertical references of the decoded grid.
    sourceVerticalReference: 'source-height-datum',
    targetVerticalReference: 'target-height-datum',
    heightUnitMeters: 1,
    output: {positions: shiftedPositions, positionsLow: shiftedPositionsLow, status: statusWords}
  })
);

// Call only after encoding and submitting this graph's work.
async function readShiftedOutput() {
  const [high, low, status] = await Promise.all([
    readPackedBuffer(shiftedPositionsBuffer, 0, 'float32', positions.length * 3),
    readPackedBuffer(shiftedPositionsLowBuffer, 0, 'float32', positions.length * 3),
    readPackedBuffer(statusBuffer, 0, 'uint32', positions.length)
  ]);
  return decodeGPUDatumGridTransformPositions({positions: high, positionsLow: low, status});
}
// After the reads and compiled-graph destruction, destroy all three caller-owned output buffers.
```

The output buffers above are caller-owned and declare `Buffer.COPY_SRC` for host readback;
`readPackedBuffer` uses the buffer's asynchronous read path. Storage usage alone does not permit
a staging copy. See the [shared first-run lifecycle](/docs/api/README#shared-first-run-lifecycle)
for compilation, submission and cleanup. Combined and vertical operations require explicit source
and target vertical-reference IDs; grid height shifts are metres and `heightUnitMeters` declares
the input/output height unit.

Grid and position longitudes are compared as plain numbers, so a grid spanning the antimeridian is
expressed on one continuous branch (for example 170 to 190) with positions on that branch.

### Epoch-aware datum grid transforms

Give a grid a `velocity` descriptor with a `sampleOffset` into the same packed `samples` and
`mask` views and a `referenceEpoch` in decimal years. The velocity plane uses the base grid's
lattice. Convert raw rates to longitude degrees, latitude degrees and signed height metres per
decimal year. A velocity-only model uses a valid zero-valued base plane. Static and epoch-aware
grids can share the same ordered list.

Supply `epochParameters` exactly when a descriptor has a velocity plane. It is a packed
two-word `GraphDataView<'float32'>` from `getGPUDatumGridEpochParameterValues(targetEpoch)`.
Write new words to a `GPUParameterBuffer` to replay the graph at a different decimal year.
At each sampled location, the transform adds the bilinear velocity multiplied by
`targetEpoch - referenceEpoch` to the bilinear base correction. The inverse uses that same
field in horizontal iteration and evaluates the vertical correction at the recovered source.

Equal encoded epochs require only the four base corners. Distinct encoded epochs require all
four base and all four velocity corners to be finite and usable, including corners with zero
weight. A selected resident velocity grid reports status 1 for a nonfinite target epoch or
elapsed interval before checking corner masks. A nonfinite adjusted correction also reports
status 1. Epoch equality is limited by the two-word encoding. Elapsed years and adjusted
corrections use float32 arithmetic. This model uses constant rates. Event steps, rate changes
and conversion from geocentric velocity are caller preparation.

### `GPUDatumGridTileCache`

Construct `GPUDatumGridTileCache` with `device`, immutable `grids` in global priority order, an
application-owned `readTile(tileIndex, signal)` decoder, `maximumResidentTiles` and
`maximumResidentBytes`. The cache accepts 1–512 tile descriptors and a resident tile cap of
1–512. Each tile needs every sample row and column required to interpolate its outer cells.
Declare a tile's `referenceEpoch` to require a velocity plane from its decoder. The decoder
can return typed-array subarrays, including from another realm. The cache copies their declared
byte windows.

Decoded CPU and uploaded GPU pages each obey the byte cap. Least-recently-used unpinned pages
are evicted under either the tile or byte cap. A request must fit around the current pins.
Each upload and each working set binding is also limited by the device. Inspect `stats` for
residency, bytes, hits, misses, evictions and pins.

Acquire a working set with `await cache.acquireTiles(tileIndices)`. Import it with
`pages.importToGraph(graph)` and spread the returned `grids`, `samples` and `mask` into
`new GPUDatumGridTransform(...)` before calling `graph.add`. A compiled graph has a fixed
working set. Choose the set using the input footprint and include tiles that an inverse update
may visit. A single selected page is used in place. With several pages, the graph adds one
packing dispatch per page. It owns 16 bytes of transient storage per packed base or velocity
sample, separate from the cache's uploaded-page budget.

In a paged grid descriptor, `resident: true` or `resident: false` selects the closed footprint
between the first and last sample coordinates. The endpoints are compared before rounding the
interpolation index and must have finite float32 high words. Adjacent tiles need coincident
encoded endpoints for a shared edge. Global descriptor order resolves an exact shared edge
or overlap, then interpolation clamps for rounding. The first covering descriptor also wins
when its page is absent, including on a later inverse update. That row gets NaN positions and
status 16 (`GPU_DATUM_GRID_TILE_NOT_RESIDENT`). The status decoder exposes
`tileNotResident: true` for a miss. Status 2 indicates no covering descriptor, and status 4 indicates nodata.
Select a new working set and retry missed rows as needed.

Keep each page set leased through all submissions using its graph. Release an unused or
completed set with `pages.release()`, or call `pages.releaseAfter(fence)` with a
post-submission completion promise. Destroy stale compiled graphs to reclaim their scratch.
Call `cache.destroy()` when retiring the cache.

### Read split positions without losing the residual

With both low ports supplied, read back high and low XYZ components and the row statuses together.
`decodeGPUDatumGridTransformPositions({positions, positionsLow, status})` returns
`{positions: Float64Array, status: Uint32Array}` in source row order. Longitude and latitude are
degrees; height retains the grid's height unit. Each chunk has three components per row and one
status per row; low chunks must match the high chunks exactly. Typed arrays, `Uint8Array` byte
windows and `ArrayBuffer` readbacks are accepted. Misaligned lengths or chunk counts reject.
Failed rows retain their values, normally NaNs: consult the unchanged status word before use.

```ts
import {
  decodeGPUDatumGridTransformPositions,
  GPU_DATUM_GRID_TRANSFORM_STATUS
} from '@luma-contributors/analysis/geospatial-analysis';

// Two aligned one-row readbacks: one success and one failed row with NaN coordinates.
const high = Float32Array.of(120, 30, 0);
const low = Float32Array.of(0.000001, 0, 0);
const decoded = decodeGPUDatumGridTransformPositions({
  positions: [high, Float32Array.of(NaN, NaN, NaN)],
  positionsLow: [low, Float32Array.of(0, 0, 0)],
  status: [Uint32Array.of(0), Uint32Array.of(GPU_DATUM_GRID_TRANSFORM_STATUS.noCoverage)]
});
// Complete result: six coordinates [about 120.000001, 30, 0, NaN, NaN, NaN], statuses [0, 2].
const oneChunkEquivalent = Float64Array.from(high, (value, index) => value + low[index]);
// decoded.positions[0] and oneChunkEquivalent[0] are about 120.000001.
const roundedAgain = high.map((value, index) => value + low[index]);
// roundedAgain[0] is 120: Float32Array.map stores its result back into float32.
```

{/* lens:GPUDatumGridTransform */}

{/* parameters: GPUDatumGridTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDatumGridTransform` parameters

Import from `@luma-contributors/analysis/geospatial-analysis`: `GPUDatumGridTransform`.

- Packer: `getGPUDatumGridEpochParameterValues(targetEpoch)`, writes the `float32` parameter view.
  - Input port: `epochParameters`.
  - `targetEpoch` (`number`)

{/* /parameters */}

## `GPUGeoParquetTable`

{/* lens:GPUGeoParquetTable */}

Decode one framed Parquet row group and materialize one GeoParquet geometry column as packed
XY positions and offsets. A caller-owned Parquet reader supplies the framed page batch, row
group row count and footer `geo` JSON. Use luma.gl’s published planner and immutable upload.
Supply all physical leaves of the selected geometry. Without `geometryColumn`, the contributor
selects the `primary_column` in the footer. The page plan, upload and destinations are fixed at
construction. Keep the upload and the output storage alive through submission.

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch,
  type LoadersGLParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {
  GPUGeoParquetTable,
  type GPUGeoParquetTableOutput
} from '@luma-contributors/analysis/geospatial-analysis';

declare const graph: GPUCommandGraph;
declare const device: Device;
declare const framedPages: LoadersGLParquetEncodedPageBatch;
declare const rowCount: number;
declare const geo: string;
declare const output: GPUGeoParquetTableOutput; // packed destination views on graph

const pageBatch = planGPUParquetEncodedPageBatch(framedPages, {requireGPU: true});
const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
const table = new GPUGeoParquetTable({pageBatch, inputBuffer, rowCount, geo, output});
graph.add(table);
// Add downstream command nodes before compiling and submitting the graph.
```

The contributor keeps input axis order and rounds coordinates to float32. `table.metadata`
describes the selected column. `readGeoParquetGeometryMetadata(geo, geometryColumn?)` reads the
same metadata without a graph. An omitted CRS means `OGC:CRS84`. An explicit `null` means the
CRS is unknown. Explicit PROJJSON, the edge model and any coordinate epoch are carried through.
Choose the downstream spatial context from that metadata.

### Geometry layout and status

`output.validity` and `output.sourceFeatureRows` have exactly `rowCount` entries. Source indices
are zero-based within the row group. Valid empty features retain validity 1 and have equal
adjacent offsets. Null and rejected features have validity 0. `geometry.featureOffsets` has
exactly `rowCount + 1` entries. Each terminal offset equals the live count at the next depth.
Secondary offset tails repeat their terminal value.

Use `kind: 'points'` with `positionCapacity` and the live prefix in `status.vertexCount`, or
`kind: 'lines'` with `positions`, `lineOffsets` and `status.lineCount`. The `'polygons'` layout
uses `positions`, `polygonOffsets`, `ringOffsets`, `status.polygonCount` and `status.ringCount`.
If a point consumer requires an exact-length view, import the same backing storage in its
graph and call `createGeoParquetPointGeometryView(graph, geometry, vertexCount)` with the
published or independently known live count. The adapter reuses the storage bytes.
Consumers that require complete geometry must check `status.complete`.

For WKB, let `bytes` be the decoded value byte length summed over the selected geometry pages.
Provide at least `max(1, floor(bytes / 16))` positions, `floor(bytes / 9) + 1` line or polygon
offsets, and `floor(bytes / 4) + 1` ring offsets as applicable. For native XY, provide at least
the planned physical count on one axis (one position for an empty group) and `slotCount + 1`
for each secondary offset array. Destination views have distinct backing storage. Each status
view is a one-word `uint32` buffer.

WKB publishes accepted features and counts rejected rows in `status.invalidCount`.
The native path suppresses live geometry when it rejects any features and counts distinct
rejected source features. If native layout damage makes feature ownership indeterminate,
`status.layoutInvalid` is 1 and `status.invalidCount` is 0. A V2 page starts at a
feature boundary. Framed V1 pages without an offset index may continue a feature if the preceding
slot defines the continued ancestor.

### Scalar attributes

For each requested column, supply `output.attributes[columnName]` with `rowCount` packed
`values` and `uint32` validity entries and a one-word `uint32` `complete`. Flat physical INT32
uses `sint32` and FLOAT uses `float32`. Both support PLAIN and BYTE_STREAM_SPLIT. Nulls publish
zero with validity 0. Values follow source row order across independent attribute page
boundaries. A layout failure clears validity for the affected page and sets that column’s
`complete` to 0. To normalize other attributes yourself, call `table.getDecodedAttributePages(graph)`
after adding the table.

### Limits

One row group and one materialized geometry column per graph. At most 32 planned pages,
32 projected physical leaves, 1,048,576 source rows or native geometry slots, 64 MiB each for
the immutable upload and the sum of planned decoded values, and 8,192 WKB bytes per feature.
Device binding limits also apply.

WKB supports XY Point, LineString and Polygon, including their multi-geometry equivalents,
with one family per column. A top-level empty Point is valid and has no vertices. Empty
MultiPoint members are rejected. Native XY uses canonical LIST nesting, required children,
matching X and Y page types and boundaries, and PLAIN or BYTE_STREAM_SPLIT. Dictionary-encoded
native coordinates and scalar destinations, optional native children, mixed geometry families,
geometry collections, Z coordinates, full-file framing and CPU fallback are outside this path.

- [GeoParquet 1.1](https://geoparquet.org/releases/v1.1.0/)
- [GeoArrow memory layouts](https://geoarrow.org/format.html#memory-layouts)
- [Parquet nested encoding](https://parquet.apache.org/docs/file-format/nestedencoding/)

### Frame and upload a complete GeoParquet file

`frameGeoParquetFile` takes a complete `Blob` or `Uint8Array` and a factory for a fresh,
unfiltered page source. Use `ParquetSource` from `@loaders.gl/tables/parquet/bundled` in the
factory. The source supplies decompressed encoded pages and the original Thrift schema from
`getMetadata({formatSpecificMetadata: true})`. Framing closes the source on success, refusal,
or cancellation. `geometryColumn` defaults to the footer's primary geometry column. For WKB
without declared geometry types, supply `geometryKind` when the caller knows the XY family.
`scalarColumns` defaults to an empty list. Pass `signal` to cancel framing.

```ts
import {
  frameGeoParquetFile,
  type GeoParquetFileOptions
} from '@luma-contributors/analysis/geospatial-analysis';

declare const file: Blob | Uint8Array;
declare const openSource: GeoParquetFileOptions['openSource'];

const frame = await frameGeoParquetFile(file, {
  openSource,
  scalarColumns: ['population']
});
```

The frame reports the selected geometry kind, CRS, edge model, coordinate epoch, and row groups
in file order. For each group, use `pageBatch` to create the immutable input buffer and use
`outputLengths`, `rowCount`, and `attributes` to allocate the caller-owned buffers. The lengths
are in elements and include terminal offset slots. Allocate the offset views for the selected
geometry kind. `attributes` maps each selected scalar name to its packed format. Pass the
group's `pageBatch`, `geo`, `geometryColumn`, and `rowCount` to `GPUGeoParquetTable` with those
buffers. Keep the buffers alive through GPU submission and check geometry and scalar status
before publishing. GPU coordinates keep source axis order and use float32. Add `rowOffset`
to each group-local source row for file lineage. When concatenating geometry offsets, add
the preceding groups' live count at the corresponding offset depth.

The file route checks the footer before reading data pages. It accepts top-level scalar
columns with bare or explicitly signed INT32 or unannotated FLOAT. It refuses unsigned INT32,
decimal, dates, and other logical interpretations of those physical types. The existing
framed constructor accepts physical words as described above. File framing accepts PLAIN or
BYTE_STREAM_SPLIT where the geometry and scalar layouts admit them. WKB can also use supported
dictionary and DELTA_LENGTH_BYTE_ARRAY pages. The file planner refuses DELTA_BYTE_ARRAY.
The geometry can have a nullable outer field. Optional native children, independently split
native X/Y pages, fixed-width dictionary output, mixed geometry families, and Z remain outside
the GPU file path.

File framing caps the source file and retained binary frame storage separately at 256 MiB
and accepts at most 1,024 row groups. The retained budget counts each distinct backing buffer
for pages, descriptors, and uploads. Before planning, framing checks column, page, and
dictionary value counts and bounds upload and descriptor storage. The reader may allocate
transient storage while reading the footer and decompressing pages. Each group has the limits
listed above, including at most 32 data pages, 32 projected physical leaves, 1,048,576 rows
or slots, and 64 MiB each of upload and decoded value bytes, plus graph and device limits.

`routeGeoParquetFileUpload` preflights every projected group before calling `uploadFramed`.
On framing refusal it gives `uploadFallback` the original file and the reason. Keep the original
bytes stable through the call. Cancellation and GPU callback failures propagate to the caller.
The caller owns the resources it allocates and can supply a whole-file fallback decoder.

Kepler's local and URL upload paths use this route for eligible declared WKB XY Point geometry
roles. The GPU route checks geometry and selected scalar status in every group, then reads back
the scalars for the existing Arrow publisher. Unsupported framing uses the whole-file
`parquet-wasm` decoder. A failed GPU certificate withholds publication. Both routes retain
binary64 WKB-derived map coordinates across scalar selections. With an omitted CRS, the map
uses OGC:CRS84. Recognized OGC:CRS84 and EPSG:4326 declarations use source XY as longitude and
latitude. EPSG:3857 WKB is converted to longitude and latitude in binary64. The derived map
field carries OGC:CRS84, and the original WKB and footer preserve the source CRS and epoch.
Unknown or unsupported CRS keeps the source table and withholds the associated geometry role.

## `GPUPointBuffer`

Writes `verticesPerRing` vertex offsets per point, with bearing `2 pi v / verticesPerRing`
clockwise from north. Geographic offsets are degrees of longitude and latitude, so a consumer holding
float64 centers adds them without losing the float32 precision of a small radius. The radius is a
per-frame parameter. In planar mode both radius and offsets use the input XY unit. In geographic
mode centers are longitude/latitude degrees, radius is metres, and offsets are degrees. The
spherical formula uses `GPU_POINT_BUFFER_EARTH_RADIUS_METERS = 6371008.8`. For radii above 10 km,
the kernel computes the latitude offset from the destination's horizontal projection. This
preserves precision for small latitude changes, including eastward and westward vertices on large
rings. The contributor exposes a frozen `props` snapshot for ring resolution, spatial context and
view bindings. The radius can be updated by writing to the borrowed `parameters` view's buffer.

```ts
import {createTransientView, type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import type {Device} from '@luma.gl/core';
import {GPUParameterBuffer, type GPUSpatialContext} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointBuffer,
  getGPUPointBufferParameterValues
} from '@luma-contributors/analysis/geospatial-analysis';

declare const graph: GPUCommandGraph;
declare const device: Device;
declare const points: GraphDataView<'float32x2'>; // longitude/latitude degrees
const offsets = createTransientView(graph, 'buffer-offsets', 'float32x2', points.length * 32);
const radiusParameters = new GPUParameterBuffer(device, {
  id: 'buffer-radius', format: 'float32', length: 2,
  values: getGPUPointBufferParameterValues(250) // metres
});
const sphericalContext: GPUSpatialContext = {
  coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'meters'
};
// For planar XY, use this context with radius and offsets in the native XY unit:
const planarContext: GPUSpatialContext = {
  coordinateSpace: 'planar', metric: 'native', units: 'native'
};
graph.add(
  new GPUPointBuffer({
    points, // GraphDataView<'float32x2'>
    parameters: radiusParameters.importToGraph(graph),
    offsets, // GraphDataView<'float32x2'>, verticesPerRing rows per point
    verticesPerRing: 32,
    spatialContext: sphericalContext
  })
);
// On later frames: radiusParameters.write(getGPUPointBufferParameterValues(newRadiusMeters)).
// Destroy the compiled graph before radiusParameters.destroy().
```

Supply `spatialContext` at construction. A planar context may declare `units: 'meters'` when XY
itself is in metres. A geographic context may omit `sphereRadius` or specify exactly 6371008.8
metres and uses the great-circle metric in metres.

Antimeridian wrapping is left to the consumer, which must wrap `center longitude + offset` into
[-180, 180]. Latitude offsets are clamped so that `center + offset` stays within [-90, 90].

{/* parameters: GPUPointBuffer generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPointBuffer` parameters

Import from `@luma-contributors/analysis/geospatial-analysis`: `GPUPointBuffer`.

- Packer: `getGPUPointBufferParameterValues(radius)`, writes `GPU_POINT_BUFFER_PARAMETER_LENGTH` (2) `float32` values.
  - `radius` (`number`)

{/* /parameters */}

## Geographic viewport bounds

`getGeographicViewportBounds(positionBatches, positionSize: 2 | 3)` returns
`[west, south, east, north] | null`, in degrees. Size 2 reads every XY pair; size 3 reads every
XYZ triple and ignores Z. Each batch length must be a multiple of the declared size. Empty
input returns `null`. XY must be finite and longitudes canonical in [-180, 180].

```ts
import {getGeographicViewportBounds} from '@luma-contributors/analysis/geospatial-analysis';

const bounds = getGeographicViewportBounds([Float32Array.of(10, 20, 11, 21, 12, 22)], 2);
// Geometry envelope: [10, 20, 12, 22]; returned viewport bounds: [9.9, 19.9, 12.1, 22.1].
const emptyBounds = getGeographicViewportBounds([], 2); // null
```

Viewport bounds include a 5% margin on each axis, at least a float32 relative epsilon, clipped
to longitude [-180, 180] and latitude [-90, 90]. They are not an unpadded geometry envelope.
Pass the position size explicitly for all batches. For continuous longitude branches or a compact
antimeridian fit, use `getGeographicViewportFit(batches, size)` and its center/span output.

## A5 point lookup

Use `computeA5PointToCellOnCPU(positions, {resolution, mask})` from
`@luma-contributors/analysis/geospatial-analysis`. It accepts packed `Float32Array` or
`Float64Array` longitude/latitude pairs in degrees and returns one little-endian `uint32x2`
key and one `uint32` validity word per row. Longitude must lie in [−180°, 180°] and latitude
in [−90°, 90°]. A masked, nonfinite or out-of-range row writes zero for both outputs. The
optional spatial context accepts WGS84 datum aliases. The A5 0.8.0 binary64 reference
chooses faces, quintants and boundaries at resolution 0–29. The row limit is 1,048,576.

### `CPUA5PointToCellOperation`

`CPUA5PointToCellOperation` accepts a named packed `float32x2` position input, optional named
`uint32` mask, `rowCount`, and `output: {cells, validity}` destination names. The mixed
executor materializes GPU-resident inputs for CPU lookup and uploads keys for downstream
GPU consumers. Use `GPUCellGeometry` with `family: 'a5'` for centres and boundaries.
A5 topology and A5 1.x keys remain open.

## `GPUA5PointToCell`

Import `GPUA5PointToCell` from `@luma-contributors/analysis/geospatial-analysis` to
classify GPU-resident positions into A5 0.8 cells. The outputs have one key,
validity word and flag per input row.

### `GPUA5PointToCell` parameters

- `positions` is a packed `float32x2` view of 0–1,048,576 WGS84 longitude/latitude
  pairs in degrees. Longitude spans −180° to 180° and latitude spans −90° to 90°,
  inclusive.
- `resolution` is an integer from 0 to 29. Resolution 29 is the last globally
  uniform A5 0.8 layout.
- `spatialContext` defaults to WGS84 longitude/latitude. A supplied datum must
  identify WGS84 (EPSG:4326).
- Optional `mask` is an equal-length packed `uint32` view. Nonzero selects the row.
- `output` holds caller-owned views. Use packed `uint32x2` for `cells` and packed
  `uint32` for `validity` and `flags`, each with the same length as `positions`.
  Supply one-row `uint32` views for `output.status.invalidCount`,
  `output.status.unresolvedCount` and `output.status.complete`.

Position and mask values can change between submissions. Resolution, spatial
context, row count, view layouts and port presence are fixed at construction.
Packed-view validation errors identify the contributor, operation ID and port path.

A resolved row has validity 1 and its native A5 0.8 key in low-word, high-word
order. All other rows have validity 0 and two `0xffffffff` words in the key.
The row flags are mutually exclusive.

| Flag | Meaning |
| --- | --- |
| 0 | Resolved |
| 1 | Masked |
| 2 | Selected with a nonfinite or out-of-range coordinate |
| 4 | Selected and in range, with an unresolved cell assignment |

`invalidCount` counts flag 2 and `unresolvedCount` counts flag 4.
`complete = 1` means every selected, in-range point has a key. Check
`invalidCount` separately for rejected coordinates.

The lookup maps WGS84 geodetic latitude to the authalic sphere, scores 12 faces and
up to five quintants, then searches at most 50 local candidates when checking
pentagon containment. It uses the published `dggs` and integer `fp64` shader
modules and the [A5 0.8 projection and tiling](https://github.com/felixpalmer/a5/tree/v0.8.0/modules).
The local search stays within one face and quintant. Near ties, pentagon edges
and rows that need a reflected-face or cross-quintant search can be unresolved.
Exact poles resolve to polar base faces at resolution 0 and are unresolved at
deeper resolutions. Use `computeA5PointToCellOnCPU` for the binary64 reference's
boundary and fallback choices.

For a nonempty batch, pass `output.cells` to `GPUA5CellAggregation` as `cells`
and `output.validity` as `mask`, using the same resolution. The table represents
resolved points. Lookup status tracks input coverage, while aggregation status
tracks acceptance and capacity at the aggregation stage. An empty batch reports
zero invalid and unresolved rows and `complete = 1`. For that batch, skip
aggregation and return an empty cell table. If exposing table status, report
`complete = 1` and zero for `count`, `requiredCount`, `invalidCount` and `overflow`.

### `GPUA5PointToCellOperation`

The named operation takes graph value names for `positions`, optional `mask`,
and every destination in `output`. Supply `rowCount` to declare the input, key,
validity and flag lengths. For nonempty batches, use the same named key and
validity values as `cells` and `mask` for `GPUA5CellAggregationOperation`.

{/* lens:GPUA5PointToCell */}

## `GPUA5CellAggregation`

Supply a single packed `uint32x2` view of native A5 0.8 keys and their `resolution` (0–29).
An optional packed `uint32` `mask` keeps nonzero rows. An optional packed `float32` `values`
view enables any of `output.sum`, `output.minimum` and `output.maximum`. Aggregation excludes
malformed or wrong-resolution keys, masked rows and rows with a nonfinite supplied value.

Each caller-owned per-cell view holds exactly `cellCapacity` rows. The input and capacity
each accept 1–1,048,576 rows, subject to device limits. Stable sorting on both key words, a
run-start scan and fixed-order reductions publish distinct cells in ascending unsigned key
order with exact `uint32` `rowCount` values. Unused rows are zero. A float32 sum can overflow
on large finite inputs.

| Status view | Meaning |
| --- | --- |
| `count` | Number of written cell rows. |
| `requiredCount` | Number of distinct accepted cells before truncation. |
| `overflow` | One if capacity dropped cells. |
| `invalidCount` | Number of excluded input rows, including masked rows. |
| `complete` | One if the output contains every accepted cell. |

Supply all five one-row `uint32` views. On overflow, the lowest unsigned keys keep their full
per-cell statistics. Resolution, capacity and port presence are fixed when the graph is built.
Buffer contents can change on each submission.

### `GPUA5CellAggregationOperation`

In a mixed graph, use `GPUA5CellAggregationOperation` with named inputs and destinations.
For nonempty lookup batches, pass the CPU or GPU lookup's `output.cells` to
`cells` and its `output.validity` to `mask`.

{/* lens:GPUA5CellAggregation */}

## DGGS-JSON zone data

`createA5DGGSJSON` and `createOGCHealpixDGGSJSON` accept exact bigint keys or little-endian
aggregation readback and numeric property columns aligned to the live keys. Readback that reports
capacity loss, unresolved work or an incomplete certificate throws. Keys must be unique and
belong to the chosen ancestor at the requested depth. Each property has one entry per descendant,
with `null` for missing or nonfinite data. Each document has one depth and up to 1,048,576 slots
per property.

For A5, supply a DGGRS definition URI with native A5 0.8 hexadecimal zone IDs and ascending
unsigned key order. A resolution-zero face has five children. Subsequent refinements have four.
The exporter serializes the parsed URI with escapes.

For OGC HEALPix, use `getWGS84AuthalicLatitude` to convert geodetic latitude before HEALPix
indexing. Pass `latitudeModel: 'WGS84-authalic'` and use keys indexed on that latitude model at
the zero-degree prime meridian. Set `scheme` to `'nested'` or `'uniq'`. The `ancestor` is
always a nested key. The exporter remaps root IDs and emits Annex B.8 text ZIRS and scanline
order. Ancestor orders 0–25 use text levels A–Z. Cell order is at most 26 and at most ten
levels finer than the ancestor. [OGC API – DGGS Part 1, Annex B.8](https://docs.ogc.org/is/21-038r1/21-038r1.html)

OGC Requirement 24F specifies `null` for missing slots. The published schema uses
`type: "number"` with `nullable: true` for data items. Draft 2020-12 validators enforce the
numeric type on those items and reject sparse packets with `null`. Dense finite packets and
sparse packets have separate tests for the numeric item rule and the required missing-value
representation. Full-document validation is a separate qualification.
[OGC Requirement 24](https://docs.ogc.org/is/21-038r1/21-038r1.html#_req_data-json_content) ·
[Published DGGS-JSON schema](https://github.com/opengeospatial/ogcapi-discrete-global-grid-systems/blob/master/core/schemas/dggs-json/dggs-json.json)

## `GPUAdaptiveS2PredicateFilter`

Import the filter from `@luma-contributors/analysis/geospatial-analysis`. Each of `first`,
`second` and `third` is a packed `GraphDataView<'float32x3'>` with the same 1–262,144 rows.
Supply `fourth` only for `predicate: 'crossing'`. Directions represent longitude and latitude
as finite nonzero xyz vectors with each component in [-1, 1]. Unit length is optional. The
spatial context uses longitude/latitude with great-circle edges.

For `'orientation'`, the predicate is the sign of `dot(cross(first, second), third)`. For
`'crossing'`, `first`–`second` and `third`–`fourth` are the two minor arcs. A proper interior
crossing has relation 1. Disjoint arcs, touches, overlaps, and coincident or antipodal
endpoints have relation 0.

The filter writes one `sint32` band code per row to the caller-owned `output`. Certified
orientation signs are -1 and 1. Certified crossing relations are 0 and 1. Code 2 requests a
CPU recheck. Code 3 marks an invalid direction. The filter uses a float32 determinant band of
`2 ** -17`. A certified sign contradiction resolves a crossing pair as disjoint even if
another determinant falls inside the band.

{/* lens:GPUAdaptiveS2PredicateFilter */}

### Adaptive predicate operation forms

Add the stages returned by `createAdaptiveS2PredicateOperations(props)` to a mixed `GPUGraph`
in returned order. Set `rowCount` to the common length of the direction columns. Give `band`
an unused logical graph value name and use distinct output
names for `relation`, `validity`, `status.uncertainCount` and `status.invalidCount`. The mixed
executor materializes the band vector and can read back GPU-resident input directions. The
CPU stage rechecks uncertain rows with guarded float64 determinants and uses exact dyadic
arithmetic when float64 still cannot certify a sign.

### `CPUAdaptiveS2PredicateOperation`

For CPU-only execution, add `new CPUAdaptiveS2PredicateOperation(props)` with the same input
and final output names and omit `band`. `computeAdaptiveS2PredicatesOnCPU(predicate, input)`
accepts packed `Float32Array` direction columns and returns `Int32Array` `relation`,
`Uint32Array` `validity`, and two one-row `Uint32Array` status values. An invalid row has
relation 0 and validity 0. `uncertainCount` includes exact degeneracies that reach the resolver.
The CPU and mixed paths can report different fallback counts near the band boundary while
producing the same relation and validity.

### Symbolic S2 orientation and crossing

Set `signConvention: 's2-symbolic'` at construction in `createAdaptiveS2PredicateOperations`
or `CPUAdaptiveS2PredicateOperation`, or pass `'s2-symbolic'` as the optional third argument
of `computeAdaptiveS2PredicatesOnCPU`. The default, `'geometric'`, returns zero for exact
coplanar orientations and tests strict minor-arc crossings on the supplied directions.

An unsupported convention raises `AnalysisValidationError` with code `INVALID_OPTION`,
path `signConvention`, the supplied value in `received`, and both accepted conventions
in `expected.values`.

On a CPU fallback row, symbolic mode resolves an exact zero determinant between distinct
points using S2's coordinate perturbation. It orders the supplied binary32 xyz triples
lexicographically. Equal triples, including signed-zero variants, still give orientation
zero. Cycling the points preserves the orientation sign and swapping two reverses it.
Opposite directions are distinct, and positive rescaling can change a tie because the
rule uses the supplied coordinates. Every nonzero exact determinant keeps its sign.

Symbolic crossing tests the interiors of the perturbed arcs. Shared vertices and duplicate
edge endpoints give relation 0. Four distinct coplanar vertices can give relation 1, and
distinct antipodal endpoints select an arc under the same perturbation. Use geometric mode
for proper interior crossings of the original minor arcs.

Both conventions use the same input limits, validity rules and status counts on a given
execution path. The standalone GPU filter emits the same band codes in either mode.
A certified sign contradiction still rules out a crossing even when another determinant
is uncertain. The mixed executor materializes the band and any GPU-resident directions
needed by the CPU resolver.

[S2 orientation](https://github.com/google/s2geometry/blob/master/src/s2/s2predicates.h) ·
[S2 edge crossing](https://github.com/google/s2geometry/blob/master/src/s2/s2edge_crossings.h).

## `CPUS2CoveringMinimizationOperation`

Minimize one complete S2 cell union using named graph values in
`CPUS2CoveringMinimizationOperation` or packed arrays in
`computeS2CoveringMinimizationOnCPU(input, options)`, both from
`@luma-contributors/analysis/geospatial-analysis`.

Provide low/high words as packed `uint32x2` `input.cells`, one `uint32x2` `input.counts` row
(`[written, required]`), and one legacy `uint32` `input.status` word. These can come from
`GPUS2PolygonCoveringOperation` or a `GPUS2CapCoveringOperation` with `capCount: 1`. For a
caller-prepared union supply matching counts and a zero status. `inputCapacity` is 1–65,536,
`maximumCellCount` is 0–65,536, and `minimumLevel` is 0–30 with a default of 0. Only the live
input prefix is inspected. Nonzero producer status, mismatched counts or counts above the
input capacity set `inputIncomplete = 1`. Malformed live IDs and IDs shallower than
`minimumLevel` increment `invalidCount`. Both conditions suppress the output.

Both modes remove duplicates and covered descendants, then replace complete groups of four
siblings with their parent. Exterior mode can also promote incomplete descendant groups. It
tries deeper ancestors first and ascending cell ID at each level. Each promotion can add
area, sets `approximation = 1` when used, and collapses newly formed sibling quartets before
testing the budget again. Interior mode uses only union-preserving merges.

The result is sorted, disjoint, and zero-padded through `maximumCellCount`. `requiredCount`
counts the selected cover before the final capacity clamp. On overflow, `count` describes the
available prefix, `overflow = 1` and `complete = 0`. An incomplete exterior prefix can leave
input cells uncovered. `complete = 1` certifies that the exterior union contains the supplied
union or that the interior union equals it. The producer's guarantee governs the original
region. Graph status destinations are seven one-row `uint32` values. The standalone function
exposes the same seven fields as numbers.

See the [S2 cell hierarchy](https://s2geometry.io/devguide/s2cell_hierarchy) and
[S2 predicate definitions](https://github.com/google/s2geometry/blob/master/src/s2/s2predicates.h).

## `GPUS2CoveringMinimization`

{/* lens:GPUS2CoveringMinimization */}

Import from `@luma-contributors/analysis/geospatial-analysis` and add
`new GPUS2CoveringMinimization(props)` to a GPU command graph with caller-owned views.
This reference route uses the integer S2 hierarchy across all six faces. It sorts packed
keys on the GPU and uses a single ordered lane over at most 4,096 input rows and 30 parent
levels. The command-node estimate is at most 165 with a positive output capacity. The
stopping rule stays on the GPU.

Both modes remove duplicates and covered descendants and merge complete sibling quartets
down to `minimumLevel`. When the normalized union exceeds the budget in exterior mode,
the contributor promotes groups of at least two cells, deepest parent first and then by
ascending unsigned parent CellId within a level. Newly completed quartets merge in
Hilbert sibling order before the next budget check. Exterior promotion can add coverage.
Interior mode uses only exact normalization. Region-aware optimal covering remains open.

### Parameters

| Prop | Contract |
| --- | --- |
| `id` | Optional graph node prefix. Defaults to `'s2-covering-minimization'`. |
| `mode` | Required. `'exterior'` permits greedy promotion. `'interior'` preserves the union during normalization. |
| `inputCapacity` | 1–4,096 packed input rows. |
| `maximumCellCount` | 0–65,536 output rows. Also sets the cell budget. |
| `minimumLevel` | 0–30, default 0. Bounds promotion and validation of live input IDs. |
| `input` | `cells` is packed `uint32x2` with low/high words. `counts` is one `uint32x2` row `[written, required]`. `status` is one legacy producer `uint32` word. Use matching counts and zero status for a caller-prepared union. |
| `output` | `cells` is packed `uint32x2` with exactly `maximumCellCount` rows. `status` supplies the seven one-row `uint32` destinations below. |

Only the written prefix participates, and its rows can arrive in any order. The
contributor preserves the input words. View lengths and options are fixed at construction.
Buffer contents can change on replay. Writable outputs must be disjoint from inputs and
from each other. The seven status views also require disjoint aligned binding ranges
because one dispatch binds them together. Cells and status may occupy adjacent bytes of
the same buffer because separate dispatches publish them. The status dispatch requires
eight storage buffer bindings including its internal result buffer.

| Status field | Meaning |
| --- | --- |
| `count` | Rows written. The disjoint ascending CellId prefix is followed by zero padding. |
| `requiredCount` | Selected cell count before clipping to the output budget. |
| `overflow` | Capacity clipped the selected cells. |
| `complete` | A valid, untruncated result. The exterior union contains the input union, or the interior union equals it. |
| `approximation` | Exterior promotion was used. |
| `inputIncomplete` | The producer signaled failure, counts disagreed, or the written count exceeded input capacity. |
| `invalidCount` | Malformed live IDs or IDs shallower than `minimumLevel` on a complete input. |

Incomplete producer evidence or invalid live IDs suppress all output cells. An exterior
overflow prefix may omit input coverage even if promotion added coverage elsewhere.
Any claim about the original region depends on the producer's guarantee.

## `GPUS2CoveringMinimizationOperation`

Use the same subpath and option names for the resident `GPUGraph` operation. Pass
logical graph value names in `input.cells`, `input.counts`, `input.status`,
`output.cells`, and the seven `output.status` destinations. The operation exposes the
cell result as the `minimizedCells` port, including a zero-row result when the budget
is zero. The GPU input capacity is 1–4,096 rows. The
[`CPUS2CoveringMinimizationOperation`](#cpus2coveringminimizationoperation) uses the
same options and port names and accepts up to 65,536 input rows.

## Related pages

- [GPU Spatial Analysis](/docs/api/gpu-spatial-analysis)
- [luma.gl GPU Project](https://luma.gl/docs/api-reference/experimental/gpu-project)
- [luma.gl geospatial kernels](https://luma.gl/docs/api-reference/experimental/geospatial)
