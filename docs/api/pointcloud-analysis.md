# Point cloud analysis

`@luma-contributors/analysis/pointcloud-analysis` provides experimental WebGPU point-cloud
neighborhoods, local shape, terrain surfaces, ground classification, rigid registration, and
surface change as operations in a caller-owned `GPUCommandGraph`. Voxel downsampling, radius
filtering and octree construction (`GPUPointCloudVoxelDownsample`, `GPUPointCloudRadiusFilter`,
`GPUPointCloudOctree`) are owned by luma.gl: see
[`@luma.gl/graph/gpu-pointcloud`](https://luma.gl/docs/api-reference/experimental/gpu-pointcloud).

## Object geometry and tracking

- [3D object boxes](./pointcloud-analysis/object-boxes-3d.md)
- [3D object relations](./pointcloud-analysis/object-relations.md)
- [3D object tracks](./pointcloud-analysis/object-tracks-3d.md)
- [Multi-camera object association](./pointcloud-analysis/multi-camera-association.md)
- [3D object box transforms](./pointcloud-analysis/object-box-transform.md)
- [Perception box record adapter](./pointcloud-analysis/perception-metrics-adapters.md)

## Point cloud operations

| Operation | Result | Cost |
| --- | --- | --- |
| `GPUPointCloudNeighborhoods` | Bounded nearest 3D neighbors and actual radius support | With `grid`: sort + visited candidates × capacity. Without: O(queries × points × capacity), refused above 2^27 query-point pairs |
| `GPUPointCloudFeatures` | Oriented normals, covariance eigenvalues, shape measures | O(points × capacity) |
| `GPUPointCloudStatisticalFilter` | Mean neighbor distance and neighborhood-query-aligned inlier mask | O(queries × capacity) + bounded-count published reductions |
| `GPUPointCloudSurfaces` / `GPUPointCloudHeight` | Indexed DTM/DSM/CHM and cell, bilinear or bounded-IDW HAG | Sort + O(points + cells); HAG O(points × sampling window) |
| [`addPointCloudTreeCrownsRecipe`](./gpu-terrain/terrain-processing.md#addpointcloudtreecrownsrecipe) | Crown labels per raster cell and original return, plus a compact tree table | Point sorting, bounded summit-disc searches and a four-connected FIFO flood on up to 16,384 cells |
| `GPUPointCloudGroundHeight` | Signed height over scattered ground with optional geoid correction | Ground index build, optional Delaunay tessellation and O(queries × maximumNodeVisits) traversal |
| `GPUPointCloudCoordinateViews` | Packed XY, local Z, source rows and independent validity for a resident XYZ view | O(points) with one scalar publication |
| `GPUPointCloudRasterize` | Count, minimum, maximum, mean, population standard deviation and IDW from points | Bin: O(points + cells). Radius: O(points × stencil cells + cells) |
| `COPCPointCloudPages` | Bounded LAS column batches from selected COPC nodes in one local Cartesian frame | Host decode and O(points) packing per node |
| `GPUCOPCPageOctree` | Independent additive octree and page-local point indices | Stable Morton sort plus work bounded by page size and octree depth |
| `GPUPointCloudPlotMetrics` | Height percentiles, canopy cover, point density and LAS return ratios by cell or plot | Two stable sorts of membership rows, bounded segment searches and dense output writes |
| [`GPUPointCloudSection`](./gpu-spatial-analysis/operators-geometry.md#gpupointcloudsection) | Compact source rows, chainage, signed offset and elevation within a polyline slab | Segment BVH build, candidate traversal and refinement, and a source-row scan |
| `GPUPointCloudGround` / `GPUPointCloudSMRF` | Progressive morphology / SMRF ground mask/classification | O(cells × sum(windowArea) + points × stages) |
| `GPUPointCloudClothGround` | Inverted-cloth terrain estimate and source-row ground labels | O(points + cells × (1 + executed sweeps)) |
| `GPUPointCloudRuleClassification` | Source-row ground, building, vegetation and unknown labels with validity | O(points + plane capacity), including the invalid-row reduction |
| `GPUPointCloudICP` | Point-to-point, point-to-plane or generalized rigid transform, robust weights, status/history | With `targetGrid`: O(iterations × visited candidates + sourcePoints). Without: O(iterations × source × target), refused above 2^27 pairs |
| `GPUPointCloudChange` | Signed cylinder change, confidence interval and support | With `grid`: sort + O(cores × points in the cylinder's cells). Without: O(cores × totalPoints), refused above 2^27 core-point pairs |
| `GPUPointCloudVoxelCentroids` | Per-voxel XYZ means, populations and minimum source rows | Sort + O(points + voxels × log(points + 2)) |
| `GPUPointCloudVoxelMerge` | Associative merge of per-part voxel counts, centroids, representatives and attribute means | O(voxels × parts) |

## Runtime parameter updates

For features, statistical filtering, progressive ground filtering, SMRF, ICP and M3C2 change, import a caller-owned
`GPUParameterBuffer` from `@luma-contributors/analysis/analysis-core`, initialize it with the
contributor's `getGPUPointCloud*ParameterValues` packer, and pass its graph view as `parameters`.
Writing new packed values before the next submission changes that encoding without rebuilding the
graph or shaders. Parameter views support nonzero byte offsets. Values must satisfy the packer's
limits; do not write unchecked raw settings. Destroy the compiled graph before destroying the buffer.
Constructor threshold/orientation props remain available for existing callers; a supplied parameter
view takes precedence over those numeric defaults.

Constructors capture declared props and caller-owned `output` fields, including inherited and
non-enumerable getters. The captured bindings remain fixed after construction; buffer contents
remain per-frame data. This includes voxel-merge output attribute fields and a statistical-filter
`standardDeviations` value of zero, which retains the global-mean threshold instead of the default
two-deviation threshold.

## Grid-index compatibility

The local point-cloud index remains necessary with published luma.gl `10.0.0-alpha.16`:

- Point-cloud cells use float32 `(position - origin) / cellSize`; `GPUGridIndex` normalizes through
  inclusive bounds and gridSize, which need not produce the same float32 cell edges.
- Point-cloud domains are half-open and exclude the upper edge; the published index includes it.
- Point-cloud IDs are ascending within each cell for reproducible sums and tie handling; published
  IDs within a cell have unspecified order after atomic scatter.
- Raster indexing ignores Z while retaining `float32x3` positions and supports north/south row
  order. The published index requires position and grid dimensions to match and has no raster mode.

Published caller-owned `cellOffsets` and `objectIds` already provide the needed output views;
output access is not a blocker. Replacing the local helper would require the four semantic
contracts above to match. Existing half-open, ordering and raster-direction specs pin them.

## Quick start

Run the [complete statistical-filter example](./README.md#first-run-point-cloud-statistical-filter)
for a four-row fixture with allocation, submission, readback and cleanup.

Follow the [complete GPU walkthrough](./operation-forms-and-cpu-twins.md#point-density-from-device-to-readback)
for device creation, allocation, imports, submission, typed readback and cleanup. Statistical
filtering consumes neighborhoods rather than raw positions: first run `GPUPointCloudNeighborhoods`
for your `float32x3` points, or supply equivalent packed squared distances and counts.

| Input | Format and rows | Meaning |
| --- | --- | --- |
| `squaredDistances` | `float32`, queryCount × capacity | Row-major retained neighbor distances squared, with `capacity` slots per neighborhood query. |
| `counts` | `uint32`, queryCount | Radius support per neighborhood query; may exceed `capacity`. The filter uses `min(count, capacity)` retained slots. |
| `capacity` | optional constructor number, 1–64 | Slots per query; inferred as `squaredDistances.length / counts.length` for nonempty exact shapes. Explicit for zero query rows. |
| `neighborhoodStatus` | optional `uint32`, queryCount | The producer's status in the same query order; invalid/unsupported support suppresses the whole mask. |

Add `GPUPointCloudStatisticalFilter` with these inputs, `standardDeviations: 2`, and separate
output buffers passed as `output: {meanDistances, validity}`:

| Output | Format and rows | Meaning |
| --- | --- | --- |
| `meanDistances` | `float32`, queryCount | Mean retained neighbor distance in neighborhood-query order; -1 when no neighbors exist. |
| `validity` | `uint32`, queryCount | Neighborhood-query-aligned flags: 1 for inliers, 0 for outliers, rows without neighbors, or globally suppressed classifications. |
| `thresholdComplete` | optional `uint32`, 1 | 0 for supplied invalid/unsupported neighborhood evidence, otherwise 1. |

For a small filter-only fixture, set `capacity: 1`, squared distances `[1, 1, 100, 0]`, and
counts `[1, 1, 1, 0]`. Mean distances are `[1, 1, 10, -1]`; the last row is excluded from
the global mean and population standard deviation and has validity 0. With multiplier 2,
the first three rows are inliers, giving validity `[1, 1, 1, 0]`. Read both outputs using the
walkthrough's lifecycle, then destroy the compiled graph before the imported buffers. Pass the
producer's query-aligned `status` as `neighborhoodStatus` to preserve evidence of missing support.
Invalid or unsupported queries are excluded from both global moments. If any supplied status word
reports either condition, **every** output validity becomes zero and optional
`output.thresholdComplete: uint32[1]` becomes 0: a partial population cannot certify the threshold.
It is 1 otherwise, including empty input. Mean-distance diagnostics remain query aligned.
Without `neighborhoodStatus`, the filter assumes complete spatial support; it cannot detect omitted
halos. Truncation alone permits intentional nearest-K filtering and does not suppress the mask.
Per-tile thresholds still differ from a global-cloud threshold.

## Ownership and batching

Every contributor takes its caller-owned result views in `output`, typed as
`GPUPointCloud<Name>Output`. Inputs stay at the top level. For example, neighborhood `counts`
is `output.counts` on the producer and becomes the top-level `counts` input of features:

```ts
import {
  GPUPointCloudNeighborhoods,
  GPUPointCloudFeatures,
  GPUPointCloudStatisticalFilter
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUPointCloudNeighborhoodsProps} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

// Fragment inputs: caller-owned, separately allocated views on graph.
declare const graph: GPUCommandGraph;
declare const positions: GraphDataView<'float32x3'>;
// Caller certifies a complete point population within these minimum/maximum XYZ bounds.
declare const supportBounds: NonNullable<GPUPointCloudNeighborhoodsProps['supportBounds']>;
declare const indices: GraphDataView<'uint32'>;
declare const squaredDistances: GraphDataView<'float32'>;
declare const counts: GraphDataView<'uint32'>;
declare const neighborhoodStatus: GraphDataView<'uint32'>;
declare const normals: GraphDataView<'float32x3'>;
declare const eigenvalues: GraphDataView<'float32x3'>;
declare const shapes: GraphDataView<'float32x3'>;
declare const featureStatus: GraphDataView<'uint32'>;
declare const meanDistances: GraphDataView<'float32'>;
declare const queryValidity: GraphDataView<'uint32'>;
declare const thresholdComplete: GraphDataView<'uint32'>; // one word, not one per query
graph.add(new GPUPointCloudNeighborhoods({
  positions, radius: 1, capacity: 4, supportBounds,
  output: {indices, squaredDistances, counts, status: neighborhoodStatus}
}));
graph.add(new GPUPointCloudFeatures({
  positions, indices, counts, capacity: 4, neighborhoodStatus,
  output: {normals, eigenvalues, shapes, status: featureStatus}
}));
graph.add(new GPUPointCloudStatisticalFilter({
  squaredDistances, counts, capacity: 4, neighborhoodStatus,
  output: {meanDistances, validity: queryValidity, thresholdComplete}
}));
```

The `Outputs` lists below name fields inside `output`; formats, lengths and status values are
unchanged. Update an output override as `{...props, output: {...props.output, normals}}` so the
other result views remain present. Ground filtering still receives `minimumSurface` and `coverage`
as inputs, and height sampling still receives `terrain` and `coverage` as inputs. Voxel merge
keeps each part's statistics in `parts`, and writes merged statistics to `output`, including
`output.attribute` when requested. Statistical filtering publishes flags at `output.validity`
(also available through `contributor.props.output.validity`); the former top-level props and
`contributor.validity` access have been removed.
Authored catalog and showcase examples use the same nested `output` contract; the catalog examples
are typechecked against the public point-cloud package entry point, separately from its generated
inventory. Their parameter lists expose the output object instead of repeating writable fields as inputs.
Status views keep their producer's row domain: SMRF's `smrfStatus` has one word per point, while
voxel merge's separate `mergedStatus` has one word per voxel, even when both run on the same graph.

Inputs and outputs are non-owning `GraphDataView`s with support for nonzero byte offsets. Output
buffers must be separate from input buffers. Writable output storage bindings must remain disjoint
after their start offsets are rounded down to 256-byte alignment; disjoint logical views alone are
not sufficient. Use separate buffers or leave sufficient aligned space between output views. The caller owns
allocation, graph compilation, encoding, submission, rendering and optional readback. Destroying
compiled kernels does not destroy imported buffers.

Initial operations accept one resident packed view per attribute, fitting device storage-binding
limits. They never concatenate streaming chunks. Aligned chunked inputs or outputs are accepted by `GPUPointCloudHeight` (queries and aligned outputs), `GPUPointCloudFeatures` (query-aligned fields and outputs, including optional `neighborhoodStatus`; resident `positions` and runtime `parameters` stay packed), `GPUPointCloudGround` (point rows and outputs; the raster stays packed) and `GPUPointCloudVoxelMerge` (every voxel-aligned field). `GPUPointCloudVoxelMerge` explicitly merges disjoint owned-row reductions on an identical grid; it never infers overlap or deduplicates halo copies.

## `LASPointCloud`

{/* lens:LASPointCloud */}

Import `LASPointCloud` from `@luma-contributors/analysis/pointcloud-analysis` and use
`@loaders.gl/pointclouds` `~5.0.3` for its LAS loader and public types.

`LASPointCloud` prepares one contiguous batch of decoded LAS rows on the host. Decode with
`LASColumnLoader` and `{las: {shape: 'arrow', fp64: true}}`, then pass the result to
`new LASPointCloud(result, options)`. Choose optional LAS dimensions with `las.columns`.
The adapter reads logical Arrow types across supported Arrow versions. Raw Int32 XYZ requires
positive finite scales and finite offsets, which it applies once in binary64. It consumes
scaled Float64 XYZ directly. Float32 source coordinates are refused because their original
spacing may already be lost. Supply finite coordinates that remain finite after translation
and narrowing. An already materialized packed compatibility mesh with the same position types
and unnormalized attributes can also be supplied. Use Arrow with the installed loader because
its synchronous mesh converter expects batch metadata absent in its Arrow 17 resolution.

### LASPointCloud options

- `spatialContext` declares planar Cartesian XYZ, a native metric and one finite positive
  metres-per-unit factor repeated in `axisMetersPerUnit`. Set `units: 'meters'` and
  `axisMetersPerUnit: [1, 1, 1]` for metres. Use `units: 'native'` for another common linear
  unit. Supply the declaration even when the source omits WKT or vertical units.
- `origin` optionally sets the binary64 XYZ translation in source units. A relative frame
  supplies XY and requires any explicit XY to agree. A projection-center frame keeps zero XY
  translation. Without either constraint the adapter uses the explicit XY or the batch bounds
  midpoint and publishes it in a relative storage frame. Z independently uses the supplied
  value or the elevation bounds midpoint.
- `sourceRowOffset` is the first file row for the batch and defaults to zero. The largest
  representable source row is 4,294,967,294. Each output view must also fit the device's
  storage-binding limits.
- `id` optionally names the adapter in validation errors and defaults to `las-point-cloud`.

Source metadata must describe projected or local Cartesian coordinates with an optional
vertical CRS. When the caller and the source supply recognizable horizontal CRS identifiers,
their normalized identifiers must agree. WKT and resolved GeoKeys must also agree when both
identify the CRS. Compound WKT vertical units are checked separately. Legacy GeoKey units
include metres, international feet, US survey feet and a user-defined projected linear unit
with an explicit metre factor. Equal-area projection centers are preserved. Consumers apply
their own metric restrictions.

### Storage views and composition

`cloud.data` holds packed `float32x3` positions, `uint32` source rows and available
classification, intensity and return dimensions as `uint32`. Absent dimensions are undefined.
GPS time uses `uint32x2`, with the low and high IEEE 754 binary64 words in that order.
Reinterpret both words together to recover the source time, and use `gpsTimeEncoding` for the
header's global encoding and optional time offset when carried through. The adapter transports
GPS time without converting it to UTC.

Provide one distinct caller-owned imported `STORAGE | COPY_DST` buffer and packed view per
available column to `cloud.addToGraph(graph, views)`. Each view has exactly `cloud.pointCount`
rows and backing storage for at least one row. The adapter validates all views before writing
live bytes. The caller retains graph and buffer ownership and submits with the imported default
buffers.

Keep `cloud.frame.origin` and `cloud.frame.spatialContext` together. Add the origin in
binary64 to reconstruct source coordinates to the precision of the stored local positions.
The frame also retains the common metres-per-unit factor and any source WKT. Use the same
published spatial context and origin across comparable batches. A frame without a supplied ID
or horizontal authority receives an identity scoped to that prepared context.

Pass `views.positions` and `views.classifications` to `GPUPointCloudSurfaces` with a grid in
the same local frame. Surface elevations are relative to `cloud.frame.origin[2]` and canopy
height is already a difference. `GPUPointCloudFeatures` takes `views.positions` and
neighborhoods indexed by local view row. Use `views.sourceRows` to trace results to file rows.
Pass the recorded origin and spatial context to `GPUPointCloudCoordinateViews`. Pass its XY
origin to the raster sampling parameter packer for sampling at source-space locations.

The composition fixture uses synthetic LAS 1.2 records. Independent PDAL comparison of XYZ
and the mapped LAS dimensions is pending. Computation lens coverage is pending (RO-IO-03).


## Contributor reference

Each contributor below implements `GPUCommandNodeProducer`, takes non-owning
`GraphDataView`s (one packed view per attribute, except where a class says it accepts aligned chunks), and refuses bad props at construction with a message that starts with the
contributor ID (default `gpu-pointcloud-<name>`) and names the prop and its accepted range. Numeric
props use the per-frame parameter views described below where available. Constructor numeric
props remain compatible defaults when no parameter view is supplied; those defaults are compiled
into the shader. Capacities, view shapes, grid geometry and morphology windows are compile-time.
The limits are exported from `pointcloud-analysis/operations/pointcloud-limits.ts` as
`GPU_POINT_CLOUD_MAXIMUM_*`. Status bit and code values are exported as
`GPU_POINT_CLOUD_<NAME>_STATUS_*`.

### GPUPointCloudNeighborhoods

- Props: `positions` (`float32x3`), `radius` (inclusive, positive), optional `capacity`,
  optional `queryRows`, `strategy` (`'serial'` default, `'cooperative'` or `'cooperative-wide'`),
  `supportBounds` (requires `status`) and `grid`. Runtime `parameters` also require `status`,
  since they can enable `supportBounds` on any frame. Retain 1 to 64 neighbors with serial or
  cooperative (`GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY`), or up to 256 with cooperative-wide
  (`GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY`). When omitted, the output slot length
  determines capacity for nonempty queries. Statistical filtering, features and normal-scale
  consumers accept up to 64 slots per query.

All three indexed strategies accept positions at both finite float32 endpoints, subject to
membership in the half-open grid. The index checks the lower face in position units before
division. Query rows below that face receive the invalid-query bit. When an opposite-sign
displacement can overflow, integer division determines the cell before conversion to float32.
Ordinary cell calculations keep their float32 rounding.

- Outputs: `indices` and `squaredDistances` (`capacity` slots per query), `counts` (full radius
  support), optional `status`.
- Status bits: 1 `..._NEIGHBORHOODS_STATUS_INVALID_QUERY` (query row out of range, not finite or outside
  `grid`; the list is empty), 2 `..._TRUNCATED` (support above `capacity`), 4 `..._UNSUPPORTED`
  (the search sphere crosses `supportBounds`). Truncation and support bits combine for valid
  queries. An addressable point outside the grid retains its support diagnostic (bits 1 | 4
  when its sphere also crosses the bounds). A nonexistent query has only bit 1 and an empty
  list: it has no position whose search sphere could be tested. Higher bits are zero.
- Limits: `grid` axes at most 2^24 cells (`GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS`, exact float32 cell
  coordinates), total cells ≤ 4,294,967,294 (`GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS`),
  offsets within one storage binding. Every 3-D search-grid origin coordinate must remain finite
  after float32 conversion. For example, finite JavaScript `1e40` in `targetGrid.origin` is rejected
  by ICP with `gpu-pointcloud-icp targetGrid.origin coordinates must remain finite when converted to float32`.
  The same requirement applies to neighborhood, normal-scale and change `grid.origin`. Without `grid`,
  queries × positions at most 2^27 (`GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK`).

`outputNeighbors` returns the original GPU views for indices, counts, squared distances and supplied status, along with the source positions and resolved capacity. Its `radius` is the fixed radius or the borrowed runtime parameters view, whose first word is the current radius. `queryOrder.kind` is `'identity'` when query row i is source row i and `'explicit'` when `queryOrder.queryRows` maps queries to source rows. Pass the identity-order result directly to splat consumers that use those source rows. Construction captures the grid and support-bounds descriptors and their coordinate tuples.

{/* parameters: GPUPointCloudNeighborhoods generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudNeighborhoods` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudNeighborhoods`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudNeighborhoodsParameterValues(settings)`, writes `GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudNeighborhoodsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `radius` | `number` | Inclusive Euclidean search radius in local point-cloud units, with a finite nonzero float32 square. |
| `supportBounds` (optional) | `{ minimum: readonly [number, number, number]; maximum: readonly [number, number, number]; }` | Certified complete extent in the local point-cloud frame, with omission disabling the boundary check. |

{/* /parameters */}

### `GPUPointCloudFeatures`

- Props: `positions`, `indices`, `counts`, optional `capacity` (1 to 64), optional `viewpoint` (finite)
  and query-aligned `neighborhoodStatus: uint32`.
- Outputs: `normals`, `eigenvalues`, `shapes` (`float32x3`), `status`, optional packed `covariance`
  (6 values per row).
- Status bits: 1 `..._FEATURES_STATUS_DEGENERATE` (fewer than three neighbors, or collinear or
  coincident neighbors: normal and shape are zero), 2 `..._TRUNCATED` (counts above `capacity`),
  4 `..._NOT_CONVERGED` (eight cyclic Jacobi sweeps, at most 24 pair rotations, were not enough),
  8 `GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT` (supplied neighborhood status reports
  invalid or unsupported queries). Producer truncation maps to feature bit 2; producer support
  bit 4 maps to feature bit 8, never feature solve-failure bit 4. Without the input, complete
  spatial support is assumed.
- Per-frame: optional `parameters: float32[4]` from `getGPUPointCloudFeaturesParameterValues`
  overrides `viewpoint`, including enabling/disabling it. The constructor copies a literal viewpoint. Other input contents are per-frame.
- Compile-time: capacity, view shapes and optional covariance output. Runtime orientation uses a
  second bounded-neighborhood pass so covariance output still fits eight storage bindings.
- Limits: capacity 64, per-lane arrays and the shared eigensolve's eight-sweep budget.

{/* parameters: GPUPointCloudFeatures generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudFeatures` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudFeatures`.

- Packer: `getGPUPointCloudFeaturesParameterValues(settings?)`, writes `GPU_POINT_CLOUD_FEATURES_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudFeaturesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `viewpoint` (optional) | `readonly [number, number, number]` | Orient normals toward this point; omitted chooses nonnegative z, then y, then x. |

{/* /parameters */}

### `GPUPointCloudNormalOrientation`

#### Supplied-neighbor orientation

Run this optional stage after `GPUPointCloudFeatures` to orient fitted axes consistently along
the selected links. Pass `normals` as packed `float32x3` source rows in one Cartesian basis.
Supply `neighbors` in identity query order using packed `uint32` `indices` and `counts`, a
fixed `capacity` from 1 to 64, and optional neighborhood `status`. A row contributes the first
`min(counts[row], capacity)` entries. One listed direction makes an undirected link. Duplicate
slots and self links in the neighbor lists are harmless. Pass `featureStatus` to use the fit's
per-row diagnostics.

For the augmented graph in [Hoppe et al. (1992), section 3.3](https://hhoppe.com/recon.pdf#page=3),
pass `euclideanTreeEdges`, a packed `uint32x2` view with `max(0, pointCount - 1)` source-row
pairs. The caller computes the Euclidean minimum spanning tree of tangent-plane centers and
is responsible for its geometry and connectivity. The stage uses the supplied adjacency as-is
and performs no spatial search. Omitting the backbone leaves disconnected neighbor components
independent.

The forest orders links by angular cost `1 - |dot(unitNormalA, unitNormalB)|`. Equal float32
affinities favor lower fixed-stride slots, followed by Euclidean edges in input order. Tiny
scaled lanes can underflow when ranking links. The exact sign of the original float32 dot
product determines relative flips along selected edges. A zero dot product leaves the two
relative flip bits equal. Each tree preserves the input sign of its smallest source row. That
anchor also determines the absolute sign of an isolated usable row.

Bind distinct caller-owned views. `output.normals` retains the original magnitudes,
`output.validity` is one for every usable row, and `output.componentRows` gives the current
tree's smallest source row. Nonfinite, zero or subnormal-only normals and rows marked as invalid
queries, degenerate fits or failed eigensolves produce zero normals, zero validity and root
`0xffffffff`. Truncated lists and incomplete-support rows still contribute their usable edges.

| `output.status` view | Meaning |
| --- | --- |
| `complete` | The usable supplied graph converged and reported neither truncation nor incomplete input. The empty forest is complete. |
| `converged` | No usable edge connects two different current components. |
| `iterationCount` | Merge rounds that joined at least two components. |
| `iterationLimitReached` | A cross-component edge remains. Outputs describe the current forest. |
| `candidateOverflow` | A count exceeded capacity or supplied status reported truncation. |
| `inputIncomplete` | Nonfinite input, out-of-range live edge endpoints, Euclidean self edges, an invalid query, incomplete support or a failed eigensolve was reported. |

Each status view is one `uint32` row. `maximumIterations` accepts 0 to 30 and defaults to
`ceil(log2(max(1, pointCount)))`. A zero budget preserves the input signs of usable rows. All
views are packed. The point count is bounded by 1,073,741,823, and the sum of allocated neighbor
slots and Euclidean edges by 2,147,483,647 before device storage-binding limits. Scratch is
linear in points plus slots. View shapes, capacity, optional inputs and the iteration budget are
fixed at construction. Buffer contents may change on replay.

Add the stage to the graph with `graph.add(new GPUPointCloudNormalOrientation(props))`.

#### Automatic 3D Euclidean orientation

Use `GPUPointCloudAutomaticNormalOrientationProps` with packed `float32x3` `positions` and
`normals` in the same source-row order. Supply local Cartesian tangent-plane centers with the
same linear unit on all three axes and finite coordinates of magnitude at most `2^61`. If
supplied, `spatialContext` uses planar coordinates and the native metric for this local frame.
Set any row of the optional packed `uint32` `mask` to zero to exclude that row and ignore its
position, normal and feature flags. Choose either `positions` or `neighbors` at construction.
`euclideanTreeEdges` is available with `neighbors`.

##### Exhaustive candidate search

Omit `candidateCapacity` to use the exhaustive search.

The exhaustive route tests all pairs of usable rows against the inclusive radius. To set the
radius, initialize a caller-owned `GPUParameterBuffer` with
`getGPUPointCloudNormalOrientationParameterValues({radius})` and pass its graph view as
`parameters`. The radius is expressed in position units and accepts zero, finite values from
`2^-62` through `2^63`, or `+Infinity` (the default). Zero admits coincident centers. Update
the buffer contents before replaying the graph.

Radius admission compares exact squared XYZ distances on the uploaded float32 values. The
forest orders eligible edges by the nearest-even float32 rounding of those squared distances,
then by the smaller and larger endpoint rows in ascending order. Distinct exact distances can
share a rounded key. Relative signs use the exact dot product sign of the input normals.
Each tree, including each isolated usable row, keeps its smallest source row's input sign.

Use the same caller-owned output views and merge budget. Masked rows and rows with unusable
positions or normals write zero normals, zero validity and component row `0xffffffff`. An
unusable unmasked position sets `inputIncomplete`. An invalid raw radius also sets
`inputIncomplete` and leaves usable rows in singleton trees. `candidateOverflow` reports
truncation flagged by unmasked `featureStatus` rows. `converged` means no eligible edge
crosses the current forest. `complete` also requires that the graph reported neither
truncation nor incomplete input.

`GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT` caps exhaustive orientation
at 1,024 rows and 4 MiB of edge scratch. Device storage binding limits apply.

##### Indexed candidate search

Set `candidateCapacity` with `positions` to use the sorted radius index. It is a compile-time
integer from 1 through `GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_CANDIDATE_CAPACITY` (1,024).
The supplied-neighbor mode forbids this prop. The indexed route supports up to
`GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT` (32,768) input rows. It allocates
`pointCount * min(candidateCapacity, max(1, pointCount - 1))` edge words, capped by
`GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_SLOT_COUNT` (16,777,216 words, 64 MiB).
Device storage binding limits also apply.

On each submission, the index uses `GPUReduction` to find usable coordinate extrema and
compares the exact squared spans of the stored float32 values. The largest span selects the
axis, with ties favoring X, then Y, then Z. `GPUSort` orders usable rows by their coordinate on
that axis. The integer keys preserve subnormal coordinates and order both zero signs as the
same coordinate. Each pair belongs to its earlier sorted row. Rows whose exact squared axis
separation exceeds the squared radius can be skipped. Radius zero preserves coincident centers,
and `+Infinity` makes every later usable row a candidate. Masked and unusable rows consume no
candidate slots.

Within the retained window, the stage uses the same exact inclusive XYZ test, nearest-even
float32 squared-distance order and original endpoint-row tie breaks as exhaustive search. For
complete inputs within the exhaustive row limit and with enough merge rounds, both routes
produce the same component anchor rows and oriented normal words.

If a sorted axis window exceeds the effective capacity, the stage publishes the forest built
from retained candidates, sets `candidateOverflow`, and clears `complete` and `converged`.
This is a conservative loss flag. A discarded row can be within the axis window and outside the
3D sphere. `iterationLimitReached` separately reports a known cross-component edge among the
examined candidates after the merge budget. The existing feature and input-loss flags also
apply. Input buffers, including positions, normals, mask, feature status and radius, are read
again on replay. Unlimited enumeration and multidimensional pruning remain open.

{/* lens:GPUPointCloudNormalOrientation */}

{/* parameters: GPUPointCloudNormalOrientation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudNormalOrientation` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudNormalOrientation`.

- Packer: `getGPUPointCloudNormalOrientationParameterValues(settings?)`, writes `GPU_POINT_CLOUD_NORMAL_ORIENTATION_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudNormalOrientationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `radius` (optional) | `number` | Automatic-forest edge cutoff. Accepts zero, [2^-62, 2^63], or +Infinity (the default). |

{/* /parameters */}

### `GPUPointCloudPlaneSegmentation`

Add `new GPUPointCloudPlaneSegmentation({positions, output, distanceThreshold})` to a command
graph. Supply packed `float32x3` positions in local Cartesian XYZ, with a planar/native spatial
context and the same linear unit on all three axes. A `mask` of one `uint32` word per row excludes
zero-valued rows. Nonfinite positions or positions with a component magnitude above `2^120` are
excluded.

Optional packed `float32x3` normals use source-row order and an inclusive unoriented angular
cutoff. The test ignores magnitude and sign. At zero degrees it checks exact proportionality
against the float32 triangle area direction before normalization. A normal must be finite with
maximum component magnitude in `[2^-60, 2^120]`. Pass `GPUPointCloudFeatures` normals and
`normalStatus: features.status` in identity query order to exclude any row with a nonzero feature
status. An explicitly supplied `maximumNormalAngleDegrees` and a `normalStatus` both require normals.

Each proposal draws three distinct source indices using Philox key `(seed, pointCount)` and
counter `(proposal, 1, 0, purpose)`. A proposal is skipped if a sampled row is excluded or the
triangle is degenerate. Degeneracy means the largest absolute component across the three edges
is below `2^-60`, or the doubled area is at most `10^-6` times the square of that component.
The graph scores the infinite plane over the whole cloud, including points in widely separated
cells. Results rank by greatest support, then lowest sum of squared inlier residuals, then
earliest proposal. Compaction reuses the same packed membership decisions.

`output.coefficients` is one `float32x4` row `[nx, ny, nz, offset]` for `dot(normal, XYZ) + offset = 0`.
The largest-magnitude normal component is positive, with X, Y, Z breaking axis ties. The selected
triangle supplies these coefficients and the sampled `float32x3` `output.anchor`. Use
`abs(dot(normal, XYZ - anchor))` for cutoff decisions and residual checks, since the separate
offset can lose precision far from the origin. `output.rootMeanSquareError` is one `float32` value
over the full support. Recenter large working coordinates when using a small distance cutoff.

Read `output.validity` before consuming the plane. Invalid fits publish zero support and NaN
coefficients, anchor and RMS. All eight fields in `output.status` are required one-row `uint32`
views.

| Field | Meaning |
| --- | --- |
| `count` | Number of written entries in `output.sourceRows`. The live prefix contains ascending `uint32` input row indices. Tail entries are unspecified. |
| `requiredCount` | Full winning support, including inliers outside the output capacity. |
| `overflow` | One when the capacity drops inliers. A valid plane can still be used. |
| `iterationCount`, `iterationLimitReached`, `approximation`, `converged` | With at least three rows and usable parameters, the graph attempts the full proposal budget. The iteration-limit and approximation flags are one and convergence is zero. Short clouds and invalid parameters report zero attempts. |
| `code` | `GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS`: 0 valid, 1 degenerate, 2 usable sampled proposal with insufficient support, 3 invalid runtime parameter words on a cloud with at least three rows. |

The input and output-row capacity each range from 0 to 131,072. The proposal budget ranges from 1
to 256 and defaults to 128. The largest shape tests up to 33,554,432 proposal-row pairs. The
largest score and packed membership bindings can each reach 4 MiB, subject to device binding
limits. The bounded search can miss the dominant plane, particularly if many rows are excluded.
Float32 membership and near ties can vary by backend. A residual below `2^-63` times the cutoff
can make no contribution to the ranking on a device that flushes subnormal squares. Choose a
cutoff on the scale of the residuals.

The view shapes, optional ports, spatial context and proposal budget are fixed at construction.
An optional `parameters` view overrides the literal seed and thresholds on each submission. Use
the packer below for the three `uint32` words: seed, float32 distance bits and float32 squared
angular sine bits.

#### `GPUPointCloudPlaneSegmentationOperation`

Use the named GPU graph form to connect positions, optional mask, normals, normal status and
parameters by graph-value name. Provide the names of all outputs and status fields. Set
`sourceRowCapacity` to the required allocation length. At zero capacity the stage still publishes
support and overflow, and the zero-length source-row view is never bound. The plane outputs can
feed `GPUPointCloudRuleClassification`. Co-bound writable views require disjoint aligned storage
ranges. Status words written in different dispatches can share a buffer at disjoint logical
offsets.

{/* lens:GPUPointCloudPlaneSegmentation */}

{/* parameters: GPUPointCloudPlaneSegmentation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudPlaneSegmentation` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudPlaneSegmentation`.

- Packer: `getGPUPointCloudPlaneSegmentationParameterValues(settings?)`, writes `GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH` (3) `uint32` values.

Parameter-buffer settings packed by `getGPUPointCloudPlaneSegmentationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `distanceThreshold` (optional) | `number` | Inclusive orthogonal distance in XYZ units, in [2^-60, 2^24]. Defaults to 0.1. |
| `maximumNormalAngleDegrees` (optional) | `number` | Inclusive unoriented normal angle in degrees, in [0, 90]. Defaults to 30. |

{/* /parameters */}

### `GPUPointCloudStatisticalFilter`

- Props include `squaredDistances`, `counts`, optional `capacity` (1 to 64), optional
  query-aligned `neighborhoodStatus: uint32` and the optional shared `partitionedThreshold`.
  Use the multiplier `standardDeviations` (default 2) for the resident route.
- Outputs include query-aligned `meanDistances` (`-1` without support) and `validity`
  (`1` for an inlier, `0` otherwise). Optional `thresholdComplete: uint32[1]` is `0` for
  invalid or unsupported neighborhood status or an unusable shared threshold. Such loss
  suppresses the entire validity mask. Truncation preserves nearest-K semantics, and omitted
  neighborhood evidence assumes complete local support.
- For per-frame updates, write `parameters: float32[1]` from
  `getGPUPointCloudStatisticalFilterParameterValues` on the resident route to override
  `standardDeviations`. The static and packed multipliers must be nonnegative and finite in
  float32. The partitioned route uses the shared threshold and certificate words on each replay.
- At construction, fix the capacity, view shapes and choice of route. An empty query set needs
  an explicit capacity. A query without neighbors is an outlier.
- The resident threshold uses published reductions for the supported reference minimum, count,
  centered mean and variance sums. Supplied status adds a support-loss maximum reduction on
  either route. A single-row kernel builds the resident threshold.

#### Partitioned statistical outlier filtering

Give each partition disjoint owned query rows and enough neighbors for its required support.
Halo points can supply neighbors. Summarize only the owned queries, using the same distance
units and neighborhood policy across partitions. Call
`summarizePointCloudStatisticalFilterPartition(meanDistances, neighborhoodStatus?)` with
CPU-resident `Float32Array` row means and optional matching `Uint32Array` status. Count finite,
nonnegative means. Invalid or unsupported status excludes that row and clears the certificate.
Truncated nearest-K support participates. Omitting status treats local support as complete.

An equivalent caller-produced summary has `validCount`, `mean`, `sumSquaredDeviations` (M2)
and `status.complete`. An empty summary uses zero mean and M2. A singleton uses zero M2.
The total valid count is limited to `Number.MAX_SAFE_INTEGER`, and the GPU keeps the same
1–64 retained slots per query and device storage-binding limits as the resident route.

`mergePointCloudStatisticalFilterPartitions(partitions, standardDeviations = 2)` merges those
summaries in caller order. For counts `countA` and `countB`, let `count = countA + countB` and
`difference = meanB - meanA`. The pooled mean is `meanA + difference * countB / count`. The
pooled M2 is `M2A + M2B + difference² * countA * countB / count`. The population standard
deviation is `sqrt(M2 / count)`. These identities are exact in real arithmetic. The host uses
float64 for the moments, so regrouping or reordering can change rounding. The multiplier is
encoded as float32. The host computes the cutoff once, clamps it to the largest finite
float32, and rounds it to nearest float32 with ties to even. Rows at the cutoff are inliers.
Boundary classifications can differ from the resident float32 reduction.

Broadcast the same one-row `float32` threshold and `uint32` certificate to each partition before
submission. Use a distinct `id` for each partition filter on a graph. Omit `parameters` and
`standardDeviations` from the GPU props when using `partitionedThreshold`.

```ts
import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUPointCloudStatisticalFilter,
  mergePointCloudStatisticalFilterPartitions,
  summarizePointCloudStatisticalFilterPartition,
  type GPUPointCloudStatisticalFilterPartitionedThreshold,
  type GPUPointCloudStatisticalFilterProps
} from '@luma-contributors/analysis/pointcloud-analysis';

declare const graph: GPUCommandGraph;
declare const partitionedThreshold: GPUPointCloudStatisticalFilterPartitionedThreshold;
// The shared scalar views in this example start at byte zero of these buffers.
declare const thresholdBuffer: Buffer, certificateBuffer: Buffer;
declare const ownedPartitions: readonly Pick<GPUPointCloudStatisticalFilterProps,
  'squaredDistances' | 'counts' | 'capacity' | 'neighborhoodStatus' | 'output'>[];
declare const ownedRows: readonly {meanDistances: Float32Array; neighborhoodStatus?: Uint32Array}[];

const summaries = ownedRows.map(({meanDistances, neighborhoodStatus}) =>
  summarizePointCloudStatisticalFilterPartition(meanDistances, neighborhoodStatus)
);
const merged = mergePointCloudStatisticalFilterPartitions(summaries, 2);
thresholdBuffer.write(Float32Array.of(merged.threshold));
certificateBuffer.write(Uint32Array.of(merged.status.complete));
for (const [index, partition] of ownedPartitions.entries()) {
  graph.add(new GPUPointCloudStatisticalFilter({
    ...partition,
    id: `statistical-filter-partition-${index}`,
    partitionedThreshold
  }));
}
```

If the row means come from this same graph, first submit with a cutoff of `-1` and certificate
`0`, read back the means and matching neighborhood status, and then write both merged words
and replay. The views stay fixed and both scalar contents can change between frames. Merge and
certify the same neighborhood inputs that the GPU will classify.

A complete empty population returns `threshold = -1` and `status.complete = 1`. An incomplete
population returns `threshold = -1` and `status.complete = 0` and suppresses every partition's
mask. The returned mean and standard deviation are `NaN` in either case. A malformed cutoff
word or local support loss also suppresses the affected partition's mask, even with an uploaded
certificate of `1`. Row means are still written. Optional `output.thresholdComplete` reports
the combined certificate, cutoff validity and local support. The partitioned route skips the
resident moment reductions.

{/* parameters: GPUPointCloudStatisticalFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudStatisticalFilter` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudStatisticalFilter`.

- Packer: `getGPUPointCloudStatisticalFilterParameterValues(settings?)`, writes `GPU_POINT_CLOUD_STATISTICAL_FILTER_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudStatisticalFilterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `standardDeviations` (optional) | `number` | Nonnegative multiplier of the population standard deviation; default 2. |

{/* /parameters */}

### GPUPointCloudSurfaces

Surfaces and Height copy the grid dimensions, row direction, cell size and origin at construction.
Later edits to the caller's grid cannot put the two contributors in different frames. Update the
captured `gridParameters` buffer for supported runtime origin/cell-size changes, or construct new
contributors to change the static grid.
Each call to `getGPUPointCloudGridParameterValues` reads the origin coordinates and cell size
once and packs the same values it validates.

- Props: `positions`, `classifications`, `grid` (`PointCloudRasterGrid`), `groundClass` (default 2).
- Outputs: `terrain`, `surface`, `canopy`, `coverage` (one per cell).
- Coverage masks are 1 (`GPU_POINT_CLOUD_COVERAGE_ANY_POINT`), 2
  (`GPU_POINT_CLOUD_COVERAGE_GROUND`) and 4 (`GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW`).
  A canopy difference that overflows float32 writes zero and leaves terrain and surface valid.
- Limits: `width × height ≤ 4,294,967,294` (`GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS`),
  each axis at most 2^24 cells; grid-index scratch must fit device storage bindings.
- Row order defaults to `'south'`, starting at the maximum Y and matching the raster and
  terrain families. Set `grid.rowDirection: 'north'` to start at the minimum Y. Use the
  same row direction and membership in every stage sharing the grid.
- Membership defaults to the half-open bounds of the rounded float32 quotient. Set
  `grid.cellMembership: 'exact'` to compare against the half-open world-space faces of
  the stored float32 grid. A point on an interior Y face belongs to the cell north of
  that face in exact mode, regardless of row order.

{/* parameters: GPUPointCloudSurfaces generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudSurfaces` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudSurfaces`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudSurfacesParameterValues(settings?)`, writes `GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH` (1) `uint32` values.

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudSurfacesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `groundClass` (optional) | `number` | - |

{/* /parameters */}

### `GPUPointCloudCoverageValidity`: coverage to a terrain band

A cell containing only non-ground points has coverage bit 1 and can support the surface. A terrain
cell requires ground coverage bit 2. For a fixed grid, configure `GPUPointCloudSurfaces.elevationRaster`
with three caller-owned validity outputs. Adding the surfaces contributor schedules the conversion.
Its `outputElevation` getter supplies the `grid`, `band`, optional `verticalDatum` and original
`status.coverage` view. If the origin or cell size changes, rebuild the producer and its raster
consumers. Use a fixed grid when supplying `elevationRaster`.

```ts
import {GPUPointCloudSurfaces} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
// Example points [105,205,7], [105,215,0], [115,210,5], classes [1,2,2].
declare const positions: GraphDataView<'float32x3'>;
declare const classifications: GraphDataView<'uint32'>;
// Each cell view below has four rows in a separate caller-owned buffer.
declare const terrain: GraphDataView<'float32'>;
declare const surface: GraphDataView<'float32'>;
declare const canopy: GraphDataView<'float32'>;
declare const coverage: GraphDataView<'uint32'>;
declare const surfaceValidity: GraphDataView<'uint32'>;
declare const terrainValidity: GraphDataView<'uint32'>;
declare const canopyValidity: GraphDataView<'uint32'>;
const grid = {
  origin: [100, 200] as const, cellSize: 10, width: 2, height: 2,
  rowDirection: 'south' as const
};
const surfaces = new GPUPointCloudSurfaces({
  positions, classifications, grid,
  elevationRaster: {
    coverageValidity: {output: {surfaceValidity, terrainValidity, canopyValidity}}
  },
  output: {terrain, surface, canopy, coverage}
});
graph.add(surfaces);
const elevation = surfaces.outputElevation;
if (!elevation) throw new Error('Ground elevation raster is required');
const {grid: rasterGrid, band: terrainBand} = elevation;
```

`GPUPointCloudCoverageValidity` takes `coverage: uint32[cellCount]` and writes all rows of three
`uint32[cellCount]` outputs. Surface validity tests mask `1` (`GPU_POINT_CLOUD_COVERAGE_ANY_POINT`),
and terrain validity tests mask `2` (`GPU_POINT_CLOUD_COVERAGE_GROUND`). Canopy validity requires
mask `2` with overflow mask `4` clear. Each output is 0 or 1. Coverage `7` yields surface, terrain
and canopy validity `[1, 1, 0]`.
For the fixture above, southward coverage is `[3,3,1,0]`, terrain is `[0,5,0,0]`, surface validity
is `[1,1,1,0]` and terrain/canopy validity is `[1,1,0,0]`. The northwest ground elevation of zero
is valid; the southwest non-ground-only cell's terrain placeholder of zero is invalid. Never
infer validity from elevation, or use nonzero coverage as terrain validity.

The grid origin is its lower-left corner in the input Cartesian coordinate units. For southward
rows, raster row zero starts at `[originX, originY + height * cellSize]`, with negative Y step;
for northward rows it starts at `[originX, originY]`, with positive Y step. The helper uses the
producer's **float32-rounded** static origin and cell size before constructing that affine;
fractional large coordinates can move a column relative to the unrounded JavaScript values.
The snippet therefore yields affine `[10,0,100,0,-10,220]` and shared footprint
`[100,120] × [200,220]`. Cell-area alignment does not equate edge assignment: the point at
Y=210 belongs to the northern cell in either point-cloud row order, whereas southward raster
snapping assigns an interior Y edge to the southern cell.

For runtime origin/cell-size changes, omit `elevationRaster` and supply `gridParameters` packed with
`getGPUPointCloudGridParameterValues(settings)` to Surfaces and other point-cloud consumers
sharing that frame. Width, height and row direction stay fixed. Build raster metadata from the
same effective settings (`getRasterMetadataFromPointCloudGrid({...grid, ...settings})` for XY
`settings.origin` and `settings.cellSize`). The helper describes host settings; it does not read
or track a parameter buffer. Recreate the band and any consumers that capture static raster
metadata when that frame changes. Coverage conversion itself needs no grid parameters because
it preserves cell order.

### `GPUPointCloudSurfacesOperation`

Use the named operation in a `GPUGraph` to connect uploaded point columns to terrain and
canopy consumers. Supply a single packed `float32x3` position column in local Cartesian XYZ
and a single packed `uint32` classification column of equal length. Both may be empty. The
grid uses the point coordinates' units and its origin is the minimum XY corner. Rows run
south by default, and the default membership uses the rounded float32 quotient. With
`grid.cellMembership: 'exact'`, membership compares against the half-open world-space faces
of the stored float32 grid. Share both settings with point-cloud stages that use the grid.

```ts
import {GPUPointCloudSurfacesOperation} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUGraph} from '@luma.gl/graph/gpu-core';

declare const graph: GPUGraph;
// cloudXYZ and cloudClasses are named graph inputs.
graph.add(new GPUPointCloudSurfacesOperation({
  positions: 'cloudXYZ',
  classifications: 'cloudClasses',
  grid: {width: 3, height: 2, origin: [10, -2], cellSize: 2},
  output: {
    terrain: 'terrain',
    surface: 'surface',
    canopy: 'canopy',
    coverage: 'coverage',
    validity: {terrain: 'terrainValidity', surface: 'surfaceValidity', canopy: 'canopyValidity'}
  }
}));
```

Each output has `grid.width * grid.height` rows. Terrain is the minimum classified ground
elevation, surface the maximum finite elevation, and canopy their difference where ground
exists. The operation sorts points by cell and reduces extrema in parallel. It performs
no interpolation, datum conversion or readback. Unsupported numeric results are zero.
Coverage uses mask 1 for any finite point, mask 2 for ground and mask 4 for canopy overflow.
Overflow writes zero canopy and keeps surface and terrain valid. Optional `output.validity`
writes three `uint32` masks with values 0 or 1. Pair a raster with its validity and metadata
when passing it to a consumer.

The grid accepts up to 16,777,216 cells per axis and 4,294,967,294 total, subject to device
storage and dispatch limits. The default ground class is 2. A named one-row `uint32`
`parameters` vector can supply it at execution. A named four-row `float32` `gridParameters`
vector can supply origin and cell size at execution, with dimensions and row direction
fixed. Nonfinite XY origins and nonpositive or nonfinite cell sizes clear the raster
values and coverage. Use coverage with runtime grid parameters and build downstream
metadata from the effective grid. The optional validity destinations require a fixed grid.

For GPU-only execution, `outputTargets` can bind caller-owned packed `GPUVector`s. Each
target requires a distinct backing buffer, separate from every other target and input.
Mixed runs allocate result vectors through the executor. Reserve the
`<operation-id>-internal-` prefix for scratch IDs and destroy the compiled program before
disposing of the operation.

Computation lens coverage is pending in the point-cloud journey (RO-FORM-02).

{/* lens:GPUPointCloudSurfacesOperation */}

{/* parameters: GPUPointCloudSurfacesOperation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudSurfacesOperation` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudSurfacesOperation`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudSurfacesParameterValues(settings?)`, writes `GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH` (1) `uint32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudSurfacesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `groundClass` (optional) | `number` | - |

{/* /parameters */}

### GPUPointCloudHeight

Height queries and aligned outputs accept chunked GraphVectorView input. Height sampling settings
are runtime inputs; grid axes and float32 support bounds are validated at construction.

- Props: `positions`, `grid`, `terrain`, `coverage`, `coverageBit`, `interpolation` (`bilinear` or
  `idw` with `radius`, `power`, `minimumSupport`).
- Outputs: `heights`, `status`.
- Status codes (values, not bits): 0 `GPU_POINT_CLOUD_HEIGHT_STATUS_VALID`, 1 `..._INVALID_POINT`,
  2 `..._UNSUPPORTED_TERRAIN`, 3 `..._NONFINITE`, 4 `..._PRECISION_LIMIT`.
- Limits: IDW radius at most 64 cells (`GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS`, each point visits that many cells squared),
  power in (0, 8] (`GPU_POINT_CLOUD_MAXIMUM_IDW_POWER`, higher powers underflow the normalized weights).

{/* parameters: GPUPointCloudHeight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudHeight` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudHeight`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudHeightParameterValues(settings, grid)`, writes `GPU_POINT_CLOUD_HEIGHT_PARAMETER_LENGTH` (5) `uint32` values.
  - `grid` (`PointCloudRasterGrid`)

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudHeightParameterValues`:

| Field | Type | Description |
|---|---|---|
| `coverageBit` (optional) | `number` | Mask of accepted terrain coverage bits, defaulting to all 32 bits. |
| `interpolation` (optional) | `{ method: 'bilinear'; } \| { method: 'idw'; radius: number; power?: number; minimumSupport?: number; }` | Supplies numeric settings for inverse-distance weighting, with radius in grid coordinate units and the method fixed at construction. |

{/* /parameters */}


### GPUPointCloudGroundHeight

Import `GPUPointCloudGroundHeight` from `@luma-contributors/analysis/pointcloud-analysis` and
add it with `graph.add(new GPUPointCloudGroundHeight(props))`. Pass packed query XYZ in
`positions` and scattered ground XYZ in `groundPositions`, both in the same native planar XY
frame. An optional `mask` admits nonzero ground rows. Nonfinite ground rows are excluded.
Allocate `output.heights`, `output.validity` and `output.pointStatus` with one packed row per
query. Each submission overwrites all three views.

- `method: 'nearest'` uses the ground row with the smallest XY distance and chooses the earliest
  eligible row on a tie. It accepts up to `GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT`
  (1,048,576) ground rows.
- `method: 'delaunay'` uses barycentric interpolation on the closed Delaunay hull and keeps the
  earliest eligible row at duplicate XY sites. Empty or collinear input and queries outside the
  hull have no support. The tessellator's coordinate exponent-span and convergence limits apply.
  This route accepts up to `GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT` (2,048) rows.
- Both methods use a bounds hierarchy. `maximumNodeVisits` defaults to the smaller of the tree
  size and `GPU_POINT_CLOUD_GROUND_HEIGHT_DEFAULT_MAXIMUM_NODE_VISITS` (4,096). An explicit budget
  can be as large as the full tree's node count, or one for an empty tree.

When the query and ground datums differ, supply `geoid` with a buffer-backed `float32` band of
undulations, its `grid` and the packed `parameters` view. Use `ellipsoidal-to-orthometric` to
subtract the sampled undulation from query Z and `orthometric-to-ellipsoidal` to add it. The
ground elevations must use the resulting datum. Both heights and the undulations use the same
vertical unit.

Pass `geoid.positions` for sampling in another horizontal frame. The view has one XY row per
query, expressed in the grid's CRS and relative to the `localOrigin` passed to the packer, if any.
A known CRS conflict is refused when sampling directly at query XY. The raster affine defines
sample centers and row direction. Bilinear interpolation is confined to the closed rectangle of
sample centers. Every positive-weight tap must be finite and valid. The sampler compares raw
values to the packed nodata sentinel before applying scale and offset. The grid allows 8,388,608
sample centers per axis and at most 2,147,483,647 cells, subject to device binding limits.

A usable row has `output.validity` equal to 1 and a signed height. Invalid rows have zero height
and validity. `output.pointStatus` contains one value from `GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS`
per query.

| Code | Name | Meaning |
| --- | --- | --- |
| 0 | `valid` | Valid signed height |
| 1 | `invalidPoint` | Nonfinite query XYZ |
| 2 | `unsupportedTerrain` | No eligible nearest site or containing triangle |
| 3 | `nonfinite` | Barycentric calculation or height outside the supported float32 range |
| 4 | `unsupportedGeoid` | Outside the sample-center domain or missing a required tap |
| 5 | `inputIncomplete` | Tessellation failed certification or overflowed |
| 6 | `searchLimitReached` | Visit budget ended before the result was resolved |
| 7 | `arithmeticLimitReached` | An intermediate exceeded the supported float32 range |

The ground difference and each signed addition must fit in finite `float32`, even if a later
correction could cancel an overflow. Nonvertex Delaunay relative heights are bounded in magnitude
by 2^126. When the magnitude of geoid scale exceeds one, the scaled undulation is bounded by
2^127 before applying the calibration offset. Use local coordinates if barycentric areas fall
outside the normal `float32` range.

Replays read the current query positions, ground positions, mask, geoid samples and validity,
and the packed geoid affine and calibration. Repack `geoid.parameters` with
`getGPUPointCloudGeoidParameterValues(grid, localOrigin, band)` to change affine, scale, offset
or numeric nodata without rebuilding. The 13-word view holds the local affine origin, forward
and inverse axes, scale, offset and raw nodata sentinel. Row counts, optional binding layouts,
method, visit budget, grid shape, pixel interpretation, CRS and conversion direction are fixed at
construction.

{/* lens:GPUPointCloudGroundHeight */}

{/* parameters: GPUPointCloudGroundHeight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudGroundHeight` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudGroundHeight`.

- Packer: `getGPUPointCloudGeoidParameterValues(grid, localOrigin?, calibration?)`, writes `GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH` (13) `float32` values.
  - Input port: `geoid.parameters`.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `localOrigin` (`readonly [number, number]`)

Parameter-buffer settings packed by `getGPUPointCloudGeoidParameterValues`:

| Field | Type | Description |
|---|---|---|
| `offset` (optional) | `number` | Explicit source-domain calibration offset. Defaults to zero. |
| `scale` (optional) | `number` | Explicit source-domain calibration multiplier. Defaults to one. |
| `noDataValue` (optional) | `number` | Raw source-domain nodata value, compared before calibration. |

{/* /parameters */}

### `GPUPointCloudCoordinateViews`

Import `GPUPointCloudCoordinateViews` from `@luma-contributors/analysis/pointcloud-analysis`
and add it to a caller-owned graph before the XY consumers. The split writes one row per input
XYZ slot. Pass its packed `float32x2` XY view to polygon joins or raster sampling and keep
attributes aligned using the source rows.

#### Parameters and outputs

| Field | Type | Meaning |
| --- | --- | --- |
| `positions` | `GraphDataView<'float32x3'>` | One packed XYZ view in the supplied storage frame. |
| `pointCount` | `GraphDataView<'uint32'>`, optional | One row giving the live prefix length. Omission uses the full XYZ view. |
| `mask` | `GraphDataView<'uint32'>`, optional | One row per XYZ slot. Nonzero admits the row. |
| `origin` | `readonly [number, number, number]`, optional | Finite float64 storage origin. Defaults to the frame's relative XY origin or zero for XY, and zero for Z. |
| `spatialContext` | `GPUSpatialContext`, optional | XY coordinate context. Defaults to native planar. |
| `output.positions` | `GraphDataView<'float32x2'>` | Packed XY. Both components are NaN when XY is invalid. |
| `output.elevations` | `GraphDataView<'float32'>` | Local Z in the original vertical units and datum, or NaN for invalid Z. |
| `output.sourceRows` | `GraphDataView<'uint32'>` | Zero-based index in the input XYZ view for every slot. |
| `output.validity`, `output.elevationValidity` | `GraphDataView<'uint32'>` each | Independent XY and Z validity flags. |
| `output.status.complete` | `GraphDataView<'uint32'>` | One word certifying that the requested live prefix fit in the XYZ view. |

Use packed, four-byte-aligned views on the same graph. The row outputs and mask have exactly
the XYZ view's row count. Use disjoint writable binding ranges and physical buffers separate
from the inputs. `GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT` is 357,913,941 rows
to bound the packed XYZ byte span. Device storage limits can reduce it. The split uses at most
eight storage bindings and the scalar publication at most two. The contributor owns no buffers,
allocates no scratch and does no CPU readback.

The optional-view layout, view shapes, frame and origin are fixed at construction. Every replay
rewrites the rows and status from current XYZ, mask and count contents. Masked and inactive rows
have NaN XY and Z with zero validity. Active unmasked rows require finite X and Y for XY validity
and finite Z for elevation validity. Valid coordinates are copied bit for bit. A valid XY with
missing Z can still join a polygon or sample a raster. An oversized `pointCount` processes the
available prefix and writes `complete = 0`. A prefix that fits, including a zero-length prefix on
an empty view, writes `complete = 1`.

The contributor snapshots `origin` and `spatialContext` and preserves the stored coordinate
values. An explicit XY origin must match an already-relative frame. A CRS frame with a nonzero
XY storage translation can be published as relative with the same CRS and frame ID. Frames that
cannot represent this translation while preserving projection metadata require zero XY origin.
Use metric `none`, linear edges and zero XY origin for longitude/latitude. Put the polygon in
the same stored frame and provide its context separately so the join can detect an
absolute/relative mismatch.

```ts
import type {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointInPolygonJoin,
  type GPUPointInPolygonJoinProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  GPUPointCloudCoordinateViews,
  type GPUPointCloudCoordinateViewsProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPURasterSamplingParameterValues,
  GPURasterSampling,
  type GPURasterSamplingProps
} from '@luma-contributors/analysis/raster-analysis';

declare const splitProps: GPUPointCloudCoordinateViewsProps;
declare const joinProps: Omit<
  GPUPointInPolygonJoinProps, 'points' | 'spatialContext' | 'polygonsSpatialContext' | 'boundaryRule'
>;
declare const polygonsSpatialContext: GPUPointInPolygonJoinProps['polygonsSpatialContext'];
declare const grid: GPURasterSamplingProps['grid'];
declare const samplingProps: Omit<GPURasterSamplingProps, 'grid' | 'positions' | 'parameters'>;
declare const samplingParameters: GPUParameterBuffer<'float32'>;

const split = new GPUPointCloudCoordinateViews(splitProps);
graph.add(split);

graph.add(new GPUPointInPolygonJoin({
  ...joinProps,
  points: {kind: 'points', positions: split.output.positions, sourceIds: split.output.sourceRows},
  spatialContext: split.spatialContext,
  polygonsSpatialContext,
  boundaryRule: 'closed'
}));

const [originX, originY] = split.origin;
samplingParameters.write(getGPURasterSamplingParameterValues({
  method: 'nearest',
  localOrigin: [originX, originY]
}, grid));
graph.add(new GPURasterSampling({
  ...samplingProps,
  grid,
  positions: split.output.positions,
  parameters: samplingParameters.importToGraph(graph)
}));
```

Read compact polygon match IDs through the published match count. Those IDs index the attribute
table identified by `points.sourceIds`. If the input XYZ was gathered from a parent table,
compose its row map with the split's source rows using `GPUGather` from
`@luma.gl/graph/gpu-core` and pass the composed map as `points.sourceIds`. Raster samples are
already aligned with source rows. The raster sampler's mask is for raster pixels. The split's
NaN XY marks invalid query rows. For point aggregations that accept a point mask, use
`output.validity` with the packed XY.

With an absolute DEM in the same vertical datum and units, `origin[2] + Z - DEM` gives signed
height above the DEM for rows with valid Z and valid samples. The original fixture uses an
independent analytic triangle crop and a known north-up 3 × 3 grid. The point on the sloping
boundary with missing Z still has a crop match and raster sample. The corner at `(3, 0)` samples
the last cell, `152`, under the sampler's closed-extent rule. A host calculation for the first
point gives `128.25 + 40 - 150 = 18.25`.

{/* lens:GPUPointCloudCoordinateViews */}

### GPUPointCloudRasterize

Add `GPUPointCloudRasterize` to a caller-owned command graph with `graph.add(producer)`. Supply
packed `float32x3` positions, the affine raster `grid` and caller-owned `output` views. The
statistic uses position Z by default. An aligned `float32` `values` view selects another
dimension. The XY coordinates and selected value must be finite. An optional aligned `uint32`
`mask` skips rows with value zero.

- Radius mode (default) admits points strictly closer than `radius` to each cell centre, including
  exterior points whose support reaches the centre. All six statistics share this support. The
  radius defaults to the longer affine pixel diagonal. IDW uses inverse distance raised to
  `power`, with a default power of 1. An exact centre hit takes precedence, with ties resolved
  by the lowest input row. Population standard deviation divides by `pointCount`. The strict
  radius, exact-centre precedence and population divisor follow [PDAL's GDAL grid implementation](https://github.com/PDAL/PDAL/blob/master/io/private/GDALGrid.cpp).
- Bin mode assigns a point to the containing half-open pixel. An interior edge belongs to the
  larger pixel index, and the terminal edge is excluded. Bin IDW takes the lowest admitted input
  row. The inverse affine proposes a pixel and forward-affine edge checks correct the proposal.
- Optional `output.cellRows` in bin mode writes one `uint32` per input point. It uses the same
  half-open classifier and admission checks as the count band. An admitted point receives
  `row * grid.width + column`. An excluded point receives `0xffffffff`. Pass this view and the
  optional `output.status.complete` word to `GPUPointCloudPlotMetrics` for cell metrics.
- The affine maps `(column, row)` to planar coordinates and defines storage row order. An area
  pixel's centre is half a pixel inward on each axis. For point pixels the affine maps the centre
  directly. Use planar native distances with uniform cell-size mode.
- The `pointCount`, `minimum`, `maximum`, `mean`, `standardDeviation`, `idw` and `validity`
  views write exactly the `grid.width * grid.height` prefix. Use disjoint output bindings in
  buffers separate from the inputs. Empty cells have zero count and validity, and all five float
  bands receive `emptyCellValue` (default `-9999`). Use `output.validity` to distinguish a real
  statistic that equals the sentinel. Wrap the views in published `GPURaster` buffer bands with
  the active grid metadata and attach that validity to each band for downstream raster consumers.
- Optional scalar `output.status.complete` is 1 when the settings were usable and all admitted
  rows were processed. Malformed borrowed settings produce empty bands and clear the status.
  A malformed borrowed empty sentinel falls back to `-9999`.

For replay, write values from `getGPUPointCloudRasterizeParameterValues(settings)` into a
caller-owned float32 `GPUParameterBuffer` and supply its graph view as `parameters` in place of
inline `radius`, `power` and `emptyCellValue`. The seven words hold radius, power, the empty
sentinel, rounded XY origin and XY origin residuals. To translate the grid, change affine
coefficients 2 and 5 in the settings passed to the packer. The linear affine, grid shape, pixel
interpretation, mode, view lengths and optional bindings stay fixed.

Count and extrema use integer atomics. The 320-bit mean accumulator sums finite float32
significands in units of `2^-149`. IDW keeps an exponent with each distance ratio and sums the
products and their rounding residuals in a signed 480-bit accumulator with unit `2^-320`. IDW
weights and centred moment sums use 96-bit fixed-point accumulators. The sums are independent of
GPU thread scheduling. Geometry and distance weights use float32, including compensated tests
near bin edges and the radius boundary. Float32 weights, centred moments, final rounding and
device treatment of subnormal coordinates limit precision.

Limits are 11,184,810 points, 1,157,049 cells, 131,072 cells per axis, an affine infinity-norm
condition number of 32 and a projected radius of 16 cells along either axis. Radius is at most
`2^127`. Radius and power are at least the smallest positive normal float32, and power is at
most 8. The affine must remain invertible after float32 packing. Origin components must be within
half the float32 range. The circular test filters a stencil of at most 37 × 37 candidate cells.
Scratch uses 160 bytes per cell, of which the largest binding uses 116 bytes per cell. Device
storage and allocation limits also apply. PDAL window fill, percentiles, file output and
reprojection are outside the contributor's scope.

Computation lens coverage is pending.

{/* parameters: GPUPointCloudRasterize generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudRasterize` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudRasterize`.

- Packer: `getGPUPointCloudRasterizeParameterValues(settings)`, writes `GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH` (7) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudRasterizeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `grid` | `GPUPointCloudRasterizeGrid` | - |
| `mode` (optional) | `'radius' \| 'bin'` | Radius mode (default) uses a circle about each centre. Bin mode uses the containing pixel. |
| `radius` (optional) | `number` | Strict radius in planar units. Defaults to the longer affine pixel diagonal in radius mode. |
| `power` (optional) | `number` | IDW exponent in radius mode. Defaults to 1. |
| `emptyCellValue` (optional) | `number` | Finite float32 no-data value for the five float outputs. Defaults to -9999. |

{/* /parameters */}

### GPUPointCloudPlotMetrics

Add `GPUPointCloudPlotMetrics` to the same command graph as its membership producer. For cells,
pass the bin `grid` and `GPUPointCloudRasterize.output.cellRows` as `membership.cellRows`.
A compatible producer can supply one `uint32` cell row per membership point using
`row * grid.width + column` and `0xffffffff` for excluded points. For polygons, use
`GPUPointInPolygonJoin.output.featurePolygonMembership`. Matrix entry
`pointRow * areas.length + polygonRow` is nonzero for a match. Request closed boundaries from the
join for inventory plots with inclusive edges. Each overlapping plot receives the point independently.

Supply `elevations` and optional `mask` and `returnNumber` in the source-row domain. Use
`GPUPointCloudCoordinateViews.output.sourceRows` as `sourceRows` when splitting or reordering
points through that producer, and pass its `output.status` as `sourceStatus` when available.
A composed remap must index all three source attributes in its destination domain. A point is
admitted when its source row is in range, its elevation is finite and its optional mask is nonzero.
Both signs of zero represent the same height.

Supply one explicit area per group in consistent squared units. For instance, uniformly sized
planar cells can use the absolute affine determinant. Polygon areas can account for holes in the
chosen area system. The metric contributor uses prepared memberships and performs no coordinate
arithmetic. Its dense output order is raster storage order or polygon feature order.

- `pointCount` counts admitted points. `validity` is one for a populated group and zero for an
  empty group.
- `canopyCover` is the fraction of admitted heights strictly above `heightThreshold`.
- `pointDensity` divides count by area. A positive finite area gives zero for an empty group.
  An invalid area or a density above `2^127` gives NaN. The density bound is checked before division.
- `heightPercentile` stores one value per requested probability in each group. Type-7 interpolation
  uses the zero-based rank `(n - 1) * p` between adjacent sorted heights and retains ties. The smaller
  endpoint weight is formed from the integer rank remainder or its complement. A nonzero weight below
  `2^-126` between distinct bracket heights gives NaN.
- `returnRatio` stores 15 adjacent values per group for LAS return numbers 1 through 15. Each
  denominator includes all admitted points, including missing or out-of-range return numbers.
  Out-of-range numbers add to no numerator, and an absent return column gives NaN ratios.

Empty groups publish NaN for cover, percentiles and return ratios. Replay the packed
`[heightThreshold, ...percentileProbabilities]` values through the resident `parameters` view.
A malformed runtime threshold or probability affects only its corresponding metric. The number
of probabilities, membership kind, grid and view shapes are fixed at construction.

`output.status.complete` is one caller-owned `uint32` word. Pass membership and source completeness
words when provided. For cell membership, either overflow flag signals loss. For polygon membership,
`candidateOverflow` takes precedence over aggregate `overflow`. A complete dense matrix can stay
complete when only the compact output truncates. Pass geographic `antimeridianUncertainCount` and
`poleUncertainCount` when the join publishes them. Nonzero applicable uncertainty or overflow
words and incomplete upstream certificates clear completeness while leaving available metrics readable.

Supply exact-length caller-owned output views, in buffers separate from the inputs. All output
logical ranges must be disjoint. Outputs in separate dispatches may use adjacent logical ranges in
one buffer. `pointCount`, `validity`, `canopyCover` and `pointDensity` share a dispatch and must also
have disjoint aligned binding ranges.

The limits are 4,194,304 source or membership rows, 1,048,576 groups and 1–32 percentile
probabilities. The polygon limit includes the full point-count × polygon-count matrix, including
zero entries. Cell grids inherit the rasterizer’s affine limits, including a maximum affine
condition number of 32 and a maximum of 131,072 cells per axis. Device binding limits also apply.

Compare matching populations using R `quantile(type = 7)` and caller-defined lidR `pixel_metrics`
and `plot_metrics`. Divide built-in return percentages for ordinals 1–5 by 100 and use a custom
metric for ordinals 6–15 and explicit area. The repository’s
[fixture generator](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-pointcloud/plot-metrics/generate-lidr-plot-metrics.R)
uses original returns and writes versioned rows for cell and plot populations, including overlaps,
ties, empty groups and missing return numbers. Separate GPU fixtures cover exact grid and plot edges.

Computation lens coverage is pending (RO-PC-03).

{/* parameters: GPUPointCloudPlotMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudPlotMetrics` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudPlotMetrics`.

- Packer: `getGPUPointCloudPlotMetricsParameterValues(settings)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUPointCloudPlotMetricsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `heightThreshold` | `number` | Strict threshold in the units of the supplied elevations. |
| `percentileProbabilities` | `readonly number[]` | One to 32 probabilities in [0, 1]. Output uses the given order, including repeats. |

{/* /parameters */}

### `GPUPointCloudGround`

- Props include `positions`, `classifications`, `grid`, `minimumSurface`, `coverage` and `radii`.
- Supply `initialThreshold`, `slope` and `maximumThreshold` when `parameters` is absent. This also applies when `gridParameters` supplies the origin and cell size.
- A resident `parameters` view supplies one float32 threshold per radius and takes precedence over any literal thresholds. To fill the view on the CPU, call `getGPUPointCloudGroundParameterValues(settings, grid, radii)` using the same grid and radii as the contributor. The packer uses the constructor's radius limits and rounds each computed threshold to float32 once.
- Compile-time: grid, radii and view shapes.
- Outputs: `groundMask`, `outputClassifications`, `status`.
- Status bits: 1 `..._GROUND_STATUS_UNSUPPORTED` (outside the grid, not finite, uncovered cell, or a
  covered cell whose terrain elevation is nonfinite),
  2 `..._INCOMPLETE_WINDOW` (the final window reaches past covered cells). Bit 1 excludes bit 2.
- Limits: 1 to 32 radii (`GPU_POINT_CLOUD_MAXIMUM_GROUND_RADIUS_COUNT`, three kernels each), each radius 1 to 32
  cells (`GPU_POINT_CLOUD_MAXIMUM_GROUND_RADIUS_CELLS`, each cell scans (2r+1)² neighbors).

{/* parameters: GPUPointCloudGround generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudGround` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudGround`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudGroundParameterValues(settings, grid, radii)`, writes `getGPUPointCloudGroundParameterLength(...)` `float32` values.
  - `grid` (`PointCloudRasterGrid`): The contributor's compile-time grid.
  - `radii` (`readonly number[]`): The contributor's compile-time radii, in cells.

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudGroundParameterValues`:

| Field | Type | Description |
|---|---|---|
| `initialThreshold` | `number` | Nonnegative elevation threshold added at every stage, in z units. |
| `slope` | `number` | Nonnegative terrain slope per cell of radius increment. |
| `maximumThreshold` | `number` | Nonnegative upper threshold, at least initialThreshold. |

{/* /parameters */}

### `GPUPointCloudSMRF`

- Props: `positions`, `classifications`, `grid` (at least 2 by 2), `mask`, `slope`, `scalar`,
  `threshold`, `window`, `cut`, `groundClass`, `otherClass`, `onlyGround`.
- Per-frame: optional `parameters: float32[2 + maximumRadius]` from
  `getGPUPointCloudSMRFParameterValues(settings, grid, maximumRadius)` overrides `slope`, `scalar`
  and `threshold`. The packer rounds per-radius slope products once, matching constructor thresholds.
  Pass the contributor's `maximumRadius` and grid.
- Compile-time: grid, window, cut, class labels, onlyGround, optional mask and view shapes.
  Construction captures the grid, including its origin and row direction, and retains the supplied
  GPU views for subsequent submissions.
- `mask` is source-position-row aligned: nonzero keeps a point; zero excludes it and retains its
  original classification.
- Outputs: `groundSurface` (per cell), `groundMask`, `outputClassifications`, `status` (per point).
- Status bits: 1 `..._SMRF_STATUS_INVALID`, 2 `..._NO_TERRAIN`, 4 `..._EXCLUDED`, 8 `..._INPAINTED`
  (inpainted terrain, or within the filter margin of the grid edge). Bits 1, 2 and 4 are exclusive
  and exclude bit 8.
- Limits: window at most 64 cells (`GPU_POINT_CLOUD_MAXIMUM_SMRF_WINDOW_CELLS`; the openings are unrolled
  into published `GPURasterErosion` and `GPURasterDilation` passes of radius at most 8, about 50 passes at
  the default 18 and 350 at 64), cut at most 32 cells
  (`GPU_POINT_CLOUD_MAXIMUM_SMRF_CUT_CELLS`). The inpainting valid counts are published `GPUReduction` sums. The
  inpainting ring search is still a per-cell loop that can reach `max(width, height)` rings on sparse coverage.

{/* parameters: GPUPointCloudSMRF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudSMRF` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudSMRF`.

- Packer: `getGPUPointCloudSMRFParameterValues(settings, grid, maximumRadius)`, writes `getGPUPointCloudSMRFParameterLength(...)` `float32` values.
  - `grid` (`PointCloudRasterGrid`): The contributor's compile-time grid.
  - `maximumRadius` (`number`): The contributor's compile-time maximumRadius, in cells.

Parameter-buffer settings packed by `getGPUPointCloudSMRFParameterValues`:

| Field | Type | Description |
|---|---|---|
| `slope` (optional) | `number` | Nonnegative terrain slope; default 0.15. |
| `scalar` (optional) | `number` | Nonnegative multiplier of the terrain gradient; default 1.25. |
| `threshold` (optional) | `number` | Nonnegative elevation threshold in z units; default 0.5. |

{/* /parameters */}

### `GPUPointCloudClothGround`

Import `GPUPointCloudClothGround` from `@luma-contributors/analysis/pointcloud-analysis`
and add it with `graph.add(new GPUPointCloudClothGround(props))`. Provide packed `float32x3`
positions in native planar XY and calibrated positive-up Z in one vertical datum. An optional
packed `uint32` mask admits nonzero source rows. The caller owns the packed `float32`
`output.groundSurface` with one row per grid cell and the packed `uint32` `output.groundMask`
and `output.validity` with one row per source position. The five `output.status` views each
hold one `uint32` word. Computation stays on the GPU.

Set the grid dimensions, row direction and sweep budget at construction. Use a caller-owned
`GPUParameterBuffer` and `getGPUPointCloudGridParameterValues` to pack the current lower-left
origin and positive square-cell size into `gridParameters`. The mapper reads X, Y and cell size.
The Z origin word has no effect. Rows default to southward order. The grid uses half-open cells
and an interior horizontal edge belongs to the cell on its north side in either row order.
Scatter checks the lower XY faces before dividing by cell size, so a point below either lower
face is excluded even if the quotient rounds to zero. Rows with a zero mask, nonfinite XYZ,
unrepresentable float32 XY offsets, out-of-grid positions or Z magnitude above 2^120 receive
zero ground mask and validity.

The lowest admitted return in each occupied cell supplies the collision height on the inverted
surface. The cloth starts at the highest inverted collision. Each sweep applies a downward
displacement and spring forces from in-grid axial neighbors, then projects onto the collision
constraint. Empty cells can bridge between neighbors, with their fall bounded by the deepest
occupied collision. Integration and point classification use heights relative to the lowest
occupied return. The published surface restores the input datum and rounds to float32. A point
counts as ground when its absolute vertical distance to the relative cloth height in its
containing cell is at most `threshold` in the input's elevation units.

Pack `gravityStep`, `stiffness`, `convergenceTolerance` and `threshold` into `parameters` with
`getGPUPointCloudClothGroundParameterValues`. The accepted ranges are `[2^-100, 2^120]` for
`gravityStep`, `[0, 0.25]` for `stiffness`, `[0, gravityStep / 2]` for
`convergenceTolerance` using the float32-encoded gravity step, and `[0, 2^120]` for `threshold`.
Rewrite either four-word parameter buffer before submission to change its contents without
rebuilding the graph.

`maximumIterations` is an integer from 0 through 256 and defaults to 128. `iterationCount`
counts executed sweeps. The GPU gates each sweep, reduction and scalar decision. It stops
when no cell moves farther than the tolerance in one sweep. On budget exhaustion the current
surface and valid-row labels are provisional, with `iterationLimitReached = 1`, `converged = 0`
and `complete = 0`. A zero budget publishes the initialized plane when there is support.
A valid empty cloud publishes zero surface and point values, zero sweeps and `complete = 1`
and `converged = 1`. Invalid uploaded cloth or grid settings clear every output and status word.
`approximation = 1` marks a supported cloth estimate. `complete` certifies the sweep criterion
for admitted points, including a valid empty result.

Packed XYZ addressing allows at most 1,431,655,743 source rows. Grid axes allow at most 2^24
cells each and the grid at most 2^32 − 2 cells total. Device storage bindings and allocation
limits further restrict these counts. The convergence reduction requires at least 256 workgroup
invocations along X and 3,072 bytes of workgroup storage. A nonempty position view or nonzero
budget requires seven storage buffers per shader stage. The empty zero-budget case requires six.

This implementation uses an overdamped four-neighbor float32 update with one particle per cell.
Large elevation ranges can limit relative-height resolution. Steep terrain, wide unsupported
gaps, low outliers and cell-size choice can affect classification. Real-scene parameter
calibration remains open. The inverted-cloth method is described by Zhang et al. (2016).
[An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation](https://doi.org/10.3390/rs8060501)

{/* lens:GPUPointCloudClothGround */}

{/* parameters: GPUPointCloudClothGround generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudClothGround` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudClothGround`.

- Packer: `getGPUPointCloudClothGroundParameterValues(settings?)`, writes `GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH` (4) `float32` values.
- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.

Parameter-buffer settings packed by `getGPUPointCloudClothGroundParameterValues`:

| Field | Type | Description |
|---|---|---|
| `gravityStep` (optional) | `number` | Free-fall displacement in elevation units per round, default 0.25. |
| `stiffness` (optional) | `number` | Dimensionless per-neighbor spring coefficient in [0, 0.25], default 0.1875. |
| `convergenceTolerance` (optional) | `number` | Absolute movement tolerance in elevation units, default min(0.001, gravityStep / 2). |
| `threshold` (optional) | `number` | Inclusive vertical distance to the cloth in elevation units, default 0.5. |

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

{/* /parameters */}

### `GPUPointCloudRuleClassification`

Import `GPUPointCloudRuleClassification` from `@luma-contributors/analysis/pointcloud-analysis`.
Supply packed views from `GPUPointCloudFeatures` and `GPUPointCloudHeight` in original source order.
The middle component of `features.shapes` is planarity. Height thresholds use the units of supplied
height above ground. Use a common grid placement and vertical datum when preparing heights.

Pass the ground filter as `ground: {kind: 'ground' | 'smrf', groundMask, status}` with the matching
literal kind. Nonzero per-row status withholds the prediction, including uncertified morphology
windows and SMRF inpainted rows. For `GPUPointCloudClothGround` supply
`ground: {kind: 'cloth', groundMask, validity, status}` with `status.complete`. An uncertified
cloth withholds both ground and non-ground predictions.

Pass the winning `GPUPointCloudPlaneSegmentation` output as `plane`. Building requires membership
in a plane that meets the support cutoff based on `requiredCount`. The classifier reads only
the ascending live prefix of `sourceRows`. With consistent overflow, a listed member remains
known and an unlisted row before the prefix endpoint is a known nonmember. If the omitted count
fills the entire remaining source-row range, every row in that range is a known member. Otherwise
a building candidate in that range can have unresolved membership. Malformed plane evidence
withholds predictions that depend on plane membership. An empty, degenerate or insufficient-support
result supplies zero membership with separate search diagnostics.

A plane search on a compacted cloud needs remapped original source-row IDs. When the result
overflows, the remap must preserve the retained prefix order. A complete result may be sorted
after an arbitrary remap. A source-aligned mask can restrict the search to non-ground candidates.
The search estimates one plane and can miss other planes or roof faces.

A nonzero source mask admits the row. A usable ground result gives class 2. Non-ground rules
require zero feature and height status, usable finite height, planarity in [0, 1] and LAS return
number in [1, 15]. Building (6) requires a qualifying plane membership, minimum height and
planarity, and an early enough return. Vegetation (5) requires minimum height, maximum planarity
and a late enough return. Comparisons are inclusive, and building wins when both rules match.
A usable row that meets neither rule is unknown (1) with validity one. Excluded rows and rows
with withheld predictions receive `0xffffffff` with validity zero.

All destinations are caller-owned and refreshed on submission. `invalidCount` counts selected rows
with withheld predictions. `inputIncomplete` signals overflow, malformed plane evidence or an
uncertified cloth. `complete` requires usable parameters, complete supplied evidence and usable
predictions on every selected row. That certificate is scoped to the supplied plane result and
allows valid rule-unknown rows. Evaluate thresholds against labeled data before transferring them
to another landscape.

The classifier accepts 0 to 16,777,216 rows and 0 to 131,072 plane slots before device storage
and dispatch limits. A zero-capacity plane view may sit at the end of its backing buffer. Scratch
uses three row-proportional uint32 arrays, three plane control words and reduction partials.
The classifier adds at most ten command nodes and uses at most eight storage bindings per pass.

Pack seven thresholds into a caller-owned float32 view. The graph replays with new threshold
contents. Heights are nonnegative and finite in float32. Threshold words must encode zero or a
normal float32 value, with smallest positive normal 2⁻¹²⁶. A raw subnormal threshold word
invalidates non-ground rules for that submission. A nonzero subnormal planarity or height word
invalidates the corresponding non-ground row. The shader examines raw bits before comparison.

{/* lens:GPUPointCloudRuleClassification */}

{/* parameters: GPUPointCloudRuleClassification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudRuleClassification` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudRuleClassification`.

- Packer: `getGPUPointCloudRuleClassificationParameterValues(settings)`, writes `GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH` (7) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudRuleClassificationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumBuildingPlanarity` | `number` | Inclusive minimum planarity in [0, 1]. |
| `minimumBuildingHeight` | `number` | Inclusive minimum height above ground in input elevation units, finite and nonnegative. |
| `maximumBuildingReturnNumber` | `number` | Inclusive upper LAS return number in [1, 15]. |
| `minimumPlaneSupport` | `number` | Minimum number of distinct live source rows in a usable plane, from 3 to the plane row limit. |
| `maximumVegetationPlanarity` | `number` | Inclusive maximum planarity in [0, 1]. |
| `minimumVegetationHeight` | `number` | Inclusive minimum height above ground in input elevation units, finite and nonnegative. |
| `minimumVegetationReturnNumber` | `number` | Inclusive lower LAS return number in [1, 15]. |

{/* /parameters */}

### `addPointCloudRuleClassificationRecipe`

Schedule the feature, height, ground and plane producers first, then pass their views and the
classifier destinations as `classification`. Pass the original LAS classification or another
source-aligned reference as `referenceLabels.values`, plus an optional reference mask.
Supply the caller-owned `GPUClassificationAgreement` destinations as `agreement`.

The original reference stays read-only. The recipe groups LAS vegetation codes 3, 4 and 5 into
evaluation bucket 5 in `intermediates.referenceLabels`. It uses one extra 32-bit word per row
and one normalization pass when rows are present. The agreement result arranges reference rows
against prediction columns. Default class order is [1, 2, 5, 6]. A custom order must include
those four values and may include other reference classes up to the agreement limit of 64 classes.
Withheld predictions and rows rejected by the reference mask are excluded. The agreement
certificate covers the evaluated subset.

The `plane` stage reports the borrowed upstream `code`, `count`, `requiredCount`, `overflow`,
`iterationCount`, `converged`, `iterationLimitReached` and `approximation` views. The search
diagnostics distinguish a budget-exhausted miss from a short input with zero members. The
`classification` stage reports evidence loss independently of the `agreement` stage.

{/* lens:addPointCloudRuleClassificationRecipe */}

### `GPUPointCloudICP`

- Props: `source`, `target`, `maximumDistance`, `maximumIterations` (1 to 100 inclusive, default 20,
  `GPU_POINT_CLOUD_MAXIMUM_ICP_ITERATIONS`), `targetGrid`, `metric`, `targetNormals`, `robust`,
  `initialTransform`, `origin`, tolerances.
- Per-frame: optional `parameters: float32[22]` from `getGPUPointCloudICPParameterValues(settings, origin)`
  overrides maximum distance, robust scale, both tolerances and the initial transform. Pass the
  same origin as the contributor so the packer converts absolute transforms to its local frame.
  Set the packer's `robustMethod` to the contributor's compile-time `robust.method` (the packer
  defaults to `'tukey'` to preserve earlier validation). Huber accepts every positive finite
  float32 scale; only Tukey requires a finite, nonzero float32 square. When a Huber square is out
  of range, the unused square slot is 1; the unsquared scale retains its requested float32 value.
- Compile-time: maximumIterations, metric, robust method (including whether it is enabled), targetGrid,
  origin and view shapes.
- Construction captures `targetGrid`, `origin` and the fallback `initialTransform`. The constructor
  and parameter packer both require all 16 finite entries when an initial matrix is supplied.
- `maximumIterations` fixes the graph passes and history length. The producer accepts 1–100
  and defaults to 20. Kepler's `pointcloud-icp` binding accepts 1–30 and defaults to 10.
- Outputs: `transform` (16), `history` (exactly `maximumIterations` resolved `float32x3` rows),
  `inlierMask`, `status` (1 row).
- Status codes (values, not bits): 0 `..._ICP_STATUS_CONVERGED`, 1 `..._ITERATION_LIMIT`,
  2 `..._INSUFFICIENT_MATCHES`, 3 `..._DEGENERATE`, 4 `..._EIGENSOLVE_EXHAUSTED`.
  Generalized ICP also reports 5, `GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE`, and publishes
  the initial pose with zero history and a zero inlier mask when any input covariance fails validation.
- Limits: iterations are unrolled graph nodes. Without `targetGrid`, source × target at most 2^27.

A supplied `targetGrid` admits target coordinates at both finite float32 endpoints when they
fall inside the half-open grid. Integer division places targets whose opposite-sign displacement
can overflow. The transformed-source search takes the outer bounds of the origin-first and
cutoff-first calculations to preserve correspondence coverage when position and cutoff nearly
cancel. The one-cell guard and inclusive distance test still apply.

The target grid allows up to 2^24 cells per axis and 4,294,967,294 total cells, subject to the
device's storage binding limits. The origin must remain finite when converted to float32.
The rigid fit still depends on the conditioning of the float32 positions.

#### Trimmed ICP and coarse initialization

Set `overlapRatio` to a fixed fraction in `(0, 1]` for unweighted point-to-point ICP with
`robust` omitted. Each round finds the nearest eligible target within the inclusive
`maximumDistance` for each source row and fits the smallest `ceil(source.length × overlapRatio)`
float32 squared residuals. Equal ranking keys keep source row order. The ratio counts every source
row, including rows without a match. A ratio of one requires an eligible match for every source
row. Trimming accepts up to 16,777,216 source rows, subject to device binding and graph limits.

The fit needs at least three retained pairs and the full requested overlap. History reports
retained support and pre-update RMSE. The final `inlierMask` marks the ranked prefix at the
published transform, in original source order. An update that loses support reports
`GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES`, restores the last accepted pose and reports
a zero translation step. When the initial pose has too few pairs, ICP returns it with its partial
mask. After the trimmed fit stops, later history rows repeat the last accepted count and RMSE
with zero step.

Set `globalAlignment: true` to try a bounded, descriptor-free pose search before local ICP.
Supply a writable one-row `GraphDataView<'uint32'>` at
`output.globalAlignment.status.approximation`. It receives 1 when the search is enabled,
including fallback to the caller pose, and 0 when the view is supplied with the option disabled.
The main `status` describes the subsequent local fit.

The search samples at most 16 eligible positions per cloud. A supplied `targetGrid` restricts
the sample to indexed target rows. The candidates include the caller pose, four proper PCA
axis-sign poses and rigid fits to approximately congruent four-point tuples. Up to four source
bases each consider up to 16⁴ ordered target tuples. A four-point fit must pass all six edge
length comparisons, yield a unique proper rotation and place all four pairs within the cutoff.
Missing sample slots are excluded.

Coarse scoring prefers greater support within `maximumDistance`, then lower quantized squared
Euclidean residual. Ties keep the earlier candidate, starting with the caller pose. The nearest
sampled target must also have a usable normal for point-to-plane and positive weight when robust
weighting is enabled. An alternative pose needs at least three supported sample rows for
point-to-point or six for point-to-plane. The local solver still determines rank.

Sampling can miss overlap or select an ambiguous pose. PCA requires the second eigenvalue of the
centered, scaled scatter matrix to exceed both `1e-30` and `1e-6` times the largest eigenvalue.
Positions are scaled by the largest absolute sample coordinate. Use origin-relative positions
when a large shared offset pushes the scatter below that floor. The four-point and caller-pose
candidates remain available within their eligibility rules.

Both options are fixed at construction. The 22-word per-frame `parameters` view still supplies
the live cutoff and caller pose.

#### Generalized ICP

Set `metric: 'generalized'` and supply `sourceCovariance` and `targetCovariance`. Each view
contains exactly six packed `float32` words per point in `xx, xy, xz, yy, yz, zz` order, matching
`GPUPointCloudFeatures.output.covariance`. Use each cloud's own axes and squared position units.
Supply positive definite matrices and regularize singular neighborhood estimates before upload.
Each submission checks all input covariances with diagonally equilibrated Cholesky factorization
and a minimum pivot ratio of `1e-6`. Nonfinite, non-positive-definite or numerically singular
input reports status 5, `GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE`.

With otherwise valid inputs, an empty source or target reports `INSUFFICIENT_MATCHES` (2) and
publishes the initial pose, zero history and zero source inlier flags. All views must belong to the
graph. An unused empty view may end exactly at its backing buffer boundary.

Nearest-target matching uses Euclidean distance with inclusive `maximumDistance` and an optional
`targetGrid`. At pose `(R, t)`, a match has error `d = q − (R p + t)` and combined covariance
`C = C_target + R C_source Rᵀ`. The fit uses the squared Mahalanobis residual `dᵀ C⁻¹ d`.
`robust.method` applies optional Huber or Tukey weights to the Mahalanobis norm, with `robust.scale`
in dimensionless units. A pair is excluded if the combined covariance fails factorization, the
whitening or its derivatives are nonfinite, or any unweighted whitened component exceeds `2^63`
in magnitude before weighting. Moment sums and the weighted mean square must fit in float32.

Each Gauss–Newton round holds correspondences and robust weights fixed and differentiates the
transformed positions and covariance whitening. It needs at least three positive-weight pairs.
The second eigenvalue of the unweighted scatter of positive-weight matched targets must exceed
`1e-6` times the largest. A failed rank check, a pose-system pivot ratio below `1e-5` or a nonfinite
solve reports `DEGENERATE` (3). Each update rotates about the weighted source centroid and scales
the angular and translation increments together to cap rotation at `0.25` radians and centroid
translation at `maximumDistance`. The fit is local and depends on the starting pose and overlap.
On iteration exhaustion it publishes the last iterate with `ITERATION_LIMIT` (1).

History stores the pre-update positive-weight pair count, dimensionless weighted Mahalanobis
RMSE `sqrt(sum(weight × dᵀ C⁻¹ d) / sum(weight))`, and the applied centroid translation length in
coordinate units. Frozen rounds repeat the last count and RMSE with zero step. A nonfinite
aggregate RMSE on a failed solve is stored as NaN. The final source-order `inlierMask` is recomputed
at the published pose using the same eligibility and positive-weight checks.

Generalized ICP accepts 1–100 iterations, at most 16,777,216 source rows for exact float32 history
counts, and at most 715,827,872 target rows for uint32 covariance addressing with the worst
aligned-binding prefix. Device binding and allocation limits can be lower. The largest generalized
per-source-row scratch view uses 100 bytes per row. The 2^27 unindexed pair limit still applies.
Omit `overlapRatio` and leave `globalAlignment` disabled. If supplied, its `approximation` output
receives zero. The 22-word `parameters` view can update the cutoff, robust scale, stopping
tolerances and initial pose. Rebuild for changes to the metric, robust method or view shapes.

{/* parameters: GPUPointCloudICP generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudICP` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudICP`.

- Packer: `getGPUPointCloudICPParameterValues(settings, origin?)`, writes `GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH` (22) `float32` values.
  - `origin` (`readonly [number, number, number]`): The contributor's compile-time local origin, when present.

Parameter-buffer settings packed by `getGPUPointCloudICPParameterValues`:

| Field | Type | Description |
|---|---|---|
| `maximumDistance` | `number` | Positive inclusive correspondence distance with a finite, nonzero float32 square. |
| `translationTolerance` (optional) | `number` | Nonnegative translation-step tolerance; default 1e-5. |
| `rotationTolerance` (optional) | `number` | Nonnegative rotation-column-change tolerance; default 1e-5. |
| `robustScale` (optional) | `number` | Positive finite float32 scale; default 1. Dimensionless for generalized ICP. Tukey also requires a finite nonzero square. |
| `robustMethod` (optional) | `'huber' \| 'tukey'` | Match the contributor's compile-time robust.method; default tukey preserves earlier validation. |
| `initialTransform` (optional) | `readonly number[]` | Absolute column-major rigid initial transform; default identity. |

{/* /parameters */}

### `GPUPointCloudChange`

- Props: `reference`, `comparison`, `cores`, `normals`, `alignment`, `radius`, `halfDepth`,
  `minimumSupport`, uncertainty options, optional `grid`. Cylinder `halfDepth` uses input
  coordinate units and must remain strictly positive and finite after float32 rounding.
  `confidenceMultiplier` is dimensionless, default 1.96, with the same positive finite float32
  requirement at construction and in `getGPUPointCloudChangeParameterValues`. For example,
  `1e-100` is rejected because it rounds to 0; errors report both values.
- Per-frame: optional `parameters: uint32[12]` from `getGPUPointCloudChangeParameterValues`
  overrides minimum support, registration error/covariance, confidence multiplier and the supplied
  sampling covariance values. Word 0 holds exact uint32 support; other words carry float32 bit
  patterns. Covariance model presence and uncertainty combination stay compile-time.
- Compile-time: radius, halfDepth (bounded cylinder candidate loops), grid, optional covariance
  model, uncertainty combination, alignment-view presence and view shapes. Construction captures
  the grid and covariance descriptors. The alignment transform view remains a per-frame input.
  With parameters, one extra per-core pass projects registration covariance and grid support into
  a `float32x3` scratch view, keeping every stage at eight or fewer storage bindings.
- Outputs: `changes`, `roughness` (`float32x3` per core), `counts` (two per core), `status`.
- Status codes (values, not bits): 0 `..._CHANGE_STATUS_VALID`, 1 `..._INVALID_CORE`,
  2 `..._INSUFFICIENT_SUPPORT`, 3 `..._NONFINITE_UNCERTAINTY`. In grid mode the flag
  `GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE` (0x100) is OR-ed onto any code except
  `..._INVALID_CORE` when a cell the core's cylinder needs lies outside the grid, so its counts may
  be incomplete. Use `decodeGPUPointCloudChangeStatus` to read the base `outcome` independently
  of `gridIncomplete`, and `decodeGPUPointCloudChangeRow` to read a complete core row below.
- Grid limit: each core visits `(ceil(2 * sqrt(halfDepth^2 + radius^2) / cellSize) + 3)^3` cells, at
  most `GPU_POINT_CLOUD_MAXIMUM_CHANGE_CELLS_PER_CORE` (2^20, about 4,800 times the largest use in
  the tests); the constructor asks for a larger `cellSize` above it.
- Limits: without `grid`, cores × (reference + comparison) at most 2^27; with `samplingCovariance`,
  at most 32768 points per cloud (`GPU_POINT_CLOUD_MAXIMUM_SAMPLING_COVARIANCE_POINTS`).
- Grid path: pass a `grid` of the same kind `GPUPointCloudNeighborhoods` takes. The reference and
  the aligned comparison are indexed once per encoding, and each core visits only the cells that the
  bounding box of its cylinder touches (half-depth along the normal, radius across it, plus one cell of margin).
  When both routes retain the same samples, counts agree exactly and base outcomes agree after
  masking off `GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE` (0x100). Changes and roughness then
  agree up to float32 summation order (the tests compare to four decimals on the PDAL golden fixture
  and on a random cloud with tilted normals, alignment and sampling covariance). A cylinder can
  cross the grid edge while all three samples from each epoch remain inside: both routes then
  publish counts `[3,3]` and the same displacement, but indexed status is 256 and unindexed status is 0.
  Points outside the half-open grid do not participate, so cover both aligned clouds to retain the
  same samples; covering every cylinder's needed cells also avoids the incomplete-grid flag.
  The work is one kernel per cloud and a final
  combining kernel in both modes.

A published displacement can still have incomplete grid support. For example, raw status word
`256` (`0x100`) has base outcome `GPU_POINT_CLOUD_CHANGE_STATUS_VALID` (0) and the
`GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE` flag. With readback `changes = [2,1,3]`,
`roughness = [0,0,1]` and `counts = [8,6]` for core row 0, the signed
comparison-minus-reference displacement is +2 coordinate units, interval bounds are [1,3],
detection limit is 1 coordinate unit, and reference/comparison supports are 8 and 6 respectively.
Those are retained support counts, not a certification that the cylinder is complete. The base
outcome says the measurement is published; the independent flag says its spatial support is
incomplete. Preserve the raw word when logging. Do not test `word === 0` to distinguish an invalid
core from a published but incomplete measurement. This hand-worked example uses constant epoch
elevations differing by 2, `registrationError: 1`, `confidenceMultiplier: 1` and linear uncertainty
combination: zero sampling variance plus unit registration error gives detection limit 1.

Decode the typed readbacks or their offset-aware raw bytes through the public entry:

```ts
import {
  decodeGPUPointCloudChangeStatus,
  decodeGPUPointCloudChangeRow
} from '@luma-contributors/analysis/pointcloud-analysis';

// Literal one-core readbacks for the hand-worked example above.
const typed = {
  changes: new Float32Array([2, 1, 3]),
  roughness: new Float32Array([0, 0, 1]),
  counts: new Uint32Array([8, 6]),
  status: new Uint32Array([256])
};
const typedRow = decodeGPUPointCloudChangeRow(typed, 0);
const status = decodeGPUPointCloudChangeStatus(typed.status);
// status: {word: 256, code: 0, outcome: 'valid', gridIncomplete: true}
// typedRow: displacement 2, lowerBound 1, upperBound 3,
// referenceRoughness 0, comparisonRoughness 0, detectionLimit 1,
// referenceCount 8, comparisonCount 6, status as above.

function offsetReadback(values: Float32Array | Uint32Array): Uint8Array {
  const storage = new Uint8Array(values.byteLength + 3);
  storage.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), 3);
  return storage.subarray(3); // deliberately unaligned, nonzero byteOffset
}
const raw = {
  changes: offsetReadback(typed.changes),
  roughness: offsetReadback(typed.roughness),
  counts: offsetReadback(typed.counts),
  status: offsetReadback(typed.status)
};
const rawRow = decodeGPUPointCloudChangeRow(raw, 0); // same fields and values
const rawStatus = decodeGPUPointCloudChangeStatus(raw.status); // same status
const bufferStatus = decodeGPUPointCloudChangeStatus(typed.status.buffer);
```

`changes` and `roughness` require `Float32Array`; `counts` and `status` require `Uint32Array`.
Every port also accepts little-endian `Uint8Array` or `ArrayBuffer` readbacks. A byte subview's
own offset and length are respected, including unaligned offsets: do not pass its entire backing
buffer when it contains a prefix or unrelated data. Decoding a row reads only its lanes without
copying all result buffers. Displacement, interval bounds, both sample roughnesses and detection
limit have the input coordinate units; counts are numbers of retained samples in the two epochs.
Status remains in core-row order, one word per core.

Malformed element types, byte lengths not divisible by four, and reads shorter than the requested
row's layout are rejected. Row `r` needs at least `3 * (r + 1)` floats in each float port,
`2 * (r + 1)` count words and `r + 1` status words. The status-only decoder needs one whole word;
it also accepts a numeric word. Missing words never imply success. Accept a published result by
`status.outcome === 'valid'` and separately apply your policy for `status.gridIncomplete`; raw
word equality with zero conflates these two decisions.

{/* parameters: GPUPointCloudChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudChange` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudChange`.

- Packer: `getGPUPointCloudChangeParameterValues(settings?)`, writes `GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH` (12) `uint32` values.

Parameter-buffer settings packed by `getGPUPointCloudChangeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumSupport` (optional) | `number` | Minimum points required in each epoch's cylinder, an integer of at least 2 that defaults to 3. |
| `registrationError` (optional) | `number` | Nonnegative registration uncertainty in coordinate units, added to the sampling standard error. |
| `registrationCovariance` (optional) | `readonly [number, number, number, number, number, number]` | Optional aligned-frame translation covariance [xx,xy,xz,yy,yz,zz]; projected along each normal. |
| `confidenceMultiplier` (optional) | `number` | Dimensionless two-sided normal quantile, default 1.96 (95%); must remain finite and strictly positive in float32. |
| `samplingCovariance` (optional) | `{ referenceVariance: number; comparisonVariance: number; correlationLength: number; }` | Optional known covariance of normal-direction measurement error: sigma² exp(-distance²/(2 length²)). Uses all within-cylinder pairs exactly; variances are supplied separately from empirical roughness. |

{/* /parameters */}

### `GPUPointCloudVoxelCentroids`

Add `GPUPointCloudVoxelCentroids` to a caller-owned command graph with `graph.add(producer)`.
Supply packed `float32x3` positions in a local Cartesian frame with native linear units on all
three axes. An optional aligned `uint32` mask excludes rows with a zero word. The caller-owned
parameter view holds four float32 words for the grid origin and voxel size. Pack them with
`getGPUPointCloudVoxelCentroidsParameterValues({origin, voxelSize})` and write them before
submission. The origin defaults to `[0, 0, 0]`. Position, mask and parameter contents can change
between submissions. Grid dimensions and view layouts are fixed at construction.

Packed float32 positions, origin and voxel size define the faces. An interior face belongs to
the positive-side voxel. The minimum faces are included and the upper outer faces are excluded.
Nonfinite, masked and out-of-grid rows are excluded. Voxel `(x, y, z)` occupies row
`x + width * (y + height * z)`.

Supply one row per voxel in the caller-owned `output.counts` (`uint32`), `output.centroids`
(`float32x3`) and `output.representatives` (`uint32`). Populated voxels contain the exact
population, an arithmetic XYZ mean and the minimum original source row. Empty voxels contain
count zero, mean `[0, 0, 0]` and representative `0xffffffff`. Stable sort and a fixed
pairwise mean tree determine the order of float32 arithmetic. Centroid precision is subject to
float32 rounding and device treatment of subnormal results.

The required one-row `uint32` output `status.complete` is 1 for a valid grid, including a valid
empty cloud. Invalid runtime parameters publish empty voxels and clear completeness. Choose a
positive normal float32 voxel size at most `2 ** (127 - ceil(log2(max(gridSize))))`. This
bounds each axis span by 2^127. Limits are 2^24 input points, 2^24 cells per axis and
4,294,967,294 total voxels, subject to the device's buffer and storage binding limits. The
nonempty route stores a packed float32x3 mean tree with fewer than twice the input row count
and a uint32 segment-offset array with one more row than the voxel count.

For partitioned clouds, use an identical grid for every part and mask out any halo replicas.
Pass `{...producerOutput, sourceRowOffset}` to `GPUPointCloudVoxelMerge`. Attribute means,
when needed, are a separate input to the merge.

{/* parameters: GPUPointCloudVoxelCentroids generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointCloudVoxelCentroids` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudVoxelCentroids`.

- Packer: `getGPUPointCloudVoxelCentroidsParameterValues(inputSettings)`, writes `GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudVoxelCentroidsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` (optional) | `readonly [number, number, number]` | Local coordinate of the minimum corner of voxel [0, 0, 0]. Defaults to [0, 0, 0]. |
| `voxelSize` | `number` | Common voxel edge length, in the same units as positions. |

{/* /parameters */}


### GPUPointCloudVoxelMerge

Construction captures the `parts` array, each part's view handles and `sourceRowOffset`, and nested
attribute `means`/`counts` and completeness descriptors. Later descriptor edits cannot redirect
bindings. Contents of the captured GPU buffers remain live.

- Props: `parts` (counts, centroids, representatives, `sourceRowOffset`, optional attribute and
  optional `status.complete`), `partitionPolicy: 'disjoint-owned-rows'` and merged outputs.
- Outputs: `counts`, `centroids`, `representatives`, `status`, optional attribute means and counts.
- Status bits: 1 `..._VOXEL_MERGE_STATUS_COUNT_OVERFLOW` (merged count above uint32),
  2 `..._REPRESENTATIVE_OVERFLOW` (representative plus offset above the largest row ID), and
  4 `GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE` (a supplied part certificate differs
  from 1). The incompleteness bit is set for every voxel, combines with either overflow bit,
  and clears on a later complete submission. The merge still writes its payload for inspection.
  Reject voxels with nonzero status.
- Limits: part `sourceRowOffset` below 2^32 - 1. Supply one packed `uint32` completeness word
  per certified part, including when the voxel-aligned views are chunked.

### `GPULidarNoiseModel`

Add `GPULidarNoiseModel` from `@luma-contributors/analysis/pointcloud-analysis` to a
`GPUCommandGraph` after the clean ray pass. Supply a stable, unique `uint32` ID and a nominal
scene-frame direction for each pulse. In a common local Cartesian frame, trace equally weighted
sub-rays over the largest aperture needed. Store clean ranges and
`(incidence cosine, reflectance, off-axis angle in radians)` in pulse-major order. Supply angles
for misses too. Valid ranges are in `[1e-4, 1e7]` local units. Cosine and reflectance are in
`[0, 1]`. A NaN range or a zero in the optional `mask` marks a miss.

With [`GPUSplatSimulateLiDAR`](./splat-analysis.md#gpusplatsimulatelidar), trace the expanded
directions in pulse-major order with noise disabled. Reuse its first-return `ranges` and
`validity` as `ranges` and `mask`, and pass `status.candidateOverflow` as upstream evidence.
Supply the nominal pulse directions, incidence cosines, normalized reflectances and off-axis angles
alongside those views. The stage uses one hit per sub-ray. A single center ray supports range error,
intensity and dropout for its hit. Mixed edges require clean samples on both sides of the edge.

Use `getGPULidarNoiseParameterValues` to pack a `GPUParameterBuffer<'uint32'>` of length
`GPU_LIDAR_NOISE_PARAMETER_LENGTH`. Replay the graph with a new seed, scanner origin or
calibration by rewriting that buffer. The caller owns the parameters, input and output views.

The model selects rays inside `beamHalfAngleRadians` and groups ranges within `rangeResolution`
of the nearest hit in each group. A group at mean clean range `r` adds zero-mean Gaussian range
error with standard deviation `rangeSigmaIntercept + rangeSigmaSlope * r`. The measured range
has a positive floor at `GPU_LIDAR_NOISE_MINIMUM_RANGE`. The retention probability averages
`(1 - incidenceDropout * (1 - incidenceCosine)) * (1 - reflectanceDropout * (1 - reflectance))`
over the group's hits. Hits with zero cosine or reflectance contribute zero retention. A zero
intensity scale suppresses all returns. Intensity sums
`intensityScale * reflectance * incidenceCosine / range²` over each group's clean hits and
divides by the total number of in-aperture sub-rays, including misses. Default settings select
the center ray, zero range error, zero additional stochastic dropout and unit intensity scale.

Output points lie at the noisy range along the nominal pulse axis from the scanner origin.
They are ordered by input pulse row and then by one-based `returnNumbers` in clean-range order.
`maximumReturns` retains the nearest surviving groups. Seeded draws use the pulse ID and clean
group ordinal, preserving a pulse's draws when rows are reordered.

Each output array has capacity `output.ids.length`. Only rows in `[0, output.status.count)`
are live. Status fields are one-row `uint32` views.

| Status view | Meaning |
| --- | --- |
| `count` | Number of live returns written. |
| `requiredCount` | Modeled return count after the per-pulse cap, before final output truncation. |
| `overflow` | Final output capacity dropped one or more returns. |
| `candidateOverflow` | The clean pass reported nonzero `overflow` or `candidateOverflow`. |
| `inputIncomplete` | Optional. The clean pass reported nonzero `unresolvedCount` or zero `complete`. |
| `complete` | One when the modeled result fits and the supplied upstream evidence reports no loss. |
| `approximation` | One for the discrete beam footprint and simplified sensor response. |

The four fields listed as upstream evidence are the supported `inputStatus` ports. Packed
views and scratch must fit device storage limits. Limits include 32 sub-rays and 8 returns per
pulse, 1,048,576 pulses, 11,184,810 total sub-ray samples and 8,388,608 output rows. The maximum
returns per pulse is also bounded by the sub-ray count.

#### Datasheet-anchored example in metres

The Ouster OS1 Rev D (firmware 2.2.x) gives one-standard-deviation range precision of 1 cm at
1–20 m and 2 cm at 20–50 m for a 10% Lambertian target in 1,024 samples at 10 Hz mode. Its beam
divergence is 0.18° full width at half maximum. [Ouster OS1 Rev D datasheet](https://data.ouster.io/downloads/datasheets/datasheet-revd-v2p2-os1.pdf)

Using representative ranges of 10 m and 35 m, the line through those two precision values gives
`rangeSigmaIntercept = 0.006` m and `rangeSigmaSlope = 0.0004` m/m. A hard aperture of radius
0.09° (0.0015708 rad) approximates the half-maximum width. The WebGPU fixture uses 8,192
analytic sphere intersections per cohort and compares residual statistics and survival with
the CPU oracle. It uses one center ray and assumed `incidenceDropout = 0.6` and
`reflectanceDropout = 0.25` to exercise the simplified response.

Computation lens coverage is pending.

{/* parameters: GPULidarNoiseModel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPULidarNoiseModel` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPULidarNoiseModel`.

- Packer: `getGPULidarNoiseParameterValues(settings?)`, writes `GPU_LIDAR_NOISE_PARAMETER_LENGTH` (11) `uint32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPULidarNoiseParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Full uint32 seed. Defaults to zero. |
| `beamHalfAngleRadians` (optional) | `number` | Angular radius in radians of the included clean sub-rays. Defaults to zero. |
| `rangeResolution` (optional) | `number` | Maximum distance from the nearest sample in a group to join that group. Defaults to zero. |
| `rangeSigmaIntercept` (optional) | `number` | Constant term of range sigma in local length units. Defaults to zero. |
| `rangeSigmaSlope` (optional) | `number` | Proportional term of range sigma in length units per length unit. Defaults to zero. |
| `intensityScale` (optional) | `number` | Multiplier of reflectance times incidence cosine over range squared. Zero suppresses returns. Defaults to one. |
| `incidenceDropout` (optional) | `number` | Dropout strength at grazing incidence, in [0, 1]. Defaults to zero. |
| `reflectanceDropout` (optional) | `number` | Dropout strength at zero reflectance, in [0, 1]. Defaults to zero. |
| `scannerOrigin` (optional) | `readonly [number, number, number]` | Common scanner origin for all pulses. Defaults to [0, 0, 0]. |

{/* /parameters */}

## 3D neighborhoods, normals and shape

`GPUPointCloudNeighborhoods` accepts packed Cartesian `float32x3` positions. Distances use all
three axes. `radius` is inclusive; each row excludes itself, while separate duplicate rows count.
`capacity` is an optional allocation stride of 1–64
(`GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY = 64`). With `Q = queryRows.length` when supplied,
otherwise `positions.length`, allocate `indices: uint32[Q * capacity]`,
`squaredDistances: float32[Q * capacity]`, and `counts: uint32[Q]`.

All three contributors infer omitted capacity from **nonempty logical shapes**, independent of
whether the count values themselves are zero:

| Contributor | Inferred capacity | Required matching row domain |
| --- | --- | --- |
| `GPUPointCloudNeighborhoods` | `output.indices.length / Q` | Distances have exactly the same slot count; counts and optional status have `Q` rows. |
| `GPUPointCloudFeatures` | `indices.length / counts.length` | Each result/status has `counts.length` queries; covariance has six floats per query. Chunk boundaries and per-chunk slot strides agree. |
| `GPUPointCloudStatisticalFilter` | `squaredDistances.length / counts.length` | Mean distances, validity and optional neighborhood status have `counts.length` query rows. |

The quotient must be an integer in 1–64, and every related view must have its exact required
logical length. For example, three query rows and six slots infer capacity 2; seven slots reject.
For zero query rows, supply an explicit capacity (for example `capacity: 1` with zero-length row
views); there is no stride to infer from `0 / 0`. Explicit capacity is checked against the same
shapes and limit. Neighborhood status and feature status stay query aligned even when candidate
positions include extra halo rows.

Neighbors sort by squared distance, breaking exact norm ties by original row ID. Squared distances
have squared Cartesian coordinate units. Missing slots have ID `0xffffffff` and exact maximum
finite float32 squared-distance word **`0x7f7fffff`**; this placeholder is not usable support.
Read only the first `min(counts[query], capacity)` retained slots, checking the sentinel ID rather
than interpreting a maximum-finite word alone as a neighbor. `counts` contains the **full radius
support**, so `counts > capacity` explicitly identifies truncation. A finite radius covering the
cloud gives bounded k-nearest neighbors. Nonfinite points do not participate. This fixed-stride representation is not CSR.

`strategy: 'serial'` is the default. For dense candidate sets, `strategy: 'cooperative'` assigns
one workgroup to each query, scans candidates across its lanes and merges local nearest-neighbor
lists. Both strategies preserve full support counts, distance/ID ordering, radius boundaries and
status bits, with or without a grid. Cooperative selection uses at most 8,704 bytes of workgroup
storage and adds no global partial-list buffer. It can cost more on sparse queries; compare the
complete grid-and-query workflow before choosing it. Strategy selection is explicit.

`GPUPointCloudFeatures` consumes neighborhood `indices` and `counts`, resident `positions`, and
optional query-aligned `neighborhoodStatus`; it does not require squared distances.
Allocate `normals`, `eigenvalues`, and `shapes` as `float32x3[Q]`, and `status` as `uint32[Q]`.
Optional `covariance: float32[Q * 6]` exposes population moments in xx, xy, xz, yy, yz, zz order.
It centers coordinates relative to each query before accumulating population covariance, then
uses the shared symmetric eigensolver with at most eight cyclic sweeps (24 pair rotations) and
relative tolerance 1e-6. The solver returns ascending eigenpairs internally; this contributor keeps
its descending output order and the existing degeneracy thresholds. Eigenvalues are descending. Shape components are
`(largest-middle)/largest`, `(middle-smallest)/largest`, and `smallest/largest`.
Normals are unit vectors toward the supplied `viewpoint`; without one, z is nonnegative, then y,
then x at exact ties. This is a local orientation convention, not globally consistent orientation.

Feature status is a bitmask: 1 means fewer than three retained neighbors or insufficient spread
in the second principal direction (middle eigenvalue at most 1e-6 of the largest, or largest at
most 1e-30). A planar support with a zero smallest eigenvalue remains usable when its second
principal direction has sufficient spread. Bit 2 means radius support exceeded capacity or
supplied producer truncation; bit 4 means the eigensolver exhausted its bound; bit 8 means
supplied neighborhood status reports invalid or unsupported spatial support. Degenerate
neighborhoods produce a zero normal and zero shape. Use `decodeGPUPointCloudFeaturesStatus`
to distinguish reported support loss from fit failure.

```ts
import {
  decodeGPUPointCloudNeighborhoodsStatus,
  decodeGPUPointCloudFeaturesStatus,
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED,
  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED,
  GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT,
  GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE
} from '@luma-contributors/analysis/pointcloud-analysis';

const neighborhood = decodeGPUPointCloudNeighborhoodsStatus(Uint32Array.of(
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED
));
// incompleteSupport true, invalidInput false, truncated false, complete false
const solveFailure = decodeGPUPointCloudFeaturesStatus(Uint32Array.of(
  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED
));
// notConverged true, converged false, supportComplete true, featureComplete false
const supportLoss = decodeGPUPointCloudFeaturesStatus(Uint32Array.of(
  GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT
));
// notConverged false, converged true, supportComplete false, featureComplete false
const degenerate = decodeGPUPointCloudFeaturesStatus(Uint32Array.of(
  GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE
));
// notConverged false, converged false, supportComplete true, featureComplete false
```

`supportComplete` means no reported truncation or invalid/unsupported support; it does not
certify a usable fit or detect unreported loss. `featureComplete` additionally requires a
nondegenerate, converged feature. Spatial certification requires a known-complete point population
or valid `supportBounds` with neighborhood status propagated into features. Without `supportBounds`,
a producer can report word zero despite a missing halo neighbor: both `supportComplete` and
`featureComplete` can then be true. Wiring status alone does not establish population completeness.

`notConverged` is
only the observed solve-failure bit; a degenerate row does not certify convergence even if that
bit is clear. Neighborhood decoder `complete` checks all three neighborhood flags.

Both decoders read one word in the neighborhood-query row domain, not the source-position row
domain when `queryRows` is reordered or partial. For query row `r` in a typed readback, pass
`words.subarray(r, r + 1)`; chunked features use the corresponding chunk and local query row.
`Uint8Array` and `ArrayBuffer` reads are accepted with whole four-byte words, preserving a byte
subview's offset and length. Missing or partial words are rejected. Neither decoder combines
words from different producers.

Without a `grid` the search costs O(Q × positions.length × capacity) and uses O(Q × capacity)
output storage; the constructor refuses queries × positions above `GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK` (2^27) and
asks for a `grid`. The optional
`grid: {origin: [x,y,z], cellSize, dimensions: [width,height,depth]}` adds a GPU sorted 3D grid.
The grid bounds are half-open: points outside them do not participate. Grid key sorting, cell offset
construction, candidate search and features stay in the graph and rebuild on each encoding.
The exact distance test and deterministic nearest-ID order are identical to the reference path.
A conservative extra cell around the query protects inclusive boundaries from float32 bin rounding.
Optional neighborhood `status: uint32[Q]` reports bit 1 for invalid/outside-grid queries, bit 2
for truncation and bit 4 for uncertified support when `supportBounds` is supplied. Choose grid
bounds that cover the source and any required tile halos.

Indexed work is the GPU sort plus O(cells × log(points)) offset construction and the visited
candidate pairs × capacity; dense/skewed cells can still approach quadratic work. Scratch is
O(points + cells). The octree does not participate in this grid. The opt-in scaled benchmark
measures the complete indexed-neighborhood-plus-features graph rather than the eigensolve alone.

## Statistical filtering and voxel averaging

`GPUPointCloudStatisticalFilter` consumes neighborhood `squaredDistances` and `counts`, with
optional `capacity` inferred from their exact nonempty query-aligned shapes as above.
It writes the mean distance to retained neighbors (`-1` without support), and a
`uint32` mask, both in neighborhood-query order. Its threshold is the population mean of supported rows' mean distances plus
`standardDeviations` (default 2) times their population standard deviation. Zero-support rows are
rejected. Radius truncation remains observable through the input counts. The implementation is
O(Q × capacity) for neighbor means. With `neighborhoodStatus`, only supported, valid queries
contribute to the population moments; any invalid/unsupported query suppresses the entire mask
and sets optional `thresholdComplete` to 0. With no evidence, complete support is assumed.
Truncation alone retains nearest-K semantics. A masked minimum reduction supplies a supported
reference distance; centered row and population moments preserve constant distances exactly,
including at `standardDeviations: 0`. Valid count, centered mean and variance use three published
`GPUReduction` sums, scaling terms by the valid count before summing. It performs no compaction
or attribute rewriting.
A point exactly at the threshold can classify differently across devices, because the sums are
tree-ordered and the reduction strategy depends on the device.

If neighborhoods use `queryRows`, scatter the filter's query mask before passing it as SMRF's
source-row `mask`. For source X coordinates `[0,1,10]`, `queryRows = [2,0,1]`, radius 20,
capacity 1 and `standardDeviations: 0`, nearest distances in query order are `[9,1,1]`.
Their mean is 11/3, so query validity `[0,1,1]` must become source validity `[1,1,0]`:

```ts
import {GPUTransferMask} from '@luma-contributors/analysis/computation-record';
import {GPUPointCloudSMRF} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUPointCloudSMRFProps} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const queryRows: GraphDataView<'uint32'>; // [2,0,1], indices into smrfProps.positions
declare const queryValidity: GraphDataView<'uint32'>; // filter output.validity: [0,1,1]
declare const sourceValidity: GraphDataView<'uint32'>; // separate three-row output buffer
declare const smrfProps: GPUPointCloudSMRFProps; // original positions, classes, grid and outputs

graph.add(new GPUTransferMask({
  id: 'query-inliers-to-source', source: queryValidity,
  relation: {layout: 'index', targets: queryRows}, target: sourceValidity, mode: 'any'
}));
// Clear the legacy spelling when replacing a mask supplied by existing caller props.
graph.add(new GPUPointCloudSMRF({...smrfProps, mask: sourceValidity}));
```

The transfer clears the target before scattering. Unqueried source rows remain zero and are
excluded by SMRF, retaining their original classifications. All views must belong to this graph.

The published `GPUPointCloudVoxelDownsample` (`@luma.gl/graph/gpu-pointcloud`, 10.0.0-alpha.10)
takes `positions`, `origin`, `voxelSize` and `gridSize` and writes `representatives` (the smallest
source row ID per voxel), `counts` and `output` (the representative's position). It has no
`centroids` and no `attribute` option: an earlier version of this page described both, and they
are not in the published release. Gather sampled attributes using the representative IDs.

`GPUPointCloudVoxelCentroids` provides the coordinate means, counts and representative source
rows consumed by `GPUPointCloudVoxelMerge`. When using the published downsampler, compute
coordinate means separately. Its `output` contains selected source positions. Using those
positions as `centroids` gives a count-weighted mean of representatives. Optional attribute
means and counts are supplied separately. Applications must supply complete neighborhood halos
for tiled filtering. Per-tile statistical thresholds differ from a global-cloud threshold.

The website voxel-merge example and lidar support showcase compute each tile's arithmetic means
with `computePointCloudVoxelMeans(ownedPositions, voxelSize, gridSize, origin)` from the public
point-cloud entry point. This helper accepts CPU-owned float32 XYZ rows and returns dense float32
voxel means in the same coordinate frame; empty voxels contain zero. The helper rejects trailing
partial XYZ rows and voxel sizes that are not positive and finite after float32 rounding
(including zero, underflow and overflow). The helper also requires three positive safe-integer
grid dimensions, a safe-integer total cell
count below 4,294,967,295, and three origin coordinates finite after float32 rounding, matching
`GPUPointCloudVoxelDownsample`. Invalid grids and origins are rejected before allocation.
Upload those means separately from the downsampler's selected positions. The merge
consumes GPU counts and representative rows. Feature and change displays retain their status,
suppress unusable measurements, and explicitly label truncated or insufficient support.

Height displays accept status 0 only: unsupported terrain (status 2) is shown as unavailable,
distinct from a supported height of zero. ICP displays show aligned geometry only for status 0
(converged); an exhausted budget or failed fit is labelled and the alignment is hidden. Ground
and SMRF displays exclude every nonzero-status classification from ground counts and colored
point geometry, and report the number of incomplete or unsupported points. The SMRF raster is
explicitly provisional, including its inpainted terrain.

## Terrain surfaces and height above ground

`GPUPointCloudSurfaces` uses a caller-supplied planar grid (`origin: [x, y]`, `cellSize`, `width`,
`height`) and one `uint32` classification per point. Cells are row-major with x varying fastest.
The default membership computes the quotient in float32 and uses its half-open cell bounds.
Set `grid.cellMembership: 'exact'` to compare against the world-space faces of the stored float32
grid. Use the same grid membership and row direction for all point-cloud stages sharing the
raster. Height interpolation weights still use float32. Each cell produces four results.

- `terrain`: minimum elevation among finite `groundClass` points (default LAS class 2).
- `surface`: maximum elevation among all finite points.
- `canopy` is surface minus terrain where both exist and the result fits float32. Canopy overflow
  writes zero and leaves the terrain and surface values intact.
- `coverage` uses mask `1` for any point, mask `2` for classified ground, and mask `4` for canopy
  overflow.

Points with an infinite or NaN coordinate are excluded. Every finite float32 elevation is eligible.
Outputs are zero where unsupported, so always consume coverage. After sorting, a parallel
reduction accumulates extrema per cell and publishes one result per cell.

For a raster/terrain handoff, convert both validity and geometry. Surface validity requires
`(coverage & 1) != 0`. Terrain validity requires `(coverage & 2) != 0`. Canopy validity also
requires `(coverage & 4) == 0`. For terrain coverage `[1, 3, 7]`, the ground validity is
`[0, 1, 1]`. Keep a ground elevation of zero valid by passing a separate ground-validity buffer
to `makeGPURasterBand`.

Point-cloud `origin` is the minimum XY corner. Raster affine origin is the corner of row zero.
A southward 2×2 point-cloud grid with origin `[100,200]` and cell size 10 needs raster origin
`[100,220]`, hence affine `[10,0,100,0,-10,220]`. Passing the point-cloud origin unchanged
would move the raster 20 units south. Northward rows keep origin `[100,200]` and positive row step.
For the [classified DTM and splat DSM recipe](./splat-analysis.md#ground-model-composition), use
southward point-cloud rows and the same raster affine. When binning points on exact Y edges, the
southward point-cloud grid assigns y=210 to row 0 and excludes y=220 at the far edge. The north-up
splat grid assigns y=210 to row 1 and includes y=220 in row 0. Cell centres align.

When using classified-ground Surfaces terrain to seed Ground, first derive a separate nonzero
seed mask from `(coverage & GPU_POINT_CLOUD_COVERAGE_GROUND) != 0`; occupancy bit 1 alone is
insufficient. The lidar-ground showcase uses this mask and suppresses class-2 classifications
with any nonzero Ground status before the second Surfaces pass. Thus absent seeds and incomplete
morphology support cannot become recovered terrain. A filter deliberately initialized from all
returns can instead prepare an unclassified minimum surface with every point eligible.

The showcase uses a radius-one window on its sparse class-2 seed grid so that some recovered
terrain remains fully supported. Its ground colors and legend distinguish supported acceptance,
supported rejection, provisional incomplete windows, and unsupported/invalid rows. In particular,
`groundMask = 1` with status 2 is provisional, never accepted ground for the height pipeline.
Surfaces, Ground and Height capture nested grid settings (including a copy of the origin) at construction;
Ground also copies the radii and Height captures interpolation settings. Mutating caller settings
later does not change the declared passes or sampling frame. Buffer contents and explicit runtime
parameter buffers remain the per-frame inputs.

```ts
import {GPUPointCloudSurfaces, GPUPointCloudHeight, GPU_POINT_CLOUD_COVERAGE_GROUND}
  from '@luma-contributors/analysis/pointcloud-analysis';
import type {PointCloudRasterGrid} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

// Fragment inputs: caller-owned views, with raster outputs sized width * height.
declare const graph: GPUCommandGraph;
declare const grid: PointCloudRasterGrid;
declare const positions: GraphDataView<'float32x3'>;
declare const classifications: GraphDataView<'uint32'>;
declare const terrain: GraphDataView<'float32'>;
declare const surface: GraphDataView<'float32'>;
declare const canopy: GraphDataView<'float32'>;
declare const coverage: GraphDataView<'uint32'>;
declare const heights: GraphDataView<'float32'>;
declare const heightStatus: GraphDataView<'uint32'>;

graph.add(new GPUPointCloudSurfaces({
  positions, classifications, grid,
  output: {terrain, surface, canopy, coverage}
}));
graph.add(new GPUPointCloudHeight({
  positions, grid, terrain, coverage,
  coverageBit: GPU_POINT_CLOUD_COVERAGE_GROUND,
  output: {heights, status: heightStatus}
}));
```

`GPUPointCloudHeight` samples the containing terrain cell and subtracts its elevation from each
point's z. Pass the same caller-owned `coverage` view as Surfaces' `output.coverage` and Height's
`coverage` input, with `coverageBit: 2` to require classified-ground support; otherwise any
nonzero bit is accepted. Heights remain signed. Status is 0 for a supported sample, 1 for an invalid
or outside point, 2 for unsupported terrain, 3 for a nonfinite interpolated elevation or height
difference, and 4 for a detected precision limit during extreme interpolation. The displayed
lidar pipeline uses ground-only `groundSeedCoverage` for classification
and `coverageBit: 2` for height sampling, matching the live scene: coverage word 1 alone cannot
establish ground support. Every invalid result is zero and must be masked by status. The default is **cell-constant raster sampling**; optional bilinear and bounded IDW sampling are described below. Direct nearest-ground and Delaunay interpolation are not provided. Inputs and
outputs retain the caller's units and vertical datum; no datum transform is performed.

## Progressive morphological ground classification

`GPUPointCloudGround` consumes an **unclassified cell-minimum surface**, its nonzero coverage,
original point positions and original classifications. Use `GPUPointCloudSurfaces` with an
all-equal classification input and that value as `groundClass` to prepare such a minimum surface.
`radii` is a strictly increasing array of 1–32 cell radii. Each stage opens the original minimum
surface using square erosion then dilation, and rejects points whose elevation above the opening
exceeds `min(maximumThreshold, initialThreshold + slope * cellSize * radiusIncrement)`, where
`radiusIncrement` is `radii[k] - radii[k - 1]` and the first stage uses `radii[0]`.
A point rejected at an earlier stage stays rejected. Negative residuals remain ground candidates.

This threshold is a convention of this class, not equation 7 of Zhang et al. (2003). Zhang uses
`initialThreshold` alone while the window is at most 3 cells wide, and
`initialThreshold + slope * (w[k] - w[k - 1]) * cellSize` afterwards, with the full window width
`w = 2 * radius + 1`. So the first stage here already adds `slope * cellSize * radii[0]`, and at
later stages the same `slope` is half as permissive, because a radius increment is half a
window-width increment: pass twice the slope to match Zhang's later stages. With `radii: [1, 2]`,
`cellSize: 1`, `slope: 0.1` and `initialThreshold: 0.2` the thresholds here are 0.3 and 0.3;
Zhang's are 0.2 and 0.4. No PCL or PDAL `filters.pmf` fixture pins this class.

The output `groundMask` identifies survivors. `outputClassifications` sets survivors to LAS ground
class 2, changes rejected former ground points to unclassified class 1, and retains other rejected
classes. The original classification input is never changed. Status bit 1 means outside/unsupported;
bit 2 means incomplete morphological support, including holes or grid edges. Incomplete windows
still use available samples; treat the flag according to the application's edge policy. The
algorithm is a documented progressive square-window morphological filter, **not PDAL SMRF parity**.
SMRF slope/scalar/cut semantics, hole filling, automatic cell sizing, and authoritative ground truth
are outside this implementation. Work is O(cells × sum(windowArea) + points × stages).

## Simple morphological filtering (SMRF)

`GPUPointCloudSMRF` separately implements the SMRF stages described by
[PDAL 2.8.4 SMRFilter](https://github.com/PDAL/PDAL/blob/2.8.4/filters/SMRFilter.cpp), using
[PDAL's diamond morphology and finite differences](https://github.com/PDAL/PDAL/blob/2.8.4/pdal/private/MathUtils.hpp).
It accepts `positions`, original `classifications`, optional source-row `mask`, and a caller-owned
grid. See the query-to-source scatter example for constructing the mask.
For the PDAL grid alignment, use the selected cloud's minimum XY as origin, `cellSize` as PDAL's
`cell`, and `floor(extent / cellSize) + 1` dimensions. Dimensions must be at least 2 × 2.

The parameters preserve SMRF meanings: `slope` defaults to 0.15; `scalar` to 1.25; `threshold` to
0.5; `window` to 18 times `cellSize`; and `cut` to zero. `window` is a physical radius, converted
with `ceil(window / cellSize)`, bounded to 64 cells. Nonzero `cut` is physical net spacing, rounded
up to at most 32 cells. Unlike the square-window PMF above, this operation:

1. Rasterizes selected points to cell minima and fills empty cells from eight nearest valid cells.
2. Detects low outlier cells by opening the inverted surface with a one-cell diamond and a 5 × cell
   elevation threshold.
3. Optionally cuts a grid net using a diamond opening of radius twice the net spacing.
4. Erodes progressively by one cell and dilates to each radius. It flags differences from the
   **previous opening** above `slope * cellSize * radius`.
5. Removes object, low-outlier and net cells, then fills the provisional DEM from eight nearest
   remaining cells.
6. Computes central interior and one-sided edge gradients, and accepts absolute point-to-DEM
   residuals up to `threshold + scalar * gradientMagnitude`.

Allocate `groundSurface: float32[width * height]`, `groundMask: uint32[N]`,
`outputClassifications: uint32[N]`, and `status: uint32[N]`. `groundClass` defaults to 2 and
`otherClass` to 1. `onlyGround: true` preserves rejected original classes. Original input classes
are always retained separately. Rows with zero in the resolved `mask` preserve their original class and never
contribute to the terrain; construct this mask explicitly for return-number, class-bit and ignored
range policies. No LAS return inference or implicit point deletion occurs.

Status is 0 for supported interior samples, 1 for invalid/outside points, 2 when no terrain anchors
survive, 4 for excluded rows, and 8 for inpainted/edge-supported results. Code 8 still has a valid
classification under clipped-window semantics; it exposes the support limitation. Unsupported
results retain original classifications and have zero ground masks and zero terrain. This is a
classification estimate, not a claim of universal ground truth.

Eight-neighbor fill ties use column-major source-cell order deterministically. PDAL's KD-tree tie
ordering is not a portable public contract; equally distant cutoff ties may select different
anchors. The independent SciPy oracle covers holes, low outliers, slope scaling, scalar zero and
net cutting. Its checked-in generator optionally invokes the actual PDAL CLI for differential
classifications. Arithmetic is float32, so threshold-boundary decisions can differ from PDAL's
double-precision implementation. Inpainting expands square rings and stops only after visiting every
cell capable of beating or tying the eighth distance. It is exact and remains quadratic for large
unsupported regions. Completely anchorless grids are detected once and bypass searching.
Diamond morphology uses `GPURasterErosion` and `GPURasterDilation` (`@luma.gl/graph/gpu-raster`)
with the `'cross'` structuring element, a `'nodata'` border and the `'ignore'` policy, so cells
outside the grid do not take part. Each pass covers a radius of one cell. Repeating that pass
forms the larger clipped diamond exactly. A headless spec compares the windows with a full
diamond scan for radii 1 to 37. Cell minima use a sorted index. Provide full halos for tiled use
to reproduce the untiled classification.

## Bounded rigid registration

`GPUPointCloudICP` estimates a source-to-target rigid transform and defaults to point-to-point ICP.
See [Generalized ICP](#generalized-icp) for covariance-weighted alignment.
In point-to-point mode, a caller
may supply a column-major rigid `initialTransform`; identity is the default. Every iteration finds
exact nearest targets within inclusive `maximumDistance`, accumulates centered correspondences,
and solves Horn's quaternion system using the shared symmetric eigensolver with at most eight
cyclic sweeps (48 pair rotations) and relative tolerance 1e-6. The largest ascending eigenpair
supplies the quaternion; the existing eigenvalue-gap degeneracy check and status codes remain. Optional `robust: {method: 'huber' | 'tukey', scale}` applies distance-based iteratively reweighted least squares. Tukey rejects residuals at or above its scale; Huber downweights them. Reflection and scale are not estimated.

Allocate `transform: float32[16]`, `history: float32x3[maximumIterations]`, `inlierMask: uint32[sourceCount]`,
and `status: uint32[1]`. Set the construction budget with `maximumIterations` (1–100 inclusive,
default 20). History must have exactly that many rows. The Kepler `pointcloud-icp` host binding
defaults to 10 and accepts 1–30, using the same resolved budget for execution and history.
Iterations are emitted as graph passes;
there is no intermediate host readback. The GPU freezes updates after convergence or failure.
History records pre-update support, RMSE, and translation step length. Final inlier flags are
recomputed using the returned transform. A zero-support RMSE of zero is **not** success: inspect
status (0 converged, 1 budget exhausted, 2 insufficient matches, 3 underdetermined rotation,
4 eigensolve exhaustion). Convergence requires both translation and rotation-column change below
their respective tolerances (default `1e-5`). Frozen history entries repeat the current residual
with zero step.

Without `targetGrid`, correspondence work is O(iterations × sourceCount × targetCount). Supply
`targetGrid.origin` and `targetGrid.dimensions` as populated three-entry XYZ tuples. The target is
indexed once per encoding and every iteration searches intersecting cells. Target rows outside the
half-open grid are excluded, so supply a grid covering the full intended target. Both routes refine
distances near the inclusive cutoff and when squared distances are close. When coordinate or
displacement exponents span at least 24 steps or include a subnormal, the refinement compares
integer squared norms to preserve small displacements. Ties after refinement retain the lowest
target row ID.
Stable weighted moments are computed in 256-row blocks and merged before the small transform
solve. Independent scans can be represented by independent operations. Poor initialization,
partial overlap, repeated structures or high outlier rates can lead to local minima. Use the
optional [trimmed objective and coarse initializer](#trimmed-icp-and-coarse-initialization) for
fixed source overlap or a bounded pose search.

### Local origin and work limits

Positions are float32. At projected magnitudes near 1e6 m the float32 spacing is about 0.06 m, which
destroys millimetre registration. Recenter on the CPU with a shared float64 origin: call
`getPointCloudLocalOrigin(positions)`, upload `makePointCloudLocalPositions(positions, origin)` for the source,
target, cores and any `targetGrid`, and pass the same `origin` to `GPUPointCloudICP`. The GPU runs in the
local frame; `initialTransform` stays absolute and is converted for you. The published `transform` is in the
local frame. Convert a readback with `icp.getAbsoluteTransform(transform)`, which uses the origin
captured at construction. `getPointCloudAbsoluteTransform` and `getPointCloudLocalTransform` also
convert between frames given an explicit origin. Every cloud in a registration or comparison must
use the same origin. `GPUPointCloudChange` consumes local-frame clouds and an ICP transform in
that frame.

The origin bounds use only points whose three coordinates are finite. For an audit count, call
`getPointCloudLocalOriginSummary(positions)` to obtain `{origin, skippedPointCount}`; a point with
any non-finite coordinate counts once and contributes none of its axes to the bounds. Empty or
all-invalid clouds return `[0, 0, 0]`. Both origin helpers and `makePointCloudLocalPositions` reject
a trailing partial XYZ triple. Recentering preserves invalid rows and row order; only originally
invalid points remain invalid when finite local coordinates fit float32.

Without `targetGrid`, `GPUPointCloudICP` refuses `sourceCount * targetCount` above
`GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK` (2^27, about 11,585 by 11,585) and asks for `targetGrid`.
`GPUPointCloudChange` does the same for `coreCount * (referenceCount + comparisonCount)` and asks for
`grid`; `GPUPointCloudNeighborhoods` does the same for `queryCount * positionCount`. With a grid there
is no cap on the pair count, because the work follows the points near each query. With
`samplingCovariance` each cloud is also limited to 32768 points because the in-cylinder correlation
sum is quadratic. Subsample or tile larger inputs.

How the limit was chosen: the largest unindexed run in the tests and the website is 5,000 by 5,000
points (25 million pairs, the feature-extraction page), and the largest kernel-audit case is 4,096
squared (16.8 million). 2^27 is about five to eight times those, so no existing run changes.

## Surface change and confidence

`GPUPointCloudChange` requires explicit alignment. With `alignment: 'already-aligned'`, the caller
certifies that reference, comparison, core points and normals share a coordinate frame. Alternatively
`alignment: {transform}` applies a resident column-major comparison-to-reference rigid transform
in a GPU graph pass. An ICP operation with comparison as source and reference as target can supply
this view directly; the caller must inspect/accept its convergence status. No alignment is guessed. Each core
uses its normalized oriented normal and a cylinder with inclusive `radius` and `halfDepth`.
All finite points in the cylinder contribute, without truncation. `radius` and `halfDepth` use
the input Cartesian coordinate units. `halfDepth` must be positive and finite after float32
rounding; a positive double such as `1e-100` rounds to zero and is rejected.

`counts: uint32[coreCount * 2]` contains paired reference/comparison sample support. `changes` and
`roughness` are `float32x3[coreCount]`. Changes contain signed comparison-minus-reference mean
normal distance and its lower/upper confidence bounds (95% by default). Roughness contains the two
sample standard deviations and the detection limit. For the default independent-sample, linear
uncertainty model without registration covariance, the detection limit is:

`confidenceMultiplier * (sqrt(referenceVariance/referenceCount + comparisonVariance/comparisonCount) + registrationError)`.

`confidenceMultiplier` defaults to 1.96 for a two-sided 95% Gaussian interval; a different supplied
multiplier changes the confidence bounds. It is dimensionless and must remain positive and
finite after float32 rounding in both the constructor and host packer (`1e-100` is rejected as
rounded zero). With displacement +2, zero sampling variance and
`registrationError: 1`, multiplier 1 gives bounds `[1,3]`, while the default 1.96 gives `[0.04,3.96]`.

Registration uncertainty is nonnegative, defaults to zero, and has coordinate units. Reversing
normal orientation reverses the signed change. `minimumSupport` defaults to 3 and must be at least
2. Use `decodeGPUPointCloudChangeStatus` for the independent base outcome and `gridIncomplete`
flag, and `decodeGPUPointCloudChangeRow` for displacement, interval, roughness, detection limit and
paired counts; the contributor reference above shows typed and offset-aware byte readbacks.
Base code 0 is valid, 1 is an invalid core/normal, 2 is insufficient support, and 3 is nonfinite
accumulated uncertainty or confidence endpoints. The independent incomplete-grid flag can accompany
a published valid measurement (raw word 256); it does not change the base outcome. Invalid result
values stay zero and must be masked; support counts remain available. This M3C2-style estimator uses caller-selected
projection scales and independent-sample Gaussian intervals by default. Compose `GPUPointCloudNormalScale` below for automatic normal-scale selection. Optional known spatial covariance is described below. Work is O(coreCount × totalCloudPoints) without `grid` and O(coreCount × points in the cells the cylinder touches) with it.



## Numerical evidence and current limits

The numerical browser suite checks translated tilted planes against NumPy 2.2.6 `eigh` fixtures,
rigid registration against independent NumPy SVD Kabsch, analytic signed surface change/roughness,
3D-only neighbor separation, truncation and ties, collinear degeneracy, distinct samples/centroids,
statistical outliers, signed HAG, missing coverage, morphological edge support and no-match failure.
The fixture generator is checked in beside the tests. All kernels use baseline float32 arithmetic:
choose a local coordinate origin and scale that avoids distance/covariance overflow. No CPU fallback,
implicit concatenation, or hidden data-dependent readback is used. The opt-in benchmark records full indexed-pipeline timing phases, storage limits and scratch memory.
PDAL differential fixture coverage is recorded explicitly by the SMRF generator; these contracts do not establish PDAL
algorithm equivalence or global streaming/partition equivalence.

### Measured indexed-neighborhood and feature scope

The October 23, 2026 native Apple WebGPU run completed the entire sorted 3D index rebuild,
nearest-eight radius query and feature graph at all four tested sizes. Radius was 1.5 on a unit
Cartesian lattice, with cell size 1. Each warm number below is the median of three full
encode/submit/queue-fence measurements; it includes host overhead and is not an isolated GPU timestamp.

| Points | Allocate/upload | Graph compile | Cold encode/execute | Warm resident median | Physical scratch | Input + output + scratch |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 1.7 ms | 1.6 ms | 153.7 ms | 5.1 ms | 20,068 bytes | 140,068 bytes |
| 10,000 | 1.4 ms | 0.9 ms | 151.8 ms | 3.2 ms | 202,916 bytes | 1,402,916 bytes |
| 100,000 | 7.0 ms | 1.1 ms | 151.9 ms | 3.2 ms | 2,018,448 bytes | 14,018,448 bytes |
| 1,000,000 | 65.3 ms | 1.1 ms | 167.9 ms | 19.1 ms | 20,031,424 bytes | 140,031,424 bytes |

Cold execution includes lazy pipeline creation. Two four-byte result reads cost 0.7–4.1 ms after
the resident samples. Graphs used 28 nodes for the two smaller sizes and 44 for the two larger sizes;
each measurement made four submissions. The million-point case used 108 MB of output and 12 MB of
input; its largest output binding was 32 MB. The native device advertised approximately 4 GiB
storage-binding/buffer limits, though these individual outputs fit the baseline 128 MiB binding limit.

**Which path these numbers measured.** The neighborhood run used the indexed path: the benchmark
passes `grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [side, side, side]}`
(`gpu-pointcloud-benchmark.spec.ts`). It did not measure the default path without a grid, which tests
every point for every query and is now refused above 2^27 pairs. The advanced table below used
`targetGrid` for ICP, and for SMRF a grid capped at 256 by 256 cells with `window: 4` (the default
window is 18 cells), so its cost follows the raster and the window, not the point count. No
one-million-point measurement of the unindexed path, of `GPUPointCloudChange` or of `grid`-indexed
change exists.

These numbers establish this lattice workload and device only. Dense coincident points, highly
uneven cells, larger capacities, wide radii, and other GPUs can behave differently. The scaled
canary checks known first-point support and numerical status; the separate numerical suites compare
full small-case outputs to independent NumPy/SciPy and all-pairs references. Raw timing samples,
device metadata, phase definitions and invocation are recorded in
`dev-docs/evidence/pointcloud-coverage-2026-10-23.json` in the repository.


## Owned rows, halos and explicit partition merges

`GPUPointCloudNeighborhoods.queryRows` selects owned query rows while `positions` contains both
owned and halo points. Output row order follows `queryRows`; neighbor IDs always index the supplied
local position view, so callers retain the local-to-global mapping. Invalid query IDs set status
bit 1. `supportBounds` certifies the extent whose point population is complete; bit 4 marks a
query whose radius exceeds any coordinate margin to that extent. On every axis, certification
requires both `query - minimum >= radius` and `maximum - query >= radius`; equality is supported.
These comparisons use the represented float32 coordinates and radius, with refined margin
subtraction near the boundary, on static and runtime parameter routes. Do not certify using
rounded `query ± radius` endpoints: at X=2^24, a lower bound equal to X and radius 0.5 can round
`X - radius` back to X, but its zero lower margin is still unsupported. Translation does not
create halo space.

Without `supportBounds`, bit 4 cannot diagnose missing halo support. Truncation remains bit 2;
full counts over supplied candidates cannot count omitted halo points. Status bits combine.
Supply halos at least as wide as the query radius, keep grid and certified support extents
consistent, and compare only owned outputs when stitching tiles. The operator cannot detect an
omitted point inside a falsely certified extent.

`GPUPointCloudFeatures` accepts a neighborhood row count independent of the number of candidate
positions, so owned-row neighborhoods compose directly. Covariance is centered on each
neighborhood; viewpoint orientation uses its centroid. Pass query-aligned producer status as
`neighborhoodStatus` to features and statistical filtering, as in the ownership example above.
Features translate invalid/unsupported producer flags to feature support bit 8; feature solve
bit 4 and neighborhood unsupported bit 4 are different layouts. Never OR the raw words.
Truncation (bit 2) remains distinct from uncertified spatial support. Filtering excludes
invalid/unsupported queries from its moments and suppresses every classification with
`thresholdComplete = 0` if any occur. Reading status only after filtering cannot repair a
threshold computed without that evidence. Omitting evidence assumes complete spatial support.

For chunked features, `indices`, `counts`, optional `neighborhoodStatus`, and every output must
have matching query correspondence and chunk boundaries, with `capacity` indices per query
and six covariance values per query when requested. Keep resident `positions` packed. The
filter accepts packed views: supply matching packed distances, counts and status, or run a
separate filter per packed part, accepting that each part then has its own threshold. Scatter
query rows to source rows only when a downstream consumer needs source alignment, such as
SMRF's `mask`; features and filtering consume query-aligned evidence directly.

The `attribute` of `GPUPointCloudVoxelMerge` accepts matching float32 scalar or x2/x3/x4 means for
the parts and the merged output. Its finite-support count is separate from the geometric
population. Count only vectors whose components are all finite. Construction checks the required
views and their formats for packed and chunked inputs. The merge is linear in voxels times parts.

`GPUPointCloudVoxelMerge` combines counts, centroids, minimum global representative IDs and
optional vector means from aligned per-grid reductions. Every part declares `sourceRowOffset`,
and the caller certifies `partitionPolicy: 'disjoint-owned-rows'`. Exclude halo replicas before
voxel reduction. Geometric and attribute means use their own population weights. For components
near the float32 limit, the merge keeps the result within the range of the finite part means.
Status bit 1 reports uint32 population overflow and bit 2 reports representative-ID overflow.
Reject flagged cells. Floating-point merge order can affect the last bits. Gather sampled
positions from the returned global representative IDs through the caller's global source mapping.

## Interpolated height sampling

`GPUPointCloudHeight.interpolation` defaults to the containing cell. `{method: 'bilinear'}` interpolates cell-centre samples and requires every positive-weight corner to be finite and covered; it does not extrapolate across the grid edge. `{method: 'idw', radius, power, minimumSupport}` samples supported cell centres inside an inclusive physical radius, with power default 2, minimumSupport default 1 and radius at most 64 cells. An exact supported centre is reproduced even when its other neighbors are missing. IDW fills a query's missing terrain support, not the input raster. Both modes preserve negative heights and return status 2 if their declared support is unavailable. Status 3 reports a nonfinite interpolated elevation or height difference and leaves the output zero, including overflow from finite input values. Their parameters are the interpolation provenance; all heights retain the input vertical datum. Datum conversion, direct Delaunay ground interpolation and automatic extrapolation are separate operations.

Status 4 writes zero height when scaled IDW over nonconstant terrain loses the previous total
during rescaling or loses either positive addend when combining weights. For scaled bilinear
interpolation, status 4 covers a residual less than one float32 endpoint ULP (`2^104`) from zero
when the support spans both signs and includes a nonzero elevation smaller than that ULP.

Bilinear and IDW accumulation switch to half-scale units when a contributing terrain elevation
exceeds half the finite float32 maximum in magnitude. A finite scaled interpolated elevation is
clamped to the scaled support range before restoring the original units. The final height
difference still uses float32 and can overflow with status 3. The
`GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT` checks can withhold a mathematically
representable height. Other extreme results remain subject to float32 rounding and cancellation.

## Point-to-plane registration

Set `metric: 'point-to-plane'` and supply target-row `targetNormals`. Nearest correspondence still uses Euclidean distance; the update minimizes weighted normal residuals through a six-parameter Gauss–Newton system. Normals are normalized, zero/nonfinite normals do not contribute, and the final mask includes normal validity. Six independent constraints and a full-rank system are required. The moments are taken about the centroid of the matched source points (256-row blocks, each about its own centre, moved to the common centroid before the solve), and the normal matrix is scaled to a unit diagonal before elimination, so the rank test does not depend on the coordinate unit or on how far the cloud lies from the origin: a room corner 500 m from the origin, a scene 10 km across and a scene in millimetres all solve. A pivot at or below 1e-5 of that scaled matrix is rank loss. Rank-deficient configurations, including an isolated flat plane, return status 3 rather than an arbitrary translation/rotation. The rotational increment uses Rodrigues' formula about the centroid and is composed back into the transform about the origin; the history's translation step is the change of that origin-frame translation, as in point-to-point mode. Float32 coordinates still limit the result to their own spacing, so use `origin` for large projected coordinates. History RMSE is the normal residual for this mode, versus Euclidean residual for point-to-point. Both remain local algorithms whose initialization matters.

## Declared uncertainty models

`registrationCovariance: [xx,xy,xz,yy,yz,zz]` supplies positive-semidefinite translation covariance in the aligned frame. Each core projects it along its oriented normal. Its projected variance is added to `registrationError²`. The default `uncertaintyCombination: 'linear'` retains the M3C2-style addition of sampling and registration standard errors. `'quadrature'` combines their independent variances. `confidenceMultiplier` defaults to 1.96 and explicitly sets the two-sided Gaussian quantile.

Optional `samplingCovariance: {referenceVariance, comparisonVariance, correlationLength}` uses a supplied Gaussian measurement-error model, `Cov(i,j) = variance × exp(-distance(i,j)² / (2 × correlationLength²))`. The mean variance is the exact within-cylinder double covariance sum divided by support squared. These supplied normal-direction variances are distinct from observed roughness; the GPU contributor does not estimate a covariance model from the sample. The explicit CPU helper `fitPointCloudSamplingCovariance` below fits detrended residuals. The two clouds are assumed independent. This mode costs O(cores × cloudPoints²), targets bounded supports, and is tested against independent SciPy distance-matrix integration. It is not a correction for an unknown correlation process.

Above 4,096 points of support in an epoch, both traversal orders reduce per-point correlations
in bounded blocks so unit contributions keep accumulating beyond the float32 exact integer range.
When the variance-times-correlation product risks overflow, the kernel divides by support squared
before multiplying by the supplied variance. Large finite variances are scaled before addition
and square root so a detection limit can remain finite even when the variance sum exceeds
float32 range.

## Actual external references and advanced scaling

The pinned generators now execute PDAL 2.8.4 directly. Four SMRF fixtures (holes, low outliers, slope sensitivity, scalar zero and net cutting) agree on every classification. Planar normals agree with PDAL `filters.normal`; that fixture uses PDAL's self-inclusive support and compares orientation only, not covariance eigenvalues across differing supports. Point-to-point ICP agrees with PDAL's composed source-to-target matrix, including its centroid adjustment. Outlier classifications agree on a separated-cluster fixture; PDAL uses sample standard deviation while this API explicitly uses population standard deviation, so exact threshold parity is not claimed. Raster HAG agrees with `hag_nn(count=1)` where queries share ground samples' cell-centre XY, including negative heights; this is not general nearest-ground interpolation parity. `pdal-pointcloud.json` and `smrf.json` retain the version and actual reference outputs. Independent NumPy/SciPy fixtures still check covariance, interpolation and uncertainty conventions.

The advanced native Apple WebGPU measurements rebuild their indexes every encoding. ICP ran with `targetGrid` and SMRF with a 256 by 256 grid and `window: 4` (see the note above); neither measures the default window or an unindexed search. Warm values are medians of three full encode/submit/queue-fence wall measurements, including host overhead. No individual binding exceeds 128 MiB.

| Workload | 10,000 points | 100,000 points | 1,000,000 points |
| --- | --- | --- | --- |
| SMRF, window4, small raised objects, maximum256×256 cells | 3.1ms | 4.6ms | 12.8ms |
| Indexed point-to-point ICP, four iterations, Huber weights | 4.7ms | 6.4ms | 27.6ms |
| Coincident cloud,64 owned exact queries, nearest4 plus full counts | 5.0ms | 43.9ms | 439.4ms |

The skew test deliberately exposes occupancy-dependent cost: it does not establish that querying every point in a million-point coincident cloud is practical. SMRF evidence covers the stated grid/window/object pattern, not every sparse-hole morphology. ICP evidence checks known rigid translation and status; the small numerical cases separately cover rotation, outliers, point-to-plane rank loss and invalid support. Raw records, native device limits, cold timings, readback timing, scratch memory and exact workload definitions are in `dev-docs/evidence/pointcloud-advanced-2026-10-23.json`.

The executed PDAL 2.8.4 and isolated 2.9.0/2.9.2 cores did not include `filters.m3c2`. The attempted 2.10.2 core required a newer GDAL ABI unavailable in the isolated reference environment. Temporary reference installations were removed after fixture generation to reclaim disk space; the pinned generators and outputs remain in the repository. M3C2 known correlated-noise fixtures use independent NumPy/SciPy references. A separate executed
GPU comparison now covers the actual upstream PDAL M3C2 golden fixture, without claiming a local
PDAL binary execution: tree `0e64af327cba0a4c54e501db0d61b62390b69a79`,
`M3C2FilterTest.cpp` / `verifyPoints`, two Autzen BMX LAS epochs (829 and 687 points), normal radius
1.390432, cylinder radius 2.890432 and half-depth 5.5. All 91 golden rows having at least two
samples in both epochs pass signed-distance error below 0.01 coordinate units and exact support
counts. The remaining 12 rows have no reported reference solution and are explicitly listed;
they do not establish GPU behavior outside its minimum sample-variance support contract.

The caller-supplied normals are independently prepared with NumPy 2.2.6 eigendecomposition of
reference neighbors at the upstream radius and oriented upward. Coordinates are recentered before
f32 upload. Core row zero runs separately with the first source point omitted, reproducing PDAL's
explicit first-point exclusion. PDAL reports population standard deviations; the GPU reports
sample standard deviations. Converting the GPU values back to the population convention agrees
with the rounded golden roughness and detection limits within 0.002 coordinate units, and all
significance classifications agree. This is explicit convention-aware comparison, not identical
uncertainty APIs or automatic normal-scale selection. The repository fixture record at `modules/analysis/test/oracles/upstream-golden/README.md`
retains unmodified source data, expected outputs, filter/test sources, copyright/license and SHA-256
hashes. Two GPU batches and three provenance-integrity node tests passed.


## `GPUPointCloudNormalScale`

Minimum population plane roughness over supplied radii, excluding the query itself. Each scale uses
four compute stages plus parameter uploads, with at most 32 scales. Truncated scales are rejected;
grid coverage must include intended support.

`GPUPointCloudNormalScale` selects the minimum-roughness plane over 1–32 supplied spherical
`radii`. Radii are strictly increasing **radii**, in local Cartesian coordinate units;
CloudCompare's UI normal scale uses diameters. Construction captures the radii and search grid.
The selection rule is the smallest population covariance eigenvalue (squared orthogonal
roughness), with exact ties resolved by the smaller radius.
This implements the minimum-roughness option, not Brodu–Lague dimensionality classification.
See the [CloudCompare M3C2 multiscale description](https://www.cloudcompare.org/doc/wiki/index.php/PluginM3C2).

Supply `positions: float32x3`, optional owned `queryRows: uint32`, `capacity` (3–64), and
`parameters: float32[5]` packed by `getGPUPointCloudNormalScaleParameterValues`. The settings
`minimumSupport` (3–64, default 3) and `viewpoint` are per-frame; support above capacity gives
no usable scale. Each query excludes its own source row; other coincident
rows remain separate samples. `viewpoint` orients from each core toward a sensor, otherwise normals face positive
z (then y, then x). `spatialContext` defaults to native planar Cartesian coordinates; geographic
coordinates are refused. Recenter large absolute coordinates before upload.

Caller-owned outputs have one row per query: `normals: float32x3`, `normalScales: float32`
(selected radius), `normalVariances: float32` (squared population roughness), `status: uint32`.
Use the exported flag names and `decodeGPUPointCloudNormalScaleStatus`:

| Flag | Value | Meaning in this query's scale search |
| --- | --- | --- |
| `GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE` | 1 | No scale produced a usable normal; every other output is zero. |
| `GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW` | 2 | At least one scale exceeded candidate capacity. |
| `GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED` | 4 | At least one scale exhausted its eigensolve budget. |

```ts
import {
  decodeGPUPointCloudNormalScaleStatus,
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE,
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW,
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED
} from '@luma-contributors/analysis/pointcloud-analysis';

const rejectedCandidates = decodeGPUPointCloudNormalScaleStatus(Uint32Array.of(
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW |
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED
));
// word 6, noUsableScale false: a normal was selected at another eligible scale.
// candidateOverflow true, eigensolveExhausted true: preserve these rejected-scale diagnostics.
const noNormal = decodeGPUPointCloudNormalScaleStatus(
  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE
); // word 1, noUsableScale true, other flags false
```

This is a third layout: its bit 4 records exhaustion at **any** scale for a query, versus feature
bit 4 for that query's one eigensolve and neighborhood bit 4 for unsupported query extent. Words
stay in their producer's query row domain; select the corresponding one-word subview for a later
query. The decoder accepts a numeric word, `Uint32Array`, or offset-aware raw `Uint8Array` /
`ArrayBuffer`, rejecting missing or partial words. Do not copy words between layouts.
Only complete, converged, nondegenerate supports participate. A normal can be published while
other scales overflow or fail; inspect all decoded fields. Invalid IDs, empty supports and
collinear supports cannot produce a normal. Exact flat-plane ties select the smallest eligible radius.

The largest-radius nearest list is reused. If it overflows, a smaller radius is still complete
when its boundary precedes the last retained neighbor; a boundary tied with that neighbor is
conservatively rejected. Missing slots never contribute. The optional `grid` is built once per
encoding and must cover the full intended support; outside-grid points are excluded, and missing
halos cannot be inferred. Without a grid, query-count times position-count is limited to 2^27.
Scratch is checked against the storage binding limit before nodes are constructed. The exposed
`estimatedCommandNodeCount` includes a conservative 512-node allowance for the published index.

Radii, capacity, grid and view shapes are compile-time. Position, query-row and parameter contents
can change per encoding. Write packed settings into a caller-owned `GPUParameterBuffer` to change
support eligibility and orientation without recompiling. Each scale emits three kernels with no
readback. Pass `normals` directly to `GPUPointCloudChange`; its `cores` must be the same owned
positions, in the same row order. Inspect selector status before accepting change results.
`gpu-pointcloud-normal-scale.spec.ts` exercises this full GPU path against NumPy eigendecomposition
and cylinder means, sample variances and confidence intervals on planes with known offsets.

{/* parameters: GPUPointCloudNormalScale generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPointCloudNormalScale` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUPointCloudNormalScale`.

- Packer: `getGPUPointCloudGridParameterValues(settings)`, writes `GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `gridParameters`.
- Packer: `getGPUPointCloudNormalScaleParameterValues(settings?)`, writes `GPU_POINT_CLOUD_NORMAL_SCALE_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number] \| readonly [number, number, number]` | Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. |
| `cellSize` | `number` | Positive cell width along each grid axis, in local point-cloud coordinate units. |

Parameter-buffer settings packed by `getGPUPointCloudNormalScaleParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumSupport` (optional) | `number` | Minimum other points for a candidate plane, 3–64, default 3. Above capacity no scale qualifies. |
| `viewpoint` (optional) | `readonly [number, number, number]` | Orient toward this viewpoint; omitted uses positive z, then y, then x. |

{/* /parameters */}

## Fitting sampling covariance

`fitPointCloudSamplingCovariance(positions, residuals, correlationLengths)` is an explicit CPU
fit of the Gaussian model already accepted by `GPUPointCloudChange.samplingCovariance`.
Inputs are packed XYZ positions and detrended normal-direction residuals. For every unordered
pair, its observed semivariance is half the squared residual difference. At each supplied length,
the helper fits a nonnegative variance to `variance * (1 - exp(-distance² / (2 * length²)))`
by ordinary least squares. It returns `variance`, `correlationLength` and `meanSquaredError`;
exact ties choose the smaller length. With two distinct points, every candidate fits the single
semivariance exactly: the error is analytically zero and the smallest length wins. Fits with more
pairs retain direct residual errors without an error tolerance. This is a finite candidate search,
not a continuous optimizer.

The float64 reference fit is bounded to 4,096 points and 32 candidate lengths because its work
is quadratic in point count. Fit epochs separately with a common fixed length to populate
`referenceVariance`, `comparisonVariance`, and `correlationLength`. The helper does not infer
surface detrending, fit a nugget, or combine registration uncertainty. Constant residuals give
zero variance; coincident-only positions cannot identify a length and are refused. The NumPy
fixture uses an independent vectorized least-squares solve.

### Executable-backed M3C2 check

`gpu-pointcloud-m3c2-binary.node.spec.ts` runs a supplied PDAL executable through CSV readers,
`filters.m3c2` and a CSV writer, comparing distance, population roughness, support, detection limit
and significance against independent NumPy synthetic planes. Run with:

```sh
PDAL_M3C2_BINARY=/path/to/pdal yarn vitest run --project node --maxWorkers=2 modules/analysis/test/gpu-pointcloud/gpu-pointcloud-m3c2-binary.node.spec.ts
```

The test is explicitly skipped when no executable is configured; an explicitly configured binary
that lacks the stage fails. This staging environment has no PDAL/CloudCompare executable, so the
new binary test has **not been executed** here. The existing upstream golden evidence above remains
distinct from local binary execution. GPU confidence uses sample variance; PDAL reports population
variance, and the executable test checks PDAL's convention directly.

## Kepler catalog bindings

The Kepler contributor catalog binds the following eleven point-cloud operations through
`modules/kepler/src/analysis/catalog-pointcloud-bindings.ts`. Operation IDs use the `pointcloud-`
prefix: `ground`, `smrf`, `surfaces`, `height`, `neighborhoods`, `features`, `statistical-filter`,
`normal-scale`, `icp`, `change` and `voxel-merge`. Import `GPUPointCloudHeight` from the public
`@luma-contributors/analysis/pointcloud-analysis` entry point; it computes height above explicit
class-2 terrain support. The ground
binding first runs GPUPointCloudSurfaces with every point eligible to prepare the unclassified
cell minima and coverage consumed by GPUPointCloudGround; original LAS classes are kept separate
for the final classification pass. The catalog preserves finite covariance and converged
eigenvalues for adequately supported collinear neighborhoods while publishing null normals and
shape descriptors. Voxel-merge centering ignores zero-count entries, retaining their slots with
local zero coordinates so arbitrary empty-cell placeholders cannot reduce occupied-centroid precision.

These GPU-only host adapters consume bounded XYZ Point inputs, preserve source row identity and
altitude, and publish Arrow columns through native Sources for point color/size/altitude styling.
Geographic inputs use the catalog local metric frame and a shared binary64 origin; planar inputs
keep their Cartesian unit. The host form exposes a bounded subset of each contributor's options,
not a new numerical implementation. Voxel merge requires sufficient statistics, identical voxel
IDs/grid and explicit disjoint ownership; it is not raw-point voxel downsampling. See the
[Kepler example contract and output table](https://github.com/visgl/luma-contributors/blob/master/examples/deck/kepler-compute/README.md#point-cloud-contributor-catalog)
for input aliases, capacities, output columns, publication steps and remaining form limitations.

## COPC point-cloud pages

### COPCPointCloudPages

Import `COPCPointCloudPages` from `@luma-contributors/analysis/pointcloud-analysis`. Create a public
`COPCTileSource` from `@loaders.gl/tiles-3d` `~5.0.3` and pass it to
`await COPCPointCloudPages.create(props)`. Choose
nodes with `source.getRootTile()` and `source.getChildren(tile)` and iterate
`pages.readNode(tile, signal)` for each selected node. Close the source when paging finishes.
The caller owns hierarchy traversal, cancellation, scheduling, and source lifetime.

#### `COPCPointCloudPages` parameters

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Optional error prefix. |
| `source` | `COPCPointCloudPagesProps['source']` | Loader metadata and progressive node reads. |
| `spatialContext` | `LASPointCloudSpatialContext` | Planar native Cartesian coordinates with equal linear XYZ units. For metres, use `coordinateSpace: 'planar'`, `metric: 'native'`, `units: 'meters'` and `axisMetersPerUnit: [1, 1, 1]`. |
| `origin` | `readonly [number, number, number]` | Shared binary64 origin in native Cartesian units. Defaults to the file-wide bounds midpoint, with XY taken from the frame's storage convention when required. Supplied XY must agree with that convention. |
| `batchSize` | `number` | Maximum decoded rows per page, from 1 to 65,536. Defaults to 65,536. |
| `unprojectPosition` | `COPCUnprojectPosition` | Required for `lnglat-offsets`. Invert the loader's exact transform, including the tile origin's Z, with a height-independent horizontal inverse. The per-point Z offsets already use native units. |

A full node read checks its decoded count against the descriptor. The count is a nonnegative
signed int32 and the canonical `depth-x-y-z` key has depth at most 31, with each coordinate in
the depth's range. Even a zero-count descriptor is checked against the source. An empty node can
have children. Stopping iteration early gives only the consumed prefix.

Every page includes its `nodeId`, first node ordinal `nodeRowOffset`, and `LASPointCloud`.
Use `(source identity, nodeId, cloud.data.sourceRows[row])` to identify the original stored record.
Ordinals are zero-based within a node and stable across batching and traversal order. Re-reading
a node returns the same identities. Coincident points remain distinct records. Output columns
include packed `float32x3` positions, `uint32` source ordinals, classifications, intensities and
return dimensions, and GPS time as low then high `uint32` words of the original binary64 value
with its LAS header encoding carried by the cloud.

The loader applies the LAS scale and offset in binary64 and stores tile offsets in float32.
The adapter reconstructs coordinates and subtracts the common origin in binary64 before packing
the local analysis positions. The public progressive API exposes float32 tile offsets, so native
precision is limited and the page reports `approximation = 1`. Every page shares the pager's
resolved spatial context, frame identity and XYZ storage origin, including sources without an
explicit frame ID.
Consume and release one page at a time to bound decoded columns and per-page GPU
scratch. Budget compressed storage separately for each active node read. The loader can retain
received chunks and allocate a contiguous buffer for the full compressed node even with
`batchSize: 1`.

### GPUCOPCPageOctree

Import `GPUCOPCPageOctree` from `@luma-contributors/analysis/pointcloud-analysis`.
Call `page.cloud.addToGraph(graph, views)` with distinct caller-owned imported buffers with
`STORAGE | COPY_DST`, packed formats and exact page row counts. Then add
`new GPUCOPCPageOctree({page, positions: views.positions, output})` to the graph. Keep the packed
position bytes immutable for the tree's lifetime. Each page produces its own tree.

#### `GPUCOPCPageOctree` parameters

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Unique graph ID. Defaults to a name derived from the node ID and batch offset. Supply distinct IDs when those identities coincide in a graph. |
| `page` | `COPCPointCloudPage` | Decoded page with 1–65,536 rows. |
| `positions` | `GraphDataView<'float32x3'>` | One immutable packed XYZ view matching the page. |
| `maximumDepth` | `number` | Number of subdivisions below the root, 0–10. Defaults to 6. |
| `nodePointLimit` | `number` | Maximum points sampled at a nonterminal node, 1–65,536. Defaults to 64. |
| `samplingLevels` | `number` | Log2 sampling cell count per axis, 1–10. Defaults to 2. |
| `output` | `GPUCOPCPageOctreeOutput` | Packed caller-owned point indices, node records and six separate scalar views. |

Construction uses the minimum packed XYZ corner as the cube `origin`. The widest axis span plus
`max(2^-126, 2^-23 × maxAbsCoordinate)` gives the padded `size` after rounding to float32.
The padded extent and all upper faces must be finite and each axis must have positive span.
This can reject extreme spans whose unpadded extent fits float32. The reported `origin` and
`size` use the shared local frame and can be used to interpret Morton prefixes.

Allocate one `uint32` index per page row and eight `uint32` words per node, with 1–65,536 nodes
of capacity. Capacity equal to the page's point count suffices. The breadth-first record layout is
prefix, level, parent, first child, child mask, point offset, point count, and subtree point count.
`0xffffffff` marks an absent parent or first child. Node ranges are additive and own each
accepted point once. Map these page-local indices through `sourceRows` to recover original node
ordinals. Output views can share storage at disjoint logical ranges. The six co-bound status
scalars must also have disjoint aligned binding ranges.

| Scalar | Meaning |
|---|---|
| `count` | Stored node count. |
| `requiredCount` | Unclamped node requirement. |
| `overflow` | One when the required node records exceed capacity. |
| `invalidCount` | Rejected position rows. |
| `complete` | One when every resident row belongs to the tree and all node records fit. Check before consuming the output. Whole-file coverage also requires independent node-selection evidence. |
| `approximation` | One for loader tile-offset rounding. |

The standalone PDAL qualification compares the same two-node, five-record synthetic COPC file with
`readers.copc`. It checks projected decoding and the inverse, native coordinates and bounds
within `2e-8` metres, and exact counts, attributes and record-to-node ordinals. The headless
fixture exercises additive ownership, overflow, adjacent storage ranges and repeated graph
submission. The PDAL comparison and GPU execution remain qualification steps.

{/* lens:GPUCOPCPageOctree */}
