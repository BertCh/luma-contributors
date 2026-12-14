---
title: Raster patch metrics and sieving
description: Equal-class raster labelling, per-patch shape metrics and small-patch removal.
---

# Raster patch metrics and sieving

Import from `@luma-contributors/analysis/raster-analysis`.

`GPURasterConnectedComponents` groups equal-class cells in a categorical raster. The package
`@luma.gl/graph/gpu-raster` also supplies a binary-foreground producer of the same name and
`GPURasterDenseComponents`, which converts its sparse labels to dense patch IDs.
`GPURasterPatchMetrics` and `GPURasterSieve` read dense labels (`0` is background) and take the same optional
`mask` (an input row filter: zero turns the pixel into background), `converged`, `componentCount`,
and `overflow` guards, the last three as in `GPURasterRegionMeasurements`.

- `GPURasterPatchMetrics` writes per-patch columns, where row `r` is label `r + 1`: `pixelCounts`,
  `areas`, `perimeterFaceCounts`, `perimeters` (length in CRS units through `grid.affine`), and the
  inclusive bounding box `minColumns`, `minRows`, `maxColumns`, `maxRows`. Faces on the raster
  edge count as perimeter unless `countRasterBorder` is `false`. `cellSizeMode: 'geographic'` (degrees)
  or `'web-mercator'` (EPSG:3857 meters) turns `areas` and `perimeters` into WGS84 ground square
  meters and meters, with the scale taken at each row center (axis-aligned grids only; the
  default `'uniform'` keeps CRS units). The optional `parameters` view (layout of
  `getGPURasterPatchMetricsParameterValues`, shared with fractional coverage) supplies affine
  steps and area in every mode, plus row latitude in ground modes; without it the initial affine
  stays fixed. It
  also repeats the pixel count and area so shape ratios (FRAGSTATS patch metrics, GRASS
  `r.object.geometry`) need one node set. Counts, extents and perimeter faces are integer atomics, so
  they are exact. The ground sums are 64-bit fixed-point atomics, deterministic and independent of
  pixel order, but **not exact**: each row's weight is rounded to a multiple of 2^-26 of the largest
  scale the model can reach (equator for x, pole for y), a relative error of at most 2^-27 over the
  row's weight, about 1e-7 at 60 degrees latitude and about 1e-5 at 89.95 degrees. A perimeter face
  along a parallel is counted at its pixel's row center, so it differs from the geodesic length by a
  second-order term (below 1e-4 for one-degree cells).
- `GPURasterSieve` (GDAL `gdal_sieve`, GRASS `r.reclass.area`) removes patches smaller than
  `minimumPixels`. `mode: 'remove'` (default) turns them into background. `mode: 'merge'` gives each
  small patch the label of its largest neighbor that is not small (lowest label on ties; `connectivity`
  4 or 8) and removes it when it has none, where `gdal_sieve` leaves it unaltered. Background (label 0)
  is never a merge target, as `gdal_sieve` never merges into masked pixels. `minimumPixels` is per-frame, written with
  `getGPURasterSieveParameterValues` into `parameters`. Outputs are `labels`, optional `patchTargets`
  (final label per patch) and `sievedCount`. Merging is a single pass. A clump labeling never has
  touching labels, so `'merge'` is meant for segmentation label rasters.

```ts
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterPatchMetrics, GPURasterSieve, getGPURasterSieveParameterValues} from '@luma-contributors/analysis/raster-analysis';

declare const rasterMetadata: GPURasterMetadata;
// Dense labels and mask cover the grid; the three status inputs each have one row.
declare const denseLabels: GraphDataView<'uint32'>;
declare const mask: GraphDataView<'uint32'>;
declare const converged: GraphDataView<'uint32'>;
declare const componentCount: GraphDataView<'uint32'>;
declare const overflow: GraphDataView<'uint32'>;
// Per-patch columns have capacity 256. sievedLabels covers the grid; sievedCount is scalar.
declare const pixelCounts: GraphDataView<'uint32'>;
declare const minColumns: GraphDataView<'uint32'>;
declare const minRows: GraphDataView<'uint32'>;
declare const maxColumns: GraphDataView<'uint32'>;
declare const maxRows: GraphDataView<'uint32'>;
declare const sievedLabels: GraphDataView<'uint32'>;
declare const sievedCount: GraphDataView<'uint32'>;
declare const areas: GraphDataView<'float32'>;
declare const perimeters: GraphDataView<'float32'>;
const sieveParameters = new GPUParameterBuffer(device, {
  id: 'sieve-settings', format: 'uint32', length: 4,
  values: getGPURasterSieveParameterValues({minimumPixels: 8})
});
graph.add(new GPURasterPatchMetrics({
  grid: rasterMetadata, labels: denseLabels, mask,
  status: {converged, componentCount, overflow}, // the labeling passes' status scalars
  output: {pixelCounts, areas, perimeters, minColumns, minRows, maxColumns, maxRows}
}));
graph.add(new GPURasterSieve({
  grid: rasterMetadata, labels: denseLabels, mask, patchCapacity: 256,
  status: {converged, componentCount, overflow},
  parameters: sieveParameters.importToGraph(graph),
  mode: 'merge', connectivity: 8, output: {labels: sievedLabels, sievedCount}
}));
// Between encodings; destroy the compiled graph before sieveParameters.destroy().
sieveParameters.write(getGPURasterSieveParameterValues({minimumPixels: 16}));
```

## Handoff to landscape metrics

Pass the complete `GPURasterPatchLabels` port as `denseLabels` to the landscape adapter.
Raster labels use zero for background and IDs `1..N`; the legacy `patches` prop instead uses
zero-based patch rows, so passing the raw raster labels under that name changes membership.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterPatchLabels} from '@luma-contributors/analysis/raster-analysis';
import {addLandscapeMetricsRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const graph: GPUCommandGraph;
// Three unit cells, labels [0,1,1], no mask, converged [1], overflow [0], componentCount [1].
declare const patchLabels: GPURasterPatchLabels;
// One row, class [0], for dense label 1.
declare const patchClasses: GraphDataView<'uint32'>;
declare const patchMetrics: GraphDataView<'float32x4'>;
addLandscapeMetricsRecipe(graph, {
  width: 3, height: 1, cellSize: [1,1], classCount: 1, connectivity: 4,
  denseLabels: patchLabels, patchClasses, output: {patchMetrics}
});
```

`patchLabels` includes `grid`, `labels`, optional `mask`, and
`status: {converged, overflow, componentCount}` from the producer. Carry all available guards:
`converged = 0` or `overflow != 0` suppresses downstream metrics; `componentCount` bounds accepted
IDs. The complete fixture `[0,1,1]` yields area **2** in `patchMetrics` row 0, first component,
because the background cell contributes nothing. With unit cells and the default boundary count,
the row is `[2,6,2,2]` (area, perimeter, cell count, directed like-adjacent sides).
See [landscape metrics and proximity](../gpu-spatial-analysis/landscape-ecology.md).

#### `GPURasterConnectedComponents`

Call `graph.add(new GPURasterConnectedComponents({grid, input, output}))`. Set `connectivity` to 4
for shared edges (default) or 8 to include shared corners. The packed class band follows the
grid's row-major order and keeps native `uint32` or `sint32` identity, including zero, signed
extremes and integers above float32's exact range. Zero input validity, raw nodata and the
reserved unsigned category `0xffffffff` exclude cells. The optional `foregroundClasses` view
accepts up to 64 values in the input band's native format. An empty allowlist selects no cells.
This matches SciPy `ndimage.label` with a cross or full 3 × 3 neighborhood applied to each
eligible class independently. First-cell order is row-major.

`output.labels` and `output.validity` each hold one word per cell. With `labelMode: 'minimum-cell'`
(default), the label is the component's smallest linear cell index. With `labelMode: 'dense'`,
the label is the zero-based rank in increasing first-cell order. Excluded cells receive
`GPU_RASTER_COMPONENT_NO_LABEL` (0xffffffff) and validity zero. To pass a converged dense
result to a patch consumer, add one to valid labels and use zero for excluded cells.

Each component table column has the same caller-owned capacity, from zero through the number
of grid cells. `ids` holds the first cell and `classValues` holds the native integer class.
`cellCount` and the inclusive minimum and maximum row and column describe the full component.
`touchesRasterEdge` is one when any member lies on an outer grid edge. The grid affine places
the cells in the caller's coordinate system. Use disjoint output byte ranges and keep outputs
separate from input buffers. Views bound together as writable need disjoint aligned binding
ranges, and views bound read-only and writable in the same dispatch need separate buffers.
In particular, `output.validity` and `output.components.status.requiredCount` need separate
buffers for dense compaction.

Supply both `valueBand` and `output.components.values` for statistics over a packed float32
band on the same grid. `validCount` counts finite calibrated samples that pass the value band's
validity and raw nodata tests. The sum uses a fixed-order float32 reduction and the mean divides
it by `validCount`. A component with no value samples has sum zero and mean NaN. Missing
value samples leave component geometry and population intact.

For per-frame nodata or calibration, pack a five-word uint32 view with
`getGPURasterConnectedComponentsParameterValues` and upload it with a uint32
`GPUParameterBuffer`. Set `classFormat` to the categorical band's format. Set
`classNoDataValue` and `valueNoDataValue` to enable their raw nodata comparisons.
`valueScale` and `valueOffset` default to one and zero. The packed settings override
both bands' nodata and the value band's calibration. With the view omitted, the
contributor uses the band metadata captured at construction.

All eight `output.components.status` fields are one-row uint32 views. On convergence,
`componentCount` and `requiredCount` report the exact total, `count` is the number of rows
written, and `overflow` indicates that capacity dropped rows. Read the first `count` rows.
Overflow preserves every eligible raster label, including dense ranks beyond the retained
table. `complete` is one when the labelling converged and the full table fit.

`maximumIterations` accepts 1–1024 rounds and defaults to 32. `iterationCount` includes the
first no-change round when one fits the budget. On exhaustion, `converged` is zero and
`iterationLimitReached` is one. The flattened partial partition can split true components.
Compact counts, overflow and dense ranks describe that partial partition. `componentCount`
holds `GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE` (0xffffffff) until convergence. GPU scheduling
can affect iteration counts and partial partitions. Converged labels and table order are
deterministic.

The grid limit is 1,073,741,823 cells for uint32 adjacency indexing. Device storage and
dispatch limits also apply. The largest scratch binding holds up to two neighbor slots per
cell for 4-connectivity or four for 8-connectivity. Nonzero value scales must pack as normal
float32 values. Extreme magnitudes can overflow intermediate sums and give backend-dependent
results. A stored non-finite sum produces a NaN mean even when the mathematical mean fits
in float32.

The contributor builds equal-class adjacency for the published luma.gl weak-component
solver. Published `GPURasterDenseComponents` supplies the root scan and internal one-based
patch IDs. `GPURasterPatchMetrics` supplies integer population and bounds, and its patch-run
segmentation also supplies the optional value count. The analysis core's stable sorted
segmented reduction computes value sums.

{/* lens:GPURasterConnectedComponents */}

{/* parameters: GPURasterConnectedComponents generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterConnectedComponents` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterConnectedComponents`.

- Packer: `getGPURasterConnectedComponentsParameterValues(parameters)`, writes `GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH` (5) `uint32` values.

Parameter-buffer settings packed by `getGPURasterConnectedComponentsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `classFormat` | `GPURasterComponentClassFormat` | Must match the categorical input band when the packed words are used. |
| `classNoDataValue` (optional) | `number` | - |
| `valueNoDataValue` (optional) | `number` | - |
| `valueScale` (optional) | `number` | - |
| `valueOffset` (optional) | `number` | - |

{/* /parameters */}

#### `GPURasterOccupancyFrontiers`

Call `graph.add(new GPURasterOccupancyFrontiers({grid, input, connectivity, output}))` to label
observed free cells that touch unknown space. Supply a buffer-backed packed `uint32` occupancy
band with identity scale and offset. The reserved `GPU_RASTER_OCCUPANCY_UNKNOWN` word (`0xffffffff`),
the effective native nodata word, and a zero `input.validity` flag each mark a cell as unknown.
Among observed cells, `GPU_RASTER_OCCUPANCY_FREE` (`0`) means free and every other word means
occupied. A packed `sint32` log-odds band uses negative values for free cells, zero or
positive values for occupied cells, and zero `input.validity` for unknown cells. Bind any
contiguous XY slice of `GPUVolumeOccupancyFusion` log odds and validity directly, using
the slice dimensions and a view offset at its first cell. For signed bands, omit `parameters`
and native nodata. Use `4` for edge adjacency or `8` to include corners. The same rule detects unknown
neighbors and joins frontier cells. A map edge alone creates no frontier.

Allocate one packed `uint32` word per cell for `output.labels` and `output.validity`. A frontier
cell has validity one and the smallest zero-based row-major index in its region as the label.
The input lattice determines row order, including on a negative or sheared affine. Other cells
have validity zero and label `GPU_RASTER_COMPONENT_NO_LABEL`.

The three packed `uint32` table columns share a caller-owned capacity from zero through the grid
cell count. `output.frontiers.ids` holds the representative indices in ascending order, `cellCount`
holds region sizes, and `sourceIds` holds the optional per-cell input ID at each representative.
Omit `sourceIds` on input to publish the representative indices as source IDs. Caller IDs are
opaque and may repeat. Read only the table prefix `[0, status.count)`.

Each `output.frontiers.status` view holds one `uint32`. `requiredCount` counts rows before truncation
and `overflow` flags capacity loss. Truncation drops the largest representative indices and the
raster outputs still cover every frontier cell. `maximumIterations` accepts 1–1024 rounds and
defaults to 32. `iterationCount` includes the first no-change round when the budget allows. On
exhaustion, `converged` is zero, `iterationLimitReached` is one and `componentCount` is
`GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE`. Labels and table rows then describe a partial partition
that can split true regions. The frontier mask stays exact. GPU scheduling can affect iteration
counts and partial partitions. After convergence, `componentCount` is exact even when the table
overflows. `complete` is one when the partition converged and the full table fit.

For categorical occupancy, supply a packed two-word `uint32` `parameters` view to change native
nodata between submissions. Upload `getGPURasterOccupancyFrontiersParameterValues(noDataValue)`
before encoding. The words
are `[flags, nativeNodata]`, with bit zero indicating that the comparison is enabled. Omit the
packer argument to disable native nodata. The settings override `input.noDataValue`. With the
view omitted, the band supplies its construction default. The reserved unknown word and any
validity mask apply with or without those parameters.

The grid, connectivity, iteration budget, view shapes and optional ports are fixed at
construction. Occupancy words, validity flags, source IDs and packed settings can change between
submissions. Use distinct input and output buffers and nonoverlapping output destinations.
Separate buffers for each output column and status word satisfy the delegated binding constraints.
The grid is limited to 1,073,741,823 cells for uint32 adjacency indexing, subject to device storage
and dispatch limits. The classifier delegates grouping and table compaction to
[`GPURasterConnectedComponents`](#gpurasterconnectedcomponents) and shares its device preflight.
Results stay resident in the caller's GPU views.

##### Score frontier representatives by information gain

Supply both `informationGain` and `output.informationGain`. The raster-analysis entry point
exports `GPURasterFrontierInformationGainOptions` and `GPURasterFrontierInformationGainOutput`
for these ports. Bind `informationGain.rayOffsets` as a packed `sint32x2` view with one
`[columnOffset, rowOffset]` endpoint per row. All retained representatives share these offsets.
Each ray goes from the center of the representative cell to the center of the offset cell.
Offsets follow raster order, including on negative or sheared affines. At an exact corner
crossing, both axes advance and the ray skips cells touched only at that corner. Rays exclude
the origin, include the endpoint if reached, and stop at the first occupied cell or at the
raster boundary. A zero offset visits no cells.

With `sensorRule: 'first-unknown'`, each ray counts its first unknown cell and stops. With
`sensorRule: 'through-unknown'`, it continues through unknown cells. Each visible unknown cell
counts once per representative, even when several rays visit it. Scoring uses the same
occupancy, validity and native nodata rules as extraction.

Supply 1–256 rays and a `maximumRayOffset` from 1 to 64 raster cells per axis. Each ray takes
at most twice `maximumRayOffset` cell crossings. The compiled graph fixes the ray count,
offset bound and sensor rule. Upload changed offset values between submissions. The scorer
skips any ray with either component outside the configured bound and counts that ray once per
submission in `output.informationGain.status.invalidCount`.

Give the packed `uint32` `output.informationGain.visibleUnknownCellCount` the same capacity as
`output.frontiers.ids`. The scorer writes the live prefix of `output.frontiers.status.count`
rows in compact table order and leaves the tail untouched. Bind one `uint32` each for
`output.informationGain.bestRepresentative`, `output.informationGain.status.complete` and
`output.informationGain.status.invalidCount`. Use separate buffers for these destinations and
for the score column to satisfy the scoring binding constraints. The highest score wins,
including when every score is zero. Ties select the smallest row-major representative index.
An empty table publishes `0xffffffff` as the winner.

Scoring `status.complete` is one when the partition converged, the full table fit, and every
supplied ray was in bounds. When it is zero, the scores and winner describe the retained
rows and in-bounds rays and can be provisional.

Scoring caps table capacity at 67,108,863 rows, subject to the grid size and device storage
and dispatch limits. With a positive capacity, it adds one `uint32` scratch word per grid
cell, one per table slot and reduction scratch. Scoring uses up to 3,072 bytes of workgroup
storage per pass. At zero capacity it checks ray bounds and writes the scalar outputs.
Results stay in the caller's GPU views.

{/* lens:GPURasterOccupancyFrontiers */}

{/* parameters: GPURasterOccupancyFrontiers generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterOccupancyFrontiers` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterOccupancyFrontiers`.

- Packer: `getGPURasterOccupancyFrontiersParameterValues(noDataValue?)`, writes `GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH` (2) `uint32` values.
  - `noDataValue` (`number`)

{/* /parameters */}


#### `GPUTileSeamReconciliation`

Use `GPUTileSeamReconciliation` to join tile-local raster labels across seams. Provide one global
`grid` and 1–256 disjoint, halo-free tile cores. Each `tiles[i].pixelBounds` is
`[minimumColumn, minimumRow, maximumColumn, maximumRow]` in the grid's integer lattice.
The maxima are exclusive. Pass packed `uint32` labels and packed `uint32` or `sint32` classes,
with one class format across all tiles. Both bands use identity calibration and follow the
input affine's row order. Gaps remain uncovered.

Within a tile, the default `localRegionKey: 'label-and-class'` groups cells by valid label and
native class. Use `localRegionKey: 'label'` when each tile label already identifies one connected
region that can contain several classes. Local IDs can be zero and can repeat on different tiles.
Each band's validity and nodata exclude cells. The unsigned value `0xffffffff` is always excluded.
A signed class of `-1` is eligible unless explicitly excluded. Set label nodata to zero when a
label producer uses zero for background.

The solver checks equal-class contacts across actual tile borders. `connectivity: 4` (default)
uses shared edges. `connectivity: 8` also includes shifted side diagonals and corner-only contacts.
Omitting `tiles[].seamEvidence` everywhere uses the equal-class rule alone. To gate joins, supply
one packed `uint32` evidence word per cell in core row order, with one common mode on every tile.
In `neighbor-mask` mode, the source cell's `GPU_TILE_SEAM_NEIGHBOR_BITS.east`, `.south`,
`.southeast` or `.southwest` bit approves the corresponding neighbour. Diagonal bits apply in
eight-neighbour mode and are stored on the upper endpoint. In `watershed-equivalence` mode, two
matching global basin keys approve a pair. Key zero is valid and `0xffffffff` carries no evidence.
Evidence contents can change between submissions. The mode and `localRegionKey` are fixed at
construction.

Each seam round reads a fixed parent snapshot before updating the forest. A deeper parent chain
can require an extra round to certify convergence. A converged solve agrees with untiled
[`GPURasterConnectedComponents`](#gpurasterconnectedcomponents) in minimum-cell mode when the
supplied local components use the same class, connectivity and eligibility rules and the seam
policy admits the matching contacts. For segmentation labels, supply evidence that identifies the
same instance across each border pair. Tiled cleanup uses these evidence ports in
[`GPUTiledSegmentationTopologyCleanup`](./operations-analysis.md#gputiledsegmentationtopologycleanup).

Pass distinct caller-owned packed `uint32` views in `output.tiles[i].labels` and
`output.tiles[i].validity` for every cell in the corresponding input core. Output views must
be disjoint from input views. A retained cell's label is the smallest `row * grid.width + column`
of its published region. Excluded cells receive `GPU_TILE_SEAM_NO_LABEL` (`0xffffffff`) and validity
zero. On exhaustion, the published groups contain whole local regions connected by the joins
committed so far. With no geometric seam pairs, the operator publishes local minimum-cell IDs
with zero solve rounds.

All five views in `output.status` hold one packed `uint32` value.

| Status view | Meaning |
| --- | --- |
| `iterationCount` | Number of executed solver rounds, including a round that observes convergence. |
| `converged` | One when the solver reached a fixed point. |
| `iterationLimitReached` | One when the budget ran out before convergence was confirmed. |
| `inputIncomplete` | One when any supplied `tiles[i].inputComplete` value is zero. |
| `complete` | One when the solve converged and all supplied input certificates report completion. |

An omitted certificate leaves that tile's prior computation under the caller's contract.
`maximumIterations` accepts 1–1024 and defaults to 32, subject to the graph command limit.
The grid has at most 4,294,967,295 cells. Covered cells and geometric seam candidates are
each limited to 2,147,483,648 by sorting and uint32 addressability. Device limits also apply.
For a 128 MiB storage binding, a four-byte cell plane holds at most 33,554,432 cells and the
eight-byte candidate-pair plane holds at most 16,777,216 candidates, including filtered pairs.
These binding sizes are individual ceilings and total temporary memory depends on the scene.

Grid, tile bounds, connectivity, round budget, port shapes and band metadata are fixed at
construction. The contents of input views may change between submissions. To change nodata,
pack a tile's optional `parameters` view with `getGPUTileSeamReconciliationParameterValues`.
The `GPU_TILE_SEAM_PARAMETER_LENGTH` (3) words are flags, label nodata and native class nodata
bits. Flag bits 1 and 2 enable the corresponding comparisons. The view overrides both bands'
metadata nodata values. Omitting a setting in the packer disables that comparison. The reserved
unsigned value and validity masks apply in either route.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPUTileSeamReconciliation,
  type GPUTileSeamReconciliationOutput,
  type GPUTileSeamReconciliationTile
} from '@luma-contributors/analysis/raster-analysis';

declare const graph: GPUCommandGraph;
declare const grid: GPURasterMetadata;
declare const tiles: readonly GPUTileSeamReconciliationTile[];
declare const output: GPUTileSeamReconciliationOutput;

graph.add(new GPUTileSeamReconciliation({grid, tiles, connectivity: 8, output}));
const compiled = graph.compile();
```

{/* lens:GPUTileSeamReconciliation */}

{/* parameters: GPUTileSeamReconciliation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUTileSeamReconciliation` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTileSeamReconciliation`.

- Packer: `getGPUTileSeamReconciliationParameterValues(parameters)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUTileSeamReconciliationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `classFormat` | `'uint32' \| 'sint32'` | - |
| `labelNoDataValue` (optional) | `number` | - |
| `classNoDataValue` (optional) | `number` | - |

{/* /parameters */}

#### `GPURasterWatershedSeamEvidence`

Add `GPURasterWatershedSeamEvidence` after [marked raster watershed segmentation](./expansion.md#watershed-methods)
for each halo-free tile core. Use the watershed's `output.labels` and `output.status.converged` as
`labels` and `inputComplete`. Supply the same global identity for a shared marker wherever it
appears across tiles. The adapter preserves the original tile labels.

Each table row applies to every occurrence of its local label in the tile, including disconnected
markers. Before flooding, assign distinct local labels to markers that need different evidence.
For example, label a known marker and an unknown marker separately and omit the unknown marker's
mapping.

Pass the original labels as the tile's label-band values and `output.validity` as that band's
validity. Set `seamEvidence: {kind: 'watershed-equivalence', values: output.keys}` and
`inputComplete: output.status.complete` on each tile. [The reconciler](#gputileseamreconciliation)
still checks equal classes and actual border adjacency. Its default local identity groups cells
by label and class within each tile.

As an example, two adjacent cells with local label `7` and keys `101` and `202` supply no evidence
for a join. Cells with different local labels and key `0` on both sides supply equivalence
evidence. A resolved cell with a missing key retains its local basin membership.

##### `GPURasterWatershedSeamEvidence` parameters

Import `GPURasterWatershedSeamEvidence` from `@luma-contributors/analysis/raster-analysis`.
All ports are packed `uint32` views on the target WebGPU graph.

| Port | Shape and meaning |
| --- | --- |
| `labels` | One watershed label per cell in tile-core row order. Local labels `0`, `0xfffffffe` and `0xffffffff` are excluded. |
| `inputComplete` | One watershed convergence word. The value `1` certifies convergence. |
| `markerLabels` | Strictly increasing, unique local labels in `[1, 0xfffffffd]`. An empty table is allowed. |
| `globalMarkerIds` | One global ID per `markerLabels` row. Use `0xffffffff` for unknown IDs or omit their rows. ID zero is valid. |
| `output.keys` | One global key per cell, or `0xffffffff` when evidence is unavailable. |
| `output.validity` | One flag per cell. A resolved local label has validity `1` regardless of key availability. |
| `output.status.complete` | One word. The value `1` certifies both input convergence and a well-formed marker table. |

The certificate covers the mapping under the supplied identities. Fixed markers that remain
resolved when the watershed exhausts its budget can still publish keys with `complete = 0`. A
duplicate, descending or reserved table label clears the certificate and suppresses every key in
that tile while retaining resolved local validity.

View lengths and layouts are fixed at construction. Contents can change between submissions.
The tile contains 1 to 4,294,967,295 cells and the table has at most 4,294,967,293 rows, subject to
WebGPU storage and dispatch limits. Each bound empty table view needs backing storage for one
`uint32` word. Outputs use separate buffers from inputs and disjoint logical byte ranges.
`keys` and `validity` also need disjoint aligned binding ranges. The status may share a buffer
with either output at a separate logical byte range.

The contributor uses one four-byte graph scratch word and no CPU readback. Its largest pass
binds six storage buffers. It declares four dispatches with a nonempty table and three with an
empty table, fusing binary search with key and validity publication.

{/* lens:GPURasterWatershedSeamEvidence */}

#### `GPURasterPatchMetrics`

Measures pixel count, area and perimeter of each labelled patch of the burn mask.

Pass `parameters` packed by `getGPURasterPatchMetricsParameterValues(grid)` to update the affine
between encodings. The eight-word layout matches fractional coverage. Uniform mode reads the
absolute determinant for area and both affine axis lengths for perimeter, including rotated and
sheared cells. Ground modes also read each row's latitude; they require axis-aligned grids on every
encoding. Their fixed-point weights and perimeter normalization follow the new resolution.
The ten-word layout from
`getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})` is also accepted:
word 7 stays ignored legacy padding, word 8 is `2`, and word 9 restores absolute Y for ground
areas/perimeters. Subtract the same local origin in binary64 before uploading polygon vertices;
reuse those ten words for clipping and area consumers, as in the
[shared-frame example](./expansion.md#geometry-and-coverage). Legacy padded packets retain their
absolute origin in word 1; nonzero padding never shifts their row latitude.
Dimensions, pixel interpretation and `cellSizeMode` stay fixed. Without `parameters`, the initial
affine remains fixed for compatibility.
The packer requires a nonsingular packed affine and a physical area determinant that remains
finite and nonzero after float32 rounding. It validates before writing any target word. A legacy
write into a reused target of at least ten words clears words 8 and 9, deactivating a previous
version-2 absolute-Y extension. The parameter-driven path requires a nonsingular affine representable in float32.
Fixed-affine pixel counts do not depend on that packing, so an underflowing determinant does
not prevent counting patches.

::lens{scenario=gpu-raster.raster-patch-metrics rung=result caption="Burn-mask patches; one patch holds most of the 2473 burned cells."}

{/* parameters: GPURasterPatchMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterPatchMetrics` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterPatchMetrics`.

- Packer: `getGPURasterPatchMetricsParameterValues(grid)`, writes `GPU_RASTER_PATCH_METRICS_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): Raster grid whose affine will be measured. The physical determinant is rounded from the declared affine, separately from packed-axis coordinate metadata. It must be finite and nonzero in float32; validation precedes all writes. Reusing a ten-word version-2 target clears its discriminator and absolute-Y offset.

{/* /parameters */}

#### How it computes

{/* lens:GPURasterPatchMetrics */}

::lens{scenario=gpu-raster.raster-patch-metrics rung=datum datum=0 caption="Patch 0, the largest: its pixel count, exposed faces, area and perimeter."}
::lens{scenario=gpu-raster.raster-patch-metrics rung=formula caption="Area is pixels times cell area; perimeter sums exposed faces times their face length."}
::lens{scenario=gpu-raster.raster-patch-metrics rung=kernel caption="Run segments accumulate counts and exposed faces with integer atomics, then columns are finalized."}
::lens{scenario=gpu-raster.raster-patch-metrics rung=graph caption="Connected components and dense labels feed the key, count, face and area nodes."}

#### `GPURasterSieve`

Removes patches smaller than a pixel threshold from a patch label raster.

::lens{scenario=gpu-raster.raster-sieve rung=result caption="Burn patches of 12 cells or more survive; smaller patches become background."}

{/* parameters: GPURasterSieve generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterSieve` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSieve`.

- Packer: `getGPURasterSieveParameterValues(settings)`, writes `GPU_RASTER_SIEVE_PARAMETER_LENGTH` (4) `uint32` values.

Parameter-buffer settings packed by `getGPURasterSieveParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumPixels` | `number` | Patches with fewer pixels than this are sieved. Integer from 1 through 2^32 - 1. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterSieve */}

::lens{scenario=gpu-raster.raster-sieve rung=datum datum=32 caption="Patch 32, 11 cells: smaller than the threshold of 12, so its target is background."}
::lens{scenario=gpu-raster.raster-sieve rung=formula caption="A patch keeps its label when its size reaches the minimum; otherwise it becomes background."}
::lens{scenario=gpu-raster.raster-sieve rung=kernel caption="Counts per patch decide each target, then one pass relabels every pixel."}
::lens{scenario=gpu-raster.raster-sieve rung=graph caption="Labelling feeds counts, per-patch targets and the relabel node."}

#### `GPUInstanceDeduplication`

Use `graph.add(new GPUInstanceDeduplication(props))` from
`@luma-contributors/analysis/raster-analysis`. Bind a three-word packed float32
`parameters` view written with `getGPUInstanceDeduplicationParameterValues` and update
it between submissions. Mode, bindings, capacities, and tile placement are construction
settings. The contributor publishes results and status on the GPU.

**Box mode.** Set `mode: 'boxes'`. Each box is
`[minimumX, minimumY, maximumX, maximumY]` in a shared planar frame, with a float32
score and a uint32 class ID. By default, compare boxes of the same class and exclude
the missing class `0xffffffff`. Set `classAgnostic: true` to compare across classes.

Hard non-maximum suppression walks detections by descending score, breaking ties by
lowest input row. A kept box suppresses later boxes only when intersection over union
(IoU) is strictly greater than `intersectionOverUnionThreshold`. Equality keeps the
later box. Near the cutoff the GPU recomputes areas from the original endpoints
with double-single arithmetic and compares the intersection area directly with the
threshold times the union area. This limits rounding errors when distinct boxes
have the same rounded width and height. The GPU builds a
pairwise bitmask and accumulates suppression from the kept rows. With
`suppression: 'linear'`, overlap at or above the threshold decays the score by
`1 - IoU`. With `suppression: 'gaussian'`, positive overlap decays it by
`exp(-IoU² / gaussianSigma)` with sigma 0.5 by default. Gaussian evaluates strong decay in log space to preserve representable adjusted
scores when the decay factor alone underflows. Both soft modes rerank after decay
and apply the inclusive `minimumScore` floor, which defaults to 0.001.

Allocate equally sized `output.ids` and `output.scores` views for the selected rows
and their original or adjusted scores. Read the first `output.status.count` rows.
`requiredCount` reports the full selection, `overflow` signals truncation, and
`invalidCount` counts rejected boxes. `complete` certifies usable parameters, zero
rejected boxes, and sufficient capacity. Unusable parameters give an empty selection.

`maximumBoxes` bounds both the input count and output capacity. It defaults to
1,024 for hard NMS or 256 for Soft-NMS. Coordinates must be zero or normal float32
values with magnitude at most 2^60. Each rounded span and the rounded area must be
at least 2^-126. Scores must be finite and soft-mode scores must be nonnegative.
The float64 CPU box computation can differ from the GPU near float32 rounding boundaries.

**Mask mode.** Set `mode: 'masks'` and supply a shared area-pixel `grid` with an
invertible affine. Each tile provides integer column and row offsets, dimensions,
a declared `instanceCount`, and a raw uint32 label band backed by a packed buffer
or sampled native texture. The grid affine governs tile placement. Background
uses `DEDUPLICATION_BACKGROUND` (`0xffffffff`). Nodata and validity omit observations.
Other observed labels outside the declared range contribute to `invalidCount`.

For a pair of tiles, IoU counts only cells in their overlap observed by both tiles.
An intersecting pair qualifies when its exact IoU exceeds the encoded float32
threshold. The GPU retains up to `pairCapacity` qualifying edges in lexicographic
global input-row order. Each union round reads a fixed snapshot of roots, combines
proposals by integer minimum, and then follows the resulting hooks. An instance's
global input row is its local label plus the declared counts of preceding tiles.

Allocate a uint32 `output.globalIds` and `output.mergedArea` row for each declared
instance. Each row gives its component's lowest global input row and the number of
distinct observed common-grid cells in that component, including cells outside match
windows. Conflicting components count shared cells independently. Unobserved
declared instances remain isolated with zero area.

Mask mode supports 16 tiles, 256 declared instances, 4,194,304 total tile cells and
32,640 retained pair slots. `maximumInstances` defaults to 256.
`maximumIterations` accepts 1–64 and defaults to 16. `iterationCount` includes the
no-change round that certifies convergence. An empty retained graph certifies with
zero rounds. `candidateOverflow` signals discarded edges, and
`iterationLimitReached` signals a budget exit before convergence. The result describes
the current forest. `complete` requires a usable threshold, zero invalid labels,
zero lost edges and convergence. All status destinations in both modes are
one-word uint32 views.

{/* lens:GPUInstanceDeduplication */}

{/* parameters: GPUInstanceDeduplication generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUInstanceDeduplication` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUInstanceDeduplication`.

- Packer: `getGPUInstanceDeduplicationParameterValues(options)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUInstanceDeduplicationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `intersectionOverUnionThreshold` | `number` | Strict for hard NMS and mask merging. Inclusive for linear Soft-NMS. |
| `minimumScore` (optional) | `number` | Inclusive soft-NMS score floor. Defaults to 0.001. Ignored by hard NMS and mask merging. |
| `gaussianSigma` (optional) | `number` | Positive normal float32 Gaussian decay scale. Defaults to 0.5. Only used by Gaussian NMS. |

{/* /parameters */}

#### `GPUInstanceDeduplicationOperation`

The named-resource GPU graph form constructs the box route with the declared
`boxCount` and `capacity`. It shares its input and output ports with the CPU graph form.

#### `CPUInstanceDeduplicationOperation`

The CPU graph form uses the same packed box inputs, class policy, modes and status
ports. IoU and score decay use float64 arithmetic before the selected scores are
written as float32.

#### `computeBoxInstanceDeduplicationOnCPU`

The standalone CPU box form accepts packed typed arrays and optional class policy,
suppression mode and output capacity. Capacity defaults to the score count. Only
the prefix below `count[0]` is live. The CPU forms support box counts beyond the GPU
limits subject to host memory and uint32 shape limits.

## Related pages

- [GPURaster analysis contributors](/docs/api/gpu-raster/operations-analysis)
- [luma.gl GPU Raster](https://luma.gl/docs/api-reference/experimental/gpu-raster)
