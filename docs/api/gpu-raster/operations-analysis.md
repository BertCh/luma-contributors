---
title: GPURaster analysis contributors
description: Zonal statistics, stretches, isolines, distance and cost surfaces, rasterization, change detection, and flow textures.
---


# GPURaster analysis contributors


## Overview

The `@luma-contributors/analysis/raster-analysis` entry point exports analysis contributors that build on the
operations in the other families: zonal statistics, contrast stretch, isolines, isobands and volume isosurfaces,
Euclidean distance fields, cost distance, polygon rasterization, raster joins, reclassification,
sampling and profiles, change detection, particle advection, streamlines, and line integral
convolution, and exact min/max pyramids. Each is an algorithm or workflow that declares resources and command nodes into a
caller-owned `GPUCommandGraph` through `getCommandNodes(graph)` (`GPUCommandNodeProducer`). It never
compiles, submits, encodes, or reads back.

Optional output views select which results are published. A reclassification can request just
`classCounts`, just `classes`, or just `reclassified`; raster joins can request `pointZones`
without counts, and cell statistics can request minimum without mean. These independent routes
use the same classification, join and statistics definitions as requests containing every output.

## When to use it

Use these contributors when a map analysis needs a finished, bounded result rather than a
building block, and when its per-frame inputs (levels, seeds, windows, thresholds) change without
recompiling.

- `GPUIsolines` and `GPUIsobands` extract several levels at once, order segments
  deterministically, and can stitch polylines or filled bands. Use `GPURasterContours` for a single
  level of raw marching-squares segments, and `GPUTerrainContours` (see
  [GPU Terrain](/docs/api/gpu-terrain)) for elevation levels with one overflow flag.
- `GPUVolumeIsosurface` extracts an indexed triangle mesh at one level of a regular 3D scalar grid.
- `GPUVolumeGradient` computes signed metric derivatives and validity on a regular 3D scalar grid.
- [`GPUMeshSignedDistanceField`](../gpu-spatial-analysis/operators-geometry.md#gpumeshsigneddistancefield)
  samples distance and winding from an indexed triangle mesh on a regular 3D grid.
- `GPUVolumeVoxelization` builds packed occupancy and density volumes from extruded polygons,
  triangle meshes or points.
- [`GPUVolumeOccupancyFusion`](#gpuvolumeoccupancyfusion) integrates depth or range rays into
  a persistent grid of free, occupied, and unobserved cells.
- [`GPUSemanticVoxelFusion`](#gpusemanticvoxelfusion) integrates features from calibrated depth
  frames into a persistent dense semantic volume.
- `GPUTensorFieldStreetTracing` turns a designed tensor field into separated street centerlines and a
  routable street network, with optional slope and water constraints.
- [`GPURasterMaskPolygons`](#gpurastermaskpolygons) traces cell-edge polygons from a categorical mask.
- [`GPURasterMaskPolygonSimplification`](../gpu-spatial-analysis/operators-geometry.md#gpurastermaskpolygonsimplification)
  simplifies shared boundaries in the polygonizer's live output.
- `GPURasterPredictionConfidence` maps classification confidence and ensemble disagreement and measures
  calibration against reference labels.
- [`GPULabelSurfaceNets`](./label-surface-nets.md) extracts shared triangle interfaces between labels in a 3D categorical grid.
- `GPURasterStretch` computes linear, percentile, and equalization stretches together with a colormap
  lookup and statistics row, using integer atomics only. Use `GPURasterContrast` for a
  calibrated, nodata-aware contrast or gamma that keeps the scalar domain, and `GPURasterHistogram`
  when you only need the histogram.
- `GPURasterWaveletTransform` separates approximation and detail bands and reconstructs a selected
  resolution of a dense integer raster.
- [`GPURasterTemporalWaveletTransform`](#gpurastertemporalwavelettransform) separates temporal
  approximation and detail frames and reconstructs a dense integer raster sequence.
- `GPURasterZonalStatistics` reduces a raster band over a pre-rasterized grid of zone IDs. Use
  `GPUZonalStatistics` from [GPU Spatial Analysis](/docs/api/gpu-spatial-analysis) when the input
  is points and polygon features instead of a raster.
- [`GPURasterZonalDistribution`](#gpurasterzonaldistribution) counts whole cells in per-zone
  histograms and computes the median and most frequent value for each dense zone ID.
- `GPUDistanceField` and `GPUCostDistance` are the Euclidean and friction-weighted surfaces. Use
  [GPU Network](/docs/api/gpu-network) reachability when travel follows a
  road network rather than a grid.

## Keep the georeference through composition

Keep the upstream raster container until alignment and units have been checked. A band wrapper
bounds storage but does not carry the entire grid into a bare-view consumer.

```ts
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand, makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
declare const allocation: import('@luma.gl/graph/api').GPUGraphDataView<'float32'>;
declare const second: GPURaster;
const grid = makeGPURasterMetadata({width: 2, height: 2, cellSize: 30, origin: [100, 200]});
const first = new GPURaster({metadata: grid, bands: [makeGPURasterBand(allocation, grid, {id: 'red'})]});
first.assertCompatibleWith(second); // Reject shifted or reversed grids before extracting bands.
const red = first.getBand('red');
const firstCenter = first.getPixelWorldPosition(0, 0); // [115, 185]
const logicalValues = makeGPURasterBand(allocation, grid).storage.values;
// Nonzero-offset example: allocation must cover at least eight float32 rows.
const offsetAllocation = graph.createDataView(allocation.buffer, {
  format: 'float32', byteOffset: allocation.byteOffset + 16, length: 4
});
const offsetValues = makeGPURasterBand(offsetAllocation, grid).storage.values;
// Both logical views have four rows; offsetValues retains the nonzero byteOffset, without copying.
```

Feed `logicalValues`, rather than spare allocation rows, to class breaks or other bare-view
consumers. With GDAL coefficients, the affine mapping is `[GT1, GT2, GT0, GT4, GT5, GT3]`.
With `makeGPURasterMetadata`, pass positive cell-size magnitudes and use `rowDirection` for Y.
Two 30 m grids shifted by one column have first centers `[115,185]` and `[145,185]`;
matching width and height alone does not establish alignment.

## Quick start

```ts
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUDistanceField,
  getGPUDistanceFieldParameterValues
} from '@luma-contributors/analysis/raster-analysis';
declare const grid: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['grid']>;
declare const seedPositions: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedPositions']>;
declare const seedCount: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedCount']>;
declare const seedMask: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedMask']>;
declare const distances: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['distances']>;
declare const allocation: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['allocation']>;
declare const withinDistance: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['withinDistance']>;

// Use the graph that already owns every supplied input and output view.
declare const graph: GPUCommandGraph;
const parameters = new GPUParameterBuffer(device, {id: 'df-parameters', format: 'float32', length: 8});

// `grid` is a `GPURasterMetadata` (see `makeGPURasterMetadata`). `seedPositions`, `seedCount`,
// `seedMask`, and the output views are graph views created on `graph`.
graph.add(new GPUDistanceField({
  grid, parameters: parameters.importToGraph(graph),
  seedPositions, seedCount, seedMask,
  output: {distances, allocation, withinDistance}
}));
const compiled = await graph.compileAsync(); // once

parameters.write(getGPUDistanceFieldParameterValues({maximumDistance: 500}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
```

`encode()` only records; submit with `device.submit()`. [Running contributors](../gpu-spatial-analysis/concepts.md#running-contributors)
covers `compileAsync()`, rebuilding without a stall, submission and why `parameters` is `undefined`.

## Conventions

- **One grid.** Grid contributors take `grid: GPURasterMetadata`; `makeGPURasterMetadata({width,
  height, cellSize, origin, rowDirection})` builds an axis-aligned area grid. Packers whose layout
  holds a cell size, extent or latitude band take the frame's grid as their second argument and
  read it from `grid.affine`, so it is never typed twice. `makeGPURasterBand(view, grid)` wraps an
  output view as the input band of the next contributor. Values and optional `validity` may have
  spare capacity: the helper borrows exactly `grid.width * grid.height` entries at each view's
  existing byte offset, without copying. Both views must be packed, cover the grid and belong to
  the same graph.
- **`parameters` in, `output` out.** The packed per-frame view is `parameters` (a second view of
  another format is `uint32Parameters`); outputs live in one `output` bag, the validity output is
  `validity` (an input row filter is `mask`), and one-row status words are in `output.status`.
- **Graph views in, graph views out.** Inputs and outputs are `GraphDataView`, `GraphVectorView`, or
  `GraphTextureView` objects created on the target graph. Outputs are always caller-owned; scratch
  storage is graph transients that die with `compiled.destroy()`. Contributors never compile, encode,
  submit, or read back.
- **Per-frame values never recompile.** Viewports, thresholds, radii, observer positions, budgets,
  and region shapes are read from storage views, usually a `GPUParameterBuffer` that the
  application rewrites with `write()`. Lengths, capacities, grid sizes, and which optional views
  exist are compile-time topology; each prop's TSDoc says which category it belongs to.
- **Bounded results report overflow on the GPU.** Compact ID lists use `GPUCompactOutput`
  (`ids` and a `status` with `count`, `overflow` and optional `requiredCount`). `status.count` is clamped
  to `ids.length` and can be an indirect draw instance count; `status.overflow` is rewritten every
  encoding.
- **Stable IDs.** Result IDs are the caller's `sourceIds[row]` (or tile IDs) when given and zero-based
  rows otherwise. Node and transient IDs are `${id}-<step>`, so two instances in one graph need
  different `id` props.
- **Shared contracts.** Four shapes mean the same on every analysis page:
  - **Status.** Every GPU-written status word sits in the `status` member of the bag that owns it:
    `output.status.overflow`, `output.status.converged`, and `output.status.code` for model fits.
  - **Grid.** Raster and terrain contributors take `grid: GPURasterMetadata`, and their packers read
    the cell size from it (see [GPU Terrain conventions](../gpu-terrain/concepts.md#conventions)).
  - **Network.** Network contributors take `topology: GPUNetworkTopology` (`offsets`, `neighbors`,
    `weights`, optional `nodePositions`). Its CSR part can be passed as `GPUSpatialWeights` (see
    [GPU Network conventions](../gpu-network/concepts.md#conventions)).
  - **Polygons.** Polygons use the four-level `GPUPolygonGeometryPort`: `kind: 'polygons'`,
    `positions`, `featureOffsets`, `polygonOffsets` and `ringOffsets`. Contributors with a single
    geometry take the same fields flat, without `kind` (`GPUPolygonGeometryFields`). See
    [Shared ports](../gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning).
- **Extent-local coordinates.** Positions, extents, seeds, sample points, and output vertices are
  float32, whose ulp is 0.5 m at a UTM northing of 4.6e6 m and 2 m at 2e7 m in EPSG:3857. The
  parameter packers of `GPUDistanceField`, `GPUIsolines`, `GPUIsobands` (and `GPUIsobandRings`),
  `GPURasterSampling`, and `GPURasterProfile` take an optional float64 `localOrigin`: they subtract
  it from the extent or grid origin in float64, seeds, points, and line vertices are uploaded
  relative to it, and contour, band, and sample-position outputs come back relative to it. Add it
  back on the CPU or as the layer's coordinate origin. With the raster or tile corner as origin,
  positions keep about `1.2e-7` of their distance from it (a 2.5 m UTM raster places contour
  vertices within 0.02 mm of a float64 reference, against 0.34 m with absolute coordinates). The
  default `[0, 0]` keeps absolute coordinates. `GPUPolygonRasterization` follows the same rule
  with caller-subtracted coordinates.
- **Row direction.** Grid-based sampling, profiles, distance, cost, rasterization,
  reprojection, contours and fractional coverage follow `grid.affine`. Flow placements are outer-corner
  origins plus signed cell steps, not bounds. A north-up FlowMap preserves row order with
  a top-edge origin, passed as `fieldPlacement: {origin: [100, 220], cellSize: [10, -10]}`. A positive Y step instead needs
  reversed rows and the bottom-edge origin `[100, 200]` for this two-row grid. In both cases `v`
  means velocity toward larger world y.
- **Missing samples.** Calibrated `GPURasterBand` inputs compare raw nodata and the raw validity
  mask before scale/offset, then reject nonfinite calibrated values. Legacy bare-view contracts
  must be checked separately: sampling and profiles reject both infinities and NaN; stretch's
  bare-view path excludes NaN and its sentinel but can retain infinities under an explicit
  finite domain in application (statistics still exclude them). Isolines/isobands reject
  infinities; legacy map-algebra views use NaN/sentinel rules and can retain infinities.
  Do not infer that every legacy view has the calibrated band's missingness rule.
- **One import per buffer.** Import a buffer once (for example with `graph.importGPUData()` or
  `GPUParameterBuffer.importToGraph()`) and pass the returned view to every contributor that reads
  it, so the graph tracks hazards on one logical handle.

## `GPUCostDistance` and `GPUCostDistancePath`

`GPUCostDistance`: With continuation, settledAt stores cumulative last-decrease rounds across
resumed submissions. Explicit or automatic restart clears it together with costs/state; removing all
sources restarts the result.

Completed cost surfaces are deterministic. `iterationCount` and `settledAt` are scheduling
diagnostics: a workgroup can read a neighboring tile's writes during the same round. Equal inputs
can therefore take different numbers of rounds, and a fixed budget can converge on one execution
but truncate another. `iterationCount` includes the first unchanged round and is bounded by
`maximumIterations` per submission (cumulatively by submissions × `maximumIterations` with
continuation). Poll `converged`; do not use count equality or a recorded settling stamp to certify
completion. Directional sweeps accelerate many corridors but do not guarantee fewer rounds than
every possible plain-pass schedule.

`CPUCostDistanceOperation` and `computeCostDistanceOnCPU` honor explicit cost and tie budgets using
16×16 tiled rounds, 32 synchronous inner updates per tile, round-start snapshots across tiles,
and ordered writes within each directional sweep line. The unchanged certification round consumes
budget. Cost exhaustion publishes NaN on every passable cell and unresolved links/bands/counts;
tie exhaustion leaves certified costs intact and reports convergence 0, with unresolved links where
tie levels were not reached. The operation runs the tie phase only when back-links are requested.
Without an explicit cost budget, CPU costs still use float64 Dijkstra and its diagnostics remain
minimum path hops; with an explicit cost budget, count/stamps describe its tiled rounds. CPU and GPU
round counts need not match, since their visibility choices differ. Float64 CPU costs are rounded
once at output; the existing relative cost tolerance remains 3e-5.

Cost units are distance units times friction units. CRS metadata alone does not select ground
conversion: for an EPSG:4326 grid, explicitly select `cellSizeMode: 'geographic'` on the
contributor, and pass the same geographic grid to its packer. Two adjacent one-degree equatorial cells with unit friction and
source cell 0 give `[0,1]` in default uniform mode versus `[0,111319.4921875]` in geographic
mode (float32 meters). A projected 10 m row with friction `[1,3,1]` gives `[0,20,40]`, since
each step costs 10 times the mean endpoint friction. Metres times seconds/metre yields seconds.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUCostDistance, getGPUCostDistanceParameterValues} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
declare const friction: ConstructorParameters<typeof GPUCostDistance>[0]['friction'];
declare const sources: NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['sources']>;
declare const costs: NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['output']['costs']>;
const geographicGrid: GPURasterMetadata = {
  width: 2, height: 1, affine: [1, 0, 0, 0, -1, .5],
  pixelInterpretation: 'area', coordinateReferenceSystem: {authority: 'EPSG:4326'}
};
const parameters = new GPUParameterBuffer(device, {
  id: 'geographic-cost-parameters', format: 'float32', length: 8,
  values: getGPUCostDistanceParameterValues({}, geographicGrid)
});
graph.add(new GPUCostDistance({
  grid: geographicGrid, cellSizeMode: 'geographic',
  friction, sources, parameters: parameters.importToGraph(graph), output: {costs}
}));
// Unit friction [1,1], source row [0] gives float32 costs [0,111319.4921875].
```

`cellSizeMode` selects the contributor's kernel; it is not a setting accepted by
`getGPUCostDistanceParameterValues`. The grid argument supplies its cell sizes and latitude band.


Accumulated cost surface over a friction raster from per-frame source cells, a source mask, or
both: 8-connected moves cost ground distance times mean friction, invalid or negative friction is
a barrier, and a per-frame cost limit, isoline-ready bands with counts, and D8 back-links are
optional. Relaxation runs in 16x16 workgroup tiles with workgroup-memory repeats and per-tile
activity, gated on the GPU like `GPUNetworkReachability`. `GPUCostDistancePath` walks the
back-links from a per-frame target into a compact cell list. The cost surface feeds
`GPUTerrainContours` directly for isolines. Both take a `grid` and write into an `output` bag
(`costs`, `backLinks`, `bands`, `bandCounts` and `status` for `GPUCostDistance`; `path` and
`status` for `GPUCostDistancePath`). The grid supplies the width, height, cell size and latitude
band, and the packer takes it as its second argument. The move lengths are `hypot(a, d)` along a
row, `hypot(b, e)` along a column and the root of the sum of their squares on a diagonal, which
needs perpendicular pixel axes: axis-aligned and rotated grids are accepted, and a sheared affine
(`a * b + d * e` not zero) throws at construction and in the packer, because its two diagonals
have different lengths.

When `maximumIterations` stops the relaxation before a fixpoint, passable costs are NaN and bands
and band counts are `GPU_COST_DISTANCE_UNRESOLVED`, so a truncated surface never reads as a
converged one. Every relaxation round shares one pipeline per pass variant: its gate-group position is a GPU
word, not WGSL text.

```ts
import {makeGPURasterMetadata, GPUCostDistance, GPUCostDistancePath, getGPUCostDistanceParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const width: number;
declare const height: number;
declare const friction: NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['friction']>;
declare const parameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const sources: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'uint32'>;
declare const costs: NonNullable<NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['output']>['costs']>;
declare const backLinks: NonNullable<NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['output']>['backLinks']>;
declare const converged: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCostDistance>[0]['output']>['status']>['converged']>;
declare const target: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'uint32'>;
declare const output: NonNullable<ConstructorParameters<typeof GPUCostDistancePath>[0]['output']['path']>;
const grid = makeGPURasterMetadata({width, height, cellSize: 10});
graph.add(new GPUCostDistance({
  grid, friction, parameters: parameters.importToGraph(graph),
  sources: sources.importToGraph(graph), maximumIterations: 512,
  output: {costs, backLinks, status: {converged}}
}));
graph.add(new GPUCostDistancePath({
  grid, backLinks, target: target.importToGraph(graph), output: {path: output}
}));
parameters.write(getGPUCostDistanceParameterValues({costLimit: 5000}, grid));
```

`frictionParameters` (a `GraphDataView` of `[scale, offset]`, per frame; its presence is compile-time)
applies `friction = value * scale + offset` on top of the band's own calibration, so a friction slider is a
buffer write. Results that are negative or non-finite are impassable. Relaxation uses one gate node per four
rounds, so the unrolled loop has about a third fewer nodes (271 to 189 in the explorer, converging after 43
of 128 iterations).

Back-links across zero-friction plateaus come from a second, tie-level relaxation. It now defaults to
`maximumTieIterations = maximumIterations` (it was 8) and uses the cost phase's schedule, with directional tile
sweeps after `sweepAfterIteration`, so long or winding plateaus resolve. A link that a budget cut short
is `GPU_COST_DISTANCE_UNRESOLVED` (`0xfffffffe`), never 0, because 0 would claim a source. That covers
every passable cell when the cost relaxation stops at `maximumIterations`, and plateau cells whose tie
level did not converge. `GPUCostDistancePath` returns an empty path when the walk meets an unresolved
link, and sets its optional one-row `output.status.iterationLimitReached`. It also returns an empty path for
links that do not form a valid forest (an invalid code, a link off the grid or into an unreached
cell, a cycle), so every nonempty result follows a validated target-to-source walk. When path
capacity is short, it publishes the prefix that fits and sets `output.path.status.overflow`.
The inherited optional compact `output.path.status.candidateOverflow` is always zero: path
extraction has no bounded candidate search. It is independent of final path-capacity overflow
and of `output.status.iterationLimitReached`, and is rewritten when supplied, including when
`requiredCount` is omitted. It must be a packed one-row `uint32` view belonging to the target
graph, with no writable overlap with the path IDs, other outputs or inputs.
Disjoint ranges may share a buffer across separate nodes: for example, back-links at bytes
`[0,12)` and candidate overflow at `[256,260)` are legal because the walk reads the former and
the publisher writes the latter. Read-only and writable views sharing a physical buffer in the
same dispatch remain invalid.
The contributor captures its view bindings and grid metadata at construction. Replacing a nested
path/status property afterward does not redirect the walk or publisher; buffer contents remain
the per-frame inputs.
`GPUCostDistancePathOperation` and `CPUCostDistancePathOperation` accept independent optional
`output.path.status.requiredCount` and `candidateOverflow` graph value names. The first reports
the full validated walk length, even when capacity truncates its prefix; the second reports zero
because path extraction does not search candidates. Omitting either name omits that output from
the operation contract. `computeCostDistancePathOnCPU` also returns `candidateOverflow: [0]`.

`maximumIterations` defaults to 512. After `sweepAfterIteration` iterations (default 96) relaxation adds
directional tile sweeps that carry a front along a whole row or column of tiles, so long corridors and
spirals converge in far fewer iterations; open terrain converges before the switch. Pass
`sweepAfterIteration >= maximumIterations` for plain tiled passes only.

`continuation: {state, values}` (opt-in) spreads one relaxation over several submissions instead of
unrolling every round: `maximumIterations` then defaults to 64 and is the budget of one execution.
`state` is a zero-filled imported `uint32` buffer of `getGPURasterRelaxationContinuationStateLength(grid)`
words and `values` an imported `float32` per-cell buffer (neither can be a graph transient, which the
planner may alias). An execution resumes the previous one when that stopped unconverged, skipping
initialization and seeding; after a converged run, or after the caller writes a nonzero value at
element `GPU_RASTER_RELAXATION_RESTART_WORD` of `state` (the GPU clears it), it starts from scratch.
Set the restart word whenever an input changes. `output.status` is cumulative, the sweep schedule
follows the cumulative count, and `output.costs` stays NaN for passable cells until the converging
execution. Poll `converged` and submit again until it is 1. Not supported with `output.backLinks`.

`maximumIterations` accepts 1 to 1,024 rounds per execution. Cost relaxation uses
256-invocation workgroups and checks the shared gate after groups of up to four rounds. Rounds
remaining in the group can still dispatch after the first unchanged round. Closing the gate
suppresses all later relaxation groups in that execution.

With continuation, the gate compares the cumulative count against the absolute limit for the
current submission, computed by adding `maximumIterations` to the starting count. Construction
rejects graph transients for `continuation.state`, `continuation.values` and `output.settledAt`
when supplied.

Back-links are cycle-safe across zero-cost plateaus: a cell links to its strictly cheaper tight
neighbor or, when it was reached only across zero-cost moves, to the equal-cost neighbor one tie
level closer to a strict entry or a source. The tie phase runs only when `output.backLinks` is
requested and takes up to `maximumTieIterations` (default `maximumIterations`) extra gated
iterations; `output.status.converged` is 0 if either phase was truncated. The isochrone breaks are
the per-frame `costBreaks` input, required exactly when `output.bands` or `output.bandCounts` is given.

Generated transient IDs are prefixed with the contributor `id`, for example `<id>-total`. If one
collides with a caller resource, the error names the contributor and the generated ID.

| Output | Type | Description |
|---|---|---|
| `output.settledAt` (optional) | `GraphDataView<'uint32'>` | Packed, one value per cell: the 1-based gated relaxation round in which its cost last decreased; 0 for sources and cells whose cost never decreased. Visualizes a run's propagation wavefront; stamps depend on scheduling. Adds one store per improved cell; omit in production. Must be distinct from inputs and other outputs. With `continuation`, import it from a caller-owned buffer; stamps are cumulative and clear on restart. |

#### `GPUCostDistance`

With continuation, settledAt stores cumulative last-decrease rounds across resumed submissions.
Explicit or automatic restart clears it together with costs/state; removing all sources restarts the
result.

Relaxes accumulated travel cost outward from a source cell over a friction raster until no cell improves.

::lens{scenario=gpu-raster.cost-distance rung=result caption="Accumulated cost from Greenville; water is impassable and stays unreached."}

##### Incremental repair

Pass `repair` to `GPUCostDistance` to reuse a converged D8 cost field after a bounded edit to
friction or validity. The optional input takes three packed graph views.

| Field | Type | Contents |
|---|---|---|
| `previousCosts` | `GraphDataView<'float32'>` | One previously published cost per cell. |
| `previousConverged` | `GraphDataView<'uint32'>` | The preceding solve's one-word `output.status.converged` certificate. Reuse requires `1`. |
| `editBounds` | `GraphDataView<'uint32'>` | Four words `[column, row, width, height]` describing a half-open rectangle in native raster order. An in-bounds rectangle with either extent zero represents an unchanged field. |

Keep the device, grid, `cellSizeMode`, source inputs and cost settings the same. Enclose every
change to effective friction or validity in `editBounds`, including changes from calibration.
Use separate buffers for the repair inputs and `output.costs`, and keep the repair views disjoint
from writable outputs. To chain submissions, publish `output.costs` and `output.status.converged`
to persistent caller-owned buffers and import them as the next repair's prior inputs. To replay a
compiled graph, update the contents of its bound input buffers between submissions. Supply at most
one of `repair` and `continuation`.

Repair conservatively clears potential dependents by propagating from edited cells across finite,
nondecreasing previous cost labels. This includes equal labels when positive moves round back to
the previous float32 cost. The regular cost relaxation starts at edited and cleared tiles and
seeds sources that the edit made passable. Unchanged, reused labels have `settledAt = 0`.
`iterationCount` counts the new cost relaxation rounds. The regular back-link and band stages
consume the new field. Full and repaired GPU solves use the same legacy four-ULP relative
tightness tolerance for back-links. A tight move from a lower-cost neighbor takes precedence
over a source root, even if the recomputed move exceeds the surviving seed by one float32 word.

Invalidation and the new cost relaxation each have their own `maximumIterations` budget
(1–1024, default 512). When back-links are requested, tie relaxation has a separate
`maximumTieIterations` budget (1–1024, defaulting to `maximumIterations`). An uncertified prior
field, out-of-grid bounds, nonpositive or nonfinite cell sizes, or an exhausted invalidation
budget triggers a full solve within the cost budget. In `geographic` mode, reuse also requires
both packed latitude edges to be finite and within ±89.95°. This leaves a margin for float32
interpolation and cosine error. If the new cost solve exhausts its budget, passable cells publish
NaN costs and requested back-links publish `GPU_COST_DISTANCE_UNRESOLVED` for those cells.
Check `output.status.converged` before consuming the result as a completed field.

The repair graph adds one float32 scratch word per cell and tile activity and gate state.
Device binding limits and the shared per-contributor budget of 32,768 command nodes still apply.

{/* parameters: GPUCostDistance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUCostDistance` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUCostDistance`.

- Packer: `getGPUCostDistanceParameterValues(settings, grid)`, writes `GPU_COST_DISTANCE_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUCostDistanceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `costLimit` (optional) | `number` | Candidate costs above this value stay unreached. Defaults to `Infinity`. |

{/* /parameters */}

#### How it computes

{/* lens:GPUCostDistance */}

::lens{scenario=gpu-raster.cost-distance rung=datum datum=2157 caption="One cell and its eight neighbours: ground length times mean friction, then the minimum."}
::lens{scenario=gpu-raster.cost-distance rung=formula caption="Least accumulated cost over eight-connected moves, written as a fixpoint of the relaxation."}
::lens{scenario=gpu-raster.cost-distance rung=iterations caption="The cost surface at key rounds; later gates skip work once nothing improves."}
::lens{scenario=gpu-raster.cost-distance rung=kernel caption="Tiled relaxation: each 16×16 tile repeats the update in workgroup memory."}
::lens{scenario=gpu-raster.cost-distance rung=graph caption="Friction preparation, seeding, gated relaxation rounds and the finalize node."}

#### `GPUCostDistancePath`

Walks D8 back-links from each target cell to the source and lists the least-cost route cell by cell.
Only grids with at most 256 total grid cells use the reference walk
(`MAXIMUM_COST_DISTANCE_PATH_REFERENCE_CELLS = 256`). Larger grids use parallel pointer doubling
and prefix expansion, with six uint32 scratch planes: 24 bytes per cell total (4 bytes per cell
in each plane).
On either route, read only `output.path.ids[0..count)`, where `count` is the word in
`output.path.status.count` and is the exclusive upper bound. Allocation tails are unspecified.
Both cost-path operation forms capture inherited declared path/status names at construction and
reject colliding destinations. With capacity 2 and a full path `2 → 1 → 0`, named outputs receive
IDs `[2, 1]`, count 2, overflow 1, optional requiredCount 3 and optional candidateOverflow 0.
The separate `output.status` carries optional `iterationLimitReached`.

::lens{scenario=gpu-raster.cost-distance-path rung=result caption="Three least-cost routes from the Greenville source to tree-cover targets."}

#### How it computes

{/* lens:GPUCostDistancePath */}

The linked recording archive records an earlier implementation with serial `walk-0-walk`,
`walk-1-walk` and `walk-2-walk` nodes. Its kernel capture predates the parallel route described
above; the scenario needs recapture to show the current larger-grid extraction.

::lens{scenario=gpu-raster.cost-distance-path rung=datum datum=2930 caption="Follow one target cell by cell through its back-links until the walk reaches the source."}
::lens{scenario=gpu-raster.cost-distance-path rung=iterations caption="Cost relaxation rounds that produce the back-links the walk reads."}
::lens{scenario=gpu-raster.cost-distance-path rung=kernel caption="Grids above 256 total cells use parallel pointer doubling and prefix expansion; smaller grids use a reference walk."}
::lens{scenario=gpu-raster.cost-distance-path rung=graph caption="Cost distance with back-links feeds three path extractions; a count-derived row mask bounds each membership histogram."}

## `GPUSplineTrajectoryFit`

Import `GPUSplineTrajectoryFit` from `@luma-contributors/analysis/raster-analysis` and add it with
`graph.add(new GPUSplineTrajectoryFit(props))`. It refines the interior controls of one clamped,
open-uniform cubic B-spline. The first and last caller-supplied controls give the fixed endpoints
and must lie inside the cell-center rectangle. Interior controls are projected into that rectangle
at initialization and after each update.

Supply a planar, axis-aligned affine grid with uniform cell size mode and at least two cells per
axis. The raster can contain at most 4,194,304 cells. Grid placement, controls, clearance and
tolerance use the same native linear units. If you supply `localOrigin`, express the controls in
that local frame. The packed cell-center coordinates must have magnitude at most 65,536. On each
axis the absolute derived cell step must be between `max(2^-8, maxAbsCenter * 2^-20)` and 65,536,
where `maxAbsCenter` is the larger magnitude of that axis's two packed cell-center bounds.

Wrap the row-major clearance values as an identity-calibrated packed `float32` buffer band. A
`GPUDistanceField` distances output can be borrowed directly. For `GPUSignedDistanceField`, carry
through `output.validity` as band validity and `output.status.complete` as
`clearanceStatus.complete`. A cell lookup requires four valid, finite corners with magnitudes at
most 65,536. Use the validity mask or nonfinite values for no-data and omit the band's
`noDataValue`. The fitter reads its input views and writes disjoint, caller-owned outputs.

Use `getGPUSplineTrajectoryFitParameterValues(settings, grid)` to fill the eight-word
`GPUParameterBuffer<'float32'>`. The first four words are the first and last cell centers,
each calculated independently in float64 before rounding to float32. The shader derives signed
steps from these bounds and the declared dimensions. The last four words are `minimumClearance`
(`2^-20` through 65,536), `smoothnessWeight` (0 through 4096), `stepSize` (`2^-20` through 16)
and `tolerance` (0 through 65,536). Use the packer on replay to change affine placement or
objective settings while keeping dimensions, pixel interpretation, control count, view layouts,
sampling budget and iteration budget fixed. Repack buffers created with the earlier layout.

Use 4–32 packed `float32x2` controls, 1–16 equal sample intervals per knot span and 0–128
projected-gradient updates. The defaults are 8 intervals and 64 updates. A four-control fit
with a positive update budget requires at least two intervals to observe an interior point.
For `N` controls, the fit writes `(N - 3) * samplesPerSpan + 1` sample rows, including both
endpoints, at equal steps in normalized `t` from 0 to 1. Outputs are the fitted controls,
sampled positions, first and second derivatives with respect to `t`, nonnegative clearance
deficits and per-sample validity. A sample without clearance has validity 0 and a NaN deficit.

The solver minimizes the sampled mean of
`(max(0, minimumClearance - clearance(P))² + smoothnessWeight * |d²P/ds²|²) / 2`,
where `s = (N - 3) * t`. No-data samples contribute only the smoothness term. The step is fixed
and the local result depends on the starting curve and settings. A zero update budget publishes
the projected seed. Malformed parameter words, unusable controls or endpoints, and an incomplete
supplied clearance field make the fit unusable, clear sample validity and write NaN curve outputs.

Allocate six one-row `uint32` status views. `iterationCount` counts updates. `converged` reports
projected movement within tolerance, and `iterationLimitReached` reports a usable fit that spent
its budget without meeting that test. For each sample interval, a cubic Bézier control hull
bounds a raster rectangle. The interval is unresolved if its rectangle spans more than 4 by 4
bilinear cells, if support is missing or if a clearance lower bound fails. A tile whose four
valid stored corners meet the threshold passes directly. Other tiles require the minimum of
the bilinear interpolant over the intersected rectangle to pass after subtracting a float32
arithmetic allowance. An interval can therefore count toward `unresolvedCount` even when
all its sampled deficits round to zero.

`complete = 1` means every interval passed the raster check, independently of optimizer
convergence. `approximation = 1` describes the float32 and raster-model limits. Physical
clearance depends on the supplied raster, its construction and its resolution.

#### How it computes

{/* lens:GPUSplineTrajectoryFit */}

Computation lens coverage is pending (PP-MP-02).

{/* parameters: GPUSplineTrajectoryFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSplineTrajectoryFit` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUSplineTrajectoryFit`.

- Packer: `getGPUSplineTrajectoryFitParameterValues(settings, grid)`, writes `GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterContextOptions['grid']`)

Parameter-buffer settings packed by `getGPUSplineTrajectoryFitParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | - |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 world origin subtracted before georeference words are rounded to float32. |
| `minimumClearance` | `number` | Positive required clearance, in the grid's native linear units. |
| `smoothnessWeight` (optional) | `number` | Weight on squared acceleration in knot-span parameter units. Defaults to 0.1. |
| `stepSize` (optional) | `number` | Fixed projected-gradient step size. Defaults to 0.125. |
| `tolerance` (optional) | `number` | Maximum movement of any control for convergence, in native units. Defaults to 1e-4. |

{/* /parameters */}

## `GPURasterTravelTime`

Use `GPURasterTravelTime` from `@luma-contributors/analysis/raster-analysis` to estimate arrival
times from one or more seed cell centers.
Set `mediumKind: 'speed'` (default) for distance per time, or `'slowness'` for time per
distance. In `geographic` and `web-mercator` modes the ground distance unit is meters.
In `uniform` mode use the distance unit of the grid. The raster medium honors band validity,
raw no-data, scale and offset. A nonzero seed mask is used where the calibrated medium and the
cell's axial time steps are positive and finite.

Pack the parameters with `getGPURasterTravelTimeParameterValues({cellSizeMode, convergenceTolerance}, grid)`
and upload them through a `GPUParameterBuffer<'float32'>` of length
`GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH`. The layout is
`[cellSizeX, cellSizeY, northEdge, southEdge, convergenceTolerance, cellSizeModeCode]`.
Use the graph's mode on every repack. The packer checks each replacement affine for
orthogonal axes and requires axis alignment in `geographic` and `web-mercator` modes.
The encoded code is 0 for uniform, 1 for geographic, and 2 for Web Mercator. A code mismatch
leaves all cells invalid. Update the same buffer to change spacing or tolerance. Changing
the grid shape, band metadata, mode, or iteration budget requires a new graph.

Pass the contributor to `graph.add` with the packed `seedMask`, parameter view and output
views. Each submission starts from the current seed mask and medium. With a nonzero sweep
budget on a uniform grid, initialization gives a seed's first diagonal neighbor its straight-line
travel time when the four cells in that 2 × 2 block share the same valid, passable medium.
Sweeps use four axial neighbors. If both axis minima are causally usable, their upwind gradients
enter a quadratic update. This gives a grid approximation of the isotropic Eikonal equation without D8 diagonal
edge costs. `GPUCostDistance` instead accumulates edge costs on an eight-neighbor graph. The
Eikonal solver can better approximate oblique straight-line arrivals at constant speed, with
first-order grid error near a point seed and at medium discontinuities.

A sweep updates both checkerboard colors. `converged` is 1 after a sweep discovers no cells
and no time decreases by more than the absolute tolerance. Zero tolerance (the default) targets
a float32 fixed point. A positive tolerance bounds the observed decrease per update, with no
guarantee on global error. Use a finite, nonnegative tolerance. Invalid values written directly
to the parameter buffer are treated as zero. Later sweeps are suppressed by indirect dispatch
on the GPU. Use `iterationLimitReached` to distinguish a tentative budget exit. A zero budget
publishes only seeds and sets the limit flag. `iterationCount` includes the convergence-checking
sweep when supplied.

The sweep budget defaults to 128 and accepts 0 through
`GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS` (1024). Each scratch view uses four bytes per cell
and must fit in one storage binding and backing buffer. A medium that needs conversion also
requires 8 × 8 workgroups. Each grid dimension must be at most eight times the device's
maximum number of compute workgroups per dimension. A packed float32 medium with validity
and no calibration or no-data value can be used directly. A nonzero budget requires 256
invocations per workgroup along X. The graph declares at most
`5 + maximumIterations * (4 + levels)` commands, where `levels` is the number of 256-way
reduction levels.

`travelTimes` is zero at usable seeds and NaN at barriers and still-unreached cells, with
corresponding `validity` of 1 and 0. Finite tentative times still have validity 1. Inputs or
cell steps outside usable float32 range are barriers. Speed conversion uses scaled division for
extreme speed values to preserve representable axial time steps. The two-axis solve scales
extreme step ratios before division so that a representable update survives even when a one-axis
update exceeds float32. Overflowed arrivals remain unreached.
An update rounds its arrival to float32. Small increments can vanish repeatedly when they
are below the rounding threshold at a large accumulated time. For example, 1024 steps of 0.75
added individually after a time of 16,777,216 can all round away, even though 16,777,984 is a
representable final answer. The convergence flag indicates a fixed point of the rounded
updates at zero tolerance.

Inputs and outputs use separate physical buffers with storage usage. Use one graph handle
per writable physical buffer. Writable views must have disjoint logical ranges, and views
written in the same dispatch must have disjoint aligned binding ranges.
The solver works on a single raster and assumes scalar isotropic speed. Direction-dependent
anisotropy is outside the API.

{/* lens:GPURasterTravelTime */}

### `GPURasterTravelTimeOperation`

Use `GPURasterTravelTimeOperation` with logical graph values. Bind the buffer raster as
`medium.storage.values`, and optionally bind `medium.validity`. Supply value names for
`seedMask`, `parameters`, `output.travelTimes`, `output.validity` and the requested status
fields. The adapter lowers to `GPURasterTravelTime` and uses the same parameter layout,
output lengths and sweep budget.

{/* parameters: GPURasterTravelTime generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterTravelTime` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterTravelTime`.

- Packer: `getGPURasterTravelTimeParameterValues(settings, grid)`, writes `GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterTravelTimeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `convergenceTolerance` (optional) | `number` | Absolute time decrease allowed in a converged sweep. Defaults to zero (float32 fixed point). |
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | Must match the contributor's compiled cellSizeMode. Defaults to uniform. |

{/* /parameters */}

## `GPUCrowdSimulation`

Import `GPUCrowdSimulation` from `@luma-contributors/analysis/raster-analysis` and call
`graph.add(new GPUCrowdSimulation(props))`. Supply one packed `float32x2` row per agent
in `positions`, `velocities` and `goals`. Use the same planar native coordinate frame for
the agents and the axis-aligned square raster grid. The affine supplies signed cell spacing and
raster order. Both area and point pixel interpretations are supported. Explicit WKT and PROJJSON
must describe planar coordinates. When the agent frame and raster both name a CRS, the normalized
identifiers must agree. A bare unrecognized CRS identifier relies on the caller's planar
declaration. Use a nearby origin to retain float32 subcell precision.

Supply a packed uint32 `passability` band with nonzero open values. For one shared field,
supply a packed float32 `navigation` band with nonnegative costs. Both bands use identity
calibration. A zero validity flag in either band, zero passability, or a negative or nonfinite
cost closes the cell. To use [`GPURasterTravelTime`](#gpurastertraveltime), assess its convergence
and wrap its `output.travelTimes` and `output.validity` as the navigation band on the same grid.
Supply costs that steer the agents toward their goals.

Pack eleven float32 words into a `GPUParameterBuffer` with
`getGPUCrowdSimulationParameterValues(options, grid)`. Use the same construction grid for every
pack. The GPU checks the packed affine on replay. `timeStep` is in seconds and `freeSpeed` in
native distance units per second. Their product may move an agent at most half a cell per step.
`interactionRadius` and `arrivalTolerance` are each bounded by one cell width. Update the uploaded
agent rows, bands or parameter record between encodings. View bindings and shapes, band metadata,
the grid and `maximumSteps` are fixed at construction. Each encoding starts from the supplied
initial state.

Steering uses the steepest downhill difference on each raster axis, favoring the smaller raster
index along that axis on a tie. In the goal cell, the agent steers directly toward its goal.
Preferred speed is `freeSpeed × max(0, 1 − density/jamDensity)`. Density is live occupancy divided
by native cell area. Nearby agents add an outward speed correction that decays linearly to zero
at the interaction radius. Coincident agents use opposite column directions by row order. The
velocity relaxes toward the combined steering velocity and is capped at free speed. At a wall,
movement follows its reachable prefix and can slide along an open axis. Arrivals along either
portion of the move stop immediately and leave subsequent density and neighbor calculations.

The GPU counts all live agents for density. Its published grid index gathers neighbors from up to
nine buckets. For forces it visits the lowest 32 agent row IDs in each bucket in ascending order.
Agent row ordering and integer occupancy are deterministic. Float32 trajectories can vary across
GPU implementations. The representable position used for publication also serves wall checks and
occupancy, and a bounded refinement keeps a rounded endpoint on the reachable side of a wall.

| Field | Format and length | Meaning |
| --- | --- | --- |
| `output.positions`, `output.velocities` | `float32x2`, one per agent | Final position and velocity in input row order. Invalid rows contain NaNs. |
| `output.validity`, `output.arrived` | `uint32`, one per agent | Valid and arrived flags. Invalid rows clear both. |
| `output.arrivalCount` | `uint32`, one row | Total arrivals, including agents already within tolerance before stepping. |
| `output.density.values`, `output.density.validity` | `float32` and `uint32`, one per raster cell | Live agents per square native unit in affine order. Closed cells have NaN density and zero validity. |
| `output.status.stepCount` | `uint32`, one row | Time steps executed. Work stops early when no live agents remain. |
| `output.status.invalidCount`, `output.status.unresolvedCount` | `uint32`, one row each | Counts of rejected agents and of valid agents still waiting or moving. |
| `output.status.candidateOverflow` | `uint32`, one row | A visited bucket exceeded the force gather budget. |
| `output.status.complete` | `uint32`, one row | The fixed-horizon result had valid controls and no rejected agents or candidate loss. Valid agents can remain en route. |
| `output.status.approximation` | `uint32`, one row | One when the control record is valid, reflecting the approximate force model. |

Use separate caller-owned buffers for the outputs. Zero steps classify and count the initial
positions. A rejected parameter record clears `stepCount`, `arrivalCount` and `complete` and
invalidates agent and density outputs. The supported horizon is 0–16 steps for up to 65,535
agents and at most 1,048,576 grid cells. Each axis supports up to 4,096 cells, with cell widths
from 2⁻¹² to 2²⁰ native units and device storage limits also applying. The local force model
can stall on a flat or inconsistent field. Walls constrain agent centers, and the model can
leave agents overlapping.

### Navigation fields by destination

For per-agent field selection, supply
`navigation: {kind: 'destination-stack', count, agentDestinationRows, values, validity}`.
Pack one zero-based `uint32` field row per agent in `agentDestinationRows`. Pack each
complete grid in affine cell order in `values` (unscaled `float32` costs) and optional
`validity` (`uint32` flags). With `cellCount = grid.width * grid.height`, both views use
`destinationRow * cellCount + cell` and contain exactly `count * cellCount` samples.
The shared passability views each contain `cellCount` samples. Zero validity, zero
passability, or a negative or nonfinite cost closes the corresponding cell for that field.

The selected field and shared passability determine whether start and goal cells are valid
and where the agent can steer or cross. A mapping row outside `[0, count)` rejects the
agent. Its output position and velocity are NaNs, its validity and arrival flags are zero,
it contributes to `output.status.invalidCount`, and `output.status.complete` is zero.
All moving agents share density and neighbor queries across destinations. A cell has valid
density when the controls are valid, the shared passability band permits travel, and at least
one field is open there. The density counts live agents across all destinations, and the
32-neighbor budget per visited bucket applies to those agents together.

The stack count is fixed at construction. You can update mapping contents between graph
encodings. An explicit one-field stack uses row `0` for every agent. `count` ranges from 1
to `GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT` (16). The product `count * cellCount`
is capped at `GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT` (4,194,304), a 16 MiB
ceiling for each packed cost, validity, or normalized field binding. Grid and device storage
limits also apply.

{/* lens:GPUCrowdSimulation */}

### `GPUCrowdSimulationOperation`

Use `GPUCrowdSimulationOperation` with logical graph value names for the inputs and outputs.
Supply `agentCount` for the agent output shape. Shared raster bands use `navigation.storage.values`
and `passability.storage.values`, with optional named validity views. For a destination stack,
supply the same `kind` and `count` as in the direct form and use graph value names for
`navigation.values`, `navigation.agentDestinationRows`, and optional `navigation.validity`.
Each port uses one packed chunk. The adapter lowers to the same contributor with the same
parameter record and step budget.

{/* parameters: GPUCrowdSimulation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUCrowdSimulation` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUCrowdSimulation`.

- Packer: `getGPUCrowdSimulationParameterValues(options, grid)`, writes `GPU_CROWD_SIMULATION_PARAMETER_LENGTH` (11) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUCrowdSimulationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Duration of a step in seconds. |
| `freeSpeed` | `number` | Free walking speed and hard velocity cap, in native distance units per second. |
| `relaxationTime` (optional) | `number` | Time constant for adapting velocity to steering, in seconds. Defaults to timeStep. |
| `interactionRadius` (optional) | `number` | Repulsion radius, at most one cell width. Defaults to one cell width. Zero disables it. |
| `avoidanceStrength` (optional) | `number` | Desired-speed correction at zero separation, per neighbor. Defaults to freeSpeed. |
| `jamDensity` (optional) | `number` | Density at which preferred walking speed is zero. Defaults to four agents per cell area. |
| `arrivalTolerance` (optional) | `number` | Goal arrival radius, at most one cell width. Defaults to a quarter cell. |

{/* /parameters */}

## `GPUMPPIController`

Import `GPUMPPIController` from `@luma-contributors/analysis/raster-analysis` and add it to a
`GPUCommandGraph` for one model predictive path integral (MPPI) update. Supply a nominal
`float32x2` velocity per step and an area-pixel raster in the same local planar frame as
`initialPosition` and `goalPosition`. The units may be native linear units or metres. CRS
metadata must agree with the declared planar spatial context and frame. Supply the packed band
in affine row order, including for rotated, reflected or sheared grids. Subtract the same large
world origin from the affine and positions when a local origin is needed for float32 precision.

In `fieldMode: 'cost'`, calibrated nonnegative cell costs contribute at simulated step endpoints,
scaled by the time step and `fieldWeight`. In `fieldMode: 'distance'`, the running penalty is the
squared shortfall below `preferredClearance`, and a sweep that touches a cell at or below
`minimumClearance` is rejected. Both modes reject a touched cell with zero validity, raw no-data,
a negative calibrated value, or a nonfinite raw or calibrated value.

The controller clamps the nominal velocity per component, adds isotropic Philox normal noise and
clamps the applied velocity again before integrating. The sweep tracks a cell-local offset and
includes affine and arithmetic error. It rejects steps that could touch a blocked face or corner
or leave the raster. It also rejects represented displacement above four pixels or positional
uncertainty above 1/8 pixel on either raster axis. Construction caps the inverse-affine packing
residual norm at 0.25. Reported float32 positions can round across a cell face while the internal
position stays on one side.

Rollout scores combine raster running cost and squared terminal goal distance divided by temperature
with a Gaussian likelihood correction. The correction uses `dot(nominal, standardNoise) /
noiseStandardDeviation` per step after removing a term common to all rollouts. Zero noise disables
perturbations and the likelihood correction. The registered `counterRandomStream` uses `(seed,
scenario)` as the key, the rollout index as the cell, the step index as the step, and draw tags
`0x4d505000` and `0x4d505001`.

Running cost is relative to the shared initial cell cost. The controller centers the running and
terminal costs separately before adding the likelihood correction, then subtracts the minimum
combined score in the weight exponent. Published `GPUSegmentedReduction` and `GPUReduction`
compute these minima and the fixed-order sums for weights, squared weights, valid rollouts and
weighted proposals. Each output velocity is the mean of the raw, weighted proposals clamped
to the component bound.

Use `getGPUMPPIControllerParameterValues` with a caller-owned `GPUParameterBuffer<'uint32'>`.
The first twelve words are float32 bits for the initial and goal coordinates, time step,
velocity bound, noise scale, temperature, the two cost weights and the two clearance values.
The final words hold the full-width uint32 seed and scenario. The settings, field contents and
nominal controls can change on replay. The velocity bound and nonzero noise scale are at most
10⁶. Positive time steps, temperatures, bounds and nonzero noise scales are at least 2⁻²⁰.
The unscaled products `timeStep * fieldWeight`, its product with an endpoint cost, and
`goalWeight * squaredTerminalDistance` must fit finite float32 when the corresponding terms
are enabled. Overflow rejects the rollout even if the temperature-scaled quotient would fit.
The centered score must also be finite.

The limits are 1–8,192 rollouts, 1–128 steps, up to 2²⁰ cells on each axis and up to 2³²−1
packed cells. Device binding limits also apply. Reductions require 256 invocations per workgroup
in X and the contributor uses up to eight storage bindings per stage. The estimated maximum is
12 command nodes, and the largest internal binding is `4 * rolloutCount * (2 * stepCount + 3)` bytes.

| Output | Packed shape and meaning |
| --- | --- |
| `controls` | `float32x2[stepCount]`. One updated velocity per step. |
| `weights` | `float32[rolloutCount]`. Normalized weights, with zero for rejected or underflowed contributions. |
| `effectiveSupport` | One float32 equal to `1 / sum(normalizedWeight²)` when an update exists. |
| `trajectories` | Optional rollout-major `float32x2[rolloutCount * (stepCount + 1)]`. An admissible start is followed by its simulated prefix. An inadmissible start, rejected steps and subsequent positions are NaN pairs. A nonfinite terminal score can preserve all positions with zero weight. |
| `status` | One uint32 row per field. `complete` is 1 when an update exists, `invalidCount` counts inadmissible or nonfinite-energy rollouts, and `approximation` is 1 for a published finite-sample update. |

An all-inadmissible batch writes NaN controls, zero weights and support, and clears `complete`
and `approximation`. The weighted mean can cross obstacles even when the contributing sampled
trajectories pass the sweep. The caller validates the new mean before applying it and controls
warm-start shifting and resubmission. Check completion of an upstream distance or cost solver
before passing its output band to the controller.

See [Williams, Aldrich and Theodorou, Eq. 56](https://arxiv.org/pdf/1509.01149#page=5) and
[Williams et al., §III-D.3](https://arxiv.org/pdf/1707.02342#page=7).

### How it computes

{/* lens:GPUMPPIController */}

### `GPUMPPIControllerOperation`

Supply graph value names for the nominal velocities, the settings, the field values and optional
field validity. Give distinct names to the updated controls, weights, effective support, optional
trajectories and all three status fields. The adapter allocates the same packed output shapes
shown above and lowers to the same GPU contributor.

{/* parameters: GPUMPPIController generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUMPPIController` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUMPPIController`.

- Packer: `getGPUMPPIControllerParameterValues(settings)`, writes `GPU_MPPI_CONTROLLER_PARAMETER_LENGTH` (14) `uint32` values.

Parameter-buffer settings packed by `getGPUMPPIControllerParameterValues`:

| Field | Type | Description |
|---|---|---|
| `initialPosition` | `readonly [number, number]` | Initial planar position in the same local coordinates and units as the raster affine. |
| `goalPosition` | `readonly [number, number]` | Terminal goal in those coordinates. |
| `timeStep` | `number` | Positive integration step. |
| `maximumVelocity` | `number` | Positive bound on the absolute value of each velocity component. |
| `noiseStandardDeviation` | `number` | Isotropic velocity perturbation scale. Zero disables perturbation and the likelihood term. |
| `temperature` | `number` | Positive path-integral temperature in cost units. |
| `fieldWeight` (optional) | `number` | Running raster cost multiplier, default 1. The unscaled time-step and cell-cost products must be finite in float32. |
| `goalWeight` (optional) | `number` | Squared terminal distance multiplier, default 1. Its product must be finite in float32 before temperature scaling. |
| `minimumClearance` (optional) | `number` | Distance grid only. Cells at or below this clearance are forbidden. Default 0. |
| `preferredClearance` (optional) | `number` | Distance grid only. Shortfall below this clearance is penalized quadratically. Defaults to the minimum. |
| `seed` | `number` | Philox seed, the full uint32 range. |
| `scenario` (optional) | `number` | Philox scenario, the full uint32 range. Defaults to zero. Change it for a fresh ensemble. |

{/* /parameters */}

## `GPURasterFireSpread`

Add `GPURasterFireSpread` from `@luma-contributors/analysis/raster-analysis` to a
`GPUCommandGraph` to estimate elapsed wildfire arrival times and incoming spread directions
from one or more ignition cells. Supply head-fire spread rates in ground meters per second
and ellipse shapes for static fuel and weather. Each graph encoding solves the field from
the current inputs.

Supply an orthogonal raster grid and a `GPURasterBand` for `headRate`. The operator applies band
calibration, no-data and validity before checking the rate. Nonpositive or nonfinite rates,
nonzero `barrierMask` values and invalid ellipse values block spread. A nonzero
`ignitionMask` value starts a passable cell at time zero. Every per-cell view has exactly
`grid.width * grid.height` packed rows. Each cell output and status field needs a separate
buffer disjoint from the inputs.

Pack six float32 words with `getGPURasterFireSpreadParameterValues(settings, grid)` into a
`GPUParameterBuffer`. The scalar `lengthToBreadth` defaults to 1, which gives isotropic spread,
and accepts values through 16. Measure `headDirectionRadians` from the positive column axis
toward the positive row axis, within one signed turn. On a north-up raster this is clockwise
from east. Either per-cell shape view overrides its corresponding scalar. Uniform mode uses
the orthogonal affine's axis lengths in meters. Geographic and Web Mercator modes require an
axis-aligned affine and evaluate ground scale at the edge midpoint row. Grid dimensions,
ground mode, stencil, round budget, band metadata and port layouts are fixed at construction.

The stencil uses an ellipse with ignition at its rear focus. For eccentricity
`e = sqrt(1 - 1 / lengthToBreadth²)` and angle `θ` relative to the head, the radial rate is
`headRate * (1 - e) / (1 - e * cos(θ))`. The edge time sums each crossed cell's segment length
divided by its directional rate. Cardinal and diagonal moves charge both endpoints, and
diagonal corner contacts require both side cells to be passable. The default 16-neighbor
stencil adds knight moves, charging one quarter of the ground length to each of the four
crossed cells. Set `stencil: 8` to use only cardinal and diagonal moves.

| Output | Meaning |
| --- | --- |
| `arrivalTime` | Float32 elapsed seconds. Zero at valid ignitions, positive infinity at blocked or unreached cells. |
| `spreadDirection` | Float32x2 ground-unit vector `[column, row]` of the incoming move. Ignition, blocked and unreached cells receive `[0, 0]`. Equal-cost routes keep the first discovery. Within a round, cardinal and diagonal moves take precedence in order from +column toward +row, followed by knight moves in the same rotation. |
| `status.iterationCount` | Required uint32 count of executed rounds, including the final unchanged round on convergence. |
| `status.converged` | Required uint32 flag. One when the numerical arrival labels reach a fixed point on the stencil. |
| `status.iterationLimitReached` | Required uint32 flag. One when the budget ends before an unchanged round. At a budget exit, finite values are the lowest numerical times found so far. Infinity can include cells still to be reached. |
| `status.approximation` | Optional uint32 flag set to one on every encoding, since the stencil samples a continuous front. |
| `status.candidateOverflow` | Uint32 flag for seed or candidate loss in active-set mode. Required when `frontierCapacity` is below the cell count. Whole-grid mode writes zero when supplied. |

`maximumIterations` ranges from 0 to 1024 and defaults to 128. A zero budget publishes only
ignitions. It sets `iterationLimitReached` unless active-set seed admission overflows. The
whole-grid addressing limit is 1,073,741,824 cells. Device storage, allocation and dispatch
limits can reduce that count. The largest scratch binding uses 16 bytes per cell.

The solver compares arrivals using a float32 value and a second word for the rounding residual,
then publishes the rounded value. Segment times still depend on float32 geometry and rates.
Steps that round to zero or are nonfinite and candidate sums that overflow cannot relax the
field. Directional error can be large even at convergence. With unit cells and a head rate of
one meter per second, an ellipse ratio of 16 aimed from `(0, 0)` toward `(4, 1)` yields about
61.9 seconds on the 16-neighbor stencil versus 4.12 seconds for the continuous ellipse.

### Compacted frontier

Choose the construction option `dispatchMode: 'active-set'` to seed a compact frontier with
`GPUActiveSet`. The default is `'whole-grid'`. Each round deduplicates passable destination
cells reached from changed labels. Each destination gathers its incoming edges in the
whole-grid order using the previous round's labels. A separate dispatch commits improvements.
A cell may re-enter the frontier when its arrival improves.

`frontierCapacity` applies only in active-set mode. It ranges from 1 to the cell count and
defaults to the cell count. It bounds both the valid seeds and the distinct candidate
destinations in each round. Active-set mode supports up to 1,048,576 grid cells. The capacity
must also fit `64 × device.limits.maxComputeWorkgroupsPerDimension` and the device's storage and
allocation limits.

The solver discards an overflowing round and publishes the last complete round. On seed
overflow it publishes just the ignitions, including at a zero iteration budget. Both
overflows report `candidateOverflow = 1`, `converged = 0` and `iterationLimitReached = 0`.
Check the status fields before using the arrivals.

{/* lens:GPURasterFireSpread */}

{/* parameters: GPURasterFireSpread generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterFireSpread` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterFireSpread`.

- Packer: `getGPURasterFireSpreadParameterValues(settings, grid)`, writes `GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterFireSpreadParameterValues`:

| Field | Type | Description |
|---|---|---|
| `lengthToBreadth` (optional) | `number` | Ellipse major-to-minor axis ratio, between 1 and 16. Defaults to 1. |
| `headDirectionRadians` (optional) | `number` | Radians from the positive column axis toward the positive row axis. Defaults to 0. |

{/* /parameters */}

## `GPURasterFireSpreadEnsemble`

Import `GPURasterFireSpreadEnsemble` from `@luma-contributors/analysis/raster-analysis`. The
Parallel Worlds adapter uses [`GPUScenarioEnsemble`](../analysis-core/fitting-kernels.md#gpuscenarioensemble)
to rebind one compiled fire model to caller-supplied worlds. The worlds share an orthogonal
raster grid, calibrated float32 head rates in meters per second, uint32 head-rate validity,
and optional barrier and ellipse maps. The solver uses the same rear-focus ellipse, crossed-cell
integration and discrete stencil as [single-world fire spread](#gpurasterfirespread).

Each world supplies a packed uint32 ignition mask and six float32 settings words. World
parameter buffers must have distinct physical storage across worlds and from shared inputs.
Each world owns its packed arrival-time, incoming direction, binary sample, validity and four
uint32 status buffers. The status fields are `iterationCount`, `converged`,
`iterationLimitReached` and `candidateOverflow`. Construction rejects additional GPU status
destinations. Pass the required one-word uint32 `seed` buffer to the ensemble. The
deterministic fire model does not consume it.

Add the ensemble to a `GPUCommandGraph` or call `ensemble.submit()`. Every encoding initializes
the fire workspace, including frontier stamps, counts and labels, for each world. Buffer
identities, layouts, world count and solver options are fixed at construction. Update buffer
contents before replay. Destroy any caller-compiled graph before destroying the ensemble,
then release the borrowed buffers.

### Arrival by a shared deadline

Set `shared.arrivalDeadline` to a one-word float32 buffer with a finite, nonnegative time in
seconds. A converged world supplies a valid sample of 1 at cells it reaches by the deadline
and 0 elsewhere, including blocked and unreached cells. Frontier loss and budget exhaustion
exclude the entire world. An invalid deadline clears validity for every world.

Supply caller-owned fold workspace and summary buffers for
[`GPUEnsembleFold`](../gpu-dataframe-analysis.md#gpuensemblefold).
With `momentOrigin: 0` and `momentUnitExponent: 0`, the fold represents the binary samples
exactly. Read `summary.mean` for the fraction of valid worlds reaching each cell by the
deadline and `summary.validCount` for its denominator. A strict exceedance threshold of
`0.5` counts the same arrivals, and `summary.exceedanceProbability` divides that count by
all accepted worlds, including worlds whose samples are masked. Cells with no valid worlds
publish NaN for both fractions. The fractions describe the supplied scenarios and are
uncalibrated. `summary.status.complete` describes completion of the fold.

The ensemble runs one world per batch. It defaults to `dispatchMode: 'active-set'` and accepts
`'whole-grid'` with no `frontierCapacity`. It inherits the single-world stencil, 1,024-round and
ellipse-ratio-16 limits, plus the active-set grid cap of 1,048,576 cells and the device
workgroup and storage limits. The ensemble allows up to 65,535 worlds subject to the 32,768
command-node budget across all worlds and the fold. The fold layout allows up to 64 bins and
16 strict thresholds and must fit the available device bindings.

The headless Parallel Worlds fixture uses a five-cell strip with a barrier and a world that
overflows at seed admission. It compares the per-world outputs and folded fractions against
independent runs and includes reversed world order, an isolated parameter edit, and replay
with updated ignitions and deadline.

{/* lens:GPURasterFireSpreadEnsemble */}

{/* parameters: GPURasterFireSpreadEnsemble generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterFireSpreadEnsemble` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterFireSpreadEnsemble`.

- Packer: `getGPURasterFireSpreadParameterValues(settings, grid)`, writes `GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH` (6) `float32` values.
  - Input port: `worlds`.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterFireSpreadParameterValues`:

| Field | Type | Description |
|---|---|---|
| `lengthToBreadth` (optional) | `number` | Ellipse major-to-minor axis ratio, between 1 and 16. Defaults to 1. |
| `headDirectionRadians` (optional) | `number` | Radians from the positive column axis toward the positive row axis. Defaults to 0. |

{/* /parameters */}

## `GPURasterFireFuel`

Add `GPURasterFireFuel` from `@luma-contributors/analysis/raster-analysis` to a
`GPUCommandGraph` before `GPURasterFireSpread` to derive head-fire rate, ellipse ratio and
heading from a single class of dead surface fuel. Use a common orthogonal affine grid. Each cell
view must have exactly `grid.width * grid.height` packed rows in raster order. Each output needs
its own physical buffer, separate from the other outputs and all inputs. Separate imports of one
native buffer still alias.

| Input | Units and accepted range |
| --- | --- |
| `fuelLoad` | Oven-dry kg/m². Zero for a bare bed, otherwise [1e-6, 10]. |
| `fuelMoisture` | kg water per kg oven-dry fuel, [0, 1]. |
| `windVelocity` | Downwind midflame `float32x2` vector `[column, row]` in m/s, with magnitude at most 20. Zero is calm. In a nonzero wind, the largest absolute component must be at least 2⁻⁶³ m/s. |
| `slopeGradient` | Upslope `float32x2` vector `[column, row]`, in meters of vertical rise per horizontal meter, with magnitude at most 1. |
| `mask` | Optional `uint32` inclusion flags. Nonzero includes the cell. |
| `parameters` | Exactly three `float32` values for bed depth, particle surface area per unit volume and extinction moisture. Pack them with `getGPURasterFireFuelParameterValues`. |

Wind and slope components follow the unit vectors of the positive column and row axes. Convert
meteorological wind-from bearings, above-canopy wind, percent grade and compass aspect to the
required units and axes before binding. Both fuel bands use packed `float32` storage in physical
units, with identity scale and offset and optional `uint32` band validity. Omit `noDataValue`.
Mark missing data using flags or nonfinite samples. The grid, optional inputs and view layouts
are fixed at construction. Input contents, including packed parameter values, can change between
submissions.

The adapter evaluates Rothermel's basic dead-fuel model with the Albini refinements. It uses
32 lb/ft³ particle density, 8,000 Btu/lb heat content and 0.0555 total and 0.01 effective mineral
fractions. The calm rate divides reaction intensity times propagating flux by bulk density,
effective heating and preignition heat. The moisture damping polynomial uses the difference
`(extinction − moisture) / extinction` to retain small positive values near extinction. The wind
and slope factors add as vectors to give the heading and the effective factor. The adapter limits
effective wind to `0.9 × reactionIntensity` in the empirical equations' imperial units and
multiplies the calm rate by one plus the limited factor. It inverts the wind power law with
exponent `1/B` to recover effective wind speed. The ellipse uses `1 + 0.25 × effectiveWindMph`,
capped at 16, in the raster plane. Weather and fuel are fixed for each downstream arrival solve.
Continuous fronts and regional calibration remain open.
[Rothermel (1972), INT-115](https://research.fs.usda.gov/treesearch/32533) ·
[Andrews (2018), RMRS-GTR-371, Tables 2, 3 and 26](https://research.fs.usda.gov/treesearch/55928)

| Output | Meaning |
| --- | --- |
| `headRate` | `float32` head-fire rate in m/s. |
| `lengthToBreadth` | `float32` ellipse major-to-minor axis ratio in [1, 16]. |
| `headDirectionRadians` | `float32` angle from +column toward +row in [−π, π] with float32 endpoints. |
| `validity` | `uint32` flag. Zero for excluded or unusable cells, one for valid cells, including bare or moisture-extinguished cells. |
| `status.approximation` | Required one-row `uint32` view. Set to one on each submission for the empirical model and planar ellipse. |

Missing or out-of-domain data, packing fractions at or above one, and positive base rates or
reaction intensities outside the normal float32 range produce `validity = 0`, rate zero, ratio
one and angle zero. Out-of-domain data includes a nonzero wind below the component floor, whose
squared magnitude could underflow. Valid bare beds and fuel at or above extinction moisture yield
the same neutral fields with `validity = 1`. Both cases block the arrival solver. In calm, level
valid fuel the adapter produces the base rate and a circular ellipse at angle zero.

The addressing limit is 1,073,741,824 cells before device storage, allocation and dispatch
limits. The largest individual scratch binding uses 16 bytes per cell. The first cell-parallel
pass uses up to seven storage bindings and the second uses eight. A scalar fill writes status.
The contributor performs no readback.

To pass the outputs to `GPURasterFireSpread`, wrap the rate view with
`makeGPURasterBand(output.headRate, grid, {validity: output.validity})` and supply
`output.lengthToBreadth` and `output.headDirectionRadians` as the per-cell ellipse views. The
arrival solver takes its own parameter buffer, ignition mask and iteration budget.

{/* lens:GPURasterFireFuel */}

{/* parameters: GPURasterFireFuel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterFireFuel` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterFireFuel`.

- Packer: `getGPURasterFireFuelParameterValues(settings)`, writes `GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPURasterFireFuelParameterValues`:

| Field | Type | Description |
|---|---|---|
| `fuelBedDepthMeters` | `number` | Depth in meters, in [0.015625, 2]. |
| `surfaceAreaToVolumePerMeter` | `number` | Particle surface area divided by volume in inverse meters, in [100, 10000]. |
| `moistureOfExtinction` | `number` | Moisture of extinction in kg water/kg oven-dry fuel, in [0.0625, 1]. |

{/* /parameters */}

## `GPUReactionDiffusion`

Import `GPUReactionDiffusion` from `@luma-contributors/analysis/raster-analysis` and attach it
with `graph.add(new GPUReactionDiffusion(props))`. The Gray–Scott model advances concentrations
`U` and `V` using forward Euler and a five-point diffusion stencil. The grid's affine supplies
the spacing along each pixel axis. Rotated and rectangular orthogonal planar cells are supported.
Diffusivities are in squared affine units per unit of model time.
A declared CRS must establish a shared linear unit for its horizontal axes, consistent with
the planar spatial context. Project geographic rasters before use.

Supply two distinct packed `float32x2` views of `grid.width * grid.height` rows as `state`
and `output.alternate`. Each row stores `[U, V]` in the grid's raster order. To initialize
`state`, upload the result of `createGPUReactionDiffusionInitialState(width, height, seeds)`.
Each `{column, row, radius}` seed sets a disk clipped to the grid to `[0.5, 0.25]`.
The remaining cells start at the homogeneous equilibrium `[1, 0]`.

Pack the live settings with `getGPUReactionDiffusionParameterValues(settings, frameGrid, spatialContext)`
and pass the contributor's spatial context when one was declared. Write the packed settings to
a caller-owned `GPUParameterBuffer` bound as `parameters`. Its seven
float32 values are `timeStep`, `diffusionU`, `diffusionV`, `feed`, `kill`,
`inverseColumnSpacingSquared` and `inverseRowSpacingSquared`, in that order.
Scalar feed and kill default to 0.02 and 0.059. Omit the frame grid for unit cells.
On replay the frame grid must have the same dimensions and coordinate units, with axis
spacings at least as large as their construction values.

The default `boundary: 'no-flux'` closes raster edges. `'periodic'` wraps both axes.
Zero in the optional `mask` closes all faces incident to the cell and preserves its state.
Provide both `rateRaster.feed` and `rateRaster.kill` to replace the scalar rates with
co-registered float32 buffer bands. Calibrated rates use each band's scale, offset, validity
and no-data settings. A missing rate or a rate outside [0, 1] at an unmasked cell refuses the
run. The state, mask, rate samples and packed settings can change between submissions.

Choose `maximumTimeStep` and `maximumDiffusivity` so
`maximumTimeStep * maximumDiffusivity * (1/dx² + 1/dy²) <= 0.5` at float32 precision for
the construction grid's axis spacings. This bound controls diffusion. The nonlinear reaction
can require a smaller step. The GPU checks the live settings and affine metrics against this
envelope before advancing. `timeStep` must be positive normal float32 and at most 1.
Diffusivities must be finite and nonnegative, and active concentrations must be within
[0, 2^120]. Reaction products use exponent scaling to preserve normal results that would
otherwise be lost to intermediate underflow. Subnormal products can flush to zero.

After submission, the primary `state` holds the last accepted state for either step parity.
`output.alternate` holds scratch. A trial that produces an unsupported concentration is
discarded and subsequent steps are disarmed. Repeated submissions continue from the primary
state. Use separate buffers for all writable views and keep them disjoint from the other inputs.

| Status view | Meaning |
| --- | --- |
| `iterationCount` | Number of accepted Euler steps in this submission. |
| `invalidCount` | Unmasked cells with unusable initial concentrations or raster rates, counted once per cell. |
| `complete` | One when inputs and controls are usable and all requested steps finish. |

Each status view holds one `uint32`. A zero `stepCount` validates inputs and preserves the
primary state. The maximum is 2,048 time steps per submission and 16,777,216 cells, subject
to device storage binding limits and raster dispatch limits when rate bands are used.

See [Pearson, *Complex Patterns in a Simple System* (1993)](https://arxiv.org/abs/patt-sol/9304003).

{/* lens:GPUReactionDiffusion */}

{/* parameters: GPUReactionDiffusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUReactionDiffusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUReactionDiffusion`.

- Packer: `getGPUReactionDiffusionParameterValues(settings, grid?, spatialContext?)`, writes `GPU_REACTION_DIFFUSION_PARAMETER_LENGTH` (7) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `spatialContext` (`GPUSpatialContext`)

Parameter-buffer settings packed by `getGPUReactionDiffusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | - |
| `diffusionU` | `number` | - |
| `diffusionV` | `number` | - |
| `feed` (optional) | `number` | Scalar feed rate. Defaults to 0.02. |
| `kill` (optional) | `number` | Scalar kill rate. Defaults to 0.059. |

{/* /parameters */}

## `GPURasterCellularAutomaton`

Import `GPURasterCellularAutomaton` from `@luma-contributors/analysis/raster-analysis`
and add it to a `GPUCommandGraph`. Supply a full row-major raster with an initial
`uint32` state band, a second `uint32` plane in `scratch`, and a one-word `uint32`
`generation` buffer initialized by the caller. Each plane holds `width * height` cells.
The final state is always in the original state band, and later submissions continue
from that band and the current generation. Use separate buffers for all writable views
and keep them disjoint from the other inputs.

The rule samples the eight surrounding pixels for `'moore'` or the four orthogonal
pixels for `'von-neumann'`. The center is excluded from the offsets. With
`boundaryMode: 'fixed'`, out-of-grid offsets sample `fixedState`. With `'wrap'` or
`'clamp'`, each remapped offset contributes separately, including repeated samples.
Neighborhoods use pixel offsets. The output keeps the input raster's affine and cell order.

Use `getGPURasterCellularAutomatonParameterValues` to pack the transition table,
`stepCount`, `seed`, `countedState`, and `fixedState` into a caller-owned `uint32`
`GPUParameterBuffer`. The state count, neighborhood and aggregation must match
the contributor's construction settings. Write new packed values before submitting
the same compiled graph to change the rule or run settings.

The table has one row per current state. With the default `'count'` aggregation,
index a row by the number of offsets that sample `countedState`. Supply nine columns
for Moore or five for von Neumann. With `'sum'`, index the row by the sum of the
neighbor states and supply `1 + neighborCount * (stateCount - 1)` columns. Each
entry supplies `nextState` and an optional `probability` that defaults to one.
If the transition is rejected, the cell keeps its state. Probabilities round up to
a multiple of 2⁻²⁴. Philox uses the seed, row-major cell index and absolute
generation, so splitting a run with the same rule and seed preserves the result.
The generation advances modulo 2³².

Zero validity marks inactive cells. Inactive cells and active cells with out-of-range
states keep their words and are excluded from neighbor aggregation. The operation writes
one `uint32` per output scalar.

| Output view | Meaning |
| --- | --- |
| `changeCount` | Total cell transitions in the run. A cell can contribute on multiple steps. |
| `status.iterationCount` | Number of executed steps. |
| `status.invalidCount` | Active cells whose initial state is out of range, counted once per run. |
| `status.complete` | One when the requested steps execute and every active initial state is in range. |

A malformed parameter buffer or a `stepCount` above `maximumSteps` preserves state
and generation, reports zero steps and changes, and clears `status.complete`.
A valid zero-step run still checks initial states. The graph supports up to 16 states
and 128 time steps per submission. Dimensions must fit signed 32-bit integers and
`width * height * max(1, maximumSteps)` must fit `uint32`. Device storage limits also apply.

{/* lens:GPURasterCellularAutomaton */}

{/* parameters: GPURasterCellularAutomaton generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterCellularAutomaton` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterCellularAutomaton`.

- Packer: `getGPURasterCellularAutomatonParameterValues(options)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPURasterCellularAutomatonParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stateCount` | `number` | - |
| `neighborhood` (optional) | `GPURasterCellularAutomatonNeighborhood` | - |
| `neighborAggregation` (optional) | `GPURasterCellularAutomatonNeighborAggregation` | Matches the contributor's aggregation. Defaults to 'count'. |
| `stepCount` | `number` | - |
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `countedState` (optional) | `number` | State counted by the 'count' aggregation. Defaults to one, or zero in a one-state automaton. |
| `fixedState` (optional) | `number` | State of out-of-grid samples under the fixed boundary. Defaults to zero. |
| `transitions` | `readonly (readonly GPURasterCellularAutomatonTransition[])[]` | State-major rows with one entry per neighbor aggregate, starting at zero. |

{/* /parameters */}

## `GPUWaveFunctionCollapse`

Import `GPUWaveFunctionCollapse` and `getGPUWaveFunctionCollapseParameterValues` from
`@luma-contributors/analysis/raster-analysis` and add the contributor with
`graph.add(new GPUWaveFunctionCollapse(props))`. Supply a raster `grid` and `tileCount`
from 1 to 32. The affine determines the order and placement of the output cells, including
when the row scale is negative.

Pack `[seed, east(0), south(0), east(1), south(1), ...]` with
`getGPUWaveFunctionCollapseParameterValues({tileCount, seed, east, south})`. Upload the
`1 + 2 * tileCount` words in a packed `uint32` `parameters` view. Bit `neighbor` in `east[tile]`
permits tile ID `neighbor` one column to the right of `tile`. In `south[tile]` it permits that
neighbor one row later. The reverse arc uses the transposed relation. Grid edges have no
outside neighbors.

Use optional `initialDomains` to pin or restrict cells with one `uint32` mask per grid cell.
A zero mask means the cell has no allowed tile. Omit the view to start each cell with all tiles.
The packer rejects rule bits outside the tile set. The GPU ignores those bits in directly
supplied words. Rule, seed and initial-domain contents can change between submissions.
Grid shape, tile count, budgets and view layouts are fixed at construction. Supply
packed, distinct output views disjoint from the inputs.

Each Jacobi sweep revises cells in parallel from the prior domains. At a fixed point with
ambiguous cells, a deterministic integer reduction selects one observation by minimum
domain size, full 32-bit Philox tie priority, then row-major cell index. Domain size orders
Shannon entropy for equal tile weights. A separate Philox word selects a tile in that cell.
Observations are sequential because the next choice depends on the resulting propagation.

`maximumIterations` defaults to 128 and includes sweeps that confirm stability. It spans all
attempts. `maximumRestarts` defaults to zero and counts additional attempts. After a
contradiction an eligible restart restores the original domains with a new Philox scenario.
A bounded solver can fail on a satisfiable tile set.

`output.tileIds` contains one zero-based tile ID per cell. Empty and ambiguous domains
publish `WAVE_FUNCTION_COLLAPSE_MISSING_TILE_ID` (`0xffffffff`). Singleton IDs from an
incomplete attempt may still have unresolved adjacency. Read the status before using
the IDs as a solved raster. Each `output.status` field is a caller-owned one-word `uint32` view.

| Status view | Meaning |
| --- | --- |
| `complete` | One when a sweep confirms a fixed point with every domain singleton. |
| `converged` | Same certification as `complete`. |
| `contradiction` | One when the final sweep found an empty domain. |
| `iterationCount` | Number of sweeps executed across all attempts. |
| `iterationLimitReached` | One when the sweep budget ends before unfinished work can continue, including an otherwise eligible restart. |
| `restartCount` | Additional attempts actually started. |

A contradiction with no restarts remaining terminates without setting `iterationLimitReached`.
With zero sweeps the solver publishes initially singleton IDs and sets the iteration-limit
flag without checking adjacency. The grid supports up to 65,536 cells, 1,024 sweeps and 32
additional attempts. Each domain or key plane occupies four bytes per cell. Nonzero budgets
require 256 invocations per reduction workgroup and up to 256 workgroups along the dispatch axis.
Indirect dispatches stop active propagation and reduction at a terminal sweep. The graph
still declares the bounded sequence of commands. The contributor performs no CPU readback.

{/* lens:GPUWaveFunctionCollapse */}

{/* parameters: GPUWaveFunctionCollapse generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWaveFunctionCollapse` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWaveFunctionCollapse`.

- Packer: `getGPUWaveFunctionCollapseParameterValues(options)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUWaveFunctionCollapseParameterValues`:

| Field | Type | Description |
|---|---|---|
| `tileCount` | `number` | - |
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `east` | `ArrayLike<number>` | east[tile] contains the allowed tiles in the next column. |
| `south` | `ArrayLike<number>` | south[tile] contains the allowed tiles in the next row. |

{/* /parameters */}

## `GPUWaveFunctionCollapsePropagation`

Import `GPUWaveFunctionCollapsePropagation` from `@luma-contributors/analysis/raster-analysis`
and add it with `graph.add(new GPUWaveFunctionCollapsePropagation(props))`. Supply the
grid, tile count, optional initial masks and packed rule view described for
[GPUWaveFunctionCollapse](#gpuwavefunctioncollapse). The packed seed is ignored.

This producer runs only arc-consistency propagation. `output.domains` publishes the latest
allowed-tile bitmask per cell, including multiple allowed tiles or zero. A fixed point can
contain nonsingleton domains. To observe externally, choose a tile, pin it in the next
`initialDomains` mask and resubmit. The grid, sweep and device limits are the same as for
the solver.

| Status view | Meaning |
| --- | --- |
| `complete` | One when the domains are stable and none is empty. |
| `converged` | Same certification as `complete`. |
| `contradiction` | One when a sweep finds an empty domain. |
| `iterationCount` | Number of sweeps executed, including a final stability check. |
| `iterationLimitReached` | One when the sweep budget ends before either stability or contradiction is established. |

`maximumIterations` defaults to 128. A zero-sweep submission republishes the initial
masks and sets `iterationLimitReached`. The latest masks and status stay GPU-resident.

{/* lens:GPUWaveFunctionCollapsePropagation */}

## `GPUNeuralCellularAutomaton`

Import `GPUNeuralCellularAutomaton` from `@luma-contributors/analysis/raster-analysis`
and add it to a `GPUCommandGraph` to run Growing NCA inference with supplied weights.
Import a persistent `float32` state of length `grid.width * grid.height * channelCount`
in row, column and channel order, plus a persistent one-word `uint32` generation buffer,
usually initialized to zero. The contributor advances both views in place. Reuse them to
continue a simulation, or reset both to replay from the initial state. Generation wraps
modulo 2³².

Each channel supplies three consecutive features in order: identity, Sobel-x and Sobel-y.
Both Sobel stencils divide by eight, with positive x to the right and positive y down.
They use zero extension at the grid boundary and operate in pixel coordinates. State
retains the input raster's affine and cell order. The first dense layer has `hiddenWidth`
ReLU units (default 128), and the second has `channelCount` linear residual outputs.
Use `getGPUNeuralCellularAutomatonNetworkLayout(channels, hiddenWidth)` for the packed weight
and bias offsets and the immutable channel names. Pass a count for positional names or an
array of unique names. A 16-channel model with hidden width 128 uses 8,336 float32 parameters.

Use `getGPUNeuralCellularAutomatonParameterValues(layout, settings)` to write five
`uint32` words to a graph-imported `GPUParameterBuffer`. The controls are `stepCount`
(zero through `maximumSteps`), `seed` (default zero), `updateProbability` (default 0.5),
`aliveThreshold` (default 0.1), and `alphaChannel` (index or exact channel name). Alpha
defaults to the channel named `alpha`, then index 3, or the last channel if there are
fewer than four channels. Update probability rounds up to a multiple of 2⁻²⁴. One
Philox draw per cell and generation selects whether to add the full residual. A cell
retains its candidate vector only if its 3 × 3 neighborhood contains an alpha strictly
above the threshold both before and after the update. All other vectors are zeroed.

| Status view | Meaning |
| --- | --- |
| `iterationCount` | Number of committed simulation steps in this submission. |
| `complete` | One when the packed request is valid and every requested step commits, including a valid zero-step request. |

Each status is a one-word `uint32` view. Give all writable views distinct ranges.
A malformed packed request commits zero steps. A failed dense evaluation or a residual sum
that overflows float32 discards the affected step. State and generation retain the committed
prefix. The masks replay exactly from the same seed and generation. Float32 arithmetic near
ReLU or alpha thresholds can change long trajectories across devices.

Grid dimensions, view layouts, `channelCount` (1–32), `hiddenWidth` (1–256) and
`maximumSteps` (1–64, default one) are fixed at construction. Update model or control
bytes between submissions to reuse the compiled graph. Construction allows up to
5 billion planned dense multiply-accumulates and stencil taps and 256 MiB of logical
scratch before lifetime reuse. Device limits also apply.

See [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/).

{/* lens:GPUNeuralCellularAutomaton */}

{/* parameters: GPUNeuralCellularAutomaton generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUNeuralCellularAutomaton` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUNeuralCellularAutomaton`.

- Packer: `getGPUNeuralCellularAutomatonParameterValues(layout, settings)`, writes the `uint32` parameter view.
  - `layout` (`GPUNeuralCellularAutomatonNetworkLayout`): The same network layout used to pack model weights.

Parameter-buffer settings packed by `getGPUNeuralCellularAutomatonParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stepCount` | `number` | Number of steps requested this submission, at most the contributor's maximumSteps. |
| `seed` (optional) | `number` | Unsigned 32-bit seed for the cell update mask. Defaults to zero. |
| `updateProbability` (optional) | `number` | Probability of adding the full residual vector to a cell. Defaults to 0.5. |
| `aliveThreshold` (optional) | `number` | A cell is mature when its alpha strictly exceeds this value. Defaults to 0.1. |
| `alphaChannel` (optional) | `string \| number` | Channel name or index. Defaults to the channel named 'alpha', then index 3 or the last channel. |

{/* /parameters */}

## Physarum transport networks

Advance raster-cell agents and their shared trail concentrations with
[`GPUPhysarumNetwork`](./physarum-network.md#gpuphysarumnetwork). The same compiled graph can advance
the caller's positions, headings, trail and time counter again on the next submission.

## `GPURasterZonalStatistics`

Optional zoneDictionary maps sorted native uint32 IDs to dense rows. sourceZoneIds and denseZoneRows
make row association explicit; invalidCount reports IDs missing from the dictionary. Omitting the
dictionary retains dense IDs. Strings and automatic dictionary construction are not supported.
For example, sourceZoneIds `[100, 900]` corresponds to denseZoneRows `[0, 1]`: the former preserves
caller identities and the latter publishes physical output rows (or `0xffffffff` for an invalid dictionary).

Counts cells and computes the mean, lowest and highest elevation of each land-cover zone from a zone raster.

::lens{scenario=gpu-raster.raster-zonal-statistics rung=result caption="Elevation statistics per land-cover zone; tree cover spans the widest range."}

Per-zone cell count, valid-value count, sum, mean, minimum, and maximum of a value band over a
dense `uint32` zone raster (for example rasterized administrative areas). Calibration, nodata,
validity, and non-finite samples are honored; one ignored zone ID is skipped silently, and zone IDs
at or above the compile-time capacity raise a GPU overflow flag. Composes `GPUGroupAggregation`.

```ts
import {GPURasterZonalStatistics} from '@luma-contributors/analysis/raster-analysis';
declare const grid: NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['grid']>;
declare const zones: NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['zones']>;
declare const featureCount: NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['zoneCapacity']>;
declare const values: import('@luma.gl/graph/api').GPUGraphDataView<'float32'>;
declare const polygonOverflow: NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['producerOverflow']>;
declare const validCount: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['validCount']>;
declare const mean: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['mean']>;
declare const minimum: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['minimum']>;
declare const maximum: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['maximum']>;
declare const overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['status']>['overflow']>;
declare const incomplete: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']>['status']>['incomplete']>;
graph.add(new GPURasterZonalStatistics({
  grid, zones, values: {id: 'ndvi', format: 'float32', storage: {kind: 'buffer', values}},
  zoneCapacity: featureCount, producerOverflow: polygonOverflow,
  output: {validCount, mean, minimum, maximum, status: {overflow, incomplete}}
}));
```

`sumOrder` defaults to `'sorted'`. Cells are stably sorted by zone ID and each zone is reduced in a
fixed tree. The `'atomic'` option uses grouped partial sums and combines them in a fixed order.
Both routes are repeatable on the same device.
`cellCount`, `validCount`, `minimum`, and `maximum` are exact in both routes.

Longitude/latitude rasters set `cellSizeMode: 'geographic'`, `parameterLayoutVersion: 2`, and a
per-frame `parameters` view `[cellSizeX, cellSizeY, northEdge, southEdge, signedRowStep,
originPoleDistance, poleSign]` (version 2),
packed from the grid with `getGPURasterZonalStatisticsParameterValues(grid)`.
The signed row step preserves thin-cell area when the float32 latitude edges round equal.
`originPoleDistance = 90 - abs(firstRowEdgeLatitude)` is packed before float32 rounding;
`poleSign` is -1 south of the equator and +1 otherwise. Evaluating the midpoint relative to that
pole preserves shifted thin polar windows. Geographic weighting requires an axis-aligned grid.
Omitting `parameterLayoutVersion` selects v2 and requires exactly seven words. Explicit
`parameterLayoutVersion: 1` accepts at least four words and ignores padding; explicit version 2
accepts at least seven words and permits padding. Length never selects the consumer layout.
A four-to-six-word packer target requests the legacy four-word prefix: set version 1 explicitly
at its consumer. Legacy edge differencing can lose thin-cell area.
Each geographic cell uses the authalic latitude-strip area
`R² * abs(deltaLongitudeRadians) * abs(sin(northLatitude) - sin(southLatitude))`,
with `R = 6371007.180918475 m` and latitudes in radians: `sum` is `sum(a * v)` in
value times square meters, `mean` is `sum(a * v) / sum(a)`, and the optional `weightSum` column is
the valid area of each zone. `cellCount`, `validCount`, `minimum`, and `maximum` are unweighted
in both modes. Optional `sampleVariance` and `standardDeviation` are unbiased two-pass
estimates with the `GPUZonalStatistics` convention: `sum (v - mean)^2 / (n - 1)`, or with cell areas
as reliability weights `sum a (v - m)^2 / (V1 - V2 / V1)` (`numpy.cov(v, aweights=a, ddof=1)`).
For a zone where the sample divisor risks cancellation or the squared weights fall outside the
normal range, the GPU uses the scaled sum of distinct weight products `2 * sum(i<j, a[i]*a[j]) / V1`.
With `'sorted'`, the geographic sample statistics share one zone ordering across the moment passes
and reuse it for flagged zones. With `'atomic'`, only flagged zones scan cell blocks for matching
positive weights and combine their partials in a fixed tree. The cell-block partial buffer is capped
at 4 MiB and by the device binding limit. The construction-time `estimatedCommandNodeCount`
includes the commands for the gated path. With ordinary divisors in every zone, the pair-reduction
dispatches do no work. Variance and standard deviation add passes over the cells. In uniform mode the divisor
is `n - 1` (sample form): two cells with values 1 and 3 give a standard deviation of 1.414. ArcGIS Zonal Statistics,
rasterstats and `GPURasterCellStatistics` divide by `n` (1 for the same cells); multiply a variance
by `(n - 1) / n` **only for equal weights** to convert. For reliability weights the
factor is `1 - sum(w²) / sum(w)²`. Apply either conversion only when the sample variance
is defined (positive sample divisor). For a singleton, sample variance is NaN but population
variance is zero: `NaN * 0` does not recover it. An empty zone has no population variance.
`weightSum` gives only `sum(w)`, so it cannot supply
this factor alone. For values `[1, 3]`, weights `[1, 3]`, the weighted mean is 2.5,
weighted squared deviations total 3, sample variance is 2, and population variance is 0.75:
the correct factor is 0.375, while the count-only factor incorrectly gives 1.
The fractional distribution sibling exposes `squaredWeightSum` and `populationVariance`.
Whole-cell zonal statistics also writes an optional `output.populationVariance` destination,
as shown below. Both sample `sampleVariance` and `populationVariance` have squared band-value units;
`standardDeviation` has band-value units. For an empty zone, both variance outputs are NaN;
for one positive-weight value, population variance is zero and sample variance is undefined (NaN).

`cellCount` counts assigned cells and `validCount` counts cells with accepted values.
`weightSum` has mode-dependent units:
in uniform mode it is a count of valid cells, and in geographic mode it is valid area in
square meters. Two valid 2 m by 2 m cells therefore give uniform `weightSum = 2`, not 8.
Geographic `sum` is value times area; uniform `sum` is a sum of values. Fractional geographic area instead uses the absolute affine determinant
in degrees squared times WGS84 longitude/latitude meters-per-degree scales at the row center.
For a `.001°` square the fractional/whole-cell area ratio is about `0.995530` at 0° and
`1.008584` at 80°. Full fractional coverage therefore need not equal whole-cell geographic area.
Explicit fractional `cellAreas` defines caller-declared area units; totals for density/intensive
quantities multiply values by those units, while extensive totals multiply only by coverage.

Polygon-derived zones are feature rows: retain row zero with `zoneCapacity: featureCount`
and omit `ignoredZone`. Use `ignoredZone: 0` only for a source whose zero means background.
Pass rasterizer `producerOverflow` and allocate/read `output.status.incomplete`; a nonzero
word suppresses aggregates. A clean overflow word without the producer evidence is insufficient.
For cost-plus-polygon composition, include cost nonconvergence as well as polygon loss:

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterZonalStatistics, makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
declare const grid: import('@luma.gl/graph/gpu-raster').GPURasterMetadata;
declare const costs: import('@luma.gl/graph/api').GPUGraphDataView<'float32'>;
declare const zones: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
declare const polygonOverflow: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
declare const costIterationLimitReached: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
declare const featureCount: number;
declare function publishZoneStatistics(result: {
  mean: Float32Array;
  populationVariance: Float32Array;
} | null): void;
const incompleteStorage = new GPUParameterBuffer(device, {
  id: 'zone-incomplete', format: 'uint32', length: 1
});
const meanStorage = new GPUParameterBuffer(device, {
  id: 'zone-means', format: 'float32', length: featureCount
});
const populationVarianceStorage = new GPUParameterBuffer(device, {
  id: 'zone-population-variances', format: 'float32', length: featureCount
});
const incomplete = incompleteStorage.importToGraph(graph);
const mean = meanStorage.importToGraph(graph);
const populationVariance = populationVarianceStorage.importToGraph(graph);
graph.add(new GPURasterZonalStatistics({
  grid, zones, zoneCapacity: featureCount,
  producerOverflow: polygonOverflow,
  incompleteSources: [costIterationLimitReached],
  values: makeGPURasterBand(costs, grid),
  output: {mean, populationVariance, status: {incomplete}}
}));
const compiled = await graph.compileAsync();
const encoder = device.createCommandEncoder();
compiled.encode(encoder, {parameters: undefined});
device.submit(encoder.finish());
// Await this submission's output.status.incomplete before reading either result column.
const incompleteBytes = await incompleteStorage.buffer.readAsync();
const incompleteWords = new Uint32Array(incompleteBytes.buffer, incompleteBytes.byteOffset, 1);
if (incompleteWords[0] === 0) {
  const meanBytes = await meanStorage.buffer.readAsync();
  const populationVarianceBytes = await populationVarianceStorage.buffer.readAsync();
  publishZoneStatistics({
    mean: new Float32Array(meanBytes.buffer, meanBytes.byteOffset, featureCount),
    populationVariance: new Float32Array(
      populationVarianceBytes.buffer, populationVarianceBytes.byteOffset, featureCount
    )
  });
} else {
  publishZoneStatistics(null); // Hide both columns for incomplete input.
}
// Finish these reads before submitting another frame that writes the same buffers.
// Release compiled and caller-owned buffers when this graph is no longer needed.
```

Each input flag is one uint32 loss word. `producerOverflow` and `incompleteSources` are ORed;
any nonzero source writes `output.status.incomplete = 1` and suppresses primary results (NaN
floats and `0xffffffff` integers). Check this combined loss word before publishing zone values,
including empty/unreachable zones. Complete unreachable costs and unfinished costs can both
have no usable values, so the aggregates alone cannot establish completeness.
When supplying producer loss flags, request `output.status.incomplete` as above.
If using `converged` instead, first convert it to a loss flag (`converged == 0`).

Alternatively, combine the flags with a single `GPUMask` OR node and pass its result as
`producerOverflow` to a reducer with `output.status.incomplete`. This retains the same combined
loss check for consumers that accept one status word:

```ts
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
declare const polygonOverflow: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
declare const costIterationLimitReached: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
declare const incompleteInput: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
graph.add(new GPUMask({
  id: 'cost-zone-loss', operation: 'or',
  inputs: [costIterationLimitReached, polygonOverflow], output: incompleteInput
}));
// Use producerOverflow: incompleteInput instead of the two separate reducer inputs above.
```

#### How it computes

{/* lens:GPURasterZonalStatistics */}

::lens{scenario=gpu-raster.raster-zonal-statistics rung=datum datum=0 caption="Zone 0, tree cover: valid cells are summed and divided by their count, with the lowest and highest kept."}
::lens{scenario=gpu-raster.raster-zonal-statistics rung=formula caption="The zone mean is the sum of valid values over their count; extremes are taken over the same cells."}
::lens{scenario=gpu-raster.raster-zonal-statistics rung=kernel caption="A mask pass flags in-zone valid cells, then sorted segment sums and a fused pass reduce each zone."}
::lens{scenario=gpu-raster.raster-zonal-statistics rung=graph caption="Canonicalize the band, mask, sort and sum by zone, then reduce counts and extremes."}

{/* parameters: GPURasterZonalStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterZonalStatistics` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterZonalStatistics`.

- Packer: `getGPURasterZonalStatisticsParameterValues(grid)`, writes `GPU_RASTER_ZONAL_STATISTICS_PARAMETER_LENGTH` (7) `float32` values.
  - `grid` (`GPURasterMetadata`): The frame's grid; its width and height must match the contributor's.

{/* /parameters */}


## `GPURasterZonalDistribution`

Import `GPURasterZonalDistribution` from `@luma-contributors/analysis/raster-analysis` and add it
with `graph.add(new GPURasterZonalDistribution(props))`. Supply a shared `grid`, a packed uint32
`zones` view and a buffer- or texture-backed `values` band. Both inputs follow the grid's affine
and row-major cell order. Whole cells contribute equal weight. Zone IDs in `[0, zoneCapacity)`
index the output rows directly. Convert sparse IDs to dense rows upstream. Use
[GPURasterFractionalZonalDistribution](./fractional-zonal-distribution.md) for coverage-weighted
quantiles.

The optional packed uint32 `parameters` view holds the single ignored zone ID, defaulting to
`0xffffffff` when the view is omitted. `getGPURasterZonalDistributionParameterValues(ignoredZone)`
packs the word for replay. The GPU reports any other out-of-range ID through `output.status.overflow`
when supplied. Band validity and raw no-data values exclude samples before calibration, and
nonfinite calibrated samples are excluded. For majority, integer class codes must remain distinct
as calibrated float32 values.

Supply at least one of `output.histogram`, `output.median` and `output.majority`. Use distinct
storage for the inputs and output destinations. The graph rewrites the destinations on each
submission and performs no readback.

| Output | Format | Meaning |
| --- | --- | --- |
| `histogram` | `uint32` | `zoneCapacity * binCount` counts in zone-major order at `zone * binCount + bin`. |
| `median` | `float32` | Middle rank for odd counts and midpoint of the two middle values for even counts. |
| `majority` | `float32` | Most frequent calibrated value. The smallest value wins a tie, and signed zeros publish as positive zero. |
| `validCount` | `uint32` | Accepted samples per zone, including samples beyond the histogram edges. |
| `validity` | `uint32` | One per zone with an accepted sample and no supplied upstream loss. |
| `status.complete` | `uint32` | One when all requested outputs are complete. Empty zones are allowed. |
| `status.overflow` | `uint32` | One when any zone ID other than the ignored ID falls outside the dense range. |
| `status.invalidInput` | `uint32` | One when the histogram edges are nonfinite or fail to increase strictly. Required with a histogram. |
| `status.inputIncomplete` | `uint32` | One when any supplied producer loss flag is nonzero. Required with producer loss inputs. |

Each per-zone statistic, count or validity view has `zoneCapacity` rows. Each supplied status view
has one row. Empty zones publish NaN for median and majority and zero counts and validity. An
even-sample midpoint or intermediate in the subnormal range may flush to zero in WGSL.

For a histogram, supply a packed float32 `histogramEdges` view with `binCount + 1` entries and
`output.status.invalidInput`. Each bin includes its left edge. Only the final bin includes its
right edge. Values beyond the outer edges enter no bin. Edges are validated on the GPU on each
submission. Invalid edges write `0xffffffff` throughout the histogram while median and majority
remain available for zones with accepted samples.

Optional `producerOverflow` and `incompleteSources` carry one-row uint32 flags from upstream
producers. A nonzero flag makes the input incomplete. In that case median and majority publish NaN,
validity publishes zero, and histogram and accepted counts publish `0xffffffff`. An out-of-range
zone ID or invalid histogram edges also clears `status.complete` when supplied.

The portable limits are 33,554,432 cells and histogram words, and 33,554,431 zone rows and bins.
The edge list and zone boundary list each need one extra word. Device storage binding, allocation
and raster conversion dispatch limits may be lower. Majority uses grouped statistics within its device
capacity and a segmented reduction when the grouped route is unavailable. The segmented route
is qualified up to 16,776,960 zones at the core WebGPU dispatch limits. Larger majority workloads
need smaller zone batches to stay within the uint32 invocation budget.

{/* lens:GPURasterZonalDistribution */}

{/* parameters: GPURasterZonalDistribution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterZonalDistribution` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterZonalDistribution`.

- Packer: `getGPURasterZonalDistributionParameterValues(ignoredZone?)`, writes `GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH` (1) `uint32` values.
  - `ignoredZone` (`unknown`)

{/* /parameters */}


## `GPURasterBlockCompressedStatistics`

Import `GPURasterBlockCompressedStatistics` from `@luma-contributors/analysis/raster-analysis` and
add it to the command graph with `graph.add(new GPURasterBlockCompressedStatistics(props))`.
Supply the original `grid` and the `compressed` and `maximumError` views from the same
[`GPURasterBlockCodec`](./operations.md#gpurasterblockcodec) encode. Supply distinct caller-owned
output views. The contributor writes only the result prefix of each view.

| Mode | Input and row count | Result |
| --- | --- | --- |
| `'zonal'` | `zoneOffsets.length - 1` rows. Each adjacent offset pair selects a half-open range of packed row-major `cellIndices`. | Decoded minimum, maximum, arithmetic mean and valid count. Out-of-grid indices and NoData cells are skipped. Repeated indices count repeatedly. Reversed or out-of-range offset pairs invalidate the row. |
| `'focal'` | One row per raster cell. `radius` is an integer from 0 to 8. | The same summaries over a square window clipped to the grid. For a tile interior, supply a halo of `radius` cells and retain the core outputs in the original raster order. |
| `'bilinear'` | One row per packed `float32x2` planar position. | Interpolation on the center lattice using the full grid affine. Area pixel centers use a half-cell shift. Point pixel extents reach half a cell past the outermost centers. Taps clamp to the edge inside the closed footprint. Outside or nonfinite positions, or a NoData tap with positive weight, invalidate the row. |

Summary modes write `output.minimum`, `output.maximum`, `output.mean` and `output.maximumError`
as float32 and `output.validCount` and `output.validity` as uint32. Bilinear writes float32
`output.values` and `output.maximumError` and uint32 `output.validity`. Undefined rows write NaN
for float outputs and zero for integer outputs. Optional `output.status.approximation` is a
separate one-row uint32 set to one each submission.

The direct sampler reads the same decoded cell bits as full codec decode. Comparison with
dense operators also needs the same edge and NoData rules and an allowance for float32 roundoff.

`output.maximumError` is the largest codec bound among the contributing cells. If each source
cell lies within that bound of its decoded value, the exact minimum and maximum remain within the
same bound. Arithmetic means and bilinear values have nonnegative weights that sum to one, so the
same bound applies when validity, footprints and weights agree. Float32 accumulation,
interpolation and affine inversion contribute separate roundoff. Means merge a power-of-two
scale, sum and correction in fixed order and divide at publication. Near a footprint edge,
coordinate rounding can affect which taps contribute.

For bilinear replay, write the eight words from
`getGPURasterBlockCompressedStatisticsParameterValues(grid, spatialContext?)` into a float32
`GPUParameterBuffer` and pass the view as `parameters`. The words hold relative origin X and Y,
the affine column X, row X, column Y and row Y coefficients, the packed determinant and one
reserved word. Omit `parameters` to use the affine captured at construction. Keep dimensions,
pixel interpretation and spatial context fixed on replay. Positions must already be planar in the
grid's coordinate frame, with origin rebasing when the context calls for it. Declared grid and
point-frame CRS identities must agree. Packing bounds the absolute world deltas and inverse
affine numerator magnitudes by `2^127` over the grid footprint.

The grid supports up to 1,073,741,823 cells. Memberships, zones and query positions each have a
16,777,216 cap, as does each bilinear grid axis. Device binding and allocation limits can be
lower. The zonal hierarchy stores 28 bytes per complete 16-membership leaf and each complete-pair
parent, fewer than twice the leaf count overall, plus 28 bytes of staging per zone. A range query
decodes at most 30 edge memberships and reads up to two summaries per level. Focal reads up to
289 cells per output. Bilinear reads up to four taps. All routes decode on demand from ordinary
GPU storage buffers.

### `GPURasterBlockCompressedStatisticsOperation`

For a `GPUGraph`, connect the named block words and errors produced by
`GPURasterBlockCodecOperation` to `GPURasterBlockCompressedStatisticsOperation`. Zonal mode
requires `zoneCount` result rows and `zoneCount + 1` offsets. Bilinear requires exactly
`pointCount` positions. Focal derives its output length from the grid. Each graph value resolves
to one packed chunk.

{/* lens:GPURasterBlockCompressedStatistics */}

{/* parameters: GPURasterBlockCompressedStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterBlockCompressedStatistics` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterBlockCompressedStatistics`.

- Packer: `getGPURasterBlockCompressedStatisticsParameterValues(grid, spatialContext?)`, writes `GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `spatialContext` (`GPUSpatialContext`)

{/* /parameters */}

## `GPUDistanceField`

Turns a seed mask into the exact Euclidean distance in metres from every cell to its nearest seed.

::lens{scenario=gpu-raster.distance-field rung=result caption="Distance to the nearest water body, from the WorldCover water cells of the Dixie window."}

Euclidean distance transform and nearest-seed allocation (Voronoi zones) on a raster grid, from
seed points snapped to cells, a labeled seed raster, or both. `distances` holds the grid distance
from each cell center to the nearest seed cell center (`+Infinity` when unreached), `allocation`
the nearest seed's ID, and `nearestCells` its cell; ties break on the smallest seed ID. A
per-frame `maximumDistance` clears cells beyond the distance to the seed found and fills an optional `withinDistance` mask, and an
optional `r32float` texture receives a copy of `distances`. Cell sizes may differ in x and y.
The texture can be requested without allocation or nearest-cell outputs. For a unit-spaced
three-cell row with the only seed in its middle cell, both distance outputs are `[1,0,1]`;
the texture's values are distances, not seed IDs or cell indices.

Supply `seedPositions` with an optional `seedMask`, or supply `seedMask` alone. Include
`seedIds` or `seedCount` only when supplying `seedPositions`.

Seed-mask zero is background, whereas allocation ID zero is a valid seed ID.
`GPU_DISTANCE_FIELD_NONE` (`0xffffffff`) is the missing allocation sentinel. A labeled seed
word encodes ID + 1, so raw `0xffffffff` decodes to ID `0xfffffffe`. Convert a terrain peak mask
to a binary seed mask by **equality to 1**, never by nonzero: `0xffffffff` means undecided there.
Carry `candidateOverflow` through this conversion and suppress the downstream result if nonzero.
For zero-budget peaks on `[0, 1, 0]`, `[count, overflow, candidateOverflow]` is `[0, 0, 1]`.
Check both final capacity and candidate evidence before using compact peaks or streamlines.
Jump-flood cutoffs apply to the real seed found; a different nearer seed can still lie inside
that cutoff even when the approximation rejects the cell.

Distances use grid units (world units of the affine), so degree grids yield degree distances, not
meters; ground-meter conversion is a non-goal of `GPUDistanceField`—use `GPUCostDistance` with
`cellSizeMode: 'geographic' | 'web-mercator'` and unit friction for ground-meter distances.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUDistanceField, getGPUDistanceFieldParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const grid: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['grid']>;
declare const seedPositions: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedPositions']>;
declare const seedCount: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedCount']>;
declare const seedMask: NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['seedMask']>;
declare const distances: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['distances']>;
declare const allocation: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['allocation']>;
declare const withinDistance: NonNullable<NonNullable<ConstructorParameters<typeof GPUDistanceField>[0]['output']>['withinDistance']>;
const parameters = new GPUParameterBuffer(device, {id: 'df-parameters', format: 'float32', length: 8});
graph.add(new GPUDistanceField({
  grid, parameters: parameters.importToGraph(graph),
  seedPositions, seedCount, seedMask,  // capacity is seedPositions.length
  output: {distances, allocation, withinDistance}
}));
parameters.write(getGPUDistanceFieldParameterValues({maximumDistance: 500}, grid));
```

`mode: 'exact'` (default) is the separable Felzenszwalb-Huttenlocher transform, banded as in the
Parallel Banding Algorithm (Cao et al. 2010): banded column scans find the nearest seed row, then
32-column band envelopes of those candidates merge pairwise in `ceil(log2(width / 32))` rounds and
a banded running maximum colors each row. Every pass runs about `width * height / 32` invocations
instead of one per row or column, and the result is bit-identical to the sequential envelope.
Candidates compare by exact integer squared offsets when the cell is square
and by f32 squared ground distance otherwise, so allocation matches a brute-force oracle exactly
on square cells. `'exact'` is exact on isotropic grids only: with unequal cell width and height the
f32 keys can misorder near-ties, and envelope crossings can be off by a cell. A correctly rounded square root keeps distances within 1 ULP of an f64 reference
(0 ULP when the cell size is a power of two). `mode: 'jump-flood'` is a cheaper preview for
dragging seeds: `ceil(log2(max(width, height)))` full-grid passes plus
`jumpFloodRefinementIterationCount` extra passes (exactly 0, 1, or 2; default 1). It always reports the distance to a real seed, so it can only overestimate; on random
256x256 scenes JFA+1 misallocated at most 0.009% of cells with errors up to 1.24 cells, and JFA+2
was exact in the measured scenes (not guaranteed).

A seed mask value `v` is the seed ID `v - 1`: write `1` for a plain mask or `label + 1` for
per-zone allocation. Seed point IDs default to the row index or come from `seedIds`. Rewriting
seeds, the count, the mask, or parameters never recompiles the graph. The grid origin and cell size
come from `grid` (axis-aligned, north-up or north-down), not from the settings.

For projected grids pass `localOrigin` (for example the raster corner) to
`getGPUDistanceFieldParameterValues` and upload `seedPositions` relative to it, so seeds near a
cell edge snap to the same cell as in float64. The grid origin stays absolute.

#### How it computes

{/* lens:GPUDistanceField */}

::lens{scenario=gpu-raster.distance-field rung=datum datum=3228 caption="One cell: the squared offsets to the nearest seed, then the correctly rounded root."}
::lens{scenario=gpu-raster.distance-field rung=formula caption="Distance is the cell size times the root of the smallest squared cell offset to any seed."}
::lens{scenario=gpu-raster.distance-field rung=kernel caption="Banded column scans and row envelopes find the nearest seed, then one finalize pass scales it."}
::lens{scenario=gpu-raster.distance-field rung=graph caption="Seed rasterization, banded exact passes and the finalize node."}

{/* parameters: GPUDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDistanceField` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDistanceField`.

- Packer: `getGPUDistanceFieldParameterValues(settings, grid)`, writes `GPU_DISTANCE_FIELD_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): The frame's grid; its width and height must match the contributor's.

Parameter-buffer settings packed by `getGPUDistanceFieldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `maximumDistance` (optional) | `number` | Cells farther than this ground distance from every seed get distance `+Infinity`, allocation `GPU_DISTANCE_FIELD_NONE`, and a `0` in the within-distance mask. Defaults to `Infinity`. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that seed positions are uploaded relative to. The packer subtracts it from the grid origin in float64, so seeds snap to cells from origin-relative float32 values. Defaults to `[0, 0]` (absolute seeds). Pass the raster or tile corner for projected grids: absolute float32 seeds and origins are quantized to 0.5 m at a UTM northing of 4.6e6 m, so seeds within that of a cell edge snap to the wrong cell; origin-relative ones keep about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |

{/* /parameters */}

## `GPUWeightedVoronoiField`

`GPUWeightedVoronoiField` from `@luma-contributors/analysis/raster-analysis` assigns each enabled
raster cell to the seed with the lowest weighted planar distance. If computed scores tie, the
lowest input seed row wins. Seeds outside the raster are evaluated at their original positions.
Add the contributor with `graph.add(new GPUWeightedVoronoiField(props))`.

| `metric` | Score at Euclidean distance `d` with seed weight `w` | Weight units |
| --- | --- | --- |
| `additive` (default) | `d - w` | World units |
| `multiplicative` | `d / w` | Dimensionless |
| `power` | `d² - w` | Squared world units |

Pass packed `float32x2` `seedPositions` and one packed `float32` `seedWeights` value per seed.
Seed rows with nonfinite coordinates or coordinate magnitudes above 2⁴⁰ are ignored. Additive and
power weights can be signed and have a maximum magnitude of 2⁸⁰. Multiplicative weights can be
any positive finite float32, including subnormals. The multiplicative route compares scores by
significand and exponent before conversion to float32. A score that rounds to zero or infinity
retains its winning seed and validity. Additive norms below 2⁻¹²⁶ become zero before applying
the weight and can tie with coincident seeds. Subnormal additive scores can round or flush to zero.

Place the raster and seeds in the same projected planar frame. Area pixels sample at half-integer
pixel coordinates and point pixels at integer coordinates. The affine controls placement and row
order, including rotation and shear. Its linear part must remain invertible and retain its
orientation when packed to float32. The packed local axis and origin contributions must fit
within 2⁴⁰ per world coordinate. For large coordinates, pass `localOrigin` to the packer and
subtract the same origin from seed positions before rounding them to float32.

The optional packed `uint32` `mask` excludes zero-valued cells from allocation and counting.
Distances are straight-line scores across the plane, including across masked cells. Provide
separate caller-owned output views for `allocation` (`uint32`), `distances` (`float32`) and
`validity` (`uint32`), each with `grid.width * grid.height` rows. Missing cells contain
`GPU_WEIGHTED_VORONOI_NONE`, NaN and validity 0 respectively. `output.cellCount` has one `uint32`
row per seed, clears on every submission and includes zeros for seeds that win no cells.
`output.status.approximation` has one `uint32` row, with 0 for exact and 1 for jump flooding.

`mode: 'exact'` is the default. Each 8 × 8 tile bounds its evaluated cell centers. A seed is
skipped only when its conservatively rounded lower score bound exceeds another seed's upper
bound for the entire tile. The allocation matches exhaustive evaluation with the same shader
scores. Near ties can differ from float64 evaluation. `mode: 'jump-flood'` starts at rounded,
clamped seed anchors and propagates one label per cell. It can miss disconnected regions or
seeds that lose at shared anchors, and it has no guaranteed error bound. The jump-flood affine
packer also requires inverse axis entries with magnitudes at most 2⁷⁰.

The grid supports up to 16,384 cells per side and 16,777,216 cells total. The seed table supports
1,024 rows. Exact mode permits at most 268,435,456 cell–seed pairs, and jump flooding uses at most
14 halving passes. Device binding limits also apply. Both modes pack ten parameter words. The
first six are the forward affine. The last four contain the inverse axes for jump flooding and
are zero in exact mode. Repack the affine with the chosen `mode` and rewrite seed and mask
contents between runs. Grid dimensions, pixel interpretation, metric, mode, seed count and
port layouts are fixed at construction.

{/* lens:GPUWeightedVoronoiField */}

{/* parameters: GPUWeightedVoronoiField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWeightedVoronoiField` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWeightedVoronoiField`.

- Packer: `getGPUWeightedVoronoiFieldParameterValues(settings, grid)`, writes `GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH` (10) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUWeightedVoronoiFieldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Offset subtracted in float64 from the raster world origin and seed positions. |
| `mode` (optional) | `GPUWeightedVoronoiFieldMode` | Match the contributor's mode. Defaults to 'exact'. |

{/* /parameters */}

## `GPUSignedDistanceField`

`GPUSignedDistanceField` from `@luma-contributors/analysis/raster-analysis` samples the Euclidean
distance to the nearest original polygon ring segment at each raster sample. Distances are
negative inside the even-odd fill, positive outside, and positive zero on a segment. Ring
orientation has no effect. Flatten shells, holes and disjoint polygon parts into one ring list.
Overlapping shells toggle coverage by parity, and their original edges still contribute to distance.

Supply packed `float32x2` vertices and `uint32` ring offsets. Start the offsets at zero, add an
offset after each ring, and end at the vertex count. Each ring has at least three vertices
and closes implicitly. An explicitly repeated closing vertex also works.

Pack the affine and optional `maximumDistance` with
`getGPUSignedDistanceFieldParameterValues(settings, grid)`. The clamp accepts zero, a positive
normal float32, or infinity (the default). Use the same `localOrigin` for the affine and vertices to
preserve precision at large world coordinates.
Area pixels sample at half-integer pixel coordinates and point pixels at integer coordinates.
The affine supports anisotropic spacing, rotation, shear and either row direction. Distances use
linear grid units in `uniform` mode. Project geographic geometry and its grid into a common
planar frame before computing ground distances. Replay validates the packed affine axes for
invertibility and evaluates mixed affine sums using integer significands. A mixed sum with a
product exponent span greater than 200 is uncertifiable.

Provide separate packed output buffers for `distances` (`float32`) and `validity` (`uint32`) with
`grid.width * grid.height` rows each, and one `uint32` row for `status.complete`. A usable distance
has validity 1, and `maximumDistance` clamps its magnitude while preserving its sign. Edges outside the
grid still contribute. Empty geometry with offsets `[0]` produces NaN distances and validity
zero with `complete = 1`. A malformed frame produces the same no-data values with
`complete = 0`. A numerically unresolved sample is no-data and also clears completeness.

The grid supports up to 4,194,304 cells and the polygon input up to 65,536 vertices. Coordinates
relative to `localOrigin` have a maximum magnitude of 2⁶⁰. Nonzero packed coordinates must
be normal float32 values. The distance search walks the ring-segment hierarchy nearest-first.
Parity skips complete rings in subtrees wholly to the right of the sample. When many edge boxes
overlap, a sample can traverse nearly the entire hierarchy.

Repack parameters or rewrite geometry between encodings with the same view layouts.
For another raster operator, borrow a distance band with
`makeGPURasterBand(output.distances, grid, {validity: output.validity})` using the affine from
the same encoding.

{/* lens:GPUSignedDistanceField */}

### `GPUSignedDistanceFieldOperation`

For logical graphs, `GPUSignedDistanceFieldOperation` binds the packed parameters, vertices and
ring offsets by graph value name. Bind the distance surface, validity surface and
`status.complete` to separate output values. The wrapper lowers to `GPUSignedDistanceField`
with the same grid and output shapes.

{/* parameters: GPUSignedDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSignedDistanceField` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUSignedDistanceField`.

- Packer: `getGPUSignedDistanceFieldParameterValues(settings, grid)`, writes `GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterContextOptions['grid']`)

Parameter-buffer settings packed by `getGPUSignedDistanceFieldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | - |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 world origin subtracted before georeference words are rounded to float32. |
| `maximumDistance` (optional) | `number` | Distance clamp in grid units. Accepts zero, a positive normal float32, or Infinity (default). |

{/* /parameters */}

## `GPUPolygonRasterization` and `GPURasterJoin`

`GPUPolygonRasterization` scan-converts polygon features (the GeoArrow layout of
`GPUPointInPolygonJoin`: `positions`, `featureOffsets`, `polygonOffsets`, `ringOffsets`) into
a dense `uint32` zone raster on the GPU, plus optional boundary-cell flags. `GPURasterJoin` then
aggregates points by looking up their cell: O(1) per point, independent of polygon complexity.
The raster placement (origin, cell size, and row direction, north-up or north-down) comes from the
`grid`, packed by `getGPUPolygonRasterizationParameterValues(grid)`.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {getGPUPolygonRasterizationParameterValues, GPUPolygonRasterization, GPURasterJoin} from '@luma-contributors/analysis/raster-analysis';
declare const grid: import('@luma.gl/graph/gpu-raster').GPURasterMetadata;
declare const positions: NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['positions']>;
declare const featureOffsets: NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['featureOffsets']>;
declare const polygonOffsets: NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['polygonOffsets']>;
declare const ringOffsets: NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['ringOffsets']>;
declare const zones: NonNullable<NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['output']>['zones']>;
declare const boundary: NonNullable<NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['output']>['boundary']>;
declare const overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['output']>['status']>['overflow']>;
declare const crossingCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUPolygonRasterization>[0]['output']>['status']>['crossingCount']>;
declare const points: NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['points']>;
declare const values: NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['values']>;
declare const featureCount: NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['zoneCount']>;
declare const publishCounts: (counts: Uint32Array | null) => void;
const countStorage = new GPUParameterBuffer(device, {
  id: 'join-counts', format: 'uint32', length: featureCount
});
const counts = countStorage.importToGraph(graph);
declare const sums: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['output']>['sums']>;
declare const boundaryCounts: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['output']>['boundaryCounts']>;
declare const unassignedBoundaryCount: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['output']>['unassignedBoundaryCount']>;
declare const outsideCount: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['output']>['outsideCount']>;
declare const pointBoundaryMask: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterJoin>[0]['output']>['pointBoundaryMask']>;
const incompleteStorage = new GPUParameterBuffer(device, {
  id: 'join-incomplete', format: 'uint32', length: 1
});
const incomplete = incompleteStorage.importToGraph(graph);
declare const nextGrid: import('@luma.gl/graph/gpu-raster').GPURasterMetadata;
const parameters = new GPUParameterBuffer(device, {id: 'raster-parameters', format: 'float32', length: 4});
parameters.write(getGPUPolygonRasterizationParameterValues(grid));
const parametersView = parameters.importToGraph(graph);
graph.add(new GPUPolygonRasterization({
  grid, parameters: parametersView,
  positions, featureOffsets, polygonOffsets, ringOffsets,
  crossingCapacity: 1 << 20,
  output: {zones, boundary, status: {overflow, crossingCount}}
}));
graph.add(new GPURasterJoin({
  grid, parameters: parametersView, points, values, zones, boundary, zoneCount: featureCount,
  producerOverflow: overflow,
  output: {counts, sums, boundaryCounts, unassignedBoundaryCount, outsideCount, pointBoundaryMask,
    status: {incomplete}}
}));
parameters.write(getGPUPolygonRasterizationParameterValues(nextGrid)); // no recompile
const compiled = await graph.compileAsync();
const encoder = device.createCommandEncoder();
compiled.encode(encoder, {parameters: undefined});
device.submit(encoder.finish());
const incompleteBytes = await incompleteStorage.buffer.readAsync();
const incompleteWords = new Uint32Array(incompleteBytes.buffer, incompleteBytes.byteOffset, 1);
if (incompleteWords[0] !== 0) {
  publishCounts(null); // Incomplete: hide counts and assignments rather than showing an empty join.
} else {
  const countBytes = await countStorage.buffer.readAsync();
  publishCounts(new Uint32Array(countBytes.buffer, countBytes.byteOffset, featureCount));
}
// Release compiled and caller-owned buffers when this graph is no longer needed.
```

**Longitude/latitude polygons — rasterization.** Pass `spatialContext: {coordinateSpace:
'longitude-latitude', metric: 'none'}` for linear edges in degrees; omitted contexts remain planar.
The resolved context is exposed as `spatialContext`. Great-circle metrics and great-circle edges
are rejected. Prepare polygons crossing ±180 or enclosing a pole with
`GPULonLatPolygonPreparation`. Rasterization uses longitude copies shifted by -360, 0, and +360
degrees, selected on the GPU from the per-frame grid extent, so a split Fiji polygon covers both
sides of a 170..190-degree grid. Crossings outside the grid remain clamped to its border to preserve
fill parity. Grids inside [-180, 180] retain their existing output. A grid straddling ±180 can count
each edge twice; size `crossingCapacity` accordingly and inspect `status.crossingCount`.
Empty rings contribute no crossings.

**Longitude/latitude polygons — raster join.** `GPURasterJoin` accepts and exposes the same optional
`spatialContext`, with linear edges and metric `'none'`. Give the rasterization and join the same
context. The join consumes caller-provided `zones` and `boundary`; it does not rasterize polygons
itself or shift point coordinates. Points must use the grid's longitude branch. Prepare crossing
or pole rings with `GPULonLatPolygonPreparation` before producing the zone raster; rasterization's
±180 seam handling supplies the shifted polygon copies.

#### `GPUPolygonRasterization`

Scan-converts polygon rings into a zone raster whose cells hold the feature covering their centre.

`intersectionCoordinates: 'world'` is the default. For projected grids, choose
`intersectionCoordinates: 'raster-local'` to interpolate crossings relative to the grid origin
and retain the half-cell displacement. Raster-local grids allow at most 2²³ cells per axis.
Both modes check the saturated crossing count before emission and report insufficient crossing
capacity in `output.status.overflow`.

::lens{scenario=gpu-raster.polygon-rasterization rung=result caption="The Dixie perimeter on the 120 m grid; about 89 percent of cell centres fall inside."}

{/* parameters: GPUPolygonRasterization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUPolygonRasterization` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUPolygonRasterization`.

- Packer: `getGPUPolygonRasterizationParameterValues(grid)`, writes `GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH` (4) `float32` values.
  - `grid` (`GPURasterMetadata`): The frame's grid: axis-aligned; its width and height must match the contributor's.

{/* /parameters */}

#### How it computes

{/* lens:GPUPolygonRasterization */}

::lens{scenario=gpu-raster.polygon-rasterization rung=datum datum=3360 caption="A cell on the perimeter edge: its row centre line meets the edge crossings that pair into a span."}
::lens{scenario=gpu-raster.polygon-rasterization rung=kernel caption="One thread per vertex counts the rows its edge crosses, then spans are filled with an atomic minimum."}
::lens{scenario=gpu-raster.polygon-rasterization rung=graph caption="Edge counts, scan, crossing records, radix sort, ranking and span fill, plus boundary flags."}

#### `GPURasterJoin`

Assigns each point the zone stored in its raster cell, counting points per zone in O(1) per point.

::lens{scenario=gpu-raster.raster-join rung=result caption="Assignments are coloured by zone only with complete producer evidence; incomplete assignments are withheld."}

The stored recording predates the `joinIncomplete` certificate. Its assignment colours do not
certify current output; the scenario and its result/datum views need recapture from the current
producer before using them as completeness evidence.

{/* parameters: GPURasterJoin generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterJoin` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterJoin`.

- Packer: `getGPUPolygonRasterizationParameterValues(grid)`, writes `GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `parameters`.
  - `grid` (`GPURasterMetadata`): The frame's grid: axis-aligned; its width and height must match the contributor's.

{/* /parameters */}

#### How it computes

{/* lens:GPURasterJoin */}

::lens{scenario=gpu-raster.raster-join rung=datum datum=112 caption="One burned point near the perimeter: its cell index, the zone stored there and the boundary status."}
::lens{scenario=gpu-raster.raster-join rung=formula caption="The point takes the zone of the cell that contains it, found by flooring the offset from the origin."}
::lens{scenario=gpu-raster.raster-join rung=kernel caption="One thread per point floors its position into a cell and reads the zone and boundary words."}
::lens{scenario=gpu-raster.raster-join rung=graph caption="Rasterization fills the zone raster, then the join looks up points and tallies counts."}

## `GPUPolygonAttributeBurn`

Burn one packed float32 attribute per original feature row onto a declared raster grid. Add the
contributor with `graph.add(burn)` and pass `burn.band` and `burn.grid` to the next stage. The
band borrows the caller-owned `output.values` and `output.validity` views. Both have exactly
`grid.width * grid.height` rows in the grid's affine order. Supply one packed uint32 row each
for `output.status.complete` and `output.status.candidateOverflow`. An optional packed uint32
`mask` has one word per attribute row. Zero marks an excluded feature.

- `source: {overlapPolicy: 'lowest-feature-row', rasterization}` takes the zone raster and crossing
  overflow from an upstream `GPUPolygonRasterization` for the same grid. It gathers the winning
  feature row once. A masked or nonfinite winner leaves the cell invalid. A non-sentinel zone
  outside the attribute column, nonzero upstream overflow or a supplied upstream completeness
  certificate other than 1 withholds the entire band.
- `source: {overlapPolicy: 'maximum', polygons, parameters, crossingCapacity}` takes packed
  float32x2 positions and terminal uint32 feature, polygon and ring offsets in original feature
  order. A stable GPU sort ranks polygons by the numeric attribute and places missing values last.
  Prefix scans repack the polygons, then the rasterizer picks the highest-ranked covering polygon.
  The maximum considers every covering polygon with a finite, unmasked attribute. Ties, including
  signed zeros, use the lowest original feature row. Publication gathers the original value bits.

Both routes use cell-center coverage with even-odd holes and left/bottom-inclusive,
right/top-exclusive edges. Invalid cells store +0 with validity 0. An eligible zero has validity 1.
An incomplete submission clears both planes and sets `complete = 0`. Crossing overflow also sets
`candidateOverflow = 1`. Nonfinite positions, invalid packed placement and malformed terminal or
nonmonotone offsets withhold a maximum burn. An empty maximum tile with valid placement and offsets
is complete, with every cell invalid.

Maximum uses raster-local crossings. It needs an axis-aligned grid, positive x step, nonzero y step,
and at most 2²³ cells on either axis. Keep placement parameters consistent with the declared grid.
The crossing capacity is an integer from 2 through 2³¹, subject to device storage limits on each
packed binding. Longitude/latitude follows the polygon rasterizer's linear-edge, metric-none
contract and requires prepared geometry at the antimeridian or poles. Grid metadata and the
borrowed band satisfy the public `GPURaster` contract.

The maximum route uses scratch proportional to cells, geometry rows and crossing capacity. It uses
the published `GPUSort`, `GPUScan`, `GPUUint32Gather` and `GPUGather`. The sort and scan repack
geometry for the same center-coverage rule, with no cell-by-feature matrix. The fractional
coverage operation measures area intersections, while the dense zone plane retains one winner.
The contributor has no internal readback. The in-repo oracle enumerates overlapping rectangles and
holes with the documented boundary rule. The off-boundary comparison procedure follows
[GDAL rasterize](https://gdal.org/en/stable/programs/gdal_rasterize.html).

{/* lens:GPUPolygonAttributeBurn */}

{/* parameters: GPUPolygonAttributeBurn generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPolygonAttributeBurn` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUPolygonAttributeBurn`.

- Packer: `getGPUPolygonRasterizationParameterValues(grid)`, writes `GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `source.parameters`.
  - `grid` (`GPURasterMetadata`): The frame's grid: axis-aligned; its width and height must match the contributor's.

{/* /parameters */}

## `GPURasterReclassify`, `GPUWeightedOverlay`, and local raster operations

Per-cell map algebra over float32 rasters or plain columns, with every table, weight, threshold,
and operation code in a per-frame parameter view, so sliders never recompile. Rasters are packed
row-major float32; NaN is always nodata, and an optional finite `noDataValue` sentinel is
compared exactly. The sentinel marks raster cells only: a per-frame constant operand that equals it is a
value, so `GPURasterConditional` with `noDataValue: 0` and `constantB: 0` writes 0 where the condition
fails, and `GPURasterArithmetic` `maximum(a, 0)` with `noDataValue: 0` is defined wherever `a` is. Stacks are band-sequential: layer `i` occupies rows `[i * cellCount, (i + 1) * cellCount)`.

`GPURasterReclassify.values` and `GPURasterConditional.conditionValues`, `a`, and `b` also accept
published `GPURasterBand` inputs. Supply `grid` when any input is a band. Buffer bands may be
float32, uint32 or sint32; texture bands use the published scalar/channel storage contract.
The published raster conversion resolves native no-data and band validity before applying scale
and offset. Non-finite band samples are missing. Legacy float views keep the NaN/sentinel rules
above, including infinity handling. The contributor-level `noDataValue` applies only to legacy
views; each band owns its native sentinel. In a conditional, only the chosen operand must be valid,
and an invalid condition always produces NaN. An additional reclassify `mask` still filters cells.
Band storage and validity may have padding after the grid; only the grid prefix is read. Reclassify
uses the grid cell count by default for a band and can classify a smaller `rowCount` prefix.
Band metadata and grid dimensions are compile-time; input contents and masks can change each frame.

`GPURasterCellStatistics.stack` and `GPUWeightedOverlay.stack` also accept an ordered array of
published bands: `stack: [elevationBand, moistureBand, ...]`. Supply exactly `layerCount` bands and
`grid` with exactly `cellCount` cells; every band must already occupy that complete grid. Buffer
and texture storage and native scalar formats can be mixed. Each band's validity, native nodata,
scale and offset are resolved independently. The top-level `noDataValue` applies only to the legacy
packed stack, so a calibrated band value equal to it stays valid. The existing `mask`, nodata
policy, minimum valid count, frequency tie rules and remapping operate on calibrated observations.

Band arrays are converted and packed on the GPU into one float32 stack, so the analytical kernels
keep one input binding even at 64 statistics layers or 16 overlay layers. The extra stack occupies
`4 * cellCount * layerCount` bytes, plus published band-conversion scratch. Its binding must fit
the device's storage limit; reduce the grid or layer count if construction of the command nodes
rejects it. `estimatedCommandNodeCount` bounds conversion, packing and analysis nodes and is
checked at construction. Compiled graphs own the scratch; these contributors need no `destroy()`.
Legacy packed stacks retain their existing path and results.

Band metadata is validated at construction. Calibration and non-NaN float sentinels must round to
finite float32; integer sentinels must be integers within the native uint32 or sint32 range.
Textures must select one 2D mip, one array layer and one sample, preserve the declared band scalar
format, and select an existing channel. Validity must belong to the same graph as the band storage.

- `GPURasterReclassify` maps values through `n` ascending per-frame breaks: the class is the number
  of breaks `<= value` (left-closed `[b[k - 1], b[k])`, default) or `< value` (right-closed), found
  by binary search. Outputs: `classes` (`0xffffffff` for nodata), `reclassified`
  (`classValues[class]`), and deterministic `classCounts` (integer atomics).
  `closed` accepts only `'left'` (default) or `'right'`; unknown values reject in the packer.
  The compact float32 parameter `breakCount` must be a nonnegative uint32-domain integer that
  is exactly representable in float32: all integers through `2^24 = 16,777,216` qualify, but
  `16,777,217` does not (some larger even counts do). For an exact larger count, supply the
  one-word uint32 `activeBreakCount` input, which overrides the float header; pack `breakCount: 0`.
  Each submission packs that exact count and current closure into an internal two-word view.
  The active count is clamped to `breaks.length`; it is distinct from allocated class capacity
  `breaks.length + 1` and from published class IDs `0..activeCount` (or `0xffffffff` for nodata).
  `classValues` and `classCounts`, when requested, need the full allocated class capacity.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterReclassify, getGPURasterReclassifyParameterValues} from '@luma-contributors/analysis/raster-analysis';
// Compact route: three active breaks, exactly representable, default left closure.
const compactParameters = getGPURasterReclassifyParameterValues({breakCount: 3});
// Exact-count route: breaks must have at least breakCount allocated rows.
const breakCount = 16_777_217;
declare const breaks: import('@luma.gl/graph/api').GPUGraphDataView<'float32'>;
declare const values: import('@luma.gl/graph/api').GPUGraphDataView<'float32'>;
declare const classes: import('@luma.gl/graph/api').GPUGraphDataView<'uint32'>;
const parameters = new GPUParameterBuffer(device, {id: 'classify', format: 'float32', length: 4});
const activeBreakCount = new GPUParameterBuffer(device, {id: 'classify-count', format: 'uint32', length: 1});
parameters.write(getGPURasterReclassifyParameterValues({breakCount: 0, closed: 'left'}));
activeBreakCount.write(Uint32Array.of(breakCount));
graph.add(new GPURasterReclassify({
  values, breaks, parameters: parameters.importToGraph(graph),
  activeBreakCount: activeBreakCount.importToGraph(graph), output: {classes}
}));
```

Both packers accept `'ignore'` and `'propagate'`. Cell statistics defaults to `'ignore'` and uses
the valid layers. Weighted overlay defaults to `'propagate'`, which invalidates a cell if any
participating layer is missing.

- `GPUWeightedOverlay` (suitability) scores up to 16 layers: each value is remapped linearly from
  `[inputMinimum, inputMaximum]` to `[0, 1]` (clamped, optionally inverted) or through a per-layer break
  table, then `score = sum(weight * remapped)` in fixed layer order. A NaN table value marks a
  restricted class (ArcGIS "Restricted"). Options: normalize by the sum of absolute weights,
  nodata `'propagate'` or `'ignore'`. `scoreRange` is the exact min/max of the defined scores
  (order-preserving integer atomics) and `validity` flags the defined scores. An optional `mask`
  input (nonzero keeps the cell) marks whole cells nodata.
  Layer `mode` accepts `'linear'` (default) or `'table'`; table interval `closed` accepts `'left'`
  (default, number of breaks `<= value`) or `'right'` (number of breaks `< value`). Unknown mode,
  closure or policy strings reject even when that option is inactive. Packing a table layer with
  `{hasTables: false}` rejects; provide tables or select linear mode.
  Active linear ramps require finite float32 endpoints that retain the requested endpoint order.
  Unequal endpoints such as `[99.999999, 100.000001]` that both encode as 100 reject rather than
  silently becoming a step. Their reciprocal scale must be finite and normal in float32
  (`abs(scale) >= 2^-126`); use table mode for a wider domain. Deliberately equal endpoints encode
  a step: score 1 for `value >= inputMinimum`, else 0, before optional inversion.
  Table mode ignores retained linear endpoint/scale settings, so those ramp constraints do not
  apply there. The packer validates the entire candidate before publication: a failed pack leaves
  the previous target intact, including when a later layer rejects.
- `GPURasterCellStatistics` (ArcGIS "Cell Statistics") reduces up to 64 layers per cell:
  minimum, maximum, range, sum, mean, population standard deviation (divisor `n`, centred second
  pass; `GPURasterZonalStatistics` uses `n - 1` for uniform sample variance, or
  `sum(w) - sum(w²)/sum(w)` for geographic reliability weights),
  majority, minority (ties pick the smallest value), variety, and `validCount`. Frequencies are an
  `O(layerCount^2)` scan per cell using equality after float32 calibration. Every integer in
  `[-2^24, 2^24]` is exactly representable; adjacent integers outside that range can merge,
  including labels preserved by a preceding native integer warp. For example, 16,777,216 and
  16,777,217 compare equal after conversion to float32. An optional `mask` input (nonzero keeps the cell)
  marks the whole cell nodata: float outputs NaN, `variety` and `validCount` 0.
- `GPURasterConditional` is `where(condition, a, b)`: a `uint32` mask, or a float raster compared
  per frame (`<`, `<=`, `>`, `>=`, `==`, `!=`, inclusive `between`); `a` and `b` are rasters or
  per-frame constants. The optional condition result is `output.conditionResult` (`1` where the condition holds, else
  `0`; it is a condition flag, not a no-data flag).
- `GPURasterArithmetic` evaluates `op(a * scaleA + offsetA, b * scaleB + offsetB)` with a per-frame
  operation: add, subtract, multiply, divide, minimum, maximum, power, absolute difference,
  normalized difference (NDVI), or a unary absolute/square root/log/exp/floor/ceil/round
  (half to even) on `a`, then an optional clamp (`clampMinimum`, `clampMaximum`). Domain errors give NaN.
  An optional `mask` input (nonzero keeps the cell) marks a cell nodata: the result is NaN.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {getGPUWeightedOverlayParameterLength, GPUWeightedOverlay, getGPUWeightedOverlayParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const stack: NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['stack']>;
declare const width: NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['cellCount']>;
declare const height: NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['cellCount']>;
declare const remapBreaks: NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['remapBreaks']>;
declare const remapValues: NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['remapValues']>;
declare const score: NonNullable<NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['output']>['score']>;
declare const scoreRange: NonNullable<NonNullable<ConstructorParameters<typeof GPUWeightedOverlay>[0]['output']>['scoreRange']>;
const overlayParameters = new GPUParameterBuffer(device, {
  id: 'overlay', format: 'float32', length: getGPUWeightedOverlayParameterLength(3)
});
graph.add(new GPUWeightedOverlay({
  stack, layerCount: 3, cellCount: width * height,
  parameters: overlayParameters.importToGraph(graph),
  remapBreaks, remapValues, maximumBreakCount: 4, // optional per-layer tables
  output: {score, scoreRange}
}));
overlayParameters.write(getGPUWeightedOverlayParameterValues({
  layers: [
    {weight: 0.5, inputMinimum: 0, inputMaximum: 30, invert: true}, // slope: flatter is better
    {weight: 0.3, mode: 'table', breakCount: 4},            // land cover classes
    {weight: 0.2, inputMinimum: 0, inputMaximum: 5000}            // distance to roads
  ],
  normalizeWeights: true
})); // no recompile
```

Every contributor is one invocation per cell reading inputs in fixed order, so results are
deterministic per device. Backends may contract `a * b + c` into an FMA (Metal does), so scores
and scaled operands can differ from an unfused CPU evaluation by a few roundings; reclassify,
conditional, extremes, sums, frequencies, and counts match a CPU oracle bit for bit.

#### `GPURasterArithmetic`

Operands `a` and `b` accept published buffer or texture raster bands alongside legacy float32
views. Supply `grid` for a band; validity and the native sentinel are applied before band calibration.
The operation's per-frame scale and offset then apply to those calibrated values. The top-level
`noDataValue` applies only to legacy operands. An absent `b` still uses `constantB`, including when
that constant equals the legacy sentinel. All band metadata is compile-time; buffer contents and
validity are borrowed and reread on every encoding.

Scales two rasters and combines them per cell; here near-infrared reflectance after the fire minus before it.

::lens{scenario=gpu-raster.raster-arithmetic rung=result caption="Change in near-infrared reflectance; the burn scar is the strongest decrease."}

`getGPURasterArithmeticParameterValues` throws for an unsupported `operation` before writing to the destination array.

{/* parameters: GPURasterArithmetic generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterArithmetic` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterArithmetic`.

- Packer: `getGPURasterArithmeticParameterValues(settings)`, writes `GPU_RASTER_ARITHMETIC_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPURasterArithmeticParameterValues`:

| Field | Type | Description |
|---|---|---|
| `operation` | `GPURasterBinaryOperation \| GPURasterUnaryOperation` | Operation applied to the scaled operands. |
| `scaleA` (optional) | `number` | `a' = a * scaleA + offsetA`. Defaults to 1. |
| `offsetA` (optional) | `number` | Defaults to 0. |
| `scaleB` (optional) | `number` | `b' = b * scaleB + offsetB`. Defaults to 1. |
| `offsetB` (optional) | `number` | Defaults to 0. |
| `constantB` (optional) | `number` | `b` when no `b` view is bound. Defaults to 0. |
| `clampMinimum` (optional) | `number` | Optional output clamp lower bound. Defaults to `-Infinity`. |
| `clampMaximum` (optional) | `number` | Optional output clamp upper bound. Defaults to `+Infinity`. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterArithmetic */}

::lens{scenario=gpu-raster.raster-arithmetic rung=datum datum=2400 caption="One burn-scar cell: raw digital numbers are checked for no data, scaled, then subtracted."}
::lens{scenario=gpu-raster.raster-arithmetic rung=formula caption="Check the raw values for no data, scale each, subtract, and keep NaN for missing input."}
::lens{scenario=gpu-raster.raster-arithmetic rung=kernel caption="One invocation per cell evaluates the operation chosen in the parameters."}
::lens{scenario=gpu-raster.raster-arithmetic rung=graph caption="A single per-cell node reads both dates and writes the difference."}

#### `GPURasterCellStatistics`

Reduces a stack of aligned rasters to one statistic per cell; here the mean of near-infrared before and after.

::lens{scenario=gpu-raster.raster-cell-statistics rung=result caption="Mean near-infrared reflectance over both dates; cells missing either date are NaN."}

{/* parameters: GPURasterCellStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterCellStatistics` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterCellStatistics`.

- Packer: `getGPURasterCellStatisticsParameterValues(settings?)`, writes `GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPURasterCellStatisticsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `noDataPolicy` (optional) | `'propagate' \| 'ignore'` | `'ignore'` (default, ArcGIS "DATA"): statistics use the valid layers of each cell. `'propagate'`: any nodata layer makes the cell nodata. |
| `minimumValidCount` (optional) | `number` | Cells with fewer valid layers are nodata. Defaults to 1. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterCellStatistics */}

::lens{scenario=gpu-raster.raster-cell-statistics rung=datum datum=2400 caption="One cell: both layers are checked for validity, summed in order and divided by the count."}
::lens{scenario=gpu-raster.raster-cell-statistics rung=formula caption="Mean of the valid layers, written only when enough layers are valid."}
::lens{scenario=gpu-raster.raster-cell-statistics rung=kernel caption="Each invocation sweeps its layers in fixed order and counts the valid ones."}
::lens{scenario=gpu-raster.raster-cell-statistics rung=graph caption="One moments node reads the stack and writes the mean."}

#### `GPURasterConditional`

Chooses one of two values per cell by comparing a raster with a threshold; here friction from built-up land.

::lens{scenario=gpu-raster.raster-conditional rung=result caption="Friction by land cover: 0.4 where WorldCover says built-up, 1 elsewhere."}

`getGPURasterConditionalParameterValues` throws for an unsupported `comparison` before writing to the destination array.

{/* parameters: GPURasterConditional generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterConditional` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterConditional`.

- Packer: `getGPURasterConditionalParameterValues(settings?)`, writes `GPU_RASTER_CONDITIONAL_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPURasterConditionalParameterValues`:

| Field | Type | Description |
|---|---|---|
| `comparison` (optional) | `GPURasterComparison` | Comparison of `conditionValues` against `threshold`. Ignored with a `mask`. Defaults to `'>'`. |
| `threshold` (optional) | `number` | Threshold, or the inclusive lower bound for `'between'`. Defaults to 0. |
| `upperThreshold` (optional) | `number` | Inclusive upper bound for `'between'`. Defaults to `threshold`. |
| `constantA` (optional) | `number` | Value used where the condition holds when no `a` view is bound. Defaults to 1. |
| `constantB` (optional) | `number` | Value used where the condition fails when no `b` view is bound. Defaults to 0. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterConditional */}

::lens{scenario=gpu-raster.raster-conditional rung=datum datum=1893 caption="Greenville cell: the comparison is true, so the first value is chosen."}
::lens{scenario=gpu-raster.raster-conditional rung=formula caption="Compare the land cover with the threshold and take the branch it selects."}
::lens{scenario=gpu-raster.raster-conditional rung=kernel caption="One invocation compares and selects; the unchosen branch is never read for no data."}
::lens{scenario=gpu-raster.raster-conditional rung=graph caption="A single select node reads the land cover and writes the friction."}

#### `GPURasterReclassify`

Maps raster values through ascending breaks to class values; here land cover codes to suitability ranks.

::lens{scenario=gpu-raster.raster-reclassify rung=result caption="Suitability rank per land cover class, from 1 for water to 5 for cropland."}

{/* parameters: GPURasterReclassify generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterReclassify` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterReclassify`.

- Packer: `getGPURasterReclassifyParameterValues(settings)`, writes `GPU_RASTER_RECLASSIFY_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPURasterReclassifyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `breakCount` | `number` | Number of active ascending breaks, at most the contributor's `maximumBreakCount`. |
| `closed` (optional) | `'left' \| 'right'` | Which side of each interval is closed. `'left'` (default) gives intervals `[b[k - 1], b[k])`, so the class is the number of breaks `<= value`; `'right'` gives `(b[k - 1], b[k]]`, so the class is the number of breaks `< value`. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterReclassify */}

::lens{scenario=gpu-raster.raster-reclassify rung=datum datum=1526 caption="One cropland cell: count the breaks at or below its code, then look up the rank."}
::lens{scenario=gpu-raster.raster-reclassify rung=formula caption="The interval index is the number of breaks at or below the value; the rank is its table entry."}
::lens{scenario=gpu-raster.raster-reclassify rung=kernel caption="A binary search over the breaks classifies each cell in one invocation."}
::lens{scenario=gpu-raster.raster-reclassify rung=graph caption="A single classify node reads the codes, breaks and class values."}

#### `GPUWeightedOverlay`

Scores each cell as a weighted sum of remapped layers; here land cover and elevation suitability.

::lens{scenario=gpu-raster.weighted-overlay rung=result caption="Suitability from land cover (weight 0.7) and elevation (weight 0.3), on a 0–1 scale."}

{/* parameters: GPUWeightedOverlay generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUWeightedOverlay` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWeightedOverlay`.

- Packer: `getGPUWeightedOverlayParameterValues(settings, target?, options?)`, writes `getGPUWeightedOverlayParameterLength(...)` `float32` values.
  - `target` (`Float32Array`): Optional destination of at least `getGPUWeightedOverlayParameterLength(layers)`.
  - `options` (`{hasTables?: boolean}`): `hasTables: false` declares that the overlay was built without remap tables, so a `'table'` layer throws here instead of scoring NaN (nodata) on every cell. Defaults to true.

Parameter-buffer settings packed by `getGPUWeightedOverlayParameterValues`:

| Field | Type | Description |
|---|---|---|
| `layers` | `readonly GPUWeightedOverlayLayerSettings[]` | One record per input layer, in stack order. |
| `normalizeWeights` (optional) | `boolean` | Divide the weighted sum by the sum of absolute weights of the contributing layers. |
| `noDataPolicy` (optional) | `'propagate' \| 'ignore'` | `'propagate'` (default): a nodata input makes the cell nodata. `'ignore'`: nodata layers are skipped (and excluded from weight normalization); a cell with no valid layer is nodata. |

{/* /parameters */}

#### How it computes

{/* lens:GPUWeightedOverlay */}

::lens{scenario=gpu-raster.weighted-overlay rung=datum datum=1893 caption="Greenville cell: each layer is remapped through its table, then weighted and summed."}
::lens{scenario=gpu-raster.weighted-overlay rung=formula caption="Each layer is remapped by its break table; the score is the weighted sum."}
::lens{scenario=gpu-raster.weighted-overlay rung=kernel caption="One invocation remaps every layer and accumulates the weighted sum in layer order."}
::lens{scenario=gpu-raster.weighted-overlay rung=graph caption="A single score node reads the stack, break tables and weights."}

## `GPURasterStretch`

Optional output.validCount carries the exact uint32 valid population. The legacy float32 statistics
row remains rounded above 2^24.

Rescales a raster to 0–1 between its smallest and largest valid values, with optional percentile, equalize, gamma and sigmoid.

::lens{scenario=gpu-raster.raster-stretch rung=result caption="Near-infrared reflectance after the fire, stretched between its smallest and largest valid values."}

Contrast stretches and colormap lookups for a float32 raster, computed on the GPU every frame with
no readback: a linear min/max stretch, a percentile stretch (for example 2%/98%), and histogram
equalization, with optional display gamma (`t^(1/gamma)`, so `gamma > 1` brightens, as in rio-color
and GIMP levels) and sigmoidal contrast (normalized so 0 and 1 are fixed). GDAL has no gamma; its
`-exponent e` (`gdal_translate`, VRT) is `t^e`, so it equals `gamma: 1 / e`. Outputs (any subset): per-cell `stretched` values in `[0, 1]`, packed rgba8 `colors`
(`r | g << 8 | b << 16 | a << 24`) through a per-frame `palette` (nearest or linear), a `lut` of
`lutSize` normalized values with optional `lutColors`, the `histogram`, and an 8-row `statistics`
row `[domainMinimum, domainMaximum, lo, hi, validCount, binWidth, 0, 0]` (`GPU_RASTER_STRETCH_STATISTICS_INDEX`).

`values` accepts a published `GPURasterBand` as well as a legacy float view. Band validity,
native no-data and calibration are resolved through the published raster primitives before both
statistics and application. Band samples must be finite; legacy infinities retain their documented
clamping behavior. `noDataValue` applies only to legacy views. `mask` remains an additional cell
filter, while `regionMask` filters statistics only. Only the grid prefix of padded band views is
used; band metadata is compile-time and band contents/validity are per-frame. Construction validates
the same band metadata limits as reclassify and conditional above.

Statistics (exact min/max, a `binCount` histogram, its CDF) come from the valid, finite cells inside a
per-frame window `[column0, row0, column1, row1)` and an optional per-frame `regionMask`; the apply
step always covers every cell. A viewport mask (for example from `GPURegionMask`) gives QGIS-style
"stretch to visible extent" per frame. Percentile settings are percentages in `[0,100]`, not fractions:

| Fraction used in other APIs | Stretch percentage |
| --- | --- |
| `.95` | `95` |
| `[.02, .98]` | `[2, 98]` |

`getGPURasterStretchParameterValues({percentiles: [2, 98]})` packs `[.02, .98]`
into its two percentile slots (within float32 rounding). The domain is `'auto'` (exact min/max) or an explicit
`[min, max]`. Percentile bounds use the rank rule of the published `GPURasterGlobalPercentile`: the bin
that holds order statistic `floor((N - 1) * p)` of the `N` counted cells, reported at its centre, so they
are within half a `binWidth` of that order statistic; with an automatic domain `p = 0` and `p = 1` are the
exact minimum and maximum. (Ten values 0, 10, ..., 90 at `p = 0.98` give 80.02; NumPy's default linear
rule gives 88.2.) Equalization uses the rule of the published `GPURasterContrast` and OpenCV
`equalizeHist`, `(cdf[bin] - cdfFirst) / (total - cdfFirst)` with `cdfFirst` the cumulative count of the
first occupied bin: it depends only on ranks, so the smallest value maps to 0, the largest to 1 and three
equally frequent values map to 0, 0.5 and 1. NaN, the applicable no-data sentinel, and cells
rejected by band validity or `mask` are nodata (`stretched` NaN, `colors` 0). A constant raster (`lo == hi`) maps values below to 0,
equal to 0.5, above to 1; with an automatic domain and no included cell, `statistics` is NaN and
`validCount` 0.

```ts
import {GPURasterStretch, getGPURasterStretchParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const values: NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['values']>;
declare const grid: NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['grid']>;
declare const stretchParameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const viewportMask: NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['regionMask']>;
declare const palette: NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['palette']>;
declare const colors: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['output']>['colors']>;
declare const lut: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['output']>['lut']>;
declare const histogram: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['output']>['histogram']>;
declare const statistics: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterStretch>[0]['output']>['statistics']>;
const stretch = new GPURasterStretch({
  values, grid, noDataValue: -9999,
  binCount: 1024, lutSize: 256, // topology
  parameters: stretchParameters.importToGraph(graph),
  regionMask: viewportMask, // optional, contents per frame
  palette, // uint32 rgba8, contents per frame
  output: {colors, lut, histogram, statistics}
});
graph.add(stretch);
stretchParameters.write(getGPURasterStretchParameterValues({
  mode: 'percentile', percentiles: [2, 98], gamma: 0.8, sigmoidContrast: 4, paletteInterpolation: 'linear'
})); // no recompile
```

Pipeline: order-preserving integer min/max keys, integer-atomic histogram, `GPUScan` CDF, finalize,
lookup table, apply; every step is deterministic. Mode, domain, percentiles, window, gamma,
sigmoid, palette interpolation, mask, and palette contents never recompile.

#### How it computes

{/* lens:GPURasterStretch */}

::lens{scenario=gpu-raster.raster-stretch rung=datum datum=1791 caption="The brightest cell: its value sits at the top of the domain and maps to 1."}
::lens{scenario=gpu-raster.raster-stretch rung=formula caption="Subtract the lower bound, divide by the domain width and clamp to 0–1."}
::lens{scenario=gpu-raster.raster-stretch rung=kernel caption="The apply pass maps every cell through the bounds the statistics passes found."}
::lens{scenario=gpu-raster.raster-stretch rung=graph caption="Extent, histogram, scan, finalize and apply nodes run in order."}

{/* parameters: GPURasterStretch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterStretch` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterStretch`.

- Packer: `getGPURasterStretchParameterValues(settings?)`, writes `GPU_RASTER_STRETCH_PARAMETER_LENGTH` (16) `float32` values.

Parameter-buffer settings packed by `getGPURasterStretchParameterValues`:

| Field | Type | Description |
|---|---|---|
| `window` (optional) | `readonly [number, number, number, number]` | Statistics window `[column0, row0, column1, row1)` in cells; clamped to the raster. Defaults to the whole raster. Only statistics (min/max, histogram) use it: the apply step runs on all cells. |
| `domain` (optional) | `readonly [number, number] \| 'auto'` | `'auto'` (default) takes the exact minimum and maximum of the included valid cells, or an explicit `[min, max]` with `min <= max`. Cells outside an explicit domain are not counted in the histogram and clamp to 0 or 1 when applied. |
| `mode` (optional) | `GPURasterStretchMode` | `'linear'` (default) maps the domain to `[0, 1]`. `'percentile'` maps the `percentiles` of the histogram, each taken as the centre of the bin that holds order statistic `floor((N - 1) * p)` (the rule of the published `GPURasterGlobalPercentile`). `'equalize'` maps through the histogram CDF as `(cdf[bin] - cdfFirst) / (total - cdfFirst)` (the rule of the published `GPURasterContrast`). |
| `percentiles` (optional) | `readonly [number, number]` | Percentile mode: `[low, high]` in percent, `0 <= low <= high <= 100`. Defaults to `[2, 98]`. |
| `gamma` (optional) | `number` | Display gamma: applies `t' = t ** (1 / gamma)` after the mode, as rio-color and GIMP levels do, so `gamma > 1` brightens and `gamma < 1` darkens. Finite and positive, defaults to 1. GDAL has no gamma; its `-exponent e` (`gdal_translate`, VRT) is `t ** e`, so it equals `gamma: 1 / e`. |
| `sigmoidContrast` (optional) | `number` | Sigmoidal contrast (rio-color / ImageMagick style) applied after gamma, normalised so 0 maps to 0 and 1 to 1. Zero or undefined disables it; otherwise `(0, 80]`. |
| `sigmoidMidpoint` (optional) | `number` | Sigmoid midpoint in `(0, 1)`. Defaults to 0.5. |
| `paletteInterpolation` (optional) | `'linear' \| 'nearest'` | Palette lookup: `'nearest'` (default) or `'linear'` channel interpolation. |

{/* /parameters */}

## `GPUScalarFieldPersistence`

`GPUScalarFieldPersistence` from `@luma-contributors/analysis/raster-analysis` computes
zero-dimensional persistence on a raster. Use `'sublevel'` (the default) to track minima
as regions grow upward, or `'superlevel'` to track maxima as regions grow downward. When
regions merge, the elder rule pairs the younger birth with the merge cell. Each connected
valid island has one essential birth.

Pass `grid`, a buffer- or texture-backed `scalarField`, and a one-row `float32` parameters
view. Pack the cutoff with `getGPUScalarFieldPersistenceParameterValues(persistenceThreshold)`
and write it before submission. The cutoff defaults to zero in the packer. Connectivity
defaults to four edge neighbors. Set `connectivity: 8` to include diagonals. Distances and
the affine do not enter the topology. Missing and nonfinite samples are barriers. Equal
calibrated float32 values, including signed zeros, activate in row-major cell order.
Calibration and persistence subtraction follow the device's float32 handling of subnormals.

| Caller-owned view | Format and length | Contents |
| --- | --- | --- |
| `output.pairs.ids` | `uint32`, pair capacity | Birth cell IDs in ascending row-major order. |
| `output.pairs.deathCells` | `uint32`, pair capacity | Merge cell ID, or `0xffffffff` for an essential birth. |
| `output.pairs.values` | `float32x2`, pair capacity | Calibrated birth and death values. Essential deaths use `+Infinity` for sublevel or `-Infinity` for superlevel. |
| `output.labels` | `uint32`, one row per cell | Retained birth cell ID, or `0xffffffff` for a missing cell. |
| `output.pairs.status` | Four one-row `uint32` views | `count`, `requiredCount`, `overflow`, and `complete`. |

Finite pairs whose float32 persistence is strictly below the cutoff are canceled. A pair
with persistence equal to the cutoff is retained. Zero keeps all births, including
zero-persistence pairs. Essential births and differences larger than the largest finite
float32 survive every usable cutoff.

Retained births seed a rooted minimum spanning forest over raster adjacencies. An edge
enters at the later endpoint's activation rank. Ties use the row-major source cell, followed
by east, southwest, south, and southeast, skipping diagonals for four-connectivity. An edge
can join two regions when at most one contains a retained birth. Every labeled cell can reach
its birth along cells with the same label.

Only pair rows below `count` are live. `requiredCount` is the exact filtered pair count.
`overflow` is one when that count exceeds capacity. A pair capacity of zero still reports
the required count and produces the same labels. Empty pair columns may share backing
storage. `complete` is one when the cutoff is usable, the label forest converged, and
the pair list fits. An invalid cutoff written directly to the GPU view produces zero pairs,
missing labels, and `complete = 0`.

The grid and pair capacity are each limited to 262,144 rows, subject to the device's storage
binding limit. Add the contributor with `graph.add(contributor)`. The band contents and
cutoff can change between submissions. Grid and band metadata, view layouts, capacity,
connectivity, and filtration are fixed at construction.

{/* lens:GPUScalarFieldPersistence */}

### `GPUScalarFieldPersistenceOperation`

Use the graph operation form for a buffer-backed band. Pass logical graph value names for
the band storage, optional validity, packed cutoff, and every output. The operation declares
one label per grid cell, three pair columns of `pairCapacity` rows each, and four scalar
status views. Its filtration, connectivity, and replay semantics match the contributor.

{/* parameters: GPUScalarFieldPersistence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUScalarFieldPersistence` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUScalarFieldPersistence`.

- Packer: `getGPUScalarFieldPersistenceParameterValues(persistenceThreshold?)`, writes `GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH` (1) `float32` values.
  - `persistenceThreshold` (`unknown`)

{/* /parameters */}

## `GPUSegmentationTopologyCleanup`

Import `GPUSegmentationTopologyCleanup` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPUSegmentationTopologyCleanup(props))`. Pass a buffer-backed
`float32` probability band with identity calibration and optional validity and nodata. Supply
packed `uint32` class and instance proposals in the native row order of a grid with a finite,
invertible affine. Samples at or above the probability threshold require class IDs in
[1, 0xfffffffe] and instance IDs in [1, instanceCount]. Below the threshold, proposal values
are ignored. Unusable probabilities,
nodata samples, zero validity and malformed foreground proposals become missing cells.

Pack `[probabilityThreshold, persistenceThreshold]` with
`getGPUSegmentationTopologyCleanupParameterValues` and write it to a `GPUParameterBuffer`.
Thresholds default to 0.5 and 0. Probabilities and thresholds accept signed zero and positive
normal float32 values up to 1. Subnormal samples become missing, and subnormal thresholds
are invalid. The band and proposal contents and the packed thresholds can change between
submissions. The affine, band metadata, view layouts, rule table and budget are fixed at
construction. Outputs retain the input affine and row order.

At the inclusive probability cut, four-neighbor foreground components use superlevel H0
persistence. Finite lifetimes strictly below the persistence threshold remove components.
Each `forbiddenAdjacencies` record has a unique nonempty `name` and a unique unordered pair
of foreground IDs, `firstClass` and `secondClass`. The lower-probability side of each forbidden
four-edge contact becomes background. Ties clear the later row-major cell. Contacts use the
same label snapshot. Each instance then keeps its largest four-connected piece, breaking
size ties by the earliest row-major root.

The pruned mask defines the background cut. Demoted foreground cells enter at the greatest
supported level below the probability threshold, or at the negative minimum normal float32
at a zero cut. The background uses eight-neighbor sublevel H0 persistence and a one-cell
exterior halo. Holes touching missing data are preserved. Each four-connected piece of an
eligible short-lived hole inherits both labels from its earliest surviving four-edge donor
whose class is compatible along the whole piece boundary. A piece without a compatible
donor remains background and clears `complete`.

Pass caller-owned `uint32` `output.classes`, `output.instanceIds` and `output.validity` views
with one row per cell. Both label planes use 0 for background and 0xffffffff for missing.
Validity is one for usable cells, including valid background. Status fields are one-row
`uint32` views in `output.status`.

| Status view | Meaning |
| --- | --- |
| `iterationCount` | Greatest executed round count among the four component solvers. |
| `converged` | One when the component solvers converge. A hole without a compatible donor can still clear `complete`. |
| `iterationLimitReached` | One when a component solver exhausts its round budget. |
| `complete` | One when all stages complete and every eligible hole piece is repaired. |

If foreground persistence or the foreground solve is incomplete, the original cut feeds
adjacency and instance cleanup. Instance solver exhaustion leaves the adjacency result.
Incomplete background or repair stages retain the pruned mask. Invalid packed parameters
publish missing labels and zero validity and status. Logically disjoint output views can
share a buffer across separate dispatches. Co-bound outputs require disjoint aligned binding
ranges.

Use one raster per operation. The bound `(width + 2) * (height + 2) <= 262144` includes the
halo. `instanceCount` ranges from one through the unpadded cell count, at most 32 named
adjacency pairs are supported, and `maximumIterations` ranges from 1 through 64 with a
default of 32. The device must support WebGPU, eight storage bindings, a 256-thread
linear workgroup, and the grid's storage and dispatch requirements.

{/* lens:GPUSegmentationTopologyCleanup */}

### `GPUSegmentationTopologyCleanupOperation`

Use logical graph value names for probability storage, optional validity, both label
proposals, packed thresholds and every destination. The operation declares one class,
instance and validity row per cell and four one-row status views. It uses the same rules,
limits and replay semantics as the contributor.

{/* parameters: GPUSegmentationTopologyCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSegmentationTopologyCleanup` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUSegmentationTopologyCleanup`.

- Packer: `getGPUSegmentationTopologyCleanupParameterValues(probabilityThreshold?, persistenceThreshold?)`, writes `GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH` (2) `float32` values.
  - `probabilityThreshold` (`unknown`)
  - `persistenceThreshold` (`unknown`)

{/* /parameters */}

## `GPUTiledSegmentationTopologyCleanup`

Import `GPUTiledSegmentationTopologyCleanup` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPUTiledSegmentationTopologyCleanup(props))`. Run
`GPUSegmentationTopologyCleanup` on each disjoint, halo-free tile core. Pass its three output
planes and four status words in `tiles[].cleanup`, with `pixelBounds` in half-open global pixel
coordinates. Supply the common `grid`, a packed, identity-calibrated `float32` `probability` band
with optional nodata and validity, and the packed two-word `parameters` view. Probability samples
and cutoffs use signed zero or normal float32 values in [0, 1]. Graph declaration leaves submission
and readback to the caller.

With multiple tiles, missing observations and coverage gaps are barriers. The adapter recomputes
four-connected components within each tile instance after masking missing or malformed samples.
One instance can contain several classes. If a local solve exhausts the budget, eligible cells
enter the seam solver as singleton labels and `complete` clears.

Every tile in a multi-tile submission supplies one packed `uint32` `seamEvidence.values` word per
cell in core row order. Use one common `seamEvidence.kind` across the submission. For
`neighbor-mask`, a cell's `GPU_TILE_SEAM_NEIGHBOR_BITS.east` or `.south` bit approves the next
cell in that direction. Approve a pair only when it represents the same instance. For
`watershed-equivalence`, two equal global basin keys approve the border pair. Key zero is valid
and `0xffffffff` means there is no evidence. Both modes require a shared four-edge border and
valid foreground of the same class on both sides. Tile-local instance IDs are scoped to their
own tiles.

The global pass retains original probabilities consistent with the tile masks. For other usable
samples it selects the nearest supported float32 on the correct side of the cutoff. At a zero
cutoff the multi-tile pass uses the smallest positive normal float32 so background is
representable. The global cleanup evaluates persistence, forbidden contacts, instance connectivity
and hole repair after local decisions. Prior local removals and fills can change the result
relative to cleanup of the original monolithic proposals.

Supply caller-owned packed `uint32` `output.classes`, `output.instanceIds` and `output.validity`
views with one row per global cell, in input affine order. Background uses zero and missing labels
use `0xffffffff` with validity zero. A surviving multi-tile instance ID is one plus its reconciled
minimum global row-major cell index. A repaired hole takes the donor's instance ID. A single tile
copies its in-core planes and all four status words exactly. Locations outside that core are missing.

Each status view is a packed one-row `uint32`. In the multi-tile path `iterationCount` is the
largest round count across stages, `converged` requires every solve to converge, and
`iterationLimitReached` records exhaustion in any stage. `complete` requires complete tile
certificates, reconciliation and global cleanup. Incomplete stages still publish their available
outputs.

Use 1–256 tile cores on a grid with `(width + 2) * (height + 2) <= 262144`, including the
persistence halo. Supply at most 32 named forbidden adjacency pairs and `maximumIterations` from
1 to 64 (default 32) for each solve in the adapter. The layout and budget together must fit
the 32,768-command graph limit. Multi-tile execution needs eight WebGPU storage bindings, support
for 256-thread linear workgroups, and enough device storage and dispatch capacity. The grid, core
bounds, evidence mode, layouts, band metadata, forbidden pairs and round budget are fixed at
construction. View contents can change between submissions.

{/* lens:GPUTiledSegmentationTopologyCleanup */}

{/* parameters: GPUTiledSegmentationTopologyCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTiledSegmentationTopologyCleanup` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTiledSegmentationTopologyCleanup`.

- Packer: `getGPUSegmentationTopologyCleanupParameterValues(probabilityThreshold?, persistenceThreshold?)`, writes `GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH` (2) `float32` values.
  - Input port: `parameters`.
  - `probabilityThreshold` (`unknown`)
  - `persistenceThreshold` (`unknown`)

{/* /parameters */}

## `GPUVolumeIsosurface`

Import `GPUVolumeIsosurface` from `@luma-contributors/analysis/raster-analysis` and add it with
`graph.add(new GPUVolumeIsosurface(props))`. Supply packed `float32` scalar samples and
optional packed `uint32` sample validity, where zero marks missing data. Sample `(x, y, z)`
uses row `x + nx * (y + ny * z)` and sits at `origin + spacing * (x, y, z)`. Origin
locates the first sample in local Cartesian coordinates. Each axis requires at least two
samples and positive normal float32 spacing. The volume may hold up to 8,388,608 samples.

Extraction considers cubes with eight finite, valid samples. Samples equal to the isovalue
belong to the greater side. Grid-edge crossings use linear interpolation with an exact
weighted numerator and a range-scaled division, which preserves small coordinates when
large terms cancel. Crossings round to the nearest float32 value, with ties to even, and
stay between the representable source-edge endpoints. Adjacent cubes share each grid-edge
vertex ID. Grid-edge normals use interpolated finite differences. Private fan normals use
the analytic trilinear gradient at the fan vertex. Both point toward increasing field and
normalize with a common exponent after correcting each component for axis spacing. A zero
gradient uses the increasing-field direction along the crossing axis. A private fan vertex
uses the contour's first crossing edge for this fallback.

The asymptotic face decider compares the products of opposite corners after subtracting the
isovalue. It uses a range-scaled float32 filter for clearly separated products and an exact
signed integer sum of six expanded float32 products near a tie. The A–C connection in
canonical face order wins an exact tie. This gives incident cubes the same face segments
with opposite winding. The default `topology: 'face-decider'` mode fills each cube contour
independently. When every boundary fan would add a diagonal on a cube face, it bisects the
trilinear field from the contour centroid toward an opposite-sign corner to locate a private
fan vertex to float32 precision. Volume boundaries and missing samples can leave open edges.
Iso-equal corners and float32 position collapse can yield degenerate triangles.

The exact face fallback, GPU affine bounds and coordinates, and edge-crossing numerators and
midpoint comparisons accumulate products in signed 19-word integers in units of `2^-298`.
The shared exact float32 product routine accepts an integer factor for grid-index terms.
The isosurface operation converts accumulator values to scaled magnitudes for interpolation
and uses exact comparisons with adjacent float32 midpoints before clamping the result to
the source edge.

Pass caller-owned `float32x3` positions and normals, `uint32x3` indexed triangles and
`uint32` source cube rows. The positions and triangles view lengths set independent
capacities. The normals and source rows must match their corresponding capacities. Each
geometry view is capped at 11,184,810 rows and by the device storage binding limit.
Two GPU prefix scans give the exact required totals.

| Status view | Meaning |
| --- | --- |
| `count` | Live triangle and source row count. The prefix ends at triangle capacity or at the first triangle with an unavailable vertex. |
| `requiredCount` | Exact number of triangles before truncation. |
| `vertexCount` | Live position and normal count, clamped to vertex capacity. |
| `requiredVertexCount` | Exact number of vertices before truncation. |
| `overflow` | One when either capacity dropped rows. |
| `complete` | One when extraction over eligible cells fits both capacities and the current parameters are valid. In `'mc33'` mode, every eligible cell must also have resolved topology. |

All six status views are one-row `uint32` buffers. View tails are unspecified, and some
live vertices may be unreferenced after truncation. A count-only submission can use a
shared zero-row placeholder for positions and normals. Read the required counts before
resizing. If either exceeds the row cap or device limit, extract smaller subvolumes with
one shared sample layer at each partition boundary. Each subvolume emits its own indices.
Weld seam vertices when combining the results into one indexed mesh. A 160³ checkerboard
can exceed the vertex cap from grid-edge crossings alone.

Values and validity can change on each submission. For live origin, spacing or isovalue,
write the seven words from `getGPUVolumeIsosurfaceParameterValues(grid, isovalue)` into
a `GPUParameterBuffer` view. The isovalue defaults to zero. The extractor checks
unrounded displacement and the positive endpoint limit before affine arithmetic. Invalid
raw parameters yield zero counts, no overflow and `complete=0`. Dimensions, spatial context,
view identities, capacities and optional view presence are fixed at construction.

### Interior topology

Pass `topology: 'mc33'` at construction to resolve interior connectivity of the trilinear
interpolant. Both modes use the shared-face asymptotic decider. When a cube has multiple
contour cycles, the interior test uses the extrema of the quadratic slice determinant
`A(t) C(t) - B(t) D(t)` and the signs of the slice corners. Float32 uncertainty bounds scale
with the operands. An inconclusive sweep retries orthogonal axes from the original boundary
connectivity. Two cycles that separate the same pair of connected regions bound an annulus.
Other cycles retain their individual fills.

The annular strip preserves the directed boundary segments. When a strip diagonal would lie
on a cube face, the extractor splits it with a cell-private bridge vertex displaced toward
the cube center. The bridge normal uses the trilinear gradient there. The MC33 route budgets
at most 36 triangles and 12 cell-private vertices per cube. The sample, geometry-row and
device binding limits above also apply.

An eligible cube with an iso-equal corner, an exact checkerboard face tie or an unresolved
interior test falls back to the face-decider fill and clears `complete`. An eligible cube
with an iso-equal corner can clear `complete` even when it emits no triangles. Counts
describe the resulting mesh, and `overflow` reports capacity loss. The topology status
covers indexed cell connectivity. The planar triangles can still fold or collapse at
float32 precision. Grid and validity boundaries can leave open edges. Smaller volumes
at the same resolution can share a sample layer. Adaptive LOD seams remain open.

{/* lens:GPUVolumeIsosurface */}

{/* parameters: GPUVolumeIsosurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVolumeIsosurface` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVolumeIsosurface`.

- Packer: `getGPUVolumeIsosurfaceParameterValues(grid, isovalue?)`, writes `GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH` (7) `float32` values.
  - `isovalue` (`unknown`)

Parameter-buffer settings packed by `getGPUVolumeIsosurfaceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `nx` | `number` | - |
| `ny` | `number` | - |
| `nz` | `number` | - |
| `origin` | `readonly [number, number, number]` | - |
| `spacing` | `readonly [number, number, number]` | - |

{/* /parameters */}

## `GPUVolumeGradient`

Import `GPUVolumeGradient` from `@luma-contributors/analysis/raster-analysis` and add it
with `graph.add(new GPUVolumeGradient(props))`. Supply packed `float32` scalar samples
with `grid.dimensions` set to `[width, height, depth]`. `GPUVolumeGradientGrid` takes the
`dimensions` and `spacing` fields of `GPURepresentationVolumeGrid`. The input, optional validity
and both output bands have one row per sample at `x + width * (y + height * z)`.
`grid.spacing` gives three distances between adjacent samples in native linear units.
An optional `spatialContext` describes a planar frame with a native metric. Recognized
geographic CRSs such as `EPSG:4979` are rejected even when the frame omits its unit.
A projected linear frame such as `EPSG:32633` can supply native spacing.

Interior derivatives use centered differences. On an axis of at least three samples,
`boundary: 'one-sided'` differentiates the quadratic through the nearest three samples
at each edge. The edge stencil subtracts the center value before applying weights,
so a constant field gives zero. A two-sample one-sided axis uses the secant at both
ends. `boundary: 'periodic'` wraps the centered neighbors. On a two-sample periodic
axis the two neighbors are the same opposite sample, so the derivative is zero when
that sample is usable. A singleton axis contributes zero.

The center and every required stencil sample must be finite. Optional source validity
uses nonzero `uint32` flags for usable samples. The caller-owned `float32x3` gradient
stores signed x, y and z derivatives in scalar units per native distance. A missing
stencil sample or a nonfinite derivative gives three NaNs and an output validity word of
zero. A valid gradient has validity one. The one-row `uint32` `output.status.complete`
view certifies that the dense gradient and per-row validity were written with usable
spacing. Invalid runtime spacing clears `complete` and invalidates every row. Each
replay overwrites both output bands and status while preserving the input bands.

Write the three words `[spacingX, spacingY, spacingZ]` from
`getGPUVolumeGradientParameterValues(spacing)` into an optional `parameters` view to
change spacing between submissions. Without that view the contributor uses
`grid.spacing`. Dimensions, boundary, spatial context, view identities, layouts and
optional ports are fixed at construction. Use separate physical buffers for inputs and
outputs. Outputs may share a physical buffer through one graph handle with disjoint,
aligned binding ranges.

Every spacing must be positive and normal in float32. Stencil differences must fit
finite float32 before division by spacing. For example, the secant between −2^127
and +2^127 over distance 2 needs an intermediate subtraction of 2^128, even though
the exact derivative is 2^127. Large offsets can lose precision and tiny values can
flush to zero.

Each original axis is positive and bounded by `maximumVolumeAxis`, taken from the
device's `maxTextureDimension3D`. The original and padded sample counts are each
bounded by `GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES` (8,388,608). If any axis has at
least four samples, the preparation pass pads every short axis to four and uses
the published `GPUFiniteDifference3D` for centered differences on the long axes.
That route uses four bytes of scalar scratch and sixteen bytes of gradient scratch
per padded sample. Publication uses up to seven storage bindings. Device buffer,
binding and dispatch limits apply.

### Optional scalar brick bounds

Supply `output.brickBounds` as a `GPUVolumeGradientBrickBoundsOutput`, with
`brickSize: [brickWidth, brickHeight, brickDepth]`, packed `float32` views `minimum`
and `maximum`, and a packed `uint32` view `validity`. The brick size and view layouts
are fixed at construction. Each brick axis is an integer from 1 through
`GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS` (8). Divide each grid axis length by the
corresponding brick length and round up to obtain `brickColumns`, `brickRows` and
`brickLayers`. Each of the three output bands must have exactly
`brickColumns * brickRows * brickLayers` rows. Brick `(x, y, z)` occupies row
`x + brickColumns * (y + brickRows * z)`.

Bricks partition the original grid starting at sample `(0, 0, 0)` and clip at its high
edges. They use finite original samples with nonzero source validity, or all finite
samples when the source validity view is omitted. A brick with at least one eligible
sample has validity 1 and inclusive minimum and maximum bounds in source scalar units.
A brick with no eligible sample has NaN bounds and validity 0. The kernel preserves
the stored `float32` words for finite extrema, including subnormals and signed zeros.
When both zero signs are present, negative zero sorts before positive zero. A valid
brick can be rejected for a requested scalar below its minimum or above its maximum.
A sampling footprint that crosses a brick edge also needs the bounds of every
adjacent brick it reads.

The brick pass rewrites all three bands on each submission, including when runtime
spacing is unusable. `boundary` controls the gradient stencils and
`output.status.complete` certifies the gradient stage. Omitting `output.brickBounds`
uses the ordinary gradient path. The optional pass adds one command node and uses
caller-owned views, with at most five storage
bindings. It reduces up to 512 samples per brick with one workgroup of 2 to 64 lanes
and up to 512 bytes of workgroup storage. The volume and device limits above apply.
Keep inputs on separate physical buffers from outputs. Writable bands sharing a buffer
must use one graph handle and disjoint, aligned binding ranges.

{/* lens:GPUVolumeGradient */}

{/* parameters: GPUVolumeGradient generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVolumeGradient` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVolumeGradient`.

- Packer: `getGPUVolumeGradientParameterValues(spacing)`, writes `GPU_VOLUME_GRADIENT_PARAMETER_LENGTH` (3) `float32` values.
  - `spacing` (`GPUVolumeGradientGrid['spacing']`)

{/* /parameters */}

## `GPUVolumeVoxelization`

Import `GPUVolumeVoxelization` from `@luma-contributors/analysis/raster-analysis` and add it
with `graph.add(new GPUVolumeVoxelization(props))`. Use a local Cartesian frame for positions,
feature heights, grid origin and voxel size. The grid is axis-aligned with cubic cells. Its
origin is the minimum corner of cell `(0, 0, 0)`. Supply `grid.dimensions` as
`[width, height, depth]` and a four-row `float32` view in `grid.parameters` packed by
`getGPUVolumeVoxelizationParameterValues({origin, voxelSize})`.

The voxel at `(x, y, z)` has index `x + width * (y + height * z)`. Density has one
`uint32` per voxel. Occupancy has `ceil(width * height * depth / 32)` words, with the
least significant bit first and zero padding in the final word. Both outputs are rewritten
on each submission. Use one imported graph handle per physical writable buffer. Disjoint
writable views may share a handle. Use separate backing buffers for point density and
occupancy.

For [connected regions](./occupied-volume-regions.md), add `output.regions`. Each region
view needs a separate buffer. The graph uses nonzero density to label occupied cells.

| Input | Required views and budget | Voxel rule |
| --- | --- | --- |
| `extruded-polygons` | Packed `float32x2` XY positions, three zero-based GeoArrow offset tables, a packed `float32x2` height interval per feature and `crossingCapacity` per feature. | Polygon rasterization determines half-open even-odd coverage at each XY center, including holes. Fill where the Z center belongs to the scene-space interval `[base, top)`. Overlapping features form a union. Density is binary. |
| `mesh` with `mode: 'surface'` | Packed `float32x3` positions, optional `uint32x3` indices and `candidateCapacity`. With no indices, consecutive triples form triangles. | Tests closed triangle-box overlap against the original float32 vertices and scene-space grid planes. Includes face, edge and vertex contact. Density is binary. |
| `mesh` with `mode: 'solid'` | The same mesh views and budget. | Classifies voxel centers by odd parity of +Z crossings strictly above the center, including faces above the grid. Projected edges use a half-open rule. Density is binary. |
| `points` | Packed `float32x3` positions. | Counts points in half-open cells. Near grid planes the original coordinate determines the side. Finite points outside the grid contribute nothing. A positive count sets the occupancy bit. |

Each polygon feature must contain a polygon, each polygon must contain a ring, and each ring
must contain at least three positions. Rings close implicitly. Empty point clouds and meshes
produce empty volumes. Mesh candidate capacity bounds the sum over triangles of clipped voxel
AABBs in surface mode or clipped XY column AABBs for nonvertical triangles in solid mode.
Voxelization clears both volumes if the applicable crossing or candidate budget is exceeded.

Each status field is a caller-owned one-row `uint32` view.

| Status | Meaning |
| --- | --- |
| `invalidCount` | Number of rejected points, triangles, height intervals, offset rows or XY positions, as applicable. Bad polygon offsets or XY positions suppress the entire extrusion volume. |
| `candidateOverflow` | One when a mesh candidate budget or a per-feature polygon crossing budget is exceeded. |
| `complete` | One when placement is valid and there is no detected invalid input or overflow, subject to the geometry assumptions below. Invalid placement clears both volumes and this flag. |

Grid dimensions, geometry route, budgets, view identities and spatial context are fixed for a
compiled graph. Rewrite the view contents, including origin and voxel size, between submissions.
Voxel size must be a positive normal float32 value. Each axis has 1 to 8,192 cells, and the two
outputs together may use at most 32 MiB. Inputs permit up to 32 extruded features, 1,048,576
geometry rows per plane plus terminal offset rows, and 1,048,576 crossings per footprint.
Meshes permit up to 33,554,432 candidates. Mesh XYZ and footprint XY are limited to
±1,048,576 in normalized voxel units. Device binding limits also apply.

Solid parity assumes a watertight mesh without duplicated faces. An open mesh returns literal
ray parity and can fill exterior cells. Solid mode classifies normalized float32 vertices, so
use tile-local coordinates to preserve thin features. Completeness assumes valid ring nesting.
Translated or rescaled XY grids can revisit all of the active feature's edges at each
rasterizer boundary cell during footprint refinement.

{/* lens:GPUVolumeVoxelization */}

{/* parameters: GPUVolumeVoxelization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVolumeVoxelization` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVolumeVoxelization`.

- Packer: `getGPUVolumeVoxelizationParameterValues(placement)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUVolumeVoxelizationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number, number]` | Minimum corner of cell (0, 0, 0), in local Cartesian coordinates. |
| `voxelSize` | `number` | Cubic voxel edge length in the same units as the input positions. |

{/* /parameters */}

## `GPUVolumeOccupancyFusion`

Import `GPUVolumeOccupancyFusion` from `@luma-contributors/analysis/raster-analysis` and add
it with `graph.add(new GPUVolumeOccupancyFusion(props))`. Unproject depth or range measurements
into ray origins and endpoints in a common local Cartesian frame before fusion. Supply the dense
voxelization grid's `dimensions` and a four-word `float32` view from
`getGPUVolumeVoxelizationParameterValues({origin, voxelSize})`. The origin must be finite and
voxel size must be a positive normal float32 value. Supply a separate three-word `uint32` view
from `getGPUVolumeOccupancyFusionParameterValues` for the inverse-sensor settings.

| View | Format and meaning |
| --- | --- |
| `origins`, `endpoints` | Packed `float32x3` with one row per ray in each view. |
| `mask` | Optional `uint32` ray filter. Zero skips a ray. Omission includes every row. |
| `hits` | Optional `uint32` flag. Nonzero means surface return and zero means free-space traversal only. Omission treats every endpoint as a surface return. |
| `output.logOdds` | Imported `sint32` buffer with one word per cell. Divide by `GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE` (1024) for natural-log odds. |
| `output.validity` | Imported `uint32` buffer with one word per cell. Zero means unobserved. Among observed cells, negative log odds means free and zero or positive means occupied. |
| `output.status` | Separate one-row `uint32` views named `invalidCount`, `invalidParameters`, and `complete`. |
| `output.regions` | Optional [connected regions](./occupied-volume-regions.md) of observed cells with nonnegative log odds. Check convergence and capacity alongside frame completeness. |

Cells are half-open along each axis, with flat index `x + width * (y + height * z)`. A surface
return gives occupied evidence to the cell that owns the endpoint. Other cells crossed for a
positive length receive free evidence. The ray ends at the endpoint, so it supplies no evidence
behind it. An endpoint outside the grid gives free evidence along the in-grid portion. Rays
running along an interior voxel face belong to the higher-index side. Tied crossings advance
together, so edge and corner contacts of zero length receive no free evidence.

Import both caller-owned state buffers. Start from zero-initialized state or use `reset: true`
to clear state before each submission with valid settings and placement. Use `reset: false` (the
default) and keep the same buffers and placement across accumulated submissions. Reset before
changing placement. Accumulation preserves both words of untouched cells. For a touched observed
cell, the prior is clamped to ±32 log-odds units before adding signed frame evidence. Each
updated cell saturates once per submission, so the grouping of rays into submissions can
affect the result.

`invalidCount` counts unmasked nonfinite or zero-length rays when placement and settings are
valid. A ray that misses the grid is valid. Invalid placement or settings sets
`invalidParameters` to one and suppresses ray evaluation, leaving `invalidCount` at zero and
preserving both state buffers even in reset mode. `complete` is one when both diagnostics are
zero and certifies the current submission. Prior submissions need their own status checks.
The contributor performs no readback.

Each axis has 1 to 8,192 cells, with at most 4,194,304 cells per volume and 1,048,576 ray rows
per submission. The worst-case traversal budget is
`rayCount * (width + height + depth - 2) <= 33_554_432`. Actual device buffer and binding
limits also apply. Inverse-sensor settings round to the nearest 1/1024 log-odds unit. The magnitude
of each per-ray increment is 1/1024 through 1, and the symmetric saturation bound is 1/1024
through 32. Dimensions, reset and the view identities and shapes are fixed at construction.
Rewrite view contents, including grid placement and inverse-sensor settings, between submissions.

{/* lens:GPUVolumeOccupancyFusion */}

To extract exploration frontiers, bind one contiguous horizontal slice of `output.logOdds` and
its matching validity slice as a signed raster band for `GPURasterOccupancyFrontiers`.

{/* parameters: GPUVolumeOccupancyFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVolumeOccupancyFusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVolumeOccupancyFusion`.

- Packer: `getGPUVolumeOccupancyFusionParameterValues(settings?)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUVolumeOccupancyFusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `freeLogOdds` (optional) | `number` | Negative inverse-sensor increment for each traversed free cell. Defaults to -0.5. |
| `occupiedLogOdds` (optional) | `number` | Positive inverse-sensor increment for the cell containing a hit. Defaults to 1. |
| `maximumLogOdds` (optional) | `number` | Symmetric saturation bound applied once per updated cell per submission. Defaults to 4. |

{/* /parameters */}

## `GPUSemanticVoxelFusion`

Import `GPUSemanticVoxelFusion` from `@luma-contributors/analysis/raster-analysis` and add it to a
command graph with `graph.add(new GPUSemanticVoxelFusion(props))`. Set `grid` to a local Cartesian
grid with cubic voxels. Pack its minimum corner and positive normal float32 voxel size with
`getGPUVolumeVoxelizationParameterValues`. Voxel order is x fastest, then y, then z.

Set `imageGrid` to `{width, height}` for the aligned depth and feature rasters.
Supply a packed top-left row-major `float32` buffer band containing the first-visible axial
depth in scene units. Use `depth.validity` for no-data, with identity scale and offset. For
`splatCameraParameters`, pack perspective or orthographic intrinsics and a column-major rigid
scene-to-camera pose with `getGPUSplatCameraParameterValues` from `@luma-contributors/analysis/splat-analysis`. Camera x
points right, y down and z forward. Unprojection samples pixel centers at column and row plus
0.5. For row-major, integer-centered pinholes, convert the intrinsics and extrinsics with
`getGPUSplatPerspectiveCameraFromCalibration` before packing. Each accepted hit contributes
to the unique half-open voxel that contains it. The camera
clip range includes both endpoints. Nadir hits must also reach the encoded bottom elevation or
higher after unprojection.

Supply `values` as one contiguous vector per pixel, with a common component order across views.
Probabilities should be normalized by the caller. Embeddings retain their scale and signs.
The optional `mask` admits nonzero pixels. Optional `pixelWeights` supplies observation
confidence and defaults to unit weights. Both signed zeros exclude a pixel before depth
validation. An optional packed occupancy mask restricts the hits to occupied voxels. Pass
`GPUVolumeVoxelization`'s `status.complete` as `occupancyComplete` when available. The mask is
read-only and semantic evidence is deposited only at the visible surface.

Import nontransient buffers for the voxel-major `mean` and the per-voxel `weightSum` and `validity`.
Pack `{reset: true}` for the first submission. After reset an unseen voxel has NaN means and
zero weight and validity. Set `reset: false` for subsequent frames, update the bound frame views
and submit the same compiled graph in order. Keep the grid affine and component basis fixed until
the next reset. Dimensions, camera kind, optional port selection and view layouts are fixed at
construction. The first singleton observation of an empty voxel copies each feature word verbatim.

Within a frame, order-independent 96-bit sums accumulate weights and quantized weighted features.
Each float32 product and its recovered multiplication residual are quantized separately. For
`n` observations in a voxel, these conversions can introduce up to `n` feature units of error,
plus error outside the residual helper's range and rounding during decode and division. With
`h` the bit length of the frame pixel count, the fixed-point weight unit is
`2^(16 + 1 + h - 95)` and the feature unit is `2^(32 + 1 + h - 95)`. Accepted weights are exactly
representable in the weight unit. Across submissions, the stored mean and weight are float32 and
updates follow submission order. Positive weight rounded away on an update is lost. Use local
scene coordinates to reduce unprojection error relative to the voxel size.

Each status field is a one-row `uint32` view.

| Status | Meaning |
| --- | --- |
| `invalidCount` | Number of admitted pixels with malformed depth or unrepresentable position, or with an invalid weight or feature vector at an eligible hit. |
| `inputIncomplete` | One if either supplied completeness scalar differs from one. |
| `approximation` | One on detected quantization loss in a multi-hit voxel or when a positive update leaves the stored weight unchanged. |
| `complete` | Certifies this submission's integration, including a usable frame with zero accepted hits. |

Invalid live grid, pose, camera or reset settings and failed upstream certificates suppress both
reset and fusion. Per-pixel errors and detected approximation clear `complete` and preserve
usable results.

Each image or grid axis is limited to 8,192. One frame may contain at most 4,194,304 pixels
and each pixel or voxel at most 1,024 components. The packed input feature binding and the
dense accumulation binding each have a 32 MiB cap. Device binding and buffer limits also apply.
Positive weights range from `2^-16` through `2^16`, and the absolute value of every feature
component is at most `2^16`. Fusion declares at most 12 command nodes when `pointQuery` is
omitted or empty. The accumulation dispatch uses eight storage bindings with both occupancy
and weights wired.

### Sampling fused attributes onto point rows

Set `pointQuery` on `GPUSemanticVoxelFusionProps` to sample the persistent volume during the
same graph submission. Use `GPUSemanticVoxelFusionPointQuery` and
`GPUSemanticVoxelFusionPointQueryOutput` from `@luma-contributors/analysis/raster-analysis`.
Supply packed, graph-owned views. The number of position rows defines `pointCount`.

| View | Format | Layout |
| --- | --- | --- |
| `pointQuery.positions` | `float32x3` | `pointCount` XYZ rows in the same local Cartesian frame and units as the voxel grid. |
| `pointQuery.sourceIds` | `uint32` | `pointCount` caller-supplied IDs in position row order. |
| `pointQuery.output.attributes` | `float32` | `pointCount * featureCount` words, with all components of each point stored contiguously. |
| `pointQuery.output.sourceIds` | `uint32` | `pointCount` copied IDs in input row order, including duplicate IDs and invalid rows. |
| `pointQuery.output.validity` | `uint32` | `pointCount` flags. One marks a supported sample and zero marks an invalid row. |

The query reads the resident means after the current submission's reset and integration steps.
It samples the single containing voxel in the x-fastest grid. Minimum faces are included and
maximum faces are excluded. An exact internal face belongs to the voxel on its positive side.
A finite position in an observed voxel copies the mean words verbatim if the voxel is occupied
or the occupancy mask is omitted. Nonfinite, out-of-grid, unobserved and occupancy-excluded
positions receive canonical float32 NaN (`0x7fc00000`) in every component.

Invalid global settings or a failed upstream completeness certificate invalidate every query row.
A usable frame with per-pixel errors or approximation can still return supported rows. The
existing fusion status describes integration. You can change and reorder position and ID contents
together between submissions while keeping the view shapes and layouts fixed. Zero-row views
retain the packed format and graph ownership requirements and may start at the end of their
backing buffers.

Back the nonempty query outputs with caller-owned storage. Keep writable output buffers separate
from input buffers, and keep writable logical ranges disjoint. The attributes and point-validity
views also require disjoint aligned binding ranges and buffers distinct from the dense mean and
dense validity buffers.

The logical position and attribute ranges are each capped at 32 MiB. For `F = featureCount`,
`pointCount` is at most the smaller of `floor(33554432 / 12)` and `floor(33554432 / (4 * F))`.
Device limits apply to the aligned binding ranges. A nonempty query adds two dispatches for a
total bound of 14 command nodes. Sampling uses seven storage bindings plus one if occupancy is
supplied. Copying IDs uses two bindings. The query allocates no additional scratch.

{/* lens:GPUSemanticVoxelFusion */}

{/* parameters: GPUSemanticVoxelFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSemanticVoxelFusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUSemanticVoxelFusion`.

- Packer: `getGPUSemanticVoxelFusionParameterValues(settings?)`, writes `GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUSemanticVoxelFusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `reset` (optional) | `boolean` | Start a new semantic volume on this submission, if global inputs pass. Defaults to false. |

{/* /parameters */}


## `GPUEmptySpaceSkipField`

Import `GPUEmptySpaceSkipField` and `getGPUEmptySpaceSkipTraversalWGSL` from
`@luma-contributors/analysis/raster-analysis`. Add the field with
`graph.add(new GPUEmptySpaceSkipField({input, output}))` before a GPU consumer queries
the same views. The field computes distances on dense raster and voxel grids.

For `input.kind: 'raster'`, supply the width and height and a packed `uint32` buffer band.
Zero denotes an empty cell. A nonzero value or zero validity word blocks traversal.
Omit `input.band.noDataValue` and use `input.band.validity` for no-data. Scale and offset
must be omitted or equal to 1 and 0, respectively. Field rows follow the input affine's
storage order.

For `input.kind: 'volume'`, supply dimensions `[width, height, depth]` and a packed
occupancy bitmap with `ceil(cellCount / 32)` words. The index is
`x + width * (y + height * z)`, with the lowest-indexed voxel in bit zero of each word.
This is the word order used by `GPUVolumeVoxelization`. Forward `input.status.complete`
from the producer, or set `input.authoritative: true` and omit `input.status` when the caller
can certify the bitmap independently. The authority declaration is fixed at construction.

Allocate caller-owned packed `uint32` output views on physically distinct buffers disjoint
from the inputs.

| Output view | Rows | Meaning |
| --- | --- | --- |
| `directionalDistances` | Four per raster cell or six per voxel | Cell-major lanes −x, +x, −y, +y and, for volumes, −z, +z. Each lane is the exact whole-cell distance to the nearest occupied cell in that direction. |
| `chebyshevDistance` (optional) | One per cell | Minimum Chebyshev distance to any occupied cell. A finite positive value `d` certifies a centered equal-radius box of radius `d - 1`, clipped to the grid. |
| `status.complete` | One | One for complete occupancy, zero for a volume without authority or with a supplied certificate other than one. |

Distance zero marks occupancy. The sentinel `GPU_EMPTY_SPACE_SKIP_MISSING` (`0xffffffff`)
means no occupied cell along the directional lane or anywhere in the grid for Chebyshev
distance. An uncertified volume writes zero to every distance and to `status.complete`.
A directional corridor can extend beyond the centered box. Directional scans and
separable line-tree passes compute the fields from current buffer contents each submission.
Dimensions, view layouts and optional view presence are fixed at construction.

Include the string from `getGPUEmptySpaceSkipTraversalWGSL()` once in a consumer shader.
Provide `emptySpaceSkipReadDirection(word: u32) -> u32` and, if the first argument is
`true`, also provide `emptySpaceSkipReadChebyshev(cell: u32) -> u32`. Load relative to the
view's word offset and pass the current status word. The optional second argument can disable
the included wide integer functions when the shader already defines them.

```wgsl
let hit = traceEmptySpaceSkipField(startTicks, endTicks, dimensions, directionCount, completeWord, true);
```

Endpoints are `vec3i` coordinates at 256 ticks per cell, within ±4,194,304 ticks on every
axis. For rasters, apply the inverse input affine, add half a cell per axis for point
pixels, and quantize the result in corner-based coordinates. Use z = 0 at both endpoints,
depth 1 and four directions. For volumes, convert world positions using the volume
origin and voxel size and use six directions. First-hit semantics apply to the quantized
segment. The traversal includes the start-side cell, excludes entry at the endpoint alone
and advances all tied axes together. A stationary in-grid segment inspects one cell.

The helper returns `cellIndex`, `iterationCount` and `complete`. A certified miss returns
`cellIndex = 0xffffffff` and `complete = 1`. An uncertified field or out-of-range endpoint
returns `complete = 0`. Pass `false` as the last argument to use plain digital differential
analyzer (DDA) traversal with the same crossing rules. Each continuing iteration advances
at least one axis, bounding the number of inspected cells by width + height + depth.

Axes may hold up to 8,192 cells, and the grid may hold up to 4,194,304 cells, subject
to device binding and backing-buffer limits. The optional Chebyshev pass uses fewer than
four line-tree words per cell per processed axis. The [NAADF paper](https://doi.org/10.1111/cgf.70413)
describes the directional-field idea.

{/* lens:GPUEmptySpaceSkipField */}

## `GPUNestedEmptySpaceSkipTraversal`

Import `GPUNestedEmptySpaceSkipTraversal` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPUNestedEmptySpaceSkipTraversal({input, rayStarts, rayEnds, output}))`.
The contributor skips certified empty bricks and descends through branches. Each quantized segment
stops at its first occupied cell or at the first brick or cell with unknown occupancy.

### `GPUNestedEmptySpaceSkipTraversal` parameters

| Prop | Contract |
| --- | --- |
| `input.dimensions` | Logical `[width, height, depth]` of the grid. Use depth 1 for a raster. |
| `input.bricks` | Packed `uint32x2` table of `[kind, address]` rows. Provide one root row plus whole octets of child rows. |
| `input.brickCells` | Optional packed `uint32` atlas for dense bricks. Omitting it makes every `cells` brick unknown. |
| `spatialContext` | Defaults to `{coordinateSpace: 'discrete-grid', metric: 'none', gridFamily: 'cartesian'}`. An explicit context uses the same Cartesian lattice and native units if units are supplied. |
| `rayStarts`, `rayEnds` | Packed `sint32x3` endpoints in matching row order. Convert world positions to corner-based lattice ticks at 256 ticks per cell. For rasters, set z to zero. |
| `maximumIterations` | Terminal-interval budget per ray, from zero through `width + height + depth`. Defaults to that sum. |
| `output.hits` | Packed `uint32x4` view with one row per ray, on a caller-owned buffer disjoint from all inputs. |

Omit `input.status`. Construction rejects supplied producer status, including a loss flag such as
`candidateOverflow` alone. Account for upstream loss before constructing the hierarchy and encode any
region whose occupancy you cannot certify as unknown, through its brick tag or its cell states.

Row zero is a root cube at the origin. Its side is the smallest power of two that covers the
logical dimensions. The grid clips the root and its descendants. Branches split each axis in half
and point forward to an octet at row `1 + 8n`. Child order is `x + 2y + 4z`, with zero for the lower
half and one for the upper half of each axis.

| Brick kind | Meaning |
| --- | --- |
| `unknown` (0) | Occupancy is unavailable. The traversal withholds certification if it visits the brick. |
| `empty` (1) | The caller certifies all in-grid cells in the brick are empty. |
| `branch` (2) | Descend to the child containing the current cell. |
| `cells` (3) | The address is the first word for this brick in `input.brickCells`. |

Dense bricks start on a word boundary and pack sixteen two-bit cell states per word, low bits
first. Cell order is x-fastest within the clipped brick bounds. Cell state 0 is unknown, 1 is empty
and 2 is occupied. Reserved state 3, a missing atlas and malformed visited records also withhold
certification. For `[2, 2, 2]` with only `[1, 0, 0]` occupied, use root `[3, 0]` and atlas word `0x5559`.

Traversal includes the start-side cell and excludes entry at the endpoint alone. Tied crossings
advance all tied axes together, including entries through brick corners. A stationary in-grid
segment inspects its cell if the budget permits.

Each hit row contains `[cellIndex, iterationCount, complete, iterationLimitReached]`. `cellIndex`
is `x + width * (y + height * z)`, or `0xffffffff` for a miss or an unresolved ray. `iterationCount`
counts visited terminal intervals. A certified empty brick, one dense voxel or a terminal unknown
region each count once. Branch lookups are excluded. `complete = 1` certifies the prefix through a
hit or the entire in-grid segment for a miss. An unknown or malformed visited record, out-of-range
endpoint or budget exit yields `complete = 0`. Only a budget exit sets `iterationLimitReached = 1`.

Each logical axis holds 1 to 8,192 cells, with at most 4,194,304 total cells. Endpoint components
must be within ±4,194,304 ticks. The tree has at most 14 levels including the root. The brick
table, cell atlas and ray batch are capped at 8,388,601 rows, 4,194,304 words and 1,048,576 rays,
respectively, subject to device binding and backing-buffer limits. A zero-ray batch uses zero-row
start, end and hit views and dispatches zero graph nodes. All supplied views belong to the graph.

Dimensions, spatial context, iteration budget and view layouts are fixed at construction. Keep
child and atlas addresses fixed across submissions. The caller can update ray words, brick tags
and cell states in that layout, including changes in residency.

{/* lens:GPUNestedEmptySpaceSkipTraversal */}

## `GPUIsolines` and `GPUIsobands`

For cell ownership, shared sample anchors, halo layout and cross-tile edge IDs, use the
[isoline tiling guide](isolines-tiles.md), covering the contributor and GPU/CPU operation forms.

Isoband triangle and boundary-edge scans saturate their totals at `0xffffffff`. Offsets stay
monotonic even when the requirement exceeds uint32, so capacity overflow keeps the output prefix
and sets the existing `overflow` or `edgeOverflow` status.

Marching-squares contours of any float32 raster (terrain, density, interpolation output) with
per-frame levels. Both contributors share one definition, so filled bands and lines drawn together
coincide bit for bit on a device. The frame grid affine maps area-pixel centres or point samples
in their native row order. It supports rotation and reflection, including north-up rasters with
rows advancing south. Geometry requires finite packed placement and an invertible affine that
preserves its determinant sign in float32. For `bandClasses` alone, set `geometry: false` when
packing parameters to allow a singular affine. A cell with a nodata corner (NaN or an infinity,
optional `noDataValue`, optional `validity`) emits nothing. Corners with
`value >= level` are high; saddles are resolved by the bilinear (asymptotic) decider of the published
`GPURasterContours`: the two high corners are joined when the saddle value of the bilinear surface
through the four corners, `(v0 * v2 - v1 * v3) / (v0 + v2 - v1 - v3)`, is at or above the level
(a tie joins). Before 2026-11-10 the rule was the corner mean `((v0 + v1) + (v2 + v3)) / 4`; the two
differ only on saddles whose corners are far from symmetric, such as `10, 0, 1.1, 0` at level 1
(mean 2.775 joined them, saddle value 0.991 separates them). Crossings are computed once per
canonical edge (increasing column or row index), so neighbouring cells produce identical vertices.

`GPUIsolines.values` and `GPUIsobands.values` also accept a published `GPURasterBand` on `grid`.
Buffer bands support float32, uint32 and sint32; texture bands use the published scalar/channel
storage contract. Conversion honors native nodata and nonzero band validity before applying scale
and offset. Non-finite samples become missing. The contributor-level `noDataValue` applies only to
legacy float views, so a calibrated band value equal to that sentinel remains valid. An additional
`mask` still filters samples, and any missing corner excludes its marching cell from all geometry.
Classes, segments, stitched polylines, triangles and boundary edges use the same calibrated values.

Band metadata and grid dimensions are compile-time; sample values, band validity and masks can
change between encodings. Buffer storage and validity may have byte offsets and padding after the
grid; only the grid prefix is converted. Canonicalization allocates graph-owned float32 values and
uint32 validity, each `4 * grid.width * grid.height` bytes, and checks the device binding limit before
allocation. For tiled isolines the band covers the local grid including its halo, while parameters
still describe the shared domain.

**Isoline tiles.** Optional compile-time `GPUIsolines.tile` partitions the domain into owned
marching cells with halo samples. The [tiling guide](isolines-tiles.md) is the canonical contract
for ownership, shared placement parameters, per-tile status, fragment joining and composition
with external vector boundaries. The existing Dixie Fire lens uses one resident grid without `tile`.

**Placement.** Pass native raster rows and the frame's grid to the parameter packers. For
`grid.affine = [a, b, c, d, e, f]`, a sample maps to
`(a * u + b * v + c, d * u + e * v + f)`. Area pixels use `u = column + 0.5` and
`v = row + 0.5`; point pixels use the indices directly. The affine must be finite and invertible.
It can rotate or reflect the raster. In world coordinates, high values stay on the left of
isolines, isoband triangles and exterior rings wind counterclockwise, and hole rings wind
clockwise. Band boundary edges keep the band on their left. Band classes retain source index order.

A corner exactly on a level gives a zero-length `GPUIsolines` segment. The raw segment output
keeps it, because the edge-based stitching needs it as the bridge between the neighbouring cells'
chains; a contour through a sample stays one polyline. Stitched polyline vertex lists collapse
bit-identical consecutive vertices (a polyline made only of such segments keeps one vertex), and
the vertex capacity is checked before that collapse.

`GPUIsolines` writes proper two-endpoint segments `[x0, y0, x1, y1]` (high side on the left),
their level index, and optionally the global edge ids `[startEdge, endEdge]`, ordered by
(cell, level, slot). Unlike `GPUTerrainContours`, a record is one segment, not a vertex pair to
reassemble. Passing `output.polylines` stitches segments of the same level into deterministic polylines
by pointer jumping in a fixed `ceil(log2(capacity)) + 1` rounds: open chains start at the segment
with no predecessor, closed rings at their smallest segment index and repeat the first vertex;
polylines are ordered by head segment. Publishing the longest prefix that fits the vertex capacity
uses binary search over at most `segmentCapacity` offsets, taking at most
`ceil(log2(segmentCapacity + 1))` steps in one invocation.

`GPUIsobands` writes `bandClasses` (number of breaks `<=` each sample, `0xffffffff` for nodata) for
fragment-side shading, and band geometry as counter-clockwise triangles with a band index:
each cell's fragment of band `[b[k - 1], b[k])` is `Above(b[k - 1]) ∩ Below(b[k])`, built
combinatorially from the cell boundary walk (no float clipping), at most two convex pieces per
band and cell. An optional `status.vertexCount` (`3 * status.count`) feeds a non-indexed indirect draw, and
`firstBand`/`lastBand` limit the emitted bands per frame.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPU_ISOLINES_PARAMETER_LENGTH, makeGPURasterMetadata, GPUIsolines, GPUIsobands, getGPUIsolinesParameterValues, getGPUIsobandsParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const width: number;
declare const height: number;
declare const values: NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['values']>;
declare const levels: NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['levels']>;
declare const segments: NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['segments']>;
declare const segmentLevels: NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['segmentLevels']>;
declare const vertices: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['vertices']>;
declare const polylineOffsets: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['polylineOffsets']>;
declare const polylineLevels: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['polylineLevels']>;
declare const polylineClosed: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['polylineClosed']>;
declare const polylineCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['polylineCount']>;
declare const vertexCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['polylines']>['vertexCount']>;
declare const count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['status']>['count']>;
declare const requiredCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['status']>['requiredCount']>;
declare const overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['status']>['overflow']>;
declare const polylineOverflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsolines>[0]['output']>['status']>['polylineOverflow']>;
declare const bandParameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const bandClasses: NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['bandClasses']>;
declare const triangles: NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['triangles']>;
declare const triangleBands: NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['triangleBands']>;
declare const triangleCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['status']>['count']>;
declare const drawVertexCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['status']>['vertexCount']>;
declare const triangleOverflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUIsobands>[0]['output']>['status']>['overflow']>;
declare const extent: readonly [number, number, number, number];
const lineParameters = new GPUParameterBuffer(device, {
  id: 'isolines', format: 'float32', length: GPU_ISOLINES_PARAMETER_LENGTH
});
const [minX, minY, maxX, maxY] = extent;
const grid = makeGPURasterMetadata({
  width, height, origin: [minX, maxY],
  cellSize: [(maxX - minX) / width, (maxY - minY) / height]
});
graph.add(new GPUIsolines({
  grid, values, levels, // levels: maximumLevelCount rows, contents per frame
  parameters: lineParameters.importToGraph(graph),
  output: {
    segments, segmentLevels,
    polylines: {vertices, polylineOffsets, polylineLevels, polylineClosed, polylineCount, vertexCount},
    status: {count, requiredCount, overflow, polylineOverflow}
  }
}));
graph.add(new GPUIsobands({
  grid, values, breaks: levels,
  parameters: bandParameters.importToGraph(graph),
  output: {
    bandClasses, triangles, triangleBands,
    status: {count: triangleCount, vertexCount: drawVertexCount, overflow: triangleOverflow}
  }
}));
lineParameters.write(getGPUIsolinesParameterValues({levelCount: 5}, grid));
bandParameters.write(getGPUIsobandsParameterValues({breakCount: 5}, grid)); // no recompile
```

The frame grid dimensions must match the contributor's, or the domain dimensions for tiled
isolines. On projected rasters, set `localOrigin` near the displayed geometry and use it as the
layer's coordinate origin. The packers subtract it in float64 before rounding. The shaders
subtract integer sample anchors before applying the affine's linear part in float32. It also keeps `GPUIsobandRings` vertex hashes within their i32 range,
which saturates beyond `2^31 * vertexTolerance` (214,748 units at the default tolerance).

`GPUIsobands` can also write the band boundary as edges: `output.edges` (`float32x4`), `edgeBands`,
`status.edgeCount`, `status.edgeOverflow` and an optional `status.edgeRequiredCount`. Edges are counter-clockwise with the band on
the left; an edge shared by two cells cancels, and a zero-area cell (one or two samples exactly on the
lower break) writes none, so edges lying on a break leave no slits.

`GPUIsobandRings` chains those edges into closed rings with `GPUSegmentRingAssembly`, grouped by band, so
every band comes as shells and holes (holes attach within a band) and, optionally, GeoArrow polygons that can carry each shell’s band index in
`shellGroups`. Props: `grid`, `values`, `breaks`, `parameters` (same packing as
`GPUIsobands`), a compile-time `edgeCapacity`, `vertexTolerance`, `splitTouchingRings` and `output` (the
`GPUSegmentRingAssembly` outputs plus optional `status.edgeCount` and required `status.edgeOverflow`).
Check both `status.edgeOverflow` (intermediate boundary-edge truncation) and `status.overflow`
(final ring/vertex capacity) before using geometry. Each edge status view is packed uint32 with at least one word; the edge
publisher writes only its first logical word and leaves padding untouched, including at nonzero
byte offsets. Intermediate edge status ranges must not overlap final ring output ranges; construction
rejects these aliases before allocating scratch. Props and output/status bindings are captured once.
A zero final overflow word alone does not establish complete rings.
Construction refuses an omitted edge-loss word; both flags are overwritten each encoding.
The optional segment diagnostics and packed `polygons` layout can be requested independently.
`segmentRings` identifies each edge's written ring; `segmentVertices` identifies its start vertex
in the closed-ring position buffer. Packed polygon rings omit the repeated closing vertex, and
unused offset entries repeat the final offset. `polygons.shellGroups` contains each shell's band
index, with `0xffffffff` in unused feature rows. The ring count and `status.requiredCount` count
rings, while `status.touchingSegmentCount` counts segments ending at a shared vertex.
Maximum: `edgeCapacity` and the ring capacity (`output.ringOffsets.length - 1`) are each at most `getGPUIsobandRingsMaximumEdgeCapacity(device)` and `getGPUIsobandRingsMaximumRingCapacity(device)` (8388608 on a default device). Unlike the triangle fill it
gives true boundary geometry, but filling it for display needs polygon triangulation or rasterization
(`GPUPolygonRasterization` gives an exact even-odd fill at raster resolution).

Outputs are ordered by count, `GPUScan`, and scatter, so they are deterministic; capacities are
`segments.length` and `triangleBands.length`, with clamped `status.count`, `status.overflow`, and `status.requiredCount`
rewritten every encoding. If segments overflow, stitching produces no polylines and sets its own
`status.polylineOverflow`; a short `vertices` buffer keeps only the complete polylines that fit (the worst case is
`2 * segmentCapacity` vertices). For a two-column 0-to-2 ramp at level 1 on a south-first 2 by 3 area grid with unit cells and origin `[0, 0]`,
the stitched open chain is `(1,2.5), (1,1.5), (1,0.5)`, with offsets `[0,3]`, level 0 and
`polylineClosed = 0`. A two-vertex capacity drops this entire chain and reports
`polylineCount = vertexCount = 0` and `polylineOverflow = 1`, including in the operation forms.
Coordinates match an f32 CPU oracle within a few ULP (GPU
division and FMA contraction); topology, ordering, and band indices match exactly.

#### `GPUIsolines`

Traces marching-squares contour lines of an elevation raster at several levels and stitches them into polylines.

::lens{scenario=gpu-raster.isolines rung=result caption="Contours every 100 m; closed rings ring the summits, open chains run to the window edge."}

{/* parameters: GPUIsolines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUIsolines` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUIsolines`.

- Packer: `getGPUIsolinesParameterValues(settings, grid)`, writes `GPU_ISOLINES_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): Frame raster grid. With tiles, pass the DOMAIN grid and reuse identical parameters (including localOrigin) for every tile. Tile offsets are applied in domain sample coordinates.

Parameter-buffer settings packed by `getGPUIsolinesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `levelCount` | `number` | Number of active leading rows of the `levels` view. Clamped by the contributor to its maximum. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that segment and polyline vertices are written relative to; add it back on the CPU or as the layer's coordinate origin. Defaults to `[0, 0]` (absolute vertices). Pass the raster or tile corner `[minX, minY]` for projected rasters: absolute float32 vertices are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |

{/* /parameters */}

#### How it computes

{/* lens:GPUIsolines */}

::lens{scenario=gpu-raster.isolines rung=datum datum=12 caption="A contour polyline with its level, closed flag and vertex offset."}
::lens{scenario=gpu-raster.isolines rung=formula caption="Each vertex sits where linear interpolation along a cell edge reaches the contour level."}
::lens{scenario=gpu-raster.isolines rung=kernel caption="Cells count and emit segments by their corner mask; stitching links segments by shared edge ids."}
::lens{scenario=gpu-raster.isolines rung=graph caption="Count, scan, scatter and publish segments, then link, jump, rank and gather polylines."}

#### `GPUIsobands`

Fills the elevation bands between consecutive breaks with counter-clockwise triangles tagged by band.

::lens{scenario=gpu-raster.isobands rung=result caption="Triangles of the 1300 to 1600 m bands, coloured by band index."}

{/* parameters: GPUIsobands generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUIsobands` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUIsobands`.

- Packer: `getGPUIsobandsParameterValues(settings, grid)`, writes `GPU_ISOBANDS_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): Frame raster grid. Its dimensions must match the contributor's.

Parameter-buffer settings packed by `getGPUIsobandsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `breakCount` | `number` | Number of active ascending breaks, at most the contributor's `maximumBreakCount` (larger values clamp on the GPU). `breakCount + 1` bands exist: band `k` covers `[b[k - 1], b[k])`. |
| `firstBand` (optional) | `number` | First band emitted as geometry. Defaults to 0. Does not affect `bandClasses`. |
| `lastBand` (optional) | `number` | Last band (inclusive) emitted as geometry. Defaults to `breakCount` (every band). |
| `geometry` (optional) | `boolean` | Pack affine placement for triangles, edges or rings. Set false only for bandClasses alone. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that triangle vertices (and `GPUIsobandRings` ring vertices) are written relative to; add it back on the CPU or as the layer's coordinate origin. Defaults to `[0, 0]` (absolute vertices). Pass the raster or tile corner `[minX, minY]` for projected rasters: absolute float32 vertices are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |

{/* /parameters */}

#### How it computes

{/* lens:GPUIsobands */}

::lens{scenario=gpu-raster.isobands rung=datum datum=120 caption="Triangle 120: its band index and the three vertices relative to the window corner."}
::lens{scenario=gpu-raster.isobands rung=kernel caption="Each cell walks its boundary, joins level crossings and fan-triangulates the band fragments."}
::lens{scenario=gpu-raster.isobands rung=graph caption="Per-cell triangle counts, scan, scatter and publish for the emitted band window."}

#### `GPUIsobandRings`

Chains the band boundary edges of an elevation raster into closed shell and hole rings grouped by band.

::lens{scenario=gpu-raster.isoband-rings rung=result caption="Closed rings of all eight bands, coloured by band index."}

#### How it computes

{/* lens:GPUIsobandRings */}

::lens{scenario=gpu-raster.isoband-rings rung=datum datum=0 caption="Ring 0: its band, vertex range and the closed vertex list."}
::lens{scenario=gpu-raster.isoband-rings rung=kernel caption="Boundary vertices are hashed and matched, then rings are traced and ranked by pointer jumping."}
::lens{scenario=gpu-raster.isoband-rings rung=graph caption="Band boundary edges feed hash, sort, match, ring tracing and placement nodes."}

## `GPUContourBoxplot`

Import `GPUContourBoxplot` from `@luma-contributors/analysis/raster-analysis` and call
`graph.add(new GPUContourBoxplot({grid, members, parameters, output}))`. Supply 3–16 packed
`float32` buffer bands on the same affine grid, with at most 65,536 cells. All result rasters
retain the grid's affine and native row order. Pack `[isovalue, epsilon]` with
`getGPUContourBoxplotParameterValues({isovalue, epsilon})` and upload it through a
`float32` `GPUParameterBuffer`. Member values, validity contents and settings can change
on replay. Grid, member order, band metadata, view shapes and the topology budget are fixed
at construction.

The iso-region includes cells strictly above the calibrated isovalue. The two signed zeros
compare equal. A raw nonfinite sample, a raw nodata match or a zero input validity flag
excludes the cell. A nonzero scale must pack as normal float32. Identity calibration
preserves the raw value. Other bands use the high
float32 word of the integer-backed double-single product plus offset. A nonfinite product
or calibrated high word also excludes the cell. The common domain contains cells observed
in every member.

For each candidate region S and pair of other members, let I and U be the pair's
intersection and union. The pair contributes when both directional mismatch fractions
`|I minus S| / |I|` and `|S minus U| / |S|` are strictly below the packed `epsilon` in
[0, 1], with zero mismatch always accepted, including an empty denominator. Integer
cross-products compare against the exact binary32 epsilon. Zero epsilon gives exact
containment. Depth divides the accepted pairs by choose(memberCount − 1, 2). Lower input
indices win depth ties, and zero depth marks an outlier. This follows the epsilon-subset
set band depth with j = 2, with epsilon chosen by the caller.
[Whitaker, Mirzargar and Kirby (2013), equations 6–7 and section 4](https://publications.sci.utah.edu/publications/whitaker13/Whitaker_TVCG2013.pdf)

The median raster is the deepest member's binary region. Its cell boundary is the median
contour. The central bounds are the intersection and union of the deepest
`ceil(retainedCount / 2)` non-outliers. The outer bounds use every non-outlier. The band
between any pair of bounds is the upper region minus the lower region. An empty selection
yields two zero masks. When every member is an outlier, the median still follows the tie rule.

| Caller-owned view | Format and length | Contents |
| --- | --- | --- |
| `output.depth` | `float32`, one row per member | Fraction of accepted pairs, in input order. |
| `output.rank`, `output.outliers` | `uint32`, one row per member | Zero-based depth rank and zero-depth outlier flag. |
| `output.medianMember` | `uint32`, one row | Index of the deepest member. |
| `output.median`, `output.centralLower`, `output.centralUpper`, `output.nonOutlierLower`, `output.nonOutlierUpper`, `output.validity` | `uint32`, one row per cell in each view | Binary region masks and their common observation mask. |
| `output.topology.componentCounts`, `output.topology.holeCounts`, `output.topology.validity` | `uint32`, one row per member in each view | Counts of four-connected foreground components and eight-connected background holes, with an exactness flag. |
| `output.status` | Five one-row `uint32` views | `complete`, `converged`, `iterationCount`, `iterationLimitReached` and `validCount`. |

Background groups touching the grid edge or an unobserved cell are exterior. Each member
uses two connected-component solves, with `maximumIterations` from 1 to 64 per solve
(default 16). `iterationCount` is the greatest executed round count across the solves.
An exhausted solve leaves counts for its current partitions and clears that member's
topology validity. Boxplot depth and masks remain usable on a nonempty domain. Both
`complete` and `converged` require a nonempty domain and all solves to settle.
`validCount` counts common observed cells with usable settings. Empty common support or
invalid packed settings give NaN depths, `CONTOUR_BOXPLOT_MISSING_MEMBER` ranks and median
member, and `iterationCount = 1` for the empty solves' stabilization round. Other outputs are zero.

Output binding ranges must be disjoint after alignment and use separate buffers from
the inputs. The largest pair-indicator binding is 241 × 65,536 float32 values. Actual
binding and dispatch limits depend on the WebGPU device. The contributor uses published
`GPUMatMul` for binary overlap and accepted-pair totals, `GPURasterConnectedComponents`
for the two partitions per member, and published `GPUReduction` for topology counts.

{/* lens:GPUContourBoxplot */}

### `addContourBoxplotVectorRecipe`

{/* lens:addContourBoxplotVectorRecipe */}

Import `addContourBoxplotVectorRecipe` from `@luma-contributors/analysis/raster-analysis`.
Add a `GPUContourBoxplot` to the graph, then call
`addContourBoxplotVectorRecipe(graph, {input: boxplot, output})` before compiling. The
recipe uses the producer's construction-time lattice in both ESM and CommonJS. If
supplied with a producer, `grid` must match its dimensions, affine, pixel interpretation
and declared CRS. To use `GPUContourBoxplotOutput` views directly, provide their `grid` and
keep vector destinations in buffers separate from upstream inputs that produce the masks
on replay. Vector destinations must have disjoint writable binding ranges. With a
producer, the recipe also checks them against its member values, member validity and
parameter views. Both input forms check them against the boxplot's raster output views.

Supply a caller-owned `GPURasterMaskPolygonsOutput` for each of `median`, `centralLower`,
`centralUpper`, `nonOutlierLower` and `nonOutlierUpper`. The optional `centralRegion` and
`nonOutlierEnvelope` ports polygonize their upper mask minus their lower mask. The recipe
supports up to 65,536 cells. Four-connected foreground on common observed support yields
closed cell-edge polygons with counter-clockwise shells and clockwise holes. Area and
point pixels use their original lattice placement. The key in `result.outputs.polygons`
identifies the source band. `polygonClassValue` is one and `sourceFeatureRows` gives each
polygon's first occupied row-major cell index. Only the median represents a single member.

The recipe returns `grid` and origin-relative `float32` positions in the planar affine
frame. `result.localOrigin` defaults to the affine translation. The affine and origin
must satisfy the [mask polygonizer's placement limits](#gpurastermaskpolygons), including
resolving edges within 1/16 cell. Pass `result.localOrigin` with the live geometry readback
to `materializeGPURasterMaskPolygonsGeoArrow` to recover absolute XY. The helper rejects
nonfinite coordinates or restored edges whose endpoints collapse in `float64`. Omit the
origin when materializing to retain local XY.

Each polygon port reports written and required counts for polygons, rings and vertices,
plus `overflow` and `complete`. Read the live prefixes and terminal offsets. When capacity
is insufficient the polygonizer drops a suffix of whole polygons. An empty stage publishes
zero counts and terminal offsets with `complete = 1`. Read `result.outputs.validCount` to
distinguish empty foreground from unavailable common support, including invalid boxplot
settings. `result.outputs.validity` is the borrowed observation mask in raster row order.
An enclosed missing cell can form a polygon hole even when the boxplot topology counts it
as exterior. `result.outputs.medianMember` borrows the median source row, or
`CONTOUR_BOXPLOT_MISSING_MEMBER` when the boxplot is unavailable. The named `boxplot` stage
borrows `complete`, `converged`, `iterationCount` and `iterationLimitReached` from the
producer. Its topology certificate can be zero while polygon stages are complete.

{/* parameters: GPUContourBoxplot generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUContourBoxplot` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUContourBoxplot`.

- Packer: `getGPUContourBoxplotParameterValues(parameters)`, writes `GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUContourBoxplotParameterValues`:

| Field | Type | Description |
|---|---|---|
| `isovalue` | `number` | Calibrated finite float32 threshold. Cells strictly above it belong to the iso-region. |
| `epsilon` (optional) | `number` | Strict upper bound on either directional mismatch fraction. Zero means exact containment. |

{/* /parameters */}

## `GPURasterMaskPolygons`

Import `GPURasterMaskPolygons` from `@luma-contributors/analysis/raster-analysis` and add it with
`graph.add(new GPURasterMaskPolygons({grid, input, parameters, output}))`. Supply a packed raw
`uint32` buffer band in raster row order with identity calibration. Class zero is valid.
The reserved class `0xffffffff`, an optional packed `noDataValue` match, and a zero in
`input.validity` each exclude a cell.

The default four-connectivity joins cells along shared edges. For alternating diagonals, the
boundary walker switches cells only if they belong to the same region, so holes of a region that
touch at one corner have separate rings. Eight-connectivity also joins cells across corners and can
emit a ring that revisits a vertex. Handle those contacts before using the output as simple-feature
geometry.

The raster affine places area pixels at integer grid corners and point pixels at half-cell offsets
from their sample centers. In the output coordinate frame, shells are counter-clockwise and holes
clockwise. Each ring starts at the lexicographically smallest emitted XY, breaking ties by incoming
grid edge ID, and repeats the start to close. Polygons follow their first occupied row-major cell.
The shell precedes the holes, which are ordered by canonical edge ID. Collinear vertices are removed
along unbroken boundaries. Junction vertices are retained so neighboring polygons share the same
edge coordinates.

| Output | Format | Live range |
| --- | --- | --- |
| `positions` | `float32x2` | `[0, vertexCount)` in the parameter frame |
| `ringOffsets` | `uint32` | `[0, ringCount]`, indexing position rows |
| `polygonOffsets` | `uint32` | `[0, count]`, indexing ring rows |
| `polygonClassValue` | `uint32` | `[0, count)`, raw class per polygon |
| `polygonArea` | `float32` | `[0, count)`, net area in square CRS units |
| `sourceFeatureRows` | `uint32` | `[0, count)`, first occupied row-major cell index |

Positions have capacity `positions.length`. Ring and polygon capacities are their offset lengths
minus one for the terminal entry. The three polygon attributes need at least polygon capacity rows.
The raster may have up to 262,144 cells. For an N-cell mask, N polygon rows, N ring rows and 5N
positions suffice. The GPU writes the longest prefix of whole polygons that fits all three
capacities. Required counts are exact before capacity is applied and include closing vertices.
Use zero geometry capacities to query sizes. Supply one terminal entry in each offset view.

| Status view | Meaning |
| --- | --- |
| `count`, `ringCount`, `vertexCount` | Written polygons, rings and vertices. |
| `requiredCount`, `requiredRingCount`, `requiredVertexCount` | Totals before capacity truncation. |
| `overflow` | One when any polygon was dropped. |
| `complete` | One when all eligible regions were retained. |

Each status view is one `uint32` row. Empty frames have zero counts, zero terminal offsets,
`overflow = 0` and `complete = 1`. Status views can occupy distinct words in one buffer. Outputs
bound in the same dispatch require disjoint aligned binding ranges. Full geometry needs eight
storage bindings per shader stage.

Supply a 12-word float32 parameter buffer packed for the same grid with
`getGPURasterMaskPolygonsParameterValues({localOrigin, noDataValue}, grid)`. Use the packer for
nodata changes. It writes the final word as an exact uint32, including values above 2^24.
Input data and packed settings can change on each submission. The grid, connectivity, view shapes
and validity port presence are fixed at construction. The trace uses a fixed pointer-doubling
schedule derived from four side slots per cell. Four-connectivity retraces boundaries after
identifying their regions.

Only uniform affine cell area is supported. The lattice cell count is exact. `polygonArea`
multiplies that count by the absolute affine determinant packed as float32, with float32 rounding.
The packer requires normal float32 nonzero affine coefficients and cell area, a finite total
raster area, and unchanged orientation after packing. It rejects placement that is nonfinite or
cannot resolve cell edges within 1/16 cell. For a raster far from zero, use a nearby `localOrigin`
to preserve precision.

After reading the geometry and written counts, pass
`{positions, ringOffsets, polygonOffsets, count, ringCount, vertexCount}` to
`materializeGPURasterMaskPolygonsGeoArrow(readback, {localOrigin})`. The result has one native
`geoarrow.polygon` field named `geometry`. The live offsets become signed int32 lists and the
interleaved XY widens to float64. Keep class, area and provenance readbacks as separate attributes.
Pass the same origin as the packer to restore absolute coordinates. The helper rejects a restored
edge whose distinct endpoints collapse in float64. Omit the origin to retain local coordinates.

The polygonizer removes exactly collinear vertices. Add
[`GPURasterMaskPolygonSimplification`](../gpu-spatial-analysis/operators-geometry.md#gpurastermaskpolygonsimplification) to the same graph to
simplify shared boundaries at a distance tolerance.

{/* lens:GPURasterMaskPolygons */}

{/* parameters: GPURasterMaskPolygons generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterMaskPolygons` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterMaskPolygons`.

- Packer: `getGPURasterMaskPolygonsParameterValues(settings, grid)`, writes `GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterMaskPolygonsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Float64 origin subtracted from the affine before packing positions. Defaults to [0, 0]. |
| `noDataValue` (optional) | `number` | Additional raw uint32 class to exclude. The reserved class 0xffffffff is always excluded. |

{/* /parameters */}

## `GPURasterToPoints`

`GPURasterToPoints` emits one XY point per valid raster cell, in ascending raster row order. Pass
a `GPURasterMetadata` grid and a published `GPURasterBand` in `values`. The band may use a packed
buffer or a scalar texture with 32-bit channels and `Texture.SAMPLE`. The band can carry a
validity mask, native nodata sentinel, scale and offset. Zero validity, raw nodata, nonfinite raw
values and nonfinite calibrated values exclude a cell. The float32 sentinel is rounded to the
stored format. Integer nodata is compared in the native integer format. Retained integer samples
are converted to float32 before calibration, which may round large integers.

Allocate equal-capacity packed columns for `output.positions` (float32x2), `output.values`
(float32) and `output.ids` (uint32). The length of `output.ids` sets capacity. Each ID is
the original `row * grid.width + column` relative
to the supplied grid or tile. The tile affine already places it. Supply three distinct one-row
uint32 status views. `requiredCount` is the exact eligible count, `count` is the number of rows
written, and `overflow` is 1 when capacity omits eligible rows. Only the stable prefix
`[0, count)` is live. Tail bytes keep their prior contents. Three zero-length destinations
request counts only. Their views and the placement view still belong to the graph.

Allocate a six-word float32 `GPUParameterBuffer` and write
`getGPURasterToPointsParameterValues(grid, spatialContext)`. Import its view into the graph
and supply it as `parameters` when adding `new GPURasterToPoints({grid, values, spatialContext,
parameters, output})` with `graph.add`. The packed order is
`[columnX, rowX, firstCenterX, columnY, rowY, firstCenterY]`. Area pixels use half-integer
indices and point pixels use integer indices. The affine may rotate, shear or reflect the grid.

Carry the contributor's resolved `spatialContext` and `coordinateReferenceSystem` with the
point columns. A planar relative storage origin is subtracted in binary64 before packing.
Add `localOrigin` in binary64 to recover full grid coordinates from the stored float32 XY.
A supplied planar frame inherits the grid CRS if it omits one. Explicit declarations must
agree with the normalized grid identifier or supplied definition. Root WKT identifiers must
agree and PROJJSON key order has no effect on identity. Distinct opaque definitions require
a shared authority to identify the same CRS. Geographic WKT and PROJJSON must establish
degrees on both horizontal axes. A recognized degree-based authority can fill in omitted
units. The frame inherits recognized WGS84, NAD83, NAD27 or ETRS89 datum identities and
refuses a conflicting datum. With only an unfamiliar authority, an explicit longitude-latitude
context declares already-degree coordinates. Placement applies the native affine without
CRS transformation or longitude wrapping.

Replay with updated band data, validity or packed placement while keeping the dimensions,
band metadata and coordinate frame fixed. Retain the frame grid used for each submission.
For axis-aligned grids, pass the full `output.positions` view and `output.status.count` to
`GPURasterSampling` as `positions` and `pointCount`. Pack sampling parameters separately using
the same grid and local origin.

The grid must have positive dimensions of at most 16,777,217 cells per axis, with at most
1,073,741,824 grid cells and point capacity rows. Device buffer, storage binding and dispatch
limits can be smaller. The packed axes must preserve a nonzero determinant and its sign.
On each axis the packer bounds the absolute sum of placement terms by 2^127. Nearby centers
can still round to the same float32 XY. An optional overview level must be a nonnegative safe
integer, and an optional `levelZeroOrigin` must contain two finite coordinates.

The shared band converter delegates native conversion to the published `GPURasterNeighborhood`
and `GPURasterTextureToBuffer`. A local exponent-bit check refines validity in place before
the published `GPUScan` assigns exclusive ranks. The scatter writes the bounded prefix
using those ranks. Scratch includes two full-grid canonicalization views, one full-grid rank
view and smaller scan hierarchy buffers. Declaration preflights seven storage bindings for
scatter, or five for the count-only status path.

{/* lens:GPURasterToPoints */}

{/* parameters: GPURasterToPoints generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterToPoints` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterToPoints`.

- Packer: `getGPURasterToPointsParameterValues(grid, spatialContext?)`, writes `GPU_RASTER_TO_POINTS_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterToPointsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `coordinateSpace` | `GPUSpatialCoordinateSpace` | - |
| `metric` | `GPUSpatialMetric` | - |
| `units` (optional) | `GPUSpatialUnit` | - |
| `sphereRadius` (optional) | `number` | - |
| `ellipsoid` (optional) | `GPUSpatialEllipsoid` | - |
| `edgeModel` (optional) | `GPUSpatialEdgeModel` | Longitude/latitude only. Omitted means 'linear' (straight in degrees, RFC 7946). 'great-circle' means minor great-circle arcs on the context sphere. |
| `datum` (optional) | `string` | Geodetic datum of longitude/latitude positions or of a planar frame's source. Recommended EPSG geographic codes: 'EPSG:4326' (WGS84), 'EPSG:4269' (NAD83), 'EPSG:4267' (NAD27), 'EPSG:4258' (ETRS89). Free ids such as 'GCJ-02' and 'BD-09' are allowed. Absent means undeclared, never defaulted. The library checks declarations where two contexts meet and never converts; two-input operators check their second side through an optional `<side>SpatialContext` prop (see `resolveGPUSecondarySpatialContext`). |
| `gridFamily` (optional) | `string` | Grid family when `coordinateSpace` is `discrete-grid`, for example `h3` or `quadbin`. |
| `gridResolution` (optional) | `number` | Fixed grid resolution when required by an operation. |
| `frame` (optional) | `GPUSpatialFrame` | Identity of the planar frame positions were projected into, for example by `createGPULocalFrame`. Contexts whose frames have different ids are incompatible, so data projected around different origins is never mixed. Planar coordinate spaces only. |

{/* /parameters */}

## `GPURasterSampling` and `GPURasterProfile`

Both contributors accept a published `GPURasterBand` in `values`, including buffer and texture
storage. Band validity, native nodata and calibration are resolved by published raster primitives
before interpolation. `mask` filters additional cells; the legacy `noDataValue` applies only to a
bare value view, so a calibrated band value equal to that sentinel remains valid. Padded buffer
views are bounded to the grid, and borrowed validity is reread on every encoding.

Writable sampling and profile outputs must use buffers separate from inputs, including separate
imports of the same physical buffer. Construction errors name both conflicting ports: for example,
`output.values conflicts with values.storage.values`, or
`output.status.count conflicts with values.validity`. Bare raster views are named `values`; a
band's buffer and validity are named `values.storage.values` and `values.validity`. Optional masks,
point counts, polyline offsets, positions and parameters retain their own prop names in errors.
The same physical-buffer rules apply to raster algebra, isolines and isobands: separate graph
imports do not make a shared allocation independent. Writable outputs also require distinct physical
allocations. Algebra diagnostics preserve operand names (for example `output.values conflicts with a`),
band validity (`a.validity`), and stack indices (`stack[1].validity`) instead of private binding indices.

`GPURasterSampling` samples a float32 raster at points ("extract raster values to points", draping,
tooltips). The pixel coordinate is `u = (x - minX) * (1 / cellWidth) - 0.5`, so integer `u` is a cell
centre; the extent, cell size, and row direction (row 0 at `maxY` for a north-up grid) come from the
`grid`. Points outside the closed extent (or with NaN coordinates) give NaN;
inside it, indices beyond the outermost centres clamp to the edge cell. `nearest` is the cell
containing the point (the `maxX`/`maxY` edge belongs to the last cell), `bilinear` uses the four
surrounding centres, `bicubic` is Catmull-Rom (`a = -0.5`) over the 4x4 support. A neighbour
participates only when both axis weights are nonzero, so a point on a cell centre returns that cell.
`noDataPolicy: 'propagate'` gives NaN when a participating neighbour is nodata; `'renormalize'` divides
the valid bilinear weights by their sum; bicubic with nodata in its support falls back to the bilinear
rule of the same policy. Nodata is NaN or an infinity, an optional finite `noDataValue`, or a zero `validity` flag.
`method`, `noDataPolicy`, and the packed grid placement are per-frame; `pointCount` is an optional per-frame active
count (rows beyond it are NaN and 0).

`GPURasterProfile` builds elevation profiles along polylines (`positions` plus CSR `lineOffsets`)
at a per-frame `spacing` (planar distances in grid world units). Each line emits samples at
`0, s, 2s, ...` below its length plus the final vertex at exactly the length; a zero-length line emits
one sample, an empty line none. Outputs (any subset): sample positions, distances, values, line IDs,
cumulative gain and loss; per line: sample offsets (clamped to capacity), length, gain, loss, minimum,
and maximum over finite samples (gain and loss sum positive and negative differences between
consecutive finite samples); plus `status.count`, `status.overflow`, and `status.requiredCount`.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPU_RASTER_SAMPLING_PARAMETER_LENGTH, GPURasterSampling, GPURasterProfile, getGPURasterSamplingParameterValues, getGPURasterProfileParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const grid: NonNullable<ConstructorParameters<typeof GPURasterSampling>[0]['grid']>;
declare const elevation: NonNullable<ConstructorParameters<typeof GPURasterSampling>[0]['values']>;
declare const positions: NonNullable<ConstructorParameters<typeof GPURasterSampling>[0]['positions']>;
declare const pointElevations: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterSampling>[0]['output']>['values']>;
declare const validity: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterSampling>[0]['output']>['validity']>;
declare const lineVertices: NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['positions']>;
declare const lineOffsets: NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['lineOffsets']>;
declare const profileParameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['status']>['count']>;
declare const overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['status']>['overflow']>;
declare const sampleValues: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['sampleValues']>;
declare const sampleDistances: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['sampleDistances']>;
declare const lineGains: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['lineGains']>;
declare const lineLosses: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterProfile>[0]['output']>['lineLosses']>;
const samplingParameters = new GPUParameterBuffer(device, {
  id: 'sampling', format: 'float32', length: GPU_RASTER_SAMPLING_PARAMETER_LENGTH
});
graph.add(new GPURasterSampling({
  grid, values: elevation, positions, parameters: samplingParameters.importToGraph(graph),
  output: {values: pointElevations, validity}
}));
graph.add(new GPURasterProfile({
  grid, values: elevation, positions: lineVertices, lineOffsets,
  parameters: profileParameters.importToGraph(graph),
  sampleCapacity: Math.min(sampleDistances.length, sampleValues.length),
  output: {status: {count, overflow}, sampleValues, sampleDistances, lineGains, lineLosses}
}));
samplingParameters.write(getGPURasterSamplingParameterValues({method: 'bicubic'}, grid));
profileParameters.write(getGPURasterProfileParameterValues({method: 'bilinear', spacing: 25}, grid));
```

On projected rasters pass `localOrigin` (for example the raster corner) to either packer and
upload point `positions` and line `positions` relative to it; `samplePositions` come back relative to it.
Distances are unaffected.

Profile `sampleCapacity` must be a positive integer, at least 1, even for empty lines. When no
sample column is requested, supply it explicitly. With differently sized supplied sample columns,
set capacity to their minimum length as above (include every supplied sample column in the
minimum). The constructor automatically infers the minimum length across every supplied sample column. Four distance rows and two value rows require capacity 2.
After submission, slice the host values using the returned count:

```ts
declare const sampleValues: Float32Array; // Readback of output.sampleValues.
declare const count: number; // Readback of output.status.count.
const readableValues = sampleValues.subarray(0, count);
```

`status.count` bounds the readable sample
prefix; offsets are clamped to capacity. Inside the capacity, unused position/distance/value
rows are NaN and line IDs are `GPU_RASTER_PROFILE_NO_LINE_ID`; cumulative gain/loss tails
are unwritten. Storage beyond `sampleCapacity` is untouched, even in oversized output views.

Sampling and profiles default to `noDataPolicy: 'propagate'`. A missing participating cell invalidates
the interpolated result.
`'renormalize'` instead redistributes surviving interpolation weights. Unknown policy or method
values are rejected by either parameter packer.

Nearest sampling and distance-field seeding use the same canonical float32 signed grid step.
The reciprocal supplies a candidate cell, corrected by comparing the original position with
cell edges in that position's coordinate frame. Interior ties belong to the next column/row in
the signed-step direction, including a negative row step. Sampling/profile keep their included
outermost extent edge by clamping to the last cell; distance-field seeding excludes it.

The profile pipeline uses parallel segmented scans over vertex distances and optional cumulative
gain/loss, plus a count scan and per-sample binary searches. Its tree summation order is fixed and
deterministic. When only status words are requested, it retains geometric length/count work and
omits locate/sample dispatches, raster staging and all sample-sized scratch. Counts therefore do
not depend on whether raster elevations are finite or NaN. `requiredCount` is before total output
capacity clamping but after the per-line limit; it is a lower bound on geometric demand when
`overflow` reports per-line truncation. Sample capacity must fit uint32 (at most 4,294,967,295).

#### `GPURasterSampling`

Reads a raster at point positions with nearest, bilinear or bicubic interpolation, giving one value per point.

::lens{scenario=gpu-raster.raster-sampling rung=result caption="25 DEM sample points coloured by elevation; point 7 sits off cell centres and averages four cells."}

{/* parameters: GPURasterSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterSampling` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSampling`.

- Packer: `getGPURasterSamplingParameterValues(settings, grid)`, writes `GPU_RASTER_SAMPLING_PARAMETER_LENGTH` (12) `float32` values.
  - `grid` (`GPURasterMetadata`): The frame's grid; its width and height must match the contributor's.

Parameter-buffer settings packed by `getGPURasterSamplingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `method` (optional) | `GPURasterSamplingMethod` | Interpolation method. Defaults to `'bilinear'`. |
| `noDataPolicy` (optional) | `GPURasterSamplingNoDataPolicy` | Nodata handling for bilinear and bicubic. Defaults to `'propagate'`. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to `[0, 0]` (absolute positions). Pass the raster or tile corner `[minX, minY]` for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterSampling */}

::lens{scenario=gpu-raster.raster-sampling rung=datum datum=7 caption="Point 7 sits on a cell corner, so four cells each weigh 0.25."}
::lens{scenario=gpu-raster.raster-sampling rung=formula caption="Each point blends the four surrounding cell centres by distance; nodata gives NaN under the propagate policy."}
::lens{scenario=gpu-raster.raster-sampling rung=kernel caption="One invocation per point finds its cell and weights, then reads the raster."}
::lens{scenario=gpu-raster.raster-sampling rung=graph caption="A single sampling node reads the raster, the points and the parameters."}

#### `GPURasterProfile`

Samples a raster along a polyline at a fixed spacing, giving elevation and distance per sample and total ascent per line.

::lens{scenario=gpu-raster.raster-profile rung=result caption="33 samples every 250 m along the line, coloured by elevation, fall from the ridge to the valley."}

{/* parameters: GPURasterProfile generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPURasterProfile` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterProfile`.

- Packer: `getGPURasterProfileParameterValues(settings, grid)`, writes `GPU_RASTER_PROFILE_PARAMETER_LENGTH` (12) `float32` values.
  - `grid` (`GPURasterMetadata`): The frame's grid; its width and height must match the contributor's.

Parameter-buffer settings packed by `getGPURasterProfileParameterValues`:

| Field | Type | Description |
|---|---|---|
| `method` (optional) | `GPURasterSamplingMethod` | Interpolation method. Defaults to `'bilinear'`. |
| `noDataPolicy` (optional) | `GPURasterSamplingNoDataPolicy` | Nodata handling for bilinear and bicubic. Defaults to `'propagate'`. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to `[0, 0]` (absolute positions). Pass the raster or tile corner `[minX, minY]` for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |
| `spacing` | `number` | Distance between samples along a line, in grid world units. Must be finite and positive. |

{/* /parameters */}

#### How it computes

{/* lens:GPURasterProfile */}

::lens{scenario=gpu-raster.raster-profile rung=datum datum=14 caption="Sample 14, 3500 m along the line, after the steepest drop of the profile."}
::lens{scenario=gpu-raster.raster-profile rung=formula caption="Samples sit every spacing along the polyline, with a last one at its end."}
::lens{scenario=gpu-raster.raster-profile rung=kernel caption="Edge lengths are scanned, each sample finds its segment, then the sampling rule and a gain scan run."}
::lens{scenario=gpu-raster.raster-profile rung=graph caption="Vertex distances, sample counts, scan, locate, sample and gain nodes run in order."}

## `GPUParticleAdvection`

Moves particles through a vector field with midpoint steps and records each position in a trail ring buffer.

::lens{scenario=gpu-raster.particle-advection rung=result caption="200 particles drift for 24 hours of wind, coloured by final speed; none left the window."}

Advects particles through a 2D vector field (wind, ocean currents, flow directions) one frame per
encoding, with an optional trail ring buffer that a `PathLayer` or `LineLayer` can draw without CPU
readback. Unlike screen-space fading trails, the trails are in data space, so they survive panning
and zooming.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUParticleAdvection, getGPUParticleAdvectionParameterValues, getGPUParticleAdvectionUint32ParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const velocities: NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['velocities']>;
declare const positions: NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['state']>['positions']>;
declare const ages: NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['state']>['ages']>;
declare const generations: NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['state']>['generations']>;
declare const previousPositions: NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['output']>['previousPositions']>;
declare const speeds: NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['output']>['speeds']>;
declare const trailPositions: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUParticleAdvection>[0]['output']>['trails']>['positions']>;
declare const frame: number;
const parameters = new GPUParameterBuffer(device, {id: 'wind', format: 'float32', length: 12});
const words = new GPUParameterBuffer(device, {id: 'wind-words', format: 'uint32', length: 4});
graph.add(
  new GPUParticleAdvection({
    velocities, // GraphDataView<'float32x2'>, (u, v) per cell, row 0 = smallest y
    fieldWidth: 360,
    fieldHeight: 180,
    parameters: parameters.importToGraph(graph),
    uint32Parameters: words.importToGraph(graph),
    state: {positions, ages, generations}, // particleCount rows each, updated in place
    output: {
      previousPositions, // optional: segment start for a LineLayer
      speeds, // optional: colour by speed
      trails: {positions: trailPositions, length: 16} // optional ring, particleCount * 16 rows
    }
  })
);
// Every frame, no recompile:
parameters.write(
  getGPUParticleAdvectionParameterValues(
    {fieldPlacement: {origin: [-180, -90], cellSize: [1, 1]}, timeStep: 1 / 60, speedScale: 0.2, dropRate: 0.003},
    [360, 180]
  )
);
words.write(getGPUParticleAdvectionUint32ParameterValues({seed: 1, frame, maximumAge: 120, reset: frame === 0}));
```

- Each frame takes one RK2 (midpoint) step with `h = timeStep * speedScale`, sampling the field by
  manual bilinear interpolation between cell centres (no filterable float texture needed).
- A particle respawns inside `spawnBounds` (default: the field bounds) when `reset` is set, its age
  reaches `maximumAge` (0 disables ageing), any sample leaves the field or touches a NaN cell, it is
  slower than `minimumSpeed`, or a per-frame drop test fires with probability `dropRate`. On `reset`
  ages are staggered so particles do not all expire together.
- Exact replays: random numbers come from a Philox 4x32-10 counter generator, keyed
  `(seed, particle, generation)` for spawn positions and `(seed, particle, frame)` for drop tests,
  with no persistent RNG state. The same parameter sequence replays bit for bit.
- Trails: particle `i` owns rows `i * L` to `i * L + L - 1`; frame `f` writes slot `f % L` (newest),
  the oldest is `(f + 1) % L`. A respawn fills the whole ring with the spawn position.
- State is updated in place: every invocation touches only its own particle, so no ping-pong copy is
  needed.

#### How it computes

{/* lens:GPUParticleAdvection */}

::lens{scenario=gpu-raster.particle-advection rung=datum datum=11 caption="Particle 11, the farthest traveller: its trail of twelve positions and final wind speed."}
::lens{scenario=gpu-raster.particle-advection rung=formula caption="One midpoint step per frame: sample the wind at the start, then at the half step."}
::lens{scenario=gpu-raster.particle-advection rung=kernel caption="Each particle samples the field three times, then moves or respawns; a second pass writes its trail slot."}
::lens{scenario=gpu-raster.particle-advection rung=graph caption="Twelve step nodes and twelve trail nodes run in order on the same particle state."}

{/* parameters: GPUParticleAdvection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUParticleAdvection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUParticleAdvection`.

- Packer: `getGPUParticleAdvectionParameterValues(settings, fieldSize)`, writes `GPU_PARTICLE_ADVECTION_PARAMETER_LENGTH` (12) `float32` values.
  - `fieldSize` (`readonly [number, number]`): `[width, height]` of the field in cells, used for the default spawn bounds.
- Packer: `getGPUParticleAdvectionUint32ParameterValues(settings)`, writes `GPU_PARTICLE_ADVECTION_UINT32_PARAMETER_LENGTH` (4) `uint32` values.

Parameter-buffer settings packed by `getGPUParticleAdvectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Planar origin subtracted in binary64 before packing. State, previous positions and trails stay local across frames; upload initial positions as world minus this origin before narrowing. Add it back in binary64 on readback. Keep it fixed until reset. Defaults to [0, 0]. |
| `fieldPlacement` | `FlowRasterPlacement` | Field raster placement with an outer-corner `origin` and `cellSize`. Positive cellHeight puts row zero on the smallest-y side; signed sizes set index direction. Cell `(i, j)` is centered at `origin + (i + 0.5, j + 0.5) * cellSize`. A cell size that is zero or not finite throws. |
| `timeStep` | `number` | Time step of this frame, in the time unit of the field velocities. |
| `speedScale` (optional) | `number` | Multiplier on the time step, for example a playback speed. Defaults to 1. |
| `dropRate` (optional) | `number` | Probability in `[0, 1]` that a particle respawns this frame regardless of age. Defaults to 0. |
| `minimumSpeed` (optional) | `number` | Particles slower than this (world units per time unit, after `speedScale`) respawn. Defaults to 0. |
| `spawnBounds` (optional) | `readonly [number, number, number, number]` | Respawn rectangle `[minX, minY, maxX, maxY]`. Defaults to the field bounds. Particles spawned outside the field respawn again on the next frame. |

Parameter-buffer settings packed by `getGPUParticleAdvectionUint32ParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` | `number` | Random seed. Every random decision is a pure function of the seed and particle counters. |
| `frame` | `number` | Frame counter. Keys the per-frame drop test and selects the trail ring slot `frame % L`. |
| `maximumAge` | `number` | Particles respawn when their age reaches this many frames. `0` disables ageing. |
| `reset` (optional) | `boolean` | When true, every particle respawns with generation 0 and a staggered age, which initialises the state buffers. Pass it on the first frame and whenever the scene is reset. |

{/* /parameters */}

## `GPULineIntegralConvolution`

Smears seeded white noise along the streamlines of a vector field, giving a 0 to 1 texture that shows flow direction.

::lens{scenario=gpu-raster.line-integral-convolution rung=result caption="Noise streaks follow the wind across the 16 by 12 degree window."}

Line integral convolution: smears white noise along the streamlines of a vector field so the flow
direction is visible everywhere. Output is a float raster in `[0, 1]` (plus an optional `r32float`
texture and a speed raster) for a `BitmapLayer`, typically modulated by a speed colour ramp.

```ts
import {GPULineIntegralConvolution, makeGPURasterMetadata, getGPULineIntegralConvolutionParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const velocities: NonNullable<ConstructorParameters<typeof GPULineIntegralConvolution>[0]['velocities']>;
declare const parameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const words: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'uint32'>;
declare const values: NonNullable<NonNullable<ConstructorParameters<typeof GPULineIntegralConvolution>[0]['output']>['values']>;
declare const speeds: NonNullable<NonNullable<ConstructorParameters<typeof GPULineIntegralConvolution>[0]['output']>['speeds']>;
declare const texture: NonNullable<NonNullable<ConstructorParameters<typeof GPULineIntegralConvolution>[0]['output']>['texture']>;
declare const frame: number;
const grid = makeGPURasterMetadata({
  width: 1024, height: 512, origin: [-180, -90],
  cellSize: [360 / 1024, 180 / 512], rowDirection: 'north'
});
graph.add(
  new GPULineIntegralConvolution({
    velocities, fieldWidth: 360, fieldHeight: 180,
    grid,
    stepCount: 20, // steps per direction
    parameters: parameters.importToGraph(graph), // float32, 16
    uint32Parameters: words.importToGraph(graph), // uint32, 4
    output: {values, speeds, texture}
  })
);
const fieldPlacement = {origin: [-180, -90] as const, cellSize: [1, 1] as const};
parameters.write(
  getGPULineIntegralConvolutionParameterValues({
    fieldPlacement,
    stepLength: 0.5, // output pixels
    period: 8, // animated ripple, in steps; 0 = static LIC
    phase: frame / 30 // advance every frame to make the texture flow
  }, grid)
);
```

LIC checks the RK2 midpoint **and landing velocity** before accumulating landing noise.
For noise `[0, 1]`, step `.75`, one step per direction and a static Hann kernel (center weight 1, landing weight 0.5), the first
pixel is 0 with only one supported field cell, versus `1/3` with two supported field cells.
The landing outside field support contributes neither a sample nor a weight.
By default, the packer retains world-frame origins (`localOrigin: [0, 0]`). Supply
`localOrigin: [grid.affine[2], grid.affine[5]]` to subtract a common origin in binary64
before float32 upload. For example:

```ts
import {getGPULineIntegralConvolutionParameterValues, makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
const fieldPlacement = {origin: [10_000_000.25, 9_999_999.875] as const, cellSize: [1, -1] as const};
const grid = makeGPURasterMetadata({
  width: 4, height: 4, origin: [10_000_000, 10_000_000], cellSize: 0.5
});
const worldPacket = getGPULineIntegralConvolutionParameterValues({fieldPlacement}, grid);
// First eight words: [10000000, 10000000, 1, -1, 10000000, 10000000, 0.5, -0.5].
const localPacket = getGPULineIntegralConvolutionParameterValues({
  fieldPlacement, localOrigin: [grid.affine[2], grid.affine[5]]
}, grid);
// First eight words: [0.25, -0.125, 1, -1, 0, 0, 0.5, -0.5].
```

The output grid's affine maps `(column + 0.5, row + 0.5)` for area pixels or `(column, row)`
for point pixels to world coordinates. Rotation, reflection and shear follow the affine. Values
and speeds use row-major grid order. Texture texel `(column, row)` receives the corresponding
buffer value. Noise is indexed by output column and row, so changing grid orientation changes
where a given seeded noise pixel lands in world space.

The constructor and frame parameter packer reject `grid.affine` when its packed float32
linear coefficients have a normalized determinant below
`GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT` (2⁻¹², or 0.000244140625).
For affine `[a, b, c, d, e, f]`, the ratio is `|a*e - b*d| / (|a*e| + |b*d|)`.
A zero denominator is treated as zero. Orthogonal axes have a ratio of 1. The limit bounds
cancellation in the determinant. For near-cancelling velocity terms, LIC subtracts the adjugate
products as aligned integer significands before rounding. This can recover a lost pixel-axis
component or replace a spurious component with exact zero. When both computations give zero on
every suspect axis, LIC keeps the ordinary normalization. The step is normalized to `stepLength`
in output pixel units, with up to 256 RK2 steps in each direction.

LIC scales the sampled velocity by a power of two before computing its norm when squaring
risks underflow or overflow. The threshold and optional float32 centre speeds use world units.
On the scaled path, the inverse affine uses the original signed velocity components so a small
component can still influence the pixel step on an anisotropic grid. A speed that clearly exceeds
the float32 range is written as positive infinity, and tracing can continue with the finite
sampled components. At the float32 overflow rounding boundary, the scaled norm can produce a
nearby finite speed or positive infinity. The speed threshold uses the result of that computation.

The speed guard runs after bilinear interpolation. On devices that flush subnormal products,
sampling midway between two cells with velocity `(2^-126, 0)` can yield zero because each
half-weighted component is `2^-127`. Subnormal sampled components or speeds can also flush to
zero. Zero speed stops tracing.

Field and output grid axes each admit 1–65,535 cells, subject to storage binding limits.

The source field still uses signed cell sizes and an outer-corner origin. Its velocity components
use world axes. Repack a changed output affine without recompiling when the grid dimensions and
pixel interpretation stay fixed. Scalar LIC values need no coordinate reconstruction.
For particle and streamline positions, subtract the captured common `localOrigin` from binary64
world coordinates **before** creating float32 upload arrays. Retain particle state, previous
positions and trail history in that local frame across submissions. Restore world positions in
binary64 after readback, e.g. `worldX = Number(localX) + localOrigin[0]`; adding the origin to a
float32 history between steps loses the precision this frame preserves.

- Noise is Philox white noise per output pixel keyed by `(seed, column, row)`; the kernel is a Hann
  window, optionally times an animated ripple `0.5 * (1 + cos(2 * pi * (s / period - phase)))`.
- Streamlines step along the normalised field (RK2) and stop at the field or output edge, NaN data,
  or zero speed or speeds strictly below `minimumSpeed`. A positive landing speed equal to
  the threshold still contributes noise. Pixels whose centre has no data are NaN. LIC transforms
  world velocity by the inverse linear affine and normalizes it to `stepLength` measured along
  the output grid's pixel axes.
- The output extent is independent of the field, so a viewport renders at screen resolution from a
  coarse field.

#### How it computes

{/* lens:GPULineIntegralConvolution */}

::lens{scenario=gpu-raster.line-integral-convolution rung=datum datum=6208 caption="The centre pixel: its wind speed and the value from its weighted noise samples."}
::lens{scenario=gpu-raster.line-integral-convolution rung=formula caption="A Hann-weighted mean of the noise along the streamline, 24 steps each way."}
::lens{scenario=gpu-raster.line-integral-convolution rung=kernel caption="Each pixel traces its streamline both ways and averages the noise it visits."}
::lens{scenario=gpu-raster.line-integral-convolution rung=graph caption="A noise node fills the white noise, then the convolution node reads it."}

{/* parameters: GPULineIntegralConvolution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPULineIntegralConvolution` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPULineIntegralConvolution`.

- Packer: `getGPULineIntegralConvolutionParameterValues(settings, grid)`, writes `GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH` (16) `float32` values.
  - `grid` (`RasterGridAffine`): Output grid. Repack to change its affine, keeping dimensions and pixel interpretation fixed.
- Packer: `getGPULineIntegralConvolutionUint32ParameterValues(settings?)`, writes `GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH` (4) `uint32` values.

Parameter-buffer settings packed by `getGPULineIntegralConvolutionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Common origin subtracted from the field and grid origins in binary64 before packing. Defaults to [0, 0]. Use [grid.affine[2], grid.affine[5]] for precise relative placement. |
| `fieldPlacement` | `FlowRasterPlacement` | Field placement uses an outer-corner `origin` and signed `cellSize`. Sample `(column, row)` is at origin + `(column + 0.5, row + 0.5)` times cell size. Positive cellHeight places row zero at the smallest y; signed cell sizes set the direction of increasing indices. Zero or non-finite sizes throw. The field is sampled bilinearly between centers, with edge clamping inside its half-open outer bounds. |
| `stepLength` (optional) | `number` | Streamline step in output pixel units measured along the output grid's axes. Defaults to 0.5. The step follows the field in world space. |
| `minimumSpeed` (optional) | `number` | A streamline stops where the field is slower than this. Defaults to 0. |
| `phase` (optional) | `number` | Animation phase in kernel periods; advance it every frame to make the texture flow. Defaults to 0. |
| `period` (optional) | `number` | Ripple period in steps. `0` disables the animated ripple (static LIC). Defaults to 0. |
| `seed` (optional) | `number` | Seed of the white noise. Defaults to 0. |

Parameter-buffer settings packed by `getGPULineIntegralConvolutionUint32ParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Seed of the white noise. Defaults to 0. |

{/* /parameters */}

## `GPUStreamlines`

Traces evenly spaced streamlines from jittered seeds of a vector field and prunes them to a separation distance.

::lens{scenario=gpu-raster.streamlines rung=result caption="Seeded lines pruned to 0.5 degree separation, coloured by seed index."}

Evenly spaced streamlines (after Jobard and Lefer) whose pruning is resolved by a random priority
per seed instead of processing order, so the result is deterministic. Output is CSR polylines for a
`PathLayer`.
`GPUStreamlinesOperation` and `CPUStreamlinesOperation` publish accepted seed-row IDs in ascending
order and use the same CSR layout: `lineOffsets` delimit the lines in `positions`, with counts
and status words describing the published result. The CPU form integrates in float64 and rounds
positions once to float32. Compare positions with absolute tolerance `3e-5` times placement
magnitude; near field or occupancy-grid boundaries, integer selections can differ between forms,
including accepted IDs, offsets and counts. The horizontal-flow oracle fixture is a numerical
regression for its specified scene with absolute coordinate tolerance `5e-4`.
Optional `candidates` exposes the traced
positions before compaction and four span words per seed: backward/forward traced counts,
then backward/forward kept counts. Kept spans for rejected seeds are not a portable CPU/GPU
comparison; accepted seeds and the full traced coordinates have independent reference checks.
Omitting the candidate diagnostics preserves the compact output.

```ts
import {GPUStreamlines, getGPUStreamlinesParameterValues, getGPUStreamlinesUint32ParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const velocities: NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['velocities']>;
declare const parameters: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const words: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'uint32'>;
declare const ids: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lines']>['ids']>;
declare const count: NonNullable<NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lines']>['status']>['count']>;
declare const overflow: NonNullable<NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lines']>['status']>['overflow']>;
declare const requiredCount: NonNullable<NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lines']>['status']>['requiredCount']>;
declare const candidateOverflow: NonNullable<NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lines']>['status']>['candidateOverflow']>;
declare const lineOffsets: NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['lineOffsets']>;
declare const positions: NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['positions']>;
declare const positionCount: NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['positionCount']>;
declare const iterationLimitReached: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUStreamlines>[0]['output']>['status']>['iterationLimitReached']>;
graph.add(
  new GPUStreamlines({
    velocities, fieldWidth: 360, fieldHeight: 180,
    gridWidth: 180, gridHeight: 90, // occupancy grid; its cell is the separation distance
    seedColumns: 90, seedRows: 45, stepsPerDirection: 60, maximumIterations: 16,
    parameters: parameters.importToGraph(graph), // float32, 12
    uint32Parameters: words.importToGraph(graph), // uint32, 4
    output: {
      lines: {ids, status: {count, overflow, requiredCount, candidateOverflow}}, lineOffsets, positions, positionCount,
      status: {iterationLimitReached}
    }
  })
);
parameters.write(
  getGPUStreamlinesParameterValues({
    fieldPlacement: {origin: [-180, -90], cellSize: [1, 1]},
    gridPlacement: {origin: [-180, -90], cellSize: [2, 2]},
    stepLength: 0.5
  })
);
words.write(getGPUStreamlinesUint32ParameterValues({seed: 1, minimumPoints: 8}));
```

- Seeds form a Philox-jittered lattice over the grid extent; each is traced `L` RK2 steps backward and
  forward. Priorities are Philox keys with ties toward the lower seed index.
- The result equals a greedy pass in descending priority: reject a line whose seed cell is occupied,
  cut each direction before its first occupied cell, accept it if it keeps `minimumPoints` points,
  and occupy its cells. The GPU reaches it in at most `maximumIterations` GPU-gated rounds of claim (`atomicMax` of
  keys over the cells a line can still keep) and decide (accept lines that win all their cells);
  `status.iterationLimitReached` is 1 if rounds ran out (undecided lines are dropped).
- Published lines are in ascending seed order: line `i` is `positions[lineOffsets[i] .. lineOffsets[i + 1])`.
  `lines.status.overflow` is 1 when lines were dropped because the line or point capacity was full.
- Optional `lines.status.candidateOverflow` is 1 when the pruning budget leaves undecided seeds;
  it is independent of final capacity. `requiredCount` counts decided accepted lines and is then
  a lower bound. The CPU twin and both operation forms honor `maximumIterations` (default 32)
  and expose the same flags. `GPU_STREAMLINES_CANDIDATE_UNCONVERGED` (1) replaces the old
  overflow bit-2 constant; a zero final-capacity flag alone does not establish completeness.
- In the 16×1 constant eastward-field fixture (three seed columns, seed 3, two steps,
  capacity three lines/15 positions), `[count, overflow, candidateOverflow]` is `[2, 0, 1]`
  at budget 1 and `[3, 0, 0]` at budget 32. Read `candidateOverflow` even when capacity fits.
  `count` bounds the active lines; every remaining offset repeats `positionCount`.
  For one line with three positions and five line slots, offsets are `[0,3,3,3,3,3]`.
  Only `positions[0..positionCount)` is the readable position prefix; its tail is unspecified.
- Optional `candidates` outputs expose the traced lines before pruning, for diagnostics.

Both operation forms capture iteration budgets and nested output bindings once at construction,
including inherited getters. Mutating the original JavaScript maps later does not change the
operation; changes to bound buffer contents still apply on each execution.

#### How it computes

{/* lens:GPUStreamlines */}

::lens{scenario=gpu-raster.streamlines rung=datum datum=11 caption="Line 11: its seed index and where its points start in the shared position list."}
::lens{scenario=gpu-raster.streamlines rung=kernel caption="Seeds are traced both ways, then rounds claim and decide occupancy-grid cells."}
::lens{scenario=gpu-raster.streamlines rung=graph caption="Trace, pruning rounds, scans and publish nodes build the CSR polylines."}

{/* parameters: GPUStreamlines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUStreamlines` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUStreamlines`.

- Packer: `getGPUStreamlinesParameterValues(settings)`, writes `GPU_STREAMLINES_PARAMETER_LENGTH` (12) `float32` values.
- Packer: `getGPUStreamlinesUint32ParameterValues(settings?)`, writes `GPU_STREAMLINES_UINT32_PARAMETER_LENGTH` (4) `uint32` values.

Parameter-buffer settings packed by `getGPUStreamlinesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Planar origin subtracted before packing both placements. All returned positions, including candidates, are local; add this origin in binary64 on readback. Defaults to [0, 0]. |
| `fieldPlacement` | `FlowRasterPlacement` | Field placement uses an outer-corner `origin` and signed `cellSize`. Sample `(column, row)` is at origin + `(column + 0.5, row + 0.5)` times cell size. Positive cellHeight puts row zero at the smallest y; signed cell sizes determine the direction of increasing indices. Zero or non-finite sizes throw. Sampling is bilinear between centers, clamped inside the outer bounds. No grid affine changes this placement. |
| `gridPlacement` | `FlowRasterPlacement` | Occupancy grid placement. The cell size is the separation distance between streamlines; seeds and traced points stay inside the grid. Cell `(column, row)` is the half-open rectangle from origin + `(column, row)` times cell size to origin + `(column + 1, row + 1)` times cell size. Both cell sizes must be positive. Both cell sizes must also have finite float32 reciprocals. |
| `stepLength` | `number` | Integration step in world units. |
| `minimumSpeed` (optional) | `number` | A streamline stops where the field is slower than this. Defaults to 0. |
| `seed` (optional) | `number` | Seed of the jittered seed lattice and the line priorities. Defaults to 0. |
| `minimumPoints` (optional) | `number` | Streamlines with fewer points after trimming are rejected. Defaults to 2. |

Parameter-buffer settings packed by `getGPUStreamlinesUint32ParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Seed of the jittered seed lattice and the line priorities. Defaults to 0. |
| `minimumPoints` (optional) | `number` | Streamlines with fewer points after trimming are rejected. Defaults to 2. |

{/* /parameters */}

## `GPUChangeDetection`

Subtracts the before slice from the after slice for each band; here near-infrared and shortwave-infrared reflectance around the fire.

::lens{scenario=gpu-raster.change-detection rung=result caption="After minus before for near-infrared; strong decreases mark the fire scar."}

`GPUChangeDetection` computes per-cell change statistics over a dense float32 stack of time slices
indexed `(cell * sliceCount + slice) * bandCount + band` (cell-major, like `GPUTemporalReduction`).
A sample is missing when it is not finite (NaN or an infinity) or when the optional per-observation
`observationMask` view (`cell * sliceCount + slice`, for example a per-date cloud mask) is zero for it, the
rule of the raster time-series contributors. The modes are selected at compile time by which outputs are present; each
present output group adds one compute node (`two-slice`, `multiband`, `t-test`, `sen-slope`,
`mann-kendall`), and one thread handles one cell with fixed-order loops, so results are
deterministic and no atomics are used.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPU_CHANGE_DETECTION_PARAMETER_LENGTH, GPUChangeDetection, getGPUChangeDetectionParameterValues} from '@luma-contributors/analysis/raster-analysis';
declare const stack: NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['slices']>;
declare const cellCount: NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['cellCount']>;
declare const sliceCount: NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['sliceCount']>;
declare const difference: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['difference']>;
declare const logRatio: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['logRatio']>;
declare const tStatistic: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['tStatistic']>;
declare const tPValue: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['tPValue']>;
declare const senSlope: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['senSlope']>;
declare const mannKendallS: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['mannKendallS']>;
declare const significance: NonNullable<NonNullable<ConstructorParameters<typeof GPUChangeDetection>[0]['output']>['significance']>;
const parameters = new GPUParameterBuffer(device, {
  id: 'change-parameters',
  format: 'float32',
  length: GPU_CHANGE_DETECTION_PARAMETER_LENGTH
});
graph.add(
  new GPUChangeDetection({
    slices: stack, // cellCount * sliceCount float32 rows
    parameters: parameters.importToGraph(graph),
    cellCount,
    sliceCount,
    output: {difference, logRatio, tStatistic, tPValue, senSlope, mannKendallS, significance}
  })
);
parameters.write(
  getGPUChangeDetectionParameterValues({beforeSlice: 0, afterSlice: 11, splitSlice: 6, alpha: 0.05})
);
```

- `compile-time`: `cellCount`, `sliceCount` (2 to 256, at most 64 with `senSlope`), `bandCount`
  (default 1), the optional cell `mask`, `significanceSource`, and which outputs exist.
- `per frame` (parameter buffer, no rebuild): `beforeSlice`, `afterSlice`, `epsilon`, `alpha`,
  `splitSlice`.
- Two-slice outputs (any `bandCount`, `cellCount * bandCount` rows): `difference` (after minus
  before), `logRatio` (`ln((after + epsilon) / (before + epsilon))`, NaN when either side is
  `<= -epsilon`) and `percentChange` (`100 * (after - before) / |before|`, NaN when before is 0).
  When either value reaches 2^100 the kernel scales both by the same power of two before the
  subtraction, so intermediate overflow cannot occur and the result equals the direct expression
  whenever that is finite.
- Welch t-test between slices `[0, splitSlice)` and `[splitSlice, sliceCount)`: `tStatistic`,
  `tDegreesOfFreedom` (Welch-Satterthwaite) and two-sided `tPValue`. Missing slices are dropped; each
  group needs 2 valid slices and a positive standard error. Variance is two-pass in the ordinary
  range. For extreme within-group spreads, the kernel recomputes the centered means and squares
  the residuals in common power-of-two units. It also normalizes extreme squared standard-error
  contributions by their maximum before calculating degrees of freedom. The p-value is the
  regularized incomplete beta `I_x(df / 2, 1 / 2)`, `x = df / (df + t^2)`, by continued
  fraction (at most 64 iterations) with a Stirling log-gamma, in float32 (about 1e-4 absolute for
  `df` up to 254).
- `senSlope`: exact Theil-Sen median of the pairwise slopes over valid slices, by in-thread bounded
  max-heap selection. `O(T^2 log T)` per cell, so `sliceCount <= 64`.
- `mannKendallS` (`sint32`, integer exact), `mannKendallZ` and `mannKendallP`: tie-corrected
  variance, `Z = (S - sign(S)) / sqrt(var)`, `p = erfc(|Z| / sqrt(2))` (Numerical Recipes `erfcc`,
  relative error below 1.2e-7). Fewer than 2 valid slices give NaN; all values tied give Z 0, p 1.
- Multiband (`bandCount >= 2`, at most 16): `changeMagnitude` (Euclidean norm of the band
  difference vector, scaled before squaring for extreme differences) and `changeDirection`
  (float32 `atan2(d1, d0)` for 2 bands). With 3 to 16 bands, direction is a uint32 sign code
  with bit `b` set for an increase and bit `16 + b` for a decrease. If any band is missing,
  the direction is NaN or `0xffffffff`, depending on its format.
- `significance` (uint32): 1 significant increase, 2 significant decrease, 0 otherwise, from the
  t-test p-value (default) or Mann-Kendall p-value (`significanceSource: 'mann-kendall'`) below
  `alpha`; the sign follows the t statistic or S.
- Masked cells write NaN (float), 0 (`mannKendallS`, `significance`) or `0xffffffff` (multiband
  direction code).

#### How it computes

{/* lens:GPUChangeDetection */}

::lens{scenario=gpu-raster.change-detection rung=datum datum=2400 caption="One burn-scar cell: select the before and after slices, then subtract."}
::lens{scenario=gpu-raster.change-detection rung=formula caption="Difference of the two selected slices; masked, out-of-range or missing input gives NaN."}
::lens{scenario=gpu-raster.change-detection rung=kernel caption="One thread per cell reads both slices and writes the difference."}
::lens{scenario=gpu-raster.change-detection rung=graph caption="One two-slice node per band, sharing one parameter buffer."}

{/* parameters: GPUChangeDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUChangeDetection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUChangeDetection`.

- Packer: `getGPUChangeDetectionParameterValues(settings)`, writes `GPU_CHANGE_DETECTION_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUChangeDetectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `beforeSlice` | `number` | Slice index of the "before" slice for two-slice comparisons. Out of range makes them NaN. |
| `afterSlice` | `number` | Slice index of the "after" slice for two-slice comparisons. Out of range makes them NaN. |
| `epsilon` (optional) | `number` | Denominator guard of the log ratio. Defaults to `1e-6`. |
| `alpha` (optional) | `number` | Two-sided significance level for the `significance` class. Defaults to `0.05`. |
| `splitSlice` (optional) | `number` | First slice of the "after" group of the Welch t-test: slices `[0, splitSlice)` are "before" and `[splitSlice, sliceCount)` are "after". Must be in `[1, sliceCount - 1]`. Defaults to 1. |

{/* /parameters */}

## `GPURasterExtremaPyramid`

Builds a min and max mip chain of a raster band, each cell holding the extremes of its pixel block.

::lens{scenario=gpu-raster.raster-extrema-pyramid rung=result caption="Highest elevation of each 960 m block, level 1 of the pyramid."}

An exact min/max mip chain (Tevs et al. 2008 maximum mipmaps) for conservative ray skipping. The
[GPU Terrain](../gpu-terrain/README.md) sight-line and point-horizon contributors use it for
`traversal: 'pyramid'`.

- **Grid and outputs.** The raster is `grid` (a `GPURasterMetadata`; its width and height size the
  pyramid, cells live in pixel index space so no cell size applies). The caller-owned views go in
  `output` (`GPURasterExtremaPyramidViews`): `maximum`, `minimum`, or one `combined` view of
  `2 * layout.length` floats. With `combined`, `pyramid.output` (a `GPURasterExtremaPyramidOutput`,
  `{layout, combined}`) is what the consumers take as their `pyramid` prop.
- **Levels.** Level `L` has blocks of `firstBlockSize·2^L` pixels (default 4), down to 1×1 or
  `levelCount`. Levels are packed into one float32 view per extremum, with offsets from
  `getGPURasterExtremaPyramidLayout(grid, options)`.
- **Footprint.** With `footprint: 'bilinear'` (the default), each cell also covers one extra
  pixel column and row. Every bilinear sample whose base pixel lies in the block is then bounded by
  that one cell. `'cell'` gives the plain block extrema.
- **Validity.** Invalid pixels are excluded. Cells with no valid pixel hold ∓FLT_MAX
  (`GPU_RASTER_EXTREMA_PYRAMID_EMPTY_*`).
- **Exactness.** The GPU output is bit-identical to a CPU build. Level 0 reduces from pixels and
  each higher level reduces the 2×2 cells below in a fixed order.

#### How it computes

{/* lens:GPURasterExtremaPyramid */}

::lens{scenario=gpu-raster.raster-extrema-pyramid rung=datum datum=48 caption="Block 48, the highest block: its four children at level 0 and their maximum."}
::lens{scenario=gpu-raster.raster-extrema-pyramid rung=formula caption="A parent maximum is the largest of its 2 by 2 children; level 0 reduces valid pixels of a block."}
::lens{scenario=gpu-raster.raster-extrema-pyramid rung=kernel caption="Level 0 scans each block; a fused workgroup pass reduces 16 by 16 tiles through the higher levels."}
::lens{scenario=gpu-raster.raster-extrema-pyramid rung=graph caption="Canonicalize the band, reduce level 0, then one fused pass for the remaining levels."}


## `GPURasterWaveletTransform`

Import `GPURasterWaveletTransform` and `getGPURasterWaveletLayout` from
`@luma-contributors/analysis/raster-analysis`. Add the producer with
`graph.add(new GPURasterWaveletTransform(props))`. Supply the original full-resolution `grid` and
the same `levelCount` in both directions. The level count can range from zero through
`ceil(log2(max(width, height)))`, when the approximation reaches 1 × 1.

| Direction | Input | `output.values` |
| --- | --- | --- |
| `'forward'` | Dense packed `sint32` samples | Packed `sint32` coefficient atlas of `width * height` values |
| `'inverse'` | The full packed `sint32` atlas | Dense raster with dimensions from `layout.levels[reconstructionLevel]` |

The inverse restores full resolution at `reconstructionLevel: 0` (the default). An intermediate
level reverses the coarser decompositions and omits the finer detail bands. At
`reconstructionLevel: levelCount`, it extracts the coarsest low-low rectangle. Use
`reconstructionGrid` on the inverse producer to pair the samples with their affine. At level
`k` both affine axes scale by `2**k`, with the first pixel center anchored to the first source
pixel center.

`getGPURasterWaveletLayout(grid, levelCount)` returns the atlas length, row stride in elements and
dimensions of all low-low rectangles, starting with the full grid at level zero. At each level
`L`, the top-left rectangle of size `layout.levels[L - 1]` splits at the column and row counts
in `layout.levels[L]`. The quadrants are LL (top left), HL (top right), LH (bottom left) and HH
(bottom right), with the horizontal band named first. Only LL is split again. The row stride stays
equal to the original width. An axis of length one is copied and has an empty high band.

The CDF 5/3 lifting predicts odd samples from neighboring even samples and updates even samples
from neighboring detail coefficients using integer floor rounding. Whole-sample symmetric
extension uses the nearest available same-parity neighbor at the boundary. Forward lifts columns
before rows. Inverse undoes rows before columns and visits levels in reverse order. The even phase
starts at local index zero, including when the band represents a tile. The source affine determines
orientation.

Pass the forward `output.status` as `inputStatus` on a composed inverse. Each run writes one
`uint32` word to each of `output.status.complete` and `output.status.overflow`. Completeness is one
when no lifting result overflows and the supplied input certificate, if any, has completeness one
and overflow zero. A result outside the `sint32` range or a nonzero upstream overflow word sets
overflow to one and clears completeness. Output values can be wrapped when overflow is set.

The input must be an uncalibrated buffer band with no validity view or no-data sentinel. The grid
must have positive dimensions and at most 4,294,967,295 cells, subject to the device's storage
binding, buffer and dispatch limits. Source and reconstructed affines require six finite coefficients
and a finite nonzero determinant. An optional `levelZeroOrigin` has two finite coordinates.
Overview levels must be nonnegative safe integers. Use disjoint backing buffers for the output
and input views. Each transform uses at most one scratch raster and one internal overflow word.
This implementation covers two-dimensional integer CDF 5/3.

{/* lens:GPURasterWaveletTransform */}

## `GPURasterTemporalWaveletTransform`

Import `GPURasterTemporalWaveletTransform` from `@luma-contributors/analysis/raster-analysis`
and add it with `graph.add(new GPURasterTemporalWaveletTransform(props))`. Supply consecutive,
equally spaced frames on the same grid. The transform applies reversible integer CDF 5/3 lifting
along time at each cell, with the same spatial coordinates and affine for every frame.

Each packed view contains exactly `frameCount * grid.width * grid.height` signed 32-bit words.
Word `frame * layout.frameStride + row * layout.rowStride + column` holds the value at that
coordinate. For three frames on a 2 × 2 grid, pass a 12-word view with four row-major words per
frame.

At each level with `N` input frames, forward lifting writes `ceil(N / 2)` approximation frames
followed by `floor(N / 2)` detail frames. Each further level splits the preceding approximation
prefix. Forward output packs the coarsest approximation followed by detail bands from coarse to
fine. `transform.levels` is an immutable list of the splits from finest to coarsest. A level's
detail band occupies the half-open frame interval `[lowFrameCount, frameCount)` from its split.
`transform.layout.lowFrameCount` describes the first split. For five frames and three levels,
the input extents are `5, 3, 2`. The coarsest approximation occupies frame `0` and the packed
detail bands occupy `[1, 2)`, `[2, 3)` and `[3, 5)`. Inverse lifting visits those splits in reverse
to recover the original frame order. A single frame is copied exactly.

The even phase starts at local frame zero. Prediction subtracts the floored mean of the two
adjacent even samples from each odd sample. Update adds `floor((leftDetail + rightDetail + 2) / 4)`
to each even sample. Whole-sample symmetric extension reflects a missing neighbor to its available
same-parity neighbor. The rightmost odd sample of an even-length sequence uses the last even
sample twice. The first even sample and the last even sample of an odd-length sequence with a
nonempty detail band use the nearest detail twice. Inverse undoes the update, then the prediction.

### `GPURasterTemporalWaveletTransform` parameters

| Prop | Contract |
| --- | --- |
| `id` | Optional graph ID prefix. Defaults to `raster-temporal-wavelet-transform`. |
| `grid` | Common `GPURasterMetadata` in both directions. Supply positive dimensions and six finite affine coefficients with a finite nonzero determinant. An optional `levelZeroOrigin` has two finite coordinates. An optional overview `level` is a nonnegative safe integer. |
| `frameCount` | Integer from 1 through `floor(4,294,967,295 / layout.frameStride)`. Use the same value in both directions. |
| `levelCount` | Integer from 1 through `max(1, ceil(log2(frameCount)))`, at most 32 under the stack word limit. Defaults to 1. Use the same value in both directions. |
| `direction` | `'forward'` for decomposition or `'inverse'` for reconstruction. |
| `input` | Packed `GraphDataView<'sint32'>`. Handle calibration and missing data before packing dense sample words. |
| `inputStatus` | Optional `complete` and `overflow` views from the input producer. Pass the forward `output.status` to the inverse. |
| `output` | Packed `GraphDataView<'sint32'>` in `values` and two one-word `uint32` views in `status`. Use backing buffers disjoint from the inputs and separate storage bindings for the two status words. |

Props and view identities are fixed at construction. Buffer contents can change between
submissions. `complete = 1` certifies that all requested lifting levels completed exactly and
requires any upstream status to have `complete = 1` and `overflow = 0`. A lifting result outside
the signed 32-bit range at any level or a nonzero upstream `overflow` sets `overflow = 1` and
clears completeness. An upstream `complete` other than one clears completeness. Overflow can
leave wrapped words in the destination.

The full stack and each aligned value binding, including any alignment prefix, are limited to
4,294,967,295 words. Device buffer, storage-binding and dispatch limits apply at graph declaration.
The status node needs three storage bindings, or five with `inputStatus`. The workgroup size is
rounded down to a supported power of two.

Each lifting pass reads and writes samples in separate buffers. Multilevel forward lifting uses
`layout.lowFrameCount * layout.frameStride` signed scratch words. Multilevel inverse lifting stages
the full stack in scratch with one invocation per word and uses the caller's destination as
workspace when restoring prefixes. The graph allocates the one-word arithmetic overflow flag in a
separate buffer from sample scratch. Both buffers use the first free numbered suffix when
their preferred ID is occupied. A single level needs only the four-byte flag.
`estimatedCommandNodeCount` is three for a single level, `2 * levelCount + 1` for multilevel
forward and `2 * levelCount + 2` for multilevel inverse. Floating-point CDF 9/7 and network
streaming remain open.

{/* lens:GPURasterTemporalWaveletTransform */}

## `GPURasterPredictionConfidence`

Import `GPURasterPredictionConfidence` from `@luma-contributors/analysis/raster-analysis` and add it
with `graph.add(new GPURasterPredictionConfidence(props))`. Supply an invertible grid affine and
aligned float32 `input[member][class]` bands in grid order. Each inner array has the same number
of classes. Buffer-backed and sampled texture-backed bands follow the raster scale, offset and
validity rules. Texture inputs need `Texture.SAMPLE`. The grid affine defines pixel locations.

In `probability` mode, each member supplies finite class probabilities in [0, 1] with a sum
within 0.0001 of one. Accepted vectors are normalized. In `logit` mode, the producer applies
a separate max-shifted softmax to each member. It ranks a single member by its input scores and
ranks an ensemble by its summed probabilities with retained rounding corrections. Ties go to the
lowest class index. Maximum probability, top-two margin and normalized entropy use the mean
distribution. A missing class or an invalid distribution in any member yields `validity = 0`,
class `0xffffffff` and NaN floating outputs for that cell.

Supply distinct packed destination buffers. Surface views have one row per cell, except
`ensemble.meanProbability`, which packs one complete raster plane per class in class order.
Normalized entropy divides predictive entropy by the natural log of the class count. For two
or more members, also supply the ensemble destinations. Predictive entropy is the entropy of the
mean distribution, and expected entropy is the mean of the member entropies. Both use nats and
give zero contribution to a zero probability. Mutual information (BALD) is their difference.
Variation ratio is the fraction of member argmax votes outside the modal class.
See [Gal et al.](https://proceedings.mlr.press/v70/gal17a.html).

**Calibration.** Supply both `calibration` and `output.calibration`, with a zero-based uint32
`calibration.reference` band that has scale 1 and offset 0. Masked and out-of-range labels leave the
prediction surfaces intact and are excluded from calibration. The stored float32 maximum determines
membership in `binCount` equal-width bins on [0, 1]. The left edge is inclusive and the right edge
is exclusive, with 1 included in the final bin. Each bin publishes its count, mean confidence and
top-class accuracy. Empty bins have count zero and NaN averages. Expected calibration error is
the count-weighted mean absolute confidence–accuracy gap. Maximum calibration error is the
largest gap. The Brier score is the mean sum of squared class probability errors against one-hot
labels, on a [0, 2] scale. Zero eligible pairs give `validCount = 0` and NaN scalar scores.
See [netcal](https://github.com/EFS-OpenSource/calibration-framework#confidence-calibration-metrics)
and [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html).

**Temperature scaling.** For logits, supply `calibration.temperatureScaling` and its matching
output. Pack the bounds and absolute bracket tolerance with
`getGPURasterPredictionConfidenceParameterValues` into a three-word float32 `GPUParameterBuffer`.
The ordered bounds default to [1/16, 16] and must stay inside that interval. The tolerance
defaults to 0.001 and accepts [2⁻¹⁶, 1]. The fixed-order objective is the mean negative log
probability of the reference class under the predictive mixture. The fit compares the bounds,
temperature 1 if admissible, golden-section probes and the final midpoint. A zero iteration budget
compares the initial midpoint and admissible endpoints and temperature 1. Exact objective ties
keep the first candidate, starting with the admissible temperature closest to 1. An ensemble can
have several minima. The selected temperature is applied to each member before surfaces and
calibration scores are written. Use independent labels to assess calibration on unseen data.
See [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html).

The status reports `validity`, `iterationCount`, `converged` when the final bracket meets the
tolerance, and `iterationLimitReached` when a valid fit exhausts its budget first. With invalid
parameters or no eligible labels, fit scalars are NaN, status fields are zero, and surfaces use
temperature 1. A fitted NLL above the float32 range is published as positive infinity. With
extreme logits and sparse labels, raster-wide loss scaling can underflow even when the mean NLL
over eligible labels is representable. When the fit detects that a positive loss reduced to zero,
`negativeLogLikelihood` is NaN and the temperature and fit status are still published.

**Limits and replay.** Use 2–32 classes, 1–16 members, at most 4,194,304 cells and at most
33,554,432 packed class values. Calibration supports 1–64 bins. Temperature fitting defaults
to 24 bracket updates and supports 0–32. Device storage, allocation and dispatch limits apply,
including 8 × 8 raster conversions on both grid axes. Grid and band metadata, view layouts,
bin count and iteration budget are fixed at construction. Values, validity flags, labels and
packed temperature parameters can change per submission. The producer uses graph-owned scratch
and performs no readback.

{/* lens:GPURasterPredictionConfidence */}

{/* parameters: GPURasterPredictionConfidence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterPredictionConfidence` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterPredictionConfidence`.

- Packer: `getGPURasterPredictionConfidenceParameterValues(options?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPURasterPredictionConfidenceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumTemperature` (optional) | `number` | Inclusive lower temperature bound. Defaults to 1/16. |
| `maximumTemperature` (optional) | `number` | Inclusive upper temperature bound. Defaults to 16. |
| `tolerance` (optional) | `number` | Absolute bracket-width stopping tolerance. Defaults to 0.001. |

{/* /parameters */}

## `GPURasterGaussianExceedance`

Import `GPURasterGaussianExceedance` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPURasterGaussianExceedance({grid, input, parameters, output}))`.
Pack the live threshold in the calibrated mean's units with
`getGPURasterGaussianExceedanceParameterValues(threshold)`. Supply packed `float32` probability
and `uint32` validity destinations and both one-word status destinations.

For positive variance `v`, the probability is the Gaussian upper tail at
`(threshold - mean) / sqrt(v)`. A threshold equal to the mean gives 0.5. With zero variance,
including signed zero, the distribution is a point mass and strict exceedance gives one only
when the mean exceeds the threshold. The shader evaluates the smaller tail directly with the
complementary error function. Float32 can round probabilities near one to one and far tails
to zero. Nonfinite thresholds invalidate every cell independently of whole-source status.

{/* lens:GPURasterGaussianExceedance */}

{/* parameters: GPURasterGaussianExceedance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterGaussianExceedance` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterGaussianExceedance`.

- Packer: `getGPURasterGaussianExceedanceParameterValues(threshold)`, writes `GPU_RASTER_GAUSSIAN_EXCEEDANCE_PARAMETER_LENGTH` (1) `float32` values.
  - `threshold` (`number`)

{/* /parameters */}

## `GPURasterChangeSignificance`

Import `GPURasterChangeSignificance` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPURasterChangeSignificance({grid, before, after, dependence, output}))`.
Use `dependence: {kind: 'independent'}` to set covariance to zero or
`{kind: 'covariance', covariance}` to supply an aligned cross-epoch covariance band in squared
mean units. The covariance is between the two epochs at the same cell. The band can carry its
own validity, raw NoData and calibration.

The `float32` destinations hold `difference = after.mean - before.mean`,
`variance = before.variance + after.variance - 2 * covariance`, and
`pValue = erfc(abs(difference) / sqrt(2 * variance))` for positive difference variance.
Covariance must satisfy `covariance² <= before.variance * after.variance` for the calibrated
float32 inputs. Equality is allowed, including unequal marginal variances. With zero difference
variance, equal means give a p-value of one and unequal means give zero. The shader evaluates
the two-sided tail directly. Devices may flush subnormal tails to zero. Subnormal difference
variance and difference variance rounded to the largest finite float32 word invalidate the cell.
The latter word can conceal overflow. P-values are per-cell and unadjusted. The caller chooses
the significance level and any multiple-testing adjustment.

Expected splat depth and its weighted population variance describe depth spread. To interpret
these p-values as inference about a change in an estimated mean, supply a variance model for
the estimator. Spatially correlated zonal uncertainty requires a separate propagation model.

{/* lens:GPURasterChangeSignificance */}

### Shared input layout and limits

- **Bands.** `{kind: 'bands', mean, variance, calibration?, status?}` accepts packed float32
  buffer bands with optional uint32 validity, a raw NoData sentinel and band scale and offset.
  The caller co-registers cells and matches support and units. Variance uses squared mean units.
  Change significance rejects conflicting vertical datum declarations on the mean bands.
- **Live calibration.** `getGPUVarianceBandCalibrationParameterValues(mean, variance)` packs
  `[scale, offset, noDataValue]` for the mean and then the variance into the six-word
  `calibration` view. `getGPUVarianceBandCalibrationParameterValues(covariance)` packs three
  words for `dependence.calibration`. These views replace the construction-time metadata.
  The packer defaults to scale one, offset zero and NaN NoData. NaN disables finite raw
  sentinel matching. A live block with infinite NoData or nonfinite scale or offset invalidates
  the affected cells. The construction-time fallback rejects such metadata.
- **Local kriging.** `{kind: 'local-kriging', queryCount: kriging.queryCount, output: kriging.props.output}`
  borrows packed `float32x4` predictions and `uint32` status. Lanes zero and one give the
  prediction and latent point or block variance. The bound query count must match the number
  of cells. Views can have spare capacity and a borrowed tile can provide its own raster-ordered
  prefix and cell count. A nonzero prediction status invalidates that cell.
- **Splat depth.** `{kind: 'splat-depth', mean: depth.port.expected, variance: depthVariance.port}`
  borrows the expected depth and weighted depth variance. Request both products. They must
  agree on the camera parameter view, camera kind, depth kind and depth sample mode, including
  across two typed splat epochs. Use the same depth support and matching opacity and alpha
  settings. Exceedance approximates the distribution of sampled depth with Gaussian moments.
- **Missing values and status.** Zero validity, raw NoData, nonfinite values and negative
  calibrated marginal variances invalidate a cell. A stored subnormal marginal variance
  word is rejected before float arithmetic. The smallest usable positive variance is `2 ** -126`.
  Invalid cells write NaN to every float destination and zero to validity. Valid cells set
  validity to one. `output.status.approximation` is always one.
  `output.status.inputIncomplete` is one when source-wide loss suppresses all dependent
  cells. A supplied raw-band `complete` word must equal one, and `candidateOverflow` and
  `overflow` must equal zero when supplied. Typed splat inputs supply depth candidate
  overflow, projection precision culls and variance candidate overflow.
- **Capacity and replay.** Use an invertible affine and at most 8,388,608 index-aligned cells.
  Device storage, alignment, allocation and dispatch limits can lower the bound. Exceedance
  reserves eight scratch bytes per cell. Change reserves two aligned eight-byte epoch
  slices per cell. Its covariance route adds four bytes per cell and a word for stable
  subtraction order, with up to 504 alignment bytes. Each output needs a distinct backing
  buffer disjoint from all input buffers. Extra raster output rows are left untouched. Grid
  shape, input and dependence kinds, fallback metadata and bound views are fixed at construction.
  Estimates, masks, thresholds, calibration, covariance and loss flags can change on replay.

## `RasterWindowExecution`

Import `RasterWindowExecution` and `planRasterWindowExecution` from
`@luma-contributors/analysis/raster-analysis`. Construct the executor with a byte-budgeted plan,
then call `await execution.run(signal)`. Each slot stays reserved through decoding, processing,
readback and cleanup. The executor folds completed partials in row-major plan order, even when
callbacks settle out of order. One instance accepts one active run and can be reused after settlement.

{/* lens:RasterWindowExecution */}

### `RasterWindowExecution` parameters

| Prop | Description |
| --- | --- |
| `plan` | A `planRasterWindowExecution` or compatible `planRasterWindows` result for one affine level. Reserve 1–64 slots and keep the source cell count within `Number.MAX_SAFE_INTEGER`. |
| `decodedBandCount` | The 1–256 bands returned by the decoder before optional selection. |
| `format` | The statistic band's `float32`, `sint32` or `uint32` representation. |
| `histogramEdges` | 2–257 literal edges, strictly increasing in the sample representation. Float edges are rounded to float32, and the final bin includes its upper edge. |
| `windowOptions` | Optional `bands` and `alphaBand` selection as in `GPURasterWindow`. |
| `readWindow` | Returns the decoded raster for `window.availablePixelBounds` with the planned dimensions and declared band count. |
| `executeWindow` | Processes the owned core and returns a settled, certified `RasterWindowReduction`. |
| `output` | Caller-owned `Float64Array` destinations for sum, minimum, maximum, count and histogram, plus a one-word `Uint32Array` completion flag. Each statistic has one slot except the histogram. |

Pass the selected band count to `planRasterWindowExecution`. This sizes the core against the byte
budget and decoded-window upload limits. The executor checks the largest actual clipped input,
including interior halos, before any payload reads. The adapter allows up to 16,000,000 decoded
cells and 128 MiB of staging per window. That upload includes one value and one validity word per
selected band per cell, plus a four-byte completion word. Include decoded and staged copies, core
scratch, graph storage and readback in the planner's byte rates.

The read callback receives the descriptor, slot index, abort signal and `deferRelease`. Read the
available bounds from the same level and source revision in planner pixel order with correct
georeferencing. The execution callback receives the decoded raster, `GPURasterWindow` options
and description, plus the statistic format and edges. The upload options express the padded
request and core in the decoded payload's pixel lattice. The upload clips to the available samples.
For a padded plan, the read remains clipped. Materialize any virtual padding with a caller-defined
border policy and pass actual storage and core bounds to the reducer in the same pixel lattice.

Allocate or reuse slot-local buffers, upload native-format edges, submit processing and read back
a completed core partial in the callback. Its sum is a `bigint` in units of 2⁻¹⁴⁹ for float32 or
one for integer bands. Register each temporary resource with `deferRelease` as it is acquired.
Settle both callbacks only when their resources can be released, including work already submitted
when cancellation arrives. The executor snapshots the histogram, attempts disposers once in reverse
order, and on failure or cancellation stops scheduling, signals peers and drains active callbacks
and cleanup before rejecting. Cleanup failures can be aggregated with the primary error. The
caller owns teardown of resources retained across windows or runs.

Keep the destinations live and unmodified during the run. The executor sets
`output.status.complete[0]` to one only after publishing every destination. Failure or
cancellation clears completion and preserves prior statistics. An empty result publishes zero
count, sum and histogram bins, with NaN extrema. The executor adds exact sum coefficients and
rounds to binary64 once. Partitioning the same samples into different cores preserves the sum and
exact counts when the per-window callbacks implement the same sample, validity and edge rules.

## `GPURasterWindowReduction`

Import `GPURasterWindowReduction` from `@luma-contributors/analysis/raster-analysis`.
Add it to the graph after the band producer. The owned core contributes raw sample values,
excluding zero-validity cells, native nodata and nonfinite float32 samples. Values outside the
histogram range still contribute to count, sum and extrema. Bins are left-closed and right-open
with the final endpoint included.

{/* lens:GPURasterWindowReduction */}

### `GPURasterWindowReduction` parameters

| Prop | Description |
| --- | --- |
| `band` | Packed buffer-backed `float32`, `sint32` or `uint32` values with optional uint32 validity and a native nodata sentinel. |
| `availablePixelBounds` | Nonempty half-open rectangle of actual resident storage. |
| `corePixelBounds` | Nonempty half-open owned rectangle, contained in the resident bounds and in the same pixel lattice. |
| `histogramEdges` | Packed native-format view with one more row than the 1–256 histogram bins. Edge contents can change on replay. |
| `inputComplete` | Optional one-word uint32 upstream certificate. A value other than one clears final completion. |
| `output` | Disjoint packed destinations for sum words, two native-format extent words, a uint32 histogram, a uint32 count and uint32 `status.complete`. |

Read outputs with a complete certificate. Nonfinite or non-increasing edges clear completion.
Float histogram comparisons use ordered integer keys with a single zero key. Extrema preserve the
native float32 bits, including subnormals and the two signs of zero. Read the extrema only when
`validCount` is positive. An all-invalid core publishes zero count, sum and histogram.

Allocate `RASTER_WINDOW_FLOAT_SUM_WORD_COUNT` (40) signed words for a float32 sum and use
`decodeRasterWindowFloatSum` on the readback. Each word holds a signed base-128 subtotal and the
reconstructed coefficient is in units of `RASTER_WINDOW_FLOAT_SUM_UNIT` (2⁻¹⁴⁹). Integer bands use
four uint32 byte totals. Call `decodeRasterWindowIntegerSum(words, validCount, format)` to recover
the exact coefficient, including signed bias.

Read-only inputs may alias. Writable byte ranges must be disjoint from all inputs and from one
another. Use one graph handle per physical buffer with an active writable view. Adjacent count and
completion words may share that handle. Layouts, bounds and formats are fixed when constructed.
The reducer supports at most 16,000,000 owned cells and 4,294,967,295 resident cells, subject to
device allocation, binding and dispatch limits. The preparation stage uses six storage bindings
for float32 and seven for integers. The core extractor uses 8 × 8 workgroups and the reduction
and histogram use 256 lanes. The contributor estimates at most 31 command nodes.

## Related pages

- [GPURaster operations reference](/docs/api/gpu-raster/operations)
- [GPU Terrain](/docs/api/gpu-terrain)
- [GPU Core](https://luma.gl/docs/api-reference/experimental/gpu-core)
