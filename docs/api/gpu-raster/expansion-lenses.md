# Raster operation recordings

<a id="expansion-computation-lenses"></a>

Import from `@luma-contributors/analysis/raster-analysis`.

These executable examples use an explicit synthetic 3 × 3 grid. Each graph runs the named public contributor and records real GPU inputs and outputs. The graph rung exposes procedural stages and completeness evidence.

## Recordings by task

- [Raster morphology and surface preparation](./expansion.md#morphology-and-surface-preparation): reconstruction, holes, skeletons, rank and medial axis.
- [Cost surfaces and travel](./expansion.md#costs-and-travel): directed walking costs.
- [Terrain hydrology](../gpu-terrain/expansion-lenses.md): downstream distance and compact stream reaches.
- [Geometry and coverage](./expansion.md#geometry-and-coverage): fractional coverage and polygon integration.
- [Reprojection](./tile-reprojection.md): resident tile assembly, sampling and validity.
- [Flow diagnostics](#flow-diagnostics-recordings): ridge, particle and streamline recordings, plus separate flow-map/FTLE catalog examples.

Historical capability IDs and class fragments below remain stable.

## GPURasterFillNoData

[Inputs, outputs and limits](./fill-nodata.md).

{/* lens:GPURasterFillNoData */}

Disk search uses original valid donors only; nearest or inverse-distance weighted interpolation preserves observed samples.

::lens{scenario=gpu-raster.raster-fill-no-data rung=graph}

## GPURasterRankFilter

[Inputs, outputs and limits](./expansion.md#morphology-and-surface-preparation).

{/* lens:GPURasterRankFilter */}

Select sorted[min(floor(q*n),n-1)] from the finite square neighborhood; invalid centers remain invalid.

::lens{scenario=gpu-raster.raster-rank-filter rung=graph}

## GPURasterFractionalCoverage

[Inputs, outputs and limits](./expansion.md#geometry-and-coverage).

{/* lens:GPURasterFractionalCoverage */}

Coverage is polygon-cell intersection area divided by affine cell area, assembled from clipped triangles.

::lens{scenario=gpu-raster.raster-fractional-coverage rung=graph}

## GPURasterFractionalZonalStatistics

[Inputs, outputs and limits](./expansion.md#fractional-quantities).

{/* lens:GPURasterFractionalZonalStatistics */}

Extensive totals sum value times fraction; density integrals additionally multiply cell area. Means divide weighted values by observed fractions.

::lens{scenario=gpu-raster.raster-fractional-zonal-statistics rung=graph}

## GPURasterReconstruction

[Inputs, outputs and limits](./expansion.md#morphology-and-surface-preparation).

Reconstruction accepts raster bands through the CPU/GPU operation wrappers; caller-owned geometry
and raster metadata remain explicit.

{/* lens:GPURasterReconstruction */}

Geodesic dilation iterates min(mask, neighborhood maximum) until a verified fixed point; erosion is the dual.

::lens{scenario=gpu-raster.raster-reconstruction rung=graph}

## GPURasterFillHoles

[Inputs, outputs and limits](./expansion.md#morphology-and-surface-preparation).

{/* lens:GPURasterFillHoles */}

Reconstruct boundary-connected background and complement it to fill enclosed background components.

::lens{scenario=gpu-raster.raster-fill-holes rung=graph}

## GPURasterReprojection

[Inputs, outputs and limits](./expansion.md#gpurasterreprojection).

{/* lens:GPURasterReprojection */}

Map destination centers through the inverse projection and source affine, then sample the supplied source support.

::lens{scenario=gpu-raster.raster-reprojection rung=graph}

## GPURasterWalkingCost

[Inputs, outputs and limits](./expansion.md#costs-and-travel).

{/* lens:GPURasterWalkingCost */}

Directed least costs obey D(v)=min(D(v),min_u(D(u)+cost(u,v))); Tobler speed is 6 exp(-3.5 abs(slope+0.05)) km/hour.

::lens{scenario=gpu-raster.raster-walking-cost rung=graph}

## GPURasterWatershedSegmentation

This example shows the default FIFO priority flood, which selects the smallest path maximum
elevation and breaks ties by discovery age.

{/* lens:GPURasterWatershedSegmentation */}

Priority flood selects the smallest path maximum elevation, breaking ties by FIFO discovery age.

::lens{scenario=gpu-raster.raster-watershed-segmentation rung=graph}

## GPURasterSkeleton

[Inputs, outputs and limits](./expansion.md#morphology-and-surface-preparation).

{/* lens:GPURasterSkeleton */}

Zhang-Suen alternates two deletion phases preserving connectivity until no foreground cell changes.

::lens{scenario=gpu-raster.raster-skeleton rung=graph}

## `addRoadExtractionRecipe`

Call `addRoadExtractionRecipe(graph, props)` from `@luma-contributors/analysis/raster-analysis`
with a packed float32 road-probability band and its grid. Pack `thresholds` using
`getGPURoadExtractionThresholdValues({lowThreshold, highThreshold})`. Pack `parameters` using
`getGPURasterSkeletonNetworkParameterValues({grid, minimumSpurLength})`, including the matching
`cellSizeMode`, `spatialContext` and `localOrigin` when supplied. Both views can be updated between
submissions. The raster affine determines placement and row order. Coordinates are relative to
`localOrigin`. Use a zero spur length to disable pruning.

An eight-neighbour flood grows from valid cells at or above `highThreshold` through cells at or
above `lowThreshold`. Invalid, nodata, nonfinite and out-of-range probabilities are missing.
Square closing fills small gaps using clamped boundaries and preserves missing centres. The
skeleton stage thins the mask, contracts adjacent junction cells and removes short terminal
branches. Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel-wide strokes,
even when it converges.

| Setting | Accepted range or required capacity |
| --- | --- |
| Raster cell count | 1 to 262,144. |
| Thresholds | `0 <= lowThreshold <= highThreshold <= 1`. |
| `closingRadius` | 0 to 8 pixels, default 1. Zero bypasses closing. |
| `maximumHysteresisIterations` | 1 to 1,024, default 64. |
| `maximumThinningIterations` | 1 to 1,024, default 64. |
| `maximumIterations` | 0 to 64 spur-pruning rounds, default 8. |
| Skeleton nodes, undirected edges and vertices | Independent capacities from 1 up to one, four and eight times the cell count, respectively. |
| CSR offsets, neighbors and weights | Node capacity plus one offsets and exactly twice the undirected edge capacity neighbor and weight slots. |
| Noding offsets and positions | Undirected edge capacity plus one offsets and raw vertex capacity plus twice the undirected edge capacity positions. |

Supply distinct packed caller-owned output views. The recipe requires WebGPU and eight storage
bindings per shader stage. Device binding sizes and the inherited affine precision checks apply.

`result.outputs.skeleton` retains traced polylines, attachment cells, segment lengths and required
counts. Costs sum the distances between traced cell centres, excluding travel inside contracted
junctions. The default uses affine units. Geographic and Web Mercator modes use latitude-scaled
ground metres and set the skeleton approximation flag.

`result.outputs.csrStorage` has a slot in each direction for ordinary edges and one slot for a
self-loop. Parallel edges are retained. Rows are sorted by source node and preserve original
skeleton edge order within each row. The last offset and `result.outputs.status.count` both give
the live slot count. Spare node rows repeat the terminal offset and unused slots contain missing
node indices and NaN weights. `result.outputs.status.complete` certifies the thresholds,
convergence and capacity. `result.outputs.status.overflow` reports capacity loss independently.
Iteration or capacity limits can publish a partial network. Raw invalid GPU threshold pairs
publish an empty network with `complete = 0`.

`result.outputs.stitchingMask` exposes the binary post-hysteresis, post-closing values and
validity as packed `uint32` views before local thinning. Pass the tile's `result.outputs` to
[`GPURoadEndpointStitching`](#gpuroadendpointstitching) to reconcile seams.

For planar `GPUNetworkNoding`, pass `lines: result.outputs.lines`. This packed geometry adds
straight connectors between displaced attachments and their contracted junction representative.
Spare line offsets repeat the terminal vertex offset. Geometric noding can split crossings, and
its lengths include the added connectors. Carry the extraction certificate separately alongside
noding. Road probability inference, grade inference, travel restrictions and other traversal
costs are application or follow-on work.

{/* lens:addRoadExtractionRecipe */}

## `GPURoadEndpointStitching`

Import from `@luma-contributors/analysis/raster-analysis`. Give each halo-free tile half-open
global pixel bounds and the `outputs` from `addRoadExtractionRecipe` as its `network`. Use
one affine lattice, pixel interpretation, spatial context, local origin and distance mode across
all tiles. The tile-wide `grade` defaults to zero and accepts integers through 4,294,967,294.
Tile bounds within one grade must be disjoint. Bounds on different grades can overlap at the
same global cells. Supply separate extractions for different grades.

A touching same-grade component is retraced when every tile supplies `stitchingMask` and the
component has no explicit attachment maps. Cells retain their global indices. The joined mask
is thinned and its edges and junctions traced again, including branches into the interiors of
local edges and across corner seams. The retrace contracts junction cells and excludes travel
inside those junctions from edge lengths. Zhang–Suen thinning can erase isolated 2 × 2 blocks
and some two-pixel strokes. A single-tile invocation preserves the original CSR words.

For direct links, supply a packed `uint32` `attachmentNodes` view with one value per tile cell.
At the border, each value is a live tile-local node row or `0xffffffff` for no attachment.
Interior values are ignored. An explicit map selects direct linking throughout its touching
same-grade component. Direct linking retains the local edges and adds one affine step per
linked eight-neighbour border-cell pair. If either side of a direct seam lacks a map, the
stitcher uses the available local skeleton attachment IDs and sets `complete = 0`.

Call `getGPURoadEndpointStitchingCapacity(grid, tiles)` before allocating the output views.
Use `nodeCapacity` rows for `topology.nodePositions`, `nodeCapacity + 1` for
`topology.offsets`, and `2 * edgeCapacity` for both `topology.neighbors` and `topology.weights`.
Supply one-row `uint32` views for `nodes.status.count`, `pieces.status.count` and all
`status` fields. Pack the global affine and spur length into `parameters`. Add the contributor
with `graph.add(stitching)`. Its `outputTopology` can feed `addRoadExtractionCostMatrix`
with the live node count and build status.

The node count and `status.count` delimit the live CSR prefixes. The directed CSR stores both
directions for ordinary edges and one slot for a self-edge. `pieces.status.count` counts live
undirected edges. `complete` accounts for source evidence, capacity and retrace convergence.
`overflow` reports capacity loss. `inputIncomplete` reports incomplete extraction, missing
seam evidence or malformed live input. `converged` and `iterationLimitReached` report the
retrace outcome. `uncertainCount` is zero. Uniform weights use affine units. Geographic and
Web Mercator modes use approximate latitude-scaled ground metres and set `approximation`.
Those modes require axis-aligned affines and ground-step components bounded by 2^126.

| Setting | Accepted range or required capacity |
| --- | --- |
| Tile count | 1 to 64. |
| Total tile cells | Up to 1,048,576, counting each grade's tiles separately. |
| Planned undirected edges | Up to 1,048,576 local, retraced and candidate seam edges. |
| Retracing window | Up to 262,144 cells per component, including gaps in its bounding rectangle. |
| Global grid cell count | 1 to 4,294,967,295. |
| `maximumThinningIterations` | 1 to 1,024 per retraced component, default 64. |
| `maximumIterations` | 0 to 64 spur-pruning rounds per retraced component, default 8. |

WebGPU with at least eight storage bindings per shader stage is required. Shared device
binding, command budget and affine precision limits apply. Tile order determines dense node
order, with a retraced component placed at its earliest input tile. View contents can change
on replay. Cross-tile hysteresis and closing, grade inference and travel restrictions remain
separate work.

{/* lens:GPURoadEndpointStitching */}

{/* parameters: GPURoadEndpointStitching generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURoadEndpointStitching` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURoadEndpointStitching`.

- Packer: `getGPURasterSkeletonNetworkParameterValues(options)`, writes the `float32` parameter view.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPURasterSkeletonNetworkParameterValues`:

| Field | Type | Description |
|---|---|---|
| `grid` | `GPURasterMetadata` | - |
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | - |
| `spatialContext` (optional) | `GPUSpatialContext` | - |
| `localOrigin` (optional) | `readonly [number, number]` | Additional float64 origin subtracted from the affine in its declared frame. Defaults to [0, 0]. |
| `minimumSpurLength` (optional) | `number` | Remove terminal branches shorter than this value. Zero disables pruning. |

{/* /parameters */}

## `addRoadExtractionCostMatrix`

Import from `@luma-contributors/analysis/gpu-network`.

Call `addRoadExtractionCostMatrix(graph, result.outputs.routing, props)` before compiling the
same graph. Supply `props.output.status.sourceComplete` as a one-word `uint32` view. The helper
routes over the live node count and combines the extraction certificate with the cost matrix
source diagnostics. The routing port shares the extraction `complete` and `overflow` views.

For a stitched network, pass `stitching.outputTopology` in place of `result.outputs.routing`.

For a consumer requiring plain CSR, materialize exact-sized views after obtaining the live node
count and carry the build certificate separately.

Use [raster skeleton network extraction](./expansion.md#gpurasterskeletonnetwork) to turn the
thinned mask into junctions, endpoints and edge polylines.

## `addPhysarumTrailNetworkRecipe`

Call `addPhysarumTrailNetworkRecipe(graph, props)` from `@luma-contributors/analysis/raster-analysis`
after declaring the stage that writes the trail and its diagnostics. Pass the same grid and raw
`float32` band from `state.trail`. When the simulation publishes combined `output.validity`, pass
`{...state.trail, validity: output.validity}`. Advancing submissions deposit NaNs in excluded cells,
so those cells are background even without a combined validity view. Zero-step submissions preserve
the existing trail and validity. Initialize both for the first submission or pass a previously
published snapshot. The recipe borrows the simulation buffers read-only.

A valid cell enters Zhang–Suen thinning when its finite concentration is strictly above the
threshold. An integer-bit guard clears classifications for nonfinite concentrations. A nonfinite
threshold clears the entire mask and its stage certificate. Thinning can erase isolated 2 × 2 blocks
and some two-pixel strokes.

### Parameters

| Setting | Accepted range or required layout |
| --- | --- |
| `grid` | Source grid and authoritative affine, with 1 to 262,144 cells. Grid shape and pixel interpretation are fixed for the compiled graph. |
| `input` | Packed raw `float32` concentrations and optional packed `uint32` validity, each with one row per cell. Omit `scale`, `offset` and `noDataValue`. |
| `inputStatus` | One-word `uint32` views for `iterationCount`, `iterationLimitReached` and `invalidCount`. An optional one-word `complete` must certify the exact retained or newly deposited snapshot. |
| `threshold` | One packed `float32` row. Update between submissions. |
| `parameters` | Dedicated caller-owned `GPUParameterBuffer<'float32'>` of length 10. The recipe initializes it from the grid, placement and initial spur length. |
| `minimumSpurLength` | Initial finite nonnegative pruning threshold in edge length units. Defaults to zero. |
| `maximumThinningIterations` | 1 to 1,024, default 64. |
| `maximumIterations` | 0 to 64 pruning rounds, default 8. |
| `cellSizeMode`, `spatialContext`, `localOrigin` | Inherited coordinate options. `uniform` is the default. |
| `output` | Packed caller-owned skeleton-network views. Node, edge and vertex capacities range from 1 up to one, four and eight times the grid cell count, respectively. |

Write new values from `getGPURasterSkeletonNetworkParameterValues` to update the affine or
spur length while retaining the compiled grid conventions. The recipe requires WebGPU, eight
storage bindings per shader stage and the inherited dispatch, storage and affine precision limits.
The skeleton schedule estimate plus three recipe commands must fit the shared 32,768-command
budget. See the [skeleton network parameters and output layouts](./expansion.md#gpurasterskeletonnetwork).
Use distinct scalar status destinations. Disjoint writable views that share a physical buffer must
use one graph handle and satisfy the skeleton stage's binding alignment rules. Ground-step
components must fit the inherited float32 bound of 2^126.

### Geometry and completeness

Read the node, edge and vertex counts to delimit the live prefixes. Each edge's ordered vertices
follow source cell centers using the full affine and pixel interpretation, relative to `localOrigin`.
`edges.sourceFeatureRows` and `edges.endAttachmentCells` are the row-major cells of the first and
last vertex. Decode a cell as `column = cell % width` and `row = floor(cell / width)`. An attachment
can differ from its contracted junction representative. A degree-two cycle yields a single self-edge
with matching start and end cells. Edge costs omit travel inside a contracted junction. The default
cost mode uses affine units. The `web-mercator` and `geographic` modes use midpoint scale on
axis-aligned affines and publish approximate ground metres. The recipe performs no reprojection.

`output.status.complete` requires a finite threshold, a complete skeleton network, and source
snapshot evidence with zero request-limit and invalid-agent diagnostics. If `inputStatus.complete`
is supplied it must equal one, including on an advancing submission. Otherwise the recipe requires
positive `inputStatus.iterationCount`. Physarum refreshes diagnostics even on a zero-step replay,
so the caller must preserve any prior loss in the retained snapshot certificate. Use `result.status.stages`
to inspect `physarum`, `threshold`, `skeleton-network`, `nodes`, `edges` and `trail-network`.
The other top-level status words retain the skeleton network's meaning. The recipe publishes
available geometry when incomplete. The simulation's finite-horizon `converged` field is independent
of recipe completeness.

{/* lens:addPhysarumTrailNetworkRecipe */}

## GPURasterMedialAxis

[Inputs, outputs and limits](./expansion.md#exact-medial-disk-containment).

{/* lens:GPURasterMedialAxis */}

Retain Euclidean foreground disks that are not contained in another foreground disk, including exterior background.

::lens{scenario=gpu-raster.raster-medial-axis rung=graph}


## `GPURasterTileReprojection`

[Inputs, outputs and limits](./tile-reprojection.md).

The recording shows full-grid mosaic assembly and bilinear sampling. The automatic route can select a smaller window over the same resident source lattice on each submission.

{/* lens:GPURasterTileReprojection */}

::lens{scenario=gpu-raster.raster-tile-reprojection rung=result caption="Inspect synthetic outputs and validity."}

::lens{scenario=gpu-raster.raster-tile-reprojection rung=graph caption="Inspect the actual GPU command graph."}

## Flow diagnostics recordings

Recorded GPU examples:

- [Scalar-ridge recordings](./flow-map-and-particle-diagnostics.md#gpuscalarfieldridges): result, formula, datum, kernel and graph captures.
- [Particle-advection recordings](./operations-analysis.md#gpuparticleadvection): persistent particle positions and trails.
- [Streamline recordings](./operations-analysis.md#gpustreamlines): traced lines, pruning and compact publication.

Separate catalog examples: [Lagrangian flow-map run](/fn/lagrangian-flow-map) and
[FTLE run](/fn/lagrangian-finite-time-lyapunov-exponent). These catalog examples are not dedicated
recording directives on this guide. No dedicated connectivity or residence-time recording is
available here; use the [connectivity contract](./flow-map-and-particle-diagnostics.md#connectivity-matrix)
and [residence-time contract](./flow-map-and-particle-diagnostics.md#gpulagrangianflowmap).
