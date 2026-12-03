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

For planar `GPUNetworkNoding`, pass `lines: result.outputs.lines`. This packed geometry adds
straight connectors between displaced attachments and their contracted junction representative.
Spare line offsets repeat the terminal vertex offset. Geometric noding can split crossings, and
its lengths include the added connectors. Carry the extraction certificate separately alongside
noding. Road probability inference, grade separation, travel restrictions, other traversal costs
and stitching across independently extracted tiles are application or follow-on work.

{/* lens:addRoadExtractionRecipe */}

## `addRoadExtractionCostMatrix`

Import from `@luma-contributors/analysis/gpu-network`.

Call `addRoadExtractionCostMatrix(graph, result.outputs.routing, props)` before compiling the
same graph. Supply `props.output.status.sourceComplete` as a one-word `uint32` view. The helper
routes over the live node count and combines the extraction certificate with the cost matrix
source diagnostics. The routing port shares the extraction `complete` and `overflow` views.
For a consumer requiring plain CSR, materialize exact-sized views after obtaining the live node
count and carry the build certificate separately.

Use [raster skeleton network extraction](./expansion.md#gpurasterskeletonnetwork) to turn the
thinned mask into junctions, endpoints and edge polylines.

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
