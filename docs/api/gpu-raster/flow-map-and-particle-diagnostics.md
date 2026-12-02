# Flow-map and particle diagnostics

Import from `@luma-contributors/analysis/raster-analysis`.

Particles integrated through a time-varying vector field, with FTLE, raster ridge extraction,
connectivity and residence time. Planar inputs use the field's own distance units. Geographic
inputs are projected internally through published luma.gl projection programs. Tests include
NumPy-generated ridge and geographic-flow fixtures; OceanParcels was not run.

## Choose a flow diagnostic

- [Advect persistent particles](./operations-analysis.md#gpuparticleadvection) for frame-by-frame trajectories and trails.
- [Integrate a two-slice flow map](#gpulagrangianflowmap) for fixed-duration endpoints and residence times.
- [Measure vorticity deviation along trajectories](#gpulagrangianvortexboundaries) and find candidate vortex centres.
- [Measure first exit and cumulative exposure](#gpuresidencetime) for releases inside a raster mask.
- [Compute FTLE](#gpufinitetimelyapunovexponent) from a regular seed lattice; extract [scalar ridges](#gpuscalarfieldridges).
- [Compute FSLE](../gpu-spatial-analysis/finite-size-lyapunov.md#gpufinitesizelyapunovexponent) at a prescribed separation scale for planar seeds.
- [Find instantaneous rotation and critical points](#gpuvectorfieldtopology) in two velocity bands.
- [Find principal directions and anisotropy](#gputensorfieldeigen) in tensors or two gradient bands.
- [Count region connectivity](#connectivity-matrix) using start/end region classes.
- [Inspect flow recordings](./expansion-lenses.md#flow-diagnostics-recordings) and their operation contracts.

## `GPULagrangianFlowMap`

Takes one second-order Runge-Kutta (midpoint) step `p' = p + h v(p + h/2 v(p, t), t + h/2)`,
`stepCount` times, for every seed. The field has two slices, `velocitiesStart` valid at
`sliceStartTime` and `velocitiesEnd` at `sliceEndTime`; the velocity at time `t` is their linear
blend with weight `(t - sliceStartTime) / (sliceEndTime - sliceStartTime)` clamped to `[0, 1]`, so
the field is held constant outside the interval. To integrate a longer record, swap the slices and
slice times between encodings. A negative `timeStep` integrates backward. Spatial sampling is the
bilinear sampler of `GPUParticleAdvection`.

There is no respawn, no randomness and no atomic; a run is bitwise reproducible.

Every RK2 landing, including the last step, must have velocity support at the end time.
A landing inside the rectangle on a missing velocity cell is lost immediately: both position
components become NaN and `output.validity` is 0. A supported landing retains its coordinates
and validity 1. This rule also applies with signed cell sizes and backward time steps.

Set `spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}` for geographic
fields. Seeds, `fieldPlacement` and final `output.positions` are longitude/latitude **degrees**.
The two velocity components are **Web Mercator projected metres per time unit**. The contributor
projects each seed into EPSG:3857, integrates there, and inversely projects each RK2 sampling
position before sampling the degree grid. Ground east/north velocities must be transformed to
that projected frame by the caller. There is no implicit geodesic motion, longitude wrapping or
pole clamping: projection-rejected positions are lost. Continuous longitudes must stay inside
[-180, 180] and latitudes inside the Web Mercator square-world domain (about ±85.05113°).
Absolute projected float32 positions lose metre-scale detail at continental offsets; this mode
is unsuitable for sub-metre movement there.

`spatialContext`, field dimensions, step count and optional outputs are compile-time. Input values
and the parameter view are per-frame. `output.validity` optionally writes one flag per seed,
including zero for projection rejection. Lost particles also retain the existing NaN positions.

`fieldPlacement.cellSize` is signed. With a positive `cellHeight` the field
slices place row 0 at the smallest y; a north-up field (row 0 at the top) is uploaded as is with
`originY` at its top edge and a negative `cellHeight`. `v` is always the velocity toward larger y.
The parameter packer rejects a zero or non-finite float32 cell size. The constructor validates
view layouts and dimensions, but no raster affine is inferred: supply the placement explicitly. The seed grid that `GPUFiniteTimeLyapunovExponent` reads needs
no reordering: output row `r` belongs to seed row `r`, and the exponent is the same whether seed
rows advance toward larger or smaller y.

| Prop | Meaning |
| --- | --- |
| `seeds` | `float32x2` start positions |
| `velocitiesStart`, `velocitiesEnd` | Packed `(u, v)` rows, `fieldWidth * fieldHeight`, row 0 at `originY` (the smallest y with a positive `cellHeight`) |
| `parameters` | Per-frame, `getGPULagrangianFlowMapParameterValues`: field extent, start time, signed time step, slice times |
| `stepCount` | Compile-time, 1 to 8192: the bounded per-thread loop |
| `regions` | Optional `uint32` region of each field cell, `GPU_LAGRANGIAN_NO_REGION` outside every region |
| `spatialContext` | Planar by default, or longitude-latitude with metric `none` |
| `output.validity` | Optional explicit flag: 1 for a valid final position, otherwise 0 |
| `output.positions` | Final positions. NaN for a particle that left the field or reached a NaN cell |
| `output.regionClasses` | Start regions then end regions, period-major (needs `regions`) |
| `output.residenceTimes` | Time in the start region before its first exit (needs `regions`) |

Residence time is `|timeStep|` times the number of steps that began inside the start region, so its
resolution is one step. A particle that never leaves reports `stepCount * |timeStep|` (censored); a
particle that leaves the field counts as having exited; a seed outside every region reports 0.

### Preserve local displacement and slice times

Use signed `fieldPlacement.cellSize` for the field. Here time is seconds and
planar distance is meters; positive x velocity means east even with a negative row cell size.
The packer subtracts the origins in binary64 before float32 conversion. Seeds must be uploaded
in that same local frame before narrowing, and outputs remain local.

```ts
import {getGPULagrangianFlowMapParameterValues} from '@luma-contributors/analysis/raster-analysis';

const localOrigin: readonly [number, number] = [10_000_000, 0];
const sliceStartTime = 1_700_000_000;
const sliceEndTime = sliceStartTime + 10;
const parameters = getGPULagrangianFlowMapParameterValues({
  fieldPlacement: {origin: [10_000_000, 100], cellSize: [100, -100]},
  localOrigin, timeOrigin: sliceStartTime,
  startTime: sliceStartTime, timeStep: 10, sliceStartTime, sliceEndTime
});
// Convert world seeds in binary64, THEN create the float32 upload.
const seedWorld: readonly [number, number] = [10_000_050, 50];
const seedLocal = Float32Array.of(seedWorld[0] - localOrigin[0], seedWorld[1] - localOrigin[1]);
// After GPU readback, reconstruct in binary64; retain local values for further GPU integration.
export function reconstructWorldPosition(position: Float32Array): readonly [number, number] {
  return [position[0] + localOrigin[0], position[1] + localOrigin[1]];
}
```

With a one-cell field, velocities `[0,0]` then `[2,0]`, and one 10-second midpoint step,
the local endpoint is `[60,50]`, validity 1, and reconstructed world position `[10000060,50]`.
For a constant 0.25 m/s field, four one-second steps retain a total 1 m displacement even at
world x=10,000,000. Keep `GPUParticleAdvection` persistent positions and trails local across
encodings too; its packer accepts `localOrigin` and `fieldPlacement` and rebases world
`spawnBounds`. `GPUStreamlines` likewise accepts those packer settings and publishes local points; its separate
`gridPlacement` defines the seed lattice and clipping rectangle in the same world frame.
For LIC, use signed cell sizes in `fieldPlacement` and pass the output grid to the packer. Its affine places the LIC pixels.

`timeOrigin: sliceStartTime` rebases `startTime`, `sliceStartTime` and `sliceEndTime` together;
`timeStep` and residence durations are unchanged. Distinct slices that collapse to the same
float32 instant are rejected with guidance to set `timeOrigin`. Intentionally equal source
slice times retain the constant-field convention. Local origins are for planar integration;
do not combine them
with the internal longitude-latitude projection route.

{/* parameters: GPULagrangianFlowMap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPULagrangianFlowMap` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPULagrangianFlowMap`.

- Packer: `getGPULagrangianFlowMapParameterValues(settings)`, writes `GPU_LAGRANGIAN_FLOW_MAP_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPULagrangianFlowMapParameterValues`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Planar origin subtracted before float32 packing. Upload seeds as world minus this origin before narrowing; positions are local too. Add it in binary64 on readback. Do not use with longitude-latitude projection mode. Defaults to [0, 0]. |
| `fieldPlacement` | `FlowRasterPlacement` | Field raster placement with an outer-corner `origin` and `cellSize`, the placement of `GPUParticleAdvection`: cell `(i, j)` is centred at `origin + (i + 0.5, j + 0.5) * cellSize`. Cell sizes are signed: a positive cellHeight puts row 0 at the smallest y; a negative one (north-up, origin at the top edge) puts row 0 at the largest y. A cell size that is zero or not finite in float32 throws. |
| `timeOrigin` (optional) | `number` | Absolute time origin subtracted from startTime, sliceStartTime and sliceEndTime in binary64. Durations (timeStep and residenceTimes) are unchanged. For epoch timestamps, use timeOrigin: sliceStartTime. Distinct slices that still alias in float32 throw. Defaults to 0. |
| `startTime` | `number` | Time at which the particles are released, in the time unit of the field velocities. |
| `timeStep` | `number` | Signed time step. A negative step integrates backward in time, which is what backward FTLE and backward connectivity need. The integration time is `stepCount * \|timeStep\|`. |
| `sliceStartTime` | `number` | Time at which the field `velocitiesStart` is valid. |
| `sliceEndTime` | `number` | Time at which the field `velocitiesEnd` is valid. |

{/* /parameters */}

## `GPULagrangianVortexBoundaries`

Integrate Lagrangian-averaged vorticity deviation (LAVD) over a forward time window,
using one trajectory per raster cell. The contributor also writes instantaneous
vorticity deviation (IVD) at the requested start. The method follows
[Haller, Hadjighasem, Farazmand and Huhn (2016)](https://doi.org/10.1017/jfm.2016.151).

Supply a shared Cartesian affine raster and two to 256 regularly spaced velocity
snapshots in increasing time order. Each snapshot has collocated, buffer-backed
`float32` bands `u` and `v` in world x and y units per tick, with optional validity and
calibration. Use `cellSizeMode: 'uniform'` and a `GPUTemporalContext` with
`encoding: 'float32-relative'`, a regular positive numeric step, and the epoch at
snapshot zero. The grid supports area or point pixels and a signed or sheared affine
with a nonsingular float32 inverse. Each axis needs 2 to 65,535 samples and
`grid.width * grid.height * slices.length` is limited to 8,388,608.

The GPU computes signed curl at cell centres using finite differences in the affine
world basis. A GPU reduction finds the signed mean for each slice over usable cells.
Scientific use requires coverage of the intended fluid domain. Midpoint Runge–Kutta
advection samples velocity and curl bilinearly in space and interpolates between
snapshots in time. LAVD integrates the absolute difference from the interpolated
mean. Refine `timeStep` to resolve changes in sign within a quadrature interval.

Pack the 23-word `float32` parameter view with
`getGPULagrangianVortexBoundariesParameterValues(settings, grid, temporalContext, slices.length)`.
The requested window must lie inside the snapshots. Each snapshot boundary splits
the window into spans with equal-sized steps within each span. Each interval uses one
`maximumIterations` unit. That construction budget accepts 0 to 8,192. Upload new
packed words between submissions to change the affine, start, duration, step or
centre threshold. A zero duration evaluates IVD and writes zero LAVD for usable seeds.
The GPU checks the packed inverse affine and integration schedule on every submission. A
singular or nonfinite inverse or an invalid schedule yields NaN means and deviations, zero
validity masks, and zero integration status.

Provide separate caller-owned buffers on the same graph for each writable view.

| View | Shape and meaning |
| --- | --- |
| `output.lavd`, `output.ivd` | One `float32` per cell in raster order. Unusable values are NaN. A lost trajectory can still have usable IVD. |
| `output.validity`, `output.ivdValidity` | One independent `uint32` mask per cell. One means the corresponding value is usable. |
| `output.meanVorticity` | One signed `float32` mean per snapshot. An empty slice gives NaN. |
| `output.status.iterationCount` | Maximum number of successful intervals across seeds, including work before a later loss. |
| `output.status.converged` | One if at least one usable seed reaches the requested end. |
| `output.status.iterationLimitReached` | One if at least one usable seed publishes only the integrated prefix at budget exhaustion. |
| `output.status.approximation` | One for a usable inverse affine and numerical schedule. |

Each status view has one `uint32` row. Optional `output.centres.ids` holds row-major
`uint32` seed indices with capacity between zero and the grid cell count. The GPU
selects strict interior maxima above the threshold after a completed window. The
centre and all eight neighbours must have usable LAVD, and plateaus are excluded.
The three scalar `uint32` views in `output.centres.status` report the live prefix
`count`, the full `requiredCount` and `overflow`. Closed convex contour extraction
requires a separate analysis.

Add the contributor with `graph.add(producer)`. The caller owns submission and readback.

{/* lens:GPULagrangianVortexBoundaries */}

{/* parameters: GPULagrangianVortexBoundaries generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPULagrangianVortexBoundaries` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPULagrangianVortexBoundaries`.

- Packer: `getGPULagrangianVortexBoundariesParameterValues(settings, grid, temporalContext, sliceCount)`, writes `GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `temporalContext` (`GPUTemporalContext`)
  - `sliceCount` (`number`)

Parameter-buffer settings packed by `getGPULagrangianVortexBoundariesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `startTime` | `number` | Start offset in temporal ticks from the first snapshot, which is at the context epoch. |
| `duration` | `number` | Forward integration duration in temporal ticks. Zero evaluates IVD only and writes zero LAVD. |
| `timeStep` | `number` | Positive nominal integration step in temporal ticks. Steps are equal within each snapshot span. |
| `minimumLagrangianDeviation` (optional) | `number` | Centres must be strictly above this nonnegative threshold. Defaults to zero. |

{/* /parameters */}

## `GPUResidenceTime`

One particle starts at the center of each valid, nonzero cell of `mask`.
`output.residenceTime` measures elapsed time to first exit. `output.exposureTime` counts
all time inside the mask, including after re-entry. A negative `timeStep` integrates
backward to estimate time since entry and can identify the first source region reached.

Supply a planar area-pixel `grid` and packed `float32x2` velocity samples in world
coordinate units per tick of the `float32-relative` `temporalContext`. The raster
affine determines cell placement and row order for inputs and outputs, including with
signed, rotated or sheared axes. Use `velocitiesStart` alone for a steady field.
With `velocitiesEnd`, velocities interpolate linearly between `sliceTimes` and hold
the nearest endpoint velocity outside the interval. The grid metadata and any supplied
spatial frame must describe planar linear coordinates. The parameter packer subtracts
`startTime` from both slice timestamps in binary64 before encoding the offsets.

Initialize a caller-owned `GPUParameterBuffer` with the packed settings and pass
its `importToGraph(graph)` view as `parameters`. Add the contributor with
`graph.add(new GPUResidenceTime(props))`. The timing record and raster contents can
change between submissions. Changes to the grid, view layouts, optional ports or
`maximumIterations` require a new contributor.

The solver takes fixed nominal fourth-order Runge–Kutta advances. A slice timestamp or
`timeHorizon` can shorten an advance, and each shortened advance counts toward
`maximumIterations` (0–2,048 per particle). Bilinear sampling requires a valid full
stencil in every temporally contributing slice, including corners with zero weight.
Stage samples extend the nearest edge velocity. An unusable exterior RK4 stage triggers a
bounded search for a shorter trial that crosses the field edge. Only the accepted trial
consumes an iteration. Observation ends at the first positive-duration visit outside the
velocity raster. The fifth float32 parameter holds the nominal advance count, derived before
packing and capped at 2,049. The final nominal endpoint uses the packed horizon.

Boundary timing follows a cubic approximation built from the four RK4 stages. Each
advance traverses up to 128 positive-duration cell visits. Boundary localization uses
up to 24 bisections with a target bracket width of `2^-21` of an advance. Isolated
boundary and corner contacts have zero duration. A path that follows a grid line
uses the half-open cell on the positive side. The grid may have up to 65,535 cells
per axis and 1,073,741,823 total cells. Device storage and allocation limits apply,
including 16 bytes of trajectory scratch per cell.

Both `mask` and optional `sourceRegions` are packed `uint32` bands with identity
calibration and optional `validity` and `noDataValue`. Valid zero mask cells are outside
the region. For backward attribution, provide both `sourceRegions` and
`output.originRegionId`. The first valid source label reached, including at release,
is retained. Labels can be zero and use `GPU_RESIDENCE_TIME_NO_REGION` (`0xffffffff`)
for missing values.

| Output | Format | Meaning |
| --- | --- | --- |
| `residenceTime` | `float32` | Elapsed time to first exit, or the measured inside duration if no exit was found. |
| `exposureTime` | `float32` | Total time inside the mask over the measured prefix, including later visits. |
| `validity` | `uint32` | One for a usable result. Unseeded cells, unknown mask cells, invalid velocity stencils and numerical failures have zero, NaN times and a missing origin. |
| `censored` | `uint32` | One when observation ends inside without a detected exit or unresolved crossing. At the horizon both times then equal the horizon. |
| `status.iterationCount` | `uint32` | Number of computed RK4 advances, including slice splits and a final partially traversed advance. |
| `status.iterationLimitReached` | `uint32` | One if the RK4 budget ends a valid observation before the horizon or field exit. |
| `traversalLimitReached` | `uint32` | One if the visit cap or unresolved boundary ordering stops traversal. The measured prefix and any detected exit remain usable. |
| `originRegionId` (optional) | `uint32` | First backward source label or `0xffffffff`. Forward runs write the sentinel. |
| `status.approximation` (optional) | `uint32` | Single row set to one for numerical RK4 path measurements. |

Each output raster has `grid.width * grid.height` rows. Larger views are allowed and
only their result prefix is rewritten. When traversal stops before resolving a first
exit, `residenceTime` is a lower bound and `censored` is zero.

{/* parameters: GPUResidenceTime generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUResidenceTime` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUResidenceTime`.

- Packer: `getGPUResidenceTimeParameterValues(settings)`, writes `GPU_RESIDENCE_TIME_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUResidenceTimeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Largest step duration, in the temporal context's units. Negative integrates backward. |
| `timeHorizon` | `number` | Nonnegative duration to observe. The last step may be shortened to reach it. |
| `startTime` (optional) | `number` | Release instant in temporal context units, default 0. |
| `sliceTimes` (optional) | `readonly [number, number]` | Increasing slice times. When omitted, the stored offsets are [0, 1] relative to release. |

{/* /parameters */}

## `GPUFiniteTimeLyapunovExponent`

`FTLE = ln(sqrt(lambdaMax(J^T J))) / |T|`, where `J` is the gradient of the final positions with
respect to the seeds on a regular seed grid. Central differences are used in the interior and
one-sided differences on the border; `lambdaMax` is the closed-form larger eigenvalue of the 2 by 2
matrix. The result is NaN where a particle in the stencil is lost. Integrate with a negative time
step for the backward exponent. When the largest gradient component magnitude is above 2³⁰ or
below 2⁻³⁰ and nonzero, the kernel scales the gradient before forming the tensor and restores the
scale in log space to avoid overflow or underflow. The parameter packer requires
`integrationTime` to be finite and nonzero after rounding to float32. A rejected setting leaves the
destination array untouched.

For geographic final positions, pass the same longitude-latitude spatial context. The stencil
projects them before differencing, so the original seeds must form a **regular grid in projected
metres**, with `seedSpacingX/Y` in those metres. A regular degree grid does not meet that
requirement. Optional input `validity` rejects the center and every stencil that uses it;
optional `output.validity` identifies finite FTLE results.

Grid dimensions, spatial context and port bindings are captured at construction. Position,
input validity and parameter view contents can be updated between frames.

Verified on a linear strain field `u = e x, v = -e y`, where the exponent is `e` everywhere, on a
one-directional stretch (forward `e`, backward 0), and on a strain rate that ramps linearly across
the two slices, where the exponent is the time mean of the rate (a frozen first slice gives 0).

{/* parameters: GPUFiniteTimeLyapunovExponent generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFiniteTimeLyapunovExponent` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUFiniteTimeLyapunovExponent`.

- Packer: `getGPUFiniteTimeLyapunovExponentParameterValues(settings)`, writes `GPU_FINITE_TIME_LYAPUNOV_EXPONENT_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUFiniteTimeLyapunovExponentParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seedSpacingX` | `number` | Distance between neighbouring seeds along x, in field units. |
| `seedSpacingY` | `number` | Distance between neighbouring seeds along y, in field units. |
| `integrationTime` | `number` | Integration time `T` of the flow map. The exponent is divided by `\|T\|`, so a backward flow map (negative time step) gives the backward FTLE, whose ridges are attracting structures. |

{/* /parameters */}

## `GPUScalarFieldRidges`

{/* lens:GPUScalarFieldRidges */}

::lens{scenario=gpu-raster.scalar-field-ridges rung=result caption="Quadratic field: the half-cell tie selects column 3; missing samples invalidate their stencils"}
::lens{scenario=gpu-raster.scalar-field-ridges rung=formula caption="Negative Hessian curvature and a normal Newton step inside the half-open pixel box"}
::lens{scenario=gpu-raster.scalar-field-ridges rung=datum datum=24 caption="Cell 24: column 3 owns the exact half-cell ridge tie"}
::lens{scenario=gpu-raster.scalar-field-ridges rung=kernel caption="The central difference stencil, smallest eigenpair and subcell ridge test"}
::lens{scenario=gpu-raster.scalar-field-ridges rung=graph caption="A fixed-size ridge mask with stencil validity and optional curvature strength"}

The synthetic lens uses `f = 20 - (column - 2.5)^2` on a 7 × 7 metre grid. Its normal curvature
is 2. The half-open pixel rule selects column 3 in interior rows 1 through 5. Missing cell 40
(column 5, row 5) invalidates every stencil touching it; border outputs are also zero.

Extracts a fixed-sized ridge mask from a scalar `GPURasterBand`, including Brownian-bridge
utilization densities, cumulative utilization volumes and FTLE. The grid must have orthogonal
pixel axes and at least 3 × 3 cells. Rotated uniform grids work; geographic and Web Mercator
ground-distance modes require axis-aligned grids. The parameter packer reads the grid affine,
so update the parameter view when the affine changes. Dimensions and `cellSizeMode` are
compile-time. Geographic grids require a longitude-latitude spatial context with metric `none`
and `cellSizeMode: 'geographic'`; otherwise the context is planar.

A central 3 × 3 difference stencil gives the gradient and Hessian in the orthogonal pixel basis.
The smallest Hessian eigenvalue defines downward curvature and its eigenvector the ridge normal.
Spacing quotients combine mantissas and integer exponents without forming a spacing product,
so a representable curvature survives even when the squared cell spacing would overflow.
The shared 2 × 2 eigenpair helper retains the smaller diagonal in its original units and subtracts
a rationalized Jacobi correction; only its bounded direction calculation is scaled. This avoids
half-trace cancellation and preserves a small normal negative eigenvalue beside a much larger
positive diagonal. Subnormal inputs and results may still be flushed to zero by the GPU.
A cell is selected when curvature is strictly positive and meets `minimumCurvature`, its calibrated
value meets `minimumValue`, and the normal Newton displacement falls inside its pixel box
[-0.5, 0.5) along both axes. Exact half-cell ties go to the larger column/row; equal Hessian
eigenvalues choose the column normal. This is a local raster approximation of the
[height-ridge criterion of Peikert and Sadlo (2008)](https://cgl.ethz.ch/Downloads/Publications/Papers/2008/Pei08/Pei08.pdf),
with no curve tracing, smoothing, or claim that every detected ridge is a material LCS.

`output.ridges` and `output.validity` are required `uint32` views, one row per cell.
`output.strength` optionally holds `max(0, -smallestEigenvalue)` at every valid stencil.
Borders and stencils touching missing or nonfinite samples write zero to every output.
Band calibration, no-data and validity are honoured. Flat plateaus and valleys have no ridges.
Geographic and Web Mercator modes use the existing row-local WGS84 ground scale; their Hessian
is a local tangent approximation. Outputs preserve the source cell index and never truncate,
so no compact-output capacity or overflow status is needed. There is no CPU operation twin for
these raster contributors.

Grid geometry, band metadata, spatial context and port bindings are captured at construction.
Update the contents of the band and parameter views between frames.

{/* parameters: GPUScalarFieldRidges generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUScalarFieldRidges` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUScalarFieldRidges`.

- Packer: `getGPUScalarFieldRidgesParameterValues(settings, grid)`, writes `GPU_SCALAR_FIELD_RIDGES_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): Grid affine; update these parameters when the affine changes.

Parameter-buffer settings packed by `getGPUScalarFieldRidgesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumValue` (optional) | `number` | Lowest accepted calibrated field value. Defaults to 0. |
| `minimumCurvature` (optional) | `number` | Lowest accepted downward curvature, in field units per squared distance. Defaults to 0; flat cells are always rejected. |

{/* /parameters */}

## `GPUVectorFieldTopology`

Supply collocated, packed float32 buffer bands `u` and `v` on the same `GPURasterMetadata`
grid. Optional band validity and calibration are honored. For `cellSizeMode: 'uniform'`,
the affine can rotate, shear or reverse axes, and velocity components follow the world x/y
basis. For `geographic` and `web-mercator`, use an axis-aligned affine and local east/north
components in metres per time unit. Geographic spacing requires
`spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}`. Both modes use
row-local WGS84 tangent scales to approximate ground distances. Diagnostics are instantaneous
and depend on the velocity frame.

Allocate `grid.width * grid.height` rows for each raster output. Derivatives use central
differences and one-sided differences at the outermost samples. Missing samples or nonfinite
results yield NaN metrics and zero `output.validity`. The diagnostic invariants use
exponent-aware products and sums to preserve representable results across widely different
gradient magnitudes.

| Output | Contents |
| --- | --- |
| `diagnostics` (`float32x4`) | Vorticity `dv/dx − du/dy`, divergence `tr(J)`, Okubo–Weiss `(du/dx − dv/dy)² + (du/dy + dv/dx)² − (dv/dx − du/dy)²`, and `Q = (‖rotation‖² − ‖strain‖²)/2`, in that lane order. The norms are Frobenius norms of the antisymmetric and symmetric parts of the velocity Jacobian `J`. |
| `swirlingStrength` (`float32`) | Magnitude of the imaginary part of a Jacobian eigenvalue, zero for real eigenvalues. |
| `validity` (`uint32`) | 1 for a usable diagnostic stencil. |

The Q criterion follows Hunt, Wray and Moin (1988). The strain–vorticity diagnostic follows
Okubo (1970) and Weiss (1991), and swirling strength follows Zhou et al. (1999).

Allocate equal-length `criticalPoints.ids` and `criticalPoints.classes` (`uint32`) and
`criticalPoints.positions` (`float32x2`) views. Capacity can be zero. An interpolation cell is
the quad between four neighboring sample centers, with ID `row * (grid.width - 1) + column`.
Each cell can have up to two isolated zeros, so an ID can repeat. The first eligible incident
cell in row-major order owns a shared edge or corner. A cell is eligible when all four corners
are valid and finite. The owner checks the Jacobian in every eligible incident cell before it
publishes a root. Shared-edge tests use identical endpoint order and exact orientation. Singular
or poorly conditioned Jacobians, non-isolated zero sets, discriminants in the float32 guard band,
and interior candidates within 2e-6 pixel units of an uncertified boundary leave cells unresolved.

The list is ordered by cell ID, local column and local row. Positions follow the affine and
pixel-center convention. The kernels store translated cell origins before adding each root's local
offset in a separate dispatch, preserving the float32 offset calculation near translated origins.
`GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS` assigns 1 to source, 2 to sink, 3 to saddle, 4 to centre,
5 to spiral source and 6 to spiral sink.

Supply five distinct one-row `uint32` status views. Give `unresolvedCount` its own physical
buffer because the publication dispatch reads it while writing the other status words.
`requiredCount` counts all classified roots before truncation. `count` is the prefix that fits,
and `overflow` is 1 if any classified root was dropped. `unresolvedCount` counts eligible
interpolation cells with numerical ambiguity or non-isolated zeros. `complete` certifies the
list over eligible cells when the packed settings are usable, every classified root fit and
no eligible cell was unresolved. Use only rows below `count`.

Each grid axis spans 2–65,535 samples. At most 8,388,608 interpolation cells and 16,777,216
critical-point output rows are supported. The device storage binding limit also applies to
each view, including the 16-byte diagnostic sample and the 16-byte candidate position scratch
per interpolation cell.

Use `graph.add(contributor)` with the caller-owned views. Write the per-frame settings with
`getGPUVectorFieldTopologyParameterValues({cellSizeMode, degeneracyTolerance}, grid)`. A
caller-owned `GPUParameterBuffer` can import the parameter view and update it between encodings.
Band contents, the affine and the tolerance can change on replay. Dimensions, pixel
interpretation, spacing mode, calibration, view layouts and list capacity are fixed by the
compiled graph. Scratch belongs to the graph.

{/* parameters: GPUVectorFieldTopology generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVectorFieldTopology` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVectorFieldTopology`.

- Packer: `getGPUVectorFieldTopologyParameterValues(settings, grid)`, writes `GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH` (10) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUVectorFieldTopologyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `degeneracyTolerance` (optional) | `number` | Dimensionless guard on the determinant and trace after normalizing the Jacobian by its largest absolute entry. Defaults to 1e-6. A determinant within the guard is unresolved. A complex pair with absolute trace within the guard is classified as a centre. |
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | Controls ground spacing. Use the same mode as the contributor, defaulting to uniform. |

{/* /parameters */}

## `GPUTensorFieldEigen`

Decompose a field of symmetric 2 × 2 or 3 × 3 tensors with `GPUTensorFieldEigen`
from `@luma-contributors/analysis/raster-analysis`. Use the signed spectrum for
strain diagnostics and the right-handed basis and semiaxes to draw ellipses or
ellipsoids. Express all tensor components in the same orthonormal basis.

Create the input and output views on the same `GPUCommandGraph` and call
`graph.add(contributor)`. Supply `dimension`, `tensorCount` and `tensors` for
the packed route. The upper triangle is row-major, `[xx, xy, yy]` in 2D or
`[xx, xy, xz, yy, yz, zz]` in 3D. An optional `mask` is one `uint32` per
tensor, with nonzero keeping the output row.

For a 2D structure tensor, supply `dimension: 2` and
`gradient: {grid, column, row, smoothingRadius}`. The bands are co-registered,
precomputed gradient components. Use the affine for raster row order and supply
gradient components in matching units and the desired basis. The contributor
honors band validity, no-data and calibration. It requires a valid center and
averages the outer products of valid gradient pairs in the clipped square
window. Band validity controls the samples in the window. The optional row
mask controls output rows. The radius is measured in cells, ranges from 0 to
4, and defaults to zero. Bands that require conversion must also fit the
device's raster conversion dispatch limits.

Let `count` be `tensorCount` or `grid.width * grid.height`, and `d` be
`dimension`. Each caller-owned output is rewritten on every replay.

| Output | Format and length | Contents |
| --- | --- | --- |
| `eigenvalues` | `float32`, `count * d` | Signed eigenvalues in descending algebraic order. |
| `eigenvectors` | `float32`, `count * d * d` | Contiguous unit columns of a right-handed basis in eigenvalue order. |
| `axes` | `float32`, `count * d` | Semiaxes `sqrt(abs(eigenvalue))` paired with the corresponding eigenvectors. |
| `anisotropy` | `float32x4`, `count` | Fractional anisotropy, followed by Westin linear, planar and spherical coefficients. |
| `superquadric` | `float32x4`, `count` | Shape tuple `(alpha, beta, betaPrime, poleAxis)` in the published eigenbasis. |
| `validity` | `uint32`, `count` | Bit 0 is validity, bit 1 is `converged`, bit 2 is `iterationLimitReached` and bits 8–11 hold `iterationCount`. |

The first one or two eigenvectors have a nonnegative dominant component, with
ties resolved in coordinate order. The last vector makes the rotation
right-handed. Repeated eigenvalues admit any orthonormal basis in their
eigenspace. With close eigenvalues, small input or rounding changes can cause
large changes in individual directions.

Fractional anisotropy is
`sqrt(d / (d - 1) * sum((lambda - mean)^2) / sum(lambda^2))` and can exceed
one for an indefinite tensor. The Westin coefficients are `(a - b) / T`,
`2 * (b - c) / T` and `3 * c / T` for sorted absolute eigenvalues
`a >= b >= c` and `T = a + b + c`. Pad the 2D spectrum with zero. All four
measures are zero for the all-zero tensor.

In 3D the superquadric uses Kindlmann's Eq. 7 at sharpness 1 for same-sign
spectra and Schultz and Kindlmann's Fig. 5(d) for mixed signs. The pole is
eigenvector column 0 or 2. Use the hybrid parameterization when `betaPrime`
differs from `beta`. [Kindlmann (2004)](https://doi.org/10.2312/VisSym/VisSym04/147-154),
[Schultz and Kindlmann (2010)](https://people.cs.uchicago.edu/~glk/pubs/pdf/Schultz-Superquad2-VIS-2010.pdf).

In 2D use `alpha` for both signed sine and cosine powers. With
`r = min(abs(lambda)) / max(abs(lambda))`, that power is `r` for same-sign
spectra and `2 + 2 * r` for mixed signs. The all-zero tensor returns
`(1, 1, 1, 0)`. Budget-limited rows report the shape of the provisional diagonal.

Pack the caller-owned one-row `float32` parameter view with
`getGPUTensorFieldEigenParameterValues({convergenceTolerance})`. A
`GPUParameterBuffer` can update it between submissions. The tolerance ranges
from 0 to 1e-3 and defaults to 1e-6. At zero tolerance the working matrix must be
diagonal to converge. At positive tolerance the solver compares scaled
off-diagonal and diagonal norms. In exact arithmetic the stopping bound is
`sqrt(2) * convergenceTolerance` times the diagonal norm for the full
off-diagonal Frobenius norm. Float32 rotations and eigenvalue restoration add
roundoff. The device may flush subnormal values.

`maximumIterations` ranges from 0 to 10 and defaults to 10. On budget exhaustion,
read the last diagonal and basis with `iterationLimitReached` set. Invalid
rows have zero validity and NaN numeric outputs. Invalid input includes
masked rows, nonfinite input or tolerance, out-of-range tolerance, and
unrepresentable results. Near the float32 range limit, coupled rows in the
screening check's rounding margin are also invalid. The tensor count may be
at most 477,218,581, subject to the device's per-binding limits.

{/* lens:GPUTensorFieldEigen */}

### `GPUTensorFieldEigenOperation`

For a `GPUGraph`, use `GPUTensorFieldEigenOperation` from the same entry point.
Supply `dimension`, `tensorCount`, the graph value names for the packed
`tensors` and `parameters`, and an optional `mask` value name. Set
`maximumIterations` at construction and name the six result values in `output`.
The adapter declares the output view shapes from the tensor count and
dimension. Use the command producer for gradient bands.

{/* parameters: GPUTensorFieldEigen generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTensorFieldEigen` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTensorFieldEigen`.

- Packer: `getGPUTensorFieldEigenParameterValues(options?)`, writes `GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUTensorFieldEigenParameterValues`:

| Field | Type | Description |
|---|---|---|
| `convergenceTolerance` (optional) | `number` | Relative residual tolerance in [0, 1e-3]. Zero requests a diagonal iterate. |

{/* /parameters */}

## Connectivity matrix

Compose `GPULagrangianFlowMap` (with `regions` and `output.regionClasses`) with the spatial
contributor imported below. Set `periodCount: 2` and `classCount` equal to the number of regions.
Basic counts and probabilities accept **1 to 65,535 classes**, subject to dense buffer/device
bounds: each counts/probabilities plane has `classCount * classCount` rows (four bytes per row).
Optional transition diagnostics retain the **64-class** limit; request them only within that
bound. A large declared class count is not a promise that its dense matrices fit the device.

```ts
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {GPUTransitionMatrix} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addFlowConnectivity(
  graph: GPUCommandGraph, regionClasses: GraphDataView<'uint32'>, classCount: number,
  counts: GraphDataView<'uint32'>, probabilities: GraphDataView<'float32'>,
  ignored: GraphDataView<'uint32'>
): void {
  graph.add(new GPUTransitionMatrix({
    classes: regionClasses, periodCount: 2, classCount,
    output: {counts, probabilities, ignored}
  }));
}
```

`regionClasses` is period-major (all start regions, then all end regions). `counts[from * K + to]`
is the connectivity matrix and `probabilities` is row-normalized. Particles ending outside every
region, including lost ones, are not counted; `output.ignored` counts these rejected transitions.
See the [transition-matrix contract](../gpu-spatial-analysis/operators-dynamics.md#gputransitionmatrix)
for diagnostic ports and device bounds.
