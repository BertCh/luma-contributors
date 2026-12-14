# Flow-map and particle diagnostics

Import from `@luma-contributors/analysis/raster-analysis`.

Particles integrated through a time-varying vector field, with FTLE, raster ridge extraction,
connectivity and residence time. Planar inputs use the field's own distance units. Geographic
inputs are projected internally through published luma.gl projection programs. Tests include
NumPy-generated ridge and geographic-flow fixtures; OceanParcels was not run.

## Choose a flow diagnostic

- [Advect persistent particles](./operations-analysis.md#gpuparticleadvection) for frame-by-frame trajectories and trails.
- [Trace pathlines, streaklines or ribbons](#gpuflowpathlines) through a stack of velocity rasters.
- [Build 3D ribbon frames](#gpuflowribbonframes) along supplied or previously integrated trajectories.
- [Sample velocity and its position derivatives](#gpudifferentiablefieldsampling) at planar query points.
- [Fit a bounded advection lag](#gpuflowparameterinverse) from observed velocities.
- [Integrate a two-slice flow map](#gpulagrangianflowmap) for fixed-duration endpoints and residence times.
- [Measure vorticity deviation along trajectories](#gpulagrangianvortexboundaries) and find candidate vortex centres.
- [Measure first exit and cumulative exposure](#gpuresidencetime) for releases inside a raster mask.
- [Map a backward particle footprint](#gpuparticlefootprint) from one or more receptor cells.
- [Compute FTLE](#gpufinitetimelyapunovexponent) from a regular seed lattice; extract [scalar ridges](#gpuscalarfieldridges).
- [Trace candidate hyperbolic material lines](#gpuvariationalhyperboliclcs) from a planar flow map.
- [Compute FSLE](../gpu-spatial-analysis/finite-size-lyapunov.md#gpufinitesizelyapunovexponent) at a prescribed separation scale for planar seeds.
- [Find instantaneous rotation and critical points](#gpuvectorfieldtopology) in two velocity bands.
- [Find principal directions and anisotropy](#gputensorfieldeigen) in tensors or two gradient bands.
- [Count region connectivity](#connectivity-matrix) using start/end region classes.
- [Inspect flow recordings](./expansion-lenses.md#flow-diagnostics-recordings) and their operation contracts.

## `GPUFlowPathlines`

Supply velocity snapshots on one planar area-pixel grid. Pack each `float32` buffer band in
snapshot order, then in raster row order within a snapshot. Values are planar world units per
temporal tick after optional scale and offset. Each band may have its own validity and no-data
value. The affine controls sampling, including signed, rotated and sheared axes. The grid and
seed CRS identifiers must agree when both are declared. For a relative-origin spatial frame,
upload seed positions as world coordinates minus `frame.origin` and add the origin back in
float64 when displaying the results. Supply the affine in the native CRS.

Declare a `float32-relative` temporal context with an irregular axis and give the actual
snapshot timestamps, including for equally spaced data. Write the result of
`getGPUFlowPathlinesParameterValues` into a caller-owned `float32` parameter view with
`4 + snapshotCount` rows, then use `graph.add(contributor)`. The grid, mode, counts and port
layouts are fixed at construction. You can update velocity, seed and timing buffer contents
before each submission.

Each trace uses forward midpoint Runge–Kutta with bilinear spatial sampling and linear temporal
interpolation. The full spatial stencil must be valid at each sampled time. An exact snapshot
time uses only that snapshot. Steps are shortened at snapshot boundaries and at `endTime`.
Integration uses the raster origin and a snapshot-interval clock internally. Published float32
positions or sample times can coincide after rounding. A coarse step can skip an exit or a
no-data gap between sampled positions.

- **Pathline** stores one seed followed by each accepted step, using `maximumIterations + 1`
  slots per seed. Each shortened advance consumes one iteration.
- **Streakline** stores `releaseCount` slots per seed, ordered by release time from `startTime`
  through `releaseEndTime`, inclusive. Every valid result is at the common observation
  `endTime`. Invalid slots break the polyline. Supply `lastAcceptedState` as a `float32x4`
  view holding `(x, y, lastAcceptedTime, releaseTime)` per release, including releases that
  stopped early. These four words are NaN if timing or seed validation failed before release.
  The entire schedule is rejected if the release span is nonpositive or nonfinite in float32,
  or if adjacent releases coalesce after packing.
- **Ribbon** takes a matching `ribbonSeeds` row per seed. It stores both edge positions in
  each `float32x4` row, using `maximumIterations + 1` slots per pair, and advances both edges
  together. `ribbonGeometry` contains the width and the signed change in across-ribbon bearing
  in radians since the previous vertex. Positive twist turns counterclockwise in the XY plane.
  The initial twist is zero at positive width. Twist is undefined across a collapsed section.

`times` contains `(sampleTime, releaseTime)` for each vertex. Invalid slots have zero
`validity` and NaN positions and times. `traceDiagnostics` contains
`(termination code, iterationCount, iterationLimitReached, converged)` as four uint32 words.
Paths and ribbons supply one diagnostic row per seed and retain the accepted prefix after an
exit, missing data or an exhausted budget. Streaklines supply one diagnostic row per release.
`GPUFlowPathlinesTermination` names the termination codes. `status.approximation` is one when
a valid timing plan uses fixed-step integration and zero when the plan is rejected.

The contributor supports 2–64 snapshots, 0–2,048 accepted advances per trace and 2–2,048
releases per streakline. Storage limits cap the velocity stack at 16,777,216 cells and the
history at 8,388,608 vertex slots. Each raster axis is limited to 65,535 cells and the affine
must have a nonsingular float32 inverse. Device binding limits also apply.

For CPU-resident normalized seeds on a shared forward clock, luma.gl's
`@luma.gl/graph/experimental-simulation` entry offers `ScientificFlowTracer` and
`FlowTrajectoryHistory`. The tracer owns field upload, execution and counter readback.
`GPUFlowPathlines` takes graph views for velocity snapshots and retains independent releases.

{/* lens:GPUFlowPathlines */}

{/* parameters: GPUFlowPathlines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFlowPathlines` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUFlowPathlines`.

- Packer: `getGPUFlowPathlinesParameterValues(settings)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUFlowPathlinesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `snapshotTimes` | `readonly number[]` | Timestamp of each velocity snapshot, in velocity stack order. Strictly increasing. |
| `startTime` | `number` | Initial path/ribbon release time, or first streakline release time. |
| `endTime` | `number` | Common end of the observation. Must be within the snapshot times. |
| `timeStep` | `number` | Positive maximum RK2 step. Steps are shortened at snapshot times and at endTime. |
| `releaseEndTime` (optional) | `number` | Last streakline release time, inclusive. Defaults to endTime. Streaklines require a positive finite float32 release span. |

{/* /parameters */}

## `GPUFlowRibbonFrames`

Add `new GPUFlowRibbonFrames({positions, mask, samplesPerTrajectory, parameters, output})`
to the graph to build rotation-minimizing frames and paired 3D edges along fixed-slot trajectories.
Use packed `float32x3` positions, `float32x2` with Z set to zero by the operator, or `float32x4`
with W ignored. Supply up to **3,728,270** total slots. Three XYZ vectors per frame bring the
largest storage binding to the core 128 MiB limit. `positions.length` must be a positive multiple
of `samplesPerTrajectory`. The optional packed `uint32` mask has the same order and number of
rows as `positions`. Nonzero rows select samples.

With the default `'trajectory-major'` layout, trajectory `i`, sample `j` has source row
`i * samplesPerTrajectory + j`. With `'sample-major'`, it has source row
`j * trajectoryCount + i`. Supply chronological snapshots with no ring wrap inside the view.
For Cartesian data, use one linear unit on all three axes and declare `coordinateSpace: 'planar'`
and `metric: 'native'` if supplying a `spatialContext`. Geographic CRSs such as EPSG:4979 and
split float64 coordinates are rejected.

Place the framer after `GPUFlowPathlines` in the same graph. Use its pathline `output.positions`
and `output.validity` as `positions` and `mask`, and set `samplesPerTrajectory` to its
`slotsPerSeed`. Consult `traceDiagnostics` to decide whether an accepted prefix is sufficient
after an exit or iteration-limit termination. To frame streaklines, use the release order and
per-release validity. To frame planar paired ribbons, supply a centerline derived from their
XY/XY rows. If using snapshots retained by `FlowTrajectoryHistory`, pack the samples in
chronological order. XYZ/age records can be used as XYZW, and XY/age/generation records must be
repacked as XY or XYZ.

Pack four float32 words with `getGPUFlowRibbonFramesParameterValues` and write them to a
caller-owned `GPUParameterBuffer` for replay. `ribbonWidth` is the full edge separation in native
units. It ranges from 2⁻¹²⁵ to the largest finite float32 after packing. `initialNormal` must be zero
or have at least one packed component with magnitude at least 2⁻¹²⁶. The hint is projected into
the first tangent plane of each run. A zero or nearly parallel hint selects the least-aligned
Cartesian axis. The axis comparison uses chord components before normalization, recoverable
float32 subtraction residuals, and X, Y, Z order for remaining ties.

The tangent uses the outgoing chord to the next distinct position and the incoming chord at
the end of a run. Consecutive equal positions share a frame. Mask gaps and nonfinite positions
split runs, and a stationary run has no frame. The shortest rotation transports the width
direction, followed by reorthogonalization to a right-handed frame. For turns with negative
cosine and sine near the 2⁻²⁰ reversal cutoff, the kernel refines the turn using exact planar
determinants on power-of-two scaled corner coordinates where the determinant kernel supports
their range. Outside that range it uses the float32 tangent estimate. At a cusp the algorithm
holds the width direction through the reversal and then applies a small tangent correction.
Use finer input sampling to resolve coarse corners. Closed-loop seam correction,
self-intersection checks, and adaptive stream-surface seed insertion are outside the contract.

For `vertexCount = positions.length`, allocate these caller-owned graph views in
trajectory-major order, regardless of input layout.

| Destination | Format and size | Contents |
| --- | --- | --- |
| `output.frames` | `3 * vertexCount` rows of `float32x3` | Unit tangent, normal and binormal for each sample. |
| `output.ribbonEdges` | `2 * vertexCount` rows of `float32x3` | Center minus and plus half the width along the normal. |
| `output.validity` | `vertexCount` rows of `uint32` | One for valid samples. Zero marks a gap and all its float words are NaN. |
| `output.status.uncertainCount` | One `uint32` row | Near-antipodal transitions handled by the cusp policy with valid parameters. |
| `output.status.unresolvedCount` | One `uint32` row | Selected slots without a valid frame and edge pair. Masked slots are excluded. |
| `output.status.approximation` | One `uint32` row | One if `uncertainCount` is nonzero. |

Invalid parameters, including a raw subnormal-only hint, make selected samples unresolved.
Nonfinite coordinates, directionless runs, overflowed edges, coincident rounded edges, and any
nonzero edge displacement component below 2⁻¹²⁶ also make selected samples unresolved. An
axis-aligned normal can still produce valid edges at the minimum width. Use logically disjoint
writable ranges. The two count views can share one imported buffer at disjoint aligned ranges
because their reductions run in separate dispatches. `approximation` uses storage distinct
from `uncertainCount` because its publication reads that count. The framer publishes every
output on each submission. Use the source integrator's diagnostics for termination and timing.

The discrete transport follows the shortest-arc approach described in Hanson and Ma's
curve-framing report, with the tangent and cusp conventions given above.
[Parallel Transport Approach to Curve Framing, TR425](https://hdl.handle.net/2022/34260)

{/* lens:GPUFlowRibbonFrames */}

{/* parameters: GPUFlowRibbonFrames generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFlowRibbonFrames` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUFlowRibbonFrames`.

- Packer: `getGPUFlowRibbonFramesParameterValues(settings)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUFlowRibbonFramesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `ribbonWidth` | `number` | Full edge-to-edge width in the trajectory's native linear units. |
| `initialNormal` (optional) | `readonly [number, number, number]` | Direction projected into the first tangent plane. Use zero to select the default, or supply a hint with at least one component normal in float32. |

{/* /parameters */}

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


## `GPUParticleFootprint`

Release particles from raster cell centers and trace them backward through a deterministic
planar flow. Supply `release: {kind: 'cells', receptorCells}` with a row-major `uint32` cell index
per particle. Repeat an index to give that receptor more weight. With
`release: {kind: 'mask', mask, particleCount}`, select receptor cells with nonzero `uint32` flags.
Particles are assigned cyclically over the selected cells in row-major order. An empty mask
releases zero particles.

Each `velocitySlices` entry pairs `horizontal` and `vertical` float32 buffer bands on the same
grid. Each band can supply calibration, nodata and validity. Velocity components use planar
CRS units per temporal tick. Supply the existing row order and affine, including signed or
rotated axes. The inverse linear transform converts world velocities to pixel velocities.

A single slice is steady. For multiple slices, list them oldest first on a numeric regular axis
with a bigint epoch at the oldest slice and `float32-relative` time encoding. The kernel uses
cell-center bilinear sampling and linear interpolation between adjacent slices. At an encoded
slice timestamp it samples that slice alone. Beyond the slice span it holds the nearest endpoint
constant. The continuous reverse is exact for deterministic advection and evaluates negated
velocity at decreasing original times. The midpoint (RK2) path is a numerical approximation
and models deterministic advection without diffusion or decay. The published luma.gl
`ScientificFlowTracer` and `SphericalFlowTracer` are forward-only (LM-09).

| Output | Meaning |
| --- | --- |
| `dwellTime` | Total particle-time in ticks, including transit cells along each resolved step chord. |
| `visitDensity` | Supported release and landing instants per cell divided by actual releases. Revisits count again. |
| `sensitivity` | Dwell time divided by actual releases. For a conservative tracer this weights source mixing-ratio rates. |
| `firstArrivalTime` (optional) | Earliest elapsed time at a supported release or entry along a resolved chord. Untouched cells hold NaN. |
| `status.particleCount` | Actual in-range releases, including releases on missing velocity. |
| `status.escapedCount` | Particles whose chord heads outside the raster without first meeting unsupported velocity. |
| `status.invalidCount` | Out-of-range seed indices and particles stopped by unsupported velocity or nonfinite arithmetic. |
| `status.stepCount` | Greatest number of steps attempted by any particle. |
| `status.unresolvedCount` | Particles stopped at the chord traversal bound. This can include an escape whose credited prefix ends before the boundary. |
| `status.complete` | One when at least one particle was released and every particle reached the horizon or exited normally without invalid or unresolved trajectories. |
| `status.approximation` | One for the midpoint and piecewise-linear path approximation. |

Each raster output has one `float32` row per grid cell in the input order. Each status view
has one `uint32` row. Output ranges must be disjoint. Outputs bound together by one publisher
also need disjoint aligned storage ranges. Each step deposits time along a straight chord,
rounded at crossings to 1/65536 of a step and accumulated with fixed-point integer atomics. A midpoint predictor
that leaves the grid uses the start velocity for the clipped path. An unsupported in-grid midpoint
prevents the corrected chord from forming. A formed chord contributes its supported prefix up
to an invalid spatial or temporal interval, the boundary or the traversal bound. Landing exactly
on the exclusive upper raster face credits dwell through that face and counts as an escape.
An interior landing that would round onto the face keeps its signed distance for the next step.

Pass all views to `graph.add(new GPUParticleFootprint(props))`. Pack a positive `timeStep` in
[2^-125, 2^95] after float32 rounding, the relative `releaseTime`, the authoritative affine,
and the current slice spacing. Use the grid affine and the declared regular-axis step
on initial upload. On replay, keep dimensions, spatial and temporal interpretation, band metadata,
and slice order fixed. Updates can change the affine, spacing, timings, velocity values, validity
and the contents of the release views. Rebuild for changes to release mode, capacity,
`maximumSteps`, optional-output presence, or view layouts. A parameter buffer with an unusable
duration, slice span or inverse affine clears previous results and produces zero releases.
With no releases, dwell time, visit density and sensitivity contain zeros.

Use 1 to 64 slices and at most 1,048,576 cells on either grid axis. The number of cells times
the slice count may be at most 16,777,216. The grid may have at most 11,184,810 cells, or
8,388,608 with first arrival. The device's binding limits also apply. Request at most
33,554,432 releases and 0 to 8,192 steps. The requested particle count times
`(maximumSteps + 1)` must fit uint32. Each step can resolve at most 256 positive-length
cell intervals.

### Composed backward paths

Supply `output.composition` to opt in. Use `getGPUParticleFootprintCompositionParameterValues`
to write the seven direct parameters followed by `maximumError` into an eight-row `float32`
parameter view. The packed budget can be zero or a positive normal float32 up to
1,048,576 pixels. The budget, velocity slices and release contents can change on replay.

Each step builds a short map of backward midpoint displacements at the raster cell centers.
The query interpolates each displacement bilinearly and accumulates the pixel-map Jacobian
by the chain rule. At a center line, the derivative uses the tile on the increasing-coordinate
side. From the outermost centers to the raster faces, displacement is constant along the
clamped axis.

The contributor compares the composed path with direct RK2 at the endpoints of each full
numerical chord. Each chord is linear over the same interval, so the larger endpoint
discrepancy covers the interval in the pixel max norm. The estimate retains the peak across
steps and includes a float32 roundoff allowance. Acceptance also charges terminal float32
encoding error and requires the published position to index the endpoint cell. This budget
applies only to numerical path positions. Continuous-flow error, Jacobian entries, first
arrival times and intermediate raster-bin assignments have no separate bound.

Supply one packed row per requested release, in explicit release order or cyclic mask order,
for each view in `output.composition` except the scalar status destination.

| Output | Format | Contents |
| --- | --- | --- |
| `positions` | `float32x2` | Terminal continuous pixel column and row. Both values are NaN when composition is invalid. |
| `jacobian` | `float32x4` | Derivative of terminal pixels with respect to seed pixels in column-major order. All four values are NaN when composition is invalid. |
| `errorEstimate` | `float32` | Peak estimated discrepancy over the comparisons attempted, including the first over-budget comparison and terminal encoding error when evaluated. NaN if no comparison was made. A valid zero-step path has error zero. |
| `validity` | `uint32` | One when the full composed path was accepted and credited. Zero otherwise. |
| `status.uncertainCount` | One `uint32` row | Number of direct fallbacks that reached the horizon or resolved a raster exit. |

With a usable seed and budget, a zero-step path returns the seed and identity Jacobian.
Empty masks and invalid base parameters produce no valid composition rows. A malformed
budget, unavailable map support, raster exit, unusable chord, nonfinite Jacobian or failed
position check routes an eligible query to direct integration from its seed before any trial
chord is deposited. A resolved fallback contributes direct raster values and counts toward
footprint completeness. Invalid or traversal-limited paths clear `output.status.complete`
and retain their loss counts. If crediting a validated composed chord fails, the query also
clears completeness and reports an unresolved path. With categorical origin attribution
also enabled, attribution uses the accepted composed endpoint cell or the direct fallback's
endpoint or resolved exit.

Composition requires `width * height * maximumSteps + 4 * particleCount` scratch rows of
`float32x2` in one storage binding, up to 16,777,216 rows and subject to the device's binding
limit. The same 8,192-step and 256-cell-interval limits apply.

### Backward origin attribution

Supply `originAttribution: {regionLabels, regionCount}` together with
`output.originAttribution`. Use a named, packed `uint32` buffer band with one label per
velocity-grid cell, unit scale and zero offset. Labels in `[0, regionCount)` are eligible.
A label of `0xffffffff`, a value outside that range, a declared `uint32` `noDataValue`, or a
zero in the optional packed `uint32` validity view marks a missing label.

The release label comes from the seed cell. The origin label comes from the cell containing
the accepted backward horizon endpoint, with cells half-open toward increasing row and column.
A usable zero-step release samples the seed for both labels. With composition enabled,
accepted paths use the composed endpoint and resolved direct fallbacks use the direct outcome.
Each release with two usable labels increments
`transitionCounts[releaseRegion * regionCount + originRegion]` by one. Repeated releases
each contribute. Allocate exactly `regionCount * regionCount` packed `uint32` rows.

If supplied, `originRegionId` takes one packed `uint32` row per requested particle, in explicit
release order or cyclic mask assignment order. Missing origins, exits and unused slots hold
`0xffffffff`. A usable origin label is published even when its release label is missing.

Allocate one packed `uint32` row for each `output.originAttribution.status` destination.
Use separate backing buffers for the footprint's `output.status.complete` and the destinations
for `transitionCounts` and attribution status. The attribution publisher reads the footprint
word while writing those destinations. Use one graph import per backing buffer when any of
its active views are writable.

| Word | Meaning |
| --- | --- |
| `unknownCount` | In-grid releases without a resolved raster exit whose trace stops before an accepted horizon endpoint or whose release or origin label is missing. |
| `outOfDomainCount` | In-grid releases whose chord reaches a resolved raster exit, including releases with a missing label. |
| `complete` | One when footprint `status.complete` is one and `unknownCount` is zero. Resolved exits count as valid outcomes. |

The matrix sum plus `unknownCount` and `outOfDomainCount` equals footprint
`status.particleCount`. Out-of-range seed indices contribute only to the footprint's invalid
count. A traversal-limited chord headed outside the grid can contribute to both the legacy
escape count and attribution's unknown count. An empty mask or invalid base footprint parameters
produces a zeroed matrix, zero counts and `complete = 0`. A malformed composition error budget
with valid base parameters sends eligible queries to direct RK2. Accepted fallback endpoints
contribute to attribution and can yield `complete = 1`.

Use 1 to 5,792 regions (`GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT`), subject to the
device's storage binding limit and the footprint limits above. Attribution adds four command
nodes for classification, histogram clear and accumulation, and publication. It uses one
scratch `uint32` per requested particle and `regionCount * regionCount + 2` histogram words
in one storage binding. Counts are exact `uint32` values within the release cap and describe
the endpoints of numerical planar backtraces at the selected horizon.

Label and validity contents can change between submissions. Rebuild when the region count,
band metadata, view layouts or optional ports change.

{/* lens:GPUParticleFootprint */}

{/* parameters: GPUParticleFootprint generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUParticleFootprint` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUParticleFootprint`.

- Packer: `getGPUParticleFootprintCompositionParameterValues(settings)`, writes `GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH` `float32` values.
- Packer: `getGPUParticleFootprintParameterValues(settings)`, writes `GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH` (7) `float32` values.

Parameter-buffer settings packed by `getGPUParticleFootprintCompositionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Positive duration of one backward step in the declared temporal unit. |
| `releaseTime` (optional) | `number` | Release time in ticks relative to the oldest slice; defaults to zero. |
| `affine` | `readonly [number, number, number, number, number, number]` | Authoritative affine for this encoding. Supply the declared grid affine on initial upload. |
| `sliceSpacing` | `number` | Fixed interval between consecutive velocity slices in ticks. |
| `maximumError` | `number` | Maximum trajectory discrepancy from direct RK2, measured in the raster pixel max norm. |

Parameter-buffer settings packed by `getGPUParticleFootprintParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Positive duration of one backward step in the declared temporal unit. |
| `releaseTime` (optional) | `number` | Release time in ticks relative to the oldest slice; defaults to zero. |
| `affine` | `readonly [number, number, number, number, number, number]` | Authoritative affine for this encoding. Supply the declared grid affine on initial upload. |
| `sliceSpacing` | `number` | Fixed interval between consecutive velocity slices in ticks. |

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


## `GPUVariationalHyperbolicLCS`

Supply the planar `positions` and optional `validity` from a regular-seed
[`GPULagrangianFlowMap`](#gpulagrangianflowmap). The `grid` describes the initial seed grid.
Its affine sets the sample centers and row direction. Caller `seeds` can be off-grid in that
same planar frame. A forward map gives repelling candidates at its start time. A backward map
gives forward-attracting candidates at the backward start time.

Central differences give the endpoint-map Jacobian `J` and the right Cauchy–Green tensor
`C = transpose(J) * J`. Each `eigenvalues` row is `[lambda1, lambda2]` in ascending order.
Each `eigenvectors` row contains the smaller-stretch direction `xi1` and then `xi2` as two
packed planar vectors. Missing or nonfinite stencil samples give NaN diagnostics. Degenerate
axes give NaN eigenvectors and preserve finite eigenvalues. The eigensystem has a one-cell halo.

The condition mask requires `0 < lambda1 < lambda2`, `lambda2 > 1`, the configured relative
eigenvalue gap, a near-zero derivative of `lambda2` along `xi2`, and normal curvature
strictly below `-minimumNormalCurvature`. The grid affine transforms the gradient and Hessian,
including mixed derivatives, to the planar metric. `output.validity` distinguishes an evaluable
condition from a missing stencil. The condition stencil has a two-cell halo.
[Farazmand and Haller (2012)](https://www.georgehaller.com/reprints/compvariLCS.pdf)

The tracer follows `xi1` in both directions with midpoint RK2 and joins the branches at
the seed. The seed, every midpoint and every endpoint must pass the interpolated condition.
Contributing axes must agree within 45 degrees modulo sign relative to the first contributing
axis. This ends traces where the samples cannot resolve an axis exchange. Samples within
float32 roundoff of the stencil boundary can snap to it. Displacements accumulate relative
to the seed. A seed with no accepted step produces no line. The sampled curves are candidates.
Use the optional `ranking` route to select distinct representatives among completed traces.

Use `getGPUVariationalHyperbolicLCSParameterValues(settings, grid)` with a
`GPUParameterBuffer`. The operation uses a planar linear metric and uniform cell-size mode.
For large world coordinates, set `localOrigin` and supply both endpoint and seed positions in
that origin-relative frame. Returned vertices use that frame. Repack the affine on replay
while preserving shape and pixel interpretation. After float32 packing, the determinant
must agree with the axis products within eight float32 unit roundoffs times the larger
absolute product, and its magnitude must exceed that bound. The step length is positive
and projects to at most half a cell on either axis. The default budget is 64 accepted
steps per seed and direction.

| Output | Contract |
|---|---|
| `eigenvalues`, `eigenvectors` | One `float32x2` and one `float32x4` per grid cell. |
| `conditionMask`, `validity` | One `uint32` each per grid cell. A one means the test passed or was evaluable, respectively. |
| `lines.positions` | Packed planar vertices through `status.vertexCount`. Its length sets vertex capacity. |
| `lines.offsets`, `lines.sourceFeatureRows` | Line ranges and original seed rows in seed order. Offsets have one more row than the line capacity. |
| `status` | One-row `uint32` views for retained and required counts, tracing outcomes and settings validity. |

`status.count` and `status.vertexCount` delimit a seed-ordered prefix of whole polyline
records. Their required counterparts count candidates after the tracing budget and before
capacity truncation. `status.overflow` reports capacity loss. `status.iterationCount` is
the largest accepted step count for any single direction, and one lookahead distinguishes
natural termination from `status.iterationLimitReached`. `status.converged` means all
branches stopped naturally with usable settings. `status.approximation` marks the sampled
finite-difference and tracing approximation. `status.validity` describes the packed settings.

Optional `status.unresolvedCount` counts seeds with a branch that could not advance
numerically, including when a step rounds to the previous vertex. Optional `status.complete`
requires usable settings, natural termination of all traces and sufficient output capacity.
An empty seed set still produces the grid diagnostics. Empty line or vertex storage still
produces required counts and an initial zero offset.

Grids support 5–65,535 cells per axis and at most 4,194,304 cells total. Limits are
1,048,576 seeds, 1,048,576 lines, 8,388,608 output vertices and 0–256 steps per direction.
Trace scratch is limited to 16,777,216 words, and device binding limits apply. At extreme
stretch ratios, a scaled Jacobian component or determinant below the normal float32 range
(`2^-126`) can flush to zero even if both final eigenvalues fit. The resulting zero smaller
eigenvalue is visible in the diagnostics and makes that stencil ineligible.

Use `graph.add(new GPUVariationalHyperbolicLCS(props))` with `GPUCommandGraph` views.

### Optional curve ranking

Set `ranking` when constructing `GPUVariationalHyperbolicLCS`. Pack
`getGPUVariationalLCSRankingParameterValues({distanceTolerance})` into the one-row `float32`
view `ranking.parameters`. The inclusive tolerance is in the local planar units of the trace,
defaults to zero and can change between submissions. The named
`GPUVariationalHyperbolicLCSOperation` accepts the same input and output ports as graph value
names under `ranking`, with `ranking.lineCapacity` and `ranking.vertexCapacity` for output
declarations.

The score is the minimum bilinearly interpolated largest Cauchy–Green eigenvalue (`lambda2`)
over the stored vertices of a completed trace. It measures the weakest sampled squared normal
stretch. Scores sort in descending order, with ascending seed row for equal float32 scores.
Selection visits candidates in this order and suppresses a candidate that matches any earlier
representative. Both orientations are checked. At zero tolerance the ordered geometric corners
must match exactly, skipping vertices certified to lie between their neighbors on the same
straight section. At positive tolerance the comparison also checks the maximum Euclidean
separation at equal normalized cumulative arc lengths. The sweep checks breakpoints of both
piecewise linear curves. Each retained representative keeps its original vertices and direction.
Partial overlaps and chains of nearby curves can leave multiple representatives.

Positive-tolerance decisions can vary near the threshold because the comparison uses float32
significands. If adding an edge fails to advance cumulative length, the nearby comparison leaves
both curves distinct unless exact corner matching succeeds. Corner certification keeps vertices
with subnormal coordinates or when the exact orientation predicate cannot certify collinearity
because the product exponents span more than 200 binary orders. Device flush-to-zero behavior
can affect subnormal coordinates and distances.

Supply separate caller-owned `ranking.output` views. `positions` (`float32x2`) sets vertex
capacity. `sourceFeatureRows` (`uint32`) sets line capacity and gives the original seed row for
each representative. `scores` (`float32`) has one row per line slot. `offsets` (`uint32`) has one
more row than `sourceFeatureRows`. Ranking uses trace scratch before the seed-ordered output's
capacity truncation. The reference-tier route supports at most 128 seeds, 128 ranked lines and
65,664 ranked vertices, with up to 256 RK2 steps per seed and direction. The pair table uses at
most 64 KiB. Pair comparisons are quadratic in seed count and linear in the stored vertices per
pair. The greedy pass checks the table against earlier representatives. Device binding limits
also apply.

Supply all ten one-row `uint32` views in `ranking.output.status`. `count` and `vertexCount` bound
the usable prefix of whole curves. `requiredCount` and `requiredVertexCount` cover all selected
representatives of scoreable completed traces before ranked output capacity. `overflow` reports
ranked capacity loss. `validity` covers both packed parameter views, and `approximation` is one
with valid settings because the traces and scores are sampled. `iterationLimitReached` reports
any RK2 budget stop. `unresolvedCount` counts seeds with a numerical branch stop or an unavailable
score for a completed line, once per seed. These traces cannot suppress representatives.
`complete` requires valid settings, no budget or numerical stops or unavailable scores, and room
for every representative. Valid settings with an empty seed list give a complete empty ranking.
Invalid packed settings clear all ten status words and write `offsets[0] = 0`. Destinations beyond
the published result prefixes retain their previous contents.

{/* lens:GPUVariationalHyperbolicLCS */}

### `GPUVariationalHyperbolicLCSOperation`

For a `GPUGraph`, pass the names of the input and output graph values to
`GPUVariationalHyperbolicLCSOperation` from the same entry point. Supply `lineCapacity`
and `vertexCapacity` so the adapter can declare the packed line views. The adapter lowers
to the same command producer.

{/* parameters: GPUVariationalHyperbolicLCS generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVariationalHyperbolicLCS` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVariationalHyperbolicLCS`.

- Packer: `getGPUVariationalHyperbolicLCSParameterValues(settings, grid)`, writes `GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH` (12) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
- Packer: `getGPUVariationalLCSRankingParameterValues(settings?)`, writes `GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH` (1) `float32` values.
  - Input port: `ranking.parameters`.

Parameter-buffer settings packed by `getGPUVariationalHyperbolicLCSParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stepLength` | `number` | RK2 arc length. The displacement along each pixel axis must be at most half a cell. |
| `relativeEigenvalueGap` (optional) | `number` | Require (lambda2 - lambda1) > relativeEigenvalueGap * lambda2. Defaults to 1e-5. |
| `normalGradientTolerance` (optional) | `number` | Absolute tolerance on the normal derivative of lambda2, in inverse length. |
| `minimumNormalCurvature` (optional) | `number` | Require strictly more negative normal curvature than this magnitude, in inverse length squared. |
| `localOrigin` (optional) | `readonly [number, number]` | Subtracted from the grid origin before float32 packing. Seeds and returned lines use this frame. |

Parameter-buffer settings packed by `getGPUVariationalLCSRankingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `distanceTolerance` (optional) | `number` | Inclusive maximum separation at equal normalized arc length in planar trace units. Defaults to zero, which requires certified equality of the ordered geometric corners. |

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
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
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

## `GPUDifferentiableFieldSampling`

Add the contributor with `graph.add(producer)`. Supply packed, row-major `float32x2` velocity
pairs, an optional `uint32` cell validity grid, and packed `float32x2` query positions in
the same planar frame. Each field axis accepts 1 to 65,535 cells. The total field is limited
to 16,777,216 cells and each dispatch accepts 1 to 1,048,576 queries, subject to device binding
limits. Use planar native units such as Lambert equal-area metres.

Pack the outer-corner origin and signed cell sizes with
`getGPUDifferentiableFieldSamplingParameterValues`. Each cell size has magnitude at least
`1e-12` in float32. For a local origin, subtract the same binary64 origin from query
positions before narrowing them to float32. A negative cell height places row zero at the
top while the velocity still points along the declared planar axes.

The forward velocity uses the existing streamlines and LIC cell-centre bilinear sampling
order. The grid is half open in index order and extends the outermost centre constantly
to the edge on each axis. The `float32x4` Jacobian rows hold
`(du/dx, dv/dx, du/dy, dv/dy)`. At an interior centre knot the derivative uses the
increasing-index patch, including on a reversed axis. At the final centre, in a clamped
edge strip, or on a one-cell axis, that axis's derivative is zero.

Every footprint cell, including a zero-weight corner, must have finite components within
±2^126 and nonzero `fieldValidity` when that view is supplied. The cap leaves room to
subtract opposite-sign corners. Missing or out-of-bounds samples and nonfinite Jacobians
write NaN in both vector outputs and zero to the corresponding `output.validity` row.
The views and field dimensions are fixed at construction. Their contents can change between
submissions.

{/* lens:GPUDifferentiableFieldSampling */}

{/* parameters: GPUDifferentiableFieldSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDifferentiableFieldSampling` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDifferentiableFieldSampling`.

- Packer: `getGPUDifferentiableFieldSamplingParameterValues(settings)`, writes `GPU_DIFFERENTIABLE_FIELD_SAMPLING_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUDifferentiableFieldSamplingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `fieldPlacement` | `FlowRasterPlacement` | Outer-corner origin and signed cell sizes in planar units. |
| `localOrigin` (optional) | `readonly [number, number]` | Subtract this origin on the host from the placement and query positions before upload. |

{/* /parameters */}

## `GPUFlowParameterInverse`

Fit one scalar advection lag `p` to supplied velocities by sampling at
`position + p * direction`. Each direction is planar displacement per unit lag, for example
metres per second when the lag is in seconds. This is a one-step displacement model. Bind
the same planar field and optional cell validity as for the sampler. Supply 1 to 16,384
base positions with matching `float32x2` directions and observations and an optional
`uint32` observation mask. Zero in the mask excludes a row.

`getGPUFlowParameterInverseParameterValues` appends five words to the four placement words.
They are the initial, minimum and maximum lag, the absolute vector RMSE tolerance, and the
minimum mean squared sensitivity for local rank one. Lags must be within ±1,000,000.
The float32 bounds must be strictly ordered and contain the initial lag. The RMSE tolerance
ranges from zero to 1e12. The sensitivity floor ranges from float32(1e-24) to float32(2e24).
Set `maximumIterations` at construction to 0 through 128 trial attempts, default 32. Zero
evaluates the initial lag only. Each submission reads the current inputs and starts at the
initial lag.

Direction, observed velocity and predicted velocity components must be finite with magnitude
at most 1e12. Every nonzero residual vector must have a component of magnitude at least 2^-50
to keep a nonzero half mean squared vector error in the normal float32 range. Every unmasked
row must be usable at the initial lag. A trial that loses a retained row is rejected. An
all-masked submission or invalid parameter words produce no fit.

The loss is half the mean squared vector error. The lag derivative is the product of the
position Jacobian with the row direction. At knots each feasible lag side uses the patches
entered on that side, and derivatives are expressed in increasing lag units. A side is usable
when every retained row has finite lag derivatives within ±1e12 on that side.
`output.gradient` is the mean residual–lag-derivative dot product and `output.sensitivity`
is the mean squared lag derivative. Both describe the ranked descent side selected for a
trial, or the most sensitive available side when there is no ranked descent. Both are zero
when neither side is usable.

Projected scalar Gauss–Newton confines each trial to the supplied interval. A full projected
step retains the exact endpoint. Acceptance requires a strict reduction calculated from
componentwise squared-residual changes against the latest accepted predictions. Rejected
trials halve the step and repeat the accepted objective in the history. Rounded history words
can also tie across an accepted improvement.

`output.fittedParameter`, `output.gradient`, `output.residual` (vector RMSE), and
`output.sensitivity` are scalar `float32` views. `output.lossHistory` has
`maximumIterations + 1` words, including the initial objective. Unused words are NaN.
`output.validity` and each named status view contain one `uint32` word.

- `iterationCount` counts attempted trials, including rejections.
- `converged` indicates the RMSE tolerance was met or all bound-feasible sides certified
  stationarity with local rank one. An unavailable derivative side precludes the stationarity check.
- `iterationLimitReached` flags budget exhaustion on a valid unconverged fit. A valid fit can
  also stop earlier without convergence when no ranked descent direction is usable.
- `invalidCount` counts unusable unmasked rows at the initial lag. Invalid parameter words
  return zero because evaluation never started.
- `unresolvedCount` is zero for local rank one and one for rank zero or a missing fit.
  Global uniqueness remains outside this diagnostic.

A missing fit sets validity to zero and the final float scalars to NaN. Each submission resets
the accepted state, dispatch gates, history and diagnostics.

{/* lens:GPUFlowParameterInverse */}

{/* parameters: GPUFlowParameterInverse generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFlowParameterInverse` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUFlowParameterInverse`.

- Packer: `getGPUFlowParameterInverseParameterValues(settings)`, writes `GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPUFlowParameterInverseParameterValues`:

| Field | Type | Description |
|---|---|---|
| `fieldPlacement` | `FlowRasterPlacement` | Outer-corner origin and signed cell sizes in planar units. |
| `localOrigin` (optional) | `readonly [number, number]` | Subtract this origin on the host from the placement and query positions before upload. |
| `initialParameter` | `number` | Initial scalar advection lag, inside the closed interval. |
| `minimumParameter` | `number` | Inclusive lower lag bound. |
| `maximumParameter` | `number` | Inclusive upper lag bound, strictly greater than the lower bound in float32. |
| `lossTolerance` (optional) | `number` | Absolute vector RMSE tolerance. Defaults to 1e-5. |
| `minimumSensitivity` (optional) | `number` | Minimum mean squared lag sensitivity for local rank one. Defaults to 1e-12. |

{/* /parameters */}
