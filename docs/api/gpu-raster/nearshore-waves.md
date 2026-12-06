---
title: Phase-resolving nearshore waves
description: Advance a depth-integrated coastal wave nest and record surface, current, breaking and gauge measurements on the GPU.
---

# Phase-resolving nearshore waves

## `GPUNearshoreWaves`

Import the solver from `@luma-contributors/analysis/raster-analysis`. It advances one physical
step per graph encoding. The graph borrows the bed, forcing, parameter and output buffers. The
contributor owns its persistent state. Compile one graph per contributor, then destroy the
compiled graph before destroying the contributor.

### Model and resolution

The solver advances water depth `H = max(0, eta - relativeBed)` and depth-integrated
discharge in both grid directions. A finite-volume update uses MUSCL reconstruction, a
local Lax–Friedrichs (symmetric HLL) flux, and hydrostatic reconstruction with bed-pressure
corrections. For a stationary stencil, equal reconstructed water columns over
the common sill give exactly zero mass and momentum flux departures. The
gravity-wave signal still contributes to the Courant check. In smooth water a
four-cell reconstruction reduces dissipation at wave crests.
At wet/dry faces a donor draining limiter caps outgoing volume. Lakes at rest keep their
surface and zero discharge. Water below the 0.0001 m wet threshold remains in the conserved
state.

Thin films use the Kurganov–Petrova velocity
`u = sqrt(2) H q / sqrt(H⁴ + max(H⁴, ε⁴))`, with `ε = 0.10 × cellSize`
and a minimum of 0.0001 m. It agrees with `q/H` at and above `ε`. The
implicit dispersion solve uses cells whose still and instantaneous water depths
both exceed `ε` at the start of the step. The explicit dispersive source and
the breaking-viscosity exchange also check instantaneous stage depths.
Breaking intensity can still be reported in these cells. Reset converts each
supplied velocity to discharge with the physical water depth. Faces against
no-data or outside the grid contribute zero velocity. If reset discharge or the resulting wet
velocity is unrepresentable in float32, the solver zeros that cell's discharge and sets
instability. If subtracting the finite water level from finite, unmasked terrain overflows,
reset publishes that cell as no-data and sets instability.

Each RK stage applies semi-implicit Manning drag and limits the magnitude of
film discharge to `3 H sqrt(g H)`. Both effects taper between `ε` and
`2 ε` and leave depth unchanged. The default Manning coefficient is
0.02 s/m^(1/3). Setting `manning: 0` removes drag while retaining the
velocity regularization and film discharge bound.
[Kurganov and Petrova (2007)](https://doi.org/10.4310/CMS.2007.v5.n1.a6).

The momentum equations use the extended Madsen–Sørensen terms with `B = 1/15`, following
Tavakkol and Lynett. Centered differences supply the mixed derivatives and still-depth
gradients. Mixed surface and acceleration stencils require connected cardinal
paths across a corner. The acceleration solve uses the dispersive support at the
start of the step. SSP-RK3 advances depth and discharge. Each stage solves two
implicit inertia factors by coupling row and column solves with block-Jacobi sweeps.
The compiled depth-to-cell-size ratio sets the coupling budget for waves resolved by
24 cells per wavelength through `kh = 3`. The CPU uses Thomas elimination. WebGPU
uses parallel cyclic reduction and skips passes once the normalized coupling left in
a line is below float32 precision. The depth bound also caps still-water depth in the
dispersive terms. [Tavakkol and Lynett (2017)](https://doi.org/10.1016/j.cpc.2017.03.002).

With `z = kh`, the flat-bed squared phase speed divided by `g h` is
`(1 + z²/15) / (1 + 2 z²/5 + epsilon z⁴)`. The positive fourth-order inertia
correction leaves the leading Madsen–Sørensen coefficients intact. It sets
`epsilon = 0.00207878417` to target a phase speed 0.58% above Airy at `kh = 3`.
This meets the tested tolerances for both standard Madsen–Sørensen speed and
long-baseline Airy phase drift. At 24 cells per wavelength, axis and diagonal CPU tests are within 2%
of standard Madsen–Sørensen speed at `kh = 0.5, 1.5, 3`.
The weakly nonlinear momentum equations still underpredict the Stokes second
harmonic near `kh = 1`.

Breaking uses positive surface rise rate divided by `sqrt(g H)`. The default
onset threshold is 0.35 for cells up to 2 m and 0.28 for cells 4 m and coarser,
with linear interpolation in between. Set `breakingThreshold` to override it.
The 4 m value restores connected fronts on the experimental oblique-bar case.
An active front ages and lowers the threshold toward one quarter of its onset
value over `5 sqrt(H/g)`. Upstream donors are weighted by discharge direction.
Flows below a local Froude number of 0.01 do not transfer age. The closure
applies a bounded eddy viscosity to discharge through shared face fluxes.
`breakingViscosity`, `breakingCessationRatio` and `breakingDiffusionLimit` replace the default
1.2, 0.25 and 0.12. The onset is a slope of the wave front, and a scheme that holds a front on
three to four cells cannot show one steeper than the wave height over that width: a threshold
of 0.5 never triggers under a 1.5 m sea on 4 m cells.
The output intensity is evaluated at the accepted end of the step.
[Kennedy et al. (2000)](https://doi.org/10.1061/%28ASCE%290733-950X%282000%29126%3A1%2839%29).

### Inputs and stepping

| Port or option | Contract |
| --- | --- |
| `grid` | Axis-aligned square metre cells, columns east, 2–1024 cells per side. Rows may advance north or south. Use a ground cell size for a conformal projected grid. |
| `elevation` | Buffer-backed `GPURasterBand`, packed float32 metres positive up, identity calibration. Zero validity or nonfinite terrain marks a solid no-data cell. Change the bed or validity only on reset. |
| `maximumDepth` | Required upper bound on instantaneous depth in metres, including tide and crest headroom. At most 32 cell widths. Sets a step-size bound. Depth relative to cell size and the grid dimensions bound the number of line-reduction passes. |
| `parameters` | Packed float32 values from `getGPUNearshoreWavesParameterValues(settings, grid)`. Grid sizes and orientation must match the compiled grid. |
| `components` | Required with a wave maker. Packed float32x4 rows or four consecutive words per row in a packed float32 scalar view. The compiled row capacity defaults to 64 and is at most 1024. Rewrite the active prefix between submissions. |
| `waveMakerSide` | Optional `west`, `east`, `first-row` or `last-row`. Selects one boundary relaxation strip with incident forcing. |
| `lateralWaveMakerSide` | Optional open side adjacent to `waveMakerSide`. Its strip also relaxes toward the incident waves where the still depth is at least 0.9 of `waveMakerDepth`, and not at all below 0.6 of it. An oblique sea then enters through both of its up-wave sides instead of leaving a shadow behind the corner. The incident waves are a flat-bed solution, so the gate keeps them out of the shoaling end of the strip, which stays an absorbing sponge. |
| `solidSides` | Closed, reflective sides. Omit to allow sponges on all sides. |
| `maximumFroude` | Optional compiled bound, from 1 to 100, on the Froude number of every cell at the end of a stage. Momentum above it is removed. Unset leaves only the bound in thin films. Celeris bounds face velocities at 3. |
| `manningAtAllDepths` | Optional compiled flag. Applies the Manning drag at every depth, where the default applies it only in thin films. Wave-driven mean currents are held by this drag. Celeris applies a friction factor of 0.001 to 0.0025 everywhere, which a roughness of 0.02 gives in 2 to 10 m of water. |
| `breakingViscosity`, `breakingCessationRatio`, `breakingDiffusionLimit` | Optional compiled constants of the breaking closure: eddy viscosity as a multiple of depth times surface rise rate (default 1.2, at most 10), the mature threshold as a fraction of onset (default 0.25, inclusive float32 bounds 0.01 to 1) and the cap on viscosity times step over cell area (default 0.12, at most 0.25). Celeris uses 2, 0.3 and its explicit limit. |
| `spongeWidth` | Compiled width, in cells, at most half the shortest open-normal grid extent. Defaults to zero, which gives a reflecting boundary. A wave maker requires a positive width on an open side. |
| `initialState` | Optional packed float32x4 reset state, one row per cell. Words are eta, east-face velocity, increasing-row-face velocity and an unused word. The solver averages adjacent supplied face velocities into cell-centred discharge. With no input, reset starts at rest. |
| `useManningParameter` | Optional graph flag. When set, allocate `GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH` (12) words and supply `manning` on every frame, including reset-only writes. The coefficient occupies word 11. Existing 11-word graphs use the default coefficient. |

A reset-only encoding uses `reset: true` and omits `timeStep`. It resets wave state, the solver
clock, the gauge cursor and the sticky `unstable` flag. To start an independent statistics window,
use `resetStatistics: true` on one encoding. Then submit the same compiled graph N times with
`timeStep > 0` and `accumulateStatistics: true`. Encode those steps together when their parameters
and component buffer contents are identical. Submit them before rewriting buffers for the next
batch. Set `accumulateStatistics: false` to freeze the window while the solver and gauges continue.

Use `getNearshoreWavesTimeStep(cellSize, maximumDepth, maximumSpeed)` to choose a step with
a Courant factor of 0.4. Leave margin for the largest expected face speed. The GPU and CPU use the
same float32 ceiling derived from the zero-speed bound with a relative allowance of `2^-23`.
The GPU checks the compiled depth limit and the local Courant factor over reconstructed states on
all four faces before commit. A step that fails before
commit preserves the last accepted simulation state and stops subsequent steps until reset. A valid reset request reinitializes the state and clock, even if the resulting water depth exceeds the compiled limit and immediately sets the instability flag.
The wave maker uses elapsed seconds since reset. The tide shifts the reference surface
uniformly on a positive-duration step, preserving the previous wet cells’ relative eta where
the new bed allows it. Rising water also wets dry cells whose beds cross below still-water level.
A tide change can add or remove water. Mass conservation applies to
closed domains at a fixed water level.

The relaxation weight rises quadratically toward the outer boundary. The maker
relaxes depth and discharge toward the incident sum. Its target discharge is zero
where the target surface leaves the cell dry. Other open sides relax toward still
water. The outer face has zero normal flux. Intersecting strips add their weights.

#### When the graph must be recompiled

Changing cell size requires a new contributor and graph even at the same width
and height. Word 9 carries the float32 cell size and must match the compiled
WGSL constant. Cell size sets the spatial differences, wave-maker coordinates,
sponge rates, shallow-film depth and depth-to-cell-size line-solve budget.
Word 10 must match the compiled affine row sign multiplied by 1 for area registration or 2 for
point registration.

Recompile when changing grid dimensions, the row sign, `pixelInterpretation`, `maximumDepth`,
`maximumComponentCount`, maker side, solid sides, sponge width, the Manning
layout flag, or bound view identities, formats and capacities. This includes
adding or removing validity, initial state, breaking, statistics or gauges.
The kernel uses incident phase relative to the registered affine origin. For area registration
that origin is the first cell corner. For point registration it is the first sample. A nest with
the same size, spacing, row sign, and registration can reuse the graph by writing its bound
buffers and resetting. For a new origin, update each component phase to represent the incident
field at that registered origin.

#### Sponge width

Allow at least **1.5 wavelengths of the longest energetic component** at the
local still-water depth on each open side. For a single compiled width, round
`1.5 * wavelength / cellSize` up to a whole number of cells and size the nest
to accommodate the strips. The table shows the reflected-to-incident **amplitude**
ratio at normal incidence for 20 m depth and 4 m cells. Two weak packets independently
approached the west maker and east open strip. The maker's incident amplitude was
zero to isolate reflection of an incoming perturbation. Both sides use the same
linear damping profile. A companion run at 8 s and 1.5 wavelengths used an active
maker and subtracted a maker-only baseline. It reproduced the same reflection to
the precision shown. Widths in the experiment were rounded to the nearest cell.

| Period | Strip width | Cells | Open sponge | Maker strip |
| --- | --- | ---: | ---: | ---: |
| 8 s | 0.5 λ | 11 | 8.271% | 8.271% |
| 8 s | 1 λ | 22 | 0.909% | 0.909% |
| 8 s | 1.5 λ | 33 | 0.149% | 0.149% |
| 8 s | 2 λ | 44 | 0.073% | 0.073% |
| 12 s | 0.5 λ | 19 | 3.125% | 3.125% |
| 12 s | 1 λ | 38 | 0.249% | 0.249% |
| 12 s | 1.5 λ | 57 | 0.051% | 0.051% |
| 12 s | 2 λ | 76 | 0.022% | 0.022% |
| 16 s | 0.5 λ | 27 | 1.582% | 1.582% |
| 16 s | 1 λ | 53 | 0.110% | 0.110% |
| 16 s | 1.5 λ | 80 | 0.028% | 0.028% |
| 16 s | 2 λ | 106 | 0.017% | 0.017% |

Use maker components with `k * waveMakerDepth ≤ 3` and at least 24 cells per
wavelength when phase matters. Compute the maker wavenumber from Airy dispersion
at the specified `waveMakerDepth`. Beyond this range the maker can still evaluate
the requested Airy target, while interior phase accuracy is unqualified.
Reflection at oblique incidence, in overlapping strips, and for a steep nonlinear
sea remains unqualified.

The four component words are `[amplitude metres, period seconds, directionFromDegrees, phase radians]`.
A component contributes `a cos(omega t - k · (position - origin) + phase)`, where the origin
is the first sample for a point raster or the first outer corner for an area raster. The position
is the cell's sample location in grid metres. `omega = 2π / period`. `|k|` comes from Airy dispersion
at `waveMakerDepth`.
Directions are measured clockwise from grid north and describe where the waves come from.
Travel is 180° opposite. North is decreasing rows for a negative affine row step.

The packed settings contain eleven float32 words in this order.

| Word | Field |
| --- | --- |
| 0 | `waterLevel`, bed datum metres |
| 1 | `timeStep`, seconds, zero for a control-only encoding |
| 2 | `waveMakerDepth`, metres, at least 0.05 |
| 3 | `componentCount`, integer active prefix |
| 4 | `rampDuration`, seconds |
| 5 | `breakingThreshold`, dimensionless front onset threshold from 0.0001 to 1 |
| 6–8 | `reset`, `resetStatistics`, `accumulateStatistics`, one for true |
| 9 | Cell size in metres derived from the affine |
| 10 | Affine row step sign times 1 for area registration or 2 for point registration |

### Outputs

Raster cells use `index = row * width + column`. All outputs are caller-owned packed storage
views. Allocate distinct storage for writable and readable ports.

| Port | Format and meaning |
| --- | --- |
| `surfaceElevation` | float32 eta in metres relative to still water. Dry cells hold relative bed elevation. No-data cells hold NaN. |
| `wet` | uint32, one when water depth exceeds 0.0001 m. |
| `velocity` | float32x2 depth-averaged m/s in increasing column and row directions. Dry cells carry zero velocity. |
| `breaking` | Optional float32 intensity in [0, 1]. |
| `status.unstable` | One uint32. One marks a bad parameter, local CFL or depth violation, nonfinite calculation, or a missing initial reset. This includes unrepresentable wet velocity and overflow when subtracting the water level from finite, unmasked terrain. Sticky until a valid reset. |
| `statistics.significantHeight` | float32 `4 * sqrt(populationVariance(eta))`. |
| `statistics.maximumCrest` | float32 largest sampled eta in metres. Empty windows and no-data cells hold NaN. |
| `statistics.breakingShare` | float32 fraction of samples with positive breaking intensity. |
| `statistics.meanCurrent` | float32x2 time-weighted mean in the same axes as `velocity`. |

Each cell updates Welford moments relative to its first finite sample. Valid steps have
equal weight for variance and breaking share. The mean current uses step duration and
compensated sums. Wet and dry steps enter the window using their published values.
Missing samples leave that cell's statistics intact, including when a reset changes the
mask during a window. The window holds at most 16,777,216 accepted steps before it
freezes. Wave-only reset on first use publishes an empty window with zero height, share
and current and NaN crest.

The optional `gauges.cells` view holds 1–1024 uint32 row-major indices. Each committed step
writes one slot in `gauges.surfaceElevation` at `slot * gaugeCount + gauge` and one end-of-step
float32 timestamp in `gauges.time`. Out-of-range indices write NaN. `gauges.sampleCapacity` is
1–65,536 and the gauge-count × capacity product must fit the device's storage binding limit.
The one-row `gauges.cursor` uint32x2 holds `[nextWriteSlot, validSlotCount]`. After reset, the cursor marks the valid part of the caller-owned sample buffer.

### Minimal graph declaration

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUNearshoreWavesParameterValues,
  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,
  GPUNearshoreWaves,
  makeGPURasterMetadata,
  type GPUNearshoreWavesOutput
} from '@luma-contributors/analysis/raster-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';

declare const graph: GPUCommandGraph;
declare const elevation: GPURasterBand;
declare const output: GPUNearshoreWavesOutput;

const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 4});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'nearshore-settings',
  format: 'float32',
  length: GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,
  values: getGPUNearshoreWavesParameterValues({reset: true, resetStatistics: true}, grid)
});
const solver = new GPUNearshoreWaves({
  grid, elevation, parameters: settings.importToGraph(graph), output, maximumDepth: 18
});
graph.add(solver);
```

See the [operation walkthrough](../operation-forms-and-cpu-twins.md) for submission, readback
and cleanup. Retain the contributor so its resident buffers can be destroyed.

### Parent spectrum and CPU twin

`buildNearshoreWaveComponents(train)` combines the parent solver’s normalized period and
direction bin weights. It assumes `m0 = (significantHeight/4)²` and packs
`a = sqrt(2 * m0 * periodWeight * directionWeight * energyRatio)` in period-major order.
The weights already incorporate each frequency and angular bin width. An unspread train emits
one direction row per period when `spreadingExponent` is omitted, regardless of the requested
direction-bin count. Bins with the same packed period and equivalent packed bearing combine
their variance weights and keep the first bin's phase. Derive the active `componentCount` from
`components.length / 4`. Sample any parent
`energyRatio` at the nest edge before calling it. Use one seed per independently phased train
and keep the seed stable across updates. The packed list follows the same phase convention
as the wave maker.

`buildNearshoreWavesInitialState({grid, elevation, validity, components,
componentCount, waveMakerDepth, waterLevel})` produces the packed float32x4
reset rows for either solver. It samples the maker's Airy field at time zero
at cell centres for eta and at the east and increasing-row faces for velocity.
It uses the supplied maker depth throughout the grid. It has no shoaling
correction. The helper zeros velocities on boundary faces and on faces beside
masked, nonfinite-terrain or dry cells. The dry test uses the stored surface after
adding the incident wave. Give the reset and the subsequent frame the
same still water level, and start the maker with the same depth and active
components and `rampDuration: 0`. The reset field contains the incident wave.
The scattered field from the interior bathymetry develops during the run.

#### What differs from the GPU contributor

- `computeNearshoreWavesOnCPU` initializes on entry, accepts typed arrays and runs an ordered
  list of frames. Each frame can repeat a settings block for multiple steps.
- It follows the GPU stencil and records float32 state, with JavaScript arithmetic for
  intermediate values. Expect small float differences and wet-mask sensitivity near the
  wet threshold.
- The CPU function returns a boolean instability flag and its final elapsed time. Optional
  statistics and gauges use the same row-major and sample-major layouts as the GPU views.
- The GPU contributor uses `GPUCommandGraph` directly to retain state across encodings.

The Node qualification includes the 1:35 Ting–Kirby spilling case on a 2 m prototype
grid (25:1 Froude scale). The measured case uses a breaking threshold of 0.28 and compares
onset, crest-to-trough height and the sign of setup. [Ting and Kirby (1994), §3.1 and Table 1](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/0/7241/files/2018/03/CACR-94-20-zltfg2.pdf#page=16).

The CPU plane-beach swash case completes 300 regular-wave periods at 0.5 m
spacing. The frictionless solitary-wave test on a 1:20 slope gives 0.078 m
of run-up versus 0.095 m from the nonbreaking run-up law. Real-bathymetry
run-up and wet-edge currents remain to be checked with field data.
[Synolakis (1987), Eq. 3.7](https://doi.org/10.1017/S002211208700329X).

The solver is experimental for surf prediction. The bar regression checks that
breaking forms connected moving fronts. Quantitative peel trajectories and
breaking location remain unqualified on measured oblique bathymetry. Stokes
crest shape near `kh = 1` remains outside the tested operating envelope.

The Berkhoff laboratory fixture reproduces the elliptic shoal on the rotated slope. The
CPU benchmark compares peaks with approximate open-circle values in sections 3 and 5.
On 0.10 m cells the CPU peak on section 3 is within 20% of the plotted value. Section 5
increases from 0.79 times the incident height on 0.20 m cells to 1.512 in the archived
0.10 m run, below the 1.52 acceptance floor against a measured peak near 1.9.
At the plotted section 3 position `y = +0.233874 m`, the 0.20 m CPU run gives
`H/H₀ = 0.904` versus 2.207 measured. The WebGPU spec compares eight transects with the CPU
twin. The archived 0.0625 m GPU opt-in passed both peak checks with 2.215 and 1.595 for
sections 3 and 5. That pass predates the fixed-position checks, so instrument-location
agreement on that grid remains unverified. The diagonal WebGPU opt-in passed within 2%
of standard Madsen–Sørensen phase speed at `kh = 3`.
[Berkhoff, Booij and Radder (1982)](https://doi.org/10.1016/0378-3839%2882%2990022-9).
[Wei and Kirby, CACR-94-02, Fig. 23](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/0/7241/files/2018/03/CACR-94-02-ucbfb7.pdf#page=42).

{/* parameters: GPUNearshoreWaves generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUNearshoreWaves` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUNearshoreWaves`.

- Packer: `getGPUNearshoreWavesParameterValues(settings, grid)`, writes `GPU_NEARSHORE_WAVES_PARAMETER_LENGTH` (11) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUNearshoreWavesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `waterLevel` (optional) | `number` | Still water level in metres in the bed datum. Defaults to zero. |
| `timeStep` (optional) | `number` | Seconds per step. Omit for a reset-only or statistics-reset encoding. |
| `waveMakerDepth` (optional) | `number` | Still-water depth in metres used to compute incident wavenumbers. Defaults to 1. |
| `componentCount` (optional) | `number` | Active rows in the packed component buffer. Defaults to zero. |
| `rampDuration` (optional) | `number` | Seconds for the incident amplitude to ramp up after reset. Defaults to zero. |
| `breakingThreshold` (optional) | `number` | Positive surface rise rate divided by local shallow-water wave speed at onset. Defaults to 0.35 at 2 m cells and finer, and 0.28 at 4 m and coarser, with linear interpolation. |
| `manning` (optional) | `number` | Shallow-film Manning roughness in s/m^(1/3), in [0, 0.2]. Defaults to 0.02. Specify this on every write when using a graph with useManningParameter. |
| `reset` (optional) | `boolean` | Reset water state, sticky instability status, solver clock and gauge cursor. |
| `resetStatistics` (optional) | `boolean` | Reset statistics before any step in this encoding. |
| `accumulateStatistics` (optional) | `boolean` | Include the step in the statistics window. Defaults to false. |

{/* /parameters */}
