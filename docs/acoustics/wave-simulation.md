---
title: Wave simulation
description: Advance damped waves on a one- or two-dimensional finite-difference grid on the CPU or GPU.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Wave simulation

Import from `@luma-contributors/acoustics/wave-simulation`. Use the one-dimensional solver
for a string-like field and the two-dimensional solver for a membrane or a pressure slice.
Both evolve a scalar field on a uniform Cartesian grid.

## Choose an API

| Task | API |
| --- | --- |
| Plan a grid and time step | `createWaveGridForRegion`, `createRoomSliceWaveGrid`, `estimateWaveSimulationCost`, `getStableTimeStep`, and `getWaveStabilityLimit`. |
| Predict a resonance | `getWaveModeFrequency1D` and `getRectangularMembraneModeFrequency` for continuous media, or `getDiscreteWaveModeFrequency` for the fixed-boundary grid. |
| Step arrays on the CPU | `WaveEquationSimulator` retains the field for repeated steps, strikes, and sampling. `computeWaveEquationOnCPU` returns two new levels for one submission. |
| Step GPU buffers or named graph values | `GPUWaveEquation1D` and `GPUWaveEquation2D` bind views directly. `GPUWaveEquationOperation` and `CPUWaveEquationOperation` use named graph values. |

## Discrete model

Leapfrog stepping uses the current and previous fields to advance the wave. Differences
between neighbours approximate spatial curvature. An optional second application of the
Laplacian adds bending stiffness, and centred damping removes energy. Use metres for
`cellSize`, metres per second for `waveSpeed`, seconds for `timeStep`, m⁴/s² for
`stiffness`, and s⁻¹ for `damping`. The field represents displacement in metres or
pressure in pascals, according to the initial values and the source.

With zero stiffness the Courant bounds for
`waveSpeed * timeStep / cellSize` are 1 in 1D and `1 / sqrt(2)` in 2D. The validation
bound is slightly inside those endpoints and becomes stricter with stiffness. Use
`getStableTimeStep` to choose a step from the spatial grid and simulation settings.
A finer grid reduces numerical dispersion, at the cost of more cells and smaller time
steps. Use 2D room slices for visualization and low-frequency behavior. A scalar slice
omits out-of-plane propagation and full-room reverberation.

## `GPUWaveEquation1D`

Set `grid.dimensions: 1` and `grid.cellCountY: 1`. The contributor uses a three-point
stencil. Its strike ignores `sourceY` and the absorbing sponge acts at the x ends.
The ports and limits below apply to both contributors. Use
`GPUWaveEquationOperation` or `CPUWaveEquationOperation` with a 1D grid, or pass the
1D grid and arrays to `computeWaveEquationOnCPU` as in the example below.

## `GPUWaveEquation2D`

Set `grid.dimensions: 2`. The contributor uses a five-point stencil. The output is a
packed row-major float32 field. To visualize it as a texture, account for texture-copy
row alignment or copy from the field in a shader.

### Props and ports for both contributors

| Prop or port | Contract |
| --- | --- |
| `id` | Optional graph-unique contributor ID. Defaults to `'wave-equation-1d'` or `'wave-equation-2d'`. |
| `grid`, `simulation` | Fixed geometry, time step, wave speed, stiffness and boundary. Per-submission damping comes from the parameter view. |
| `stepCount`, `absorbingLayerCells` | Fixed steps per submission and sponge width. The sponge defaults to `WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS` (8). |
| `parameters` | Packed float32 buffer with at least `WAVE_EQUATION_PARAMETER_LENGTH` (8) rows. Use `getWaveEquationParameterValues` with the grid time step to pack and validate finite, nonnegative damping along with the strike settings. Source coordinates and radius are in cells and radius is at least 0.5. A nonzero amplitude applies a raised-cosine strike once per submission. |
| `mask` | Optional packed row-major uint32 view with one entry per cell. Zero marks an obstacle. |
| `initialState.current`, `initialState.previous` | Optional pair of packed float32 levels, copied to the outputs at the beginning of a submission. |
| `output.current`, `output.previous` | Two separate packed float32 views, one row per cell in each. Without `initialState`, initialize both views and submit again to continue in place. |

Fixed boundaries use zero-valued ghost cells. Free boundaries use the adjacent
live cell's value. Absorbing boundaries use the free treatment and apply additional
quadratic damping towards the grid edge. The GPU checks the graph ownership, lengths,
packing, and disjointness of writable views as well as storage binding and command
node budgets.

The maximum cell count is `WAVE_EQUATION_MAXIMUM_CELLS` (`2 ** 24`). The sponge width
is a positive integer up to that limit. `stepCount` must be even and at least 2, with
a maximum of `WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION` (512). Grid spacing, wave
speed, and the time step must be finite and positive, with the time step at or below
the stiffness-aware stability limit. Stiffness and damping must be finite and
nonnegative. Encoded grid and nonzero stencil coefficients must fit positive finite
float32 values.

Centred damping preserves the stiffness-aware time-step bound for any nonnegative
damping. Pass `timeStep` to the parameter packer to check that `damping * timeStep`
also fits in finite float32. This check runs on the CPU before writing the target.
The GPU treats negative damping in raw uploads as zero. Raw uploads still require
finite coefficients and a finite scaled damping value.

For `GPUWaveEquation3D`, use `getWaveEquation3DParameterValues` with `timeStep` to
pack damping and the six outer-face admittances. Use
`getWaveEquation3DMaterialAdmittanceValues` to prepare the separate material table,
optionally reusing a float32 target. The packers require finite, nonnegative
admittances. Negative raw face and material admittances are treated as rigid on
the GPU.

### Operation and CPU twin

`GPUWaveEquationOperation` selects the contributor from `grid.dimensions`.
It and `CPUWaveEquationOperation` take `WaveEquationOperationProps` with separate
named `current`, `previous`, `parameters`, optional `mask`, and
`output: {current, previous}` values. The operation forms read both initial
levels and produce separate output levels. Feed those outputs into a later
submission to continue the field. For a 2D run, use a 2D grid and allocate
`cellCountX * cellCountY` samples per level. The same dimension choice applies to
the standalone CPU twin.

```ts
import {
  computeWaveEquationOnCPU,
  getStableTimeStep,
  getWaveEquationParameterValues,
  type WaveGridDescriptor,
  type WaveSimulationParameters
} from '@luma-contributors/acoustics/wave-simulation';

const spatial: Omit<WaveGridDescriptor, 'timeStep'> = {
  dimensions: 1,
  cellCountX: 63,
  cellCountY: 1,
  cellSize: 0.01,
  waveSpeed: 100
};
const simulation: WaveSimulationParameters = {boundary: 'fixed', stiffness: 0, damping: 1};
const grid = {...spatial, timeStep: getStableTimeStep(spatial, simulation)};
const current = new Float32Array(grid.cellCountX);
const next = computeWaveEquationOnCPU(
  {current, previous: current.slice()},
  {
    grid,
    simulation,
    stepCount: 16,
    parameters: getWaveEquationParameterValues({
      damping: simulation.damping,
      timeStep: grid.timeStep,
      sourceX: 16,
      sourceRadius: 2,
      sourceAmplitude: 0.001
    })
  }
);
```

## 3D room wall admittance

`getAdmittanceFromAbsorption` maps normal-incidence energy absorption to real
normalized admittance β. `getAdmittanceFromRandomIncidenceAbsorption` uses the Paris
flux-weighted angular average for locally reacting walls. It takes the branch that
tends to a rigid wall as absorption goes to zero and clamps above the maximum
random-incidence absorption of about 0.95122. A 3D grid takes one real scalar per
face, so the admittance is independent of frequency.

## Driving a 3D grid from a coupled voice

Pass the result of `adaptCoupledSurfaceVelocitySource(capture)` as the `source` of
`SurfaceVelocityInjector3D`. The adapter is exported by `physical-synthesis` alongside
`captureCoupledSurfaceVelocities`. It shares the captured positions, outward normals,
areas, and velocity frames. It interpolates velocities linearly between frame
timestamps and returns zero outside the captured span. The callback allocates no
buffers while stepping the grid. Place the captured samples in the grid's coordinate
frame before constructing the injector. Structural typing supplies the velocity-source
contract without a dependency between `physical-synthesis` and `wave-simulation`.

## Reference checks

- The CPU physics spec checks the plucked string fundamental within 0.008% of the
  continuous tension law and 0.007% of the grid prediction. The square-membrane
  modes are within 0.02% of the continuous frequencies. The damped mode matches
  the exponential amplitude envelope within 0.009%.
  [wave-equation-physics.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/wave-simulation/wave-equation-physics.node.spec.ts)
- The headless operation spec compares each float32 GPU output level against
  the CPU twin, which advances the field in float64 before returning float32.
  Maximum absolute error is at most `1e-4` times the largest CPU magnitude across both levels.
  [wave-equation-operation.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/wave-simulation/wave-equation-operation.spec.ts)
