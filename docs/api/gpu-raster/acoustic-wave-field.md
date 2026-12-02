---
title: Acoustic wave propagation
description: Advance acoustic pressure and particle velocity on a planar sound-speed raster.
---

# Acoustic wave propagation

## `GPUAcousticWaveField`

Use `GPUAcousticWaveField` from `@luma-contributors/analysis/raster-analysis` to model acoustic
transmission and reflection through a constant-density medium. The contributor advances a 2D
staggered grid. It updates face velocities from adjacent pressure differences, then updates
cell-center pressure from velocity divergence and local sound speed. A quadratic sponge applies
centered drag at the staggered sample locations. With `spongeWidth: 0`, the outer faces reflect.

Allocate and initialize the imported pressure, particle velocity and elapsed-step buffers.
Initialize all three to zero to start from rest. Add the contributor with `graph.add(contributor)`
and retain the buffers for the next submission. Keep the medium, time step and active geometry
consistent when continuing a simulation. Reinitialize the state before replaying an independent run.

| Port | Packed layout and behavior |
| --- | --- |
| `soundSpeed` | One float32 value per cell with optional uint32 validity. The band applies scale, offset and no-data. A missing or out-of-range calibrated speed at any open cell refuses the submission. |
| `rigidWall` | Optional uint32 per cell. Any nonzero value closes all faces touching that cell. |
| `parameters` | Three float32 rows for column Courant coefficient, row Courant coefficient and sponge width in cells. Pack them with `getGPUAcousticWaveFieldParameterValues(settings, grid, {spongeWidth, affine})` and upload them to a caller-owned `GPUParameterBuffer`. The active affine defaults to the reference affine. |
| `output.pressure` | Persistent float32 pressure at cell centers, updated in place. |
| `output.peakPressure`, `output.validity` | One float32 peak magnitude and one uint32 validity per cell. The peak spans initial pressure and accepted steps in this submission. A rigid cell has zero validity and a NaN peak. |
| `state.particleVelocity` | One float32x2 per cell on the positive-column and positive-row faces at a half step before the pressure time. Values are physical particle velocity multiplied by reference impedance (constant density times maximum sound speed). Committed steps write zero on closed faces. |
| `state.elapsedStepCount` | One uint32 value, incremented only when a step commits. |
| `sources` | Distinct open cells and a float32 waveform table. The value at `elapsedStepCount * sourceCount + sourceIndex` is added to pressure in that step. A source is silent after `sampleCount` steps. Use `createGPURickerWavelet` to generate a waveform and interleave the samples for multiple sources. |
| `output.receivers` | Ordered cells and a float32 buffer of at least `max(1, stepCount * receiverCount)` values. The pressure after a committed step, including source increments, is stored at `step * receiverCount + receiverIndex`. Rigid cells yield NaN. The buffer tail stays untouched. |

Locations use zero-based column and row indices. The affine governs raster order and the two
axis lengths. Use planar linear units, sound speed in affine distance units per second and
time in seconds. Allocate distinct buffers for writable ports. An active affine can increase
the reference spacings while keeping them within the wavelength resolution bound.

### Stability and limits

Construction checks the CFL condition `maximumSoundSpeed * timeStep * hypot(1 / columnSpacing, 1 / rowSpacing) <= 1`.
It requires at least 16 cells per shortest modeled wavelength on each axis. Set `maximumFrequency`
to include the useful upper band of a source waveform. A Ricker wavelet's peak frequency lies
below that band. Cumulative elapsed steps are limited by the smaller of 16,777,216 and
`floor(maximumPropagationWavelengths / (maximumFrequency * timeStep))`. The default and maximum
cumulative distance is 16 shortest wavelengths.

A submission accepts up to 16,777,216 cells, 1,024 requested time steps, 256 source locations,
256 receiver locations and 33,554,432 source waveform values. Storage bindings also follow
device limits. The declared speed interval lies within `[2^-32, 2^32]` with a minimum-to-maximum
ratio of at least `2^-16`. Pressure, impedance-scaled velocity and source increments are bounded
in magnitude by `2^100`. The sponge can extend up to half the shorter grid dimension.

### Submission status

Each status view stores one uint32. Invalid initial inputs clear the output validity and leave
persistent state untouched. A failed trial preserves the last committed pressure, velocity,
peak, cursor and receiver prefix.

| Status | Meaning |
| --- | --- |
| `stepCount` | Number of committed steps in this submission. |
| `invalidCount` | Counts rejected open cells, source locations on walls, a malformed frame packet and a cursor beyond the effective limit. |
| `complete` | One when validation passes and all requested steps commit, including a valid zero-step submission. |
| `approximation` | One when a usable discretized result exists, including a committed prefix after early termination. |
| `propagationLimitReached`, `cursorLimitReached` | The corresponding limit prevented a requested step. Both can be one when the budgets coincide. |
| `numericalFailure` | A numerical trial was rejected, for example due to an invalid waveform sample. |

{/* lens:GPUAcousticWaveField */}

{/* parameters: GPUAcousticWaveField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUAcousticWaveField` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUAcousticWaveField`.

- Packer: `getGPUAcousticWaveFieldParameterValues(settings, grid, frame)`, writes the `float32` parameter view.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `frame` (`GPUAcousticWaveFieldFrameSettings`)

Parameter-buffer settings packed by `getGPUAcousticWaveFieldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Fixed simulation interval in seconds. |
| `minimumSoundSpeed` | `number` | Minimum calibrated speed in native affine distance units per second. |
| `maximumSoundSpeed` | `number` | Maximum calibrated speed in native affine distance units per second. |
| `maximumFrequency` | `number` | Highest modeled frequency in Hz. Include the useful upper band of each source waveform. |
| `maximumPropagationWavelengths` (optional) | `number` | Maximum cumulative propagation distance in shortest modeled wavelengths. Defaults to 16. |

{/* /parameters */}
