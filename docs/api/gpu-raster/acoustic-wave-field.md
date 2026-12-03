---
title: Acoustic wave propagation
description: Advance acoustic pressure and particle velocity on a planar raster or layered volume.
---

# Acoustic wave propagation

## `GPUAcousticWaveField`

Use `GPUAcousticWaveField` from `@luma-contributors/analysis/raster-analysis` to model acoustic
transmission and reflection through a constant-density medium. It updates staggered face velocities
from adjacent pressure differences, then updates cell-center pressure from velocity divergence
and local sound speed. A quadratic sponge applies centered drag at the staggered sample locations.
With `spongeWidth: 0`, the outer faces reflect. The ports and stability rules below describe the
2D raster form. See [Layered acoustic volumes](#layered-acoustic-volumes) for the 3D form.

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
`floor(maximumPropagationWavelengths / (maximumFrequency * timeStep))`. In 2D the default and
maximum value of `maximumPropagationWavelengths` is 16 periods at `maximumFrequency`.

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

### Layered acoustic volumes

Use `GPUAcousticWaveVolumeProps` with `GPUAcousticWaveField`. Provide an orthogonal horizontal
reference `grid` and `volume: {depth, layerSpacing}`. Every layer shares the horizontal affine.
`depth` is the positive layer count, and `layerSpacing` uses the same linear units as the affine.
Pack one row per voxel for sound speed, optional speed validity, rigid walls, pressure, peak,
output validity and particle velocity. Zero-based voxel locations use `{column, row, layer}` with
flat index `(layer * grid.height + row) * grid.width + column`. Velocity uses `float32x3` rows
for the positive column, row and layer faces, in that order. Each component is scaled by
reference impedance, the constant density times `maximumSoundSpeed`. Source locations must be
distinct. Receiver locations can repeat and use the same step-major history layout as in 2D.

Fill the caller-owned parameter buffer with
`getGPUAcousticWaveVolumeParameterValues(settings, grid, volume, frame)`. Its four float32 rows
hold column Courant, row Courant, sponge width in cells and layer Courant, in that order. The
optional `frame.affine` and `frame.layerSpacing` default to their reference values. Active
spacings can increase while retaining at least 16 cells per shortest declared wavelength on each
axis. For reference and active geometry, the requested maximum speed must satisfy
`maximumSoundSpeed * timeStep * hypot(1 / columnSpacing, 1 / rowSpacing, 1 / layerSpacing) <= 1`.
The norm of the three packed float32 Courant coefficients must also be at most one. A positive
integer sponge width applies quadratic centered drag on all six faces, up to half the smallest
axis extent rounded down. The outer walls still reflect any residual wave that reaches them. A
width of zero selects rigid reflecting faces without sponge drag.

The volume cap is `GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_CELL_COUNT` (`2^23` voxels). Both forms accept
up to 1,024 steps per submission, 256 sources, 256 receivers and `2^25` waveform values. The
absolute elapsed-step cap is `2^24`. Device storage-binding limits also apply. When sound speed
requires the radius-zero calibration pass, both `grid.width` and `grid.height * volume.depth`
must fit the device's per-axis dispatch limit in eight-cell tiles. This pass applies when speed
validity is omitted or the band has scale, offset or no-data metadata.

In 3D `maximumPropagationWavelengths` bounds cumulative travel at the fastest admitted speed in
units of the shortest modeled wavelength. Its default and maximum are 16. The effective cursor
limit is the smaller of `2^24` and
`floor(maximumPropagationWavelengths * (cMin / cMax) / (maximumFrequency * timeStep))`.
Use the smaller of the requested and packed minimum speeds for `cMin` and the larger of the
requested and packed maximum speeds for `cMax` in this calculation.

`GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE` (`2^40`) bounds the magnitudes of pressure,
impedance-scaled velocity and source increments in 3D. An invalid starting value in an open
voxel contributes to `status.invalidCount`. A rejected trial sets `status.numericalFailure` and
preserves the last committed state and receiver prefix. Use `status.stepCount` to read the prefix
and `status.complete` to check whether all requested steps committed. Small flux residuals can
round away within the amplitude cap. The numerical approximation also has dispersion and
residual boundary reflections. The caller supplies the sound-speed band and pressure waveform.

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
| `maximumPropagationWavelengths` (optional) | `number` | Defaults to 16. For a volume this bounds maximum travel in shortest modeled wavelengths. For a 2D raster this bounds elapsed simulation time × maximumFrequency. |

{/* /parameters */}
