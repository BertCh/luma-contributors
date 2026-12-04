# Terrain wind projection

## `GPURasterTerrainWind`

Import `GPURasterTerrainWind` from `@luma-contributors/analysis/raster-analysis`. It computes a
two-dimensional, constant-density, depth-integrated wind field for a flat upper surface.
Supply a complete orthogonal planar grid in ground metres, a packed `float32` elevation band,
and one packed `float32x2` ambient world x/y velocity in m/s per cell. Both axes are periodic.
`cellSizeMode` defaults to `'uniform'`. Axis spacings may differ.

An omitted CRS declares a local metre grid. A supplied authority must resolve to metres or
come with metric WKT or PROJJSON describing the affine. Calibrate the DEM with the band's
scale and offset. Its optional validity mask rejects zero words, and the optional no-data
sentinel compares raw samples before calibration. The upper surface elevation is in metres
in the same vertical datum as the calibrated DEM.

Pack `upperSurfaceElevation` with `getGPURasterTerrainWindParameterValues` into a one-row
`float32` `GPUParameterBuffer`. The affine, shape, band calibration and view layouts are fixed at
construction. DEM, mask, ambient velocity and the parameter word may change on each submission.

### Periodic projection

Subtract the calibrated elevation from the upper surface to obtain layer depth. Multiply depth
by the ambient velocity components along the affine axes, then average adjacent cell fluxes
at their shared face. Compute discrete divergence from outgoing minus incoming face fluxes
divided by their respective axis spacings.

The forward cell-to-face potential gradient and backward face-to-cell divergence compose to
the five-point Laplacian. Pass negative divergence to
[`GPURasterSpectralPoisson`](./spectral-poisson.md) with zero screening and subtract the
resulting face gradient from the provisional flux. The solver uses luma.gl's published FFT.
Reconstruct centered velocity by averaging opposing corrected face fluxes, dividing by local
depth and rotating back into world x/y.

### Outputs and tracer handoff

| Destination | Layout |
| --- | --- |
| `output.depth` | `width × height` packed `float32` thicknesses in metres. |
| `output.velocity` | `width × height` packed `float32x2` world x/y velocities in m/s. |
| `output.faceDischargeX` | `(width + 1) × height` row-major `float32` discharges, positive toward increasing column. |
| `output.faceDischargeY` | `width × (height + 1)` row-major `float32` discharges, positive toward increasing row. |
| `output.validity` | `width × height` packed `uint32` words, all one when the frame completes and all zero otherwise. |
| `output.status` | One `uint32` word each for `complete` and `invalidCount`. |

Discharges multiply the depth-integrated flux by the transverse face width, giving m³/s at
unit density. Both copies of each periodic seam hold the same discharge. For conservative
[tracer transport](../gpu-terrain/terrain-processing.md#gpurastertracertransport), use the
discharge views directly, wrap `depth` and `validity` as the tracer depth band, and select
`boundary: 'periodic'` on the same uniform grid. The tracer shares the column-zero and row-zero
discharges across the seams and wraps advection and diffusion. Check both producers'
`status.complete` words before consuming the result.

### Limits and completeness

Both axis lengths must be powers of two from 2 through 2048, subject to device limits. Each axis
spacing must be in [2^-20, 2^20] m. Depth must be in [2^-30, 2^30] m. The absolute bound of 2^30
applies to raw elevation, elevation scale and offset, upper surface elevation and each ambient
velocity component. The potential must be within ±2^70 m³/s. The spectral solver can refuse
unsupported dynamic range, including a spread above 174 binary exponent steps among the
nonzero components of either FFT input, or a nonconstant-mode divisor ratio above 2^22.
Publication requires eight storage-buffer bindings per shader stage.

Completion requires finite results and a local residual check on the rounded face discharges.
Divide absolute net outward discharge by cell ground area. The tolerance is 1e-6 m/s plus
2^-16 times the larger of the provisional and corrected local sums of absolute face discharges
per unit ground area.

`status.invalidCount` counts rejected input cells once each. An invalid input, unsuccessful
solve, out-of-range projection or excessive residual clears `complete` and the entire validity
raster and writes NaN to depth, velocity and discharges. A solve or projection failure can leave
`invalidCount` at zero. All views have exact logical row counts. The writable views use distinct
backing buffers disjoint from the inputs. The contributor publishes status on the GPU.

Headless specs include a manufactured gradient, uniform flow over flat terrain, a binary64
dense reference solve, and a tracer pulse that crosses a periodic seam. WindNinja comparison
and vertically resolved terrain winds remain open.

{/* lens:GPURasterTerrainWind */}

{/* parameters: GPURasterTerrainWind generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterTerrainWind` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterTerrainWind`.

- Packer: `getGPURasterTerrainWindParameterValues(settings)`, writes `GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterTerrainWindParameterValues`:

| Field | Type | Description |
|---|---|---|
| `upperSurfaceElevation` | `number` | Constant upper surface in metres in the DEM's vertical datum. |

{/* /parameters */}
