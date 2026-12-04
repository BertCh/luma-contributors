---
title: Wave refraction and breaking
description: Refract and shoal ocean wave trains over a bed elevation raster, then combine them and apply depth-limited breaking.
---

# Wave refraction and breaking

Four contributors from `@luma-contributors/analysis/raster-analysis` turn an offshore sea state
and a bed elevation raster into nearshore wave fields. `GPUWaveRefraction` carries one wave train
from the open boundary to the shore. `GPUWaveBreaking` adds the trains and limits their height by
depth. `GPUSurfZoneMetrics` describes how they break. `GPUWaveKinematicBathymetry` inverts the
problem: it estimates the depth from the observed motion of the waves.
Both are stationary and phase-averaged: they describe wave energy and direction, not the surface
of individual waves.

## `GPUWaveRefraction`

{/* lens:GPUWaveRefraction */}

Rays (wave orthogonals) start on the open boundary, evenly spaced across the direction of travel,
and turn toward lower phase speed:

```text
dx/ds = d,   dd/ds = -((grad c . n) / c) n
```

Here `d` is the unit direction, `n` its normal, and `c` the phase speed of linear wave theory for
the local depth, from `omega^2 = g k tanh(k h)`. The energy flux between two neighbouring rays is
conserved. Each ray step therefore deposits its flux into the four nearest cells with bilinear
weights. The sum over a cell, divided by the local group speed, is the local wave energy relative
to the energy on the boundary. Crossing rays add their energy, which stays finite at caustics at
the resolution of the grid. With several direction bins the deposits are weighted by a `cos^2s`
distribution about the mean direction.

| Port | Packed layout and behavior |
| --- | --- |
| `elevation` | Bed elevation in metres, positive up, one float32 per cell in a buffer band with identity calibration. Validity zero or NaN marks a cell without data, which is treated as dry. |
| `parameters` | `GPU_WAVE_REFRACTION_PARAMETER_LENGTH` (56) float32 values from `getGPUWaveRefractionParameterValues(settings, grid)`. |
| `output.energyRatio` | float32 per cell: local energy over boundary energy, the square of the height ratio. Zero on dry cells and where no ray arrives. |
| `output.direction` | Optional float32x2 per cell: energy-weighted mean of the unit directions of travel, in grid axes `[column, row]`. Its length is the directional concentration: one where all the energy travels one way, shorter where rays of different directions meet. Zero where no ray arrives. |
| `output.rayDensity` | Optional float32 per cell: ray density relative to the incoming front, the square of the refraction coefficient. |
| `output.boundaryShare` | Optional float32 per cell: share of the energy, 0 to 1, that entered through boundary cells shallower than `deepWaterDepth`. |
| `output.arrivalTime` | Optional float32 per cell: travel time in seconds of a wave crest along the rays of the bin nearest the mean direction, the earliest where rays cross. NaN on dry cells and where no ray of that bin arrives. |
| `output.validity` | uint32 per cell: one where the depth exceeds `minimumDepth`. |
| `output.status.converged`, `output.status.iterationLimitReached` | Optional uint32 each. `iterationLimitReached` is one when any ray used its whole step capacity, and `converged` is one when none did. The fields hold what the rays deposited either way. |

The grid must be axis aligned with square cells in metres and columns advancing east. Only
uniform cell sizes are supported. On a Web Mercator tile grid, pass the ground cell size at the
latitude of the area; Mercator is conformal, so directions are preserved.

Compile-time props are the grid dimensions, `raysPerCell` (1 to 8, default 2), `directionBinCount`
(1 to 16, default 1), `maximumSteps` (default `4 * (width + height)`, at most 65,536) and the set
of optional outputs. Everything packed in `parameters` changes without recompiling: write new
values and encode the same compiled graph again.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUWaveRefractionParameterValues,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  GPUWaveRefraction,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import type {GraphDataView} from '@luma.gl/graph';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';

declare const graph: GPUCommandGraph;
declare const elevation: GPURasterBand;
declare const energyRatio: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;

const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 120});
const settings = {period: 14, directionFromDegrees: 285, spreadingExponent: 30, directionBinCount: 9};
const parameters = new GPUParameterBuffer(graph.device, {
  id: 'wave-refraction-parameters',
  format: 'float32',
  length: GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  values: getGPUWaveRefractionParameterValues(settings, grid)
});
graph.add(
  new GPUWaveRefraction({
    grid,
    elevation,
    parameters: parameters.importToGraph(graph),
    directionBinCount: settings.directionBinCount,
    output: {energyRatio, validity}
  })
);
// Later, for another tide or swell:
parameters.write(getGPUWaveRefractionParameterValues({...settings, waterLevel: 1.2}, grid));
```

See the [operation walkthrough](../operation-forms-and-cpu-twins.md) for device creation,
submission, readback and cleanup.

### What the model leaves out

- No diffraction, reflection, wave-current interaction, wind input, bottom friction or breaking.
  Shadows behind headlands and islands are sharper than in nature.
- The open boundary carries a uniform height and direction on every up-wave edge. That is wrong
  where an edge is shallow, because the wave has already refracted there. `boundaryShare` reports
  how much of each cell's energy came from boundary cells shallower than `deepWaterDepth` (default
  0.2 of the deep-water wavelength). Treat cells with a high share as controlled by the boundary
  assumption.
- Rays that leave through a side edge are not replaced, so a strip beside each lateral edge is
  under-supplied. Compute on a grid wider than the area of interest.
- `arrivalTime` is the travel time of a crest, which moves at the phase speed. The energy of a
  newly arriving swell moves at the group speed and takes up to twice as long. Behind a caustic
  two sheets of the front overlap and the later one is not reported.
- A ray stops where the interpolated depth falls to `minimumDepth`. That is tested at the end of
  each step and where the step crosses a line between cell centres, so no energy passes a dry
  cell, however long the step. `minimumDepth` is at least 0.05 m, the shallowest water the
  dispersion solver evaluates.
- `stepSize` is at most one cell and at least the longer grid side over 131072, so that a step
  still moves a float32 grid coordinate at the far edge.
- The bed is sampled bilinearly, so the speed gradient is only as smooth as the elevation raster.
  Smooth a noisy bathymetry first.

Deposits are summed in 64-bit fixed point with 30 fractional bits, using integer atomics, so the
result does not depend on thread order, the smallest supported deposit keeps three digits, and a
cell that trapped rays visit many times cannot wrap. A deposit whose footprint reaches past the
grid edge gives that part to the edge cell, and a step that leaves the grid deposits only the part
inside, so a flat bed reads one in every cell. One invocation traces one ray, and its loop is
bounded by `maximumSteps`.

`computeWaveRefractionOnCPU` is the CPU reference: the same launch rule, ray equations, deposit
and publication, integrated in float64. The two agree to the float32 integration error, not bit
for bit. The Node spec checks the reference against Snell's law and flux conservation on a planar
beach; the headless spec compares the GPU contributor with the reference.

{/* parameters: GPUWaveRefraction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWaveRefraction` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWaveRefraction`.

- Packer: `getGPUWaveRefractionParameterValues(settings, grid)`, writes `GPU_WAVE_REFRACTION_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUWaveRefractionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `period` | `number` | Wave period in seconds. |
| `directionFromDegrees` | `number` | Direction the waves come from on the open boundary, in degrees clockwise from grid north (the convention of wave forecasts and buoys). Grid north is the direction of decreasing rows when the grid's rows advance south, and of increasing rows otherwise. |
| `spreadingExponent` (optional) | `number` | Exponent `s` of a `cos^2s` directional distribution about the mean direction. Omit it for a single direction. Long swell is narrow (25 to 75) and wind sea is broad (about 5). |
| `directionBinCount` (optional) | `number` | Must equal the contributor's compiled `directionBinCount`. Defaults to 1. |
| `waterLevel` (optional) | `number` | Still-water level in the units and datum of the elevation band. Defaults to 0. |
| `minimumDepth` (optional) | `number` | Water depth at which a ray stops and below which a cell is dry, at least 0.05 m: the dispersion solver does not go shallower. Defaults to 0.25. |
| `stepSize` (optional) | `number` | Ray step in cells, at most 1 and at least the longer grid side over 131072, so a step still moves a float32 grid coordinate. Defaults to 0.5. |
| `deepWaterDepth` (optional) | `number` | Depth below which an open-boundary cell counts as shallow for `boundaryShare`. Defaults to 0.2 of the deep-water wavelength. |

{/* /parameters */}

## `GPUWaveBreaking`

{/* lens:GPUWaveBreaking */}

Trains differ in frequency or direction, so their energies add. The unbroken significant height
is `sqrt(sum(height_i^2 * energyRatio_i))`. Breaking follows Thornton and Guza (1983): the
root-mean-square height `Hrms = Hs / sqrt(2)` cannot exceed `breakerIndex * depth`, and the
fraction of waves breaking is `min(1, (Hrms / (breakerIndex * depth))^4)` of the unbroken height.

| Port | Packed layout and behavior |
| --- | --- |
| `elevation` | The same band as `GPUWaveRefraction`. |
| `components` | One to four wave trains. Each supplies `energyRatio` (float32 per cell) and optionally `direction` (float32x2 per cell), the mean travel vector `GPUWaveRefraction` writes. A train without energy in a cell adds nothing there, whatever its direction holds. |
| `parameters` | `GPU_WAVE_BREAKING_PARAMETER_LENGTH` (8) float32 values from `getGPUWaveBreakingParameterValues(settings)`: water level, minimum depth, breaker index and one boundary significant height per component. |
| `output.significantHeight` | float32 per cell: significant height after saturation, in metres. |
| `output.breakingFraction` | float32 per cell: fraction of waves breaking, 0 to 1. |
| `output.unbrokenHeight` | Optional float32 per cell: significant height before breaking. |
| `output.direction` | Optional float32x2 per cell: energy-weighted mean direction over the components. Its length is the directional concentration of the combined sea, which carries the spread inside each train. Zero on dry cells. Needs a direction from every component. |
| `output.validity` | uint32 per cell: one where the depth exceeds `minimumDepth`. |

The number of components and the set of optional ports are compile-time. Heights, water level,
minimum depth and breaker index are per-frame. A zero height removes a component without
recompiling.

This is a local saturation rule, not an integration of dissipation along the wave path. The height
seaward of the saturated zone is not reduced, and there is no wave set-up, no reformation over
troughs and no dependence on bed slope. `computeWaveBreakingOnCPU` is the CPU reference.

{/* parameters: GPUWaveBreaking generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWaveBreaking` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWaveBreaking`.

- Packer: `getGPUWaveBreakingParameterValues(settings)`, writes `GPU_WAVE_BREAKING_PARAMETER_LENGTH` `float32` values.

Parameter-buffer settings packed by `getGPUWaveBreakingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `heights` | `readonly number[]` | Significant height of each component on the open boundary, in metres, in component order. A zero height removes a component. |
| `waterLevel` (optional) | `number` | Still-water level in the units and datum of the elevation band. Defaults to 0. |
| `minimumDepth` (optional) | `number` | Water depth below which a cell is dry. Defaults to 0.25. |
| `breakerIndex` (optional) | `number` | Saturated ratio of root-mean-square height to depth. Defaults to 0.42. |

{/* /parameters */}

## `GPUSurfZoneMetrics`

{/* lens:GPUSurfZoneMetrics */}

Describes how the waves break once `GPUWaveBreaking` has combined them. It answers three
questions per cell: is the sea saturated here, what kind of breaker does the bed produce, and does
the wave break along its whole crest at once or peel along it.

| Port | Packed layout and behavior |
| --- | --- |
| `elevation` | The same band as `GPUWaveRefraction`. |
| `unbrokenHeight` | float32 per cell: significant height before breaking, from `GPUWaveBreaking`. |
| `direction` | Optional float32x2 per cell: direction of travel. Needed for `output.peelAngle`. |
| `parameters` | `GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH` (8) float32 values from `getGPUSurfZoneMetricsParameterValues(settings, grid)`: cell size, water level, minimum depth, breaker index and the deep-water wavelength of `settings.period`. |
| `output.saturation` | float32 per cell: `unbrokenHeight / sqrt(2) / (breakerIndex * depth)`. One and above is the saturated surf zone. |
| `output.iribarren` | Optional float32 per cell: `bedSlope / sqrt(height / deepWaterWavelength)` with the local height after saturation. Below about 0.4 waves spill, up to about 2 they plunge, above that they surge (Battjes 1974). |
| `output.peelAngle` | Optional float32 per cell, radians from 0 to pi/2: the angle between the wave crest and the depth contour. Zero is a crest that breaks along its whole length at once. NaN where the direction or the bed slope is zero. |
| `output.validity` | uint32 per cell: one where the depth exceeds `minimumDepth`. |

Gradients are central differences over wet neighbours and one-sided beside dry cells and grid
edges, so the bed slope is that of the submerged bed. The peel angle (Walker 1974) takes the
depth contour as the breaker line. That neglects the variation of wave height along the shore,
which ray tracing renders too noisily to differentiate. It describes one direction of travel;
with crossing trains use the direction of the dominant one. The Iribarren number and the peel
angle use the slope of the cell, so they are as rough as the elevation raster. `computeSurfZoneMetricsOnCPU` is
the CPU reference.

{/* parameters: GPUSurfZoneMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSurfZoneMetrics` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUSurfZoneMetrics`.

- Packer: `getGPUSurfZoneMetricsParameterValues(settings, grid)`, writes `GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUSurfZoneMetricsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `period` | `number` | Wave period in seconds that sets the deep-water wavelength of the Iribarren number. |
| `waterLevel` (optional) | `number` | Still-water level in the units and datum of the elevation band. Defaults to 0. |
| `minimumDepth` (optional) | `number` | Water depth below which a cell is dry. Defaults to 0.25. |
| `breakerIndex` (optional) | `number` | Ratio of root-mean-square wave height to depth at saturation. Defaults to 0.42. |

{/* /parameters */}

## `GPUWaveKinematicBathymetry`

{/* lens:GPUWaveKinematicBathymetry */}

Works the other way round: it reads the waves and returns the depth. Given two images of the sea
taken a moment apart, such as two bands of one satellite pass, it measures how far the dominant
wave moved in each window and finds the depth that explains that speed.

| Port or prop | Packed layout and behavior |
| --- | --- |
| `grid` | Image grid: axis-aligned square pixels in metres. |
| `first`, `second` | float32 per pixel, co-registered, `timeLag` seconds apart. NaN marks land, cloud and missing pixels. Any linear brightness unit, at any level and scale. |
| `firstValidity`, `secondValidity` | Optional uint32 per pixel: zero marks a pixel of that image as no data, as NaN does. |
| `windowSize`, `windowStride` | Compile-time, in pixels. A window should hold at least three waves. The outputs lie on `getWaveKinematicBathymetryWindowGrid(grid, windowSize, windowStride)`, also published as `contributor.windowGrid`. |
| `directionCount`, `wavelengthCount` | Compile-time candidate counts. Default 24 each; directions cover the half plane and wavelengths are spaced by a constant ratio. |
| `parameters` | `GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH` (8) float32 values from `getGPUWaveKinematicBathymetryParameterValues(settings, grid)`: pixel size, time lag, wavelength range and the three thresholds. |
| `output.depth` | float32 per window: depth in metres below the water surface the images show. NaN where a threshold fails or the waves do not feel the bed. |
| `output.wavelength`, `output.celerity` | Optional float32 per window: wavelength in metres and phase speed in metres per second of the peak wave. Zero where the window fails; the speed is also zero where the lag is too long to tell how far the wave moved. |
| `output.direction` | Optional float32x2 per window: `[column, row]` unit vector of travel, with its sense taken from the sign of the phase advance. Zero where the wave did not move or the lag is too long to tell which way it moved. |
| `output.quality` | Optional float32 per window: share of the image variance the peak wave carries, corrected for the smoothing of the projection. Zero where fewer than `minimumValidFraction` of the pixels hold data. |
| `output.validity` | uint32 per window: one where `depth` holds a depth. |

Each window is tapered with a Hann window and projected on every candidate direction; by the
projection-slice theorem the transform of that projection is the transform of the window along the
direction. The cross-spectrum of the two projections is evaluated at every candidate wavelength,
and its strongest value over all candidates picks the wave. A parabola through the neighbouring
candidates refines the wavelength and the direction. The phase of the cross-spectrum is how far the
wave advanced, `omega * timeLag`, so the phase speed is `phase / (k * timeLag)`, and linear
dispersion gives `depth = atanh(c^2 k / g) / k`.

Limits to keep in view:

- Two images fix the phase advance only up to a whole turn. The advance is taken as the smallest
  one, which is right when `timeLag` is shorter than half the wave period. Where the wave could
  also have gone the other way round without exceeding its deep-water speed, the window reports
  its wavelength and quality and no speed, direction or depth. With a lag of a second this never
  happens for waves longer than a few metres; with a lag of several seconds it does.

- Depth is resolved only where the waves feel the bed. `maximumCelerityRatio` (default 0.9) stops
  at a depth of 0.23 wavelengths; deeper windows still report wavelength, celerity and direction.
- The inversion amplifies error. Near the default limit a 5% celerity error is about 30% of depth;
  in water a tenth of a wavelength deep it is about 12%. Raising `maximumCelerityRatio` extends
  the range and the amplification with it: at 0.99 the depth is 0.42 wavelengths and a celerity
  error is amplified nearly forty times.
- The depth is under the water level at the time of the images, tide and surge included.
- A current along the waves and the extra speed of steep waves near breaking both raise the
  measured celerity and deepen the estimate.
- One wave per window. Crossing seas give the stronger train.
- A window whose spectrum peaks at the first or last candidate wavelength has not resolved its
  wave. It reports `quality` and nothing else. Widen the wavelength range if many windows do so.
- A pattern that does not move between the images, such as the bed seen through clear water or
  sensor striping, pulls the phase toward zero and the depth shallow. Where the depth is known to
  exceed half a wavelength, the measured celerity should equal `sqrt(g wavelength / (2 pi))`;
  check that before trusting a scene.
- With satellite bands the lag is about a second, so a wave moves about one pixel. Band
  misregistration of a few tenths of a pixel is a first-order error.

`computeWaveKinematicBathymetryOnCPU` is the CPU reference.

{/* parameters: GPUWaveKinematicBathymetry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWaveKinematicBathymetry` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWaveKinematicBathymetry`.

- Packer: `getGPUWaveKinematicBathymetryParameterValues(settings, grid)`, writes `GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUWaveKinematicBathymetryParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeLag` | `number` | Seconds from the first image to the second. Must be positive. |
| `windowSize` | `number` | Must equal the contributor's compiled `windowSize`, in pixels. |
| `minimumWavelength` (optional) | `number` | Shortest candidate wavelength in metres. Defaults to six pixels. |
| `maximumWavelength` (optional) | `number` | Longest candidate wavelength in metres. Defaults to half the window side. |
| `minimumQuality` (optional) | `number` | Smallest share of the window's image variance, 0 to 1, that the peak wave must carry for the window to count. Defaults to 0.05. |
| `minimumValidFraction` (optional) | `number` | Smallest share of window pixels with data in both images. Defaults to 0.9. |
| `maximumCelerityRatio` (optional) | `number` | Largest ratio of the measured to the deep-water squared phase speed, `c^2 k / g`, at which a depth is reported. The ratio equals `tanh(k depth)`. Defaults to 0.9. |

{/* /parameters */}

## References

- Munk, W. H. and Arthur, R. S. (1952). Wave intensity along a refracted ray. *Gravity Waves*,
  NBS Circular 521.
- Bergsma, E. W. J., Almar, R. and Maisongrande, P. (2019). Radon-augmented Sentinel-2 satellite
  imagery to derive wave-patterns and regional bathymetry. *Remote Sensing* 11(16), 1918.
- Battjes, J. A. (1974). Surf similarity. *Proceedings of the 14th Conference on Coastal
  Engineering*.
- Walker, J. R. (1974). Recreational surf parameters. University of Hawaii, Look Laboratory
  Technical Report 30.
- Thornton, E. B. and Guza, R. T. (1983). Transformation of wave height distribution.
  *Journal of Geophysical Research* 88 (C10).
