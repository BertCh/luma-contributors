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

Rays (wave orthogonals) start on the open boundary and turn toward lower phase speed:

```text
dx/ds = d,   dd/ds = -((grad c . n) / c) n
```

Here `d` is the unit direction, `n` its normal, and `c` the phase speed of linear wave theory for
the local depth, from `omega^2 = g k tanh(k h)`. The energy flux between two neighbouring rays is
conserved. Each ray step distributes flux to the four nearest cells with bilinear weights.
The local group speed converts each period's flux into energy. Crossing rays add their energy,
which stays finite at caustics at the resolution of the grid. Direction bins follow a `cos^2s`
distribution about the mean direction. Period bins use their own phase and group speeds, so a
shoal can focus different parts of a train's spectrum in different places.

| Port | Packed layout and behavior |
| --- | --- |
| `elevation` | Bed elevation in metres, positive up, one float32 per cell in a buffer band with identity calibration. Validity zero or NaN marks a cell without data, which is treated as dry. |
| `parameters` | `GPU_WAVE_REFRACTION_PARAMETER_LENGTH` (92) float32 values from `getGPUWaveRefractionParameterValues(settings, grid)`. The single-period uniform launch also accepts the original 56-value view. |
| `boundary.energyRatio`, `boundary.directionFromDegrees` | Optional packed float32 views with one word per perimeter cell in each view. Energy is relative to the train's reference energy. Direction is where the waves come from in degrees clockwise from grid north, the convention used by forecasts and buoys. |
| `output.energyRatio` | float32 per cell. Local energy over the train's reference energy (the square of the height ratio). Zero on dry cells and where no ray arrives. |
| `output.direction` | Optional float32x2 per cell: energy-weighted mean of the unit directions of travel, in grid axes `[column, row]`. Its length is the directional concentration: one where all the energy travels one way, shorter where rays of different directions meet. Zero where no ray arrives. |
| `output.rayDensity` | Optional float32 per cell. Geometric ray density, weighted by the direction and period bins and projected edge spacing, independent of boundary height and shoaling. |
| `output.boundaryShare` | Optional float32 per cell: share of the energy, 0 to 1, that entered through boundary cells shallower than `deepWaterDepth`. |
| `output.arrivalTime` | Optional float32 per cell. The earliest crest travel time in seconds for the direction bin nearest the mean and the period bin nearest the spectral peak. The uniform launch times a plane wave from the first grid corner it reaches. A varying boundary starts each ray's clock at entry. NaN on dry or unreached cells. |
| `output.validity` | uint32 per cell: one where the depth exceeds `minimumDepth`. |
| `output.status.converged`, `output.status.iterationLimitReached` | Optional uint32 each. `iterationLimitReached` is one when any ray used its whole step capacity, and `converged` is one when none did. The fields hold what the rays deposited either way. |
| `output.status.overflow` | Optional uint32. For extended routes, one when the energy-to-density cap is exceeded beyond the float32 roundoff allowance. |
| `output.status.inputIncomplete` | Optional uint32. One when a varying-boundary or multi-period solve receives packed counts that disagree with the compiled counts. That frame publishes an invalid raster with zero energy, density and direction, NaN arrivals and `converged = 0`. |

The grid must be axis aligned with square cells in metres and columns advancing east. Only
uniform cell sizes are supported. On a Web Mercator tile grid, pass the ground cell size at the
latitude of the area; Mercator is conformal, so directions are preserved.
When the CRS identifies horizontal units they must be Cartesian metres. For compound CRS
definitions the solver checks the horizontal component. For bound CRS definitions it checks
the source. Explicit height axes may use a different unit. A recognised CRS must supply a
horizontal component. Opaque or absent metadata leaves the metre coordinate contract with the caller.

Compile-time props are the grid dimensions, `raysPerCell` (1 to 8, default 2), `directionBinCount`
(1 to 16, default 1), `periodBinCount` (1 to `GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS`, 8,
default 1), `maximumSteps` (default `4 * (width + height)`, at most 65,536), boundary presence
and the optional outputs. Match both bin counts in the settings to the compiled props. Parameter
and boundary values can be rewritten between encodings of the same compiled graph. The
multi-period medium uses four float32 values per cell per period, so the storage binding limit
can constrain the grid size.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUWaveRefractionParameterValues,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  GPUWaveRefraction,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';

declare const graph: GPUCommandGraph;
declare const elevation: GPURasterBand;
declare const energyRatio: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;

const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 120});
const settings = {
  period: 14,
  directionFromDegrees: 285,
  spreadingExponent: 30,
  directionBinCount: 11,
  directionWeighting: 'integrated' as const,
  periodBinCount: 5
};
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
    periodBinCount: settings.periodBinCount,
    output: {energyRatio, validity}
  })
);
// Later, for another tide or swell:
parameters.write(getGPUWaveRefractionParameterValues({...settings, waterLevel: 1.2}, grid));
```

See the [operation walkthrough](../operation-forms-and-cpu-twins.md) for device creation,
submission, readback and cleanup.

### Direction bins

`getWaveDirectionBins(spreadingExponent, binCount, directionWeighting?)` returns bin-centre
offsets in radians and their normalised weights. Both weighting modes cover 2.5 standard
deviations on either side of the mean, up to a quarter turn. The default `'centre'` samples
the directional density at each centre. Set `directionWeighting: 'integrated'` to assign each
bin the integral of that density over its angular width. The packer uses eight-point
Gauss–Legendre quadrature for the smooth `cos^2s` profile, with a fixed number of evaluations
per bin. It writes the weights into the existing parameter slots, so the weighting can change
between solves on the same compiled graph.

Use 11 to 15 direction bins for spreading exponents above 20. At an exponent of 30 this
gives bins about 5–7° wide, roughly one third of the narrow end of the 20–40° swell shadow
transitions measured at Waimea Bay. The 3–4° wind-sea transition can still be narrower than a
bin. At seven bins and three rays per cell, individual energy ratios near shelf caustics
varied by about 0.05, with some cases reaching 0.09. Where the single-cell value matters,
report the interval between results at 11 and 15 bins as a measure of sensitivity to sampling.

### Period spectrum

`getWavePeriodBins(period, binCount, peakEnhancement?, frequencyRange?)` returns angular
frequencies in radians per second and their energy weights. It samples the midpoints of
equal-width frequency bins and normalises the weights to sum to one. With multiple bins,
`period` is the peak period. The default band covers 0.7 to 1.5 times the peak frequency, holding
about 85% of standard JONSWAP energy and 78% of Pierson–Moskowitz energy before normalisation.
Choose a narrower band to concentrate the frequencies around the peak, or adjust
`peakEnhancement` between 1 and 10 to change the weight near the peak. The default
`deepWaterDepth` uses the wavelength of the period supplied in settings. With one period
bin, its frequency is exactly the supplied period's frequency.
The packer accepts the float32 angular frequency band from `1e-4` through `1e4` radians
per second for the peak and every sampled bin. This corresponds to about 0.628 ms to 17.45 h
for a single period. With eight bins over the default range, the longest peak period is
about 13.09 h. The solver models wind waves and swell. Tidal periods are outside its scope.
If two period bins are equally close to the peak, crest arrival uses the lower-frequency bin.

### Open boundary and nested grids

The default launch spaces rays evenly across a uniform sea. With `boundary` supplied, use
`getWaveBoundaryCellIndices(grid)` to allocate both views and map each slot to a row-major raster
cell. The `2 * (width + height) - 4` slots run along the first row toward increasing columns,
down the last column, back along the last row and up the first column, starting at cell
`(0, 0)`. Each corner supplies both adjoining edges.

Each edge cell has `raysPerCell` evenly spaced starts per direction and period pair. Each ray
uses the cell's bearing plus the direction-bin offset. The flux at launch is proportional to
the local group speed, the supplied relative energy, and the edge spacing projected across
the travel direction by the inward cosine. Rays with an inward cosine of at most `1e-6`
contribute no inflow at that edge. Cells with non-positive or non-finite energy or a non-finite bearing launch
nothing. To supply a boundary height `H`, write `(H / Href)²` and give `Href` to
`GPUWaveBreaking` for that train. A uniform sea is expressible in the two views. On the CPU
flat-bed and shoal fixtures, the edge launch differs from the uniform front by less than 1%
and 7.5%, respectively, relative to unit incoming energy or the local uniform-front
prediction when larger. These tolerances cover the different subcell sampling of the same
front, with stronger differences around the shoal's focus.

`sampleWaveBoundaryFromParent({grid, energyRatio, direction, validity?}, childGrid)` returns
the two float32 arrays for a child boundary. Supply the parent's packed `energyRatio` and
float32x2 `direction` readbacks. The helper bilinearly samples energy and the directional
moments (energy times the mean travel vector) at each child perimeter cell centre and converts
the sampled direction to a from-bearing. Dry cells and cells with non-finite energy or
direction contribute zero. A finite zero moment still contributes energy. A sampled moment
no larger than `2^-20` times the sampled energy plus up to two legacy fixed-point units
(`2^-29`) yields zero boundary energy. The fixed-point allowance is capped at `1/1024`
of sampled energy so weak, coherent waves keep their bearing.
The two metre grids must share the CRS and axis orientation. If both CRS fields are omitted,
the helper assumes a shared local metre frame. The entire child pixel footprint must be inside
the parent. The helper rejects grids when estimated float64 coordinate uncertainty is greater
than 1/64 of the smaller cell on either axis. Samples in an outer half-cell of the parent use
its nearest cell centre. The same
arrays can go directly to `computeWaveRefractionOnCPU` or be uploaded to the two GPU views for
the next solve.

### Model limits

- The model omits diffraction, reflection, wave-current interaction, wind input, bottom
  friction and breaking. The sharpness of a geometric shadow depends on refraction over the bed.
- A uniform boundary assumes offshore wave direction even at shallow edge cells. A high
  `boundaryShare` identifies cells where that assumption matters. A varying boundary can carry
  the energy and direction already refracted by a parent grid.
- The solver traces rays until they exit or run aground. Edge coverage depends on the incoming
  directions and the launch spacing.
- `arrivalTime` is the travel time of a crest, which moves at the phase speed. The energy of a
  newly arriving swell moves at the group speed and takes up to twice as long. Behind a caustic
  two sheets of the front overlap and the later one is not reported.
- With multiple periods or a varying boundary, a ray stops at the first crossing of
  `minimumDepth`. A footprint with four wet corners is fully wet. In other footprints,
  the solver checks the quadratic depth along the ray. It takes the deep-water limit before
  a large relative-depth product. Spectral uniform-front rays check depth at the physical
  entrance. At a grazing face where a small inset rounds away, the first step starts on the
  face and tracks normal displacement locally.
  The legacy single-period uniform route checks depth at endpoints and cell-centre lines.
  That route can step across a dry pocket within a bilinear footprint, and float32 can lose
  uniform inflow at a far face or near a tangent. `minimumDepth` is at least 0.05 m.
- `stepSize` is at most one cell and at least the longer grid side over 131072, so that a step
  still moves a float32 grid coordinate at the far edge.
- The bed is sampled bilinearly, so the speed gradient is only as smooth as the elevation raster.
  Smooth a noisy bathymetry first.

The legacy route uses 64-bit integer accumulation with 30 fractional bits. With several
periods or a varying boundary, accumulation uses 96 bits with 48 fractional bits for energy,
both direction moments, geometric density and shallow-boundary energy. The extended grid
side is limited to 131,072 cells. Even if all steps revisit the same cell, normalised bin
weights give a geometric density bound of `2^35` and an energy bound of `2^45`, with
headroom for rounding. The physical energy-to-density cap is 1024, independent of the step
budget. Read `output.status.overflow` to detect clipping beyond float32 roundoff at the cap.
Individual shares below half a fixed-point unit round to zero. Quantisation loss does not set
`output.status.overflow`. A deposit whose footprint reaches past the grid edge gives that part
to the edge cell. A step that leaves the grid deposits only the part inside. One invocation
traces one ray with at most `maximumSteps` steps.

**Whole-sea resolution.** On a flat, deep bed with a normally incident uniform boundary sea,
no corner deposit can exceed the incoming relative energy times `stepSize` times the largest
direction and period weights divided by `raysPerCell`. A sea below `2^-49` divided by that
coefficient rounds to zero in every deposit. For eight default period bins, sixteen equally
weighted coincident directions, eight rays per cell and a 1/16384-cell step, this lower bound
is about `1.24e-8` relative energy. The practical threshold can be higher because of bilinear
weights and oblique incidence. Changes in group speed can also change the receiving energy.
The CPU twin does not quantise individual deposits.

`computeWaveRefractionOnCPU` uses the same settings and boundary arrays and integrates in
float64. The Node specs check Snell's law, flux conservation, the frequency spectrum and nested
boundaries. The GPU specs compare beach, shoal and headland runs with the CPU reference.

### Waimea Bay validation

On the 512 × 512 Waimea Bay grid, GPU and CPU energy ratios agreed within `2e-4` at the
buoy across 12 trains. Grid-wide RMS differences were at most `1e-3` and validity matched in
every cell. Energy-ratio differences above the `5e-3` comparison tolerance occurred on the
shallow shelf.

At the buoy, about 15 km from Kahuku Point, the swell shadow widened to 20–40° through
refraction over the shelf. The corresponding Fresnel zone spans only a few degrees. A
half-plane estimate suggested that the omitted diffraction could add at most about 0.01
to the energy ratio in this case. Grid padding shifted buoy energy ratios by about 0.05 or
less in the ordinary comparisons. The one larger shift coincided with an artificial shelf
ridge created by replicating the eastern edge.

{/* parameters: GPUWaveRefraction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUWaveRefraction` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUWaveRefraction`.

- Packer: `getGPUWaveRefractionParameterValues(settings, grid)`, writes `GPU_WAVE_REFRACTION_PARAMETER_LENGTH` `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUWaveRefractionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `period` | `number` | Wave period in seconds. With multiple period bins this is the spectral peak period. |
| `directionFromDegrees` | `number` | Direction the waves come from on a uniform open boundary, in degrees clockwise from grid north (the convention of wave forecasts and buoys). Grid north is the direction of decreasing rows when the grid's rows advance south, and of increasing rows otherwise. |
| `spreadingExponent` (optional) | `number` | Exponent `s` of a `cos^2s` directional distribution about the mean direction. Omit it for a single direction. Long swell is narrow (25 to 75) and wind sea is broad (about 5). |
| `directionBinCount` (optional) | `number` | Must equal the contributor's compiled `directionBinCount`. Defaults to 1. |
| `directionWeighting` (optional) | `'centre' \| 'integrated'` | Weights from the bin centre or its integrated energy. Defaults to `'centre'`. |
| `periodBinCount` (optional) | `number` | Must equal the contributor's compiled `periodBinCount`. Defaults to 1. |
| `peakEnhancement` (optional) | `number` | JONSWAP peak enhancement from 1 (Pierson–Moskowitz) to 10. Defaults to 3.3. |
| `frequencyRange` (optional) | `readonly [number, number]` | Lower and upper frequency bounds as multiples of the peak frequency. Bounds must be distinct, straddle or touch the peak, and lie in [0.5, 2]. Defaults to [0.7, 1.5]. |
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

- Hasselmann, K. et al. (1973). Measurements of wind-wave growth and swell decay during the
  Joint North Sea Wave Project. [JONSWAP final report](https://airsea.ucsd.edu/wp-content/uploads/sites/10/2019/10/Jonswap-Hasselmann1973.pdf#page=45).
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
