# Depth-guided image dehazing

## `GPUImageHazeFit`

Import `GPUImageHazeFit` from `@luma-contributors/analysis/raster-analysis` and register it
with `graph.add(new GPUImageHazeFit({device, grid, image, range, parameters, output}))`.
The contributor fits airlight and extinction separately for red, green and blue, then
inverts the aerial-perspective model on the GPU.

Supply buffer-backed `float32` bands as `image.red`, `image.green`, `image.blue` and `range`
on one already-aligned grid. Each band can supply `validity`, `noDataValue`, `scale` and
`offset`. Raw missing samples, including NaN, are excluded before calibration. Calibrated
color must be linear and in [0, 1]. Calibrated range must be finite and nonnegative, with
zero denoting sky. Output pixels keep the input affine and pixel order.

### Fit and recovery

An optional uint32 `mask` limits the pixels used for the fit. `skyMask` gives preference to
a cohort of valid zero-range pixels. With insufficient support in that cohort, the fit uses
all eligible zero-range pixels. Airlight is the channelwise median of the sky samples at or
above the cohort's 40th-percentile luminance rank. A fixed-point luminance key uses weights
2126, 7152 and 722 with 49 fractional bits before division by 10000. Insufficient sky yields
airlight [0.62, 0.70, 0.80] and zero `skySampleCount`.

Positive-range samples enter 24 logarithmic distance bands after a four-neighbor log-range
edge test and optional square dilation. `depthEdgeRadius` accepts 0–8 pixels and defaults
to `min(8, max(1, round(3 * grid.width / 1024)))`. A zero `maximumLogRangeJump` disables
edge rejection. Each band must meet both the absolute population floor and the 0.2% relative
floor. The fit uses the inclusive 1st–9th percentile dark tail in each channel, taking the
ceiling of the lower rank and the floor of the upper rank. Each channel contributes its own
mean intensity and geometric-mean range, with a shared square-root population weight.

A fit needs at least three bands with dark-tail support in all channels, contrast above four
float32 epsilons relative to each channel's airlight, and at least one band per channel whose
transmission differs between the extinction bounds. The solver profiles dark radiance at 65
log-spaced extinction candidates per channel. It bisects the slope of an interior bracket
with a sign change and uses golden-section objective comparisons otherwise. A transmission
denominator at or below `1e-12` gives zero profiled dark radiance. Later rounds apply Cauchy
weights and a gray prior. Convergence compares relative extinction change and absolute
dark-radiance change. `maximumIterations` accepts 1–32 rounds and defaults to four.

Recovery uses `J = A + (I - A) / max(minimumTransmission, exp(-beta * distance))`. The fit
applies to all valid positive-range pixels, including pixels outside the fit mask or range
window. The output is unclipped and valid sky is copied through. Without a fit, valid sky
and airlight remain available and terrain RGB, extinction and dark radiance are NaN.

### Outputs and replay

| Output | Layout and meaning |
| --- | --- |
| `airlight` | Three float32 airlight values in RGB order, in linear intensity units. |
| `extinction` | Three float32 extinction values in RGB order, in inverse range units. |
| `dehazed` | One packed float32x3 row of recovered linear RGB per pixel. |
| `validity` | One uint32 per pixel. Zero marks missing input, invalid parameters or terrain without a fit. |
| `darkRadiance` | Optional three float32 fitted dark-radiance values in RGB order. |
| `skySampleCount` | Optional uint32 count of sky samples at or above the luminance cutoff, or zero on fallback. |
| `bandCount` | Optional uint32 count of distance bands with usable dark tails in all channels. |
| `status.complete` | One when the fit converged with measured airlight. |
| `status.approximation` | One because the fit summarizes samples into bands and uses a bounded search. |
| `status.iterationCount` | Number of robust rounds performed. |
| `status.converged` | One when the coefficient-change criterion was met. |
| `status.iterationLimitReached` | One when the fit used the full budget without convergence. The current fit is still published. |
| `status.invalidCount` | Number of source pixels with invalid RGB or range, independent of fit selection. |

Status views are optional one-row uint32 buffers. Use disjoint output bindings on buffers
separate from the inputs. Update buffer contents between submissions. The graph rewrites all
bound output words on replay. Invalid packed parameters set model coefficients and RGB to NaN,
clear validity, support counts and fit progress, and keep the source invalid count and
approximation flag available.

Use `getGPUImageHazeFitParameterValues(options)` to pack ten float32 words for per-frame
updates with `GPUParameterBuffer`. Each pair of range or extinction bounds must have distinct,
ascending float32 logarithms. Sample floors are integers in [1, 16777216]. Adjust distances
and inverse-distance settings together when changing units. Construction checks device buffer,
binding, workgroup and dispatch limits. The largest scratch binding is
`max(16 * grid.width * grid.height, 150528)` bytes.

The classical fit follows Rigi's free-extinction model. It accepts aligned rasters and
caller-supplied masks and performs the robust solve on the device.

{/* lens:GPUImageHazeFit */}

{/* parameters: GPUImageHazeFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImageHazeFit` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImageHazeFit`.

- Packer: `getGPUImageHazeFitParameterValues(options?)`, writes `GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH` `float32` values.

Parameter-buffer settings packed by `getGPUImageHazeFitParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumRange` (optional) | `number` | Inclusive lower edge of the logarithmic distance bands. Defaults to 200. |
| `maximumRange` (optional) | `number` | Exclusive upper edge of the logarithmic distance bands. Defaults to 150000. |
| `minimumTransmission` (optional) | `number` | Lower bound on transmission. One copies calibrated samples where recovery is valid. Defaults to 0.05. |
| `minimumExtinction` (optional) | `number` | Lower bound of extinction in inverse range units. Defaults to 1e-7. |
| `maximumExtinction` (optional) | `number` | Upper bound of extinction in inverse range units. Defaults to 1e-3. |
| `minimumSkyCount` (optional) | `number` | Minimum sky population before the brighter-sky filter. Defaults to 20. |
| `minimumBandCount` (optional) | `number` | Absolute minimum band population, in addition to Rigi's 0.2% rule. Defaults to 40. |
| `minimumTailCount` (optional) | `number` | Minimum selected dark-tail population per channel per band. Defaults to 5. |
| `maximumLogRangeJump` (optional) | `number` | Maximum log-range jump across a 4-neighbor edge. Zero disables the test. Defaults to 0.12. |
| `fitTolerance` (optional) | `number` | Relative extinction and absolute dark-radiance tolerance between rounds. Defaults to 1e-3. |

{/* /parameters */}
