# Depth scale consistency

Align monocular depth to a metric reference and smooth scale over time.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUDepthScaleConsistency`

Pass packed `GPURasterBufferBand<'float32'>` ports with default or identity calibration and source
validity for missing pixels. The model and output bands use the supplied row-major camera grid with
integer pixel centres. Reference samples must describe the same current camera rays using
camera-axis Z in metres. The camera convention is X right, Y down and Z forward. The operator
consumes already aligned samples. Use `reference.layout: 'raster'` for a co-registered full depth
buffer. Optional `reference.pixelRows` selects a subset of the full raster without copying it. Use
`layout: 'landmarks'` and one `pixelRows` index per packed metric depth for tracked samples. An
index is `row * width + column`. Repeated raster indices retain their individual weights in the
median votes and contribute one pixel to the unweighted support count. Packed landmarks use the
landmark row as their observation identity. Weights are per sample, default to one and are exact
integer units of caller-assigned confidence. Weight zero excludes a sample. Values outside 0–4095,
invalid masks, out-of-bounds pixel rows and invalid depth values exclude the sample and increment
`status.invalidCount`. Metric depth and scale-only model depth accept finite values from 1e-12
through 1e12. Affine mode accepts finite model values in [-1e12, 1e12]. Valid corrected pixels have
finite positive axial depth of at least 1e-12.

Supply exactly one model band. Use `depth` for model values in axial-depth space, or `inverseDepth`
for inverse-depth predictions. For `GPURasterMonocularDepth`, bind its relative inverse-depth output
to `inverseDepth` and set `estimateShift: true` to fit `1 / referenceDepth = scale * model + shift`.
The published depth is the reciprocal of the fitted value. A nonfinite, nonpositive or too small
denominator yields an invalid pixel. Shift is expressed in the fit domain, in depth units for axial
input or reciprocal depth units for inverse input.

For scale-only alignment, the observation is the lower weighted median of the log of the reference
value in the fit domain minus the log of the model value. The reference-to-model ratio must lie in
`[1e-6, 1e6]`, inclusive, before the log vote is used.
Equal scores keep input order and a half-weight tie selects the lower score. The prefix sum uses
integer arithmetic.

Affine mode evaluates each unordered pair of supplied rows once. Select up to 256 reference rows
spanning different depths, using `reference.pixelRows` for a larger raster. Each log-slope vote
receives the smaller endpoint weight. Opposite-sign or nearly coincident differences are excluded.
Each endpoint difference in the fit domain must be at least the larger of 1e-12 and 1e-5 times the
larger endpoint magnitude. The operator takes the lower weighted median slope and the lower weighted
median residual to classify raw inliers. It requires that after removing all inliers from any single
raster pixel or removing any one landmark row, a pair of the remaining inliers still supports the
slope. A pair supports the slope when its log slope differs from the raw log slope by at most twice
the inlier threshold. The operator refits the weighted median shift on the original inliers using
the smoothed slope.

`inlierCount` counts distinct raster pixels or landmark rows within the inclusive log-residual
cutoff before checking independent slope support or the minimum support count. Affine classification
and application also require `scale * model + shift` to be at least `2^-20 * max(abs(scale * model),
abs(shift))`. This limit withholds values for which cancellation can erase a small residual when the
intercept is stored in float32. Samples that fail this check are excluded from inlier support.
Affected pixels have NaN output and zero validity.

Create an imported four-word float32 state `[logScale, variance, shift, initialized]` with zeros.
Submit one execution per processed frame in queue order. Keep the same state for the sequence and
clear it before a new sequence or a change to the fit domain or estimation mode. The producer
declares the state update and all intermediate storage on the GPU. Share the state with one sequence
and owner. Write packed parameters on the queue before each submission using
`getGPUDepthScaleConsistencyParameterValues` and a caller-owned `GPUParameterBuffer`. The five
float32 words are process variance per source frame, measurement variance, inlier log threshold,
minimum inlier count, and `frameGap`. The defaults are 0.0001, 0.01, log(1.1), 3, and 1. Set
`frameGap` to the difference between the current source-frame index and the source-frame index of
the last filter update, including a prediction that advanced state. It accepts integers from 1
through 16,777,216, the largest contiguous exact float32 integer range. Use one for a fresh
uninitialized sequence. The first supported independent observation seeds log-scale and sets
variance to measurement variance. Omit `reference.propagated` for an independent metric anchor, or
use an optional one-word uint32 view with zero for independent and nonzero for propagated
references. Later frames predict with `Pprior = min(Pprevious + frameGap * Q, 1e6)`. A supported
measurement uses `K = Pprior / (Pprior + R)`, `logScale = previous + K * (observation - previous)`
and `variance = Pprior * R / (Pprior + R)` for an independent reference. A propagated reference can
adjust an initialized scale and shift with the same gain while retaining `variance = Pprior`. It
needs initialized state to supply its metric gauge. Variance is in squared natural-log units and
tracks uncertainty in absolute scale.

With insufficient support or a supplied reference completeness word other than one, initialized
state predicts with the previous scale and shift and increased variance. The output has validity one
and completeness zero. Before initialization, scalar correction values and depth are NaN with
validity zero. Invalid parameter words withhold the correction and leave state unchanged.
`status.inputIncomplete` is one when a supplied completeness word differs from one.
`status.approximation` is one for a usable affine result, which estimates slope and shift in
separate stages. `status.complete` certifies a fresh supported correction, including an accepted
propagated alignment, and a valid pose comparison when requested. Individual pixels have their own
validity. The optional drift report can be valid while the correction is predicting or unavailable.

### Composition with depth reprojection and odometry

Start with an independently metric keyframe depth (for example MoGe-2 in metric mode), metric
landmarks, or map-rendered depth. With a pose estimate available, project the previous corrected
depth into the current camera with
[`GPUDepthReprojection`](./depth-reprojection.md#gpudepthreprojection). Pass its current-camera
depth buffer and validity as the reference band and set `reference.propagated` to a nonzero word.
The Walkaround replay scale stage supplies this provenance for aligned prior depth. Use valid fresh
or reprojected depths appropriate for the scene. A caller can use age or tracking confidence to set
integer weights and mask holes or disocclusions. Supply any whole-reference completeness evidence
through `reference.status.complete`.

Pass `output.depth` and its validity directly as the current `GPUDepthOdometry` frame depth with
that frame's existing grid and tracked coordinates. Use the resulting `output.path` directly as
`estimatedWorldToCamera` and the matching known transform as `knownWorldToCamera` on a later
submission or in a graph where those two poses already exist independently of the scale update. The
drift node loads each packed shared `GPU_POSE_RECORD_LAYOUT` record from its GPU view, including a
view into a pose table at a nonzero word offset. For same-frame odometry computed from the newly
corrected depth, request drift through `GPUDepthOdometry`'s own optional drift port to keep the
graph acyclic. Pose drift reports Euclidean camera-center distance in metres and the relative
rotation angle in radians after normalizing both rotations with the shared quaternion conversion.
Each supplied pose uses the shared rigid-rotation tolerance and translation components bounded by
1e12 metres. Both poses need a common origin. Convert a camera-to-world record with the shared
`invertPoseRecord` helper before uploading it to `knownWorldToCamera`, or use the shared WGSL
inversion for a GPU-resident record. Pose data does not update the scale estimate. A
self-reprojected reference preserves the initial metric gauge and can inherit map or pose drift.
Absolute scale needs metric anchoring. Keyframe/pose-graph correction and loop closure remain
separate work.

{/* parameters: GPUDepthScaleConsistency generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDepthScaleConsistency` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDepthScaleConsistency`.

- Packer: `getGPUDepthScaleConsistencyParameterValues(parameters?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUDepthScaleConsistencyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `processNoise` (optional) | `number` | Log-scale process variance per source frame. Defaults to 0.0001. Range [0, 1]. |
| `measurementNoise` (optional) | `number` | Log-scale measurement variance. Defaults to 0.01. Range [1e-8, 1]. |
| `inlierLogThreshold` (optional) | `number` | Absolute natural-log residual inlier cutoff. Defaults to log(1.1). Range [1e-6, 4]. |
| `minimumInlierCount` (optional) | `number` | Minimum unweighted inlier support for an update. Defaults to 3. Raster references count unique pixels. |
| `frameGap` (optional) | `number` | Source frames elapsed since the previous filter update, including a prediction. Defaults to 1. |

{/* /parameters */}
