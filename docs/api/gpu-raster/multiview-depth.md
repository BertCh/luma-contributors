# Multiview depth

## `GPUImageMultiviewDepth`

`GPUImageMultiviewDepth` uses Depth Anything 3 Small to estimate relative camera-space
depth, confidence and camera matrices jointly for RGB views of one scene. Inference
can use RGB alone or condition on known cameras. Import it from
`@luma-contributors/analysis/raster-analysis`. Depth and camera translations share
the model's relative scale. Metric use requires scene calibration.

| Prop | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | Common processed `width` and `height`. Each axis is 14–518 pixels, in multiples of 14. |
| `viewCount` | One to eight views in input order. |
| `image` | Red, green and blue buffer bands in order. Each packs `[viewCount, height, width]` as row-major `float32` in [0, 1], with identity scale and offset. Use an optional `uint32` validity plane per band, with zero for missing. |
| `weights.buffers` | Packed `float32` graph views in the order returned by `getMultiviewDepthWeightLayout`. |
| `weights.maximumShardBytes` | Packing limit used for the supplied shards. Defaults to 8 MiB. |
| `cameraConditioning` | Optional camera matrices, transform direction and per-view mask on the processed grid. See [Camera conditioning](#camera-conditioning). |
| `cameraPoseParameters` | Optional packed `float32` storage view with nine words per enabled camera for replay. Requires at least one enabled camera. |
| `referenceViewStrategy` | `'saddle-balanced'` by default. `'first'` always uses view zero. |
| `output.depth` | Positive relative camera-space Z, one `float32` per input pixel. |
| `output.confidence` | Model confidence `1 + exp(logit)`, one `float32` per input pixel. |
| `output.validity` | Optional `uint32` per input pixel. One for every pixel of a complete scene. |
| `output.extrinsics` | Row-major `float32 [viewCount, 3, 4]` matrices mapping world to OpenCV camera coordinates. |
| `output.intrinsics` | Row-major `float32 [viewCount, 3, 3]` matrices with focal lengths in pixels and the learned decoder’s half-integer-center principal point `(width / 2, height / 2)`. Subtract 0.5 from each principal coordinate before reusing this predicted calibration with integer-centered rasters. |
| `output.status.complete` | One `uint32`. One means usable depth and camera predictions for every supplied view. |

Prepare the common image grid before inference. The contributor applies ImageNet normalization
and preserves input view and row order in its pixel outputs. The ViT-S/14 encoder alternates
per-view and cross-view attention from zero-based block 4. The depth decoder combines features
from blocks 5, 7, 9 and 11. With at least three views,
`'saddle-balanced'` scores the class tokens entering zero-based block 3 and injects the
learned reference token at block 4. It uses view zero with one or two views.
`'first'` bypasses scoring.

Invalid RGB, unusable reference metrics or a nonfinite neural stage or unusable prediction
clear completeness and write NaN to all float outputs and zero to the optional validity
plane. Reference scoring requires finite metrics, nonzero directions and nonzero float32
norm and cosine divisors. The camera matrix destinations may share an allocation at disjoint
logical ranges. The depth, confidence, validity and completeness destinations require
disjoint aligned binding ranges.

Add the contributor with `graph.add(new GPUImageMultiviewDepth(props))`. Dimensions,
reference strategy, camera mask, shard layout and view topology are fixed at construction.
The caller can refresh RGB, validity, weights and any supplied `cameraPoseParameters`
contents before each submission. The contributor publishes status without readback.

{/* lens:GPUImageMultiviewDepth */}

## `GPUImageMultiviewDepthOperation`

Use the operation in a `GPUGraph` when inputs and outputs are named graph values.
Supply each RGB band as `{values: name, validity?: name}`, shard names in
`weights.buffers` and names for each destination, including the one-row
`output.status.complete`. The operation declares exact output formats and lengths
and lowers to the same contributor with one packed view per port.

## Camera conditioning

Pass `cameraConditioning` to either `GPUImageMultiviewDepth` or
`GPUImageMultiviewDepthOperation`. Use `getMultiviewDepthWeightLayout(maximumShardBytes, true)`
and `packMultiviewDepthSafetensors(bytes, maximumShardBytes, true)` to include the camera
encoder shards after the image-only shards. The third packer argument and second layout
argument, `includeCameraEncoder`, default to `false` for inference without camera metadata.
Supply the encoder shards whenever `cameraConditioning` is present, including an all-zero mask.

| Camera option | Contract |
| --- | --- |
| `intrinsics` | Flattened row-major `[viewCount, 3, 3]` zero-skew pinhole matrices in integer-centered pixels on the processed grid. Enabled matrices have positive focal lengths and homogeneous row `[0, 0, 1]`. Principal points may differ from the image center. The encoder derives vertical and horizontal fields of view from the focal lengths. |
| `extrinsics` | Flattened row-major `[viewCount, 3, 4]` rigid OpenCV transforms. For enabled views, squared row lengths, row dot products and determinant must be within `0.0001` of their expected values. |
| `extrinsicDirection` | `'world-to-camera'` or `'camera-to-world'`, with one direction for all enabled views. Defaults to `world-to-camera`. |
| `mask` | Optional uint32 entry per view. Omission enables every camera. A nonzero entry enables its matrices. Zero skips the matrix value checks for that view and retains the RGB view in depth and camera inference. |

Supply matrices as number arrays or `Float32Array`, and the mask as a number array or
`Uint32Array`. Construction snapshots the arrays and checks their full lengths. Enabled
matrix values and camera centers must be finite in float32. Supply poses in the frame
and scale in which the model should condition, and prepare all views on the same processed
grid. The limits are one to eight views and 14–518 pixels per axis in multiples of 14,
subject to device limits and the graph command budget.

To update poses or focal lengths on a compiled graph, initialize a caller-owned packed
`float32` storage view with `packMultiviewDepthCameraPoses(cameraConditioning, grid, viewCount)`.
Pass it as `cameraPoseParameters`. In the named operation, supply the view's graph value
name and pass `cameraConditioning` as CPU metadata. Each enabled view contributes nine
words in input order, with camera center XYZ, quaternion XYZW with nonnegative scalar
part, then vertical and horizontal fields of view in radians. The packer validates each enabled
camera and uses DA3's float32 square-root and first-maximum order for the quaternion.
For replay, keep the grid and enabled views fixed and write newly packed rows before
submission. With a pose view, every submission reads it. Otherwise the graph uses the
validated construction defaults.

When at least one camera is enabled, the four-block, 16-head camera encoder attends over
the enabled cameras and supplies their class tokens at zero-based backbone block 4.
Reference-view scoring is bypassed. Masked views use learned tokens, with view zero assigned
the learned reference token when it is masked. With an all-zero mask, the graph follows
the image-only reference strategy. The scene completeness word covers failures in the
camera encoder, depth and camera decoding. Returned intrinsics and world-to-camera
extrinsics are learned predictions in input view order, with centered output principal
points. Depth and translations retain the model's relative scale. DA3 API preprocessing,
similarity alignment and ray-derived pose recovery are separate from this graph.

## Camera conditioning from sparse reconstruction

`prepareMultiviewDepthCameras(reconstruction, imageIds, grid, translationScale = 1)`
maps [luma.gl](https://github.com/visgl/luma.gl) sparse camera estimates to the RGB
stack's view order. The upstream pinhole model uses half-integer pixel centers.
The adapter subtracts 0.5 from both principal coordinates, keeps the OpenCV
world-to-camera rotations and multiplies translations by the supplied positive scale.
Calibrate and match on the processed grid. If starting with integer-centered analysis
matches, add 0.5 to both pixel coordinates and both principal coordinates before estimation.

This runnable ES module projects synthetic landmarks into three cameras, registers
and refines the cameras, and prepares the CPU data for the depth graph. The fourth
image has no matches. Its RGB slot stays in the stack with a zero camera mask.

```js
import {estimateMultiViewReconstruction, refineSparseReconstruction} from '@luma.gl/graph/gpu-sfm';
import {prepareMultiviewDepthCameras} from '@luma-contributors/analysis/raster-analysis';

const grid = {width: 336, height: 252};
const cameras = ['first', 'second', 'third', 'absent'].map(imageId => ({
  imageId, intrinsics: [220, 224, 168, 126]
}));
const landmarks = Array.from({length: 32}, (_, row) => [
  Math.sin(row * 1.7), Math.cos(row * 2.3), 4 + Math.sin(row)
]);
const pixels = [0, 1, -0.5].map(center =>
  landmarks.map(([x, y, z]) => [168 + 220 * (x - center) / z, 126 + 224 * y / z])
);
const pairs = [1, 2].map(right => ({
  imageIds: ['first', cameras[right].imageId],
  matches: pixels[0].map((pixel, row) => [pixel, pixels[right][row]])
}));
const seed = estimateMultiViewReconstruction(cameras, pairs);
const {reconstruction} = refineSparseReconstruction(seed);
const imageIds = ['third', 'absent', 'second', 'first'];
const {cameraConditioning, cameraPoseValues} = prepareMultiviewDepthCameras(
  {...reconstruction, unregisteredImageIds: seed.unregisteredImageIds},
  imageIds,
  grid
);
console.log([...cameraConditioning.mask], cameraPoseValues.length); // [1, 0, 1, 1] 27
```

Pass `grid`, `viewCount: imageIds.length` and `cameraConditioning` to
`GPUImageMultiviewDepth` with the camera encoder weights. For replay, upload
`cameraPoseValues` to the optional `cameraPoseParameters` view. Only enabled views
contribute nine-word pose records. IDs must be unique. An ID missing from the
registered cameras must appear in `unregisteredImageIds` to avoid silently masking
a typo. The helper accepts a subset of a larger reconstruction.

Sparse estimation and refinement above run on the CPU. For real images,
`reconstructImages` performs matching on WebGPU and registration on the CPU.
`refineSparseReconstructionOnGPU` evaluates projection Jacobians on WebGPU and
solves the Schur system on the CPU. Keep these steps outside graph replay.
The initial reconstruction uses a unit seed baseline. Scale translations and
any landmarks used alongside them consistently when a physical baseline is known.
The depth model still predicts relative depth.

## Weights and resource limits

Use `packMultiviewDepthSafetensors(bytes, maximumShardBytes)` to validate and pack the
caller-supplied DA3-SMALL `model.safetensors`. It reads the required checkpoint tensor
names and shapes, accepts F32, F16 and BF16, and returns float32 shards. Additional
checkpoint tensors are allowed. Upload the shards in order as graph storage views.
`getMultiviewDepthWeightLayout(maximumShardBytes)` provides the tensor names, shapes,
shard indices and float offsets, plus the exact shard lengths.

The packer aligns tensors at 256-byte boundaries. Its shard ceiling is a multiple of
256 bytes and at most 1 GiB. Each tensor must fit its shard and the device's binding
limit. Shards, activations and dispatches are further bounded by the device's buffer,
storage alignment, binding and compute limits. Cross-view attention evaluates every key
in tiles and streams query stripes with summary bindings at most 32 MiB each. Its work
grows quadratically with the combined token count.

The upstream source and the DA3-SMALL checkpoint are Apache-2.0. The website uses
synthetic RGB and deterministic illustrative weights. Real inference requires the
checkpoint. [Upstream source](https://github.com/ByteDance-Seed/Depth-Anything-3)
· [DA3-SMALL model card](https://huggingface.co/depth-anything/DA3-SMALL)
· [Small configuration](https://huggingface.co/depth-anything/DA3-SMALL/blob/main/config.json)

## Numerical coverage

The [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.node.spec.ts)
covers weight packing, construction and graph lowering. The
[WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.spec.ts)
compares reduced-width illustrative tensors with a float64 reference, including
cross-view attention, both reference strategies and replay after an invalid input.

The [camera WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth-camera.spec.ts)
compares intermediate camera tokens and learned outputs with an independent reference using
known transforms and deterministic illustrative weights. It exercises pose replay on the same
graph, compares image-only output words with the pre-change path, and checks that the all-masked
fallback produces the same output words as the image-only path.

Numerical parity with the released checkpoint remains to be verified.

## `GPUTwoViewTriangulation`

`GPUTwoViewTriangulation` takes calibrated pinhole cameras and matched, undistorted
pixels. It triangulates matches from the first pair the caller accepts and compacts
eligible points into a sparse seed. Import it from `@luma-contributors/analysis/raster-analysis`
and add it with `graph.add(new GPUTwoViewTriangulation(props))`.

| Prop | Contract |
| --- | --- |
| `cameraCount`, `pairCount` | Zero to 65,536 rows each. |
| `matchCount`, `capacity` | Zero to 1,048,576 rows each. `capacity` bounds the compact seed. |
| `method` | Construction-time solver, `'midpoint'` (default) or `'dlt'` (normalized direct linear transformation). |
| `maximumIterations` | Construction-time integer sweep budget from 0 to 12, default 12. The DLT eigensolver uses this budget. |
| `intrinsics` | Nine row-major `float32` words per camera, with rows `[fx, skew, cx]`, `[0, fy, cy]` and `[0, 0, 1]`. Focal lengths are in [2^-16, 2^24] pixels. Skew and principal point magnitudes are at most 2^24 pixels. |
| `extrinsics` | Twelve row-major `float32` words per camera in `[R ∣ t]` order. Camera coordinates are `R * world + t`, with depth increasing along camera +Z. |
| `pairs` | One `uint32x4` per pair in caller priority order, `[leftCameraRow, rightCameraRow, firstMatch, matchCount]`. Camera rows must be distinct and in bounds. The half-open match range must fit the supplied match rows. |
| `mask` | One `uint32` per pair. The first nonzero word selects the pair on each submission. |
| `observations` | One `float32x4` per match, `[leftColumn, leftRow, rightColumn, rightRow]`. Pixel centers are at integer coordinates. Each undistorted coordinate has magnitude at most 2^24 pixels. |
| `featureIds` | One `uint32x2` per match with original left and right feature IDs. `0xffffffff` marks a missing ID. |
| `parameters` | Two `float32` words from `getGPUTwoViewTriangulationParameterValues`. The minimum parallax is in [0, π/2] radians and the maximum reprojection residual is finite and nonnegative, in pixels per view. Both thresholds are inclusive. |
| `spatialContext` | Optional planar context with the native metric. Use a common local Cartesian frame for both cameras. |
| `output` | Match-aligned diagnostics, a selected camera pair and a compact seed, as detailed below. |

A valid descriptor copies its left and right source camera rows and the original
intrinsic and extrinsic words, even when calibration or thresholds are unusable.
A malformed first accepted descriptor retains its pair row and withholds the seed.
Without an accepted pair, `cameraPair.pairRow` is `0xffffffff`. An unavailable
descriptor produces two `0xffffffff` camera rows and canonical NaN camera words.
The camera destinations hold one `uint32` pair row, one `uint32x2` camera row pair,
18 `float32` intrinsic words and 24 `float32` extrinsic words, in left/right order.

Both methods use the inverse of the supplied world-to-camera linear transform to
obtain camera origins and bearings. Rotations must be right-handed with squared row
norms and pairwise row dot products within `1e-3` of their ideal values. Pair admission
requires usable calibration and a finite nonzero baseline. Both methods report the acute
bearing angle when available and leave the point unavailable when its sine is at most `1e-6`.

Midpoint takes the center of the shortest segment joining the two calibrated supporting
lines. Pair admission and triangulation use the displacement between the computed world
centers, so the pair is unusable when those centers coincide in float32.

DLT uses inverse intrinsics, including skew correction, and solves in a frame centered
between the cameras and scaled by their Euclidean baseline length. It subtracts the
packed translations before applying the common inverse when rotations are equal. For
differing rotations it subtracts the computed world centers. Each camera translation
component must have magnitude at most `2^120` in DLT mode. An out-of-range pair with a
valid descriptor preserves the selected camera rows and original words, yields no seed,
leaves the match diagnostics unavailable and clears `complete`.

DLT applies one common scale to the four calibrated projection equations and uses the
smallest eigenvector of their `4 × 4` Gram matrix. The objective measures algebraic error
in calibrated coordinates. The eigensolver uses tolerance `1e-7`. To publish a point from
a converged solve, the gap between the two smallest eigenvalues must exceed `1e-4` times
the largest eigenvalue, with the smallest eigenvalue clamped to zero for the gap calculation. The unit
homogeneous solution must also have `abs(W) > 1e-5` before division by `W` and reconstruction
in the supplied world frame. On sweep exhaustion, DLT retains the last estimate if its
homogeneous scale and reconstructed world point are usable. Such rows have zero seed validity.

A second pass computes signed depths and Euclidean pixel residuals from the stored
float32 XYZ for both methods. Seed eligibility requires positive depth in both cameras,
sufficient parallax, finite residuals within the limit in both images and two present feature IDs.

| Diagnostic output | One row per input match |
| --- | --- |
| `points` | `float32x4` world coordinates `[X, Y, Z, 0]`. |
| `depths` | `float32x2` signed camera-space Z in left/right order. |
| `parallax` | `float32` acute angle in radians. |
| `reprojectionResiduals` | `float32x2` Euclidean pixel residuals in left/right order. |
| `validity` | `uint32` seed eligibility before compaction. |

Rows outside the selected range or with out-of-range observations have zero validity
and unavailable diagnostics. Unavailable float diagnostics use NaN, including XYZ
with the padding word kept at zero. Available diagnostics remain readable for matches
that fail the seed checks.

The compact seed has `capacity` rows per column. `seed.ids` (`uint32`) contains
original match rows, `seed.points` (`float32x4`) contains their XYZ and padding, and
`seed.sourceFeatureIds` (`uint32x2`) preserves the left and right feature IDs. Only
`[0, seed.status.count)` is defined. The GPU writes that prefix in increasing source
match order. The one-word `uint32` status views report `requiredCount` before capacity
clamping, `count` after clamping and `overflow` when rows were omitted. `complete` is one
when the pair and thresholds are usable, all eligible seeds fit, and no DLT solve exhausted
its budget. A usable pair may yield a complete empty seed.

The optional one-word `uint32` views `seed.status.iterationLimitReached` and
`seed.status.converged` are written on every submission when supplied. In DLT mode,
`iterationLimitReached` is one if any match exhausts the sweep budget, and `converged`
is one when the pair and thresholds are usable and no match exhausts the budget. This
includes usable pairs with empty match ranges. Midpoint writes zero to both optional
views. DLT tracks exhaustion in one graph-owned scratch word, so exhaustion clears
`complete` even when both optional views are omitted.

Counts, seed capacity and view topology are fixed at construction. Update cameras,
descriptors, masks, matches, IDs and thresholds between submissions. The largest
scratch binding is 36 MiB at the match cap. Device buffer, storage binding, alignment
and dispatch limits apply. Output ranges must be disjoint and aligned. Empty views
need a backing row for storage binding. XYZ uses the supplied cameras' translation
scale and frame. Choose a local origin to improve float32 conditioning.

The headless spec uses independent Float64 references for synthetic calibrated matches.
The midpoint reference uses QR. The DLT reference solves the homogeneous least-squares
system by one-sided SVD and includes nearly parallel bearings in the fixtures. The
contributor accepts supplied poses and correspondence rows. Relative-pose estimation,
depth priors, incremental or global registration, and bundle adjustment are separate stages.

{/* lens:GPUTwoViewTriangulation */}

{/* parameters: GPUTwoViewTriangulation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTwoViewTriangulation` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTwoViewTriangulation`.

- Packer: `getGPUTwoViewTriangulationParameterValues(parameters?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUTwoViewTriangulationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumParallax` (optional) | `number` | Minimum acute bearing angle in radians, inclusive. Defaults to one degree. |
| `maximumReprojectionResidual` (optional) | `number` | Maximum Euclidean pixel residual in each image, inclusive. Defaults to two pixels. |

{/* /parameters */}

## `GPUTwoViewTriangulationOperation`

Pass `TwoViewTriangulationOperationProps` to use this contributor in a `GPUGraph`.
Set `method` and `maximumIterations` at construction. Bind the seven packed inputs and
each diagnostic, `cameraPair`, `seed` and `seed.status` destination by graph value name.
The operation declares the same formats and lengths and lowers to the contributor.
Bind `count`, `requiredCount`, `overflow` and `complete` for every operation. You can
also bind `converged` and `iterationLimitReached` as one-word `uint32` destinations.
