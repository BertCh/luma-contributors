# Calibrated plane-sweep depth

## `GPUImagePlaneSweepDepth`

`GPUImagePlaneSweepDepth` estimates positive reference-camera Z by scoring
fronto-parallel depth hypotheses against calibrated source images. Import it from
`@luma-contributors/analysis/raster-analysis`. Depth uses the same units as the
camera translations.

| Prop | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | Common `width` and `height`, each from 1 through 2048 pixels. Integer coordinates are pixel centers. Columns increase rightward and rows downward. |
| `viewCount` | Two through eight undistorted pinhole images. View zero is the reference. |
| `planeCount` | Two through 64 uniformly spaced depth hypotheses, including both endpoints. The product of width, height and plane count is at most 2,097,152. |
| `minimumSupport` | Number of source views required for a valid match, from one through `viewCount - 1`. Defaults to two when two sources are available and one otherwise. |
| `image` | One packed `float32` luminance band in [0, 1], ordered by view, row and column. Optional packed `uint32` validity keeps each pixel with a nonzero mask word. Nonfinite and out-of-range luminance are excluded. Use identity scale and offset and express no-data through validity. |
| `intrinsics`, `extrinsics` | Row-major `float32 [viewCount, 3, 3]` pinhole intrinsics and `float32 [viewCount, 3, 4]` OpenCV world-to-camera transforms. Intrinsics have positive focal lengths, optional skew and bottom row `[0, 0, 1]`. |
| `spatialContext` | Defaults to the `planar` coordinate space with the `native` metric, the supported combination. Use a local origin to preserve relative camera motion in float32. |
| `parameters` | A three-word packed `float32` view containing `[minimumDepth, maximumDepth, maximumPhotometricError]`. Use the parameter packer and a caller-owned `GPUParameterBuffer` for replay. |
| `prior` | Optional reference-grid `float32` depth band with the same camera-Z scale, identity scale and offset, and optional `uint32` validity. Only an in-range valid prior can break a tie after photometric score and support. |
| `inputStatus.complete` | Optional one-word `uint32` input certificate. If supplied, the word must equal one for the sweep to publish a complete result. |
| `output` | Caller-owned output views. Use disjoint aligned writable ranges and buffers distinct from the inputs. |

The rotation check requires a positive determinant, column squared norms within
0.001 of one and pairwise column dot products within 0.001 of zero. Calibration
solves `R C = −t` with the inverse of each supplied pose rotation to recover
the camera centers. The relative ray map uses `R_source × inverse(R_reference)`.
A source supplies no depth evidence if the maximum absolute component of its
center difference is at most `16 × 2⁻²³` times the largest absolute component
of either pose translation, or if its projected translation is zero. Each
nonzero projected translation must stay finite componentwise when divided by
the minimum depth. The positive normal float32 depth interval starts at or
above `2⁻¹²⁶`, and every generated float32 depth must exceed its predecessor.

A 3 × 3 reference patch uses in-bounds valid samples and requires a valid center.
Each source patch requires positive projected Z and every bilinear tap with
positive weight to be in bounds and valid. Coordinates within
`4 × 2⁻²³ × max(1, |nearest integer|)` of an integer pixel center snap to that
center before masking and bounds checks. A source supports the hypothesis if
its mean absolute patch error is at or below `maximumPhotometricError`, which
defaults to 0.15. The score averages the `minimumSupport` lowest supporting
costs. Ties favor greater support, then the plane nearest to an eligible prior,
then the lower plane index.

| Output | Contract |
| --- | --- |
| `depth` | Reference-camera Z as `float32`, or NaN when unresolved. |
| `selectedPlane` | Zero-based hypothesis as `uint32`, or `0xffffffff` when unresolved. |
| `support` | `uint32` count of supporting source views, or zero when unresolved. |
| `ambiguity` | `float32` equal to one minus the cost gap to the best eligible plane at least two indices from the winner. An exact tie with such a rival gives one even if support or the prior decides the winner. With no such rival the value is zero. Unresolved pixels give NaN. |
| `validity` | One `uint32` per pixel. One means a plane met the support requirement and can include ambiguous matches. |
| `status.complete` | One `uint32`. One means the full discrete sweep completed, including any unresolved pixels. Invalid calibration or parameters, too few usable baselines or a failed input certificate clear the word and leave every pixel unresolved. |
| `status.approximation` | One `uint32`. One when the sweep completes, reflecting depth discretization. |

All five image outputs use the reference grid in row-major order. Add the
contributor with `graph.add(new GPUImagePlaneSweepDepth(props))`. Grid, view
count, plane count, minimum support and optional-port presence are fixed.
Camera matrices, image and prior contents, masks, parameters and input status
can be refreshed before each submission. Both status words are rewritten on
replay. The depth sweep uses four commands and at most seven storage bindings per
command. Geometry, scores and selection results use aligned ranges in a graph-owned
buffer. Score and support scratch occupies at most 16 MiB. Each range must fit the
device's storage binding limit, and the whole buffer must fit `maxBufferSize`. The
graph performs no internal readback.

Coarse depth spacing and the fixed fronto-parallel patch can reduce accuracy
on highly tilted surfaces and at depth boundaries. Weak or repeated texture
and changes to the photometric scale can reduce matching reliability. The GPU
spec includes synthetic cases for fronto-parallel and tilted planes with an
occluded view, using independent CPU reprojection and exhaustive scoring as
the oracle. Real-image comparison against COLMAP or OpenMVS remains open.

### Scene points and original pixels

Supply `output.points` with caller-owned `positions`, `pixelRows` and `validity`
views. Each packed view holds exactly `grid.width × grid.height` rows in
reference-grid order.

| View | Format | Row meaning |
| --- | --- | --- |
| `output.points.positions` | `float32x3` | Scene-frame XYZ in camera translation units, or three NaNs when invalid. Each row takes 12 bytes. |
| `output.points.pixelRows` | `uint32` | Zero-based `originalRow × sourceWidth + originalColumn`, including for masked and unresolved pixels. A crop outside the original image yields `0xffffffff` for every row. |
| `output.points.validity` | `uint32` | One for a selected depth with in-bounds lineage and inputs within the point numeric limits. Zero otherwise. |

Without a crop, lineage uses the reference grid's row-major indices. For a crop,
set `referenceImageWindow` to `{sourceWidth, sourceHeight, sourcePixelOrigin}`.
The original reference image must fit at most 4,294,967,295 pixels and enclose
the entire crop. Use a caller-owned packed `uint32` view of exactly two rows for
the origin. `getGPUImagePlaneSweepDepthSourcePixelOriginValues([column, row])`
packs the words for upload, including through a `GPUParameterBuffer`. The sweep
parameters still occupy three `float32` words. Subtract each view's own crop
origin from its principal point and retain its focal lengths and skew.

For each grid-local integer pixel center, the point pass solves the pinhole
equations for a ray with camera Z equal to one. For selected axial depth `z` and
the world-to-camera transform `R × point + t`, the scene point is
`inverse(R) × (z × ray − t)`. The inverse handles the same near-rigid rotations
accepted by the sweep. Point unprojection requires focal lengths in `[2^-20, 2^24]`
pixels and absolute skew, principal points, translation components and selected
depth at most `2^24`. Check point validity even when the depth is valid. A local
scene origin helps preserve float32 resolution.

The point pass uses the selected depth word and rewrites all three point views
on every submission. It adds one command with one invocation per pixel and six
storage bindings, or seven when the crop origin is bound. The views and original
image dimensions are fixed at construction. To replay a same-sized crop, update
the origin words, grid-local intrinsics and image contents together with any pose
or prior updates. An out-of-bounds origin invalidates point rows while leaving the
sweep outputs and status available.

{/* lens:GPUImagePlaneSweepDepth */}

{/* parameters: GPUImagePlaneSweepDepth generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImagePlaneSweepDepth` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImagePlaneSweepDepth`.

- Packer: `getGPUImagePlaneSweepDepthParameterValues(parameters)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUImagePlaneSweepDepthParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumDepth` | `number` | Positive minimum reference-camera Z, in the camera translation's units. |
| `maximumDepth` | `number` | Maximum reference-camera Z, strictly greater than minimumDepth in float32. |
| `maximumPhotometricError` (optional) | `number` | Inclusive cutoff for a source view's mean absolute difference in [0, 1]. Default 0.15. |

{/* /parameters */}

## `GPUImagePlaneSweepDepthOperation`

Use this form in a `GPUGraph` with named values. Supply the same construction
bounds. Pass `image` and any `prior` as `{values: name, validity?: name}`,
and provide names for calibration, parameters, optional input completeness and
all seven destinations. The operation declares the exact row counts and formats
above and lowers to the same GPU contributor.

For point output, pass graph value names in `output.points.positions`,
`output.points.pixelRows` and `output.points.validity`. The operation declares
these as `pointPositions`, `pointPixelRows` and `pointValidity`. If a crop is
supplied, pass the name of the packed origin view as
`referenceImageWindow.sourcePixelOrigin`, declared as the input `sourcePixelOrigin`.

For plane-sweep background, see [Collins, *A Space-Sweep Approach to True Multi-Image Matching*, CVPR 1996](https://publications.ri.cmu.edu/a-space-sweep-approach-to-true-multi-image-matching).
