# Depth-assisted frame odometry

## `GPUDepthOdometry`

Fits a rigid relative pose from matched pixel rows and their two aligned axial depths. Import
`GPUDepthOdometry` from `@luma-contributors/analysis/raster-analysis` and add the producer with
`graph.add(new GPUDepthOdometry(props))`. The graph writes its results into caller-owned views.

### Matched pixels and depth

Supply `first` and `second` with an image `grid`, packed `float32` pixel pairs in column, row order
and positive camera-space Z in a packed `float32` depth band. The first pixel center is at
`(0, 0)`. Each depth band uses identity calibration, with an optional packed `uint32` validity
mask. Leave `noDataValue` unset. Use common linear units and scale in both frames.
`spatialContext` may declare local linear units. Camera coordinates are native Euclidean,
with positive X right, Y down and Z forward.

`matches.leftRows` and `matches.rightRows` are packed `uint32` row IDs into the respective
coordinate columns. `matches.status.count` sets the live prefix. To use
[`GPUImageFeatureMatch`](./image-feature-match.md#gpuimagefeaturematch), pass its `output.matches`
and the two corresponding keypoint coordinate views. The producer reads the IDs and depth
values directly and leaves their bits unchanged.

Depth is sampled at the nearest pixel center. At an exact half-pixel tie it picks the
larger index. The pinhole lift uses the original fractional coordinates, so
`(X, Y, Z) = ((column - cx) * Z / fx, (row - cy) * Z / fy, Z)`. An invalid row ID, out-of-bounds
pixel lookup, masked texel or unusable depth excludes that match. Lifted components and input
depth are bounded by 10⁸ in magnitude.

Write the nine `float32` parameter words with `getGPUDepthOdometryParameterValues`. They hold
focal length X and Y and principal point X and Y for each camera, followed by the inlier radius
in depth units. Focal lengths range from 10⁻⁴ to 10⁸ pixels and principal points have magnitudes
up to 10⁸ pixels. Inlier radii range from 10⁻⁶ to 10⁸ in depth units. Graph construction fixes grid
sizes, view shapes and optional ports. Input view contents can change between submissions.

### Outputs and path composition

- `output.relativeTransform` maps points from the first camera into the second.
  `output.validity` flags a usable relative transform. `output.inlierCount` counts the matches
  within the radius of the published fit and is zero when the fit is unavailable.
- `output.path.transform` maps the path origin into the second camera. At the first step the
  first camera is the origin. To extend the path, pass the previous step's `output.path` as
  `previousPose`. Composition is `relativeTransform × previousPose.transform`. When
  replaying across submissions, carry the accepted path into distinct prior-pose storage.
  An invalid prior suppresses the path and drift while an independently valid local fit can
  still be published.
- Provide `knownPose` and `output.drift` together. The known pose maps the path origin
  into the current second camera. The two drift words are the distance between camera centers in depth
  units and the relative orientation angle in radians. Malformed known-pose contents suppress
  drift while an independently valid estimated path remains usable.

Each transform contains 12 `float32` words in row-major 3 × 4 `[R | translation]` order and
applies to column points. Path rotation checks use a Gram-matrix tolerance of 0.001 and require
a proper rotation. Accepted prior and known rotations are projected to proper rotations to
float32 precision, and composition corrects the result before publication. Pose translation
components are limited to magnitude 10¹² in depth units. Unavailable transforms and drift
are NaN and their one-word `uint32` validity flags are zero.

### Fit bounds and status

Each image axis and each keypoint or match capacity supports 1–4096. A maximum-sized packed
depth band or mask uses 64 MiB. The fit reuses the Horn quaternion solve from
[`GPUPointCloudICP`](../pointcloud-analysis.md#gpupointcloudicp). It fits all usable pairs,
trims by the 3D residual radius, refits once and checks support again against the published
transform. Each check requires at least four pairs and `abs(det(C)) / ||C||F³ > 1e-5 / (2√2)`
for centered cross-covariance `C`. The mean Frobenius norm also has a floor of 10⁻¹⁶ in
squared depth units. Planar and poorly conditioned support are withheld. Outliers can
prevent the initial approximate fit from finding a usable consensus.

- `status.complete` is one when the relative pose, path and any requested drift are valid
  for the supplied list.
- `status.approximation` is one whenever a relative fit is published.
- `status.invalidCount` counts live matches discarded during input checks. Residual outliers
  contribute to the fit decision independently.
- `status.inputIncomplete` is one when the match count exceeds capacity, a supplied
  `requiredCount` disagrees with `count`, a supplied `complete` is zero, or a supplied `overflow`
  or `candidateOverflow` is nonzero. This suppresses all poses and drift and zeroes
  `inlierCount` and `invalidCount`. With optional match evidence absent, results describe the
  supplied list only.

{/* lens:GPUDepthOdometry */}

{/* parameters: GPUDepthOdometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDepthOdometry` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDepthOdometry`.

- Packer: `getGPUDepthOdometryParameterValues(parameters)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUDepthOdometryParameterValues`:

| Field | Type | Description |
|---|---|---|
| `first` | `GPUDepthOdometryIntrinsics` | - |
| `second` | `GPUDepthOdometryIntrinsics` | - |
| `inlierRadius` (optional) | `number` | 3D residual threshold in the shared depth units. Defaults to 0.05. |

{/* /parameters */}
