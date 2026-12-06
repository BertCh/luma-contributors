# Camera geometry contracts

Share pinhole, distortion, pose and frame-stamp layouts across perception contributors.

Import the public API from `@luma-contributors/analysis/analysis-core`.

Camera axes are X right, Y down and Z forward. Lengths are in metres. Pixel centres are integer
coordinates, so a pixel at `i` covers `[i − 0.5, i + 0.5)` along each axis. Use `pixelCentreToEdge`
and `pixelEdgeToCentre` on each coordinate at format boundaries. Pack `[fx, fy, cx, cy]` with
`packGPUPinholeRecord` and use the separate `[k1, k2, p1, p2, k3]` record for Brown–Conrady
coefficients. The pinhole math assumes undistorted coordinates and positive axial Z.

Use `GPU_POSE_RECORD_LAYOUT` for the row-major float32 `[R | t]` record, and name ports for the
direction, such as `cameraToWorld`. `composePoseRecords(first, second)` applies `first` and then
`second`. CPU geometry uses float64 for intermediate and returned values. The packers encode float32
for upload. Include `GPU_CAMERA_GEOMETRY_WGSL` once in a shader and generate a loader for each named
storage binding. For example, `getGPUCameraRecordLoadWGSL('poses', 'pose')` adds
`load_poses(wordOffset)`. Pass the binding's element offset plus `row *
GPU_POSE_RECORD_LAYOUT.wordCount`. The same generator accepts `quaternionPose`, `pinhole` and
`brownConrady`. This approach avoids storage-pointer language extensions. [WGSL array types and
language extensions](https://www.w3.org/TR/WGSL/#array-types)

## `GPUPoseRecordConvert`

Add `new GPUPoseRecordConvert({mode, poseCount, records, output})` to a `GPUCommandGraph`.
`matrixToQuaternion` and `quaternionToMatrix` preserve the named mapping. The quaternion record is
`(qx, qy, qz, qw, tx, ty, tz)`. Matrix conversion chooses nonnegative `qw` and, for exact half
turns, the positive largest axis component, breaking ties in X, Y, Z order. `invert` maps from the
former target to the former source using `[Rᵀ | −Rᵀt]`. Each input and result translation component
of `invert` must have magnitude at most `MAXIMUM_GPU_POSE_INVERSION_TRANSLATION` (2^125 metres). The
input limit also gives standalone WGSL callers a bound for the inverse translation dot products.

The pose validator checks both the row and column Gram matrices against identity and the
determinant against +1. The tolerance is exactly
`1/500`, inclusive. The GPU resolves borderline Gram and determinant residuals using the exact
values encoded by the input matrix. The quaternion packer and
converter validate the same float32 words by truncating absolute components to multiples of 2^-24
and summing their squares exactly on that grid. The conversion itself uses the original components.
Rows that fail validation produce NaN record words and `invalidInput` (1). Usable rows report `ok`
(0). Empty batches declare zero commands.

### Frame stamps and availability

Frame stamps are `[indexLow, indexHigh, timestampLow, timestampHigh]`, with signed microseconds
encoded in two's complement. `packGPUFrameStamp` accepts safe integer numbers and full-width
bigints. Age uses frame-index differences. `GPU_CAMERA_AVAILABILITY` defines one uint32 availability
flag per camera. A stale frame requires explicit caller opt-in. `GPU_BACKGROUND_LABEL` is
`0xFFFFFFFF`, and slot 0 is valid. Box records keep the existing `GPU_OBJECT_BOX_RECORD_LAYOUT` in
the point-cloud family.
