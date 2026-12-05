# Cross-view point queries

Project a source pixel into another view and classify visibility when target depth is available.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUCrossViewPointQuery`

Create caller-owned packed graph views. Set `firstGrid` and `secondGrid` to the image dimensions.
Supply `queryPixels` as `float32x2` in A, with integer pixel centres and columns increasing right
and rows increasing down. The sampleable footprint is `[-0.5, size - 0.5)` per axis. A nearest-texel
depth read resolves half ties toward the increasing index while the pinhole ray uses the original
fractional pixel.

Pass `firstDepth` and optional `secondDepth` as packed float32 buffer bands storing axial Z in
metres. The values and optional uint32 band validity each cover the full corresponding grid in
row-major order. Zero validity, nonfinite values and depth outside `(0, 2^60]` mark a sample
unavailable. Use identity band scale and offset and leave `noDataValue` unset. Cameras use +X right,
+Y down and +Z forward. The contributor accepts a native planar spatial context in metres with no
frame or datum and defaults to that context.

Supply `viewAToViewB` as the shared `GPU_POSE_RECORD_LAYOUT` record, 12 float32 words in row-major
`[R | t]` order. Translation is in metres and the record maps A camera coordinates into B camera
coordinates. The per-frame calibration pass uses the shared proper-rotation tolerance of 0.002 for
the row and column Gram matrices and determinant. Absolute translation components are at most
`2^60`. Optional one-row `viewAToViewBValidity` accepts the pose when its value is nonzero. Bind
`GPUDepthOdometry.output.relativeTransform` and `.validity` directly when fit against the same
aligned cameras and depth scale. For absolute camera-to-world poses, compose A-to-world followed by
the inverse of B-to-world. The shared camera geometry contract provides pose composition and
inversion plus GPU format conversion for quaternion pose records.

Use `getGPUCrossViewPointQueryParameterValues({first, second, relativeDepthTolerance})` with a
shared `GPUPinholeIntrinsics` object `{fx, fy, cx, cy}` for each view. The caller-owned float32
parameter view holds two consecutive `GPU_PINHOLE_RECORD_LAYOUT` records in A, B order, followed by
tolerance. Principal coordinates use integer pixel centres. Use the contract's `pixelCentreToEdge`
and `pixelEdgeToCentre` helpers at edge-origin boundaries. Focal lengths are within `[2^-16, 2^24]`
pixels and principal-coordinate magnitudes within `2^24` pixels. Tolerance is in `[0,1]` and
defaults to `0.02`. In B, a point is hidden when its axial depth exceeds observed depth by strictly
more than the tolerance times observed B depth. A point in front of the observed surface passes the
occlusion test. Raster depth holes yield unavailable visibility. Pixels near depth discontinuities
and comparison thresholds depend on nearest-texel sampling and float32 precision.

With identity rotation and zero axial translation, each axis with matching focal length and
principal coordinate and zero translation along that axis preserves its original pixel coordinate
exactly. When both axes are unchanged, the result preserves the input axial depth as well. The
general projection accepts normal positive B depth starting at `2^-126` and absolute focal-scaled
offsets of at most `2^127` from B's principal point on each axis. A positive evaluated depth below
that floor or a projected offset beyond the cap reports `invalidInput` with NaN pixels. If the
device flushes a subnormal depth to zero, the row reports `outsideImage` as for other nonpositive
depths.

When B depth includes propagated samples, supply `secondDepthPropagatedFraction` with
`secondDepth.validity` to require current observations. Both are packed B-grid views. The
contributor builds a GPU mask that admits only nonzero validity with zero propagated fraction. This
takes one additional pass and one scratch uint32 per B texel. A rejected in-image texel leaves the
projected pixel available and returns `unavailable`. In the `GPUDepthReprojection` composition, use
its `depth` and `validity` as the B band and its `propagatedFraction` as this port. Fresh
observations have fraction zero, splats and filled holes have fraction one, and missing samples have
zero validity. A direct splat can have `pixelStatus = valid` and still be propagated.

Add the contributor to a `GPUCommandGraph` and keep its caller-owned outputs resident. Use
`GPUCrossViewPointQueryOperation` for logical `GPUGraph` values, including the explicit query count.
All views are per-frame data. Grid sizes, view shapes, topology and band metadata are fixed at
construction.

| Destination | Packed layout and meaning |
| --- | --- |
| `output.pixels` | One `float32x2` B pixel per query. Finite projections survive missing B depth, occlusion and out-of-image projections. An unavailable projection is two NaNs. |
| `output.rowStatus` | One uint32 code per query. Decode with `GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS`. `unavailable = 0`, `visible = 1`, `hidden = 2`, `outsideImage = 3`, `predicted = 4`, `invalidInput = 5`. Nonpositive B axial Z produces `outsideImage` with no pixel. `unavailable` covers missing usable depth. `invalidInput` covers rejected calibration, nonfinite A coordinates and nonrepresentable B projections. |
| `output.epipolarLines` | Required exactly when B depth is absent. One `float32x3` line `(a,b,c)` per query with `a*x + b*y + c = 0` and `hypot(a,b) = 1`. Either overall sign represents the same line. Available for in-image A queries even without usable A depth. Zero baseline, a query at the epipole and degenerate or numerically unrepresentable lines produce three NaNs. The cross product of max-norm-scaled baseline and ray must have max norm at least `1e-6`. |
| `output.status.complete` | One uint32. One certifies accepted calibration and a classification for each query, including rows with missing evidence. |
| `output.status.approximation` | One uint32. One on accepted frames to identify the nearest-texel depth sampling model. |

### Cross-view correspondence when depth is missing

1. With calibrated pose and both depth bands, run the depth-tested query. Preserve `hidden`, `outsideImage` and `visible` as geometric outcomes.
2. With calibrated pose and A depth only, run the prediction route. Use a `predicted` pixel as a geometry estimate. If A depth is missing, an available epipolar line still constrains the search. To use [`GPUEpipolarFeatureSearch`](./epipolar-feature-search.md#gpuepipolarfeaturesearch), retain a separate original-to-processed transform `T_A` and `T_B` for each encoder image. They act on homogeneous pixel-centre coordinates. For a centre-aligned resize, each axis maps as `processed = scale * (original + 0.5) - 0.5`, where `scale = processedSize / originalSize`. A resize from 640 columns to 320 maps original column 400 to 199.75. Include the actual crop and padding offsets when present. For a preprocessor affine given as `originalEdge = scale * processedEdge + offset`, use `processed = (original + 0.5 - offset) / scale - 0.5`.
3. Use `query_A' = T_A * query_A` and process the camera matrices as `K_A' = T_A * K_A` and `K_B' = T_B * K_B` with the same pose. A fundamental matrix in original pixels transforms as `F' = T_B^-T * F * T_A^-1`. Use the processed calibration or `F'` to let the search derive lines. Alternatively, transform each available original B line as `line_B' = T_B^-T * line_B` and supply the transformed rows to the search's `epipolarLines` port with `getGPUEpipolarFeatureSearchLineParameterValues`. Preserve the missing-line sentinel. With unknown pose, a caller-supplied original-pixel fundamental matrix can follow the same conversion.
4. Route finite rows inside the original A geometry footprint and the applicable processed A domain. Calibration and fundamental-matrix mode use the pixel-centre rectangle `[0, processedWidthA - 1] × [0, processedHeightA - 1]`. Supplied-line mode uses `[-0.5, processedSizeA - 0.5)` per axis. Also respect encoder content bounds where padding exists and use patch validity to exclude padded support. An outer half-texel row such as `xA = -0.25` can retain a geometry result. If it maps outside the chosen processed domain, leave fallback unavailable. Submitting it there would yield `noFeature`.
5. On the GPU, gather the eligible processed A pixels, any corresponding transformed line rows, and their original uint32 query row indices. Search in batches of at most 65,536 rows. For 65,537 eligible rows, submit batches of 65,536 and one. For finite winning B pixels, use `T_B^-1` to recover the original B coordinates before scattering each result through its saved row index. Preserve feature score, ambiguity and status with the fallback result. Publish geometric visibility only where the B depth test had usable evidence.

For a GPU-estimated `viewAToViewB`, use the supplied-line route to keep the pose on the GPU. With
the same geometry and processed pixel grids, bind `GPUCrossViewPointQuery.output.epipolarLines`
directly. For different grids, apply the B line transform on the GPU before binding the lines to the
search.

{/* parameters: GPUCrossViewPointQuery generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUCrossViewPointQuery` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUCrossViewPointQuery`.

- Packer: `getGPUCrossViewPointQueryParameterValues(parameters)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUCrossViewPointQueryParameterValues`:

| Field | Type | Description |
|---|---|---|
| `first` | `Readonly<{ fx: number; fy: number; cx: number; cy: number; }>` | - |
| `second` | `Readonly<{ fx: number; fy: number; cx: number; cy: number; }>` | - |
| `relativeDepthTolerance` (optional) | `number` | Allowed excess axial Z as a fraction of measured B depth, in [0, 1]. Defaults to 0.02. |

{/* /parameters */}

## `GPUCrossViewPointQueryOperation`

Use the named operation in a `GPUGraph` to resolve the depth bands, query pixels, pose and parameter
views. Bind the pixel and row-status destinations, the completeness and approximation outputs, and
the optional epipolar-line output when using the route without destination depth.
