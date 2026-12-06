# Depth unprojection

Lift calibrated depth pixels to XYZ and retain raster row lineage.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUDepthUnprojection`

Use this contributor for standalone calibrated rasters, including Euclidean range, relative depth,
distortion, and aligned attributes. It shares the stable pinhole-ray shader with the splat family.
`GPUSplatDepthToPointCloud` operates on the splat camera contract and also supports compact output.
The plane-sweep XYZ pass lifts its selected depth hypotheses and retains the original reference
image's pixel lineage.

Bind the shared float32 `intrinsics` view in `[fx, fy, cx, cy]` order. Bind optional `distortion` in
`[k1, k2, p1, p2, k3]` order and optional `cameraToWorld` as a row-major 3 by 4 `[R | t]` matrix
from camera to world. Defaults are an undistorted pinhole and identity pose. Camera axes point
right, down and forward. Pixel (0, 0) is the top-left centre. Convert an edge-origin principal point
with the shared `pixelEdgeToCentre` helper at the camera boundary before binding the record. The
graph reads these records in place and stages one small internal calibration record on the GPU each
submission.

The optional `unprojectionParameters` view is a separate four-word extension `[skew, depthScale,
depthShift, distortionTolerance]`, packed by `getGPUDepthUnprojectionOptionsValues`. The defaults
are zero skew, identity depth mapping and a normalized residual tolerance of 1e-5. Use
`getGPUDepthUnprojectionLegacyParameterValues` for the legacy 25-word `parameters` binding, which
accepts row-major K with skew or the shared four-word pinhole. The old
`getGPUDepthUnprojectionParameterValues` name remains an alias for that adapter. Choose one camera
layout when declaring the graph.

Supply exactly one float32 raster buffer band at identity band scale and offset. Use `depth` for
axial Z in metres or `range` for Euclidean distance in metres. The `relativeDepth` band uses the
supplied affine map `depthScale * relativeDepth + depthShift` to obtain axial Z in metres. The
optional `depthKind` must match the named raster port. Use the band's uint32 validity for no-data.
Pose translation and world XYZ are in metres. A declared `spatialContext` must be compatible with a
Cartesian metre frame.

Allocate exactly `ceil(width / stride) * ceil(height / stride)` packed output rows. Sampling starts
at column and row zero. Each output row retains the original raster's linear index in
`output.pixelRows`, including holes. Use `output.positions` and `output.validity` as the positions
and mask of `GPUPointCloudCoordinateViews`. Optional RGBA is gathered from the same source pixel.
Optional supplied normals are rotated as directions and normalized. A hole has three NaNs in XYZ and
zero in validity. Budget exhaustion instead keeps the estimate with the smallest forward residual
among the checked iterates, with validity zero. Use the validity mask when passing positions to
point-cloud operations. Missing attributes are zero-filled with zero in their optional validity
views. A missing attribute leaves point validity unchanged.

With nonzero Brown-Conrady coefficients, the operator tests a forward reprojection residual after
starting from the distorted coordinate and after each allowed update. Each tested coordinate must
lie in a certified disk about the optical axis. At radius `r`, the lower bound on the smallest
Brown-Conrady Jacobian eigenvalue is `1 - sum((2i + 1) max(-k_i, 0) r^(2i)) - 6 (abs(p1) + abs(p2))
r`. The bound must be at least `2^-12`, which ensures strict monotonicity throughout that disk. This
conservative domain can exclude rays whose inverse could be found by a different solver. Usable
normal magnitudes span `[2^-60, 2^60]`, interpreted as bounds on the largest absolute component.
Calibrated depth spans `[2^-126, 2^48]`, focal lengths span `[2^-16, 2^20]`, and principal, skew and
translation magnitudes are bounded by `2^20`, `2^20` and `2^48`, respectively. Both calibration
forms use the shared pose rigidity tolerance of 0.002 on row and column Gram matrices and the
determinant. The resident GPU check compares borderline residuals of the encoded matrix
against the exact inclusive `1/500` cutoff. Distortion coefficient magnitudes are
bounded by 4, the normalized coordinate limit is 8 per axis, the minimum radial factor is `2^-12`
and the normalized residual tolerance spans `[2^-20, 2^-4]`. Relative input magnitudes are bounded
by `2^96`, and the scale and shift magnitudes by `2^24`. Relative scale-shift and near-cancelling
skew use integer dyadic sums of products. A nonzero pinhole numerator whose component would become
zero or subnormal when the ray is scaled to a common exponent produces an unresolved hole and clears
completeness. Float32 world precision depends on the pose translation and coordinate magnitude. Use
a local origin for fine geometry at a large world offset.

Pass exactly one in an optional `inputComplete` certificate to enable lifting. An invalid frame
clears the output status and writes holes with preserved pixel indices. On an accepted frame,
`status.complete` and `status.converged` certify that all sampled usable depths passed the ray
conditioning check and the lens inverse where required. They allow no-data holes.
`status.approximation` identifies the iterative lens model. `status.iterationLimitReached` indicates
an exhausted ray produced an uncertified estimate. The outputs and status are rewritten on each
submission.

Grid, stride, depth kind, iteration budget, spatial frame and optional port layout are fixed for the
graph. Depth, calibration, pose, masks and attributes can be updated in their views between
submissions. Run with `graph.add(new GPUDepthUnprojection(props))`, or connect named values with
`GPUDepthUnprojectionOperation`.

{/* parameters: GPUDepthUnprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDepthUnprojection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDepthUnprojection`.

- Packer: `getGPUDepthUnprojectionLegacyParameterValues(parameters)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUDepthUnprojectionLegacyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `intrinsics` | `ArrayLike<number>` | Shared four-word zero-skew pinhole or row-major 3 by 3 K, in integer-centered pixels. |
| `cameraToWorld` (optional) | `ArrayLike<number>` | Row-major 3 by 4 rigid camera-to-world [R \| t]. Defaults to the identity. |
| `depthScale` (optional) | `number` | Relative mode only. Finite nonzero scale, default 1. |
| `depthShift` (optional) | `number` | Relative mode only. Added after scaling to obtain camera Z, default 0. |
| `distortion` (optional) | `{ radial?: readonly [number, number, number]; tangential?: readonly [number, number]; tolerance?: number; }` | Brown-Conrady coefficients in normalized, distorted camera coordinates. |

{/* /parameters */}

## `GPUDepthUnprojectionOperation`

Use the named operation in a `GPUGraph` to resolve the same depth and camera inputs and packed
output views. Choose the shared GPU camera records or the named legacy packed camera view when
declaring the operation.
