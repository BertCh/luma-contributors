# Depth reprojection

Carry axial depth between calibrated frames with coverage status and age.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUDepthReprojection`

Add the producer with `graph.add(new GPUDepthReprojection(props))`. Both cameras use zero-based
integer pixel centers, +X right, +Y down and +Z forward. Supply calibrated axial depth in metres and
a rigid 3×4 transform in row-major order with translation in metres. The transform maps
previous-camera points into the current camera. `GPUDepthOdometry.output.relativeTransform` and its
`validity` can be passed directly as `previousToCurrent` and `previousToCurrentValidity` when both
operators use the same frames and units.

Pack `parameters` with `getGPUDepthReprojectionParameterValues`. Supply the shared
`GPUPinholeIntrinsics` shape `{fx, fy, cx, cy}` for each camera. The packed order is the previous
pinhole record, the current pinhole record, and the absolute source axial-depth discontinuity
threshold in metres. The threshold defaults to 0.1. The packer accepts `pixelOrigin: 'pixel-edge'`
when both principal points are edge-based and converts them before packing. The default is
`'pixel-centre'`, and every GPU record uses integer centres.

For video-sized depth derived from a crop or resize, use
[`getGPUVideoFrameTensorIntrinsics`](./video-frame-tensor.md#gpuvideoframetensor) to apply the
edge-origin crop affine and obtain the tensor's integer-centre calibration. Pass that calibration
with the default origin and use the corresponding tensor dimensions for the depth grid. Compute
`frameGap` from the two source frame indices carried by the shared frame stamps.

`outputGrid` defaults to `grid` and `fillRadius` defaults to zero. Grids, fill radius and optional
ports are fixed for the command graph. View contents can change on every submission. Reuse graph
storage and keep previous and current views in distinct buffers within a dispatch.

Each usable source sample unprojects to `((column - principalX) * Z / focalX, (row - principalY) * Z
/ focalY, Z)`. After the rigid transform, a usable target Z splats to one nearest pixel. The shader
locates the integer bin with the ordinary projection and compares against the half-pixel boundary in
camera numerator units. This preserves subpixel displacement that would disappear when adding the
current principal point. Equal numerators round toward increasing column or row. An unsigned atomic
minimum on the positive binary32 depth key finds the nearest transformed Z. A second pass chooses
the lowest source row-major index among equal keys.

The supported float32 focal range is `[2^-16, 2^16]` pixels. Packed principal point magnitude is at
most `2^16` pixels. Previous, transformed and fresh axial depth are in `[2^-32, 2^32]` metres, and
translation magnitude is at most `2^32` metres per component. Once per submission the GPU checks
that the pose rotation's row and column Gram matrices match the identity and its determinant matches
+1 within the shared tolerance of 0.002. A supplied `previousToCurrentValidity` word authorizes
propagation only at the shared available value of one. The edge calculation uses projected
coordinates within ±1,048,576 pixels. The calibration packer enforces the intrinsics ranges.
Unsupported raw camera parameters suppress propagation, and depths outside the supported interval
are unavailable.

| `pixelStatus` | Meaning |
| --- | --- |
| 0 `valid` | A direct splat or a usable fresh observation |
| 1 `hole` | No original splat or disocclusion evidence and the source camera may have covered this ray. Unusable camera data also yields holes. A filled hole retains this code and has validity one. |
| 2 `disocclusion` | Empty and on the clipped gap between near and far projections of a source boundary ray where translation opens a depth edge above the threshold |
| 3 `outside` | Empty and the current ray is excluded from the previous image frustum over the supported depth interval |

These codes describe raster coverage and provenance. Visibility callers use their own named
visibility enumerations. Use the separate `validity` band to test whether a depth is available.

Outside coverage uses camera geometry independently of missing measurements. Coincident camera
centers use the rotated ray and half-open source pixel bounds. Translated rays use a conservative
frustum intersection with closed planes. Uncertain overlap remains eligible for hole fill.

The disocclusion estimate projects both adjacent source depths at the midpoint ray and uses the
projected far-side tangent to distinguish opening from closing. Projected segments can begin or end
off-image. Published `GPUCompaction` gathers opening edges for indirect rasterization using one
64-lane workgroup per active source pixel. Lanes cover the full in-frame span, up to 64 samples per
lane per edge. A direct splat takes priority over a gap mark. An optional scalar `approximation`
records the sampled classification on every submission. Hole fill uses a circular neighborhood,
chooses the nearest direct splat with current row-major tie order, and keeps the hole code. It
leaves outside and disoccluded pixels untouched.

Usable fresh depth overrides every propagation code and sets age and propagated fraction to zero.
Write the current frame index minus the previous input's frame index to the one-word `uint32`
`frameGap` view before each submission. A propagated or filled sample has fraction one and age equal
to the donor's previous age plus `frameGap`, saturating at `0xfffffffe`. Omitting previous ages
gives initial age zero. Missing outputs contain NaN depth, zero validity, `0xffffffff` age and
fraction zero. A raw zero `frameGap`, invalid camera calibration, or an unusable pose suppresses
propagation and preserves the fresh-depth override. Supported geometry uses an undistorted pinhole
camera and assumes a static scene.

{/* parameters: GPUDepthReprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDepthReprojection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDepthReprojection`.

- Packer: `getGPUDepthReprojectionParameterValues(parameters)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUDepthReprojectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `previous` | `Readonly<{ fx: number; fy: number; cx: number; cy: number; }>` | - |
| `current` | `Readonly<{ fx: number; fy: number; cx: number; cy: number; }>` | - |
| `pixelOrigin` (optional) | `'pixel-centre' \| 'pixel-edge'` | Origin of both supplied principal points. Defaults to integer centres at (0, 0). |
| `depthDiscontinuityThreshold` (optional) | `number` | Strict absolute axial-depth jump in metres used to mark exposed gaps. Defaults to 0.1. |

{/* /parameters */}

## `GPUDepthReprojectionOperation`

Use the named operation in a `GPUGraph` to bind the previous depth, frame gap, pose and parameters,
along with any fresh depth and optional validity inputs. Its outputs include depth, validity, age,
pixel status and propagated fraction.
