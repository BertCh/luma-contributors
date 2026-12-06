# Bird’s-eye-view fusion

Fuse camera depth and optional semantics into observed occupancy and traversal costs.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUBirdsEyeViewFusion`

Add the producer to a `GPUCommandGraph` after the cameras’ depth and probability producers. Allocate
all outputs on that graph before construction. Writable views must have disjoint aligned binding
ranges even when separate graph handles wrap the same native buffer. Use the caller’s packed `float32` axial depth in
metres. Depth values are already calibrated and no-data is represented via the band validity. Zero
validity excludes a pixel. An admitted nonfinite or nonpositive depth or an unrepresentable
projected return increments `status.invalidCount`.

For expected dropouts, bind a one-row `uint32` view as each camera's optional `availability`. The
shared value one admits the camera. Zero skips the slot before reading its certificate or
calibration, and other values are treated as unavailable. An omitted view admits that camera on
every submission. A one-row view of the rig selection mask packed by
`getGPUCameraRigFramesParameterValues` can serve directly as the availability input for the
corresponding slot. For camera index `i`, use a view of length one at `mask.byteOffset + i *
mask.byteStride` on the same buffer. The synchronizer defaults to fresh frames and offers explicit
stale reuse. Use the selection mask to express expected absence and the admitted camera's own
`inputComplete` to report failures of its supplied depth or class probabilities.

Bind each camera's `intrinsics` and `cameraToRig` as separate packed `float32` views. Use the shared
`[fx, fy, cx, cy]` pinhole record and row-major 3 × 4 pose record. Bind the rig-to-world transform
as `rigToWorld` using the same pose layout. A one-record subview of the calibrator's packed
`output.cameraToRig` binds directly. Use `packGPUPinholeRecord` and `packGPUPoseRecord` for host
calibration. The shared `cameraToRig` and `rigToWorld` matrices use the inclusive `1/500` bound
on encoded Gram and determinant residuals.
The top-left pixel centre is `(0, 0)`, and calibrated images are rectified and zero-skew. Rotate the
camera displacement first into the rig and then into world axes, and add the world camera centre
once.

The legacy `cameraParameters` record is packed as `[fx, fy, cx, cy, ...cameraToRig]` and uses the
`rigPose` port. Legacy inputs use a Gram bound of 1/1000 per component.

`getGPUBirdsEyeViewFusionParameterValues` takes an area raster as `settings.grid` with a world-XY
affine `[cellSize, 0, originX, 0, cellSize, originY]`. Its dimensions must match the fixed
construction grid. Use `getGPUBirdsEyeViewFusionRasterGrid(dimensions, {origin, cellSize})` to
build metadata at the same float32 precision as fusion. The packer writes the float32 bits of
`[originX, originY, cellSize, minimumHeight, maximumHeight]` followed by a legacy ordinal word and
reset flag. Cell size and focal lengths must be positive normal float32. The height band is
closed with distinct endpoints. Pixel dimensions, grid dimensions, class count, camera order,
view bindings and optional port presence are fixed at construction. Edit the supplied views for
each replay.

For shared history, bind `frameStamp` to the rig submission's four-word stamp. The layout is
frame-index low/high followed by signed timestamp low/high in integer microseconds. Supply imported
`lastSeenFrameStamp` (four packed words per cell) and `lastSeenValidity` (one uint32 per cell).
Initialize validity to zero or request reset on the first frame. Covered cells retain the stamp with
the greatest unsigned 64-bit index. Equal indices retain the first stored stamp. Frame indices and
timestamps refer to the fused rig submission. A caller can pack the rig reference tick with
`packGPUFrameStamp`. The separate capture stamps published per camera describe those captures. For
legacy `lastSeenFrame`, supply the frame ordinal in [0, 0xfffffffe] to the settings packer, and
initialize history to `0xffffffff` or request reset. Reset history when changing placement or
restarting frame indices.

The first visible return contributes +1 log odds if its Z is in the obstacle band. A ray contributes
−0.5 in each distinct grid cell whose height-band prism is traversed for a positive interval before
the return. The ray's own obstacle-return cell gets one hit and zero free votes. Corner-only
intersections contribute zero. A ray on a horizontal grid plane belongs to the cell covering that
plane on its lower face. XY clipping follows the half-open lattice. The GPU compares grid-plane
crossing order exactly for the projected float32 endpoints. Integer counts are independent of
scheduling. Subtract free from hit evidence, clamp once at ±4, and store an integer in units of
1/1024. An observed balance has zero odds and validity one. An unobserved cell has zero odds and
validity zero.

Maximum height uses all in-grid returns, including floor and overhead. It is NaN in a cell without a
return. Probability vectors must be finite and in [0, 1], with the sum of their float32 components
in the inclusive range [99/100, 101/100]. A float32 sum decides clear cases. An exact comparison
resolves either tolerance boundary. Per-component masses are rounded to 1/1024 with half units
rounded up, summed across returns and divided by the total cell mass. Pixels without a probability
port or usable distribution contribute only geometry. A malformed in-grid probability vector
increments `invalidCount` once. A cell with no probability support has NaN class values.
Probabilities use pixel-major input and cell-major output, both with contiguous class components.
Each camera with a return or free-space vote sets its coverage bit. `coverageCount` is the
population count of that mask. Occupancy validity, return height, semantic support and visibility
can differ. The only persistent output is last-seen history.

`status.complete` is one after every usable ray and semantic observation from admitted cameras has
been processed with zero invalid data, zero invalid parameters and each supplied certificate for an
admitted camera equal to one. `status.approximation` reports when quantization or normalization
changes an accepted distribution. Completeness certifies the documented quantized result. A rejected
calibration or incomplete certificate from an admitted camera skips that camera and clears
completeness. A valid frame with no available cameras publishes a complete empty snapshot with no
routable cells and retains last-seen history unless reset. A bad global pose or settings produce
empty current-frame results and preserve history, even when the submitted settings requested reset.
Usable subsets remain available for inspection. All status words are rewritten each replay.

For routing, use the same area raster metadata supplied to the fusion packer. Wrap the
caller-owned `output.friction` and `output.validity` in a
`GPURasterBand<'float32'>` with `storage.kind = 'buffer'`. Pass it as `GPUCostDistance.friction`
using the matching grid metadata and cost-distance parameters. The friction is 1 per metre where a
cell has free votes and zero obstacle hits. NaN makes unknown, occupied and conflicting cells
impassable. An incomplete submission writes NaN to the whole friction band. The direct routing
handoff works in the same graph. If placement changes, align the routing grid metadata and its
packed parameters with the new placement before consuming the new grid.

{/* parameters: GPUBirdsEyeViewFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUBirdsEyeViewFusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUBirdsEyeViewFusion`.

- Packer: `getGPUBirdsEyeViewFusionCameraParameterValues(calibration)`, writes `GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH` `float32` values.
- Packer: `getGPUBirdsEyeViewFusionParameterValues(settings)`, writes `GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH` (7) `uint32` values.
- Packer: `getGPUBirdsEyeViewFusionRigPoseParameterValues(rigToWorld)`, writes the `float32` parameter view.
  - `rigToWorld` (`readonly number[]`)

Parameter-buffer settings packed by `getGPUBirdsEyeViewFusionCameraParameterValues`:

| Field | Type | Description |
|---|---|---|
| `focalLengthX` | `number` | - |
| `focalLengthY` | `number` | - |
| `principalPointX` | `number` | Principal point in the convention where the first pixel centre is (0, 0). |
| `principalPointY` | `number` | - |
| `cameraToRig` | `readonly number[]` | Row-major 3 × 4 proper rigid transform from camera coordinates to rig coordinates. |

Parameter-buffer settings packed by `getGPUBirdsEyeViewFusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `grid` | `GPURasterMetadata` | Area raster in world XY metres with a positive, axis-aligned square-cell affine. |
| `minimumHeight` | `number` | Inclusive lower obstacle height in world Z metres. |
| `maximumHeight` | `number` | Inclusive upper obstacle height in world Z metres, strictly above minimumHeight. |
| `frameIndex` (optional) | `number` | Legacy frame ordinal in [0, 0xfffffffe]. Omit when binding a shared frameStamp. |
| `reset` (optional) | `boolean` | Clear last-seen history. Set on the first submission unless history was initialized. |

{/* /parameters */}
