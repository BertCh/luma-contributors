# Object and mask propagation

Update image boxes and labels with optical flow and report drift and age.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUObjectPropagation`

Use `graph.add(new GPUObjectPropagation(props))` for a step from one frame to the next. Supply RAFT
output from an invocation whose **first** image is current and **second** image is previous. Connect
its `flow`, optional `validity` and optional `status.complete` to `flow`, `flowValidity` and
`flowComplete`. The two images, label band and flow share one pixel lattice. The contributor uses
native planar pixels and a nearest-neighbor label gather.

Supply one packed `float32x4` box row in `[left, top, right, bottom]` order per object. Box inputs
and outputs use integer-centre coordinates. A pixel at `(column, row)` occupies `[column - 0.5,
column + 0.5) × [row - 0.5, row + 0.5)`. Membership includes the left and top sides and excludes the
right and bottom sides. Clipping uses the image edges `(-0.5, -0.5)` and `(width - 0.5, height -
0.5)`. Convert edge-origin boxes from external formats before supplying them, using the shared
`pixelEdgeToCentre` helper on all four coordinates. These are 2D bounds. The shared 16-word 3D box
record applies to the subsequent 3D fitting stage.

Supply strictly increasing uint32 IDs shared with the label band. Pad unused rows with the shared
`GPU_BACKGROUND_LABEL` (`0xffffffff`), which also marks background or missing label pixels. Zero is
a live object ID. A bad ID table withholds all box updates while the label warp still runs. Labels
outside the object table can remain in the warped raster. For direct handoff to the dense-slot
`GPUObjectBoxes3D` input, use IDs `0..objectCount-1`, pass the warped label values as `labels`, and
use the current frame's geometry and its validity on the same grid. Arbitrary IDs require mapping to
slots or support for an ID table at the receiving stage.

Each usable current pixel that gathers a reference label inside its reference box contributes a
displacement. Negate the backward vectors, take the independent horizontal and vertical medians
using the linear 0.5 quantile, then translate and clip the box. Every competing destination
contributes to drift and translation. The propagated fraction divides distinct matched reference
pixels by valid in-box reference pixels, with zero for an empty denominator. It measures recovery of
known source support.

Create the parameter view with `GPUParameterBuffer` using
`getGPUObjectPropagationParameterValues({driftThreshold})`. The threshold defaults to two pixels and
may be updated between encodings. Drift is one when either component's float32 maximum minus minimum
strictly exceeds the float32 threshold. Seed ages at zero for fresh inference. Write the positive
source frame-index difference to the optional packed one-word uint32 `frameGap` before encoding. The
caller has the source frame stamps and supplies their difference. Omitting `frameGap` uses one.
A supplied zero retains live ages, withholds box, mask and flow-history propagation, and clears
completeness. Positive gaps advance live ages with uint32 saturation even when the update is
unresolved. Padding ages are zero.

A valid reference box with no usable update is copied with `validity = 0`. A malformed box or
padding row publishes a zero box. `status.unresolvedCount` counts live rows without a usable
translation. `status.complete` certifies that every listed object is usable, retains all valid
in-box support, and has no flagged drift, with acceptable parameters and upstream certificates. For
frame-wide mask coverage use `output.mask.coverage` (0 uncovered, 1 covered with a valid label, 2
occluded) or supply `output.mask.status.complete` and `output.mask.status.unresolvedCount` to
receive the mask-warp certificate and uncovered-or-occluded pixel count on every encoding.
Association outputs belong to the standalone mask warp.

Supply separate input and output backing buffers. For a single step, the previous frame is the
reference. For a sequence, keep the fresh labels and boxes as the reference. On its first step, omit
`previousToReference` and supply `output.currentToReference`. On subsequent steps, feed that output
into `previousToReference`, keep `output.currentToReference` wired to a distinct destination, and
carry forward the latest object IDs and ages. The backward field composes as `currentToPrevious(p) +
previousToReference(p + currentToPrevious(p))`. It samples the previous field bilinearly within its
half-pixel image domain with replicated outer centers. Missing positive-weight history, current
occlusion, a rejected certificate, or a composed endpoint outside the reference image's half-open
footprint yields NaN history. Restart with fresh reference inputs and age
zero. The box model handles translation. Rotation, deformation and consistent-but-wrong flow can
escape the drift threshold. No CPU transfer is needed between stages.

{/* parameters: GPUObjectPropagation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUObjectPropagation` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUObjectPropagation`.

- Packer: `getGPUObjectPropagationParameterValues({
  driftThreshold = 2
}?)`, writes `GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUObjectPropagationParameterValues({
  driftThreshold = 2
}?)`:

| Field | Type | Description |
|---|---|---|
| `driftThreshold` (optional) | `number` | - |

{/* /parameters */}
