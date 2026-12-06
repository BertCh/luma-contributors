# Spatial perception queries

Dispatch typed scene queries and exchange sparse results in Molmo grounding JSON.

Import the public API from `@luma-contributors/analysis/gpu-spatial-analysis`.

## `SpatialPerceptionQuery`

Use `SPATIAL_PERCEPTION_TOOLS` as function definitions for model tool calling or to generate a form.
Calls have a `name` and an `arguments` object. With `createGPUQueryScene`, `bindScene(graph)`
imports producer outputs or declares the producer work in the graph. For query-dependent work,
return the structural outputs from the point sampler, cross-view and text-pointing declarations. The
scene adapter handles selection, lookup, geometry publication and readback. Each query captures a
coherent scene snapshot and releases query-local resources after publication. Scene buffers remain
caller-owned.

For these calls, bind the scene's `objects` port, including `labels` to export masks.
Each name in `objects.classNames` must be unique. The scene captures the class names for the query.

```ts
import type {Device} from '@luma.gl/core';
import {
  createGPUQueryScene,
  type GPUQuerySceneProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const device: Device;
declare const bindScene: GPUQuerySceneProps['bindScene'];

const query = createGPUQueryScene({device, bindScene});
const answer = await query.dispatch({name: 'count', arguments: {class: 'chair'}});
const json = await query.dispatchGrounding(
  {name: 'findObjects', arguments: {class: 'chair'}},
  {includeMasks: true}
);
```

| Tool | Arguments | Bound stages and result |
| --- | --- | --- |
| `findObjects` | `{class}` or `{text}` | Select sparse box rows or route native `GPUTextPointing`, preserving instance IDs and confidence. |
| `measure` | `{a, b}`, each `{kind: 'object', objectId}` or `{kind: 'point', point: {x, y, view}}` | Uses ordered solid clearance for distinct boxes and checks a box against itself for a valid zero. Point and mixed distances use packed XYZ and validity in a common metric frame. Published depth comes from the separate observing-camera axial depth view. A point grid selects the nearest raster pixel for a fractional query and reports approximation. |
| `relate` | `{a, b}` object IDs | Select the ordered relation row and propagate producer status. `visible` and `nearest-of-class` require a complete relation-scene certificate. Pair-local flags and clearance remain available when valid. |
| `count` | `{class}` | Reduce GPU class membership to a scalar using the published `GPUReduction`. Class filters retain scene loss flags and omit the scene-wide required count. |
| `locateInView` | `{point: {x, y, view}, viewB}` | Publish a `GPUCrossViewPointQuery` row with visibility and an optional epipolar line. Feed the returned native pixel coordinates into another query by naming the destination view as its source. |
| `track` | `{object}` ID | Publish `GPUObjectTracks3D` rows for that persistent ID, with positions, velocities, gaps and timestamps. Bind the corresponding shared per-frame stamp view to retain the frame index and exact integer microseconds, with bigint for values outside the safe number range. |
| `describeScene` | `{}` | Publish the bounded list of scene objects and available camera intrinsics. |

A native answer retains supplied status fields, including a zero completeness certificate and
capacity loss. Unconfigured stages raise an error identifying the required binding. For custom
`SpatialPerceptionQuery` bindings, a stage callback returns a deferred publication and identical-ID
box measurements use `selfDistance`. Both point bindings use the half-open footprint
`[-0.5, size - 0.5)` in the original host coordinates. An in-bounds coordinate rounding up to
the excluded upper edge is packed as the preceding float32 for the on-demand sampler. A
cross-view `invalidInput` row with `complete: 1` can retain a finite epipolar line and a null
point. Dense data stays GPU-resident through graph construction and
submission. For `pointGrid` and `samplePoints`, supply `positions` in the declared `metricFrame`,
`depth` as one float32 axial Z in metres per sample in the observing camera, and `normals` in
that camera's axes. A transform applied to `positions` for metric distance leaves the depth and
normal ports in the observing camera frame. A two-sampler point measurement requires both completeness certificates. When the
samplers share the same unresolved-count word, it is counted once. Only JSON mask export on
`findObjects` or `describeScene` requests the segmentation
readback. The labels port has its own media metadata.

## `GPUQueryScope`

For a caller-owned recorded query, construct a scope with the device and query ID. Use its graph,
`publishCrossView` or the box query stage builders, and keep the scope open through sparse
publication. Call `close()` when the readback buffers are no longer needed.

## Molmo grounding JSON

`readMolmoGrounding` accepts text or an already loaded JSON object and validates the decoded `{type:
'text', text, multi_modal}` document. `writeMolmoGrounding` writes compressed RLE, including nested
box masks, and supplies Ai2's camera-frame `center` from a compatible alias. Conflicting metric
centers are rejected. The query formatter converts native points and 2D box centers to
original-image edge coordinates. Native timestamps in integer microseconds become clip seconds for
video points, boxes and tracks. Video measurement points in `points_3d` and `points_normal` may
carry a nonnegative `time` in clip seconds. Image measurement points omit it. Video segmentations
use `times`, with one nonnegative clip time per mask in mask order. Timed export throws
`video grounding timestamp cannot be represented in float64 clip seconds at microsecond precision`
if rounding the float64 clip seconds back to integer microseconds would change the source
timestamp. The optional `spatial_query_status` field retains answer and
segmentation evidence. Negative point depth and all-null normals use the processor's missing-data
conventions. Track export uses observed original-frame pixels where available.

`encodeCocoLabelMask` visits packed row-major labels in column-major order for one selected ID. It
emits a background run first and signed COCO count deltas starting at the fourth run. CPU work is
proportional to image pixels per encoded mask. `decodeCocoMaskRuns` validates compressed and
integer-list representations without expanding a dense mask. The [offline Molmo 3 reference
runner](https://github.com/visgl/luma-contributors/blob/master/examples/perception/molmo-reference/README.md)
includes a fixture loader that calls the same reader. [Ai2 Molmo3-4B model
card](https://huggingface.co/allenai/Molmo3-4B#grounding-output) · [Ai2
processor](https://huggingface.co/allenai/Molmo3-4B/blob/59552be/processing_molmo3.py) · [COCO mask
API](https://github.com/cocodataset/cocoapi/blob/master/common/maskApi.c)
