# 3D object box transforms

Transform packed box records into a common frame and optionally merge by object ID.

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUObjectBoxTransform`

Declare `graph.add(new GPUObjectBoxTransform(props))` with input and destination views on the same
graph. `boxes` and `output.boxes` are packed `uint32` views using `GPU_OBJECT_BOX_RECORD_LAYOUT`.
The contributor transforms the first `objectCount` input records. In transform-only mode the
destination needs `objectCount` records and source row order gives the mapping.

`sourceToTarget` contains row-major float32 3×4 `[R | t]` poses. Supply one pose for all rows, or
supply one `uint32` in `poseIndices` for each input box. The indices are zero-based and every pose
has the same target frame. Centers use `R center + t`. Up uses normalized `R up`. Yaw is axial and
uses target +X projected perpendicular to up as its zero reference. It uses target +Z when
`abs(up.x) > 0.9`. Positive yaw points toward `cross(up, zeroYaw)`. The first, second, and third
full extents remain aligned with heading, up, and `cross(up, heading)`.

`rigidityTolerance` defaults to `0.002` and accepts `[2^-18, 0.125]`. The lower bound leaves a
float32 rounding margin for near-unit bases. Use `getGPUObjectBoxTransformParameterValues` to replay
a different tolerance through a one-word `parameters` view. Rigidity uses the maximum float32
residual across `R Rᵀ − I`, `Rᵀ R − I`, and `det(R) − 1`. A computed residual equal to the tolerance
is accepted. Classifications within float32 rounding of the boundary can vary by device. A finite
non-rigid pose uses its affine center, normalized transformed up, and its transformed heading
projected into the up plane, with the original extents. `nonRigidTransform` signals the resulting
approximation for scale, shear, or reflection.

`invalidPose` covers an out-of-range pose index, out-of-range or nonfinite pose words, and collapsed
required directions. Yaw requires a projected heading of length at least `1e-6` and an absolute
heading/up sine greater than `2^-20` after component scaling. A withheld center and yaw are NaN. Up
is NaN when the pose or up is unavailable. Malformed box geometry sets the existing
`uncertifiedGeometry` flag. An invalid runtime tolerance withholds the frame and sets the existing
`invalidParameters` flag. Transform-only mode copies support, size, status, confidence, class ID and
object ID. Consumers check the transform flags and finite geometry together with the source fit
status. `nonRigidTransform`, `invalidPose`, `supportCountSaturated`, and `mergedApproximation`
occupy bits 7 through 10 in that order. The v1 `approximation` bit continues to indicate the
quantized normal origin of the published up vector.

With `merge: true`, use application object IDs shared across source cameras. Fits from independent
cameras need a global identity assignment before fusion. The first usable occurrence of each equal,
nonmissing object ID provides yaw, up, class, confidence, and the representative `sourceRows` value.
Each merged center coordinate is the support-weighted mean of the transformed float32 centers.
The kernel sums the weighted words exactly and rounds the quotient once to nearest-even
float32, independently of input order. All-zero groups use equal weights. For example, centers
`65536` and `1` with supports `1` and `511` produce `128.998046875` in either order.
The projected corner union
determines extents along the representative axes. The extents
expand symmetrically about the weighted center, so the result can be larger than a midpoint-centered
union or a refit with different axes. This enclosure is subject to float32 precision. Support counts
sum with uint32 saturation. Evidence flags are combined, with the quantized-up provenance taken from
the representative. Fusion sets `mergedApproximation`. A group is partial if any member is partial.
Failed or pose-invalid rows and missing-ID rows remain separate records. A singleton keeps its
transformed record.

Merge `capacity` is the smaller of `objectCount` and the number of full records in `output.boxes`,
with at least one full record required. Supply at least that many `output.sourceRows`. Results
appear in representative input order. `requiredCount` is the exact count before truncation, `count`
is the written count, and `overflow` marks capacity loss. `approximation` reports usable fused or
non-rigid geometry, or a finite up vector with quantized provenance, in `[0, count)`. Status is
refreshed on every replay. Geometry and status may share a backing buffer across dispatches if their
logical ranges are disjoint. Outputs bound together must also have disjoint aligned binding ranges.

For a compact handoff to [object relations](./object-relations.md), bind the merge
`output.boxes` as relations `boxes` and merge `output.status.count` as relations `liveCount`.
Bind only the merge-capacity box view if the allocation is larger, and size the relation outputs
using that capacity as the stride. The count excludes stale tail records. Check merge
`output.status.overflow` separately for truncation.

```ts
import {
  GPUObjectRelations,
  type GPUObjectBoxTransformOutput,
  type GPUObjectRelationsProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const mergeOutput: GPUObjectBoxTransformOutput &
  Required<Pick<GPUObjectBoxTransformOutput, 'status'>>;
declare const output: GPUObjectRelationsProps['output'];

graph.add(new GPUObjectRelations({
  boxes: mergeOutput.boxes,
  liveCount: mergeOutput.status.count,
  output
}));
```

The graph owns internal scratch. Inputs, destinations, submission and readback belong to the caller.
Pose and box contents can change between submissions. View shapes, merge mode and `objectCount` are
fixed at construction.

{/* parameters: GPUObjectBoxTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUObjectBoxTransform` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUObjectBoxTransform`.

- Packer: `getGPUObjectBoxTransformParameterValues(settings?, id?)`, writes `GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH` (1) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUObjectBoxTransformParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rigidityTolerance` (optional) | `number` | Maximum float32 error in both Gram matrices and the determinant, in [2^-18, 0.125]. Defaults to 0.002. |

{/* /parameters */}
