# 3D object relations

Compare box clearance, gravity relations, camera-relative directions and visibility.

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUObjectRelations`

Pass `GPUObjectBoxes3D.output.boxes` directly as `boxes` when comparing records from one frame. Feed
records from multiple frames through `GPUObjectBoxTransform` using the shared row-major
source-to-target pose format, or use v1 records already fused into a common frame. Use scene context
for the frame identity and freshness. Relations do not age or propagate records. Use at most 128
slots in a scene that flows through relations and query even though the fitter accepts 256. The
packed v1 `uint32` view has 16 words per box. Status `ok` and `partial` give usable geometry when
the frame is valid, including a projected yaw basis of length at least `2 ** -20` before
normalization. Axial yaw in the packed record ranges from `Math.fround(-Math.PI / 2)` through
`1.570796251296997` radians, inclusive. Other statuses and invalid geometry are excluded.

The default camera-frame axes are +X right and +Z forward, with the viewpoint at the origin. When
transforming to a rig or world frame, express the camera axes and viewpoint in that frame too.
Each box-center and viewpoint component has a maximum magnitude of `2 ** 32` metres. Each full
extent can be up to `2 ** 36` metres, which accommodates enclosures from fused records. A subject
farther along camera forward is `behind` the reference. Use
`getGPUObjectRelationsParameterValues` with `GPUParameterBuffer` to update settings while reusing
the graph. The packer writes 16 `float32` words in the order viewpoint XYZ, unit right XYZ, unit
forward XYZ, vertical gap, contact tolerance, support fraction, containment fraction, direction
tolerance, visibility tolerance and the squared sine of the maximum up angle.
`maximumUpAngleDegrees` defaults to 1 and accepts [0, 15]. Supplied right and forward vectors must
be orthogonal to within the packer's absolute normalized dot-product bound of `0.00005`.

Let `N` be the box capacity. Optional `liveCount` is a one-word `uint32` view giving the active
prefix length for each submission. Omit it to use all `N` rows. Supply `N * N` rows each for
`output.flags` (`uint32`), `output.distance`
(`float32`) and `output.nearestRows` (`uint32`), and `N` rows for `output.visibility` (`uint32`).
Use `subject * N + reference` for flags and distance. The diagonal and unavailable pairs use zero
flags and NaN distance. Inactive rows have zero visibility and missing nearest-row entries. Inactive
boxes are excluded from pairs, visibility and ranking. A valid pair carries the `valid` flag even
when no spatial predicate holds.
`above` and `below` compare surface gaps along up. `on` uses positive footprint overlap of the
specified supporting fraction, an elevated subject center and an absolute bottom-to-top gap limit.
`inside` uses the intersection volume divided by the subject volume. When the two directed up
vectors differ but are within `maximumUpAngleDegrees`, these four flags use boxes leveled by the
shortest rotation from their own up to the pair's normalized mean up. Centers and extents stay fixed
and the relation word carries `GPU_OBJECT_RELATION_FLAGS.approximation`. These four predicates are
unavailable outside the angular or extent ratio limits. Distance, camera directions and nearest
ranking use the original boxes. The `visible` pair bit describes the subject and is also available
for singleton scenes in `output.visibility`. A blocker must enter strictly before the subject by
more than `visibilityTolerance`. Every usable box can block a ray.

Read `nearestRows` at `subject * N + rank`. The valid input row indices are sorted by the computed
float32 surface distance, with input row order breaking equal distances. The rest are
`GPU_OBJECT_RELATIONS_MISSING_ROW`. Lookup application identities via the matched box records. The
first neighbor of each known reference class gets `nearestOfClass`. `0xffffffff` is the missing
class. Missing-class boxes are included in the ordinary ranking.

Allocate one `uint32` row each for `output.status.complete`, `.invalidCount` and `.unresolvedCount`.
`complete` requires usable settings, usable `ok` fits for every active row with no flags other
than the informational `occupied` bit, resolved gravity
flags for every usable pair and satisfaction of the optional `inputComplete` certificate. Leveled
pairs retain their `approximation` bit even when the table is complete. `invalidCount` counts
rejected box rows. `unresolvedCount` counts ordered usable pairs whose angle or extent ratio
prevents classification of gravity flags. A zero input certificate or a partial record clears
completeness while retaining available results. A malformed runtime settings view suppresses all
pair geometry and visibility while retaining input diagnostics. When `liveCount > N`, the entire
table is unavailable and all three status words are zero. With `liveCount = 0` and nonzero
capacity, the table is also unavailable and both diagnostic counts are zero. Completeness still
checks settings and the upstream certificate in that case. A zero-capacity table checks only
whether the count is zero (or omitted) and whether the optional upstream certificate equals one.

{/* parameters: GPUObjectRelations generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUObjectRelations` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUObjectRelations`.

- Packer: `getGPUObjectRelationsParameterValues(settings?)`, writes `GPU_OBJECT_RELATIONS_PARAMETER_LENGTH` (16) `float32` values.

Parameter-buffer settings packed by `getGPUObjectRelationsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `viewpoint` (optional) | `GPUCameraPoint` | Visibility ray origin. Defaults to the origin. |
| `cameraRight` (optional) | `GPUCameraPoint` | Camera right vector, normalized by the packer. Defaults to +X. |
| `cameraForward` (optional) | `GPUCameraPoint` | Camera forward vector, normalized by the packer. Defaults to +Z, away from the camera. |
| `verticalGapThreshold` (optional) | `number` | Above and below require a strictly larger positive surface gap. Defaults to zero. |
| `contactTolerance` (optional) | `number` | Maximum absolute bottom-to-top gap for `on`. Defaults to 0.02. |
| `minimumSupportFraction` (optional) | `number` | Minimum fraction of the subject footprint supported by the reference. Defaults to 0.5. |
| `minimumContainmentFraction` (optional) | `number` | Minimum fraction of the subject volume inside the reference. Defaults to 0.99. |
| `directionTolerance` (optional) | `number` | Camera-axis center displacement must exceed this absolute tolerance. Defaults to zero. |
| `visibilityTolerance` (optional) | `number` | A blocker must enter the ray more than this far before the subject. Defaults to zero. |
| `maximumUpAngleDegrees` (optional) | `number` | Inclusive angle between directed up vectors in degrees, in [0, 15]. Defaults to one. |

{/* /parameters */}

## `GPUObjectRelationsOperation`

Use this wrapper with `GPUGraph` to bind `boxes`, optional `parameters`, `liveCount` and
`inputComplete`, all four result vectors and all three status values by name. `objectCount`
declares capacity and the result stride, even when `liveCount` is smaller. At lowering, `boxes`
must resolve to one packed vector with `16 * objectCount` rows.
