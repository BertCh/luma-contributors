# 3D object boxes

Fit gravity-aligned 3D boxes from instance labels and metric image geometry.

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUObjectBoxes3D`

Call `graph.add(new GPUObjectBoxes3D({grid, objectCount, labels, pointMap, validity, output:
{boxes}}))`. The point map and validity views can be passed through from `GPUImageGeometryEstimate`.
The graph determines the output content on each submission. Give `boxes` exactly `objectCount *
GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords` uint32 rows. A larger backing buffer can be reused by
creating an exact-length view for the current count and passing that same view to downstream
consumers.

By default, `labelEncoding: 'slot'` treats each label in `[0, objectCount)` as its record slot. If
supplied, `objectIds` maps slots to published caller IDs. Use `labelEncoding: 'object-id'` and the
sorted `objectIds` view to consume sparse caller IDs directly, including a propagated label raster
from `GPUObjectPropagation`. Each exact match goes to the corresponding slot, so class IDs remain
slot-aligned. Unlisted labels are ignored. Replayed ID tables must be strictly increasing, with
exactly one ID per slot and no missing sentinel. A malformed table withholds geometry, sets
`invalidObjectIds` (2048), and publishes missing IDs for that submission. Bits 7–10 belong to
box-transform evidence.

By default, up is camera negative Y. An `up` setting overrides it and serves as the sign reference
for a supplied plane normal or a scene-wide mean of pixel normals. Pass the `coefficients` and
`validity` views from `GPUPointCloudPlaneSegmentation` as `plane`. Alternatively, pass `normals` in
the geometry pixel order. The mean includes geometry-valid pixels with usable normals, including
background. Normals are individually normalized and oriented to the reference hemisphere, then
rounded to 1/1023 per component for deterministic integer accumulation. A nonzero resulting mean
supplies a candidate up and marks otherwise usable geometry `partial` with the `approximation` bit.
A scene normal may describe a wall instead of gravity. A missing plane or zero normal sum withholds
geometry and sets `upUnavailable`.

The camera +X axis projected perpendicular to up is the zero-yaw heading. Use camera +Z instead when
`abs(up.x) > 0.9`. Trimming uses camera-origin projections. The lower and upper rank indices are
`floor(lowerPercentile * (count - 1))` and `ceil(upperPercentile * (count - 1))` in each reference
axis and the height axis. Rank arithmetic uses the exact packed binary32 fraction. Pixels survive
when all three projected values lie in their inclusive rank intervals. Reproject the retained camera
points relative to the retained point with the smallest sorted planar key before constructing the
hull. In a cardinal fit basis, the fitter uses zero on a planar camera axis if subtracting the
anchor loses at least `minimumExtent / 256`. It keeps the anchor on the height axis and on all
axes for a tilted basis, such as up `(3, 4, 0)`. The hull uses certified orientation signs and
scores its edge directions with projection
bounds over hull vertices. The perpendicular distance calculation uses the determinant magnitude
fallback when the float32 turn is uncertain. Usually the box's heading is its longer planar side.
For sides equal within eight parts in ten million, prefer the direction with the larger absolute
component along the zero-yaw reference. Projected coordinates and output metrics use float32.
Supported projected geometry uses normal float32 values or zero. Hull edge directions require a
component of at least 2^-120 meters in magnitude. If the smaller planar extent is less than
`2^-18` times the larger, the fitter checks the retained hull and height extrema in the stored
center and yaw frame, expanding the extents where needed. It also checks those extrema for
cardinal up and zero yaw. Cardinal face distances use only the coordinate normal to the face,
so an exactly representable distance needs no padding from the other coordinates.

Status is `ok`, `partial`, `tooFewPoints` when too few pixels survive trimming, or `degenerate` when
an extent is below the floor, up or parameters are unavailable, hull capacity is exceeded, or a hull
turn or edge distance is uncertifiable. Failure geometry contains NaN. A border label or an invalid
fraction strictly greater than the exact packed threshold marks otherwise usable geometry partial.
Flags preserve those conditions on failed fits, including when a different parameter prevented
fitting. Bit 64 is `uncertifiedGeometry`. Bit 12 (`4096`), `occupied`, records that at least one pixel
carried the label, including when the fit has zero usable support. It is independent of fit
quality. Support count is pre-trim usable pixels. Confidence is
retained pixels divided by labeled pixels, halved if the label touches the border, and zero on
failed fits. This is an observation-quality score. The box encloses retained observations and does
not estimate the unseen extents of an occluded object.

Record V1 is 16 uint32 words per slot. Decode center (0–2), size (3–5), yaw (6), up (7–9) and
confidence (12) by bitcasting to float32. Size is full extent along heading, up, then cross(up,
heading). Read support (10), status (11), class ID (13), object ID (14), and flags (15) as uint32.
Missing class IDs are 0xffffffff.

Use `getGPUObjectBoxAxes` or `GPU_OBJECT_BOX_AXES_WGSL` to reconstruct the same three record axes.
The reference seed uses the stored up component before normalization. The fitter publishes
camera-frame rows. Use `GPUObjectBoxTransform` for a common rig or world frame and carry identity
and age in the scene context. Cap a fit at 128 logical rows when passing its whole output to
relations or query.

Use
[`GPUPerceptionBoxRecordAdapter`](./perception-metrics-adapters.md#gpuperceptionboxrecordadapter)
to compare these records in a common +Z-up evaluation frame. The adapter orders the destination
extents as heading, cross and up.

Use `getGPUObjectBoxes3DParameterValues` with a `GPUParameterBuffer` or caller-managed packed
float32 parameter view for updates on replay. The eight words are up XYZ, lower percentile, upper
percentile, invalid fraction threshold, minimum point count, and minimum extent. Defaults are
(0,-1,0), 0.02, 0.98, 0.25, 4, and 1e-5 meters. With literal settings the compiled graph owns the
parameter upload.

One graph supports up to 2,097,152 pixels and 256 object slots. Each lower or upper hull chain is
limited to 128 vertices per merge level. XYZ components with magnitude above 2^20 metres are
excluded.

{/* parameters: GPUObjectBoxes3D generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUObjectBoxes3D` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUObjectBoxes3D`.

- Packer: `getGPUObjectBoxes3DParameterValues(settings?, id?)`, writes `GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH` (8) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUObjectBoxes3DParameterValues`:

| Field | Type | Description |
|---|---|---|
| `up` (optional) | `GPUCameraPoint` | Camera-frame up; also orients the sign of a supplied plane or the normal hemisphere. |
| `lowerPercentile` (optional) | `number` | Inclusive lower quantile in [0, 1]. Defaults to 0.02. |
| `upperPercentile` (optional) | `number` | Inclusive upper quantile in [0, 1]. Defaults to 0.98. |
| `invalidFractionThreshold` (optional) | `number` | Partial when the invalid labeled fraction exceeds this value. Defaults to 0.25. |
| `minimumPointCount` (optional) | `number` | Minimum retained support, at least 3. Defaults to 4. |
| `minimumExtent` (optional) | `number` | A full extent smaller than this positive metric length is degenerate. Defaults to 1e-5. |

{/* /parameters */}
