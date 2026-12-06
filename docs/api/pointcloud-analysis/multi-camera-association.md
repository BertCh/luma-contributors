# Multi-camera object association

Associate observations across calibrated views and maintain persistent object IDs.

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUMultiCameraAssociation`

Add `new GPUMultiCameraAssociation(props)` to a command graph. Bind the common row-major 3×4 pose
view as `cameraToRig` or `cameraToWorld`, and the common `(fx, fy, cx, cy)` view as `intrinsics`.
Pinhole rows may be flat `float32` words or `float32x4` records. The live
`GPURigExtrinsicCalibration.output.cameraToRig` view can pass directly without a CPU round trip.
Keep the selected target frame stable across tracked frames. Use world poses for a moving rig when
tracks must remain world-fixed. Supply undistorted integer-centre pixels, with the top-left centre
at `(0,0)`. The separate uint32 `cameraValidity` port takes the rig output directly. One admits a
camera, zero masks its raster and box evidence, and other words invalidate the frame certificate.
Stale-frame policy is applied by the caller or the rig. The packed 16/17-float `calibration` input
remains available for legacy callers, with an inline availability float accepted only on the
17-float route without the separate view. Image dimensions, capacities and view topology are fixed
at graph declaration. `spatialContext` uses a local Cartesian frame in metres. Omitted units
resolve to metres and any explicit frame scale must agree. Every bound buffer must support storage
usage.

For each camera, supply packed integer-word detections, packed [3D object box
records](./object-boxes-3d.md#gpuobjectboxes3d), or both. Use `GPU_MULTI_CAMERA_DETECTION_LAYOUT`
for the 2D mask word, class, score, box and optional interior pixel. The interior point must be
inside both the box and the image. Words for score and pixel coordinates hold binary32 bits. A 3D
slot uses the shipped 16-word record layout with the `ok` or `partial` status and positive
confidence. The matcher uses its transformed centre. The optional box publication below carries the
full shape. When both ports exist, they must contain the same number of slots in corresponding
object order. Distinct detector orderings need a caller GPU alignment step. Detection outputs use
camera order followed by local slot order. Class key `0xffffffff` is unknown and can match a known
class. Descriptors are packed float32 with one common dimension and feature space. Zero or
subnormal-only descriptors omit appearance. Invalid rows or fields clear the certificate through
`invalidCount`, and valid evidence in the same slot can still contribute. A mixed slot whose metric
centre violates its own pixel gate reports a malformed slot, with the bearing still eligible. For
available cameras, the producer's overflow, invalid-parameter and uncertified-geometry flags
independently suppress completeness, even without an `inputComplete` view. An occupied failed fit
also clears completeness, including a missing up axis with valid support. An ordinary vacant record
does not clear completeness. The optional scalar accepts additional aggregate upstream evidence.

Initialize a dedicated non-transient STORAGE view to zero using the size returned by
`getGPUMultiCameraAssociationTrackStateWordCount`. Bind it to `trackState` and keep it across
ordered submissions. The returned size includes three float32 residual words per track to retain
centre detail for temporal matching. Legacy state views with those words omitted still bind and
match using the stored float32 centres. The sequence starts at ID 0 and does not reuse expired IDs.
`MULTI_CAMERA_MISSING` (the shared `0xffffffff` sentinel) is available from the directory index.
Write packed settings to the caller-owned parameters view with
`getGPUMultiCameraAssociationParameterValues`. A reset word of one restarts the sequence on that
submission. Set it back to zero to retain IDs. A malformed settings update clears the frame
certificate and holds the existing state.

Spatial edges first gate class and cosine, when both descriptors exist. Metric pairs gate centre
distance. Mixed groups use the mean of usable metric centres. Bearing-only pairs and groups use
normalized homogeneous DLT through the shared 4×4 symmetric eigensolver. Every fitted ray must pass
positive depth and pixel reprojection gates. Complete-link grouping visits stable cost order with
lower flattened row pairs breaking ties, rejects repeated cameras and contradictory cross-group
pairs, and checks the refit against all members. An uninformative pair cannot seed a group. After
finite edges are exhausted, each remaining bearing chooses the lowest reprojection-cost localized
group that passes the refit, with lower roots breaking ties. Admission requires pair compatibility
and a successful all-view refit. The baseline gate uses the maximum pairwise Euclidean separation.
The highest-score descriptor represents a group, with lower row breaking ties. The algorithm can
miss associations in ambiguous or near-parallel arrangements. Float32 can change borderline gates
and costs.

Temporal edges use metric centre distance or, for an isolated bearing, reprojection against the
retained centre. Available descriptors gate cosine and contribute a weighted cost. Greedy assignment
visits increasing cost with ties resolved by group row then track slot. A matched localized group
updates the centre. A matched isolated bearing updates membership and resets age while retaining the
previous centre. Bind the common four-word `frameStamp` for one synchronized frame set, or write a
positive `frameGap` from the previous applied source frame when no stamp is available. The stamp
uses an unsigned 64-bit frame index and signed 64-bit microseconds. Only the frame index affects
ageing. A first stamp or a reset starts a new frame-index sequence. Duplicate or regressing stamps
hold track state and clear the certificate. Large positive gaps saturate to the uint32 maximum,
which exceeds the track lifetime cap. The default unstamped gap is one. Temporal matching ages
tracks by the intervening `frameGap - 1` first. An unmatched track then ages by the full gap or
expires. An invalid settings update holds the track state so the next gap must include the skipped
update. IDs advance monotonically within a sequence. There is no motion prediction or
appearance-only re-identification.

Track outputs use `GPU_MULTI_CAMERA_TRACK_LAYOUT`, with float32 centre words, ID, class, misses,
observation count and centre-update flag. Track slots are sparse, so scan the entire table or gather
explicitly. The count is a live total rather than a prefix length. In `[track slot, camera]`
outputs, member rows name an actual detection and `0xffffffff` marks missing membership.
`GPU_MULTI_CAMERA_VISIBILITY` distinguishes an observed member, a centre outside the view, a depth
occlusion, an unobserved in-frame centre, and an unavailable result. The half-open image bounds are
`[-0.5, size - 0.5)`. Optional occluder depth is indexed at the nearest integer centre. Each axis
compares its fractional part with 0.5 and exact ties select the higher index. A foreground surface
must be nearer than the tolerance to provide
occlusion evidence. This evidence concerns the centre alone. The visibility values `unavailable =
0`, `observed = 1`, `centerOccluded = 2` and `outsideImage = 3` align numerically with the
corresponding cross-view outcomes. Use the named enums because association reports detection
membership and cross-view reports a point query.

Bind `output.boxes` to publish a v1 record in the target frame at each track slot. Only admitted
metric observations in the current frame contribute. Association rewrites their object IDs to the
global ID, then `GPUObjectBoxTransform` rotates the boxes and fuses equal IDs using a
support-weighted centre and an enclosure on the first usable box's axes. Fused centres can differ
from the tracking centre. Inspect the record flags for merge approximation. A track with no current
shape observation, including a retained track through missed frames, gets a missing record with
`tooFewPoints` status. If an admitted shape transform is attempted and every current shape
fails to yield a usable box, publication retains the first matching degenerate record with the
track ID and its failure flags. The input `frameStamp`, when supplied, identifies the result frame and the
sibling track row carries `missedFrames`. The association certificate covers detections and track
assignment. The box-record status and flags describe shape-specific results.

`requiredCount` counts retained live tracks plus eligible new localized groups even when dropped.
`overflow` covers exhausted track slots or ID space. The optional `candidateOverflow` destination
reports inherited box capacity loss. The producer flags of available cameras are read even when
their calibration is invalid. The fitter's `occupied` flag establishes occupancy even for an
interior label with zero support. Positive support, an exceeded invalid fraction, and a border
flag also establish occupancy for older v1 records. An occupied failed fit clears completeness. `unresolvedCount`
counts usable detections left unassigned.
`iterationLimitReached` reports any considered DLT exhausting its fixed Jacobi budget. `converged`
is zero on that route. The operation still publishes accepted tracks on all these exits. `complete`
also requires valid available calibration and parameters, no malformed observations, and a supplied
upstream certificate of one. A missing camera is explicitly unavailable.

Bind [`GPUCameraRigFrames.output.cameraValidity`](../gpu-raster/camera-rig-frames.md#gpucamerarigframes)
directly and supply the selected reference frame stamp. Combine the shared pinhole views with the
[`GPURigExtrinsicCalibration`](../gpu-raster/rig-extrinsic-calibration.md#gpurigextrinsiccalibration)
pose output. Packed [box records](./object-boxes-3d.md#gpuobjectboxes3d) can bind directly per
camera when detection slots align. To consume the ID and XYZ results as trajectories, adapt
them to the chosen consumer's row layout. Optional fused boxes use
[`GPUObjectBoxTransform`](./object-box-transform.md#gpuobjectboxtransform).

{/* parameters: GPUMultiCameraAssociation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUMultiCameraAssociation` parameters

Import from `@luma-contributors/analysis/pointcloud-analysis`: `GPUMultiCameraAssociation`.

- Packer: `getGPUMultiCameraAssociationParameterValues(settings?)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUMultiCameraAssociationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `maximumDistance` (optional) | `number` | Centre-distance gate in metres. Defaults to 0.75. |
| `maximumReprojectionError` (optional) | `number` | Maximum Euclidean centre residual in undistorted pixels. Defaults to 3. |
| `minimumCosineSimilarity` (optional) | `number` | Gate when both observations supply a descriptor. Defaults to 0.6. |
| `appearanceWeight` (optional) | `number` | Adds weight × (1 − cosine) / 2 to a geometric cost. Defaults to 1. |
| `minimumScore` (optional) | `number` | Inclusive score floor for enabled 2D detections and positive-confidence boxes. Defaults to 0. |
| `occlusionTolerance` (optional) | `number` | Minimum forward depth separation for centre occlusion evidence in metres. Defaults to 0.1. |
| `maximumMissedFrames` (optional) | `number` | Number of missed source frames a track can bridge. Defaults to 2. |
| `reset` (optional) | `0 \| 1` | Begin a new zero-based ID sequence on this submission. Return to zero for subsequent frames. |
| `frameGap` (optional) | `number` | Positive difference from the last applied source frame when no frameStamp is bound. Defaults to one. |

{/* /parameters */}
