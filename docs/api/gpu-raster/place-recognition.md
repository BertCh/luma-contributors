# Place recognition

Pool dense image features and retrieve candidate keyframes for loop closure.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUPlaceRecognition`

Add `new GPUPlaceRecognition(props)` to a reusable WebGPU command graph after the dense image
feature producer. Use `patchCount = patchRows * patchColumns` and the encoder's `embeddingWidth`.
Supply the encoder's output as `patches`. The contributor pools the patch-major rows directly. An
optional nonzero patch validity selects a row. A source completeness word of exactly one permits
certified retrieval and insertion. An omitted word, zero or a malformed word can still produce a
usable descriptor and provisional matches, with `status.complete = 0` and the database untouched.

For channel values `x` over the admitted patches, GeM computes `mean(max(x, 0) ** power) ** (1 /
power)` and then L2-normalizes the channel vector. Optional whitening computes `W * (normalizedGeM -
mean)` with caller-supplied float32 coefficients and L2-normalizes again. `W` is row-major with one
row per output component, and includes the desired PCA scaling factors. The mean is fitted in
normalized GeM space. The contributor uses float32 arithmetic. For whitening, centered components
must be finite and each projection row's sum of absolute products `sum(abs(W[row, channel] *
centered[channel]))` must be at most `2^126`. This gives the float32 matrix product headroom for
partial sums. Callers can apply one common positive scale to the entire matrix to satisfy this bound
while preserving the final normalized direction. Tiny components can round to zero. An empty or
zero-norm descriptor, or a detected nonfinite result, produces NaNs and `validity = 0`.

| Port | Layout |
| --- | --- |
| `frameStamp` | Four uint32 words from the shared `GPU_FRAME_STAMP_LAYOUT`. Wire the video's stamp directly or create a four-word prefix view at the byte offset of `GPUVideoFrameTensor.output.frameIdentity`. `packGPUFrameStamp` also accepts exact bigint indices. Age and ordering use the frame index words, while the timestamp remains available to other consumers. |
| `parameters` | Three uint32 words from `getGPUPlaceRecognitionParameterValues` for recentFrameWindow, insertKeyframe and power. Use a caller-owned uint32 GPUParameterBuffer or an equivalent storage view. |
| `database.descriptors` | Imported float32 storage, `capacity * descriptorWidth` words. |
| `database.frameIndices` | Imported `uint32x2` storage, one `[low, high]` pair per database slot. |
| `database.state` | Imported uint32 storage with `GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT` words. Zero the view before first use or reset. The contributor manages the words and live slots. |
| `output.descriptor` and `output.validity` | One normalized float32 descriptor and one uint32 usability flag. |
| `output.ids` and `output.similarity` | Equal row counts for `uint32x2` frame ID pairs and float32 scores. The row count is the requested top-k. Only rows below `status.count` carry frame identities. Unfilled rows contain `[0, 0]` and negative infinity. |
| `output.status` | Single-word uint32 views for `count`, `requiredCount`, `overflow` and `complete`. |

`descriptorWidth` equals `whitening.dimensions` when whitening is supplied and `embeddingWidth`
otherwise. All views belong to the same command graph. Writable logical ranges must be disjoint. Use
one graph handle per physical buffer with any writable view. Views written together need disjoint
aligned binding ranges. A dispatch that reads one view and writes another needs distinct buffers for
those bindings. For example, `output.ids` at byte zero and `database.state` at byte 256 can share a
buffer. Keep the database buffers alive across ordered submissions. Keep the feature encoder, PCA
values and power consistent across a database epoch. Clear the state and replay the keyframes to
change descriptor conventions. Clearing the state alone hides all prior slots.

A frame is eligible when its unsigned 64-bit index is smaller than the query index and their
difference is strictly greater than `recentFrameWindow`. The window is a uint32 number of frames and
defaults to zero. An insert is requested by default and requires source certification and a frame
index greater than the last indexed frame. Query-only submissions can revisit older indices. The
search runs before an accepted insertion, so the oldest retained frame is still eligible on the
submission that replaces it. Search uses each live slot's bounded chronological rank as its stable
ID so equal computed cosine scores sort by ascending full source frame index even after rollover
or eviction. Ranking and output use the delegated float32 scores, which can round slightly
outside the cosine interval. The gather converts winning ranks back to ring slots and publishes
both index words.

`requiredCount` is the number of eligible resident descriptors, `count` is the number returned, and
`overflow` indicates the intentional top-k cutoff. `complete = 1` certifies the source and the
requested top-k after temporal filtering, as well as admission of any requested insert. It can
accompany an empty result or top-k overflow. `validity` describes the current descriptor and can be
one when source certification is absent or malformed, or when the query controls or database state
reject a submission. Rejected insertions leave the database untouched.

### Geometric verification recipe

1. Use both words of the returned frame index to look up retained imagery, calibration and map landmarks or
   metric keyframe depth. Keep that lookup and its lifetime coordinated with database eviction.
2. Run `GPUImageFeatureMatchLightGlue` on the candidate and current images with caller-supplied
   ALIKED and LightGlue weights. Use `matches.leftRows` and `matches.rightRows` within
   `matches.status.count` to gather paired keypoints. Account for the matcher completeness and
   iteration status before accepting the evidence.
3. Associate candidate keypoints with known 3D landmarks, or unproject valid aligned keyframe
   depth with [`GPULoopPoseCorrespondences`](#gpuloopposecorrespondences). Gather current image
   XY from the corresponding match rows. Pass the packed XYZ and XY rows, a validity mask and
   current-camera calibration to `GPUAbsolutePoseConsensus` in `p3p` or `dlt` mode.
4. Pass the absolute fit to [`GPULoopPoseEdge`](#gpuloopposeedge). It qualifies the fit using pose
   validity, inlier count and reprojection cost, then writes a measurement in the direction
   chosen for `GPUPoseGraphOptimization`. If updating current-camera calibration, use word 12 of
   the fit as a common multiplier for `fx` and `fy` and preserve the principal point.
5. Look up both full frame indices in the caller's frame-to-node map. Write
   `[candidateNodeRow, currentNodeRow]` to the `uint32x2` `edgeNodes` row, with the measurement
   in the same edge row of the chosen direction port. Admit only a measurement with
   `status.validity = 1`. Supply the information matrix in the solver residual frame and build
   the matching CSR incidences.

The contributor publishes retrieval candidates. A geometric acceptance stage needs the application's
calibration, 3D associations and acceptance thresholds.

{/* parameters: GPUPlaceRecognition generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPlaceRecognition` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUPlaceRecognition`.

- Packer: `getGPUPlaceRecognitionParameterValues({recentFrameWindow = 0, insertKeyframe = true, power = 3}, id?)`, writes the `uint32` parameter view.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUPlaceRecognitionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `recentFrameWindow` (optional) | `number` | Exclude frames at age less than or equal to this uint32 window. Defaults to zero. |
| `insertKeyframe` (optional) | `boolean` | Query existing keyframes, then insert this frame if its source is certified. Defaults to true. |
| `power` (optional) | `number` | GeM exponent in [1, 16]. Defaults to 3. Clear the database before changing it. |

{/* /parameters */}

## `GPULoopPoseCorrespondences`

Gather fixed-capacity absolute-pose inputs from resident LightGlue matches and rectified candidate
depth. The default ID is `loop-pose-correspondences`. An optional `spatialContext` describes a
local Cartesian world frame in metres. Explicit angular units and known angular CRS identifiers
are rejected. When a linear scale is declared or inferred from the CRS, it must be one metre per
unit.

| Port | Layout |
| --- | --- |
| `retrieval` | Top-k `uint32x2` frame IDs, the query's four-word `frameStamp` and one-word `uint32` `status.count` and `status.complete`. |
| `parameters` | One `uint32` rank in the live retrieval prefix. |
| `candidateKeypoints`, `currentKeypoints` | Packed scalar `float32` XY pairs in integer-centre coordinates. |
| `matches` | Equal-length `uint32` `leftRows` and `rightRows` for candidate and current features, respectively. Supply two consecutive shared stamps in the same order in `frameStamps` and one-word `uint32` `status.count` and `status.complete`. |
| `candidateDepth` | Fixed `width` and `height`, packed metric axial `depth` and `uint32` `validity`, a four-word frame stamp, a four-float `intrinsics` record, a 12-float `cameraToWorld` pose and a one-word `uint32` `status.complete`. Depth and calibration use the rectified candidate feature grid. |
| `output` | One `float32x3` world point, `float32x2` current pixel and `uint32` validity per match slot, plus one `uint32` `status.complete` for the gather. |

The contributor compares the selected two-word retrieval ID with the frame index in the candidate
match stamp. It then compares all four words, including timestamp, of the candidate match stamp
with the candidate depth stamp and of the current match stamp with the retrieval query stamp.
It also checks source certificates and candidate calibration. It lifts each candidate keypoint with the
depth at its nearest pixel centre and the ray through its original subpixel position. World XYZ
is NaN when a candidate point cannot be lifted. Current XY preserves the subpixel position when
both sides are usable and is NaN otherwise. Use `output.validity` as the correspondence mask for
`GPUAbsolutePoseConsensus` with the current camera's calibration. A completed gather can still
contain invalid rows.

Each candidate depth axis is at most 2²³ pixels. Depth pixels, retrieval rows, match rows and each
keypoint count are bounded by 11,184,810, which fits that many packed float32x3 rows in a 128 MiB
storage binding. Views must also fit the device's binding limits. Use output buffers separate
from inputs and keep `output.worldPoints` in a different buffer from `output.currentPixels` and
`output.validity`. View shapes and image dimensions are fixed, and contents can change across
submissions.

## `GPULoopPoseEdge`

Qualify a resident absolute-pose fit for an edge ordered `[candidate, current]`. Use the same local
metric world frame for both cameras. An optional `spatialContext` describes that frame. The default
ID is `loop-pose-edge`.

| Port | Layout |
| --- | --- |
| `direction` | `destinationToSource` maps current to candidate. `sourceToDestination` maps candidate to current. |
| `worldToCandidate` | Shared 12-word row-major float32 pose from world to candidate camera. |
| `absolutePose` | The `p3p` or `dlt` fit from `GPUAbsolutePoseConsensus`. Supply `transform` as the 12-word world-to-current pose followed by the focal multiplier, `validity` and `inlierCount` as one `uint32` each, and `truncatedCost` as one `float32`. |
| `parameters` | Two `float32` words from `getGPULoopPoseEdgeParameterValues`. The minimum inlier count is an integer from 3 to 16,777,216. The maximum total truncated squared reprojection cost is finite, nonnegative and expressed in pixels squared. |
| `output` | A 12-word row-major float32 rigid measurement and a one-word `uint32` `status.validity`. |

Acceptance requires `absolutePose.validity = 1`, a positive finite focal multiplier, qualifying
inlier count and cost, and usable rigid poses and their required inverses. Translation components
are bounded in magnitude by `MAXIMUM_GPU_POSE_INVERSION_TRANSLATION` (2¹²⁵ m). Bit-identical
accepted candidate and current pose records yield exact identity. A rejection
writes NaNs to the measurement and clears validity. On acceptance, bind the measurement to the
corresponding direction port of `GPUPoseGraphOptimization`. The caller supplies graph topology
and information matrices. Use disjoint writable output views in buffers separate from inputs.
Direction and view shapes are fixed, and contents can change across submissions.

{/* parameters: GPULoopPoseEdge generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPULoopPoseEdge` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPULoopPoseEdge`.

- Packer: `getGPULoopPoseEdgeParameterValues({
  minimumInlierCount,
  maximumTruncatedCost
})`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPULoopPoseEdgeParameterValues({
  minimumInlierCount,
  maximumTruncatedCost
})`:

| Field | Type | Description |
|---|---|---|
| `minimumInlierCount` | `number` | - |
| `maximumTruncatedCost` | `number` | Maximum total truncated squared reprojection cost in pixels squared. |

{/* /parameters */}
