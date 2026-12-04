# Raster optical flow

## `GPURasterOpticalFlow`

`GPURasterOpticalFlow` estimates dense displacement from the first of two co-registered
images to the second using torchvision RAFT Small. Import it from
`@luma-contributors/analysis/raster-analysis`. The caller establishes co-registration and
supplies the checkpoint weights. The operation works in image-grid coordinates.

| Prop | Contract |
| --- | --- |
| `grid` | Shared `width` and `height`. Each axis is a multiple of eight from 64 through 512, and the grid contains at most 65,536 pixels. |
| `first`, `second` | Each image has one grey or three planar RGB bands with packed row-major `float32` values. Grey is replicated into RGB. The images may have different channel counts. |
| `normalization` | Use `'zero-to-one'` to map calibrated values from [0, 1] to [−1, 1], or `'minus-one-to-one'` for values already in that domain. |
| `weights` | A packed `float32` view and the corresponding `RaftSmallWeightLayout`. Use `getRaftSmallWeightLayout()` for the torchvision tensor order. |
| `maximumIterations` | Fixed refinement budget from 1 through 24. Defaults to 12. |
| `output` | Caller-owned flow rasters and optional validity, refinement history and status views. |

Pack the 106 named tensors as exactly 990,162 finite `float32` values. Each convolution
kernel uses output channel, input channel, kernel row and kernel column order. Biases are
indexed by output channel. A custom layout can reorder tensors if their shapes match and
their ranges are contiguous and disjoint. Offsets count elements from the beginning of the
supplied view. Every supplied buffer needs `Buffer.STORAGE` usage.

Supply optional per-band `uint32` validity masks for finite no-data sentinels. A zero mask,
nonfinite sample or out-of-range sample invalidates the whole pair because normalization and
matching use information across the image. For an invalid pair the GPU skips refinement and
publishes NaN in both flow components, zero validity and zero status words.

| Output | Contract |
| --- | --- |
| `flow.u`, `flow.v` | Two `float32` views with one row per input pixel. Pixel `(column, row)` maps to `(column + u, row + v)` in the second image. Positive columns go right and positive rows go down. |
| `validity` | Optional `uint32` view with one row per pixel. A nonfinite final result writes NaN in both components and zero validity at the affected cell. |
| `perIteration.u`, `perIteration.v` | Optional `float32` views of `maximumIterations * width * height` rows each. Records begin after the first refinement and are ordered by refinement, row and column. |
| `status.complete` | One when the full budget ran and every final flow cell is finite. |
| `status.iterationCount` | Number of refinements the GPU executed. |
| `status.iterationLimitReached` | One when the refinement budget ran. |
| `status.converged` | Always zero. Refinement runs for a fixed budget. |

Each optional status is a one-row `uint32` view. Grid dimensions, normalization, weight
layout, refinement budget and view shapes are fixed at construction. Sample values, validity
masks and weight contents can be refreshed before each submission.

The feature encoder uses instance-normalized bottleneck blocks at one-eighth resolution.
A context encoder processes the first frame for the ConvGRU. Published `GPUTranspose` and
`GPUMatMul` form an all-pairs volume of `(width * height / 64)²` correlations. Three
average-pooled levels complete the pyramid. Refinement samples each level bilinearly with
radius 3 and zero padding. This implementation supports singleton axes at the coarsest
level. Use axes of at least 128 pixels for direct torchvision parity. RAFT Small upsamples
with corner-aligned bilinear interpolation and converts the vectors to input-pixel units.

The WebGPU device needs limits of at least 256 invocations per workgroup, workgroup-axis
sizes of 256 × 16 × 1 and 2,048 bytes of workgroup storage. Scratch allocations and supplied
views must fit the device's storage binding limits.

Add the contributor with `graph.add(new GPURasterOpticalFlow(props))`. Follow the
[command-graph walkthrough](../README.md#first-run-exact-distance-field) for submission and resource ownership.

{/* lens:GPURasterOpticalFlow */}

## `GPURasterOpticalFlowOperation`

Use the operation in a `GPUGraph` when inputs and outputs are named graph values. Supply
the same grid, normalization, weight layout and refinement budget. Provide a value name for
each image band, optional mask and the packed weights. The operation declares the named
flow outputs and any requested validity, refinement history and status views.

## Model and evidence

The architecture follows torchvision `raft_small` (BSD-3-Clause) and Teed and Deng,
*RAFT: Recurrent All-Pairs Field Transforms for Optical Flow* (ECCV 2020).
The torchvision `C_T_V2` checkpoint used FlyingChairs and FlyingThings3D. Checkpoint
redistribution rights remain unresolved, so the caller supplies the model parameters.
The GPU specs use deterministic synthetic weights by default and include an optional
comparison against sampled NumPy reference outputs. Set `VITE_RAFT_SMALL_WEIGHTS` to the file
path of the caller-supplied checkpoint packed in canonical float32 order to enable it.

## `GPURasterMaskWarp`

Use `GPURasterMaskWarp` from `@luma-contributors/analysis/raster-analysis` to propagate one
previous-frame instance ID or probability band into a target frame. Add the contributor with
`graph.add(new GPURasterMaskWarp(props))`. Both frames use the same caller-aligned grid. A
target center at `(column, row)` gathers from `(column + u, row + v)` in the previous frame.
Positive `u` moves the sample toward increasing columns and positive `v` toward increasing rows.

| Prop | Contract |
| --- | --- |
| `id` | Optional contributor identifier. Defaults to `raster-mask-warp`. |
| `grid` | Shared `width` and `height` from 1 through 8,388,608, with at most 16,777,216 pixels total. |
| `input` | One packed `uint32` ID band or one packed `float32` probability band with finite values in [0, 1]. Use identity calibration. Optional `input.validity` is a `uint32` band with zero for missing samples. `uint32` ID 0 is background and `0xffffffff` is reserved for no data. The band may declare this sentinel as `noDataValue`. |
| `flow` | Packed `float32` `u` and `v` bands on the target grid, measured in pixels and pointing into the previous frame. |
| `flowValidity` | Optional target-aligned `uint32` band. Zero marks unusable flow. |
| `visibility` | Required target-aligned `uint32` band. Zero marks occlusion. Nonzero requests sampling. |
| `inputComplete`, `flowComplete` | Optional one-row `uint32` views. Each supplied word must equal one for a visible cell to be sampled. |
| `sampling` | Required. Use `'nearest'` for IDs or probabilities. Use `'bilinear'` for probabilities. |
| `output` | Caller-owned packed `values` in the input format, packed `uint32` `validity` and `coverage`, and optional one-row `uint32` status views. |

Nearest resolves half-pixel ties toward increasing index. On an axis of length `n`, the nearest
domain is `[-0.5, n - 0.5)`. Bilinear uses the closed interval between the outermost centers and
requires every positive-weight tap to be valid. Sampling exactly at an outer center uses only
in-grid taps. The gather computes bounds, tap offsets and weights from the displacement before
adding the integer pixel origin. Devices may treat subnormal `float32` displacements with
magnitude below 2⁻¹²⁶ as zero.

| Coverage code | Meaning |
| --- | --- |
| `RASTER_MASK_WARP_COVERAGE.covered` (1) | A usable sample, including valid background or probability zero. `validity` is one. |
| `RASTER_MASK_WARP_COVERAGE.uncovered` (0) | A visible target with unavailable source or flow evidence, an out-of-bounds sample, or a supplied completeness word other than one. |
| `RASTER_MASK_WARP_COVERAGE.occluded` (2) | The caller supplied zero visibility. This takes precedence over source and flow evidence. |

Uncovered and occluded cells write zero validity and `0xffffffff` for IDs or NaN for
probabilities. Optional `status.unresolvedCount` counts both states. Optional `status.complete`
equals one when every target pixel is covered. These outputs stay on the GPU.

Each band or mask is packed row-major with exactly `width × height` rows. Use disjoint output
storage ranges and keep them separate from input storage. Device binding limits apply. The
sampling kernel uses at most seven storage bindings. A warp uses at most seven command nodes
including the optional status reduction. Grid dimensions, sampling, format and bound views are
fixed at construction. The graph reads the current contents of those views on each submission.
Use distinct contributor IDs to propagate multiple bands in one graph.

For RAFT, supply the target frame as the first image and the previous frame as the second. Pass
RAFT’s output `flow` and connect `validity` and `status.complete` to `flowValidity` and
`flowComplete` when available. Convert SAM video `maskLogits` to an explicit ID or probability band
and pass its `status.complete` as `inputComplete` when available. `GPUModelTensorOutput.classIdBand`
and `GPUModelMaskDecoder.classIdBand` can be passed directly to the command contributor with their
`0xffffffff` no-data declaration. Supply target visibility separately.

### Associate warped and current-frame instances

For a nearest-neighbor `uint32` warp, supply `association` and `output.association` together.
`association.currentInstances` is an identity-calibrated, packed `uint32` buffer band on the
target grid. Zero is observed background, `0xffffffff` is no data, and zero in the optional
`uint32` validity band excludes the pixel. If supplied, `association.currentComplete` is a
one-row `uint32` certificate that must equal one, like `inputComplete` and `flowComplete`.

Set `previousInstanceCapacity` and `currentInstanceCapacity` to the exact lengths of their
packed `uint32` `previousInstanceIds` and `currentInstanceIds` views. Each table contains
strictly increasing positive application IDs, followed by optional `0xffffffff` padding. An
all-padding table represents an empty dictionary. Each capacity is 1 through
`MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT` (256). The graph reads the bands, dictionaries,
masks and certificates on each submission. Association adds seven command nodes and up to
270,348 bytes of scratch before alignment. The device must support at least seven storage
buffer bindings per shader stage. Warp grid and storage binding limits also apply.

The association domain contains pixels with a covered warp sample and a valid current sample.
Occluded and uncovered pixels contribute to neither instance area. Observed background on one
side contributes to the instance area on the other. For pairs with a positive intersection,
intersection over union (IoU) is `intersection / (previous area + current area - intersection)`.
Each instance selects its unique highest IoU by exact integer cross multiplication. Only a
reciprocal selection publishes a match. Ties and nonreciprocal selections are `ambiguous`.
An instance without positive overlap is `unmatched`.

Provide these packed views in both `output.association.previous` and
`output.association.current`, with one row per slot of the corresponding dictionary in input
order. Keep output ranges disjoint from input storage. Output views used in separate dispatches
can share an allocation when their logical ranges are disjoint. Views bound together for
association publication must also have disjoint aligned binding ranges.

| View | Format | Meaning |
| --- | --- | --- |
| `matchedInstanceIds` | `uint32` | Opposite application ID for a match. Otherwise `0xffffffff`. |
| `intersectionOverUnion` | `float32` | IoU for a match. Otherwise NaN. |
| `associationStatus` | `uint32` | `unmatched` (0), `matched` (1), `ambiguous` (2), `unavailable` (3) or `unused` (4). Use `RASTER_MASK_ASSOCIATION_STATUS` or `decodeRasterMaskAssociationStatus` to interpret the word. |

Provide two packed one-row `uint32` views in `output.association.status`. `complete = 1`
certifies the jointly observed domain, even when it is empty or contains ambiguous or unmatched
rows. Padding rows are `unused` on a complete submission. A failed certificate, malformed
dictionary or undeclared ID at a jointly observed pixel sets `complete = 0` and marks every
association row `unavailable`. `invalidCount` counts malformed dictionary rows once each,
including zero IDs, every live row after the first padding word and live IDs that are less than
or equal to their predecessor. When both dictionaries and all supplied certificates are valid,
`invalidCount` counts jointly observed pixels with an undeclared nonzero ID on either side once
per pixel. A failed certificate with valid dictionaries yields `invalidCount = 0`. Warp coverage
and `output.status` continue to describe the warp. Association results stay on the GPU.

#### Use labels from `addInstanceSegmentationRecipe`

Convert each frame’s `output.labels` before supplying the previous warp input or the current
association band. Encode each live recipe root, including root `0`, as `root + 1` in both
rasters and both ID dictionaries. Encode observed recipe background (`0xffffffff`) as
association background (`0`) in the rasters. Carry missing coverage in `input.validity` and
`association.currentInstances.validity`. Use per-pixel coverage from the caller, such as the
observed tile footprint. The recipe’s lineage validity is per prompt. Keep `0xffffffff` as
padding in the dictionaries.

The example uses identity flow and a visibility word of one at each pixel. `B` denotes recipe
background and `–` denotes dictionary padding. Both are `0xffffffff`. Pixels with validity zero
are excluded from the association domain regardless of the label payload.

| Frame | Recipe labels | Per-pixel validity | Association labels | Association dictionary |
| --- | --- | --- | --- | --- |
| Previous | `[0, 0, B, 2, 0, B]` | `[1, 1, 1, 1, 0, 1]` | `[1, 1, 0, 3, 1, 0]` | `[1, 3, –]` |
| Current | `[4, B, 4, 0, 4, 4]` | `[1, 1, 1, 1, 1, 0]` | `[5, 0, 5, 1, 5, 5]` | `[1, 5, –]` |

The jointly observed indices are `{0, 1, 2, 3}`. Previous root `0` (ID `1`) and current root
`4` (ID `5`) intersect at `{0}`. Their union is `{0, 1, 2}`, giving an IoU of `1/3`. Previous
root `2` (ID `3`) and current root `0` (ID `1`) match at `{3}` with IoU `1`.

{/* lens:GPURasterMaskWarp */}

## `GPURasterMaskWarpOperation`

Use `GPURasterMaskWarpOperation` in a `GPUGraph` with the same grid and sampling contract.
Supply `input.format` and graph value names for `input.values`, `flow.u`, `flow.v` and
`visibility`, plus names for any optional validity or completeness views. The named operation
declares `output.values` in the input format, `output.validity` and `output.coverage` as
`uint32` raster views, and any requested one-row `output.status.complete` and
`output.status.unresolvedCount` views.

For instance association, supply graph value names for both ID dictionaries,
`association.currentInstances.values`, optional `association.currentInstances.validity`, optional
`association.currentComplete` and every `output.association` destination. Dictionary capacities,
row order, formats and status semantics follow the command contributor contract.

## `GPURasterSceneFlow`

Add `graph.add(new GPURasterSceneFlow(props))` to compute one XYZ displacement in metres per
first-image pixel. Import the contributor and its parameter packer from
`@luma-contributors/analysis/raster-analysis`. Use `flow.u` and `flow.v` from `GPURasterOpticalFlow`
or another forward-flow producer with the same convention. Positive flow points right and down.
Both depth grids hold undistorted camera-axis Z in metres, with identity scale and offset and
no-data indicated by NaN or a zero band-validity word.

| Prop | Contract |
| --- | --- |
| `grid` | Shared integer `width` and `height` from 1 through 8192 and at most 8,388,608 pixels. |
| `flow` | Packed `float32` views `u` and `v`, each with one row per source pixel. |
| `firstDepth`, `secondDepth` | Packed `GPURasterBufferBand<'float32'>` with one value per pixel and optional `uint32` validity. |
| `predictedSecondDepth` | Optional packed `GPURasterBufferBand<'float32'>` of independently predicted second-camera Z, indexed by first-image pixel, with optional `uint32` validity. Supply with `output.rowStatus`. |
| `mask` | Optional source-aligned `uint32` view. Zero excludes the row on either route. |
| `inputComplete` | Optional one-row `uint32` view. Exactly one allows classification. |
| `parameters` | Packed `float32` view from `getGPURasterSceneFlowParameterValues`. Use 34 words for the mask-only route and 35 words for paired-depth visibility. |
| `spatialContext` | Native planar metric with metre units, the default. |
| `output` | Caller-owned packed displacement, validity and frame status. Supply a packed `rowStatus` view with `predictedSecondDepth`. Writable bindings must be disjoint. |

Use a caller-owned `GPUParameterBuffer` with format `float32` and length
`GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH` for the mask-only route or
`GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH` for paired-depth visibility. The cameras use
row-major 3 × 3 zero-skew intrinsics with integer pixel centres and row-major 3 × 4
world-to-camera extrinsics in the same right-handed metre frame. Camera axes point right,
down and forward. The packer also accepts `GPUSplatPerspectiveCamera` records and converts
their half-integer principal coordinates to this grid.
Near and far depths are inclusive and ordered within [2⁻¹²⁶, 2¹²⁶]. The host packer recovers each
camera centre from the original matrix before correcting the ray basis and subtracts the centres in
host precision before float32 encoding. Flow, depth, mask, calibration and certificate contents
may change on replay.

The operator checks finite flow against the inclusive centre-to-centre image extent. It keeps an
integer destination anchor and signed subpixel offsets and samples only depth taps with positive
bilinear weight. All contributing depths must be usable. The destination uses inverse-depth
interpolation. `maximumDepthDifference` rejects footprints whose contributing camera-Z depths
spread farther than the threshold in metres. Zero requires equal depths. Omission allows any
spread in the accepted range. Supply a source mask when correspondence visibility is known. The
optional [paired-depth check](#checking-visibility-with-paired-depths) compares the sampled depth
with a caller-supplied prediction.

Each depth uses its own camera. The GPU differences the scene-space anchor points and accounts for
camera translation before adding the rotated fractional destination ray. This preserves small
off-centre motions that could round away when subtracting full endpoints. The float32 envelope
bounds the magnitude of principal coordinates, pixel offsets, normalized ray components and
camera-space endpoints by 2¹²⁴. It covers the anchor, fractional term and their sum. Above one metre
the normalized ray limit decreases in proportion to reciprocal depth.

| Output | Contract |
| --- | --- |
| `displacement` | Packed `float32x3` source-grid displacement. Unknown motion is three NaNs. |
| `validity` | One `uint32` per source pixel. One marks a usable vector, including a valid zero. |
| `status.complete` | One `uint32`. One certifies accepted calibration and upstream certificate, when supplied, and classification of all rows, including unknown motion. |
| `status.approximation` | One `uint32`. One identifies inverse-depth resampling on accepted frames, including exact-centre matches. |

Rejected frames publish zero in both status words and classify all pixels as unknown. At the
maximum image size the packed XYZ output uses 96 MiB and the graph scratch uses 32 MiB. The
mask-only route uses three dispatches. Paired-depth visibility uses four dispatches and the same
scratch plane, plus a caller-owned `rowStatus` band of up to 32 MiB. Both routes use at most eight
storage bindings per dispatch. Inputs stay read-only and all bound ranges must fit the device.
Execution requires no readback.

### Checking visibility with paired depths

Supply `predictedSecondDepth` and `output.rowStatus` together to enable the check. Each prediction
is the independently predicted second-camera axial Z of the transported source point in metres.
Index it by **first-image pixel**. Use identity band scale and offset and a finite positive depth
within the second camera's inclusive near/far interval. A zero band-validity word or NaN marks
missing prediction evidence. `output.rowStatus` is a separate packed `uint32` view with one word
per source pixel.

Pass `visibilityDepthTolerance` to `getGPURasterSceneFlowParameterValues` to append the absolute
tolerance in metres to the existing 34 calibration and spread-threshold words. The encoded
tolerance must be zero or a positive normal float32 in [2⁻¹²⁶, 3.4028234663852886 × 10³⁸]. At zero
tolerance the GPU compares the positive depth words directly, including when their difference is
subnormal. The packer rejects values that encode as nonzero subnormals. A raw parameter view
with a nonzero subnormal tolerance rejects the frame. Prediction, validity and tolerance contents
can change on replay.

The GPU compares the prediction with the inverse-depth bilinear sample of `secondDepth` at the
forward-flow destination. Every positive-weight tap must be usable and the footprint must satisfy
`maximumDepthDifference`. A nearer observation beyond the tolerance indicates an occlusion. A
farther observation beyond the tolerance leaves the predicted point unobserved. The tolerance
boundary is inclusive. Admitted rows use the original observed sample and the same displacement
calculation as the mask-only route. Classification depends on prediction quality and the sampling
footprint, especially along depth boundaries.

| `GPU_RASTER_SCENE_FLOW_ROW_STATUS` | Value | Meaning |
| --- | ---: | --- |
| `unobserved` | 0 | Frame or mask rejected the row, depth evidence was missing or inconsistent, flow was nonfinite, or the lift yielded no usable motion. |
| `valid` | 1 | Paired depths agree and the vector is usable, including zero motion. |
| `occluded` | 2 | The observed surface is nearer than the prediction by more than the tolerance. |
| `outsideImage` | 3 | Finite forward flow leaves the rectangle of sampleable second-image pixel centres. |

Frame and mask rejection take precedence. Bounds are checked before depth evidence. Each rejected
row has zero validity and three NaNs for displacement. Rejected calibration, tolerance or input
completeness clears both frame status words and publishes `unobserved` for every row.

{/* lens:GPURasterSceneFlow */}

{/* parameters: GPURasterSceneFlow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterSceneFlow` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSceneFlow`.

- Packer: `getGPURasterSceneFlowParameterValues({
  firstCamera,
  secondCamera,
  maximumDepthDifference = FLOAT32_MAXIMUM,
  visibilityDepthTolerance
})`, writes `GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH` (34) without `visibilityDepthTolerance` or `GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH` (35) with `visibilityDepthTolerance` `float32` values.

Parameter-buffer settings packed by `getGPURasterSceneFlowParameterValues({
  firstCamera,
  secondCamera,
  maximumDepthDifference = FLOAT32_MAXIMUM,
  visibilityDepthTolerance
})`:

| Field | Type | Description |
|---|---|---|
| `firstCamera` | `GPUSplatPerspectiveCamera \| RasterSceneFlowCalibration` | Cameras share a right-handed scene frame in metres. Splat records retain their native grid. |
| `secondCamera` | `GPUSplatPerspectiveCamera \| RasterSceneFlowCalibration` | - |
| `maximumDepthDifference` (optional) | `number` | Maximum spread in metres among destination depths with positive interpolation weight. Zero requires equal depths. Omission allows any spread. |
| `visibilityDepthTolerance` (optional) | `number` | Absolute camera-Z tolerance in metres. The packed float32 value must be zero or positive normal. |

{/* /parameters */}

## `GPURasterSceneFlowOperation`

Use this operation in a `GPUGraph` with the same dimensions and named graph values. Supply each
depth as `{values, validity?}` and `flow` as `{u, v}`. The operation resolves the optional mask and
certificate and the packed parameters by name. It declares the same displacement and validity
formats and the two one-word status outputs.

For paired-depth visibility, pass the named `predictedSecondDepth` band as `{values, validity?}`
and give `output.rowStatus` a graph value name. Use the 35-word parameter view. The operation
declares one `uint32` status word per source pixel.
