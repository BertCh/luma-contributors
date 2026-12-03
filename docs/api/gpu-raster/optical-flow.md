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

{/* lens:GPURasterMaskWarp */}

## `GPURasterMaskWarpOperation`

Use `GPURasterMaskWarpOperation` in a `GPUGraph` with the same grid and sampling contract.
Supply `input.format` and graph value names for `input.values`, `flow.u`, `flow.v` and
`visibility`, plus names for any optional validity or completeness views. The named operation
declares `output.values` in the input format, `output.validity` and `output.coverage` as
`uint32` raster views, and any requested one-row `output.status.complete` and
`output.status.unresolvedCount` views.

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
| `mask` | Optional source-aligned `uint32` view. Zero excludes unknown flow and known occlusions. |
| `inputComplete` | Optional one-row `uint32` view. Exactly one allows classification. |
| `parameters` | Packed 34-word `float32` view from `getGPURasterSceneFlowParameterValues`. |
| `spatialContext` | Native planar metric with metre units, the default. |
| `output` | Caller-owned packed displacement, validity and status with disjoint writable bindings. |

Use a caller-owned `GPUParameterBuffer` with format `float32` and length
`GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH` for the packed camera and threshold values. The cameras use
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
spread in the accepted range. A valid depth may belong to an occluder, so supply a visibility mask
when correspondence visibility is known.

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
operator has three dispatches and uses at most eight storage bindings per dispatch. Inputs stay
read-only and all storage ranges must fit the device. Execution requires no readback.

{/* lens:GPURasterSceneFlow */}

{/* parameters: GPURasterSceneFlow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterSceneFlow` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSceneFlow`.

- Packer: `getGPURasterSceneFlowParameterValues({
  firstCamera,
  secondCamera,
  maximumDepthDifference = FLOAT32_MAXIMUM
})`, writes `GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH` (34) `float32` values.

Parameter-buffer settings packed by `getGPURasterSceneFlowParameterValues`:

| Field | Type | Description |
|---|---|---|
| `firstCamera` | `GPUSplatPerspectiveCamera` | Cameras share a right-handed scene frame in metres. viewMatrix maps scene to camera. |
| `secondCamera` | `GPUSplatPerspectiveCamera` | - |
| `maximumDepthDifference` (optional) | `number` | Maximum spread in metres among destination depths with positive interpolation weight. Zero requires equal depths. Omission allows any spread. |

{/* /parameters */}

## `GPURasterSceneFlowOperation`

Use this operation in a `GPUGraph` with the same dimensions and named graph values. Supply each
depth as `{values, validity?}` and `flow` as `{u, v}`. The operation resolves the optional mask and
certificate and the packed parameters by name. It declares the same displacement and validity
formats and the two one-word status outputs.
