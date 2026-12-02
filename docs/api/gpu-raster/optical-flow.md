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
