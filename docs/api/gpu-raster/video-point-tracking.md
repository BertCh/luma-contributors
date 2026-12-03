# BootsTAPIR video point tracking

## `GPUVideoPointTracking`

Track caller-selected image points through an offline RGB clip with BootsTAPIR v2.
Import `GPUVideoPointTracking` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPUVideoPointTracking(props))`.

| Prop | Contract |
| --- | --- |
| `device` | The WebGPU device used by the command graph. |
| `grid`, `frameCount` | Source width and height, up to 4096 pixels per axis, and 1–64 frames. |
| `queryCount`, `queries` | 1–256 queries, packed `float32` rows as (frame, y, x). |
| `video`, `mask` | Packed `float32` in [frame, y, x, RGB] order, normalized to [−1, 1]. An optional packed `uint32` mask has one row per pixel per frame. |
| `weights` | Packed `float32` tensor views keyed by PyTorch state-dict name. Use `getBootsTapirWeightLayout()` for shapes and names. |
| `initialGrid` | Defaults to 256 × 256. Each model axis is 16–512 pixels in multiples of 16. |
| `refinementGrids` | One to three ordered model grids. Defaults to a single grid at `initialGrid`. |
| `maximumIterations` | From zero through four rounds per scheduled grid. Defaults to the full schedule. |
| `output` | Required caller-owned destinations listed below. |

Frame indices are zero-based integers. Coordinates use the upper-left edge as the origin and
the first pixel center at (0.5, 0.5). The optional `spatialContext` is planar with metric
`none`, without a spatial frame or datum. Frame order is the time axis.

The pinned offline PyTorch architecture uses 218 tensor views and 54,699,335 float32
parameters, about 209 MiB of weights. Preserve contiguous OI, OIHW and grouped OIK
coefficient order. Weight tensors can share read-only storage. Split them across buffers to fit
device limits. The caller supplies the weights and loads any checkpoint.

The preactivation ResNet V2 with instance normalization and five extra convolution blocks
produces the features. Dense low-resolution query-to-frame correlation initializes position.
The initializer takes the first maximum of a temperature-20 float32 softmax and computes a
probability centroid within a strict radius of five feature-grid cells. On the query frame,
initialization uses the supplied anchor. The learned temporal mixer can then move it while
updating position, occlusion, expected distance and descriptors. Each round samples three 7 × 7
correlation neighborhoods.

When advancing to another refinement grid, positions carry forward, logits reset to the
initialization values and descriptors are sampled again. The result is the mean of the visited
grids' final predictions. A partially run grid contributes its last executed round. Zero rounds
publish initialization.

| Output | Contract |
| --- | --- |
| `positions` | `2 * queryCount * frameCount` packed floats as x, y in source raster coordinates. Finite positions can be outside the source frame. |
| `occlusion` | One occlusion logit per query and frame. Larger logits indicate higher occlusion risk. |
| `expectedDistance` | One logit per query and frame for the risk of localization error. |
| `validity` | One `uint32` per query and frame. One means the prediction is usable. |
| `status.complete` | One if the full schedule ran and every trajectory row is valid. |
| `status.iterationCount` | Number of executed refinement rounds. |
| `status.iterationLimitReached` | One if the round budget shortened the configured schedule. |

Each status is a one-row `uint32` view. Supply distinct backing storage for writable outputs,
separate from inputs. The caller can classify a valid row as visible using
`(1 - sigmoid(occlusion)) * (1 - sigmoid(expectedDistance)) > 0.5`.

An invalid RGB sample or zero mask word invalidates the entire clip. A malformed query
invalidates its own trajectory. A failed shared neural-stage certificate invalidates the
submission, including failures in intermediate descriptors. Invalid rows have NaN float
outputs and zero validity. Clip-wide evidence resets on replay. Refinement follows the
configured schedule without a data-dependent convergence test.

Square model grids define the pinned PyTorch parity scope. Rectangular grids use independent
axis scaling, while the pinned sampler uses feature height for both axes. Keep terminal
position and logit components within absolute magnitude `1e38` to keep their sum in float32
range across three grids. A nonfinite sum invalidates its row. Storage and dispatch limits can
narrow the supported combinations of frame count, pixel count, model axes and query count.

{/* lens:GPUVideoPointTracking */}

## `GPUVideoPointTrackingOperation`

Use this form in a `GPUGraph` with `VideoPointTrackingOperationProps`. Pass logical graph names
for `video`, `queries`, the optional `mask` and each weight tensor. Provide names for all four
trajectory destinations and all three status fields. The operation declares the output shapes
from the frame and query counts. Both forms allow input buffer contents to change on replay
with the same topology, dimensions and round budget.

## Model and evidence

The implementation follows the [pinned Apache-2.0 PyTorch model](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/torch/tapir_model.py)
and its [network definitions](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/torch/nets.py).
The GPU regression fixture compares sparse, deterministic weights against the unmodified
offline model in CPU PyTorch 2.10.0. It exercises real encoder taps, distinct-frame query
extraction, dense cost-volume order and a nonzero final mixer block. The published checkpoint
bytes still need independent layout and parity verification. The website preview uses
deterministic illustrative weights.
