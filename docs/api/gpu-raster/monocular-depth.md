# Monocular depth

## `GPURasterMonocularDepth`

`GPURasterMonocularDepth` estimates relative inverse depth from one RGB image using
the Depth Anything V2 Small architecture. Import it from
`@luma-contributors/analysis/raster-analysis`. Larger values indicate nearer surfaces
within the image. The values have no metric calibration, and the output follows the input
pixel grid.

| Prop | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | Input `width` and `height`, each from 1 through `maximumInputSize`. |
| `image` | Red, green and blue buffer bands in order. Each holds `width * height` row-major `float32` values in [0, 1]. Use identity scale and offset. Translate source no-data values into optional per-band `uint32` validity masks, with zero for missing. |
| `model` | Architecture matching the supplied weights. Defaults to `MONOCULAR_DEPTH_SMALL_MODEL`. |
| `maximumInputSize` | Per-axis limit in pixels, divisible by 14. Defaults to 518. |
| `weights.buffers` | Aligned packed `float32` views in the shard order returned by `getMonocularDepthWeightLayout`. |
| `weights.maximumBufferBytes` | Same packing limit used to prepare the shards. Defaults to 32 MiB. |
| `output.depth` | Caller-owned `float32` view with one row per input pixel. |
| `output.validity` | Optional caller-owned `uint32` view with one row per input pixel. |
| `output.status.complete` | Required caller-owned one-row `uint32` view. One means every RGB sample is present and in range and every final depth value is finite. |

The encoder applies ImageNet channel normalization. Each axis rounds independently to
the nearest 14-pixel multiple, with ties rounded up and a 14-pixel minimum. Patch-aligned
inputs bypass the initial resize. Other inputs use half-pixel bicubic sampling with
replicated boundaries. Depth returns to the original grid by align-corners bilinear
interpolation. This resolution policy preserves native scale up to patch rounding.

Attention spans all image patches and the class token. Any masked, nonfinite or
out-of-range RGB sample, or any nonfinite final depth, produces NaN throughout depth,
zero throughout validity and zero in `complete`. The GPU clears the invalid flag before
every submission and publishes status without readback. Dimensions, model, shard layout
and view topology are fixed at construction. Callers can refresh input and weight contents
before each submission.

Add the contributor with `graph.add(new GPURasterMonocularDepth(props))`. Follow the
[command-graph walkthrough](../README.md#first-run-exact-distance-field) for submission and
resource ownership.

{/* lens:GPURasterMonocularDepth */}

## `GPURasterMonocularDepthOperation`

Use the operation in a `GPUGraph` when inputs and outputs are named graph values.
Pass the target device for preflight, one value name for each RGB band and supplied
validity mask, and a name for each packed weight shard. The operation declares the named
depth and completeness outputs and the validity output when requested.

## Weights and resource limits

The default model uses 12 DINOv2 ViT-S/14 blocks with width 384, six attention heads
and an MLP width of 1,536. Its trained position table holds a 37 × 37 patch grid plus
the class token. Four DPT feature taps follow blocks 3, 6, 9 and 12. Custom block counts
use quartile taps and can share normalized features. The checkpoint is caller-supplied.
The Depth Anything V2 Small repository and checkpoint declare Apache-2.0.
[Repository license](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/LICENSE)
[Small model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)

`getMonocularDepthWeightLayout(model, maximumBufferBytes)` gives each tensor's shard,
float offset and shape. Weight groups start at 256-byte boundaries. Dense matrices,
including patch embedding, use K × N order. DPT convolutions keep checkpoint OIHW or IOHW
order. Pack zero biases for the four biasless DPT scratch convolutions. The layout retains
the unused mask token and deepest skip unit.

The [offline converter](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/extract-depth-anything-small.py)
reads the pinned original Small ZIP and emits a tensor layout and four little-endian
`.f32` shards with the default packing limit. It interprets the checkpoint's tensor metadata
without executing pickle instructions.

At 518 × 518 with the default model, the plan reports 207 command nodes, 99,142,144 bytes
of weights, a 34,345,472-byte largest bound range and 68,690,948 bytes of peak live logical
activations. The activation total excludes imported views and allocator slack, and attention
uses 6,000 bytes of workgroup storage. Each tensor binding and backing allocation must fit
its device limit. A shard can exceed the binding limit because each stage binds tensor
subviews. Construction also checks dispatch, workgroup and command-node limits.
Global attention work grows quadratically with patch count.

## Numerical coverage

The [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.node.spec.ts)
checks the packed layout, resource limits and constructor refusals. The
[WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.spec.ts)
uses the [independent float64 NumPy oracle](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/monocular-depth-reference.py)
for resized and native grids. It also covers masked input and replay with invalid RGB and
nonfinite final depth. Set `VITE_DEPTH_ANYTHING_SMALL_WEIGHTS` to the directory of packed
shards to enable the original-checkpoint comparison, including the packed projection
mutation check. The website generates illustrative weights in the scene. Supply real weights
for real output.
