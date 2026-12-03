# Multiview depth

## `GPUImageMultiviewDepth`

`GPUImageMultiviewDepth` uses the Depth Anything 3 Small image-only route to estimate
relative camera-space depth and camera matrices jointly for RGB views of one scene.
Import it from `@luma-contributors/analysis/raster-analysis`. Depth and camera
translations share an arbitrary scale in the model's local scene frame. Metric use
requires scene calibration.

| Prop | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | Common processed `width` and `height`. Each axis is 14–518 pixels, in multiples of 14. |
| `viewCount` | One to eight views in input order. |
| `image` | Red, green and blue buffer bands in order. Each packs `[viewCount, height, width]` as row-major `float32` in [0, 1], with identity scale and offset. Use an optional `uint32` validity plane per band, with zero for missing. |
| `weights.buffers` | Packed `float32` graph views in the order returned by `getMultiviewDepthWeightLayout`. |
| `weights.maximumShardBytes` | Packing limit used for the supplied shards. Defaults to 8 MiB. |
| `referenceViewStrategy` | `'saddle-balanced'` by default. `'first'` always uses view zero. |
| `output.depth` | Positive relative camera-space Z, one `float32` per input pixel. |
| `output.confidence` | Model confidence `1 + exp(logit)`, one `float32` per input pixel. |
| `output.validity` | Optional `uint32` per input pixel. One for every pixel of a complete scene. |
| `output.extrinsics` | Row-major `float32 [viewCount, 3, 4]` matrices mapping world to OpenCV camera coordinates. |
| `output.intrinsics` | Row-major `float32 [viewCount, 3, 3]` matrices with focal lengths in pixels and principal point `(width / 2, height / 2)`. |
| `output.status.complete` | One `uint32`. One means usable depth and camera predictions for every supplied view. |

Prepare the common image grid before inference. The contributor applies ImageNet normalization
and preserves input view and row order in its pixel outputs. The ViT-S/14 encoder alternates
per-view and cross-view attention from zero-based block 4. The depth decoder combines features
from blocks 5, 7, 9 and 11. With at least three views,
`'saddle-balanced'` scores the class tokens entering zero-based block 3 and injects the
learned reference token at block 4. It uses view zero with one or two views.
`'first'` bypasses scoring.

Invalid RGB, unusable reference metrics or a nonfinite neural stage or unusable prediction
clear completeness and write NaN to all float outputs and zero to the optional validity
plane. Reference scoring requires finite metrics, nonzero directions and nonzero float32
norm and cosine divisors. The camera matrix destinations may share an allocation at disjoint
logical ranges. The depth, confidence, validity and completeness destinations require
disjoint aligned binding ranges.

Add the contributor with `graph.add(new GPUImageMultiviewDepth(props))`. Dimensions,
reference strategy, shard layout and view topology are fixed at construction. The caller
can refresh RGB, validity and weight contents before each submission. The contributor
publishes status without readback. The implementation covers the image-only camera decoder.
Camera conditioning and ray-derived poses are separate upstream routes.

{/* lens:GPUImageMultiviewDepth */}

## `GPUImageMultiviewDepthOperation`

Use the operation in a `GPUGraph` when inputs and outputs are named graph values.
Supply each RGB band as `{values: name, validity?: name}`, shard names in
`weights.buffers` and names for each destination, including the one-row
`output.status.complete`. The operation declares exact output formats and lengths
and lowers to the same contributor with one packed view per port.

## Weights and resource limits

Use `packMultiviewDepthSafetensors(bytes, maximumShardBytes)` to validate and pack the
caller-supplied DA3-SMALL `model.safetensors`. It reads the required checkpoint tensor
names and shapes, accepts F32, F16 and BF16, and returns float32 shards. Additional
checkpoint tensors are allowed. Upload the shards in order as graph storage views.
`getMultiviewDepthWeightLayout(maximumShardBytes)` provides the tensor names, shapes,
shard indices and float offsets, plus the exact shard lengths.

The packer aligns tensors at 256-byte boundaries. Its shard ceiling is a multiple of
256 bytes and at most 1 GiB. Each tensor must fit its shard and the device's binding
limit. Shards, activations and dispatches are further bounded by the device's buffer,
storage alignment, binding and compute limits. Cross-view attention evaluates every key
in tiles and streams query stripes with summary bindings at most 32 MiB each. Its work
grows quadratically with the combined token count.

The upstream source and the DA3-SMALL checkpoint are Apache-2.0. The website uses
synthetic RGB and deterministic illustrative weights. Real inference requires the
checkpoint. [Upstream source](https://github.com/ByteDance-Seed/Depth-Anything-3)
· [DA3-SMALL model card](https://huggingface.co/depth-anything/DA3-SMALL)
· [Small configuration](https://huggingface.co/depth-anything/DA3-SMALL/blob/main/config.json)

## Numerical coverage

The [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.node.spec.ts)
covers weight packing, construction and graph lowering. The
[WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.spec.ts)
compares reduced-width illustrative tensors with a float64 reference, including
cross-view attention, both reference strategies and replay after an invalid input.
Numerical parity with the released checkpoint remains to be verified.
