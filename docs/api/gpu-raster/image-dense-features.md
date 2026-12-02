# Dense image features

## `GPUImageDenseFeatures`

Import `GPUImageDenseFeatures` from `@luma-contributors/analysis/raster-analysis` and add it
with `graph.add(new GPUImageDenseFeatures(props))`. It encodes one RGB image into a regular
grid of Vision Transformer features for similarity, clustering or classification.

| Prop | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | Pixel width and height. Both must be positive multiples of the patch edge. Resize or pad upstream as needed. |
| `image` | Three planar packed float32 buffer bands in red, green and blue order, with values in `[0, 1]` and optional uint32 validity per pixel. Use identity scale and offset and mark no-data with validity. |
| `weights` | Caller-owned packed float32 shards and their canonical layout. |
| `output` | Caller-owned views sized for the feature and status fields below. |
| `model` | Defaults to `IMAGE_DENSE_FEATURES_SMALL_MODEL`, the DINOv3 ViT-S/16 topology. |
| `maximumInputSize` | Construction limit in pixels on either image axis. Defaults to 512, subject to device and output limits. |

The encoder standardizes RGB using ImageNet means `[0.485, 0.456, 0.406]` and standard
deviations `[0.229, 0.224, 0.225]`. Patch centers follow the input image row and column
order. Retain the input's georeferencing when assigning coordinates to features.

### Outputs and composition

| Output | Packed layout |
| --- | --- |
| `patchEmbeddings` | Required float32 `[patchRows, patchColumns, embeddingWidth]` after final LayerNorm. |
| `patchValidity` | Optional uint32 `[patchRows, patchColumns]`. |
| `pixelEmbeddings` | Optional float32 `[height, width, embeddingWidth]`. Bilinear interpolation from patch centers, clamped at the image edges. A singleton patch axis is constant. |
| `pixelValidity` | Optional uint32 `[height, width]`. Requires `pixelEmbeddings`. |
| `status.complete` | Required one-word uint32. One when every RGB sample is present, finite and in range and every requested feature is finite. |

Each submission rewrites status. If completeness is zero, embeddings are NaN and supplied
validity words are zero. A complete result writes one to all supplied validity words. Band,
weight and output storage stays with the caller. When outputs share a physical buffer, create
disjoint aligned views of the same graph handle. The grid, model, weight layout and view
topology are fixed at construction. RGB samples, masks and weights can change between submissions.

Pass `patchEmbeddings` as `vectors`, `patchValidity` as `mask`,
`patchRows * patchColumns` as `pixelCount` and `embeddingWidth` as `dimensions` to
`GPURasterEmbeddingSimilarity`. Feature magnitudes can vary after LayerNorm.

To cluster the 384-channel default embeddings, reduce them with
[`GPURasterEmbeddingProjection`](./raster-embeddings.md#pca-to-rgb) using a caller-supplied
mean and basis. Pass its `output.projected` to `GPURasterEmbeddingKMeans` with `dimensions`
equal to the chosen `componentCount` (1 through 16). Use the patch validity mask in both
operations. Similarity and projection accept at most 1,024 input channels. Wider custom
models need a width-reduction step that accepts their full embedding width.

### Encoder variants

The default DINOv3 model uses 12 pre-norm blocks, 384 channels, six heads, four register
tokens, a 1,536-wide GELU feed-forward layer and LayerNorm epsilon `1e-5`. Tokens are ordered
CLS, registers, then patches. Only spatial query and key tokens receive axial RoPE. For patch
row `r` and column `c`, coordinates are `2 * (r + 0.5) / patchRows - 1` and
`2 * (c + 0.5) / patchColumns - 1`. With head width `d`, the first `d / 4` rotary pairs
use the row and the second `d / 4` use the column. Pair `j` within an axis uses angle
`2π * coordinate / 100^(j / (d / 4))`. Each pair draws one lane from each half of the head.
The projection masks the key bias. [DINOv3 paper](https://arxiv.org/html/2508.10104v1#S3.SS2)

DINOv2 mode uses a learned square position table, optional registers, ordinary QKV bias and
LayerNorm epsilon `1e-6`. The `legacy` mode uses Depth Anything V2's `+0.1` scale-factor offset
and replicated edges. The `bicubic` mode uses half-pixel coordinates with zero offset and
replicated edges. For the released DINOv2 ViT-S/14 register checkpoint, set `variant: 'dinov2'`,
`patchSize: 14`, `registerCount: 4`, `positionGridSize: 37` and
`positionInterpolation: 'antialiased'`. That mode uses separable Keys cubic with coefficient
−0.5, widens support on downsampled axes and normalizes the clipped taps. [DINOv2 register preset](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/backbones.py#L104-L116)

### Weight packing and construction limits

Use `getImageDenseFeaturesWeightLayout(model, maximumBufferBytes)` for `weights.layout`.
The shard ceiling defaults to 32 MiB. Supply one float32 view per `bufferLengths` entry in
layout order. Tensor offsets count float32 words and start on 256-byte boundaries. Transpose
checkpoint matrices to `[input, output]`. Flatten patch projection inputs in channel, patch
row, patch column order before transposing. Tensor keys are relative to the encoder. Pack
DINOv3 `storage_tokens` as `register_tokens`. The encoder generates the RoPE table. The packed
layout omits checkpoint mask-token and auxiliary norm parameters.

Callers supply weights and are responsible for their checkpoint licence. DINOv3 checkpoints
use Meta's gated licence. The Apache-2.0 Depth Anything V2 Small encoder topology is available
as `IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL`. [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [Depth Anything V2 Small model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)

Construction checks uint32 addressing, dispatch, workgroup storage, per-shard buffer size
and per-tensor binding size. For 384 channels, a 288 × 288 float32 pixel output fits in a
128 MiB storage binding, and a 512 × 512 output requires 384 MiB. Exact attention uses
quadratic work in token count and linear score scratch per workgroup. Each block adds eleven
commands within the graph command budget.

`weightByteLength` reports aggregate packed shard bytes. `peakActivationByteLength` reports
the largest live logical scratch set, excluding caller views and allocator slack. It is checked
against `maxBufferSize` as a conservative budget. `largestStorageBindingByteLength` accounts
for aligned prefixes of caller views. Graph declaration checks this bound on the target device
before registering transient buffers or creating commands.

Attention scores and softmax use float32. Large common scores can round distinct logits
together before softmax. For example, `2^25` and `2^25 + 1` round to the same score and receive
equal weights. Completeness records valid input and finite output.

{/* lens:GPUImageDenseFeatures */}

## `GPUImageDenseFeaturesOperation`

Use `GPUImageDenseFeaturesOperation` in a published `GPUGraph`. Pass the same device, grid
and model. Supply graph value names for each image band's `values` and any `validity`,
each float32 shard in `weights.buffers`, and each requested output, including
`output.patchEmbeddings` and `output.status.complete`. The operation declares their packed
lengths and formats from the grid and model.
