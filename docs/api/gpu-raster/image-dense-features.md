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

## `GPUImageObjectDetection`

Import `GPUImageObjectDetection` from `@luma-contributors/analysis/raster-analysis` and add
it with `graph.add(new GPUImageObjectDetection(props))`. It uses the RF-DETR Nano or Small
windowed DINOv2 ViT-S/16 backbone, one P4 feature map and a two-stage deformable decoder to
publish scored object boxes in the raster's native planar frame. Supply the corresponding
Apache-2.0 Nano or Small checkpoint. Those are the two supported models.
[RF-DETR paper](https://arxiv.org/abs/2511.09554) · [Model licensing](https://github.com/roboflow/rf-detr#license)

| Prop or setting | Contract |
| --- | --- |
| `device` | WebGPU device of the target command graph. |
| `grid` | 384 × 384 for Nano or 512 × 512 for Small, with an invertible float32 affine and area or point pixel interpretation. |
| `image` | Three unpadded, row-major float32 buffer bands in RGB order and in `[0, 1]`. Use optional uint32 band validity to mark missing pixels. The model applies ImageNet normalization. |
| `spatialContext` | Optional native planar context. Recognized geographic declarations are rejected. Available raster authority identifiers must agree with each other and with any declared frame CRS. |
| `model` | `'nano'` by default. Use `'small'` for the three-layer decoder. |
| `classCount` | 1–256 checkpoint logit columns, including reserved columns. Defaults to 91. |
| `weights` | Ordered, caller-owned float32 weight shards. The layout ceiling defaults to 32 MiB per shard. |
| `parameters` | Seven float32 words packed by `getGPUImageObjectDetectionParameterValues(grid, scoreThreshold)`. The numeric threshold is in `[0, 1]`, defaults to 0.5 and precedes the six affine coefficients. |
| `output` | Caller-owned `boxes`, `scores`, `classIds` and `queryIds` views, optional `pixelBoxes`, and five one-word status views. All supplied detection columns have the same capacity of 1–300 rows. |

Resize or resample upstream and supply the affine of the actual inference tile. Replay can
change RGB, validity, packed weights, threshold and affine contents. The constructor fixes
the model topology, grid dimensions, pixel interpretation and view layout. Bindings and
scratch, including tiled decoder attention summaries, must fit the WebGPU device limits.

### Detection rows and composition

The model ranks the top 300 query/class pairs in descending float32 sigmoid score order,
using query ID then class ID for ties. A query with a nonfinite logit contributes zero
eligible pairs. It keeps pairs with a score strictly greater than the threshold and a
numerically usable box intersecting the tile. Clipped-away boxes in the ranked prefix
leave gaps before stable compaction. Multiple classes can share a query. The operator
clips to pixel edges, shifts point-grid edge coordinates by half a cell, then transforms
all four corners through the affine and encloses them in a planar axis-aligned box.

| Output | Packed layout |
| --- | --- |
| `boxes` | `float32x4` rows in minimum X, minimum Y, maximum X, maximum Y order. |
| `pixelBoxes` (optional) | Packed `float32x4` `[left, top, right, bottom]` in original inference-tile pixels, aligned row for row with `boxes`. |
| `scores` | Float32 sigmoid scores in descending order. |
| `classIds`, `queryIds` | Uint32 checkpoint class columns and zero-based decoder query IDs. |
| `status.count` | Live row count shared by all supplied detection columns. |
| `status.requiredCount` | Number of survivors after clipping and score filtering, before caller capacity. |
| `status.overflow` | One when caller capacity drops one or more surviving rows. |
| `status.invalidCount` | Number of final query rows with unusable numerics during publication. |
| `status.complete` | One for a usable frame with no invalid final query rows and no capacity loss. |

Only `[0, status.count)` is live. Invalid RGB, failed neural stages or invalid frame
parameters produce zero live rows and `complete = 0`. A valid empty frame has
`complete = 1`. Resolve class IDs through the checkpoint's category mapping. To suppress
overlap with [`GPUInstanceDeduplication`](./raster-patches.md#gpuinstancededuplication),
resolve the count, check completeness and create exact-length box, score and class subviews
within its coordinate and area bounds. A device-only handoff requires a consumer that
accepts the live count and completeness views.

### Tile-pixel boxes and grounding

Both RF-DETR and D-FINE accept `output.pixelBoxes` as a caller-owned packed `float32x4`
view with exactly `output.boxes.length` rows. The pixel view can share backing storage
with other destinations when their logical byte ranges are disjoint. Keep output buffers
separate from detector inputs.

Each pixel row is clipped to the original inference tile. Edges span zero to the tile
size on both area and point grids. The half-pixel shift for point grids applies when
forming the world envelope. Read the same `[0, status.count)` prefix in every column.
A query retained for multiple classes repeats its pixel box on those rows.

Publication requires finite float32 world bounds with positive extent on both axes.
An intersecting query whose affine envelope collapses at float32 precision contributes
one to `status.invalidCount`, clears `status.complete` and contributes no row to either
box column. Choose an affine frame and units that resolve the smallest world boxes of
interest. Requesting `pixelBoxes` adds one dispatch with four storage bindings and keeps
the decoded box view live through compaction.

For a selected detection, call `getGPUDetectionBoxPrompt(graph, pixelBoxes, row, count)`
from `@luma-contributors/analysis/raster-analysis`. Pass the resulting four-scalar view as
the `box` prompt to SAM or SAM 2 on the same inference tile. Supply the live count from
the same detection submission and check the detector status before using the selected row.
The helper borrows the box buffer and excludes the unused capacity after `count`.

For grounded and ungrounded tiles, pass `boxes`, `pixelBoxes`, `queryIds` and the full `status` as
`detections` to the [TinyCLIP recipe](./segment-anything.md#addtinyclippromptextractionrecipe).
On ungrounded tiles the recipe forwards the tile-local boxes and supported detector status
views directly to instance segmentation.
Reserve at most eight slots across all tiles, counting detector capacities and explicit
prompts. Two explicit prompts leave six detector slots. When more rows qualify than
capacity, `requiredCount` exceeds `count`, `overflow` is one and `complete` is zero.
TinyCLIP can select from the available prefix and carries that loss into selection
and labeling completeness.

### Weight layout and qualification

Use `getImageObjectDetectionWeightLayout({model, classCount, maximumBufferBytes})`.
Allocate each entry in `bufferLengths` in float32 words. Supply the same shard budget to the
contributor and place each tensor in `buffers[tensor.buffer]` at word offset `tensor.offset`.
Offsets are aligned to 256 bytes.

- Prefix the DINOv2 tensor keys described above with `backbone.`. Use the checkpoint's
  detection-tuned projection and native position table. Flatten the patch projection in
  RGB, kernel row, kernel column order. Concatenate attention projections and biases in
  Q, K, V order and map LayerScale parameters to `ls1.gamma` and `ls2.gamma`.
- Pack pointwise projector and affine matrices in `[input, output]` order. The six spatial
  projector kernels use `[output, input, kernel row, kernel column]`. Map the P4 projector's
  `stages.0.0` C2f weights to `projector` and its `stages.0.1` normalization to `projector.norm`.
- Use group zero for encoder proposal weights and the first 300 rows of
  `refpoint_embed.weight` and `query_feat.weight`. Split each decoder self-attention
  `in_proj_weight` and `in_proj_bias` into its named query, key and value tensors.

Four nonoverlapping backbone windows each get a CLS token. Blocks 3, 6 and 9, counted from
zero, attend across windows. Normalized taps after stages 3, 6, 9 and 12 are unwindowed and
concatenated. The encoder ranks patch-centre anchors. Nano uses two decoder layers and Small
uses three, with eight self-attention heads and sixteen deformable attention heads per layer.
The decoder uses fixed initial references across layers. Its final box regression uses the
learned query features. Proposal ties use ascending patch row ID. Upstream Top-K may order
ties differently. Synthetic fixtures cover GPU execution and publication. Parity with real
Nano and Small checkpoints against the original PyTorch forward pass remains unverified.

{/* lens:GPUImageObjectDetection */}

{/* parameters: GPUImageObjectDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImageObjectDetection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImageObjectDetection`.

- Packer: `getGPUImageObjectDetectionParameterValues(grid, scoreThreshold?)`, writes the `float32` parameter view.
  - `scoreThreshold` (`unknown`)

Parameter-buffer settings packed by `getGPUImageObjectDetectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `affine` | `readonly [number, number, number, number, number, number]` | Pixel-to-world matrix: x = a * column + b * row + c, y = d * column + e * row + f. |
| `width` | `number` | - |
| `height` | `number` | - |
| `pixelInterpretation` | `'area' \| 'point'` | Area pixels are addressed at their centers; point pixels already identify their centers. |
| `coordinateReferenceSystem` (optional) | `GPURasterCoordinateReferenceSystem` | - |

{/* /parameters */}

## `GPUImageObjectDetectionOperation`

Use `GPUImageObjectDetectionOperation` in a published `GPUGraph`. Supply graph value names
for each RGB band, any validity view, each weight shard, the seven packed parameter words and
the detection and status outputs. Supply `output.pixelBoxes` as a distinct graph value
name to declare the optional `float32x4` output. All supplied detection columns have
length `outputCapacity`.
The model, grid, class count and status semantics are the same as for the command contributor.

## `GPUDFineObjectDetectionHead`

Import `GPUDFineObjectDetectionHead` from `@luma-contributors/analysis/raster-analysis` and add
it with `graph.add(new GPUDFineObjectDetectionHead(props))`. Select `model: 'nano'` or
`model: 'small'` and supply the tensors from one 640 × 640 tile. Run the image encoder and
decoder upstream. If you resize or pad the image, supply the grid for the resulting model tile.

| Input | Contract |
|---|---|
| `grid` | Planar 640 × 640 raster metadata with the model tile's pixel interpretation and affine. |
| `decoderQueries` | Three packed row-major float32 outputs before the heads, in decoder-layer order, with the same 300 queries per view. Nano uses shape `[300, 128]` and Small uses `[300, 256]`. |
| `referenceBoxes` | A packed row-major `[300, 4]` float32 view of sigmoid encoder proposals in `[centerX, centerY, width, height]` order. Each component is in `[0, 1]`. |
| `weights` | Ordered caller-packed float32 shards from `getDFineObjectDetectionHeadWeightLayout({model, classCount, maximumBufferBytes})`. |
| `parameters` | Seven float32 words from `getGPUImageObjectDetectionParameterValues(grid, scoreThreshold)`. The threshold defaults to 0.5, lies in `[0, 1]` and precedes the six affine coefficients. |

The weight layout gives shard lengths in float32 words and named tensor shapes and offsets
relative to each shard. Pack PyTorch linear weights in `[input, output]` order. Match the
contributor's model, class count and shard limit. `classCount` is 1–256 and defaults to 80.
Shard view starts and tensor offsets are aligned to 256 bytes. The default and maximum shard
limit is 4 MiB, and every tensor must fit the chosen limit. The largest planned scratch binding
is at most 512 KiB. Device buffer, binding, workgroup and dispatch limits also apply.

The head refines the initial references with sigmoid and integrates the accumulated
33-bin distributions on each side against the non-uniform D-FINE projection. The final
localization-quality network uses the four largest per-side softmax probabilities and their
mean. Its scalar adds to every class logit for that query before sigmoid ranking.

The head ranks the top 300 query/class pairs by float32 sigmoid score before filtering.
Ties use query-major, class-minor order. It keeps eligible boxes that intersect the tile with
`score > scoreThreshold`. Pairs below the top-300 cutoff never fill removed rows. The head
clips the boxes in tile space, subtracts half a pixel for point pixels, then applies the affine
and takes the planar envelope in native axis units.

All supplied detection columns have the same capacity of 1–300 rows. Read only the
first `status.count` rows. See [tile-pixel boxes and grounding](#tile-pixel-boxes-and-grounding)
for the optional view and the shared publication rules.

| Output | Meaning |
|---|---|
| `boxes` | `float32x4` planar envelopes in `[minimumX, minimumY, maximumX, maximumY]` order. |
| `pixelBoxes` (optional) | Packed `float32x4` `[left, top, right, bottom]` in original inference-tile pixels, aligned row for row with `boxes`. |
| `scores` | `float32` sigmoid scores in descending order. |
| `classIds`, `queryIds` | `uint32` zero-based class columns and decoder query IDs. |
| `status.count` | Live rows written, bounded by capacity. |
| `status.requiredCount` | Exact number of ranked pairs surviving the filters before the capacity clamp. |
| `status.overflow` | One when capacity discards a surviving row. |
| `status.invalidCount` | Unusable query rows in a valid frame. A fully clipped finite box remains a valid query. |
| `status.complete` | One when the frame is valid and there are no unusable queries or capacity overflow. |

An invalid reference component or nonfinite corner distribution yields a zero-extent box
before box arithmetic. The query's finite scores still participate in the top-300 cutoff.
A nonfinite score-head bias, failed neural finiteness check, or invalid affine or threshold
invalidates the frame and sets all five status words to zero. Use input ranges and weights
that keep float32 intermediates finite. Arithmetic overflow behavior can vary by device.

Replay can replace the query, reference, weight and frame parameter contents. The model,
grid dimensions and pixel interpretation, spatial context, view shapes, shard layout and
output capacity are fixed at construction. Keep input and output buffers disjoint.
Image-to-decoder execution, released-checkpoint parity and performance measurements are open.

The head equations and topology are described in the [D-FINE paper](https://arxiv.org/abs/2410.13842)
and the [D-FINE inference-head source](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py).

{/* lens:GPUDFineObjectDetectionHead */}

{/* parameters: GPUDFineObjectDetectionHead generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDFineObjectDetectionHead` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDFineObjectDetectionHead`.

- Packer: `getGPUImageObjectDetectionParameterValues(grid, scoreThreshold?)`, writes the `float32` parameter view.
  - Input port: `parameters`.
  - `scoreThreshold` (`unknown`)

Parameter-buffer settings packed by `getGPUImageObjectDetectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `affine` | `readonly [number, number, number, number, number, number]` | Pixel-to-world matrix: x = a * column + b * row + c, y = d * column + e * row + f. |
| `width` | `number` | - |
| `height` | `number` | - |
| `pixelInterpretation` | `'area' \| 'point'` | Area pixels are addressed at their centers; point pixels already identify their centers. |
| `coordinateReferenceSystem` (optional) | `GPURasterCoordinateReferenceSystem` | - |

{/* /parameters */}

## `GPUDFineObjectDetectionHeadOperation`

Use `GPUDFineObjectDetectionHeadOperation` in a published `GPUGraph`. Supply graph value
names for the three decoder views, encoder references, ordered weight shards, the seven frame
parameter words, and the detection and status outputs. Supply `output.pixelBoxes` as a
distinct graph value name to declare the optional `float32x4` output. All supplied
detection columns have length `outputCapacity`. Heads with distinct ports can share
the same diagnostic ID in one graph because each lowering uses private scratch names.
