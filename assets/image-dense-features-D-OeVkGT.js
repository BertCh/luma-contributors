var e={slug:`api/gpu-raster/image-dense-features`,title:`Dense image features`,html:`<h1 id="dense-image-features">Dense image features</h1>
<h2 id="gpuimagedensefeatures"><code>GPUImageDenseFeatures</code></h2>
<p>Import <code>GPUImageDenseFeatures</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it
with <code>graph.add(new GPUImageDenseFeatures(props))</code>. It encodes one RGB image into a regular
grid of Vision Transformer features for similarity, clustering or classification.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>device</code></td>
<td>WebGPU device of the target command graph.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>Pixel width and height. Both must be positive multiples of the patch edge. Resize or pad upstream as needed.</td>
</tr>
<tr>
<td><code>image</code></td>
<td>Three planar packed float32 buffer bands in red, green and blue order, with values in <code>[0, 1]</code> and optional uint32 validity per pixel. Use identity scale and offset and mark no-data with validity.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Caller-owned packed float32 shards and their canonical layout.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned views sized for the feature and status fields below.</td>
</tr>
<tr>
<td><code>model</code></td>
<td>Defaults to <code>IMAGE_DENSE_FEATURES_SMALL_MODEL</code>, the DINOv3 ViT-S/16 topology.</td>
</tr>
<tr>
<td><code>maximumInputSize</code></td>
<td>Construction limit in pixels on either image axis. Defaults to 512, subject to device and output limits.</td>
</tr>
</tbody>
</table>
<p>The encoder standardizes RGB using ImageNet means <code>[0.485, 0.456, 0.406]</code> and standard
deviations <code>[0.229, 0.224, 0.225]</code>. Patch centers follow the input image row and column
order. Retain the input's georeferencing when assigning coordinates to features.</p>
<h3 id="outputs-and-composition">Outputs and composition</h3>
<table>
<thead>
<tr>
<th>Output</th>
<th>Packed layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>patchEmbeddings</code></td>
<td>Required float32 <code>[patchRows, patchColumns, embeddingWidth]</code> after final LayerNorm.</td>
</tr>
<tr>
<td><code>patchValidity</code></td>
<td>Optional uint32 <code>[patchRows, patchColumns]</code>.</td>
</tr>
<tr>
<td><code>pixelEmbeddings</code></td>
<td>Optional float32 <code>[height, width, embeddingWidth]</code>. Bilinear interpolation from patch centers, clamped at the image edges. A singleton patch axis is constant.</td>
</tr>
<tr>
<td><code>pixelValidity</code></td>
<td>Optional uint32 <code>[height, width]</code>. Requires <code>pixelEmbeddings</code>.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>Required one-word uint32. One when every RGB sample is present, finite and in range and every requested feature is finite.</td>
</tr>
</tbody>
</table>
<p>Each submission rewrites status. If completeness is zero, embeddings are NaN and supplied
validity words are zero. A complete result writes one to all supplied validity words. Band,
weight and output storage stays with the caller. When outputs share a physical buffer, create
disjoint aligned views of the same graph handle. The grid, model, weight layout and view
topology are fixed at construction. RGB samples, masks and weights can change between submissions.</p>
<p>Pass <code>patchEmbeddings</code> as <code>vectors</code>, <code>patchValidity</code> as <code>mask</code>,
<code>patchRows * patchColumns</code> as <code>pixelCount</code> and <code>embeddingWidth</code> as <code>dimensions</code> to
<code>GPURasterEmbeddingSimilarity</code>. Feature magnitudes can vary after LayerNorm.</p>
<p>To cluster the 384-channel default embeddings, reduce them with
<a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#pca-to-rgb"><code>GPURasterEmbeddingProjection</code></a> using a caller-supplied
mean and basis. Pass its <code>output.projected</code> to <code>GPURasterEmbeddingKMeans</code> with <code>dimensions</code>
equal to the chosen <code>componentCount</code> (1 through 16). Use the patch validity mask in both
operations. Similarity and projection accept at most 1,024 input channels. Wider custom
models need a width-reduction step that accepts their full embedding width.</p>
<h3 id="encoder-variants">Encoder variants</h3>
<p>The default DINOv3 model uses 12 pre-norm blocks, 384 channels, six heads, four register
tokens, a 1,536-wide GELU feed-forward layer and LayerNorm epsilon <code>1e-5</code>. Tokens are ordered
CLS, registers, then patches. Only spatial query and key tokens receive axial RoPE. For patch
row <code>r</code> and column <code>c</code>, coordinates are <code>2 * (r + 0.5) / patchRows - 1</code> and
<code>2 * (c + 0.5) / patchColumns - 1</code>. With head width <code>d</code>, the first <code>d / 4</code> rotary pairs
use the row and the second <code>d / 4</code> use the column. Pair <code>j</code> within an axis uses angle
<code>2π * coordinate / 100^(j / (d / 4))</code>. Each pair draws one lane from each half of the head.
The projection masks the key bias. <a href="https://arxiv.org/html/2508.10104v1#S3.SS2">DINOv3 paper</a></p>
<p>DINOv2 mode uses a learned square position table, optional registers, ordinary QKV bias and
LayerNorm epsilon <code>1e-6</code>. The <code>legacy</code> mode uses Depth Anything V2's <code>+0.1</code> scale-factor offset
and replicated edges. The <code>bicubic</code> mode uses half-pixel coordinates with zero offset and
replicated edges. For the released DINOv2 ViT-S/14 register checkpoint, set <code>variant: 'dinov2'</code>,
<code>patchSize: 14</code>, <code>registerCount: 4</code>, <code>positionGridSize: 37</code> and
<code>positionInterpolation: 'antialiased'</code>. That mode uses separable Keys cubic with coefficient
−0.5, widens support on downsampled axes and normalizes the clipped taps. <a href="https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/backbones.py#L104-L116">DINOv2 register preset</a></p>
<h3 id="weight-packing-and-construction-limits">Weight packing and construction limits</h3>
<p>Use <code>getImageDenseFeaturesWeightLayout(model, maximumBufferBytes)</code> for <code>weights.layout</code>.
The shard ceiling defaults to 32 MiB. Supply one float32 view per <code>bufferLengths</code> entry in
layout order. Tensor offsets count float32 words and start on 256-byte boundaries. Transpose
checkpoint matrices to <code>[input, output]</code>. Flatten patch projection inputs in channel, patch
row, patch column order before transposing. Tensor keys are relative to the encoder. Pack
DINOv3 <code>storage_tokens</code> as <code>register_tokens</code>. The encoder generates the RoPE table. The packed
layout omits checkpoint mask-token and auxiliary norm parameters.</p>
<p>Callers supply weights and are responsible for their checkpoint licence. DINOv3 checkpoints
use Meta's gated licence. The Apache-2.0 Depth Anything V2 Small encoder topology is available
as <code>IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL</code>. <a href="https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md">DINOv3 License</a> · <a href="https://huggingface.co/depth-anything/Depth-Anything-V2-Small">Depth Anything V2 Small model card</a></p>
<p>Construction checks uint32 addressing, dispatch, workgroup storage, per-shard buffer size
and per-tensor binding size. For 384 channels, a 288 × 288 float32 pixel output fits in a
128 MiB storage binding, and a 512 × 512 output requires 384 MiB. Exact attention uses
quadratic work in token count and linear score scratch per workgroup. Each block adds eleven
commands within the graph command budget.</p>
<p><code>weightByteLength</code> reports aggregate packed shard bytes. <code>peakActivationByteLength</code> reports
the largest live logical scratch set, excluding caller views and allocator slack. It is checked
against <code>maxBufferSize</code> as a conservative budget. <code>largestStorageBindingByteLength</code> accounts
for aligned prefixes of caller views. Graph declaration checks this bound on the target device
before registering transient buffers or creating commands.</p>
<p>Attention scores and softmax use float32. Large common scores can round distinct logits
together before softmax. For example, <code>2^25</code> and <code>2^25 + 1</code> round to the same score and receive
equal weights. Completeness records valid input and finite output.</p>
<p>{/* lens:GPUImageDenseFeatures */}</p>
<h2 id="gpuimagedensefeaturesoperation"><code>GPUImageDenseFeaturesOperation</code></h2>
<p>Use <code>GPUImageDenseFeaturesOperation</code> in a published <code>GPUGraph</code>. Pass the same device, grid
and model. Supply graph value names for each image band's <code>values</code> and any <code>validity</code>,
each float32 shard in <code>weights.buffers</code>, and each requested output, including
<code>output.patchEmbeddings</code> and <code>output.status.complete</code>. The operation declares their packed
lengths and formats from the grid and model.</p>
<h2 id="gpuimageobjectdetection"><code>GPUImageObjectDetection</code></h2>
<p>Import <code>GPUImageObjectDetection</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add
it with <code>graph.add(new GPUImageObjectDetection(props))</code>. It uses the RF-DETR Nano or Small
windowed DINOv2 ViT-S/16 backbone, one P4 feature map and a two-stage deformable decoder to
publish scored object boxes in the raster's native planar frame. Supply the corresponding
Apache-2.0 Nano or Small checkpoint. Those are the two supported models.
<a href="https://arxiv.org/abs/2511.09554">RF-DETR paper</a> · <a href="https://github.com/roboflow/rf-detr#license">Model licensing</a></p>
<table>
<thead>
<tr>
<th>Prop or setting</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>device</code></td>
<td>WebGPU device of the target command graph.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>384 × 384 for Nano or 512 × 512 for Small, with an invertible float32 affine and area or point pixel interpretation.</td>
</tr>
<tr>
<td><code>image</code></td>
<td>Three unpadded, row-major float32 buffer bands in RGB order and in <code>[0, 1]</code>. Use optional uint32 band validity to mark missing pixels. The model applies ImageNet normalization.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Optional native planar context. Recognized geographic declarations are rejected. Available raster authority identifiers must agree with each other and with any declared frame CRS.</td>
</tr>
<tr>
<td><code>model</code></td>
<td><code>'nano'</code> by default. Use <code>'small'</code> for the three-layer decoder.</td>
</tr>
<tr>
<td><code>classCount</code></td>
<td>1–256 checkpoint logit columns, including reserved columns. Defaults to 91.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Ordered, caller-owned float32 weight shards. The layout ceiling defaults to 32 MiB per shard.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Seven float32 words packed by <code>getGPUImageObjectDetectionParameterValues(grid, scoreThreshold)</code>. The numeric threshold is in <code>[0, 1]</code>, defaults to 0.5 and precedes the six affine coefficients.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned <code>boxes</code>, <code>scores</code>, <code>classIds</code> and <code>queryIds</code> views, optional <code>pixelBoxes</code>, and five one-word status views. All supplied detection columns have the same capacity of 1–300 rows.</td>
</tr>
</tbody>
</table>
<p>Resize or resample upstream and supply the affine of the actual inference tile. Replay can
change RGB, validity, packed weights, threshold and affine contents. The constructor fixes
the model topology, grid dimensions, pixel interpretation and view layout. Bindings and
scratch, including tiled decoder attention summaries, must fit the WebGPU device limits.</p>
<h3 id="detection-rows-and-composition">Detection rows and composition</h3>
<p>The model ranks the top 300 query/class pairs in descending float32 sigmoid score order,
using query ID then class ID for ties. A query with a nonfinite logit contributes zero
eligible pairs. It keeps pairs with a score strictly greater than the threshold and a
numerically usable box intersecting the tile. Clipped-away boxes in the ranked prefix
leave gaps before stable compaction. Multiple classes can share a query. The operator
clips to pixel edges, shifts point-grid edge coordinates by half a cell, then transforms
all four corners through the affine and encloses them in a planar axis-aligned box.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Packed layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>boxes</code></td>
<td><code>float32x4</code> rows in minimum X, minimum Y, maximum X, maximum Y order.</td>
</tr>
<tr>
<td><code>pixelBoxes</code> (optional)</td>
<td>Packed <code>float32x4</code> <code>[left, top, right, bottom]</code> in original inference-tile pixels, aligned row for row with <code>boxes</code>.</td>
</tr>
<tr>
<td><code>scores</code></td>
<td>Float32 sigmoid scores in descending order.</td>
</tr>
<tr>
<td><code>classIds</code>, <code>queryIds</code></td>
<td>Uint32 checkpoint class columns and zero-based decoder query IDs.</td>
</tr>
<tr>
<td><code>status.count</code></td>
<td>Live row count shared by all supplied detection columns.</td>
</tr>
<tr>
<td><code>status.requiredCount</code></td>
<td>Number of survivors after clipping and score filtering, before caller capacity.</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td>One when caller capacity drops one or more surviving rows.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Number of final query rows with unusable numerics during publication.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One for a usable frame with no invalid final query rows and no capacity loss.</td>
</tr>
</tbody>
</table>
<p>Only <code>[0, status.count)</code> is live. Invalid RGB, failed neural stages or invalid frame
parameters produce zero live rows and <code>complete = 0</code>. A valid empty frame has
<code>complete = 1</code>. Resolve class IDs through the checkpoint's category mapping. To suppress
overlap with <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpuinstancededuplication"><code>GPUInstanceDeduplication</code></a>,
resolve the count, check completeness and create exact-length box, score and class subviews
within its coordinate and area bounds. A device-only handoff requires a consumer that
accepts the live count and completeness views.</p>
<h3 id="tile-pixel-boxes-and-grounding">Tile-pixel boxes and grounding</h3>
<p>Both RF-DETR and D-FINE accept <code>output.pixelBoxes</code> as a caller-owned packed <code>float32x4</code>
view with exactly <code>output.boxes.length</code> rows. The pixel view can share backing storage
with other destinations when their logical byte ranges are disjoint. Keep output buffers
separate from detector inputs.</p>
<p>Each pixel row is clipped to the original inference tile. Edges span zero to the tile
size on both area and point grids. The half-pixel shift for point grids applies when
forming the world envelope. Read the same <code>[0, status.count)</code> prefix in every column.
A query retained for multiple classes repeats its pixel box on those rows.</p>
<p>Publication requires finite float32 world bounds with positive extent on both axes.
An intersecting query whose affine envelope collapses at float32 precision contributes
one to <code>status.invalidCount</code>, clears <code>status.complete</code> and contributes no row to either
box column. Choose an affine frame and units that resolve the smallest world boxes of
interest. Requesting <code>pixelBoxes</code> adds one dispatch with four storage bindings and keeps
the decoded box view live through compaction.</p>
<p>For a selected detection, call <code>getGPUDetectionBoxPrompt(graph, pixelBoxes, row, count)</code>
from <code>@luma-contributors/analysis/raster-analysis</code>. Pass the resulting four-scalar view as
the <code>box</code> prompt to SAM or SAM 2 on the same inference tile. Supply the live count from
the same detection submission and check the detector status before using the selected row.
The helper borrows the box buffer and excludes the unused capacity after <code>count</code>.</p>
<p>For grounded and ungrounded tiles, pass <code>boxes</code>, <code>pixelBoxes</code>, <code>queryIds</code> and the full <code>status</code> as
<code>detections</code> to the <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addtinyclippromptextractionrecipe">TinyCLIP recipe</a>.
On ungrounded tiles the recipe forwards the tile-local boxes and supported detector status
views directly to instance segmentation.
Reserve at most eight slots across all tiles, counting detector capacities and explicit
prompts. Two explicit prompts leave six detector slots. When more rows qualify than
capacity, <code>requiredCount</code> exceeds <code>count</code>, <code>overflow</code> is one and <code>complete</code> is zero.
TinyCLIP can select from the available prefix and carries that loss into selection
and labeling completeness.</p>
<h3 id="weight-layout-and-qualification">Weight layout and qualification</h3>
<p>Use <code>getImageObjectDetectionWeightLayout({model, classCount, maximumBufferBytes})</code>.
Allocate each entry in <code>bufferLengths</code> in float32 words. Supply the same shard budget to the
contributor and place each tensor in <code>buffers[tensor.buffer]</code> at word offset <code>tensor.offset</code>.
Offsets are aligned to 256 bytes.</p>
<ul>
<li>Prefix the DINOv2 tensor keys described above with <code>backbone.</code>. Use the checkpoint's
detection-tuned projection and native position table. Flatten the patch projection in
RGB, kernel row, kernel column order. Concatenate attention projections and biases in
Q, K, V order and map LayerScale parameters to <code>ls1.gamma</code> and <code>ls2.gamma</code>.</li>
<li>Pack pointwise projector and affine matrices in <code>[input, output]</code> order. The six spatial
projector kernels use <code>[output, input, kernel row, kernel column]</code>. Map the P4 projector's
<code>stages.0.0</code> C2f weights to <code>projector</code> and its <code>stages.0.1</code> normalization to <code>projector.norm</code>.</li>
<li>Use group zero for encoder proposal weights and the first 300 rows of
<code>refpoint_embed.weight</code> and <code>query_feat.weight</code>. Split each decoder self-attention
<code>in_proj_weight</code> and <code>in_proj_bias</code> into its named query, key and value tensors.</li>
</ul>
<p>Four nonoverlapping backbone windows each get a CLS token. Blocks 3, 6 and 9, counted from
zero, attend across windows. Normalized taps after stages 3, 6, 9 and 12 are unwindowed and
concatenated. The encoder ranks patch-centre anchors. Nano uses two decoder layers and Small
uses three, with eight self-attention heads and sixteen deformable attention heads per layer.
The decoder uses fixed initial references across layers. Its final box regression uses the
learned query features. Proposal ties use ascending patch row ID. Upstream Top-K may order
ties differently. Synthetic fixtures cover GPU execution and publication. Parity with real
Nano and Small checkpoints against the original PyTorch forward pass remains unverified.</p>
<p>{/* lens:GPUImageObjectDetection */}</p>
<p>{/* parameters: GPUImageObjectDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimageobjectdetection-parameters"><code>GPUImageObjectDetection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageObjectDetection</code>.</p>
<ul>
<li>Packer: <code>getGPUImageObjectDetectionParameterValues(grid, scoreThreshold?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>scoreThreshold</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageObjectDetectionParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>affine</code></td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>Pixel-to-world matrix: x = a * column + b * row + c, y = d * column + e * row + f.</td>
</tr>
<tr>
<td><code>width</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>height</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>pixelInterpretation</code></td>
<td><code>'area' | 'point'</code></td>
<td>Area pixels are addressed at their centers; point pixels already identify their centers.</td>
</tr>
<tr>
<td><code>coordinateReferenceSystem</code> (optional)</td>
<td><code>GPURasterCoordinateReferenceSystem</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuimageobjectdetectionoperation"><code>GPUImageObjectDetectionOperation</code></h2>
<p>Use <code>GPUImageObjectDetectionOperation</code> in a published <code>GPUGraph</code>. Supply graph value names
for each RGB band, any validity view, each weight shard, the seven packed parameter words and
the detection and status outputs. Supply <code>output.pixelBoxes</code> as a distinct graph value
name to declare the optional <code>float32x4</code> output. All supplied detection columns have
length <code>outputCapacity</code>.
The model, grid, class count and status semantics are the same as for the command contributor.</p>
<h2 id="gpudfineobjectdetectionhead"><code>GPUDFineObjectDetectionHead</code></h2>
<p>Import <code>GPUDFineObjectDetectionHead</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add
it with <code>graph.add(new GPUDFineObjectDetectionHead(props))</code>. Select <code>model: 'nano'</code> or
<code>model: 'small'</code> and supply the tensors from one 640 × 640 tile. Run the image encoder and
decoder upstream. If you resize or pad the image, supply the grid for the resulting model tile.</p>
<table>
<thead>
<tr>
<th>Input</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Planar 640 × 640 raster metadata with the model tile's pixel interpretation and affine.</td>
</tr>
<tr>
<td><code>decoderQueries</code></td>
<td>Three packed row-major float32 outputs before the heads, in decoder-layer order, with the same 300 queries per view. Nano uses shape <code>[300, 128]</code> and Small uses <code>[300, 256]</code>.</td>
</tr>
<tr>
<td><code>referenceBoxes</code></td>
<td>A packed row-major <code>[300, 4]</code> float32 view of sigmoid encoder proposals in <code>[centerX, centerY, width, height]</code> order. Each component is in <code>[0, 1]</code>.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Ordered caller-packed float32 shards from <code>getDFineObjectDetectionHeadWeightLayout({model, classCount, maximumBufferBytes})</code>.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Seven float32 words from <code>getGPUImageObjectDetectionParameterValues(grid, scoreThreshold)</code>. The threshold defaults to 0.5, lies in <code>[0, 1]</code> and precedes the six affine coefficients.</td>
</tr>
</tbody>
</table>
<p>The weight layout gives shard lengths in float32 words and named tensor shapes and offsets
relative to each shard. Pack PyTorch linear weights in <code>[input, output]</code> order. Match the
contributor's model, class count and shard limit. <code>classCount</code> is 1–256 and defaults to 80.
Shard view starts and tensor offsets are aligned to 256 bytes. The default and maximum shard
limit is 4 MiB, and every tensor must fit the chosen limit. The largest planned scratch binding
is at most 512 KiB. Device buffer, binding, workgroup and dispatch limits also apply.</p>
<p>The head refines the initial references with sigmoid and integrates the accumulated
33-bin distributions on each side against the non-uniform D-FINE projection. The final
localization-quality network uses the four largest per-side softmax probabilities and their
mean. Its scalar adds to every class logit for that query before sigmoid ranking.</p>
<p>The head ranks the top 300 query/class pairs by float32 sigmoid score before filtering.
Ties use query-major, class-minor order. It keeps eligible boxes that intersect the tile with
<code>score > scoreThreshold</code>. Pairs below the top-300 cutoff never fill removed rows. The head
clips the boxes in tile space, subtracts half a pixel for point pixels, then applies the affine
and takes the planar envelope in native axis units.</p>
<p>All supplied detection columns have the same capacity of 1–300 rows. Read only the
first <code>status.count</code> rows. See <a href="#tile-pixel-boxes-and-grounding">tile-pixel boxes and grounding</a>
for the optional view and the shared publication rules.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>boxes</code></td>
<td><code>float32x4</code> planar envelopes in <code>[minimumX, minimumY, maximumX, maximumY]</code> order.</td>
</tr>
<tr>
<td><code>pixelBoxes</code> (optional)</td>
<td>Packed <code>float32x4</code> <code>[left, top, right, bottom]</code> in original inference-tile pixels, aligned row for row with <code>boxes</code>.</td>
</tr>
<tr>
<td><code>scores</code></td>
<td><code>float32</code> sigmoid scores in descending order.</td>
</tr>
<tr>
<td><code>classIds</code>, <code>queryIds</code></td>
<td><code>uint32</code> zero-based class columns and decoder query IDs.</td>
</tr>
<tr>
<td><code>status.count</code></td>
<td>Live rows written, bounded by capacity.</td>
</tr>
<tr>
<td><code>status.requiredCount</code></td>
<td>Exact number of ranked pairs surviving the filters before the capacity clamp.</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td>One when capacity discards a surviving row.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Unusable query rows in a valid frame. A fully clipped finite box remains a valid query.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when the frame is valid and there are no unusable queries or capacity overflow.</td>
</tr>
</tbody>
</table>
<p>An invalid reference component or nonfinite corner distribution yields a zero-extent box
before box arithmetic. The query's finite scores still participate in the top-300 cutoff.
A nonfinite score-head bias, failed neural finiteness check, or invalid affine or threshold
invalidates the frame and sets all five status words to zero. Use input ranges and weights
that keep float32 intermediates finite. Arithmetic overflow behavior can vary by device.</p>
<p>Replay can replace the query, reference, weight and frame parameter contents. The model,
grid dimensions and pixel interpretation, spatial context, view shapes, shard layout and
output capacity are fixed at construction. Keep input and output buffers disjoint.
Image-to-decoder execution, released-checkpoint parity and performance measurements are open.</p>
<p>The head equations and topology are described in the <a href="https://arxiv.org/abs/2410.13842">D-FINE paper</a>
and the <a href="https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py">D-FINE inference-head source</a>.</p>
<p>{/* lens:GPUDFineObjectDetectionHead */}</p>
<p>{/* parameters: GPUDFineObjectDetectionHead generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudfineobjectdetectionhead-parameters"><code>GPUDFineObjectDetectionHead</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUDFineObjectDetectionHead</code>.</p>
<ul>
<li>Packer: <code>getGPUImageObjectDetectionParameterValues(grid, scoreThreshold?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>scoreThreshold</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageObjectDetectionParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>affine</code></td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>Pixel-to-world matrix: x = a * column + b * row + c, y = d * column + e * row + f.</td>
</tr>
<tr>
<td><code>width</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>height</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>pixelInterpretation</code></td>
<td><code>'area' | 'point'</code></td>
<td>Area pixels are addressed at their centers; point pixels already identify their centers.</td>
</tr>
<tr>
<td><code>coordinateReferenceSystem</code> (optional)</td>
<td><code>GPURasterCoordinateReferenceSystem</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpudfineobjectdetectionheadoperation"><code>GPUDFineObjectDetectionHeadOperation</code></h2>
<p>Use <code>GPUDFineObjectDetectionHeadOperation</code> in a published <code>GPUGraph</code>. Supply graph value
names for the three decoder views, encoder references, ordered weight shards, the seven frame
parameter words, and the detection and status outputs. Supply <code>output.pixelBoxes</code> as a
distinct graph value name to declare the optional <code>float32x4</code> output. All supplied
detection columns have length <code>outputCapacity</code>. Heads with distinct ports can share
the same diagnostic ID in one graph because each lowering uses private scratch names.</p>`};export{e as default};