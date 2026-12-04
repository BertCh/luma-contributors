var e={slug:`api/gpu-raster/segment-anything-2`,title:`SAM 2.1 promptable image segmentation`,html:`<h1 id="sam-21-promptable-image-segmentation">SAM 2.1 promptable image segmentation</h1>
<h2 id="gpuimagesegmentanything2"><code>GPUImageSegmentAnything2</code></h2>
<p>Use <code>GPUImageSegmentAnything2</code> from <code>@luma-contributors/analysis/raster-analysis</code> to encode an RGB
image once and reuse the encoder features with point, box or prior-mask prompts. The contributor
implements image-mode SAM 2.1 Hiera-Tiny. The caller supplies the checkpoint.</p>
<p>Add the encode stage with <code>graph.add(new GPUImageSegmentAnything2({stage: 'encode', ...props}))</code>.
Supply the graph's WebGPU <code>device</code>, the original <code>grid</code> dimensions and three packed planar
<code>float32</code> bands in red, green and blue order. Supply calibrated values in [0, 255] with scale 1
and offset 0. Use optional <code>uint32</code> validity, where zero marks missing samples.
A separable antialiased triangle filter resamples the original image to a 1024 × 1024 square,
then ImageNet means and standard deviations normalize the RGB channels. The Hiera trunk uses
12 blocks. Its feature pyramid produces one embedding with a learned no-memory vector and
two projected high-resolution maps.</p>
<p>The default <code>embeddingMode: 'image'</code> includes the learned no-memory vector. Set
<code>embeddingMode: 'video'</code> for the raw embedding consumed by
<a href="#gpuvideosegmentanything2"><code>GPUVideoSegmentAnything2</code></a>. Both modes publish the two skip
maps and the encoder completeness word.</p>
<p>Add a decode stage with the same original dimensions and pass the entire encode output as
<code>features</code>, including <code>status.complete</code>. Supply at least one prompt. Points have packed
<code>float32</code> x,y coordinates, with <code>uint32</code> labels 0 for background and 1 for foreground. A box
contains left, top, right and bottom, with positive area. Coordinates start at the top left,
with x right and y down, and use original image pixels. Points must be inside the grid.
The box's right and bottom edges may touch the grid boundary. Use the original raster row
order for inputs and outputs. A prior mask is a packed, row-major 256 × 256 <code>float32</code> logit
plane, such as one plane from a previous <code>lowResolutionLogits</code> result.</p>
<p>Call <code>getSAM2OutputSizes(grid, multimask)</code> for the exact scalar view lengths. All stages use
caller-owned buffers.</p>
<table>
<thead>
<tr>
<th>Stage</th>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td>Encode</td>
<td><code>output.embedding</code></td>
<td>64 × 64 pixels with 256 interleaved channels per pixel.</td>
</tr>
<tr>
<td>Encode</td>
<td><code>output.highResolutionFeatures</code></td>
<td>256 × 256 × 32 and 128 × 128 × 64, in that order, with interleaved channels.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.lowResolutionLogits</code></td>
<td>One 256 × 256 plane per mask, clamped to [-32, 32].</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.maskLogits</code></td>
<td>One plane per mask, in original grid order, resized from the raw native logits by half-pixel bilinear interpolation.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.iou</code></td>
<td>One predicted intersection-over-union score per mask, in mask order.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.objectScoreLogit</code></td>
<td>One raw score logit. Its sign does not gate image masks.</td>
</tr>
<tr>
<td>Both</td>
<td><code>output.status.complete</code></td>
<td>One <code>uint32</code> word that certifies all stage outputs.</td>
</tr>
</tbody>
</table>
<p><code>multimask</code> defaults to true and publishes mask tokens 1–3 in model order. Set it to false
for a single mask, normally token zero. In single-mask mode, <code>dynamicMultimask</code> defaults
to true. If token zero has stability below 0.98, the decoder picks the highest-IoU token
among 1–3, breaking ties in token order. Stability divides the count of native logits
above +0.05 by the count above −0.05. An empty denominator is stable.</p>
<p>Use <code>getSAM2WeightLayout('encode' | 'decode')</code> to inspect the packed group lengths and tensor
descriptors. <code>prepareSAM2Weights(tensors, stage?)</code> accepts materialized float32 tensors in Meta
state-dictionary names and shapes. It transposes ordinary affine and convolution tensors
and preserves the IOHW order of transposed-convolution weights. Upload the returned groups
as packed storage views under their group names. Obtain weights separately, for example from
the <a href="https://huggingface.co/facebook/sam2.1-hiera-tiny">Apache-2.0 SAM 2.1 Hiera-Tiny checkpoint</a>.</p>
<p>Every submission checks the packed weights for finiteness. Encode also checks calibrated RGB,
attention certificates and output features. Decode checks the incoming certificate, feature maps,
prompt coordinates and labels, projected queries and keys, and predictions. Failed checks write
<code>complete = 0</code> and publish NaNs in the stage's floating outputs. Query and key magnitudes must
be at most 10¹⁸. The scaled float32 dot products then fit the fixed decoder head width.</p>
<p>Each original grid axis supports 1–4,096 pixels subject to storage, binding and dispatch
limits. Each decode takes one image and prompt set with up to 64 points, one box and one prior
mask. Buffer contents can change on replay. Rebuild after changing the stage, device, dimensions,
point count, prompt presence, output mode, coordinate model or view topology. Video memory,
batched prompts, thresholding and connected-component mask cleanup are outside the image API.</p>
<p>{/* lens:GPUImageSegmentAnything2 */}</p>
<h2 id="gpuimagesegmentanything2operation"><code>GPUImageSegmentAnything2Operation</code></h2>
<p>Use this form with <code>GPUGraph</code>. Supply logical value names for the packed weight groups, stage
inputs and outputs. For encoding, give each RGB band a <code>values</code> name and, where present, a
<code>validity</code> name. Give the decoder the same four logical feature views that the encoder writes,
including the completeness word. Each input resolves to a single packed chunk. The operation
declares the same output lengths and formats as the command contributor.</p>
<p>On <code>stage: 'encode'</code>, the operation also accepts <code>embeddingMode: 'image' | 'video'</code> and
forwards it to the command contributor.</p>
<h2 id="gpuvideosegmentanything2"><code>GPUVideoSegmentAnything2</code></h2>
<p>Use <code>GPUVideoSegmentAnything2</code> from <code>@luma-contributors/analysis/raster-analysis</code> to
prompt one object and propagate its mask through consecutive frames. Encode each RGB
frame with <code>GPUImageSegmentAnything2({stage: 'encode', embeddingMode: 'video', ...props})</code>
and bind its entire output as <code>features</code>. The raw 64 × 64 × 256 embedding travels with
the 256 × 256 × 32 and 128 × 128 × 64 decoder skip maps and the encoder certificate.
Decoder initialization adds the learned no-memory vector before decoding.</p>
<p>Use <code>getSAM2VideoMemorySizes(memoryCapacity)</code> to allocate the imported, caller-owned
<code>memory</code> and <code>memoryState</code> buffers. Keep them together and serialize submissions that
use the bank on the construction device. Each contiguous <code>float32</code> slot holds 4,096
pixel-major rows with 64 channels each, followed by a 256-channel pointer. Initialize
the <code>uint32</code> header <code>[count, lastFrameIndex, objectId]</code> with count zero. Use the same
grid, checkpoint, bank capacity and declared clip length throughout a sequence. Use
distinct contributor IDs if declaring multiple producers in one graph.</p>
<p>Pack <code>parameters</code> as the three <code>uint32</code> words <code>[frameIndex, objectId, totalVideoFrames]</code>.
SAM 2 tracks forward only. <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#reverse-propagation">EfficientTAM</a>
supports reverse propagation. Reserve <code>direction</code> for a future SAM 2 propagation
option. SAM 2's <code>inputMode: 'binary-mask'</code> initializes memory directly from a supplied
mask.</p>
<p>Frame indices range from 0 to <code>0xffffffff</code> and cannot wrap. Object IDs range from 0 to
<code>0xfffffffe</code>. Zero <code>totalVideoFrames</code> denotes an unknown length.</p>
<ul>
<li><code>stage: 'initialize'</code> with <code>inputMode: 'decoder'</code> (the default) requires points, a box
or a dense <code>maskPrompt</code> containing 256 × 256 prior logits. Points and boxes use the
image API's zero-based source-pixel coordinates. To initialize from a supplied binary
mask, choose <code>inputMode: 'binary-mask'</code> and bind <code>binaryMask</code>. Either route writes slot
zero on success and starts a sequence at any frame and object ID. Only the committed
prefix participates in attention. Older bytes may remain beyond that prefix.</li>
<li><code>stage: 'track'</code> takes the next consecutive frame index of the committed object.
Omit all prompt inputs. A positive <code>totalVideoFrames</code> limits the number of commits
including the initial frame, regardless of its index. A clip length of one permits
only the initial frame. A bank of seven permits one initial frame and up to six tracking frames.
A bank at capacity refuses the next consecutive frame and has no eviction.</li>
</ul>
<p>To discard a sequence without processing a frame, set the count in <code>memoryState</code> to zero
after pending bank submissions complete. Tracking resumes after successful initialization.</p>
<p>Allocate the four floating outputs with <code>getSAM2OutputSizes(grid, false)</code>.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>lowResolutionLogits</code></td>
<td>One unclamped 256 × 256 native plane.</td>
</tr>
<tr>
<td><code>maskLogits</code></td>
<td>One unclamped source-grid plane, bilinearly resized from the native logits.</td>
</tr>
<tr>
<td><code>iou</code></td>
<td>One predicted mask IoU after sigmoid in decoder mode, or the constant placeholder <code>1</code> in binary-mask mode.</td>
</tr>
<tr>
<td><code>objectScoreLogit</code></td>
<td>In decoder mode, a nonpositive score denotes occlusion and produces −1024 mask logits. In binary-mask mode, a nonempty mask gives +10 and an empty mask gives −10.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One <code>uint32</code> word. One certifies the finite outputs and one committed frame.</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td>One <code>uint32</code> flag for a consecutive frame of the committed object when the bank is full, including when the clip length is also exhausted.</td>
</tr>
<tr>
<td><code>status.inputIncomplete</code></td>
<td>One <code>uint32</code> flag when the encoder certificate differs from one.</td>
</tr>
</tbody>
</table>
<p>A refused frame sets <code>complete = 0</code>, publishes NaN to all four floating outputs and
preserves every byte of the bank and header. This includes a refused prompt over an
existing sequence and a frame that would exceed the clip length. Retry the same frame
after correcting the cause.</p>
<p>In decoder mode, a box or multiple points use mask zero when its stability at thresholds
±0.05 is at least 0.98. Otherwise the highest-IoU token among 1–3 supplies the mask and
its IoU, with token zero retained for the pointer. With zero or one point and no box,
both use the highest-IoU token among 1–3. Ties go to the earliest token. An occlusion
uses a learned no-object pointer and a learned spatial occlusion embedding. The memory
encoder combines raw current features with selected logits resized to the model canvas.
Points and boxes use logits binarized at zero after resize, then scaled to ±10. Dense-only
prompts and propagation use sigmoid probabilities scaled by 20 and shifted by −10.</p>
<p>Four pre-norm attention layers use two-axis rotary position on image rows, spatial and
age position on spatial memory keys, and temporal position without rotary position on
pointer keys. Pointer age uses <code>min(totalVideoFrames, 16) - 1</code> as the divisor for clips
with more than one frame. One-frame clips have no past pointer. Unknown-length clips
use the trained 16-frame horizon.</p>
<p>Use <code>getSAM2VideoWeightLayout(stage)</code> for packed tensor shapes and offsets and
<code>prepareSAM2VideoWeights(checkpoint, stage)</code> to pack caller-supplied float32 tensors.
Both helpers use <code>initialize</code> and <code>track</code>. Omit the stage from the packer to pack both.
Use <code>prepareSAM2Weights(checkpoint, 'encode')</code> for encoder weights.</p>
<p>Each original grid axis supports 1–4,096 pixels subject to device binding and allocation
limits. The model canvas is fixed at 1024 × 1024, and a sparse prompt can supply up to
64 points. Construction checks storage bindings, weighted attention summaries, workgroup
storage and the command-node budget. Predictor mask cleanup, bfloat16 bank storage,
reverse propagation, trained-checkpoint parity and native-resolution memory and timing
remain open. The API covers inference.</p>
<p>Model references include the <a href="https://arxiv.org/abs/2408.00714">SAM 2 paper</a>, the
<a href="https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/configs/sam2.1/sam2.1_hiera_t.yaml">Hiera-Tiny configuration</a>,
the <a href="https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/modeling/memory_attention.py">memory attention</a>
and <a href="https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/modeling/memory_encoder.py">memory encoder</a>.</p>
<h3 id="initialize-a-video-bank-with-a-binary-mask">Initialize a video bank with a binary mask</h3>
<p>Construct <code>GPUVideoSegmentAnything2</code> with <code>stage: 'initialize'</code> and
<code>inputMode: 'binary-mask'</code>. Bind <code>binaryMask</code> as a packed <code>GraphDataView&#x3C;'uint32'></code>
with <code>STORAGE</code> usage and exactly 1,048,576 words. Supply one row-major 1024 × 1024
plane of zero and one. Place it on the model canvas using the same square stretch
as the frame encoder. Omit <code>points</code>, <code>box</code> and <code>maskPrompt</code>. Supply the same raw
video embedding, decoder skip maps and encoder certificate as in decoder mode.</p>
<p>Use <code>getSAM2VideoWeightLayout('initialize', 'binary-mask')</code> and
<code>prepareSAM2VideoWeights(checkpoint, 'initialize', 'binary-mask')</code> for this route.
The layout includes the 17-word <code>mask_downsample</code> group with tensors
<code>mask_downsample.weight</code> of shape <code>[1, 1, 4, 4]</code> and <code>mask_downsample.bias</code> of shape
<code>[1]</code>. The pointer decoder uses the raw embedding, so the binary initializer layout
omits <code>no_mem_embed</code>. Pass <code>undefined</code> for the packer's stage to pack the binary
initializer and ordinary tracking together. The caller owns the weights and storage views.</p>
<p>The bypass maps foreground to +10 and background to −10 on the model canvas, then
publishes one 256 × 256 native plane using half-pixel antialiased bilinear reduction
by four. <code>maskLogits</code> resizes that native plane to the source grid by half-pixel
bilinear interpolation. <code>iou</code> is a placeholder equal to one. Any supplied foreground
pixel sets <code>objectScoreLogit</code> to +10. An empty mask sets it to −10 and adds the learned
spatial no-object embedding on commit.</p>
<p>For spatial memory, the initializer bilinearly reconstructs the published native
logits on the model canvas. The memory encoder takes +10 where those logits are
strictly positive and −10 elsewhere, together with the raw image embedding. An
isolated foreground pixel can vanish during reconstruction while still reporting
object presence. <a href="https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_video_predictor.py#L467-L488">Predictor preflight</a> · <a href="https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py#L112-L123">Predictor defaults</a></p>
<p>The pointer path applies the learned stride-four <code>mask_downsample</code> convolution to
the zero and one samples. It uses that dense prompt and the raw frame features in
the decoder, then projects mask token zero. The learned no-object pointer is used if
the decoder's object score is nonpositive or if the supplied mask is empty. The
binary certificate checks the decoder's pointer path. The conditions for a commit
also include finite values in all bound weight groups. The next <code>track</code> submission
uses the committed spatial memory and pointer through forward memory attention.
Omit the binary initialization fields on <code>track</code>. <a href="https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/sam2_base.py#L390-L430">SAM 2 mask and pointer semantics</a></p>
<p>The GPU checks the supplied mask on each submission. Any word above one refuses the
frame, sets <code>complete</code> to zero, publishes NaN to all four floating outputs and leaves
every bank and header word intact. Initialization writes zero to <code>overflow</code>.
<code>inputIncomplete</code> reports whether the encoder certificate differs from one.</p>
<p>{/* lens:GPUVideoSegmentAnything2 */}</p>
<p>{/* parameters: GPUVideoSegmentAnything2 generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvideosegmentanything2-parameters"><code>GPUVideoSegmentAnything2</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVideoSegmentAnything2</code>.</p>
<ul>
<li>Packer: <code>getSAM2VideoFrameParameterValues(frameIndex, objectId, totalVideoFrames?)</code>, writes 3 <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>frameIndex</code> (<code>number</code>)</li>
<li><code>objectId</code> (<code>number</code>)</li>
<li><code>totalVideoFrames</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};