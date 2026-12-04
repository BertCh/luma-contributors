var e={slug:`api/gpu-raster/segment-anything`,title:`Promptable image segmentation`,html:`<h1 id="promptable-image-segmentation">Promptable image segmentation</h1>
<h2 id="gpuimagesegmentanything"><code>GPUImageSegmentAnything</code></h2>
<p>Use <code>GPUImageSegmentAnything</code> from <code>@luma-contributors/analysis/raster-analysis</code> to
encode an RGB image once and decode a mask for each set of points or a box. MobileSAM
predicts a mask for the prompt. For example, a positive point can identify the building
or water body to outline in an aerial image. The caller supplies the model weights.</p>
<p>Add an encoder with <code>graph.add(new GPUImageSegmentAnything({stage: 'encode', ...props}))</code>.
Supply the original <code>grid</code> dimensions, the graph's WebGPU <code>device</code> and three row-major,
packed <code>float32</code> RGB bands in [0, 255]. Use identity scale and offset and represent
missing data with optional per-band <code>uint32</code> validity views. The encoder rounds RGB
samples to bytes with half ties upward. It uses Pillow-compatible bilinear resizing,
with a wider filter for downsampling and byte rounding after each axis. It scales the
longer side to the model canvas, retains at least one pixel per axis, applies SAM's RGB
normalization and pads the bottom and right with normalized zeros. The default canvas
produces a 64 × 64 × 256 embedding in row-major order with interleaved channels.</p>
<p>Add a separate contributor with <code>stage: 'decode'</code>, using the same original <code>grid</code> and
the GPU-written <code>embedding</code>. Pass the encoder's completeness word as
<code>inputStatus.complete</code> when chaining stages. The decoder takes at least one prompt.
Point coordinates are packed x,y pairs with one <code>uint32</code> label per point. Label 1
includes the point and label 0 excludes it. An optional box is four scalars in
left, top, right, bottom order. Coordinates use original image pixels with a top-left
origin, x right and y down. Points stay inside the image and box edges may touch its
bounds. The decoder uses no raster affine transform.</p>
<p>Use <code>getMobileSAMOutputSizes(grid, pointCount, hasBox, multimask, configuration)</code> to size
the exact packed scalar views. Use zero points and false for both flags to size the
encoder's embedding. Both stages require a one-row <code>uint32</code> completeness output.</p>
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
<td>One float32 embedding vector per model patch, with interleaved channels.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.lowResolutionLogits</code></td>
<td>Float32 mask logits on the native square, 256 × 256 by default.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.maskLogits</code></td>
<td>Float32 logits resampled to the original image grid.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.iou</code></td>
<td>One predicted IoU score per output mask, in model order.</td>
</tr>
<tr>
<td>Decode</td>
<td><code>output.promptEmbedding</code></td>
<td>Optional float32 rows for the IoU token, four mask tokens, then the prompt tokens. Point-only prompts include a padding token.</td>
</tr>
<tr>
<td>Both</td>
<td><code>output.status.complete</code></td>
<td>One means the stage produced a complete result.</td>
</tr>
</tbody>
</table>
<p>The logit outputs are mask-major, then row-major. The decoder interpolates logits to
the canvas, crops to the resized image and interpolates back to the original grid,
keeping float32 logits throughout. The default mode emits mask token 0. With
<code>multimask: true</code>, it emits tokens 1 through 3 in model order. To retain one mask,
select by predicted IoU and threshold its logits at zero.</p>
<p>Invalid RGB samples or a nonfinite encoder result produce NaN embedding values and
<code>complete = 0</code>. Invalid prompts, nonfinite embeddings or predictions, or an incomplete
input certificate produce NaN mask logits and scores and <code>complete = 0</code>. The optional
prompt embedding is valid when decoder inputs are valid. Update buffer contents such
as point coordinates and labels on replay. Rebuild for stage, model, grid size,
point count, box presence, multimask mode or view topology changes. Multiple decodes
can share the embedding. The caller owns all buffers and controls graph submission
and readback.</p>
<p>{/* lens:GPUImageSegmentAnything */}</p>
<h2 id="gpuimagesegmentanythingoperation"><code>GPUImageSegmentAnythingOperation</code></h2>
<p>Use this form in a <code>GPUGraph</code> with names for the same stage inputs, weight groups and
outputs. The operation declares the exact output lengths for the selected stage.
When supplying <code>inputStatus</code>, give <code>inputStatus.complete</code> a nonempty graph value name
for a one-row <code>uint32</code> view.</p>
<h2 id="addpromptextractionimagerecipe"><code>addPromptExtractionImageRecipe</code></h2>
<p>Use <code>addPromptExtractionImageRecipe</code> from <code>@luma-contributors/analysis/raster-analysis</code>
to encode a georeferenced RGB raster once for interactive prompt edits. Supply three
packed float32 RGB buffer bands in [0, 255] and caller-supplied MobileSAM encoder
weights. Import persistent views for <code>output.embedding</code> and <code>output.status.complete</code>.
Size the embedding with <code>getMobileSAMOutputSizes(grid, 0, false, false, configuration).embedding</code>
and supply a one-row uint32 completeness view.</p>
<p>Compile and submit the encoder graph once, then retain <code>result.outputs.cache</code> and
its buffers. The cache carries the captured source affine, grid and model configuration.
Reencode when RGB samples, source validity, encoder weights or model configuration
change. An invalid RGB sample invalidates the whole embedding. The source grid is
limited to 1,024 pixels per axis and 262,144 cells. MobileSAM model and device limits
also apply.</p>
<p>{/* lens:addPromptExtractionImageRecipe */}</p>
<h2 id="addpromptextractionrecipe"><code>addPromptExtractionRecipe</code></h2>
<p>Use <code>addPromptExtractionRecipe</code> from <code>@luma-contributors/analysis/raster-analysis</code>
to extract a mask and foreground polygons from positive and negative clicks, a drawn
box, or both. Pass the image recipe's cache directly in the encoder graph,
or import its embedding and completeness buffers into a separate decoder graph and
replace both cache views with the new graph's views. Order the encode submission
before any decode that consumes its cache. Use decoder weights from the same
checkpoint. For text-grounded extraction, use
<a href="#addtinyclippromptextractionrecipe"><code>addTinyCLIPPromptExtractionRecipe</code></a>.</p>
<p>Pack the prompt with <code>getGPUPromptExtractionParameterValues(cache.grid, {points, box, threshold}, spatialContext)</code>.
Click coordinates are planar world XY in the raster CRS. Label 1 includes a point
and label 0 excludes it. The box uses <code>[minimumX, minimumY, maximumX, maximumY]</code>
in the same CRS. Use the same optional <code>spatialContext</code> for packing and declaration.
The default uses native planar coordinates.</p>
<p>The packer inverts the source affine in float64 and accounts for area-pixel centers.
Clicks use the image footprint with inclusive top and left edges and exclusive
bottom and right edges in raster coordinates. Coordinates between a first center and
its outer edge clamp to zero on that axis. The packer clips the transformed box to
the footprint before taking its raster-coordinate envelope. The overlap must have
positive area and the envelope must retain positive extent after decoder clipping
and float32 rounding.</p>
<p>Supply the packed uint32 words in <code>parameters</code>, with <code>pointCount</code> and <code>hasBox</code>
matching the prompt. The view has <code>2 + 3 * pointCount + (hasBox ? 4 : 0)</code> words,
including the final approximation flag. There must be at least one prompt. A decode
accepts up to 32 clicks and one box. Rewrite the same view to replay new coordinates,
labels or threshold. Rebuild the decoder graph when the prompt shape changes and
reuse the same image cache. A finite logit strictly above the threshold is foreground.
The threshold defaults to zero. The default uses one mask token. Set <code>multimask: true</code>
to take the highest predicted IoU among three masks, resolving ties in model order.</p>
<p>Supply independent caller-owned mask values and validity, polygon positions and
offsets, polygon class, area and source row columns, and one-row uint32 status views.
The mask uses the source grid's affine and row order. Value 0 with validity 1 is
background. Invalid cells carry value and validity 0. Mask <code>complete</code> certifies
that every cell is valid. The prompt stage's <code>approximation</code> word records clipping
to decoder coordinates or a box that requires an envelope because the affine mixes
axes. Supply <code>output.mask.status.approximation</code> to retain that word in a caller-owned
buffer.</p>
<p>Polygonization traces class 1 with four-connectivity and writes closed rings.
Areas use squared CRS units. Add <code>outputs.polygonLocalOrigin</code> to positions in float64
to recover world XY. The origin defaults to the source translation. Polygon
<code>complete</code> requires both a complete mask and enough capacity for every polygon.
Required counts report the full result. Capacity loss retains a prefix of whole
polygons and sets <code>overflow</code>. A valid empty detection has zero counts and
<code>complete = 1</code>. An invalid decode returns zero counts and <code>complete = 0</code>.</p>
<p>The caller owns the external buffers, graph compilation, submission and cleanup.
Use a distinct recipe <code>id</code> for each declaration in the same graph.</p>
<p>{/* lens:addPromptExtractionRecipe */}</p>
<h2 id="weights-and-limits">Weights and limits</h2>
<p>Pass a named float32 tensor archive and its <code>MobileSAMCheckpointLayout</code> to
<code>prepareMobileSAMWeights(values, layout, configuration)</code>. The packer checks shapes
and finiteness, folds TinyViT batch normalization and packs projection matrices for
tiled multiplication. Upload each returned array to its own storage buffer and
pass the views keyed by group name. The
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/segment-anything/extract-mobile-sam.py">offline checkpoint extractor</a>
reads the pinned archive with isolated Python and interprets its tensor metadata
as data. The checkpoint is caller-supplied.</p>
<p>The original image can have up to 1,024 pixels on each axis. The padded model canvas
is 16 to 1,024 pixels per side in multiples of 16. Each decode accepts up to 32 points
and one box for a single image. Construction checks the device's buffer, binding,
dispatch and workgroup limits and the command-node budget.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/segment-anything/gpu-image-segment-anything.spec.ts">WebGPU spec</a>
compares the synthetic encoder and decoder with an independent NumPy reference.
Set <code>VITE_MOBILE_SAM_WEIGHTS</code> to the directory of extracted tensors and reference
activations to enable the optional checkpoint checks. Those checks cover a reduced
canvas, a default encoder window and standalone default-canvas decoding. The full
default encoder has declaration and resource coverage. The preview generates
illustrative weights. Supply real weights for real output.</p>
<h2 id="gpuvideosegmentanything"><code>GPUVideoSegmentAnything</code></h2>
<p>Use <code>GPUVideoSegmentAnything</code> from <code>@luma-contributors/analysis/raster-analysis</code> to
segment one prompted object and follow it through ordered RGB frames. The default
configuration is EfficientTAM-Ti 512 (<code>efficienttam_ti_512x512</code>). Decode the caller's
checkpoint into named float32 tensors in their original PyTorch shapes, then pass those
tensors to <code>prepareEfficientTAMWeights</code>. Upload each returned group to STORAGE and pass
the views keyed by group name.</p>
<p>Supply three packed planar RGB bands with calibrated float32 values in [0, 1], scale
one and offset zero. Optional per-band <code>uint32</code> validity views mark missing pixels.
Each input axis spans 1 to 1,024 pixels. The encoder stretches the frame to the square
model canvas with half-pixel bilinear sampling and applies ImageNet normalization.
The model canvas is 16 to 512 pixels per axis in multiples of 16. Input-grid output
uses the original row order and raster affine.</p>
<p>Use <code>getGPUVideoSegmentAnythingOutputSizes(grid, configuration)</code> to size the exact
packed outputs, <code>memory</code> and <code>memoryState</code> for forward submissions. Allocate the
memory bank and state as persistent STORAGE buffers and zero the three uint32 state
words before the first initialization. Omit <code>frameIndex</code> in forward mode.
Add a contributor with <code>graph.add(new GPUVideoSegmentAnything({stage: 'initialize', ...props}))</code>
to condition the stream. Supply up to 32 points and an optional box, a box alone, or a
binary <code>maskPrompt</code> on the square model canvas. Point coordinates are packed input-grid
x,y pairs with the upper-left origin. Label 1 includes a point and label 0 excludes it.
Box coordinates are left, top, right, bottom in input-grid pixels. A mask prompt uses
0 and 1 and is exclusive with points and a box.</p>
<p>Compile a <code>stage: 'track'</code> contributor with the same physical bank and state imported
into its graph. Omit prompts, update the frame buffers, and submit once per frame in
sequence. A successful initialization replaces the conditioning anchor and resets
history. Use separate state and bank buffers for independent objects or retained runs.
Stage, direction, dimensions, model configuration, prompt kind, point count and
view identities are fixed at construction.</p>
<p>The float32 bank stores one conditioning anchor and six recent spatial memories, then
one anchor pointer and fifteen recent object pointers. Each spatial slot is row-major
with interleaved channels. The state words hold anchor readiness, the recent-frame
count saturated at fifteen, and the rolling cursor modulo thirty.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.maskLogits</code></td>
<td>Selected float32 mask logits on the input grid. Positive values indicate foreground.</td>
</tr>
<tr>
<td><code>output.lowResolutionLogits</code></td>
<td>Selected float32 logits at one-quarter of the model canvas resolution per axis.</td>
</tr>
<tr>
<td><code>output.iou</code></td>
<td>One float32 predicted mask IoU. A binary mask prompt returns one.</td>
</tr>
<tr>
<td><code>output.objectScoreLogit</code></td>
<td>One float32 presence logit. Positive values indicate presence.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One uint32 word. One certifies the result and its memory update.</td>
</tr>
</tbody>
</table>
<p>With at most one sparse token before padding, the SAM decoder selects the highest
sigmoid IoU score from mask tokens one through three. Ties select the earliest token.
Two or more sparse tokens select token zero. The box contributes two tokens. A binary
mask prompt publishes ±10 logits on the model canvas before resampling. A complete
SAM prediction of occlusion publishes -1024 mask logits and adds a learned no-object
pointer to history. An invalid frame, prompt or memory state publishes NaN in all four
float outputs, clears <code>complete</code>, and preserves the bank and state.</p>
<p>Both directions use ordinary rotary memory attention. Pooled attention, multiple
conditioning anchors, correction of past frames, hole filling and stability fallback
remain outside the supported scope.
The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.spec.ts">reduced WebGPU fixture</a>
exercises mask selection and memory replay with synthetic weights. Full-checkpoint
parity and complete default-frame resource measurements remain open.</p>
<h3 id="reverse-propagation">Reverse propagation</h3>
<p>EfficientTAM supports forward and reverse propagation through <code>direction</code>. Its binary
initialization mask uses <code>maskPrompt</code>. SAM 2's decoder-bypass
<a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2"><code>inputMode: 'binary-mask'</code></a> is specific to SAM 2. Reserve
<code>inputMode</code> for an explicit initialization path if EfficientTAM adds another path.</p>
<p>Set <code>direction: 'reverse'</code> on both initialize and track. Use
<code>getGPUVideoSegmentAnythingOutputSizes(grid, configuration, 'reverse')</code> to size the
outputs and persistent views. The float32 bank uses the same layout in both
directions. Zero the four uint32 reverse state words before the first initialization
and let the contributor manage the header during tracking. It records readiness,
the saturated pointer count, the ring cursor and the last accepted frame index.</p>
<p>Bind <code>frameIndex</code> as a packed one-row uint32 STORAGE view and update it for each
submission. Initialize with a prompt at any uint32 index. Each subsequent track
must supply the last accepted index minus one, down to zero. For example, initialize
at 12 and submit 11, 10 and 9. If frame 10 is refused, retry 10 before sending 9.
A successful new prompt can restart at any uint32 index and discard prior history.</p>
<p>The reverse tracker refuses a borrowed header if the number of higher uint32 indices
above its last accepted frame cannot accommodate the minimum history implied by the
header. That minimum is the recent pointer count before saturation. At saturation,
it is the cursor for values 15–29 and the cursor plus 30 for values 0–14. Refusal
publishes NaN in all four float outputs, clears <code>complete</code> and preserves the bank
and state bytes.</p>
<p>Recent reverse age is the stored frame index minus the current frame index. Spatial
age one uses the first learned recent-frame embedding, and the anchor uses its own
embedding. Recent pointers follow the anchor pointer in nearest-first order.
Ti-512 applies no temporal embedding to pointer rows.</p>
<p>{/* lens:GPUVideoSegmentAnything */}</p>
<h2 id="gpuvideosegmentanythingoperation"><code>GPUVideoSegmentAnythingOperation</code></h2>
<p>Use <code>GPUVideoSegmentAnythingOperation</code> from <code>@luma-contributors/analysis/raster-analysis</code>
to initialize, track or reset one EfficientTAM stream in a GPU-only <code>GPUGraph</code>.
Compile a graph for each needed stage. Stage, direction, names, grid dimensions,
model configuration, prompt kind and point count are fixed at construction. To
replay a stage, update or rebind the input GPU vectors.</p>
<p>For <code>'initialize'</code> and <code>'track'</code>, declare the stage's inputs with <code>graph.addInput</code>.
Give <code>image</code> three <code>{values, validity?}</code> name maps in RGB order. The values are packed
float32 in [0, 1] and validity is optional uint32. Map the required groups from
<code>prepareEfficientTAMWeights</code> to graph value names in <code>weights</code>. Initialize with
<code>points: {count, coordinates, labels}</code> and/or <code>box</code>, or with a binary <code>maskPrompt</code>
on the model canvas. Track is prompt-free. All named values resolve to one packed chunk.
The model, prompt, grid and device limits above apply.</p>
<p>For reverse initialize and track, set <code>direction: 'reverse'</code>. Declare a one-row
packed uint32 vector with <code>graph.addInput</code> and pass its name as <code>frameIndex</code>.
Populate it with the frame index for each submission. Forward submissions omit
<code>frameIndex</code>.</p>
<p>Use <code>getGPUVideoSegmentAnythingOutputSizes(grid, configuration, direction)</code> to size
the state and outputs. Declare <code>memory</code> as a float32 vector and <code>memoryState</code> as a
uint32 vector with <code>graph.addState</code>. Use three state rows for forward mode and four
for reverse mode. Bind both caller-owned STORAGE vectors by name in
<code>compiled.run({inputs, state, outputTargets})</code>. Start with zeroed state words,
share the vectors across stages and submit frames in the selected order. A
<code>GPUGraphState</code> object belongs to the compiled graph that created it. One compiled
tracker can serve independent streams by rebinding each stream's state and any
output targets. Each writable binding needs a physical buffer separate from every
other named binding, including when two views occupy disjoint ranges.</p>
<p>Name <code>maskLogits</code>, <code>lowResolutionLogits</code>, <code>iou</code>, <code>objectScoreLogit</code> and
<code>status.complete</code> under <code>output</code>. A successful initialization replaces the anchor
and logically discards prior history. <code>complete = 1</code> certifies both the result and the
state update. A completed prediction of occlusion still advances history. A rejected
frame publishes NaN in all four floating outputs, sets <code>complete = 0</code> and preserves
the bank and state. Callers own the returned frame vectors.</p>
<p>The <code>'reset'</code> stage binds only <code>memoryState</code> and returns no frame outputs. Match
<code>direction</code> to the borrowed state. Forward reset clears three words, and reverse
reset clears all four, including the last accepted frame index. Omit <code>frameIndex</code>
in either reset mode. The bank retains its bytes. Tracking requires a new successful
initialization before reading history again.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraph, gpuGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUVector} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUVideoSegmentAnythingOperation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resetEfficientTAM</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">stateVector</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> memoryState</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'efficienttam-memory-state'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addState</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(memoryState, gpuGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUVideoSegmentAnythingOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({stage: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'reset'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, memoryState}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">run</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({state: {[memoryState]: stateVector}});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  } </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h2 id="addinstancesegmentationrecipe"><code>addInstanceSegmentationRecipe</code></h2>
<p>Use <code>addInstanceSegmentationRecipe(graph, props)</code> from
<code>@luma-contributors/analysis/raster-analysis</code> to delineate prompted instances across
overlapping RGB tiles. It encodes each tile with MobileSAM, decodes one mask per
declared prompt slot, deduplicates tile labels and polygonizes the common mosaic.</p>
<p>Supply an area-pixel <code>grid</code> with an affine, and place each tile at zero-based integer
<code>columnOffset</code> and <code>rowOffset</code> within the grid. Tile bands contain planar RGB in
[0, 255]. Use <code>prepareMobileSAMWeights</code> to pack the caller-supplied checkpoint.
Each explicit prompt may include positive or negative points, a box, or both.
<code>detections.boxes</code> takes packed <code>float32x4</code> rows in tile-local original pixels, in
left, top, right, bottom order. A supplied detector <code>status.count</code> selects the live
prefix. Count or required-count loss, <code>overflow</code>, <code>candidateOverflow</code> or an incomplete
<code>complete</code> certificate clears labeling completeness and leaves available rows usable.
The recipe refuses other defined detector status fields. Detector confidence stays with
the source rows. Polygon scores come from MobileSAM's IoU head.</p>
<p>Pack the replayable <code>maskLogitThreshold</code> and <code>intersectionOverUnionThreshold</code> with
<code>getGPUInstanceSegmentationParameterValues</code> into a float32 view of
<code>INSTANCE_SEGMENTATION_PARAMETER_LENGTH</code> words. Both comparisons are strict. The
logit cutoff accepts signed zero and finite normal float32 values. A raw subnormal
or nonfinite cutoff produces background and clears labeling completeness.
Subnormal model predictions are subject to WGSL floating-point precision. Reserve
a separate caller-owned <code>GPUParameterBuffer&#x3C;'float32'></code> of
<code>GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH</code> words for <code>polygonParameters</code>.
The recipe stages the static affine and optional <code>localOrigin</code> there.</p>
<p>A foreground cell claimed by multiple prompts on the same tile goes to the highest
predicted IoU, with ties going to the earlier prompt slot. Mask IoU is measured over
the observed tile overlap. Each merged component uses its minimum flat prompt row
as its ID and its highest owning-prompt score as its score. The common raster uses
this score and then the smaller ID to resolve claims. Polygonization joins cells
across tile seams by shared edges. Disconnected parts of one ID receive separate
polygon rows.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>labels</code></td>
<td>One uint32 ID per common-grid cell in affine row order. Background is <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>polygons</code></td>
<td>Compact XY positions, offsets, component IDs in <code>polygonClassValue</code>, areas, first occupied mosaic cells in <code>sourceFeatureRows</code> and scores.</td>
</tr>
<tr>
<td><code>lineage</code></td>
<td>One row per declared prompt slot. Columns hold the instance ID, raw score, validity and tile ownership.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>Labeling, deduplication and aggregate completeness. Polygonization has its own compact status in <code>polygons.status</code>.</td>
</tr>
</tbody>
</table>
<p>Lineage rows follow tile order, explicit prompts first and detector rows second.
Use <code>promptTileOffsets</code> and <code>callerPromptCounts</code> to recover the source tile and row.
A prompt that owns tile cells keeps its root ID with <code>ownership = 1</code>. A fully
suppressed nonempty mask links to the mosaic root covering the most cells of that
mask, with ties going to the smaller root. Its ownership is zero. A linked ID has
<code>validity = 1</code>. Inactive, failed and empty slots have missing IDs. Every successful
decode retains its raw score, including empty masks. Inactive and failed slots
carry NaN scores. Lineage can retain tile evidence when a component loses its
mosaic cells or polygon capacity drops its geometry. Join retained polygons to
lineage using <code>polygonClassValue</code>.</p>
<p>Read the compact geometry and scores through their retained counts, including
the terminal entries in the ring and polygon offsets. Add <code>result.localOrigin</code>
to stored positions to recover native XY. Areas are in squared CRS units.
<code>result.status.stages</code> includes labeling, deduplication, polygonization and the
aggregate certificate. Any stage loss clears the aggregate certificate while
available rows remain usable. Use separate buffers for labeling's <code>invalidCount</code>
and <code>complete</code>, and separate or disjoint aligned writable ranges for the lineage
columns. Stage certificates that are only read together may share a buffer.</p>
<p>The reference-tier path allows one to four tiles, up to eight declared prompt slots
including inactive detector capacity, and up to 262,144 common-grid cells. The
<code>pairCapacity</code> defaults to the number of unordered prompt pairs. The
<code>maximumIterations</code> budget defaults to 16 and accepts 1 to 64 GPU-gated rounds.
Construction also checks the inherited MobileSAM grid and device limits and the
graph command budget. Rebuild on tile placement, model or view shape, grid affine
or capacity changes. Destroy the compiled graph before destroying its imported
buffers. Graph-owned scratch views follow the compiled graph's lifetime.</p>
<p>{/* lens:addInstanceSegmentationRecipe */}</p>
<h2 id="gputinyclipencoder"><code>GPUTinyCLIPEncoder</code></h2>
<p>Use <code>GPUTinyCLIPEncoder</code> from <code>@luma-contributors/analysis/raster-analysis</code> to
encode a query or one RGB crop into a common vector space. Supply float32
weights, embeddings and normalization vectors from the same model. The
ViT-8M/16 Text-3M shape fits within these bounds. Weight loading, checkpoint
parity, crop preparation, training and performance qualification remain open.</p>
<p>For text, construct <code>TinyCLIPTokenizer</code> with explicit byte-alphabet pieces,
ranked merge pairs and distinct beginning, end and padding IDs. Word-final
pieces carry <code>&#x3C;/w></code>. The tokenizer lowercases NFC Unicode text and splits
words, individual numeric characters, contractions and punctuation. It accepts
up to 1,024 UTF-16 code units. Perform checkpoint-specific text repair or HTML
decoding before tokenization. Missing pieces in the retained prefix throw.
Truncation retains the end token and sets <code>truncated</code> on the host. Bind the
returned <code>tokenIds</code> and <code>endTokenPosition</code> as packed uint32 views. The text
tower masks future keys and pools the supplied end position. Tokens after
that position are padding.</p>
<p>For imagery, supply one normalized planar <code>[3, imageSize, imageSize]</code> RGB
crop. The image tower projects nonoverlapping patches without bias, prepends
a class token, adds position embeddings and applies input LayerNorm. It
pools the class row. Both towers run pre-norm residual transformer blocks
with GELU feed-forward layers. The pooled row passes through terminal
LayerNorm and a bias-free projection. Use token-major position rows,
<code>[out, in]</code> block matrices and a <code>[modelWidth, embeddingWidth]</code> final projection.</p>
<table>
<thead>
<tr>
<th>Shape</th>
<th>Supported range</th>
</tr>
</thead>
<tbody>
<tr>
<td>Text context, including beginning and end tokens</td>
<td>2–77 positions</td>
</tr>
<tr>
<td>Vocabulary</td>
<td>2–49,408 rows for the encoder and 3–49,408 for the tokenizer</td>
</tr>
<tr>
<td>Square image size, patch size and patch count</td>
<td>1–224 pixels, 1–32 pixels and 1–196 patches, plus a class row</td>
</tr>
<tr>
<td><code>modelWidth</code>, <code>headCount</code> and <code>hiddenWidth</code></td>
<td>1–512, 1–16 and 1–2,048</td>
</tr>
<tr>
<td><code>embeddingWidth</code> and transformer block count</td>
<td>1–512 and 1–12</td>
</tr>
</tbody>
</table>
<p><code>patchSize</code> divides <code>imageSize</code> and <code>headCount</code> divides <code>modelWidth</code>. The
ViT-8M/16 Text-3M shape uses a 224-pixel crop, 16-pixel patches, model width 256,
four heads, hidden width 1,024, ten image and three text blocks, text context
77, vocabulary 49,408 and embedding width 512. Its LayerNorm epsilon is
1e-5. For finite anchor subtraction, keep LayerNorm inputs including residual
sums within <code>TINYCLIP_LIMITS.maximumLayerNormOperandMagnitude</code>, approximately
1.70e38. The GELU negative tail is subject to device subnormal handling.</p>
<p>Read <code>pooledEmbedding</code> for the projected row and <code>embedding</code> for the unit
vector. Both are packed float32 views of <code>embeddingWidth</code> rows. Invalid
live tokens, nonfinite execution results or a zero projected norm clear
<code>status.complete</code> and leave a zero unit-vector output. Treat the projected
row as diagnostic when completeness is zero. Update tokens or crop
values, weights and epsilon on replay within the declared shape.</p>
<p>{/* lens:GPUTinyCLIPEncoder */}</p>
<p>{/* parameters: GPUTinyCLIPEncoder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputinyclipencoder-parameters"><code>GPUTinyCLIPEncoder</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTinyCLIPEncoder</code>.</p>
<ul>
<li>Packer: <code>getGPUNeuralLayerNormParameterValues(epsilon?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Import <code>getGPUNeuralLayerNormParameterValues</code> from <code>@luma-contributors/analysis/analysis-core</code>.</li>
<li>Input port: <code>parameters</code>.</li>
<li><code>epsilon</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gputinyclipdetectionselection"><code>GPUTinyCLIPDetectionSelection</code></h2>
<p>Supply a normalized text embedding and its <code>status.complete</code>, a packed
<code>[capacity, embeddingWidth]</code> matrix of normalized crop vectors, one uint32
<code>imageComplete</code> certificate and one caller <code>objectIds</code> value per detector
slot. <code>0xffffffff</code> marks an invalid identity. Use an embedding width of
1–512 and reserve capacity for 1–8 detector rows. If supplied, <code>detections.status.count</code>
sets the live prefix, which may be empty. Supply original tile-pixel boxes
in left, top, right, bottom order. With detector <code>queryIds</code>, provide the
original boxes as a separate row-aligned <code>pixelBoxes</code> view beside the
world envelopes in <code>boxes</code>. Hand-supplied records without <code>queryIds</code> may
put their tile-pixel boxes directly in <code>boxes</code>.</p>
<p>The cutoff lies in [-1, 1] and inclusively compares the published float32
dot product, clamped to that interval. It is applied before temperature
or softmax. At a cutoff of 1, a dot product rounded to 0.99999994 is excluded
even when both input vectors have the same components. Inactive or invalid
rows have NaN scores. An invalid cutoff prevents matches and clears
completeness. Invalid live crop or query records, missing identities and any supplied
detector loss, including a nonzero <code>invalidCount</code>, clear selection completeness. Available matches
remain in the compact prefix when other rows are incomplete.</p>
<p>Read <code>boxes</code>, <code>objectRows</code> and <code>objectIds</code> over <code>[0, status.count)</code>.
The compact order is ascending source detector row. <code>requiredCount</code> equals
<code>count</code> and <code>overflow</code> is zero because output capacity covers all detector
slots. A valid empty result has <code>complete = 1</code>. Read dense <code>scores</code> by
source row even if a candidate has no selected mask.</p>
<p>{/* lens:GPUTinyCLIPDetectionSelection */}</p>
<p>{/* parameters: GPUTinyCLIPDetectionSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputinyclipdetectionselection-parameters"><code>GPUTinyCLIPDetectionSelection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTinyCLIPDetectionSelection</code>.</p>
<ul>
<li>Packer: <code>getGPUTinyCLIPSelectionParameterValues(minimumSimilarity)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>minimumSimilarity</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="addtinyclippromptextractionrecipe"><code>addTinyCLIPPromptExtractionRecipe</code></h2>
<p>Use <code>addTinyCLIPPromptExtractionRecipe(graph, {...instanceProps, grounding})</code>
from <code>@luma-contributors/analysis/raster-analysis</code> to filter caller-supplied
detector boxes before MobileSAM decodes them. Pass one grounding entry or
<code>undefined</code> per tile. Each entry supplies a text vector, row-aligned crop
vectors and certificates, identities, a cutoff and selection destinations.
For crop row <code>i</code>, bind the encoder's unit vector and <code>complete</code> word to
subviews at that row in the packed crop and certificate arrays. Allocate the
projected rows separately. Declare encoders before the recipe in the command
graph or import their persisted results from an earlier submission.</p>
<p>On grounded tiles, request <code>output.pixelBoxes</code> from RF-DETR or D-FINE and pass
the row-aligned <code>boxes</code>, <code>pixelBoxes</code>, <code>queryIds</code> and full detector <code>status</code> as
<code>detections</code>. The pixel view uses the original tile edges before the world-envelope
transform or any point-grid shift. A rotated or sheared world envelope loses
corner correspondence. For a tile whose grounding entry is <code>undefined</code>, the
recipe uses <code>pixelBoxes</code> from the same detector record and forwards <code>count</code>,
<code>requiredCount</code>, <code>overflow</code> and <code>complete</code> to the instance recipe. It also
forwards <code>candidateOverflow</code> when present. The detector's <code>complete</code> already
accounts for <code>invalidCount</code>. For caller-supplied tile-local boxes, supply them
directly as <code>detections.boxes</code>.</p>
<p>The recipe preserves the source area-pixel grid and its affine. It inherits
the one-to-four tile limit, eight total explicit prompt and detector capacity
slots, 262,144 common-grid cells, 1–64 deduplication rounds and MobileSAM
model and device limits. Allocate selection and segmentation destinations
disjointly from each other and from their inputs. Keep selection views on
buffers distinct from <code>polygonParameters</code>. One grounded tile can reserve
at most eight detector rows, and inactive rows count toward its capacity.</p>
<p>Read the original object ID in <code>result.outputs.selections[tile].objectIds</code>.
Selected compact row <code>j</code> on tile <code>t</code> maps to lineage slot
<code>promptTileOffsets[t] + callerPromptCounts[t] + j</code>. Check lineage validity
and <code>instanceIds</code> for the resulting merged root, and read the selection
and segmentation stages for loss. The recipe uses supplied detections
and weights. Released-model accuracy and open-vocabulary candidate
generation remain open.</p>
<p>{/* lens:addTinyCLIPPromptExtractionRecipe */}</p>`};export{e as default};