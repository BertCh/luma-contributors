var e={slug:`api/gpu-raster/raster-embeddings`,title:`Embedding rasters`,html:`<h1 id="embedding-rasters">Embedding rasters</h1>
<p>Contributors for rasters of learned embedding vectors, such as the AlphaEarth Satellite Embedding V1
annual layers (64 bands, 10 m, unit-length vectors): decoding the int8 files, similarity search, change
between years, clustering, classification, principal components and per-polygon descriptors, and
overviews that average vectors correctly. Import from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p>K-means and nearest-pixel search follow the same producer API as the other embedding contributors:
use <code>graph.add(contributor)</code> or obtain unscheduled passes with <code>contributor.getCommandNodes(graph)</code>.
Their former <code>addToGraph</code> method has been removed.
Inspecting their nodes repeatedly on the same graph reuses the materialized passes; an inspection
can be followed by <code>graph.add(contributor)</code> without consuming the producer or duplicating scratch.
The cached node lists are frozen and returned as readonly arrays; inspecting them cannot change
the passes that a later <code>graph.add</code> schedules. The same rule applies to the four spectral indices.</p>
<p>Optional outputs can be omitted independently: projection supports RGB without the projected
score view, a linear probe supports labels/confidence without the full probability table, and
change detection supports similarity without angle. Pyramid vectors do not require validity or
support-count outputs, and zone means do not require weights. Omitting these views does not
change the remaining numerical results.</p>
<p>Layout. A raster is <code>pixelCount</code> pixels, row-major, each with <code>dimensions</code> float32 components.
Five packed classes accept 1–128 dimensions: <code>GPURasterEmbeddingNearestPixels</code>,
<code>GPURasterEmbeddingKMeans</code>, <code>GPURasterEmbeddingCovariance</code>, <code>GPURasterEmbeddingZoneMean</code>, and
<code>GPURasterEmbeddingPyramidLevel</code>. Seven chunk-capable classes accept 1–1,024 dimensions:
<code>GPURasterEmbeddingDequantize</code>, <code>GPURasterEmbeddingQuantize</code>, <code>GPURasterEmbeddingSimilarity</code>,
<code>GPURasterEmbeddingChange</code>, <code>GPURasterEmbeddingKNearestClassifier</code>, <code>GPURasterEmbeddingLinearProbe</code>,
and <code>GPURasterEmbeddingProjection</code>. Their pixel chunks preserve complete vectors:</p>
<p><code>vectors[pixel * dimensions + band]</code>. An invalid pixel is marked by <code>mask</code> (zero) or by a non-finite
component; the decoder writes NaN for every component of a NoData pixel. int8 data is <code>uint32</code> words of four
little-endian signed bytes, pixel-major, as an <code>Int8Array</code> uploaded unchanged. Band-sequential files are
interleaved by the host adapter. The component-address limit is below 2^32 per pixel chunk on streaming routes and for the whole input
on packed routes. A
128-band float32 raster of 262,144 pixels fills one 128 MiB storage binding on a default device; tile larger
rasters.</p>
<p>Reference. NumPy in binary64, written from the documented definitions
(<code>test/oracles/rts03-embedding-rasters-numpy.py</code>). scikit-learn was not installed, so the kNN, logistic
regression and PCA semantics are written from its documentation and nothing was run or copied from it.
Additional verified TESSERA int8 and binary16 decoding, masks, and AlphaEarth int8 encoding are
described in <a href="/luma-contributors/docs/api/gpu-raster/raster-embedding-codecs">Embedding raster codecs</a>. Model inference
(TerraMind, Prithvi, Clay) and training are outside these codecs.</p>
<h2 id="gputesserananoencoder"><code>GPUTesseraNanoEncoder</code></h2>
<p>Encode one annual observation history per co-registered pixel with caller-supplied TESSERA v2
Nano weights. Import <code>GPUTesseraNanoEncoder</code> and <code>getTesseraNanoWeightLayout</code> from
<code>@luma-contributors/analysis/raster-analysis</code> and add the contributor with <code>graph.add(encoder)</code>.
Use the same pixel order for every sensor. Replicate a shared acquisition calendar across pixel
rows when packing observations. The model takes an ordinal day-of-year feature in <code>[1, 365]</code>,
stored as float32. Pixel alignment and the raster's spatial metadata are managed by the caller.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>sentinel2.observations</code></td>
<td>Float32 <code>[pixelCount, observationCount, 11]</code>. L2A DN in B04, B02, B03, B08, B8A, B05, B06, B07, B11, B12 order, then day-of-year.</td>
</tr>
<tr>
<td><code>sentinel2.mask</code></td>
<td>Optional uint32 <code>[pixelCount, observationCount]</code>. Zero skips a cloudy or missing frame. Omission keeps every optical frame, including all-zero bands.</td>
</tr>
<tr>
<td><code>sentinel1Ascending.observations</code></td>
<td>Float32 <code>[pixelCount, observationCount, 3]</code>. RTC VV, VH, then day-of-year.</td>
</tr>
<tr>
<td><code>sentinel1Descending.observations</code></td>
<td>Same layout as ascending. Descending frames follow ascending frames in the merged radar history.</td>
</tr>
<tr>
<td><code>sentinel1Ascending.mask</code></td>
<td>Optional uint32 <code>[pixelCount, observationCount]</code>. Zero skips the slot and nonzero keeps it, including when both bands are zero. If omitted, two zero bands mark a missing frame.</td>
</tr>
<tr>
<td><code>sentinel1Descending.mask</code></td>
<td>Same meaning for the descending orbit.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Float32 view with exactly <code>weightLayout.elementCount</code> elements.</td>
</tr>
<tr>
<td><code>weightLayout</code></td>
<td>Canonical version 1 tensor shapes and element offsets from <code>getTesseraNanoWeightLayout(qkNorm)</code>. Linear weights use row-major <code>[inputChannels, outputChannels]</code>.</td>
</tr>
<tr>
<td><code>output.vectors</code></td>
<td>Float32 <code>[pixelCount, 128]</code>, pixel-major. All components are NaN for an invalid pixel.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Uint32 <code>[pixelCount]</code>. One indicates a finite result from at least one observation.</td>
</tr>
<tr>
<td><code>output.status.invalidCount</code></td>
<td>One uint32 with the number of pixels with zero validity. An empty batch writes zero.</td>
</tr>
<tr>
<td><code>output.quantized.words</code></td>
<td>Optional uint32 <code>[pixelCount, 32]</code>. Each word carries four signed int8 components in increasing byte significance.</td>
</tr>
<tr>
<td><code>output.quantized.scales</code></td>
<td>Optional float32 <code>[pixelCount]</code>, supplied together with <code>words</code>.</td>
</tr>
</tbody>
</table>
<p>Supply <code>pixelCount</code> in <code>[0, 64]</code>, and submit larger rasters in batches. Optical input and the two
radar streams combined each support up to 512 raw slots per pixel. Omit streams with zero slots.
Supply exact packed views with storage usage. Output ranges must be aligned and nonoverlapping,
with separate buffers from inputs. Quantized outputs also need separate buffers from vectors
and validity because the quantizer reads those views in the same dispatch.</p>
<p>The model keeps valid frames in input order and pads a positive frame count to a multiple of
eight, capped at 256. It fills padding from the middle of contiguous splits, or cycles through
the original valid observations when the padding exceeds the frame count. Longer histories
are subsampled at evenly spaced integer positions including both endpoints. An empty modality
contributes one zero-band, day-zero token. A pixel is invalid when both modalities are missing
or a selected observation has a nonfinite band or a day outside the integers 1 through 365.
Masked and unselected frames do not affect validity.</p>
<p>The default <code>standardize: true</code> applies the Nano training statistics, with separately
standardized ascending and descending radar. Set <code>standardize: false</code> for prestandardized bands. Supply a mask
for each radar orbit whose observed bands can both be zero.</p>
<table>
<thead>
<tr>
<th>Stream</th>
<th>Mean</th>
<th>Standard deviation</th>
</tr>
</thead>
<tbody>
<tr>
<td>Sentinel-2</td>
<td>1633.0042, 1341.1090, 1539.5536, 3054.8269, 3117.4658, 2004.1648, 2694.7275, 2945.1504, 2266.6079, 1657.3094</td>
<td>1999.4603, 2014.7549, 1929.2201, 1754.2493, 1649.9807, 1936.8988, 1748.6041, 1708.6991, 1207.5250, 1108.6046</td>
</tr>
<tr>
<td>Sentinel-1 ascending</td>
<td>5909.3921, 3405.0322</td>
<td>1507.1750, 1531.2615</td>
</tr>
<tr>
<td>Sentinel-1 descending</td>
<td>5816.1382, 3277.7576</td>
<td>1554.6475, 1546.4733</td>
</tr>
</tbody>
</table>
<p>Observation, mask and weight contents can change on each submission. Pixel count, sensor
capacities, view layouts, weight schema and standardization are fixed at construction.</p>
<p>Nano uses sinusoidal day features, two four-head transformer layers per modality, attention
pooling and a fusion MLP with non-affine LayerNorm. The default weight layout has 1,066,402
parameters. Use <code>getTesseraNanoWeightLayout(true)</code> for weights with 288 additional QK RMSNorm
gains. Attention uses fixed-order float32 reductions per workgroup without allocating a
global attention matrix. Its work grows quadratically with the padded sequence length.</p>
<p>Pass <code>output.vectors</code> and <code>output.validity</code> as <code>vectors</code> and <code>mask</code> to the embedding operators
with <code>dimensions: 128</code>. For a shorter Matryoshka prefix, gather the first 16, 32 or 64
components of every 128-stride row into a new packed view.</p>
<p>Quantization uses a per-pixel scale of <code>max(maximum absolute component, 1e-12) / 127</code> and
rounds signed codes to nearest even in <code>[-127, 127]</code>. Invalid pixels have words of
<code>0x80808080</code> and a zero scale. To preserve NoData when decoding, include the validity mask.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterEmbeddingDequantize,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTesseraNanoEncoderOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pixelCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoderOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTesseraNanoEncoderOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  quantized</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTesseraNanoEncoderOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quantized'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decodedOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterEmbeddingDequantize>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterEmbeddingDequantize</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pixelCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dimensions: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'tessera-int8'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  quantized: encoderOutput.quantized.words,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scales: encoderOutput.quantized.scales,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask: encoderOutput.validity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: decodedOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>Supply checkpoint weights for model inference. The website preview uses illustrative random
weights. With NumPy installed and a local Nano checkpoint, the repository's extractor writes
the packed weights and layout under <code>.typecheck/gn/streams/tessera/</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">python3</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> -I</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> modules/analysis/test/gpu-raster/tessera-encoder/extract-tessera-nano.py</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> /path/to/student_nano.pt</span></span></code></pre>
<p>The headless reference includes synthetic mixed-orbit histories, a masked int8 round trip and
an opt-in checkpoint comparison enabled by <code>VITE_TESSERA_NANO_WEIGHTS</code>. Set it to the packed
weight file's path within the Vite workspace.
See the <a href="https://huggingface.co/geotessera/TESSERA-V-2.0-2B-N">TESSERA v2 Nano model card</a>.</p>
<p>{/* lens:GPUTesseraNanoEncoder */}</p>
<h3 id="gputesserananoencoderoperation"><code>GPUTesseraNanoEncoderOperation</code></h3>
<p>The graph operation takes the same counts and options and binds observations, the optional
optical mask and weights by graph value name. It allocates the requested named outputs with the
same formats and lengths as the contributor.</p>
<h2 id="gpurastergalileoencoder"><code>GPURasterGalileoEncoder</code></h2>
<p>Import <code>GPURasterGalileoEncoder</code> from <code>@luma-contributors/analysis/raster-analysis</code> to
encode a co-registered multimodal tile. <code>model: 'nano'</code> uses 128 channels, four
transformer blocks and eight attention heads. <code>model: 'tiny'</code> uses 192 channels,
12 blocks and three heads. Both run full-depth float32 inference.</p>
<p>Pass a square <code>grid</code> of at most 256 pixels per axis, a <code>patchSize</code> from 1 to 8 that
divides the width, and a <code>timeCount</code> from 1 to 24. Supply at least one group in
<code>getGalileoEncoderGroupBands(group)</code> order. Normalize bands to the model's input
convention and co-register them before upload.</p>
<table>
<thead>
<tr>
<th>Band group</th>
<th>Packed order for values and optional validity</th>
</tr>
</thead>
<tbody>
<tr>
<td>Space-time, such as Sentinel-1 or NDVI</td>
<td><code>[row, column, acquisition]</code>, acquisition contiguous</td>
</tr>
<tr>
<td>Space, such as SRTM</td>
<td><code>[row, column]</code></td>
</tr>
<tr>
<td>Time, such as ERA5</td>
<td><code>[acquisition]</code></td>
</tr>
<tr>
<td>Static, such as latitude and longitude encoded in <code>location</code></td>
<td>One value per band for the tile</td>
</tr>
</tbody>
</table>
<p>Omit unavailable groups. A zero validity flag, matching float32 no-data marker
or nonfinite value in any band or pixel of a group footprint masks that group's
token for that footprint and acquisition. Temporal groups require packed
<code>uint32</code> <code>months</code> with January = 0 and December = 11. Out-of-range months mask that
acquisition's temporal tokens. The order in the packed bands establishes the acquisition slots.
Upload one float32 word from
<code>getGPURasterGalileoEncoderParameterValues(inputResolutionMeters)</code> to control
spatial phase. The packer defaults to 10 metres per pixel and accepts
0.001–1,000,000 metres per pixel. An invalid raw word masks all tokens. The input
affine governs output coordinates and row order.</p>
<p>NASA Harvest publishes the MIT-licensed checkpoints as PyTorch state dictionaries.
Convert the chosen <code>encoder.pt</code> to safetensors with its tensor names, dtypes and
shapes preserved. <code>loadGalileoEncoderSafetensors(bytes, model, patchSize)</code> accepts
F32, F16 and BF16 tensors, fuses Q, K and V, and resizes the spatial projections.
Upload its packed float32 result to <code>weights</code> for the same model and patch size.
<code>getGalileoEncoderWeightLength(model, patchSize)</code> reports the required word count.
<a href="https://huggingface.co/nasaharvest/galileo">Galileo model card</a> ·
<a href="https://huggingface.co/nasaharvest/galileo/tree/main/models/nano">Nano checkpoint directory</a> ·
<a href="https://huggingface.co/nasaharvest/galileo/tree/main/models/tiny">Tiny checkpoint directory</a>.</p>
<p>Pass caller-owned output views and add the contributor with <code>graph.add(encoder)</code>
before compiling the command graph. The graph owns scratch storage. Output views
can share a buffer if their ranges are disjoint and meet WebGPU binding rules.
Use distinct buffers for patch vectors and patch validity because the vector
publication dispatch reads validity.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>patches.vectors</code></td>
<td>Packed float32 <code>[cell, dimensions]</code>. Each row averages the visible, final-normalized tokens in that patch and the visible tile-wide temporal and static tokens.</td>
</tr>
<tr>
<td><code>patches.validity</code></td>
<td>One uint32 per patch. Zero marks an invalid row whose components are all NaN.</td>
</tr>
<tr>
<td><code>pixels</code></td>
<td>Optional <code>vectors</code> and <code>validity</code> views in the same formats. Each pixel receives its containing patch's result.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One uint32, set to 1 when every patch is valid and every visible attention query completed in all blocks.</td>
</tr>
</tbody>
</table>
<p>The contributor reports <code>dimensions</code>, <code>patchGrid</code> and <code>pixelGrid</code>. Both grids retain
the input affine orientation and CRS. Packed vectors and validity can feed the
raster embedding operators directly. A patch requires finite float32 channel sums.
Overflow before division invalidates the patch even when the mean would fit.</p>
<p>Every block attends across the visible tokens in the tile. There are at most 1,536
declared token slots, including masked ones, subject to device buffer, workgroup
and dispatch limits. Attention work and temporary summary storage grow quadratically
with the slot count. Replay can change band values, validity, months, resolution
and packed weights while preserving the construction-time shape.</p>
<p>{/* lens:GPURasterGalileoEncoder */}</p>
<h3 id="gpurastergalileoencoderoperation"><code>GPURasterGalileoEncoderOperation</code></h3>
<p>Use the same grid, model, patch size and slot count with a published <code>GPUGraph</code>.
Supply single-chunk graph value names for each band's <code>values</code> and optional
<code>validity</code>, plus <code>months</code> where required, <code>parameters</code> and <code>weights</code>. The operation
allocates the requested named patch and optional pixel outputs and the complete
word. Add it to the graph with <code>graph.add(operation)</code>.</p>
<p>{/* parameters: GPURasterGalileoEncoder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastergalileoencoder-parameters"><code>GPURasterGalileoEncoder</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterGalileoEncoder</code>.</p>
<ul>
<li>Packer: <code>getGPURasterGalileoEncoderParameterValues(inputResolutionMeters?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>inputResolutionMeters</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterprithviencoder"><code>GPURasterPrithviEncoder</code></h2>
<p>Encode one co-registered tile sequence with Prithvi-EO-2.0 Tiny-TL. Import
<code>GPURasterPrithviEncoder</code>, <code>packPrithviEncoderWeights</code> and <code>getPrithviEncoderWeightLayout</code>
from <code>@luma-contributors/analysis/raster-analysis</code>. Add the contributor with
<code>graph.add(encoder)</code>. Supply one shared <code>GPURasterMetadata</code> and one to four <code>frames</code>
in acquisition order. Grid axes must be multiples of 16 from 16 to 224 cells.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>frames</code></td>
<td>Six packed row-major float32 buffer bands per acquisition, named <code>blue</code>, <code>green</code>, <code>red</code>, <code>narrowNir</code>, <code>swir1</code> and <code>swir2</code>. Use identity band scale and offset. Mark finite no-data sentinels with zero in the band's optional <code>validity</code> view.</td>
</tr>
<tr>
<td><code>standardize</code></td>
<td>Defaults to <code>true</code> and applies the six Tiny-TL means and standard deviations to HLS digital numbers. Pass <code>false</code> for already standardized samples.</td>
</tr>
<tr>
<td><code>temporalCoordinates</code></td>
<td>Optional packed float32 <code>[year, dayOfYear]</code> pairs in frame order. Years are integers 1–9999. The Gregorian ordinal starts at 1 and ends at 365, or 366 in a leap year. The caller resolves calendar instants and time zones before packing.</td>
</tr>
<tr>
<td><code>locationCoordinates</code></td>
<td>Optional packed float32 <code>[latitude, longitude]</code> pair in WGS84 degrees for the tile centre. Supply <code>spatialContext</code> with longitude-latitude coordinates and datum <code>EPSG:4326</code>. The metadata is independent of the raster CRS.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Caller-uploaded float32 shards in the packed encoder layout.</td>
</tr>
<tr>
<td><code>maximumWeightBufferBytes</code></td>
<td>Defaults to 32 MiB. If overridden, supply the same value to the contributor and weight packer.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned <code>vectors</code>, <code>validity</code> and <code>status.complete</code> views.</td>
</tr>
</tbody>
</table>
<p>Pass decoded checkpoint tensors to <code>packPrithviEncoderWeights</code>. The packer accepts
state-dictionary names with or without <code>encoder.</code>, transposes the Conv3d and linear
weights into the packed layout and derives the frozen 3D positional table.
<code>getPrithviEncoderWeightLayout</code> describes the shard lengths and tensor offsets for an
existing packed upload. Obtain and decode the checkpoint separately.
<a href="https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL">Prithvi-EO-2.0 Tiny-TL model card</a></p>
<p>The encoder projects 1 × 16 × 16 patches and adds their fixed position embeddings.
Optional time and location encodings use checkpoint scales and reduce their angles
before sine and cosine. Twelve pre-normalized attention and MLP blocks run in float32
with the erf-based GELU approximation. Attention spans up to 785 tokens, including
CLS. The encoder discards CLS after final normalization. The native positional grid
has 14 × 14 patches per frame. Smaller axes use endpoint-aligned bicubic interpolation,
with a singleton axis reading source coordinate zero.</p>
<p>Allocate <code>(width / 16) * (height / 16) * (192 * frames.length)</code> float32 values in
<code>output.vectors</code>, one uint32 per patch in <code>output.validity</code> and one uint32 in
<code>output.status.complete</code>. Each row-major patch stores 192 features from each
acquisition, concatenated in frame order. All three output ranges must be logically
disjoint. The vectors and validity also need disjoint aligned binding ranges because
they bind together. The complete word can immediately follow the validity range.</p>
<p>The encoder exposes <code>embeddingGrid</code>, <code>pixelCount</code> and <code>dimensions</code> for these patch
vectors. The source affine governs patch order. The patch affine keeps the origin on
area grids and moves it to the centre of the first patch on point grids. The patch
pyramid preserves the source overview <code>level</code> and divides <code>levelZeroOrigin</code> by 16,
including fractional patch offsets. Use <code>output.validity</code> as the embedding consumer's
mask and check its dimension limit before connecting it.</p>
<p>A masked or nonfinite band sample, malformed supplied metadata, numerical failure or
final hidden magnitude above <code>1.7014117331926443e38</code> results in NaN vectors, zero
validity and <code>complete = 0</code> for the tile. All tokens can influence one another.
The magnitude bound protects the final LayerNorm's float32 anchor subtraction.
Replay can change GPU view contents. The grid, acquisition count, band and weight
layouts, standardization mode and optional port presence are fixed at construction.</p>
<p>{/* lens:GPURasterPrithviEncoder */}</p>
<h3 id="gpurasterprithviencoderoperation"><code>GPURasterPrithviEncoderOperation</code></h3>
<p>The named graph operation accepts the same grid and options. It takes each band's
<code>values</code> and optional <code>validity</code>, any coordinate views and each weight shard by graph
value name. It allocates the named vectors, validity and complete outputs.</p>
<h2 id="gpufourierneuraloperator"><code>GPUFourierNeuralOperator</code></h2>
<p>Import <code>GPUFourierNeuralOperator</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPUFourierNeuralOperator(props))</code>. Supply a complete periodic
raster and caller-trained weights for forward inference. Prepare scaling, features and
any coordinate channels before upload. Each Fourier block adds a pointwise affine skip to
a truncated spectral convolution, then applies its activation. Pointwise affines lift
the input to hidden channels and project the final hidden tensor to output channels.
The forward FFT is unscaled and the inverse divides by the cell count.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>input.values</code></td>
<td>Float32 <code>[row, column, inputChannel]</code> in native raster row order.</td>
</tr>
<tr>
<td><code>input.validity</code></td>
<td>Optional uint32 per cell. Zero invalidates the entire grid.</td>
</tr>
<tr>
<td><code>weights.lifting</code>, <code>weights.layers[N].skip</code>, <code>weights.projection</code></td>
<td>Float32 <code>weights</code> in <code>[inputChannel, outputChannel]</code> order and <code>bias</code> with one value per output channel.</td>
</tr>
<tr>
<td><code>weights.layers[N].spectralWeights</code></td>
<td>Float32 <code>[retainedRowModeCount, modeCountX, hiddenChannelCount, hiddenChannelCount, 2]</code>. The final axis stores real then imaginary.</td>
</tr>
<tr>
<td><code>output.values</code></td>
<td>Float32 <code>[row, column, outputChannel]</code> on the input affine, with NaN on incomplete submissions.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One uint32 per cell. All cells share the same validity.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One uint32. One certifies a finite inference across the grid.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One uint32. One identifies a usable surrogate result.</td>
</tr>
</tbody>
</table>
<p><code>modeCountX</code> and <code>modeCountY</code> include DC and can extend through Nyquist. Each retained row
uses FFT order. For height eight and <code>modeCountY: 3</code>, pack rows <code>[0, 1, 2, 6, 7]</code>.
Count Nyquist once. Strictly negative column modes use the conjugate of the opposite
two-dimensional bin. For column zero and horizontal Nyquist, taking the real inverse
projects the supplied boundary weights onto the Hermitian spectrum. Independently specified
weights at these boundary bins can share one effective real response.</p>
<p>Use <code>packFourierNeuralOperatorSafetensors(source, shape)</code> to decode F32, F16 or BF16 tensors
into nested float32 arrays. Use <code>lifting.weight</code>, <code>lifting.bias</code>, <code>layers.N.skip.weight</code>,
<code>layers.N.skip.bias</code>, <code>layers.N.spectral.weight</code>, <code>projection.weight</code> and <code>projection.bias</code>
as checkpoint tensor names. Upload the decoded arrays as graph views using the layouts above.</p>
<p>Grid axes must be powers of two from 2 to 2,048 cells. The transform wraps on both axes and
operates in raster index space. Use up to 64 channels per stage and eight layers. Each weight
and output binding must fit the device. Logical scratch is capped at 256 MiB, including
FFT allocations. Use distinct writable destinations. Grid metadata, tensor layouts, mode
counts and activations are fixed at construction. Input, validity and weight contents can
change on each submission.</p>
<p>A missing cell or a nonfinite input, weight or checked intermediate clears both status
words and all validity flags. Complex products, accumulations and FFT intermediates must fit
float32 even when the real projection discards an imaginary component. At a self-conjugate bin
the operator checks the discarded product for overflow. For example, a unit 2 × 2 input
and DC weight <code>0 + 1e38i</code> clear <code>complete</code> even though the exact real result is zero.
Model accuracy and applicability depend on the checkpoint and its training distribution.
See <a href="https://arxiv.org/abs/2010.08895">Li et al., Fourier Neural Operator for Parametric Partial Differential Equations</a>.</p>
<p>{/* lens:GPUFourierNeuralOperator */}</p>
<h2 id="gputiledinference"><code>GPUTiledInference</code></h2>
<p>Import <code>GPUTiledInference</code> from <code>@luma-contributors/analysis/raster-analysis</code> to run a dense model
on overlapping tiles. <code>planGPUTiledInference</code> derives a row-major tile lattice from the full raster
<code>grid</code>, <code>tileWidth</code>, <code>tileHeight</code>, <code>halo</code> and the model's <code>receptiveFieldRadius</code> in pixels. The
stride is tile size minus twice the halo on each axis, and final tiles shift inward when necessary.
Each stride must be positive. The source affine governs both tile and output affines, including
rotation and shear.</p>
<p>Tile grids translate the level-zero origin from the supplied origin or <code>[0, 0]</code>, matching
<code>planRasterWindows</code>. A shifted overview tile clears that origin because the overview
downsample ratio is absent from the grid descriptor.</p>
<p>Call <code>plan.getWindow(outputBounds)</code> to obtain the required <code>inputBounds</code> and <code>inputGrid</code> for
a half-open output window on the source grid. Omit <code>outputBounds</code> for the full raster. Load
each packed float32 band over <code>inputBounds</code> in source row order. Use the same global tile lattice
for every window. Output views cover <code>window.outputGrid</code>, including when the source is loaded
a window at a time.</p>
<p>The caller provides <code>model.addTileToGraph(graph, tile)</code>. Add compute or copy nodes that read
<code>tile.input</code> and write <code>tile.prediction</code> on the same tile lattice. Both use packed NCHW order with
batch size one. Parallel uint32 <code>tile.validity</code> records valid input samples, including observed
zeros. Masked, raw nodata and nonfinite or nonfinite-calibrated samples have value zero and
validity zero. Predictions start as NaN. Supply a finite value for every prediction channel at a
pixel to contribute. Use the supplied <code>tile.scratch</code> buffers for mutable intermediate state,
one buffer per <code>model.scratchByteLengths</code> entry. Import persistent weights as read-only views.
Set <code>model.maximumCommandNodeCount</code> to cover all compute and copy nodes added per tile.</p>
<p>Bands may supply static scale, offset and raw nodata. A two-word float32 <code>calibration</code> view
allows scale and offset to change on replay. Pack four words to update raw nodata matching too
with <code>getGPUTiledInferenceCalibrationParameterValues(scale, offset, noDataValue)</code>. Pass NaN
as the third argument to disable sentinel matching in the four-word form. Matching uses the raw
sample before calibration.</p>
<p>Stitching excludes <code>min(halo, receptiveFieldRadius)</code> cells at each internal tile edge.
The <code>blend</code> modes are <code>none</code>, <code>linear</code>, <code>cosine</code> (default), and <code>gaussian</code>.
They apply over the remaining eligible halo, with unit weight in the core and at true raster
edges on that axis. Corner weights multiply. The stitcher updates a normalized weighted mean
with a float32 rounding correction per output value and keeps the weight sum separately.
A deterministic local model with sufficient halo, matching true-boundary behavior, and consistent
feature phase preserves a bitwise-identical prediction wherever eligible tiles agree. Different
predictions and tapered weights are subject to float32 rounding. Global-context models can
require approximate tiling.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>values</code></td>
<td><code>float32</code></td>
<td>One packed window plane per prediction channel, NaN where weight is zero.</td>
</tr>
<tr>
<td><code>weightSum</code></td>
<td><code>float32</code></td>
<td>Sum of eligible prediction weights per cell.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One per cell when an eligible finite prediction contributed.</td>
</tr>
<tr>
<td><code>labels</code></td>
<td><code>uint32</code></td>
<td>Optional zero-based argmax with lowest-channel tie breaking and <code>0xffffffff</code> for nodata.</td>
</tr>
</tbody>
</table>
<p><code>maximumTileBatchByteLength</code> must fit a four-byte correction word per window output value
and at least one tile slot. The slot holds four bytes per input, validity and prediction
element plus declared scratch. Account separately for input and output buffers, model weights
and backend overhead. There are at most 384 input bands, 384 prediction channels and 256
declared scratch views per slot. Tile and window-local element counts must fit uint32 and
buffers must fit device limits. Use smaller windows, tiles, or adapter scratch as appropriate.</p>
<p>Call <code>graph.add(new GPUTiledInference(props))</code> and compile. The contributor reports
<code>tilesPerBatch</code>, <code>batchCount</code> and <code>graphPartitionCount</code>. A graph has at most 32,768
estimated commands. For a window spanning multiple graphs, construct identical settings
with successive zero-based <code>graphPartition.index</code> values, including index zero. Import the same
input, weights, output and separate float32 <code>graphPartition.correction</code> buffers in every graph.
The correction has one word per output value. Submit partitions in index order on one queue for
each replay, releasing each compiled partition once its work completes to bound resident scratch.</p>
<p>To submit one logical batch at a time on a dedicated graph, use
<code>compiled.createExecution({maximumInvocationCount: Number.MAX_SAFE_INTEGER}, {publicationPolicy: 'progressive'})</code>
and submit each <code>encodeNext</code> with a fresh encoder. A single submission per graph also works.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>tileCount</code></td>
<td>Tiles processed for this output window.</td>
</tr>
<tr>
<td><code>batchCount</code></td>
<td>Logical tile batches stitched so far.</td>
</tr>
<tr>
<td><code>budgetLimitedBatchCount</code></td>
<td>Additional batches required by the byte budget for the tiles processed so far.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the final mosaic and validity have been published, including marked nodata.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for insufficient halo on a tiled raster, adapter-declared approximate tiling, or misaligned tile origins.</td>
</tr>
</tbody>
</table>
<p>All status views are one-word uint32 outputs. Each output requires a distinct caller-owned
buffer. Read the mosaic and labels after the final checkpoint.
<code>model.tileOriginAlignment</code> defaults to <code>[1, 1]</code> in source columns and rows.
End-tile shifts can violate alignment even when regular strides satisfy it. Read
<code>tile.tile.bounds</code> to resolve the actual origin. Declare <code>model.approximateTiling</code> when
tile-local context changes predictions.</p>
<p>{/* lens:GPUTiledInference */}</p>
<h3 id="model-adapters-for-tiled-inference">Model adapters for tiled inference</h3>
<p>Use the <a href="/luma-contributors/docs/api/gpu-raster/model-tensor">model tensor I/O schema</a> to select and order bands. The tiler provides
batch-one NCHW float32 tiles with a parallel uint32 validity view. Budget conversion workspace
for NHWC, float16, padding or resizing. Carry the tile affine into preprocessing and restore
predictions to the tile lattice before writing <code>tile.prediction</code>.</p>
<p>Size each slot's scratch from the model's workspace plan, including conversion and intermediate
outputs. Pass the slot allocator to the model's node builder and import weight buffers read-only.</p>
<table>
<thead>
<tr>
<th>Model</th>
<th>Adapter work</th>
</tr>
</thead>
<tbody>
<tr>
<td>TESSERA Nano</td>
<td>Allocate its planned workspace in the slot. Pack channel planes into acquisitions, including day of year. Intersect band and quality masks per acquisition. Transpose the 128-element embeddings back to channel planes and carry pixel validity.</td>
</tr>
<tr>
<td>RAFT Small</td>
<td>Pack both RGB inputs and masks, align tile origins to the feature lattice, and budget recurrence and correlation state. Preserve the flow units and publish both displacement planes. Exact tiling requires a known context and displacement bound.</td>
</tr>
<tr>
<td>Depth Anything V2</td>
<td>Budget the encoder and decoder workspace. Preserve patch alignment, native resize conventions and relative inverse-depth units. Global attention makes tiled inference approximate.</td>
</tr>
<tr>
<td>MobileSAM</td>
<td>Budget the encoder and decoder tensors, map prompts into tile coordinates and preserve mask identities. Restore logits to the tile lattice before applying the mask threshold. Declare approximate tiling for tile-local image context.</td>
</tr>
<tr>
<td>XFeat</td>
<td>Allocate feature tensors in the slot and restore dense scores or descriptors to the tile lattice. Perform sparse keypoint selection, matching and affine fitting after stitching.</td>
</tr>
<tr>
<td>MoGe-2</td>
<td>Budget activations and preserve the camera frame and depth scale. Split XYZ and normals into prediction planes with shared validity. Compute image-wide camera quantities separately and declare approximate tiling.</td>
</tr>
<tr>
<td>DINO dense features</td>
<td>Use the builder's scratch plan and preserve patch phase. Run once per tile and transpose all 384 features into channel planes. Gate every channel block with the same pixel mask and declare approximate tiling for global attention.</td>
</tr>
<tr>
<td><code>GPURasterCloudMask</code></td>
<td>Pass red, green and near-infrared bands and use the model's declared scratch slots. Exclude invalid or failed predictions before stitching four logit planes with a linear taper. Apply softmax once to the mosaic. Tile-local normalization and global context make multi-tile predictions approximate. See <a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#cloud-mask-tile-blending">Cloud-mask tile blending</a>.</td>
</tr>
</tbody>
</table>
<h3 id="tiledinferenceviewportcache"><code>TiledInferenceViewportCache</code></h3>
<p>Import <code>TiledInferenceViewportCache</code> from <code>@luma-contributors/analysis/raster-analysis</code> to reuse
complete prediction and embedding tiles from one source pyramid. Each entry in <code>levels</code> supplies
the same grid, tile dimensions, halo and receptive field radius as the tiler for that overview,
plus its initial <code>inputRevision</code>. Declare unique <code>grid.level</code> values. A missing grid level means
zero. Create a fresh cache when the source or its geometry changes.</p>
<p>Call <code>requestViewport({level, modelId, kind, outputBounds})</code> with half-open bounds in level pixel
coordinates. Omit <code>outputBounds</code> to request the full level. The result contains the tiler's window,
the current input revision and row-major tile descriptors, including overlap contributors.
Each descriptor's <code>tile.grid</code> carries its affine footprint. Read the borrowed <code>tiles[i].value</code>
on a hit. On a miss, evaluate the full <code>tiles[i].tile.bounds</code>, including the halo, then call
<code>tiles[i].publish({values, validity, byteLength})</code> once the artifact is ready for use. Include
weights, preprocessing, calibration and other artifact-affecting options such as prompts in a
nonempty <code>modelId</code>. An embedding can use an encoder identity shared by multiple prediction heads.</p>
<p>The cache retains the original payloads by reference, preserving their prediction or embedding
words and validity. Both payload fields must be non-null. Successful publication consumes that
tile request even after eviction. Request the viewport again to repopulate an evicted tile.
Malformed payloads throw before eviction and leave an otherwise eligible request available for
retry. A stale, duplicate or oversized result, or a result published after disposal, is declined.</p>
<p>After an edit, call <code>invalidate(level, nextInputRevision, pixelBounds)</code> for every affected
overview, accounting for resampling and preprocessing. A level's revisions are nonnegative safe
integers and must strictly increase. Edit bounds have ordered uint32 half-open edges. Any
intersection with a tile's full input footprint, including its halo, removes that tile's
artifacts across models and kinds. Touching exclusive edges and empty edits preserve entries.
Omit the bounds to clear the level. Unaffected payloads carry forward to the new revision. Discard
old viewport snapshots after a revision advance.</p>
<p><code>maximumEntryCount</code> and <code>maximumViewportTileCount</code> must be positive uint32 counts.
<code>maximumCacheByteLength</code> and each payload's <code>byteLength</code> must be positive safe integers. Both
artifact kinds share one least-recently-used cache budget. Charge all bytes retained by an entry,
including validity. The caller accounts for outstanding borrowed references and external
allocations. Keep payloads immutable and alive while cached or borrowed. Use the payloads returned
by <code>publish().evicted</code>, <code>invalidate()</code> and <code>destroy()</code> to retire storage after the last cache
reference and GPU use, accounting for shared handles. The caller manages model execution, GPU
submissions, synchronization and overview selection.</p>
<p>The Node and WebGPU viewport cache specs exercise half-open edits, reuse and publication. The
synthetic WebGPU sequence compares prediction, embedding and validity words with uncached
recomputation, counts encoder and head evaluations, and checks reuse of one encoder's embedding
by a second head. <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/tiled-inference-viewport-cache.node.spec.ts">Node spec</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/tiled-inference-viewport-cache.spec.ts">WebGPU spec</a></p>
<p>{/* parameters: GPUTiledInference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputiledinference-parameters"><code>GPUTiledInference</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTiledInference</code>.</p>
<ul>
<li>Packer: <code>getGPUTiledInferenceCalibrationParameterValues(scale?, offset?, noDataValue?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>scale</code> (<code>unknown</code>)</li>
<li><code>offset</code> (<code>unknown</code>)</li>
<li><code>noDataValue</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddingdequantize"><code>GPURasterEmbeddingDequantize</code></h2>
<p>Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.</p>
<p>AlphaEarth stores each component as an int8 <code>q</code> and decodes it as <code>sign(q) * (q / 127.5)^2</code>, with <code>q = -128</code>
as NoData; a pixel with NoData in any band is invalid. The decoded vector has length close to one, not
exactly one, because of the 8-bit rounding; set <code>normalize</code> to divide by the length so dot products are
exact cosines. <code>output.validity</code> is optional.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterEmbeddingDequantize} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView, GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Borrowed application inputs and allocated output views.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> int8Words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vectors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterEmbeddingDequantize</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pixelCount: width </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> height,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dimensions: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  quantized: int8Words, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// an uploaded Int8Array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  normalize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {vectors, validity}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h2 id="gpurasterembeddingsimilarity"><code>GPURasterEmbeddingSimilarity</code></h2>
<p>Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.</p>
<p>Cosine (or dot) similarity of every pixel to up to 64 query vectors: <code>similarity</code> for every pixel and
query, the <code>maximum</code> over the queries, the <code>bestQuery</code> (the lowest on ties) and a <code>matches</code> mask for a
per-frame threshold. Queries come from clicked pixels or from <code>GPURasterEmbeddingZoneMean</code> (the mean of a
polygon, renormalized). Cosine follows the published <code>GPUSimilaritySearch</code>: two zero vectors have
similarity one and exactly one gives zero. A non-finite query receives a NaN score and is excluded
from the winner reduction. With no eligible query, maximum is NaN, bestQuery is <code>0xffffffff</code>, and
matches is zero. Only finite computed scores are eligible: finite dot-product inputs can overflow
to an infinite score, which remains in the score table but cannot win. For pixel <code>[2^64]</code> and query
rows <code>[2^64]</code>, <code>[1]</code>, scores are <code>[+Infinity,2^64]</code> and the second query wins. Finite negative dot products remain eligible, including values below <code>-3e38</code>.</p>
<p>Similarity dot products and linear-probe logits accumulate in float32. Decisions near a threshold
or competing logit have an accumulation-error margin and can vary with band order and compiler
reassociation. For weights <code>[.5,.5,.5]</code>, the exact score of <code>[.5,2^-26,-.5]</code> and
<code>[.5,-.5,2^-26]</code> is <code>2^-27</code>. At threshold (or competing class-0 bias) <code>2^-28</code>, exact arithmetic
would give match 1 and class 1. Sequential float32 addition gives scores 0 and <code>2^-27</code>, hence
matches/classes 0 and 1 respectively. These boundary decisions are not a portable exact-arithmetic
guarantee; callers needing stable labels must keep their decision margin larger than rounding error.</p>
<p>{/* parameters: GPURasterEmbeddingSimilarity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterembeddingsimilarity-parameters"><code>GPURasterEmbeddingSimilarity</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingSimilarity</code>.</p>
<ul>
<li>Packer: <code>getGPURasterEmbeddingSimilarityParameterValues(settings)</code>, writes <code>GPU_RASTER_EMBEDDING_SIMILARITY_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterEmbeddingSimilarityParameterValues</code>:</p>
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
<td><code>matchThreshold</code></td>
<td><code>number</code></td>
<td>A pixel matches when its best similarity is at least this value.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddingnearestpixels"><code>GPURasterEmbeddingNearestPixels</code></h2>
<p>"Find places like this one": the <code>resultCount</code> pixels most similar to each query, ranked by cosine, as pixel
indices and scores. It runs the published exact <code>GPUSimilaritySearch</code> of
<code>@luma.gl/graph/gpu-vector-search</code> on the raster's vectors, so equal scores order by pixel index and the
query-by-pixel matrix is never stored.
<code>output.pixelRows</code> contains physical zero-based raster rows, with <code>0xffffffff</code> for missing matches.
Kepler exposes these as the <code>pixel_row</code> column; these values are not caller identities.</p>
<h2 id="gpurasterembeddingchange"><code>GPURasterEmbeddingChange</code></h2>
<p>Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.</p>
<p>The use Google recommends for AlphaEarth: the dot product between two years. Outputs are the cosine
similarity, the angle between the vectors (computed as <code>2 atan2(|u - v|, |u + v|)</code> of the two unit
vectors, not <code>acos</code> of the float32 cosine, so angles far below 5e-4 rad are resolved), the length of the
change vector <code>|after - before|</code> and a mask where the
cosine is below a per-frame threshold. A pixel invalid in either year is NaN. Combine the similarity with
<code>GPURasterFalseDiscoveryRateMask</code> or a percentile threshold when a map must show only significant change.</p>
<p>{/* parameters: GPURasterEmbeddingChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterembeddingchange-parameters"><code>GPURasterEmbeddingChange</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingChange</code>.</p>
<ul>
<li>Packer: <code>getGPURasterEmbeddingChangeParameterValues(settings)</code>, writes <code>GPU_RASTER_EMBEDDING_CHANGE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterEmbeddingChangeParameterValues</code>:</p>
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
<td><code>similarityThreshold</code></td>
<td><code>number</code></td>
<td>A pixel is changed when its cosine similarity between the two years is below this value.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddingtrajectory"><code>GPURasterEmbeddingTrajectory</code></h2>
<p>Measure how each pixel's embedding changes across chronological, co-registered rasters. Import
<code>GPURasterEmbeddingTrajectory</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it with
<code>graph.add(new GPURasterEmbeddingTrajectory(props))</code>. Use one of these input layouts.</p>
<ul>
<li>For a packed stack, supply <code>vectors[(pixel * yearCount + yearIndex) * dimensions + band]</code> and,
optionally, <code>mask[pixel * yearCount + yearIndex]</code>.</li>
<li>For separate decoder outputs, supply <code>annual</code> with <code>yearCount</code> entries in chronological order.
Each entry holds <code>vectors[pixel * dimensions + band]</code> and an optional <code>mask[pixel]</code>.</li>
</ul>
<p>A vector is usable when its mask is absent or nonzero, its components are finite, and its norm is
nonzero. Nonzero subnormal components are supported. Use the same raster pixel order for every
year. The contributor preserves that order, so the caller can use the original raster affine with
the outputs. Every chunked view shares complete-pixel boundaries. Empty chunks must belong to the
graph and require no dispatch or binding.</p>
<p>Allocate one packed <code>uint32</code> for <code>parameters</code> and write
<code>getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount)</code> before submission. All
seven output views are caller-owned. Replay the graph with new vector, mask, or base-year contents.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>similarity</code></td>
<td>One <code>float32</code> cosine per pixel and year in pixel-major order. A usable vector compared to itself gives 1.</td>
</tr>
<tr>
<td><code>similarityValidity</code></td>
<td>One <code>uint32</code> flag per pixel and year. A comparison requires both the base year and the compared year to be usable.</td>
</tr>
<tr>
<td><code>netAngle</code></td>
<td>One <code>float32</code> angle in radians from base to last per pixel. Read its validity from the last year's comparison flag.</td>
</tr>
<tr>
<td><code>largestStepYearIndex</code></td>
<td>One <code>uint32</code> zero-based end-year index per pixel for the largest consecutive angle. Equal comparisons choose the earliest end year.</td>
</tr>
<tr>
<td><code>largestStepAngle</code></td>
<td>One <code>float32</code> angle in radians for the largest consecutive step per pixel.</td>
</tr>
<tr>
<td><code>cumulativeAngle</code></td>
<td>One <code>float32</code> sum of successive angles in radians per pixel.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code> full-path flag per pixel. Every year must be usable, independent of the chosen base year.</td>
</tr>
</tbody>
</table>
<p>Invalid floats are NaN, invalid flags are zero, and a missing step index is <code>0xffffffff</code>. A usable
one-year stack has zero cumulative angle and no largest step. Its net angle is zero when the base
index is valid. The full path requires every year, while net angle requires only the base year and
last year. An out-of-range base index written directly to the parameter buffer invalidates the
base-year comparisons and net angle.</p>
<p>Angles use <code>2 atan2(|u - v|, |u + v|)</code> for unit vectors <code>u</code> and <code>v</code>, with a small-angle branch.
Pairwise reductions reduce rounding loss from small bands and successive turns. Step ranking
compares float32 chord geometry before rounding to radians, so distinct ranks can publish the same
angle.</p>
<p>The stack supports 1–64 years, 1–1,024 dimensions and 1–4,294,967,295 total pixels. Each flattened
chunk must fit uint32 indexing. Each dispatched view and each annual scratch allocation must fit the
device's storage limits. With the 32,768-node budget, packed input supports up to 16,383 nonempty
chunks, and annual input supports <code>floor(32767 / (yearCount + 2))</code>. Each nonempty chunk runs two
pixel-parallel trajectory passes, with five storage views per pass or six with a mask. Annual input
adds one packing pass per year per chunk on each submission. Work per pixel is proportional to
<code>yearCount * dimensions</code>.</p>
<p>{/* lens:GPURasterEmbeddingTrajectory */}</p>
<p>{/* parameters: GPURasterEmbeddingTrajectory generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterembeddingtrajectory-parameters"><code>GPURasterEmbeddingTrajectory</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingTrajectory</code>.</p>
<ul>
<li>Packer: <code>getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount)</code>, writes <code>GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.
<ul>
<li><code>baseYearIndex</code> (<code>number</code>): Zero-based index of the reference year in chronological input order.</li>
<li><code>yearCount</code> (<code>number</code>): Number of years in the input stack; bounds the accepted base year index.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddingchangeclassifier"><code>GPURasterEmbeddingChangeClassifier</code></h2>
<p>Classify change between two dates with <code>graph.add(new GPURasterEmbeddingChangeClassifier(props))</code>.
Pass decoded float32 <code>before</code> and <code>after</code> views with <code>pixelCount * dimensions</code> values each. Use
<code>pixel * dimensions + band</code> order on the same co-registered grid. The per-pixel outputs
follow that order. Use the same grid affine when wrapping them as raster bands. An optional
uint32 <code>beforeMask</code> or <code>afterMask</code> excludes pixels whose mask word is zero.</p>
<table>
<thead>
<tr>
<th>Model</th>
<th>Inputs</th>
<th>Per-pixel result</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>model.kind: 'weights'</code></td>
<td><code>classNames</code>, packed <code>parameters</code>, optional <code>hiddenWidth</code></td>
<td>Sum of changed-class softmax probabilities and highest-logit class index.</td>
</tr>
<tr>
<td><code>model.kind: 'fit'</code></td>
<td><code>classNames</code>, parallel uint32 <code>pixelRows</code> and <code>labels</code></td>
<td>Same learned outputs, using the fitted linear head.</td>
</tr>
<tr>
<td><code>model.kind: 'cosine-otsu'</code></td>
<td>Both embedding rasters and any masks</td>
<td>Cosine dissimilarity <code>(1 - cosine) / 2</code> and a binary label.</td>
</tr>
</tbody>
</table>
<p>The learned feature blocks are <code>[before, after, abs(before - after), before * after]</code>.
Name the unchanged class at index 0 and the change categories at later indices. The lowest
index wins a logit tie. Call
<code>getGPURasterEmbeddingChangeClassifierLayout(dimensions, classNames.length, hiddenWidth)</code> for
the parameter count and offsets. Each layer stores input-major weights followed by biases.
A supplied <code>hiddenWidth</code> adds one ReLU layer before the logits.</p>
<p>Fit uses equal-prior, unit-variance nearest-centroid classification. It skips invalid examples
and counts repeated examples with their multiplicity. Every class needs a usable example.
Class sums use a shared 96-bit fixed-point accumulator, then round to float32 for centroid
formation. For a class centroid μ and the class-zero centroid μ₀, the head writes weights
μ − μ₀ and bias −(μ − μ₀)·(μ + μ₀)/2. Provide <code>output.fittedParameters</code> to reuse those
coefficients as a linear weights head. Fit accepts embedding components in [−32,768, 32,768].</p>
<p>The cosine baseline uses 256 equal-width bins on [0, 1]. Two zero vectors give score zero,
and one zero vector gives score 0.5. A score at or above a nonzero threshold receives label 1.
A histogram with no nonempty split gives threshold zero and label 0 for every valid pixel.
Supply <code>output.threshold</code> to read the boundary.</p>
<p>Write <code>output.changeProbability</code> to float32, and <code>output.labels</code> and <code>output.validity</code> to uint32,
with one row per pixel. Pixels excluded by QA or nonfinite embeddings write NaN,
<code>0xffffffff</code> and zero, respectively. Learned routes also exclude nonfinite lifted features.
<code>output.status.complete</code> is one for a completed classification under these validity rules.
A missing training class, nonfinite weights or nonfinite dense predictions clears <code>complete</code>
and invalidates the entire prediction. The
one-row uint32 <code>output.status.approximation</code> is one for the binned baseline and zero for the
learned routes.</p>
<p>Pair optional <code>zones: {zoneRaster, zoneCount}</code> with <code>output.zones: {mean, validCount}</code>.
The uint32 keys span 0 through <code>zoneCount - 1</code>, with out-of-range values ignored. Each zone
gets the arithmetic mean of its valid pixel outputs and a uint32 count. Empty zones get NaN
and zero. Use separate buffers for read and write ports, including zone inputs and outputs,
and disjoint aligned ranges for writes.</p>
<p>Learned modes support 1–1,048,576 pixels, 1–256 dimensions, 2–16 classes, up to 32 hidden units
and up to 4,096 labelled rows. Cosine-Otsu supports 1–65,536 pixels and 1–1,024 dimensions.
The cosine pixel cap keeps histogram integer moments exactly representable in float32. The
Otsu objective also uses float32 arithmetic. Each binding fits within 128 MiB or the lower
device limit. The learned passes use up to 128 MiB of logical scratch. Zones support
1–65,536 groups with an 8 MiB reduction scratch budget.</p>
<p>View contents may change between submissions. Reconstruct to change the model route, class
names, hidden width, shape or presence of any binding, or the zone count.</p>
<p>{/* lens:GPURasterEmbeddingChangeClassifier */}</p>
<h3 id="gpurasterembeddingchangeclassifieroperation"><code>GPURasterEmbeddingChangeClassifierOperation</code></h3>
<p>For a mixed GPU graph, construct <code>GPURasterEmbeddingChangeClassifierOperation</code> with the same
props and replace each view with its logical graph value name. The operation declares the same
per-pixel outputs, status and optional route-specific outputs.</p>
<h2 id="gpurasterembeddingkmeans"><code>GPURasterEmbeddingKMeans</code></h2>
<p>Unsupervised clustering with the published <code>GPUKMeans</code> of <code>@luma.gl/graph/gpu-vector-search</code>: deterministic
evenly spaced valid rows as seeds (not k-means++), up to 64 Lloyd iterations encoded and skipped once the
labels stop changing, Euclidean centres and an optional <code>[iterations, changedLabels, converged]</code> status.
Normalize the vectors first to cluster by direction. This is a different contract from the planar
<code>GPUSpatialKMeans</code> of <code>gpu-spatial-analysis</code>. The check compares a converged run on separated blobs with NumPy's
blob means; it does not reproduce scikit-learn's seeding.
The optional status is <code>[iterationCount, changedLabels, converged]</code>, with <code>converged = 1</code> only
when labels stopped changing. Reaching the iteration budget with <code>converged = 0</code> leaves a provisional
clustering. Kepler requests this status for its fixed 32-round budget and refuses to publish the
label column if convergence was not reached; the error reports executed rounds and changed labels.
<code>output.counts[cluster]</code> is the membership count of that specific cluster, in the same order as
<code>output.centroids</code>; the sum alone does not validate the count vector. For vectors <code>[0,0,10,10,10]</code>
and two clusters, deterministic seed rows 0 and 2 produce counts <code>[2,3]</code>. The first round reports
<code>[1,5,0]</code>; a second round confirms unchanged labels and reports <code>[2,0,1]</code>. Omitting status keeps
the same labels, centers and counts. Call <code>contributor.getResult(graph)</code> to obtain all output views,
including a graph-owned <code>status</code> when none was allocated by the caller. This materializes passes
without scheduling them; schedule with <code>graph.add(contributor)</code>. Decode a uint32 or byte read with
<code>decodeGPURasterEmbeddingKMeansStatus</code> from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPURasterEmbeddingKMeansStatus,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterEmbeddingKMeansStatus,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterEmbeddingKMeansResult</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterEmbeddingKMeansResult</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statusReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stopping</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterEmbeddingKMeansStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPURasterEmbeddingKMeansStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(statusReadback);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(result.status, stopping.converged);</span></span></code></pre>
<p>Convergence tests unchanged assignments, not a center-displacement tolerance, and the last iterate
remains available even at the iteration limit.</p>
<h2 id="gpurasterembeddingknearestclassifier"><code>GPURasterEmbeddingKNearestClassifier</code></h2>
<p>Default <code>searchStructure: 'tiled'</code> performs exact exhaustive training with at most 256 training rows
per tiled invocation. The <code>'brute-force'</code> route accepts at most 4,096 training rows total.
The tiled route uses two scratch bindings, each <code>pixelChunkLength × neighborCount</code> elements
(one float32 distance and one uint32 training-row index per neighbor). Training count times dimensions must fit uint32 addressing, device
bindings and the command budget; aligned whole-pixel chunks support 1–1,024 dimensions.</p>
<p>Exact tiled k-nearest-neighbour classification against a labelled training set, with
scikit-learn's <code>KNeighborsClassifier</code> semantics: uniform votes among the <code>neighborCount</code> (at most 16)
nearest, the smallest class on a vote tie, the lower sample on equal distances. <code>metric</code> is <code>'euclidean'</code>
or <code>'cosine'</code> (distance <code>1 - cosine</code>; two zero vectors have similarity 1 and exactly one zero vector gives
0, as in the published <code>GPUSimilaritySearch</code>). Outputs are the label, the vote share of the winner and the share of
every class. The cost is <code>pixelCount x trainingCount x dimensions</code>.
Both routes are compared against the published <code>GPUSimilaritySearch</code>, including zero vectors,
invalid rows, ties, and training-tile boundaries. Upstream search can retain a valid row whose
float32 Euclidean distance is infinite; the local classifier requires a finite distance to count
that row as a vote. Infinite upstream distances therefore do not imply local vote eligibility.</p>
<h2 id="gpuembeddingfewshotclassifier"><code>GPUEmbeddingFewShotClassifier</code></h2>
<p>Import <code>GPUEmbeddingFewShotClassifier</code> and its helpers from
<code>@luma-contributors/analysis/raster-analysis</code>. Supply a fixed <code>grid</code> and decoded float32
<code>vectors[pixel * dimensions + component]</code> in raster order. An optional uint32 <code>mask</code> excludes
pixels with zero. Add the classifier with <code>graph.add(classifier)</code> and reuse the compiled graph
for later label batches.</p>
<p>Pack <code>edits</code> as uint32 pairs <code>[slot, class]</code> and <code>positions</code> as float32 pairs
<code>[worldX, worldY]</code>. Slots are caller-chosen stable addresses and classes are zero-based. Class
<code>0xffffffff</code> deletes a slot, ignoring its position. A batch applies edits in input order.
A rejected edit preserves the previous label. Distinct slots can share a pixel and each slot
contributes to its class.</p>
<p>Positions use the grid's native CRS and axis order. Planar and declared longitude/latitude grids
use their affine directly, so supply positions in the grid's coordinate span. Inversion subtracts
the origin with split precision, then uses a float32 inverse linear transform. Area grids use
containment and point grids use the nearest centre, with interior ties rounded toward the higher
index subject to float32 precision. Optional <code>grid.level</code> is a nonnegative safe integer.
<code>grid.levelZeroOrigin</code> takes two finite coordinates when supplied.</p>
<p>Allocate <code>state.words</code> using <code>getGPUEmbeddingFewShotClassifierStateWordCount(pixelCount, dimensions, classCount, labelCapacity)</code>. Allocate <code>state.memoryVectors</code> with
<code>labelCapacity * dimensions</code> float32 values and <code>state.memoryClasses</code> with <code>labelCapacity</code>
uint32 values. Import each state buffer plus the destinations for <code>output.prototypes</code> and
<code>output.classCounts</code> as persistent storage. Give every writable view a distinct physical
buffer disjoint from the inputs. Reuse those buffers on one queue and leave their contents to
the classifier. Write the packed record to an imported uint32 <code>GPUParameterBuffer</code> before
each submission. Use <code>reset: true</code> on the first submission and whenever vectors or mask
values change. Reset clears prior labels before applying the current batch.</p>
<p><code>output.prototypes</code> holds raw class means in class-major order and NaN for empty classes.
Edits add and retract float32 components as exact signed integer sums. Only touched classes
refresh their means, which round once to float32 with ties to even. In <code>method: 'prototype'</code>
each nonempty class receives softmax mass from its negative cosine distance divided by
temperature. The winning label follows ranked cosine scores even if probabilities round to
a tie. In <code>method: 'knn'</code> the search retains up to <code>neighborCount</code> occupied slots and pools
their softmax mass by class. Equal scores or pooled masses favor the lower class ID.
Equal neighbour scores favor the lower slot. Two zero vectors have cosine similarity one.
Pairing exactly one zero vector with a nonzero vector gives similarity zero.</p>
<p>Read normalized mass at <code>output.probabilities[pixel * classCount + class]</code>. Unmatched classes
get zero mass on valid pixels. <code>output.margin</code> is the largest probability minus the
second largest, counting a missing class as zero. Masked or nonfinite vectors, missing
support and invalid raw temperatures produce label <code>0xffffffff</code>, zero <code>output.validity</code>
and NaN in the probability and margin views.</p>
<p><code>output.suggestions.ids</code> holds valid unlabelled pixel indices in ascending margin order, then
ascending row-major pixel index order. A pixel occupied by any slot is ineligible. The destination
holds 1 through <code>pixelCount</code> rows. Convert indices to world centres using the input affine and
pixel interpretation. In
<code>output.suggestions.status</code>, <code>requiredCount</code> is the exact eligible count, <code>count</code> is the number
that fit in <code>ids</code>, and <code>overflow</code> is one when some were omitted. Unused ID slots contain
<code>0xffffffff</code>. In <code>output.status</code>, <code>invalidCount</code> counts rejected rows in the processed prefix,
<code>candidateOverflow</code> is one when edit count exceeds edit capacity, and <code>complete</code> is one when
all edits were accepted, the temperature was usable and all eligible suggestions fit.</p>
<p>The classifier accepts 1–1,048,576 pixels, 1–1,024 dimensions, 1–32 classes, 1–1,024 label
slots and an edit capacity of 1–32 rows. The kNN route requires
<code>1 &#x3C;= neighborCount &#x3C;= min(16, labelCapacity)</code>. Exhaustive search, built on
<code>GPUSimilaritySearch</code>, requires pixel count times candidate capacity times dimensions to
be at most 268,435,456. Candidate capacity is <code>classCount</code> for prototype mode and
<code>labelCapacity</code> for kNN. Views and scratch must fit device binding and allocation limits.
Portable cosine ranking supports zero and normal float32 components in both queries and
candidates, including computed prototypes. Subnormal components can flush to zero during
search. The temperature must round to a float32 value in [2^-126, 2^126].</p>
<p>{/* lens:GPUEmbeddingFewShotClassifier */}</p>
<h3 id="few-shot-map-correction-lens">Few-shot map correction lens</h3>
<p>Import <code>FewShotMapCorrectionLens</code> and <code>mountFewShotMapCorrectionLens</code> from
<code>@luma-contributors/lenses/gpu-raster/computation-pack/index</code>. Construct the lens with a
WebGPU device and <code>{classes, bind, temperature?, coordinator?, id?}</code>. Supply display names
in classifier class ID order. Use a distinct <code>id</code> per session on a shared <code>LadderCoordinator</code>.
<code>temperature</code> uses the classifier packer and defaults to 0.1.</p>
<p><code>bind(importBuffer)</code> returns the existing classifier props. Import each caller-owned packed
view by name, GPU buffer, scalar format, element length and optional byte offset. The lens
captures the named classifier properties once, including inherited getters and non-enumerable
ports, and compiles one private graph. Give all imports <code>STORAGE</code>, the <code>positions</code>, <code>edits</code> and
<code>parameters</code> inputs <code>COPY_DST</code>, and the inspected outputs <code>COPY_SRC</code>. The three replay inputs
may share a buffer with each other, the embedding raster or the mask when their byte ranges
are disjoint. The classifier's writable state and outputs require distinct buffers disjoint
from the inputs. Retain the buffers and keep the embedding raster and mask fixed for the
session.</p>
<p>Start with <code>await lens.applyEdits(0, seedEdits)</code>, passing an empty array to start without labels.
Each <code>set</code> edit supplies a stable slot, original class ID and native <code>[x, y]</code>. It adds a label to
an empty slot or changes the class or location of an occupied slot. <code>erase</code> clears a slot.
<code>set-pixel</code> takes a row-major <code>pixelId</code> and verifies that its packed float32 centre reliably maps
to the selected cell. If that check fails, the batch is refused before uploading edit inputs.
<code>positionForPixel(pixelId)</code> returns the native cell centre, including the half-pixel offset for
area grids. Encodable but invalid native-coordinate edits are counted in the classifier status.
Valid rows in the same batch still apply in order.</p>
<p>Submit subsequent batches with the last applied frame's <code>revision</code>. The lens checks it again
when a queued batch reaches the GPU. A stale request returns the current revision without
changing the classifier state. An applied result includes <code>notificationFailure</code> if a coordinator
subscriber throws after the commit. Use the revision on the applied frame for the next edit.
The lens publishes the inspected pixel and committed revision under <code>lens.pixelParam</code> and
<code>lens.revisionParam</code>.</p>
<p>Treat frame arrays as read-only snapshots. Use <code>validity</code> to interpret <code>labels</code> and the
pixel-major <code>probabilities</code>. The frame preserves the classifier's float32 probability and margin
words, class IDs and occupied-slot counts. Read the first <code>suggestions.count</code> IDs in classifier
rank order, and use <code>getSuggestion(rank)</code> for a native position and margin at a zero-based rank.
The frame also reports suggestion requirements and overflow and the classifier's <code>invalidCount</code>,
<code>candidateOverflow</code> and <code>complete</code> status.</p>
<p>Mount the optional editor with <code>mountFewShotMapCorrectionLens(element, lens)</code>. Pointer and keyboard
inspection select source cells in the raster preview. The editor colors cells by class and
uses the probability margin for color strength. Suggestions can select a cell for the slot
editor. Call the returned unmount function, then await <code>lens.destroy()</code> before releasing the
caller-owned buffers.</p>
<p>The lens inherits the classifier's limits above, including 32 classes, 1,024 slots, 32 rows
per edit batch, 1,048,576 pixels and 268,435,456 search component comparisons. Each applied frame
reads the complete inspected raster columns back to the CPU. The editor bounds the preview's
longest side to 384 pixels and shows up to 12 suggestions. Try the editor on the
<a href="/luma-contributors/fn/raster-embedding-few-shot-classifier">few-shot classifier page</a>.</p>
<p>{/* parameters: GPUEmbeddingFewShotClassifier generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuembeddingfewshotclassifier-parameters"><code>GPUEmbeddingFewShotClassifier</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUEmbeddingFewShotClassifier</code>.</p>
<ul>
<li>Packer: <code>getGPUEmbeddingFewShotClassifierParameterValues(settings?)</code>, writes <code>GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH</code> (3) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEmbeddingFewShotClassifierParameterValues</code>:</p>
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
<td><code>temperature</code> (optional)</td>
<td><code>number</code></td>
<td>Positive softmax temperature, default 0.1.</td>
</tr>
<tr>
<td><code>editCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of front entries presented in the edits and positions buffers, default 0.</td>
</tr>
<tr>
<td><code>reset</code> (optional)</td>
<td><code>boolean</code></td>
<td>Start with empty memory before applying the batch, default false.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddinglinearprobe"><code>GPURasterEmbeddingLinearProbe</code></h2>
<p>Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.</p>
<p>Inference of a host-trained linear probe: <code>softmax(W x + b)</code>, the prediction of a multinomial
<code>LogisticRegression</code> (<code>coef_</code>, <code>intercept_</code>) with up to 64 classes, computed with the maximum subtracted so
large logits do not overflow. A binary scikit-learn model has one row; pass the two rows <code>[0, w]</code> with
intercepts <code>[0, b]</code>.</p>
<h2 id="gpurasterembeddinghead"><code>GPURasterEmbeddingHead</code></h2>
<p>Use <code>graph.add(new GPURasterEmbeddingHead(props))</code> to predict class probabilities or continuous
bands from aligned per-pixel embeddings or calibrated multispectral channels. Pass <code>grid</code> and a
float32 <code>vectors</code> view in raster row order with the feature dimension varying fastest. An
optional uint32 <code>validity</code> view masks whole vectors with zero. An encoder that writes this layout
can feed the head directly. Output bands carry the grid's affine, CRS, pixel interpretation and
overview metadata.</p>
<p>Set <code>model.kind</code> to <code>'classification'</code> with <code>classCount</code>, or <code>'regression'</code> with <code>bandCount</code>.
Omit <code>model.hiddenWidths</code> or pass an empty array for a linear head. One or two widths add ReLU
layers before the final affine layer. <code>getGPURasterEmbeddingHeadLayout(model)</code> gives the packed
weight and bias offsets. For a layer of width <code>W</code>, the coefficient at input channel <code>i</code> and
output channel <code>j</code> is at <code>weightOffset + i * W + j</code>. Biases follow the weights. Use
<code>initializeGPUDenseNetworkParameters</code> from <code>@luma-contributors/analysis/analysis-core</code> to generate
initial weights in this layout.</p>
<p>In <code>mode: 'inference'</code>, supply <code>weights</code> and one caller-owned view per output band.
Classification writes softmax <code>output.probabilities</code> and uint32 argmax <code>output.labels</code>. The
lowest class index wins ties. Regression writes float32 <code>output.values</code> in model channel order.
Both routes expose a borrowed <code>raster</code> and write <code>output.validity</code> and <code>output.status.complete</code>.
Band IDs are <code>probability-0</code> onward and <code>labels</code>, or <code>regression-0</code> onward. Invalid pixels have
zero validity, NaN floats and, for classification, label <code>0xffffffff</code>. An invalid model or an
optional <code>fitComplete</code> word other than one clears <code>complete</code> and invalidates all predictions.</p>
<p>In <code>mode: 'fit'</code>, supply <code>pixelRows</code> containing one <code>row * grid.width + column</code> per observation,
<code>targets</code>, <code>initialWeights</code>, <code>adamParameters</code> from <code>getGPUAdamStepParameterValues</code>, and
<code>maximumIterations</code>. Classification takes zero-based uint32 targets. Regression takes float32
targets with the output channel varying fastest. Repeated indices contribute repeated observations.
The fit excludes out-of-range indices, masked or invalid vectors, invalid classes and rows with
nonfinite targets. It minimizes mean cross-entropy over accepted observations or mean squared error
over accepted observations and channels. Each execution copies the initial weights, clears the
optimizer moments and resets the loss history.</p>
<p><code>output.lossHistory[k]</code> holds the objective after <code>k</code> updates, with NaN in unused slots. The
status fields count excluded observations (<code>invalidCount</code>) and Adam updates (<code>iterationCount</code>).
A usable iterate with a finite objective and a nonempty accepted batch sets <code>complete</code>. A
plateau sets <code>converged</code>. A usable fit that exhausts its budget keeps the final weights and sets
<code>iterationLimitReached</code>. A zero budget evaluates the initial objective. A failed fit clears
both stop flags and <code>complete</code>. Connect <code>output.weights</code> and <code>output.status.complete</code> to
<code>weights</code> and <code>fitComplete</code> on a later inference contributor in the same graph.</p>
<h3 id="limits">Limits</h3>
<p>The head accepts 1–1,024 input dimensions, zero to two hidden layers of width 1–64, and 1–64
output channels. One grid may have at most 1,048,576 cells. Fit accepts up to 4,096 labelled
observations and 0–64 updates. Dense layout and planning cap parameters at 100,000, planned
multiply-accumulates at five billion, each binding at 128 MiB or the lower device limit, and
inference scratch at 256 MiB before lifetime reuse. The effective size depends on the
combination of shape, work and binding limits.</p>
<p>Linear classification bounds feature, weight and bias magnitude at 2^56. A feature beyond
that bound invalidates its pixel. Out-of-range model parameters clear <code>complete</code> and invalidate
all predictions. All routes require relevant forward intermediates and fit gradients to remain
representable in float32.</p>
<h3 id="pretrained-segmentation">Pretrained segmentation</h3>
<p>A compatible permissively licensed head can supply its class order and weights after converting
its affine or 1×1 projection to the dense layout. A decoder with spatial context, feature
pyramids or upsampling requires an architecture-specific inference producer. Use GN-GCV-09 for
feature order and normalization and GN-GCV-10 to stitch tile logits on the source grid. Create
probability bands from the stitched logits and attach validity and the affine. Verify the licenses
of the code and the exact weight artifact independently under DEC-NN-USE. This contributor takes
caller-supplied weights.</p>
<p>{/* lens:GPURasterEmbeddingHead */}</p>
<h2 id="pca-to-rgb">PCA to RGB</h2>
<p><code>GPURasterEmbeddingProjection</code>: Aligned GraphVectorView pixel records support chunked input with
1–1,024 components; whole embedding records stay together.</p>
<p>Three steps, with only the eigenproblem on the CPU:</p>
<ol>
<li><code>GPURasterEmbeddingCovariance</code> writes the mean vector and the sample covariance (divisor <code>n - 1</code>) of the
usable pixels. The sums are two-pass and in fixed-order partial ranges (<code>rangeCount</code> up to 256), so the
result is reproducible.</li>
<li><code>getRasterEmbeddingPrincipalComponents(covariance, dimensions, componentCount)</code> finds the components in
binary64 (cyclic Jacobi, at most 128 x 128). The sign of each component makes its largest loading
positive, scikit-learn's <code>svd_flip(u_based_decision=False)</code> convention, so maps agree with a NumPy or
scikit-learn reference. <code>getRasterEmbeddingStretchRanges(eigenvalues, 2)</code> gives a two-sigma stretch.</li>
<li><code>GPURasterEmbeddingProjection</code> writes the scores <code>(x - mean) . component</code> and, for three or more
components, an RGB image stretched to <code>[0, 1]</code>.</li>
</ol>
<p>Only positive finite spreads after float32 conversion are usable. An unusable spread falls back
to the widest usable spread; if none is usable, every range is <code>[-1,1]</code>. For eigenvalues
<code>[1e100,0,0]</code>, even the first binary64 spread overflows float32, so all three use <code>[-1,1]</code>.
Projection normalizes wide finite stretch endpoints in a common power-of-two frame before subtraction;
<code>[-2^127,2^127]</code> maps score zero to 0.5. Covariance centers in an anchor-relative frame,
independently of the rounded public mean, to retain low-contrast variance. Compensated range sums
and their compensated merge compute the public mean separately in caller units, so an unrepresentative
anchor does not introduce cancellation into a sparse band’s public mean.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getRasterEmbeddingPrincipalComponents,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getRasterEmbeddingStretchRanges,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterEmbeddingProjectionParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> covarianceReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">components</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">eigenvalues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getRasterEmbeddingPrincipalComponents</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(covarianceReadback, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stretchRanges</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getRasterEmbeddingStretchRanges</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(eigenvalues, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterEmbeddingProjectionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({stretchRanges});</span></span></code></pre>
<p>{/* parameters: GPURasterEmbeddingProjection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterembeddingprojection-parameters"><code>GPURasterEmbeddingProjection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingProjection</code>.</p>
<ul>
<li>Packer: <code>getGPURasterEmbeddingProjectionParameterValues(settings)</code>, writes <code>GPU_RASTER_EMBEDDING_PROJECTION_PARAMETER_LENGTH</code> (6) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterEmbeddingProjectionParameterValues</code>:</p>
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
<td><code>stretchRanges</code></td>
<td><code>readonly (readonly [number, number])[]</code></td>
<td><code>[low, high]</code> of the first three components, mapped to <code>[0, 1]</code> and clamped. Use <code>getRasterEmbeddingStretchRanges(eigenvalues)</code> for a two-sigma stretch.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterembeddingzonemean"><code>GPURasterEmbeddingZoneMean</code></h2>
<p>The mean embedding of each polygon, weighted by coverage and renormalized to unit length: a descriptor to
search with, or to compare zones. Pixels come from a <code>zoneRaster</code> (one id per pixel, weight one) or from
the complete output of <code>GPURasterFractionalCoverage</code>, so a
border pixel shared by two polygons counts toward each in proportion to its overlap. Sums are 96-bit
fixed-point integers added atomically, so they do not depend on thread order; the only rounding is the
conversion to float32. <code>output.meanLengths</code> is the length of the mean before renormalization, 1 when the
zone points one way and near 0 when its pixels cancel. A zone without usable weight is NaN.</p>
<p>Pass the whole producer output as <code>tuples: coverage</code>. <code>status.count</code> bounds the readable compact
prefix; tails are unspecified. Without candidate exhaustion, <code>requiredCount</code> counts required tuples,
and <code>overflow</code> means tuple output did not fit. With candidate exhaustion, <code>candidateOverflow</code> is nonzero
and <code>requiredCount</code> is the sentinel <code>0xffffffff</code>: the true required tuple count is unknown, so this
sentinel is not a tuple-capacity request. Increase the candidate budget and rerun this route before
sizing tuple output from the resulting count. <code>overflow</code> can still be zero on candidate loss.
<code>zoneValidity</code> is in the zone row domain; zero suppresses the corresponding zone's mean and weight. The reducer suppresses incomplete means and weights as NaN
when these controls indicate loss. <code>zoneValidity</code> must occupy a different physical buffer from
writable means/weights, even when byte ranges would be disjoint. A count-only tuple input is appropriate
only for externally certified complete tuples.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterEmbeddingZoneMean,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterFractionalCoverage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView, GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFractionalCoverage>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pixelCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">zoneCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vectors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> means</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterEmbeddingZoneMean</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pixelCount, dimensions: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, zoneCount, vectors, tuples: coverage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {means, weights}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h2 id="gpurasterembeddingpyramidlevel"><code>GPURasterEmbeddingPyramidLevel</code></h2>
<p>The unit-vector-mean overview. The generic mean overview (<code>GPURasterOverview</code>, <code>gdaladdo -r average</code>) is wrong
for these data: on raw int8 values it averages a nonlinear code, and on decoded vectors the mean of unit
vectors is shorter than one, which biases later dot products. AlphaEarth's own rule is to average the
decoded vectors and renormalize to unit length; this contributor does that for each footprint (partial
footprints at odd edges, scale 1 to 16 per axis) from either <code>vectors</code> or the packed <code>quantized</code> input.
<code>output.meanLength</code> and <code>validCount</code> say how coherent and how complete each footprint was.</p>
<p>Compute each overview from the original vectors, or request <code>output.vectorSums</code> and
<code>output.validCount</code> and pass that pair to the next level as
<code>aggregation: {vectorSums, validCount}</code>.</p>
<p>Give exactly one input mode: <code>vectors</code>, <code>quantized</code>, or <code>aggregation</code>. Aggregation sums contain
<code>sourceWidth * sourceHeight * dimensions</code> float32 components; counts contain one uint32 per child
pixel. Original-pixel counts must total at most 2^32 - 1 in each output footprint. Every level
retains the 1–16 scale limit per axis and 1–128 dimensions; sums/counts allow arbitrarily many
levels within the count and storage limits. Chaining preserves original-pixel weights up to
float32 summation rounding. Feeding normalized overview vectors into <code>vectors</code> gives each child
equal weight and loses both support size and concentration: <code>[east, east, north]</code> becomes
<code>(east + north) / sqrt(2)</code> after two scale-two reductions, instead of <code>(2 east + north) / sqrt(5)</code>.</p>
<p>An empty footprint has sums zero, count zero, mean length NaN and vector validity 0. An exactly
cancelling footprint has sums zero, a positive count, mean length zero and vector validity 0.
Its normalized vector is NaN, but its sums/counts remain usable for the next level. Do not use
the child's vector validity as the aggregation mask: that would discard cancellation support.
An explicit aggregation mask excludes whole child footprints.
Normalization scales by the largest absolute sum component before computing the squared norm.
For sums <code>[1, 0]</code> and <code>[-1, 2^-80]</code> with one supporting pixel each, the result retains count 2,
sum <code>[0, 2^-80]</code>, valid north direction <code>[0, 1]</code> and mean length <code>2^-81</code>; squaring that mean
directly in float32 would incorrectly classify it as cancellation. Sizes and nested aggregation/output
port maps are captured at construction, while GPU views retain their per-frame contents.</p>
<p>Writing an overview back as int8 needs the inverse of the decoder,
<code>q = sign(v) round(127.5 sqrt|v|)</code>, provided by <code>GPURasterEmbeddingQuantize</code> (nearest-even rounding with saturation).</p>
<h2 id="gpurasterembeddinganomaly"><code>GPURasterEmbeddingAnomaly</code></h2>
<p>Use <code>graph.add(new GPURasterEmbeddingAnomaly(props))</code> with decoded float32 embeddings in
<code>vectors[pixel * dimensions + band]</code> order and an optional uint32 <code>mask</code>. Pass packed views or
whole-pixel chunks with matching boundaries across the inputs and per-pixel outputs. Empty
chunks belong to the same graph and issue no GPU work. Preserve the source raster affine
and pixel order for every result.</p>
<table>
<thead>
<tr>
<th>Model</th>
<th>Required shared inputs</th>
<th>Required outputs</th>
<th>Optional per-pixel output</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>method: 'mahalanobis'</code></td>
<td><code>mean</code>, <code>covariance</code></td>
<td><code>distance</code>, <code>validity</code>, <code>status.validity</code>, <code>status.notPositiveDefinite</code></td>
<td><code>pValue</code></td>
</tr>
<tr>
<td><code>method: 'nearest-label'</code></td>
<td><code>labelVectors</code>, <code>labelCount</code></td>
<td><code>distance</code>, <code>validity</code>, <code>nearestLabelIndex</code></td>
<td></td>
</tr>
</tbody>
</table>
<p>For Mahalanobis, place <code>GPURasterEmbeddingCovariance</code> earlier in the same graph and pass
its <code>output.mean</code> and <code>output.covariance</code> views directly, or supply a finite packed mean
and an exactly symmetric, finite row-major covariance. The contributor factors
<code>covariance + ridgeLambda * I</code> once per submission and reports the unsquared distance
after the triangular solve and diagonal weighting. It accepts 1–128 dimensions and
uses <code>dimensions * (2 * dimensions + 1)</code> floats of factor scratch. Pack a nonnegative
<code>ridgeLambda</code> into a caller-owned float32 <code>GPUParameterBuffer</code> for <code>model.parameters</code>
to update the ridge between submissions. Omit that view to use a zero ridge.</p>
<p>The two model status views each hold one uint32. <code>status.validity</code> is one when the
model yields a usable factor. <code>status.notPositiveDefinite</code> is one on a detected
nonpositive principal minor or Schur pivot. Nonfinite model data, an asymmetric
covariance or a malformed ridge value leaves both flags zero. The optional <code>pValue</code>
is the chi-square upper tail of squared distance with <code>dimensions</code> degrees of freedom.
Its calibration assumes a Gaussian population with known mean and covariance.
Estimating those parameters from a sample or applying a ridge changes the null
distribution.</p>
<p>Nearest-label accepts 1–1,024 dimensions and 1–256 packed label rows. It reports
unsquared Euclidean distance by default. With <code>metric: 'cosine'</code> it reports cosine
distance in [0, 2]. Two zero vectors have cosine distance zero, and one zero vector
has distance one. The published top-one search seeds a bounded refinement that
compares scores before final rounding. Equal refined scores choose the lowest row
index in <code>labelVectors</code>. Nonfinite label vectors are ineligible.</p>
<p>Each score view holds one value per pixel. Masked pixels, nonfinite embeddings
and unusable scores yield NaN distance and zero per-pixel validity. A missing
nearest label has index <code>0xffffffff</code>, and invalid Mahalanobis pixels have NaN
<code>pValue</code> when requested. Model views and whole-pixel chunks must fit device storage
bindings. Keep read-only and writable bindings in separate physical buffers when
used in the same dispatch.</p>
<p>Very ill-conditioned models can be sensitive to rounding. The forward solve and
cosine directions use float32 significands, and subnormal values may flush to
zero. GPU view contents can change on each submission. Reconstruct the contributor
to change the method, metric, dimensions, label count, binding layout or enabled outputs.</p>
<p>{/* lens:GPURasterEmbeddingAnomaly */}</p>
<p>{/* parameters: GPURasterEmbeddingAnomaly generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterembeddinganomaly-parameters"><code>GPURasterEmbeddingAnomaly</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingAnomaly</code>.</p>
<ul>
<li>Packer: <code>getGPURasterEmbeddingAnomalyParameterValues(settings?)</code>, writes <code>GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterEmbeddingAnomalyParameterValues</code>:</p>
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
<td><code>ridgeLambda</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative diagonal addition to the covariance, in covariance units. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};