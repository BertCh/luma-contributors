var e={slug:`api/gpu-raster/image-feature-match`,title:`Sparse image feature matching`,html:`<h1 id="sparse-image-feature-matching">Sparse image feature matching</h1>
<h2 id="gpuimagefeaturematch"><code>GPUImageFeatureMatch</code></h2>
<p>Use <code>GPUImageFeatureMatch</code> from <code>@luma-contributors/analysis/raster-analysis</code> to find
sparse correspondences between two images with XFeat. Supply caller-owned model weights,
image and parameter views, and output views. Add the producer with
<code>graph.add(new GPUImageFeatureMatch(props))</code>.</p>
<h3 id="images-and-parameters">Images and parameters</h3>
<p><code>first</code> and <code>second</code> each take a <code>grid</code> and either one grayscale or three planar RGB packed
<code>float32</code> buffer bands calibrated to [0, 1]. The grids may have different sizes. A masked,
non-finite or out-of-range pixel increments the optional <code>status.invalidCount</code> once,
suppresses that image's detections and clears match completeness. An optional band mask
is packed <code>uint32</code>. Keep band scale and offset at their identity values and represent
no-data through the mask.</p>
<p>The backbone resizes each axis to the largest multiple of 32 that fits it, using half-pixel
bilinear sampling. A detected coordinate <code>p</code> maps back along its axis as
<code>(p + 0.5) * originalSize / resizedSize - 0.5</code>. Output coordinates are zero-based
pixel centers in column, row order from the upper left. To apply a raster affine that uses
pixel corners, add 0.5 to each coordinate first.</p>
<p>Use <code>getGPUImageFeatureMatchParameterValues</code> to write the settings into a caller-owned
<code>GPUParameterBuffer</code>. Update the parameter words, images and weight contents between
submissions. Grid dimensions, channel widths, weight layout and output capacities are fixed
when the graph is built.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Default</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>detectionThreshold</code></td>
<td>0.05</td>
<td>A local maximum must exceed this probability to qualify.</td>
</tr>
<tr>
<td><code>cosineThreshold</code></td>
<td>0.82</td>
<td>Inclusive minimum cosine similarity for a mutual match.</td>
</tr>
<tr>
<td><code>inlierRadius</code></td>
<td>2</td>
<td>Inclusive affine inlier distance in second-image pixels.</td>
</tr>
<tr>
<td><code>seed</code></td>
<td>0</td>
<td>Unsigned 32-bit Philox seed for affine hypothesis sampling.</td>
</tr>
</tbody>
</table>
<h3 id="features-and-matches">Features and matches</h3>
<p>The detector uses a 65-way softmax over each 8 × 8 cell including its dustbin, then 5 × 5
non-maximum suppression. It retains equal local maxima and ranks them by peak probability
times bilinearly sampled reliability, with row-major tie order. Coordinates at the image
border are eligible. Descriptors use bilinear sampling and are normalized both on the
dense grid and after sparse sampling.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Allocation and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>first</code>, <code>second</code></td>
<td>Each uses <code>2 * keypointCount</code> coordinate words, <code>keypointCount</code> scores, <code>64 * keypointCount</code> descriptor words and <code>keypointCount</code> validity flags. An unusable descriptor has zero validity and is excluded from both directions of the search.</td>
</tr>
<tr>
<td>Image <code>status</code></td>
<td><code>count</code> is the retained feature count. <code>requiredCount</code> counts all positive-scoring detections before truncation and <code>overflow</code> flags truncation. Only the first <code>count</code> coordinate, score and descriptor rows are defined.</td>
</tr>
<tr>
<td><code>matches</code></td>
<td>Packed <code>uint32</code> left and right feature-row indices and <code>float32</code> cosine scores, sorted by increasing left row. The three views must have equal capacity.</td>
</tr>
<tr>
<td>Match <code>status</code></td>
<td><code>count</code> is the number written. <code>requiredCount</code> counts all qualifying mutual pairs among retained features. <code>overflow</code> flags match truncation. <code>complete</code> certifies that all qualifying pairs among the promised top K were written and both images and the detection and cosine thresholds were usable.</td>
</tr>
</tbody>
</table>
<p>All status scalars are one-row <code>uint32</code> views. For each image, <code>status.requiredCount</code> must use
a different buffer from <code>status.count</code> and <code>status.overflow</code>. When supplied,
<code>matches.status.complete</code> must use a different buffer from <code>matches.status.overflow</code> and either
image’s <code>status.invalidCount</code>. These requirements apply even to disjoint byte ranges. Image feature overflow alone leaves match
completeness intact. The mutual search is exact over the retained valid descriptors.</p>
<h3 id="optional-affine-fit">Optional affine fit</h3>
<p>Provide <code>maximumIterations</code> and <code>output.affine</code> together. Each hypothesis samples three distinct
match rows and scores all mutual pairs, including rows beyond the match output capacity.
Ties select the earliest hypothesis. The fit publishes six row-major coefficients mapping
first-image pixel centers to second-image pixel centers. It supports translation, rotation,
scale and shear through the sampled affine model without inlier refitting.</p>
<p>When at least three matches and usable parameters are available, <code>iterationCount</code> equals
the fixed budget, <code>iterationLimitReached</code> is one and <code>converged</code> is zero. A winning fit
with at least three inliers has <code>validity</code> and <code>approximation</code> set to one. If no such fit
is found, the coefficients are NaN and <code>inlierCount</code> is zero.</p>
<p>{/* lens:GPUImageFeatureMatch */}</p>
<p>{/* parameters: GPUImageFeatureMatch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimagefeaturematch-parameters"><code>GPUImageFeatureMatch</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageFeatureMatch</code>.</p>
<ul>
<li>Packer: <code>getGPUImageFeatureMatchParameterValues(options?, id?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageFeatureMatchParameterValues</code>:</p>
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
<td><code>detectionThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum softmax probability before 5 × 5 NMS. Default 0.05.</td>
</tr>
<tr>
<td><code>cosineThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive mutual-neighbour cosine threshold. Default 0.82.</td>
</tr>
<tr>
<td><code>inlierRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive affine inlier radius in second-image pixels. Default 2.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit affine hypothesis seed. Default 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuimagefeaturematchoperation"><code>GPUImageFeatureMatchOperation</code></h2>
<p>For logical graph values, add <code>GPUImageFeatureMatchOperation</code> to a <code>GPUGraph</code>. Use named
values for both images, masks, weight shards, the parameter record and outputs. The
destination match views use the explicit <code>matchCapacity</code>. Each resolved port is a single
packed chunk, and both forms build the same GPU passes. Naming <code>output.affine</code> requires
the same <code>maximumIterations</code> budget.</p>
<h2 id="weights-and-limits">Weights and limits</h2>
<p><code>getXFeatWeightLayout()</code> describes the sparse XFeat checkpoint from CVPR 2024 with 659,282
<code>float32</code> values in nine default shards. Each convolution packs an OIHW kernel followed by
one bias per output channel. Prepare weights offline by folding batch normalization into
the convolution kernel and bias. Other layouts can move whole convolution records
between shards. The catalog scene generates illustrative weights. Supply real weights for
real output.</p>
<p>Each image axis supports 32–512 pixels, <code>keypointCount</code> supports 1–4096 per image (default
4096), and match capacity ranges from 1 to <code>keypointCount</code>. The optional affine budget
accepts <code>maximumIterations</code> from 1 to 256, with one hypothesis per iteration. Shards and generated activations must fit device allocation and
storage binding limits. The producer exposes a conservative
<code>estimatedPeakActivationByteLength</code> for planning.</p>
<p><a href="https://openaccess.thecvf.com/content/CVPR2024/html/Potje_XFeat_Accelerated_Features_for_Lightweight_Image_Matching_CVPR_2024_paper.html">Potje et al., XFeat, CVPR 2024</a></p>
<h2 id="image-registration-on-webgpu">Image registration on WebGPU</h2>
<p>From <code>examples/deck/spatial-analysis-showcase</code>, run <code>yarn start --config image-registration/vite.config.ts</code>, open the Vite URL in a WebGPU-capable browser, and select <strong>Run registration</strong>. The demo generates two 96 × 96 grayscale images and synthetic feature descriptors locally. The reference image uses the known transform <code>column′ = column + row / 4 + 5</code> and <code>row′ = row − column / 8 + 7</code>. Four held-out control pairs compare expected and recovered reference positions in pixels. The overlays and tables show mutual matches, geometric outliers, and excluded features. <a href="https://github.com/visgl/luma-contributors/tree/master/examples/deck/spatial-analysis-showcase/image-registration">Standalone example source</a></p>
<p>For programmatic use in the checkout, call <code>runImageRegistration(device, props)</code> from the example's <code>image-registration/index.ts</code>. The caller owns the device. The runner allocates the graph and buffers for one submission and returns the readbacks. Pass two row-major grayscale <code>Float32Array</code> images with values in <code>[0, 1]</code> and dimensions of 32–512 pixels per axis. Choose an input route with <code>input.kind</code>.</p>
<ul>
<li><code>features</code> takes 1–4096 rows per image, with packed zero-based <code>(column, row)</code> pixel centers, 64 <code>float32</code> descriptor components per row, and <code>uint32</code> validity flags. The GPU excludes rows with zero validity, non-finite coordinates or coordinates outside the pixel-center extent, or any non-finite descriptor component. Each descriptor needs at least one component with magnitude <code>2^-126</code> or greater before cosine search.</li>
<li><code>weights</code> takes caller-supplied XFeat <code>Float32Array</code> shards and their layout, with optional channel settings and <code>keypointCount</code> of 1–4096 per image (default 128). Shards and activations must fit device allocation and storage-buffer binding limits. The standalone page uses the synthetic feature route and loads no model weights.</li>
</ul>
<p>Both routes use reciprocal top-one cosine matching with an inclusive score threshold and return compact feature-row pairs and cosine scores. At a threshold of one, identical descriptors can publish a score of one even when the computed cosine rounds below one. The affine stage evaluates 1–256 seeded three-point hypotheses (default 64) using distance in second-image pixels. A valid fit requires a nondegenerate hypothesis and at least three inliers. The six row-major coefficients come from the winning sampled hypothesis without least-squares refitting. Mapping the result to geographic coordinates requires a known conversion from the reference image's pixel frame.</p>
<p>Use <code>getRegistrationResiduals(result, controlPoints)</code> to compare expected and recovered positions. All supplied control rows stay visible when the fit is invalid, with residuals unavailable. Features missing from an incomplete pair list are labeled <strong>Match unavailable</strong> when their validity flag is set. <strong>Host inlier</strong> and <strong>Host outlier</strong> use double-precision residuals and the packed <code>float32</code> radius. They can differ from the GPU consensus at a rounding boundary, including at radius zero.</p>
<p>The <strong>Graph status</strong> panel preserves direct operator values. <code>matches.status.complete</code> reports whether the pairs cover the eligible features for that matching stage. With caller weights, per-image <code>invalidCount</code> counts invalid source pixels. Use affine <code>validity</code> to determine whether the coefficients are usable. A valid sampled fit can report <code>iterationLimitReached = 1</code> and <code>converged = 0</code>. The page displays the direct GPU <code>inlierCount</code> separately from the host classifications.</p>
<h2 id="gpuimagefeaturematchlightglue"><code>GPUImageFeatureMatchLightGlue</code></h2>
<p>Use <code>GPUImageFeatureMatchLightGlue</code> from <code>@luma-contributors/analysis/raster-analysis</code>
to extract ALIKED-n16 keypoints and match them with adaptive LightGlue. Add the producer
with <code>graph.add(new GPUImageFeatureMatchLightGlue(props))</code>. Use a separate operation
to fit a geometric transform to the resulting pairs.</p>
<h3 id="lightglue-inputs-and-weights">LightGlue inputs and weights</h3>
<p>Supply two grids, each with one grayscale or three planar RGB packed <code>float32</code> buffer
bands calibrated to [0, 1]. Keep band scale and offset at their identity values and
use optional packed <code>uint32</code> validity flags for missing data. Any masked, non-finite
or out-of-range pixel suppresses detections for its image. Optional
<code>first.status.invalidCount</code> and <code>second.status.invalidCount</code> count those pixels.
Each grid axis needs at least five pixels. ALIKED uses symmetric replicate padding
internally and crops before detection. The output coordinates are zero-based pixel
centers in native column, row order from the upper left.</p>
<p>Load the folded ALIKED-n16 and Q/K/V-grouped LightGlue-ALIKED Rigi checkpoints with
<code>readGPUImageFeatureMatchLightGlueSafetensors(alikedBytes, lightGlueBytes, maximumIterations)</code>.
The reader accepts FP16 and FP32 sources and checks that tensor byte ranges cover
the payload without overlap. Upload the returned <code>aliked</code>, <code>projection</code>, each
of the <code>layers</code>, and <code>assignment</code> as packed <code>float32</code> views. The layers and assignment
bank must cover exactly the specified layer budget. Callers provide both checkpoints.</p>
<p>Use <code>getGPUImageFeatureMatchLightGlueParameterValues</code> to pack the four replay settings
in a GPU parameter buffer. Each must be finite and in [0, 1]. The detection and match
tests use strict greater-than. If no eligible local maximum exceeds the detection
threshold, the detector falls back to the mean score. Set either adaptation confidence
to one to disable that adaptation.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Default</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>detectionThreshold</code></td>
<td>0.01</td>
<td>Detector score cutoff before the mean-score fallback.</td>
</tr>
<tr>
<td><code>matchThreshold</code></td>
<td>0.1</td>
<td>Minimum confidence that a mutual assignment must exceed.</td>
</tr>
<tr>
<td><code>depthConfidence</code></td>
<td>0.95</td>
<td>Fraction of the original token population that must be confident to stop early.</td>
</tr>
<tr>
<td><code>widthConfidence</code></td>
<td>0.99</td>
<td>Controls pruning of confidently unmatchable tokens.</td>
</tr>
</tbody>
</table>
<p>An invalid parameter record clears feature counts and validity, match counts,
iteration status and completeness. The images still report their invalid-pixel
counts. View topology, image dimensions, <code>keypointCount</code> (default 1024) and
<code>maximumIterations</code> (1–9, default 9) are fixed at construction. Allocations must
fit device buffer, storage-binding and dispatch limits.</p>
<h3 id="lightglue-outputs-and-status">LightGlue outputs and status</h3>
<table>
<thead>
<tr>
<th>Output</th>
<th>Allocation and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>first</code>, <code>second</code></td>
<td>Each uses <code>2 * keypointCount</code> coordinate words, <code>keypointCount</code> scores, <code>128 * keypointCount</code> descriptor words and <code>keypointCount</code> validity flags. An unusable descriptor has zero validity and is excluded from matching.</td>
</tr>
<tr>
<td>Feature status</td>
<td>One <code>uint32</code> word per field. <code>count</code> is the retained prefix, <code>requiredCount</code> counts detections before truncation, and <code>overflow</code> flags dropped detections.</td>
</tr>
<tr>
<td><code>matches</code></td>
<td>Packed <code>uint32</code> left and right feature-row indices and <code>float32</code> confidence, ordered by original left row. Use the same capacity for all three views, from one to <code>keypointCount</code>.</td>
</tr>
<tr>
<td>Match status</td>
<td>One <code>uint32</code> word per field. <code>count</code> is the written prefix, <code>requiredCount</code> counts qualifying mutual pairs before truncation, and <code>overflow</code> flags dropped pairs.</td>
</tr>
</tbody>
</table>
<p>The transformer applies Fourier rotary embeddings to self-attention queries and
keys and computes cross attention in both directions. It tests depth against the
original token population at float32 precision. Width pruning keeps the original
row order, and the assignment head from the last executed layer publishes original
row indices.</p>
<p><code>matches.status.iterationCount</code> counts completed transformer layers. <code>converged</code>
covers a confidence stop, an empty side or completion of trained layer nine. A shorter
budget publishes the current assignment and sets <code>iterationLimitReached</code> when
exhausted. Optional <code>complete</code> certifies a converged retained-feature assignment
when both images are valid and all qualifying pairs fit. Feature truncation remains
visible on each feature list.</p>
<p>{/* lens:GPUImageFeatureMatchLightGlue */}</p>
<p>{/* parameters: GPUImageFeatureMatchLightGlue generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimagefeaturematchlightglue-parameters"><code>GPUImageFeatureMatchLightGlue</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageFeatureMatchLightGlue</code>.</p>
<ul>
<li>Packer: <code>getGPUImageFeatureMatchLightGlueParameterValues(parameters?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageFeatureMatchLightGlueParameterValues</code>:</p>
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
<td><code>detectionThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>matchThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>depthConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>widthConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuimagefeaturematchlightglueoperation"><code>GPUImageFeatureMatchLightGlueOperation</code></h2>
<p>Add the operation to a <code>GPUGraph</code> to bind both images, masks, weight views, the
parameter record and outputs by value name. Set <code>matchCapacity</code> to declare the
three match columns. The named graph form builds the same GPU passes as the producer.</p>
<p><a href="https://arxiv.org/abs/2304.03608">Zhao et al., ALIKED (2023)</a> ·
<a href="https://arxiv.org/abs/2306.13643">Lindenberger et al., LightGlue (2023)</a></p>
<h2 id="gpukeyframeselection"><code>GPUKeyframeSelection</code></h2>
<p>Use <code>GPUKeyframeSelection</code> from <code>@luma-contributors/analysis/raster-analysis</code> to select
keyframes from supplied poses and tracked observations. Add it with
<code>graph.add(new GPUKeyframeSelection(props))</code>. Supply packed scalar storage views from one
graph. Input and output backing buffers must be disjoint, and writable binding ranges
must be disjoint.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format and shape</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>poses</code></td>
<td><code>float32[frameCount × 12]</code>, row-major rigid <code>[R | t]</code> transforms in OpenCV camera axes (right, down, forward).</td>
</tr>
<tr>
<td><code>extrinsicDirection</code></td>
<td>Defaults to <code>world-to-camera</code>. Set <code>camera-to-world</code> for inverse pose records.</td>
</tr>
<tr>
<td><code>positions</code></td>
<td><code>float32[trackCount × frameCount × 2]</code> with undistorted, integer-centered pixel coordinates in track-major <code>(x, y)</code> order.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td><code>uint32[trackCount × frameCount]</code> in the same order. A nonzero value marks a usable visible observation.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>float32[7]</code> packed by <code>getGPUKeyframeSelectionParameterValues</code>. Supply focal lengths, principal point, overlap, parallax in radians and track survival.</td>
</tr>
<tr>
<td><code>output.ids</code></td>
<td><code>uint32[capacity]</code> with zero-based source frame rows in chronological order.</td>
</tr>
<tr>
<td><code>output.poses</code></td>
<td><code>float32[capacity × 12]</code> with the original pose words copied bit for bit in the same order as <code>output.ids</code>. Pose direction matches the input.</td>
</tr>
<tr>
<td><code>matches.frameRows</code> and <code>output.matches.validity</code></td>
<td>Optional matching-length <code>uint32</code> views supplied together. Each live source match row names its owning frame. The output flag is one when that frame was published. Out-of-range associations, unpublished keyframes and rows beyond the optional live count receive zero.</td>
</tr>
<tr>
<td><code>observationStatus.complete</code> and <code>matches.status</code></td>
<td>Optional one-row <code>uint32</code> views for the observation completeness certificate and the match table's <code>count</code>, <code>overflow</code> and <code>complete</code>.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>A caller-owned one-row <code>uint32</code> view for each status field.</td>
</tr>
</tbody>
</table>
<h3 id="inputs-and-limits">Inputs and limits</h3>
<p>Supply 1–64 frames and 1–256 stable track rows. An optional match table can have 1–262,144 slots.
The frame budget <code>maximumIterations</code> ranges from zero through <code>frameCount</code> and defaults to the
full clip. Output capacity ranges from 1 through <code>frameCount</code>. A positive budget requires seven
storage bindings, 256-lane reductions and sufficient workgroup storage. The contributor checks
device limits before declaring scratch resources. The optional <code>spatialContext</code> describes planar
pixels with metric <code>none</code> and no datum or frame.</p>
<p>Pose components must be finite. Squared rotation-row lengths must be within 0.001 of one,
pairwise row dot products within 0.001 of zero and the determinant within 0.001 of one.
A frame with an unusable pose or no usable observations is skipped and counted in <code>invalidCount</code>.
Per-component pixel and principal-point magnitudes are bounded by
<code>MAXIMUM_KEYFRAME_PIXEL_COORDINATE</code> (1e9 pixels). Focal lengths range from the float32 encoding
of 1e-6 through 1e9 pixels. Each submission uses one fixed calibration with the same pixel origin
for observations and principal point. Nonfinite and out-of-range observations are excluded before
calibration. Overlap and survival thresholds range from 0 through 1. The parallax threshold
ranges from 0 through the float32 encoding of π radians.</p>
<p>Preserve the stable query rows from <a href="/luma-contributors/docs/api/gpu-raster/video-point-tracking#gpuvideopointtracking">video point tracking</a>.
Its positions have the required layout. Combine tracking validity with your visibility rule to
construct the observation mask. Image feature matching produces per-image keypoint rows. Associate
those rows to stable caller-defined tracks before constructing the observation grid. To filter an
existing match table, supply one owning frame row per match and forward any upstream count,
overflow and completeness views. Use the output flag at the original row to read its pair IDs and
score in source order.</p>
<h3 id="selection-and-status">Selection and status</h3>
<p>The first usable frame seeds the sequence. Each subsequent usable frame is compared with the
most recent selected frame. Overlap divides the shared track count by the union count. Survival
divides the shared count by the reference track count. A track visible at both ends contributes
even when it was missing in an intervening frame. The GPU compares these ratios exactly to the
encoded float32 thresholds and selects when either ratio is strictly below its threshold.</p>
<p>A frame also qualifies when the mean angular parallax is positive and meets or exceeds its
threshold. The GPU transforms calibrated unit bearings into world space with the supplied rotations.
Coincident camera centers and an empty shared set both give zero parallax. Angles are rounded
to increments of 2⁻²⁰ radians before summation. Float32 normalization and quantization can
affect decisions near the threshold. <code>approximation</code> flags that angular evidence was evaluated
for a translated comparison with shared observations.</p>
<p><code>iterationCount</code> counts the processed prefix, including skipped frames. <code>iterationLimitReached</code>
indicates that the budget ended before the clip did. <code>requiredCount</code> includes all selected
frames in that prefix. <code>count</code> is clamped to capacity and <code>overflow</code> flags dropped selections.
Only the published ID and pose prefixes are written. An invalid directly written parameter
record suppresses the selection rounds and publishes zero status fields and match flags.</p>
<p><code>complete</code> requires valid parameters, the entire clip, usable frames, sufficient output capacity,
and an explicit <code>observationStatus.complete</code> equal to one. A supplied match table also requires
<code>matches.status.complete</code> equal to one. Match overflow or a reported count beyond the match view
clears completeness. Partial results remain available through counts and flags. Adding or
removing status input views requires recompilation. The selector performs no CPU readback.
The test fixtures include a float64 reference with a pause, rotation in place, translation
and track loss.</p>
<p>{/* lens:GPUKeyframeSelection */}</p>
<p>{/* parameters: GPUKeyframeSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpukeyframeselection-parameters"><code>GPUKeyframeSelection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUKeyframeSelection</code>.</p>
<ul>
<li>Packer: <code>getGPUKeyframeSelectionParameterValues(options, id?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKeyframeSelectionParameterValues</code>:</p>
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
<td><code>focalLengthX</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>focalLengthY</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>principalPointX</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>principalPointY</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>minimumOverlap</code></td>
<td><code>number</code></td>
<td>Select for overlap loss when shared / union is strictly below this threshold.</td>
</tr>
<tr>
<td><code>minimumParallax</code></td>
<td><code>number</code></td>
<td>Select for motion at or above this angle in radians, with positive parallax.</td>
</tr>
<tr>
<td><code>minimumTrackSurvival</code></td>
<td><code>number</code></td>
<td>Select for track loss when shared / reference is strictly below this threshold.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};