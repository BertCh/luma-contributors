var e={slug:`api/gpu-raster/multiview-depth`,title:`Multiview depth`,html:`<h1 id="multiview-depth">Multiview depth</h1>
<h2 id="gpuimagemultiviewdepth"><code>GPUImageMultiviewDepth</code></h2>
<p><code>GPUImageMultiviewDepth</code> uses Depth Anything 3 Small to estimate relative camera-space
depth, confidence and camera matrices jointly for RGB views of one scene. Inference
can use RGB alone or condition on known cameras. Import it from
<code>@luma-contributors/analysis/raster-analysis</code>. Depth and camera translations share
the model's relative scale. Metric use requires scene calibration.</p>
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
<td>Common processed <code>width</code> and <code>height</code>. Each axis is 14–518 pixels, in multiples of 14.</td>
</tr>
<tr>
<td><code>viewCount</code></td>
<td>One to eight views in input order.</td>
</tr>
<tr>
<td><code>image</code></td>
<td>Red, green and blue buffer bands in order. Each packs <code>[viewCount, height, width]</code> as row-major <code>float32</code> in [0, 1], with identity scale and offset. Use an optional <code>uint32</code> validity plane per band, with zero for missing.</td>
</tr>
<tr>
<td><code>weights.buffers</code></td>
<td>Packed <code>float32</code> graph views in the order returned by <code>getMultiviewDepthWeightLayout</code>.</td>
</tr>
<tr>
<td><code>weights.maximumShardBytes</code></td>
<td>Packing limit used for the supplied shards. Defaults to 8 MiB.</td>
</tr>
<tr>
<td><code>cameraConditioning</code></td>
<td>Optional camera matrices, transform direction and per-view mask on the processed grid. See <a href="#camera-conditioning">Camera conditioning</a>.</td>
</tr>
<tr>
<td><code>cameraPoseParameters</code></td>
<td>Optional packed <code>float32</code> storage view with nine words per enabled camera for replay. Requires at least one enabled camera.</td>
</tr>
<tr>
<td><code>referenceViewStrategy</code></td>
<td><code>'saddle-balanced'</code> by default. <code>'first'</code> always uses view zero.</td>
</tr>
<tr>
<td><code>output.depth</code></td>
<td>Positive relative camera-space Z, one <code>float32</code> per input pixel.</td>
</tr>
<tr>
<td><code>output.confidence</code></td>
<td>Model confidence <code>1 + exp(logit)</code>, one <code>float32</code> per input pixel.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Optional <code>uint32</code> per input pixel. One for every pixel of a complete scene.</td>
</tr>
<tr>
<td><code>output.extrinsics</code></td>
<td>Row-major <code>float32 [viewCount, 3, 4]</code> matrices mapping world to OpenCV camera coordinates.</td>
</tr>
<tr>
<td><code>output.intrinsics</code></td>
<td>Row-major <code>float32 [viewCount, 3, 3]</code> matrices with focal lengths in pixels and the learned decoder’s half-integer-center principal point <code>(width / 2, height / 2)</code>. Subtract 0.5 from each principal coordinate before reusing this predicted calibration with integer-centered rasters.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One <code>uint32</code>. One means usable depth and camera predictions for every supplied view.</td>
</tr>
</tbody>
</table>
<p>Prepare the common image grid before inference. The contributor applies ImageNet normalization
and preserves input view and row order in its pixel outputs. The ViT-S/14 encoder alternates
per-view and cross-view attention from zero-based block 4. The depth decoder combines features
from blocks 5, 7, 9 and 11. With at least three views,
<code>'saddle-balanced'</code> scores the class tokens entering zero-based block 3 and injects the
learned reference token at block 4. It uses view zero with one or two views.
<code>'first'</code> bypasses scoring.</p>
<p>Invalid RGB, unusable reference metrics or a nonfinite neural stage or unusable prediction
clear completeness and write NaN to all float outputs and zero to the optional validity
plane. Reference scoring requires finite metrics, nonzero directions and nonzero float32
norm and cosine divisors. The camera matrix destinations may share an allocation at disjoint
logical ranges. The depth, confidence, validity and completeness destinations require
disjoint aligned binding ranges.</p>
<p>Add the contributor with <code>graph.add(new GPUImageMultiviewDepth(props))</code>. Dimensions,
reference strategy, camera mask, shard layout and view topology are fixed at construction.
The caller can refresh RGB, validity, weights and any supplied <code>cameraPoseParameters</code>
contents before each submission. The contributor publishes status without readback.</p>
<p>{/* lens:GPUImageMultiviewDepth */}</p>
<h2 id="gpuimagemultiviewdepthoperation"><code>GPUImageMultiviewDepthOperation</code></h2>
<p>Use the operation in a <code>GPUGraph</code> when inputs and outputs are named graph values.
Supply each RGB band as <code>{values: name, validity?: name}</code>, shard names in
<code>weights.buffers</code> and names for each destination, including the one-row
<code>output.status.complete</code>. The operation declares exact output formats and lengths
and lowers to the same contributor with one packed view per port.</p>
<h2 id="camera-conditioning">Camera conditioning</h2>
<p>Pass <code>cameraConditioning</code> to either <code>GPUImageMultiviewDepth</code> or
<code>GPUImageMultiviewDepthOperation</code>. Use <code>getMultiviewDepthWeightLayout(maximumShardBytes, true)</code>
and <code>packMultiviewDepthSafetensors(bytes, maximumShardBytes, true)</code> to include the camera
encoder shards after the image-only shards. The third packer argument and second layout
argument, <code>includeCameraEncoder</code>, default to <code>false</code> for inference without camera metadata.
Supply the encoder shards whenever <code>cameraConditioning</code> is present, including an all-zero mask.</p>
<table>
<thead>
<tr>
<th>Camera option</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>intrinsics</code></td>
<td>Flattened row-major <code>[viewCount, 3, 3]</code> zero-skew pinhole matrices in integer-centered pixels on the processed grid. Enabled matrices have positive focal lengths and homogeneous row <code>[0, 0, 1]</code>. Principal points may differ from the image center. The encoder derives vertical and horizontal fields of view from the focal lengths.</td>
</tr>
<tr>
<td><code>extrinsics</code></td>
<td>Flattened row-major <code>[viewCount, 3, 4]</code> rigid OpenCV transforms. For enabled views, squared row lengths, row dot products and determinant must be within <code>0.0001</code> of their expected values.</td>
</tr>
<tr>
<td><code>extrinsicDirection</code></td>
<td><code>'world-to-camera'</code> or <code>'camera-to-world'</code>, with one direction for all enabled views. Defaults to <code>world-to-camera</code>.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional uint32 entry per view. Omission enables every camera. A nonzero entry enables its matrices. Zero skips the matrix value checks for that view and retains the RGB view in depth and camera inference.</td>
</tr>
</tbody>
</table>
<p>Supply matrices as number arrays or <code>Float32Array</code>, and the mask as a number array or
<code>Uint32Array</code>. Construction snapshots the arrays and checks their full lengths. Enabled
matrix values and camera centers must be finite in float32. Supply poses in the frame
and scale in which the model should condition, and prepare all views on the same processed
grid. The limits are one to eight views and 14–518 pixels per axis in multiples of 14,
subject to device limits and the graph command budget.</p>
<p>To update poses or focal lengths on a compiled graph, initialize a caller-owned packed
<code>float32</code> storage view with <code>packMultiviewDepthCameraPoses(cameraConditioning, grid, viewCount)</code>.
Pass it as <code>cameraPoseParameters</code>. In the named operation, supply the view's graph value
name and pass <code>cameraConditioning</code> as CPU metadata. Each enabled view contributes nine
words in input order, with camera center XYZ, quaternion XYZW with nonnegative scalar
part, then vertical and horizontal fields of view in radians. The packer validates each enabled
camera and uses DA3's float32 square-root and first-maximum order for the quaternion.
For replay, keep the grid and enabled views fixed and write newly packed rows before
submission. With a pose view, every submission reads it. Otherwise the graph uses the
validated construction defaults.</p>
<p>When at least one camera is enabled, the four-block, 16-head camera encoder attends over
the enabled cameras and supplies their class tokens at zero-based backbone block 4.
Reference-view scoring is bypassed. Masked views use learned tokens, with view zero assigned
the learned reference token when it is masked. With an all-zero mask, the graph follows
the image-only reference strategy. The scene completeness word covers failures in the
camera encoder, depth and camera decoding. Returned intrinsics and world-to-camera
extrinsics are learned predictions in input view order, with centered output principal
points. Depth and translations retain the model's relative scale. DA3 API preprocessing,
similarity alignment and ray-derived pose recovery are separate from this graph.</p>
<h2 id="weights-and-resource-limits">Weights and resource limits</h2>
<p>Use <code>packMultiviewDepthSafetensors(bytes, maximumShardBytes)</code> to validate and pack the
caller-supplied DA3-SMALL <code>model.safetensors</code>. It reads the required checkpoint tensor
names and shapes, accepts F32, F16 and BF16, and returns float32 shards. Additional
checkpoint tensors are allowed. Upload the shards in order as graph storage views.
<code>getMultiviewDepthWeightLayout(maximumShardBytes)</code> provides the tensor names, shapes,
shard indices and float offsets, plus the exact shard lengths.</p>
<p>The packer aligns tensors at 256-byte boundaries. Its shard ceiling is a multiple of
256 bytes and at most 1 GiB. Each tensor must fit its shard and the device's binding
limit. Shards, activations and dispatches are further bounded by the device's buffer,
storage alignment, binding and compute limits. Cross-view attention evaluates every key
in tiles and streams query stripes with summary bindings at most 32 MiB each. Its work
grows quadratically with the combined token count.</p>
<p>The upstream source and the DA3-SMALL checkpoint are Apache-2.0. The website uses
synthetic RGB and deterministic illustrative weights. Real inference requires the
checkpoint. <a href="https://github.com/ByteDance-Seed/Depth-Anything-3">Upstream source</a>
· <a href="https://huggingface.co/depth-anything/DA3-SMALL">DA3-SMALL model card</a>
· <a href="https://huggingface.co/depth-anything/DA3-SMALL/blob/main/config.json">Small configuration</a></p>
<h2 id="numerical-coverage">Numerical coverage</h2>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.node.spec.ts">Node spec</a>
covers weight packing, construction and graph lowering. The
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.spec.ts">WebGPU spec</a>
compares reduced-width illustrative tensors with a float64 reference, including
cross-view attention, both reference strategies and replay after an invalid input.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth-camera.spec.ts">camera WebGPU spec</a>
compares intermediate camera tokens and learned outputs with an independent reference using
known transforms and deterministic illustrative weights. It exercises pose replay on the same
graph, compares image-only output words with the pre-change path, and checks that the all-masked
fallback produces the same output words as the image-only path.</p>
<p>Numerical parity with the released checkpoint remains to be verified.</p>
<h2 id="gputwoviewtriangulation"><code>GPUTwoViewTriangulation</code></h2>
<p><code>GPUTwoViewTriangulation</code> takes calibrated pinhole cameras and matched, undistorted
pixels. It triangulates matches from the first pair the caller accepts and compacts
eligible points into a sparse seed. Import it from <code>@luma-contributors/analysis/raster-analysis</code>
and add it with <code>graph.add(new GPUTwoViewTriangulation(props))</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>cameraCount</code>, <code>pairCount</code></td>
<td>Zero to 65,536 rows each.</td>
</tr>
<tr>
<td><code>matchCount</code>, <code>capacity</code></td>
<td>Zero to 1,048,576 rows each. <code>capacity</code> bounds the compact seed.</td>
</tr>
<tr>
<td><code>method</code></td>
<td>Construction-time solver, <code>'midpoint'</code> (default) or <code>'dlt'</code> (normalized direct linear transformation).</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>Construction-time integer sweep budget from 0 to 12, default 12. The DLT eigensolver uses this budget.</td>
</tr>
<tr>
<td><code>intrinsics</code></td>
<td>Nine row-major <code>float32</code> words per camera, with rows <code>[fx, skew, cx]</code>, <code>[0, fy, cy]</code> and <code>[0, 0, 1]</code>. Focal lengths are in [2^-16, 2^24] pixels. Skew and principal point magnitudes are at most 2^24 pixels.</td>
</tr>
<tr>
<td><code>extrinsics</code></td>
<td>Twelve row-major <code>float32</code> words per camera in <code>[R ∣ t]</code> order. Camera coordinates are <code>R * world + t</code>, with depth increasing along camera +Z.</td>
</tr>
<tr>
<td><code>pairs</code></td>
<td>One <code>uint32x4</code> per pair in caller priority order, <code>[leftCameraRow, rightCameraRow, firstMatch, matchCount]</code>. Camera rows must be distinct and in bounds. The half-open match range must fit the supplied match rows.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>One <code>uint32</code> per pair. The first nonzero word selects the pair on each submission.</td>
</tr>
<tr>
<td><code>observations</code></td>
<td>One <code>float32x4</code> per match, <code>[leftColumn, leftRow, rightColumn, rightRow]</code>. Pixel centers are at integer coordinates. Each undistorted coordinate has magnitude at most 2^24 pixels.</td>
</tr>
<tr>
<td><code>featureIds</code></td>
<td>One <code>uint32x2</code> per match with original left and right feature IDs. <code>0xffffffff</code> marks a missing ID.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Two <code>float32</code> words from <code>getGPUTwoViewTriangulationParameterValues</code>. The minimum parallax is in [0, π/2] radians and the maximum reprojection residual is finite and nonnegative, in pixels per view. Both thresholds are inclusive.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Optional planar context with the native metric. Use a common local Cartesian frame for both cameras.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Match-aligned diagnostics, a selected camera pair and a compact seed, as detailed below.</td>
</tr>
</tbody>
</table>
<p>A valid descriptor copies its left and right source camera rows and the original
intrinsic and extrinsic words, even when calibration or thresholds are unusable.
A malformed first accepted descriptor retains its pair row and withholds the seed.
Without an accepted pair, <code>cameraPair.pairRow</code> is <code>0xffffffff</code>. An unavailable
descriptor produces two <code>0xffffffff</code> camera rows and canonical NaN camera words.
The camera destinations hold one <code>uint32</code> pair row, one <code>uint32x2</code> camera row pair,
18 <code>float32</code> intrinsic words and 24 <code>float32</code> extrinsic words, in left/right order.</p>
<p>Both methods use the inverse of the supplied world-to-camera linear transform to
obtain camera origins and bearings. Rotations must be right-handed with squared row
norms and pairwise row dot products within <code>1e-3</code> of their ideal values. Pair admission
requires usable calibration and a finite nonzero baseline. Both methods report the acute
bearing angle when available and leave the point unavailable when its sine is at most <code>1e-6</code>.</p>
<p>Midpoint takes the center of the shortest segment joining the two calibrated supporting
lines. Pair admission and triangulation use the displacement between the computed world
centers, so the pair is unusable when those centers coincide in float32.</p>
<p>DLT uses inverse intrinsics, including skew correction, and solves in a frame centered
between the cameras and scaled by their Euclidean baseline length. It subtracts the
packed translations before applying the common inverse when rotations are equal. For
differing rotations it subtracts the computed world centers. Each camera translation
component must have magnitude at most <code>2^120</code> in DLT mode. An out-of-range pair with a
valid descriptor preserves the selected camera rows and original words, yields no seed,
leaves the match diagnostics unavailable and clears <code>complete</code>.</p>
<p>DLT applies one common scale to the four calibrated projection equations and uses the
smallest eigenvector of their <code>4 × 4</code> Gram matrix. The objective measures algebraic error
in calibrated coordinates. The eigensolver uses tolerance <code>1e-7</code>. To publish a point from
a converged solve, the gap between the two smallest eigenvalues must exceed <code>1e-4</code> times
the largest eigenvalue, with the smallest eigenvalue clamped to zero for the gap calculation. The unit
homogeneous solution must also have <code>abs(W) > 1e-5</code> before division by <code>W</code> and reconstruction
in the supplied world frame. On sweep exhaustion, DLT retains the last estimate if its
homogeneous scale and reconstructed world point are usable. Such rows have zero seed validity.</p>
<p>A second pass computes signed depths and Euclidean pixel residuals from the stored
float32 XYZ for both methods. Seed eligibility requires positive depth in both cameras,
sufficient parallax, finite residuals within the limit in both images and two present feature IDs.</p>
<table>
<thead>
<tr>
<th>Diagnostic output</th>
<th>One row per input match</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>points</code></td>
<td><code>float32x4</code> world coordinates <code>[X, Y, Z, 0]</code>.</td>
</tr>
<tr>
<td><code>depths</code></td>
<td><code>float32x2</code> signed camera-space Z in left/right order.</td>
</tr>
<tr>
<td><code>parallax</code></td>
<td><code>float32</code> acute angle in radians.</td>
</tr>
<tr>
<td><code>reprojectionResiduals</code></td>
<td><code>float32x2</code> Euclidean pixel residuals in left/right order.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code> seed eligibility before compaction.</td>
</tr>
</tbody>
</table>
<p>Rows outside the selected range or with out-of-range observations have zero validity
and unavailable diagnostics. Unavailable float diagnostics use NaN, including XYZ
with the padding word kept at zero. Available diagnostics remain readable for matches
that fail the seed checks.</p>
<p>The compact seed has <code>capacity</code> rows per column. <code>seed.ids</code> (<code>uint32</code>) contains
original match rows, <code>seed.points</code> (<code>float32x4</code>) contains their XYZ and padding, and
<code>seed.sourceFeatureIds</code> (<code>uint32x2</code>) preserves the left and right feature IDs. Only
<code>[0, seed.status.count)</code> is defined. The GPU writes that prefix in increasing source
match order. The one-word <code>uint32</code> status views report <code>requiredCount</code> before capacity
clamping, <code>count</code> after clamping and <code>overflow</code> when rows were omitted. <code>complete</code> is one
when the pair and thresholds are usable, all eligible seeds fit, and no DLT solve exhausted
its budget. A usable pair may yield a complete empty seed.</p>
<p>The optional one-word <code>uint32</code> views <code>seed.status.iterationLimitReached</code> and
<code>seed.status.converged</code> are written on every submission when supplied. In DLT mode,
<code>iterationLimitReached</code> is one if any match exhausts the sweep budget, and <code>converged</code>
is one when the pair and thresholds are usable and no match exhausts the budget. This
includes usable pairs with empty match ranges. Midpoint writes zero to both optional
views. DLT tracks exhaustion in one graph-owned scratch word, so exhaustion clears
<code>complete</code> even when both optional views are omitted.</p>
<p>Counts, seed capacity and view topology are fixed at construction. Update cameras,
descriptors, masks, matches, IDs and thresholds between submissions. The largest
scratch binding is 36 MiB at the match cap. Device buffer, storage binding, alignment
and dispatch limits apply. Output ranges must be disjoint and aligned. Empty views
need a backing row for storage binding. XYZ uses the supplied cameras' translation
scale and frame. Choose a local origin to improve float32 conditioning.</p>
<p>The headless spec uses independent Float64 references for synthetic calibrated matches.
The midpoint reference uses QR. The DLT reference solves the homogeneous least-squares
system by one-sided SVD and includes nearly parallel bearings in the fixtures. The
contributor accepts supplied poses and correspondence rows. Relative-pose estimation,
depth priors, incremental or global registration, and bundle adjustment are separate stages.</p>
<p>{/* lens:GPUTwoViewTriangulation */}</p>
<p>{/* parameters: GPUTwoViewTriangulation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputwoviewtriangulation-parameters"><code>GPUTwoViewTriangulation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTwoViewTriangulation</code>.</p>
<ul>
<li>Packer: <code>getGPUTwoViewTriangulationParameterValues(parameters?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTwoViewTriangulationParameterValues</code>:</p>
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
<td><code>minimumParallax</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum acute bearing angle in radians, inclusive. Defaults to one degree.</td>
</tr>
<tr>
<td><code>maximumReprojectionResidual</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum Euclidean pixel residual in each image, inclusive. Defaults to two pixels.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputwoviewtriangulationoperation"><code>GPUTwoViewTriangulationOperation</code></h2>
<p>Pass <code>TwoViewTriangulationOperationProps</code> to use this contributor in a <code>GPUGraph</code>.
Set <code>method</code> and <code>maximumIterations</code> at construction. Bind the seven packed inputs and
each diagnostic, <code>cameraPair</code>, <code>seed</code> and <code>seed.status</code> destination by graph value name.
The operation declares the same formats and lengths and lowers to the contributor.
Bind <code>count</code>, <code>requiredCount</code>, <code>overflow</code> and <code>complete</code> for every operation. You can
also bind <code>converged</code> and <code>iterationLimitReached</code> as one-word <code>uint32</code> destinations.</p>`};export{e as default};