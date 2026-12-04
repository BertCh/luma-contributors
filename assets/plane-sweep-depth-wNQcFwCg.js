var e={slug:`api/gpu-raster/plane-sweep-depth`,title:`Calibrated plane-sweep depth`,html:`<h1 id="calibrated-plane-sweep-depth">Calibrated plane-sweep depth</h1>
<h2 id="gpuimageplanesweepdepth"><code>GPUImagePlaneSweepDepth</code></h2>
<p><code>GPUImagePlaneSweepDepth</code> estimates positive reference-camera Z by scoring
fronto-parallel depth hypotheses against calibrated source images. Import it from
<code>@luma-contributors/analysis/raster-analysis</code>. Depth uses the same units as the
camera translations.</p>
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
<td>Common <code>width</code> and <code>height</code>, each from 1 through 2048 pixels. Integer coordinates are pixel centers. Columns increase rightward and rows downward.</td>
</tr>
<tr>
<td><code>viewCount</code></td>
<td>Two through eight undistorted pinhole images. View zero is the reference.</td>
</tr>
<tr>
<td><code>planeCount</code></td>
<td>Two through 64 uniformly spaced depth hypotheses, including both endpoints. The product of width, height and plane count is at most 2,097,152.</td>
</tr>
<tr>
<td><code>minimumSupport</code></td>
<td>Number of source views required for a valid match, from one through <code>viewCount - 1</code>. Defaults to two when two sources are available and one otherwise.</td>
</tr>
<tr>
<td><code>image</code></td>
<td>One packed <code>float32</code> luminance band in [0, 1], ordered by view, row and column. Optional packed <code>uint32</code> validity keeps each pixel with a nonzero mask word. Nonfinite and out-of-range luminance are excluded. Use identity scale and offset and express no-data through validity.</td>
</tr>
<tr>
<td><code>intrinsics</code>, <code>extrinsics</code></td>
<td>Row-major <code>float32 [viewCount, 3, 3]</code> pinhole intrinsics and <code>float32 [viewCount, 3, 4]</code> OpenCV world-to-camera transforms. Intrinsics have positive focal lengths, optional skew and bottom row <code>[0, 0, 1]</code>.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Defaults to the <code>planar</code> coordinate space with the <code>native</code> metric, the supported combination. Use a local origin to preserve relative camera motion in float32.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>A three-word packed <code>float32</code> view containing <code>[minimumDepth, maximumDepth, maximumPhotometricError]</code>. Use the parameter packer and a caller-owned <code>GPUParameterBuffer</code> for replay.</td>
</tr>
<tr>
<td><code>prior</code></td>
<td>Optional reference-grid <code>float32</code> depth band with the same camera-Z scale, identity scale and offset, and optional <code>uint32</code> validity. Only an in-range valid prior can break a tie after photometric score and support.</td>
</tr>
<tr>
<td><code>inputStatus.complete</code></td>
<td>Optional one-word <code>uint32</code> input certificate. If supplied, the word must equal one for the sweep to publish a complete result.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned output views. Use disjoint aligned writable ranges and buffers distinct from the inputs.</td>
</tr>
</tbody>
</table>
<p>The rotation check requires a positive determinant, column squared norms within
0.001 of one and pairwise column dot products within 0.001 of zero. Calibration
solves <code>R C = −t</code> with the inverse of each supplied pose rotation to recover
the camera centers. The relative ray map uses <code>R_source × inverse(R_reference)</code>.
A source supplies no depth evidence if the maximum absolute component of its
center difference is at most <code>16 × 2⁻²³</code> times the largest absolute component
of either pose translation, or if its projected translation is zero. Each
nonzero projected translation must stay finite componentwise when divided by
the minimum depth. The positive normal float32 depth interval starts at or
above <code>2⁻¹²⁶</code>, and every generated float32 depth must exceed its predecessor.</p>
<p>A 3 × 3 reference patch uses in-bounds valid samples and requires a valid center.
Each source patch requires positive projected Z and every bilinear tap with
positive weight to be in bounds and valid. Coordinates within
<code>4 × 2⁻²³ × max(1, |nearest integer|)</code> of an integer pixel center snap to that
center before masking and bounds checks. A source supports the hypothesis if
its mean absolute patch error is at or below <code>maximumPhotometricError</code>, which
defaults to 0.15. The score averages the <code>minimumSupport</code> lowest supporting
costs. Ties favor greater support, then the plane nearest to an eligible prior,
then the lower plane index.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>depth</code></td>
<td>Reference-camera Z as <code>float32</code>, or NaN when unresolved.</td>
</tr>
<tr>
<td><code>selectedPlane</code></td>
<td>Zero-based hypothesis as <code>uint32</code>, or <code>0xffffffff</code> when unresolved.</td>
</tr>
<tr>
<td><code>support</code></td>
<td><code>uint32</code> count of supporting source views, or zero when unresolved.</td>
</tr>
<tr>
<td><code>ambiguity</code></td>
<td><code>float32</code> equal to one minus the cost gap to the best eligible plane at least two indices from the winner. An exact tie with such a rival gives one even if support or the prior decides the winner. With no such rival the value is zero. Unresolved pixels give NaN.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code> per pixel. One means a plane met the support requirement and can include ambiguous matches.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One <code>uint32</code>. One means the full discrete sweep completed, including any unresolved pixels. Invalid calibration or parameters, too few usable baselines or a failed input certificate clear the word and leave every pixel unresolved.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One <code>uint32</code>. One when the sweep completes, reflecting depth discretization.</td>
</tr>
</tbody>
</table>
<p>All five image outputs use the reference grid in row-major order. Add the
contributor with <code>graph.add(new GPUImagePlaneSweepDepth(props))</code>. Grid, view
count, plane count, minimum support and optional-port presence are fixed.
Camera matrices, image and prior contents, masks, parameters and input status
can be refreshed before each submission. Both status words are rewritten on
replay. The depth sweep uses four commands and at most seven storage bindings per
command. Geometry, scores and selection results use aligned ranges in a graph-owned
buffer. Score and support scratch occupies at most 16 MiB. Each range must fit the
device's storage binding limit, and the whole buffer must fit <code>maxBufferSize</code>. The
graph performs no internal readback.</p>
<p>Coarse depth spacing and the fixed fronto-parallel patch can reduce accuracy
on highly tilted surfaces and at depth boundaries. Weak or repeated texture
and changes to the photometric scale can reduce matching reliability. The GPU
spec includes synthetic cases for fronto-parallel and tilted planes with an
occluded view, using independent CPU reprojection and exhaustive scoring as
the oracle. Real-image comparison against COLMAP or OpenMVS remains open.</p>
<h3 id="scene-points-and-original-pixels">Scene points and original pixels</h3>
<p>Supply <code>output.points</code> with caller-owned <code>positions</code>, <code>pixelRows</code> and <code>validity</code>
views. Each packed view holds exactly <code>grid.width × grid.height</code> rows in
reference-grid order.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Row meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.points.positions</code></td>
<td><code>float32x3</code></td>
<td>Scene-frame XYZ in camera translation units, or three NaNs when invalid. Each row takes 12 bytes.</td>
</tr>
<tr>
<td><code>output.points.pixelRows</code></td>
<td><code>uint32</code></td>
<td>Zero-based <code>originalRow × sourceWidth + originalColumn</code>, including for masked and unresolved pixels. A crop outside the original image yields <code>0xffffffff</code> for every row.</td>
</tr>
<tr>
<td><code>output.points.validity</code></td>
<td><code>uint32</code></td>
<td>One for a selected depth with in-bounds lineage and inputs within the point numeric limits. Zero otherwise.</td>
</tr>
</tbody>
</table>
<p>Without a crop, lineage uses the reference grid's row-major indices. For a crop,
set <code>referenceImageWindow</code> to <code>{sourceWidth, sourceHeight, sourcePixelOrigin}</code>.
The original reference image must fit at most 4,294,967,295 pixels and enclose
the entire crop. Use a caller-owned packed <code>uint32</code> view of exactly two rows for
the origin. <code>getGPUImagePlaneSweepDepthSourcePixelOriginValues([column, row])</code>
packs the words for upload, including through a <code>GPUParameterBuffer</code>. The sweep
parameters still occupy three <code>float32</code> words. Subtract each view's own crop
origin from its principal point and retain its focal lengths and skew.</p>
<p>For each grid-local integer pixel center, the point pass solves the pinhole
equations for a ray with camera Z equal to one. For selected axial depth <code>z</code> and
the world-to-camera transform <code>R × point + t</code>, the scene point is
<code>inverse(R) × (z × ray − t)</code>. The inverse handles the same near-rigid rotations
accepted by the sweep. Point unprojection requires focal lengths in <code>[2^-20, 2^24]</code>
pixels and absolute skew, principal points, translation components and selected
depth at most <code>2^24</code>. Check point validity even when the depth is valid. A local
scene origin helps preserve float32 resolution.</p>
<p>The point pass uses the selected depth word and rewrites all three point views
on every submission. It adds one command with one invocation per pixel and six
storage bindings, or seven when the crop origin is bound. The views and original
image dimensions are fixed at construction. To replay a same-sized crop, update
the origin words, grid-local intrinsics and image contents together with any pose
or prior updates. An out-of-bounds origin invalidates point rows while leaving the
sweep outputs and status available.</p>
<p>{/* lens:GPUImagePlaneSweepDepth */}</p>
<p>{/* parameters: GPUImagePlaneSweepDepth generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimageplanesweepdepth-parameters"><code>GPUImagePlaneSweepDepth</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImagePlaneSweepDepth</code>.</p>
<ul>
<li>Packer: <code>getGPUImagePlaneSweepDepthParameterValues(parameters)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImagePlaneSweepDepthParameterValues</code>:</p>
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
<td><code>minimumDepth</code></td>
<td><code>number</code></td>
<td>Positive minimum reference-camera Z, in the camera translation's units.</td>
</tr>
<tr>
<td><code>maximumDepth</code></td>
<td><code>number</code></td>
<td>Maximum reference-camera Z, strictly greater than minimumDepth in float32.</td>
</tr>
<tr>
<td><code>maximumPhotometricError</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive cutoff for a source view's mean absolute difference in [0, 1]. Default 0.15.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuimageplanesweepdepthoperation"><code>GPUImagePlaneSweepDepthOperation</code></h2>
<p>Use this form in a <code>GPUGraph</code> with named values. Supply the same construction
bounds. Pass <code>image</code> and any <code>prior</code> as <code>{values: name, validity?: name}</code>,
and provide names for calibration, parameters, optional input completeness and
all seven destinations. The operation declares the exact row counts and formats
above and lowers to the same GPU contributor.</p>
<p>For point output, pass graph value names in <code>output.points.positions</code>,
<code>output.points.pixelRows</code> and <code>output.points.validity</code>. The operation declares
these as <code>pointPositions</code>, <code>pointPixelRows</code> and <code>pointValidity</code>. If a crop is
supplied, pass the name of the packed origin view as
<code>referenceImageWindow.sourcePixelOrigin</code>, declared as the input <code>sourcePixelOrigin</code>.</p>
<p>For plane-sweep background, see <a href="https://publications.ri.cmu.edu/a-space-sweep-approach-to-true-multi-image-matching">Collins, <em>A Space-Sweep Approach to True Multi-Image Matching</em>, CVPR 1996</a>.</p>`};export{e as default};