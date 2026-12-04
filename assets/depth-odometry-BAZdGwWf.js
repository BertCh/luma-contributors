var e={slug:`api/gpu-raster/depth-odometry`,title:`Depth-assisted frame odometry`,html:`<h1 id="depth-assisted-frame-odometry">Depth-assisted frame odometry</h1>
<h2 id="gpudepthodometry"><code>GPUDepthOdometry</code></h2>
<p>Fits a rigid relative pose from matched pixel rows and their two aligned axial depths. Import
<code>GPUDepthOdometry</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add the producer with
<code>graph.add(new GPUDepthOdometry(props))</code>. The graph writes its results into caller-owned views.</p>
<h3 id="matched-pixels-and-depth">Matched pixels and depth</h3>
<p>Supply <code>first</code> and <code>second</code> with an image <code>grid</code>, packed <code>float32</code> pixel pairs in column, row order
and positive camera-space Z in a packed <code>float32</code> depth band. The first pixel center is at
<code>(0, 0)</code>. Each depth band uses identity calibration, with an optional packed <code>uint32</code> validity
mask. Leave <code>noDataValue</code> unset. Use common linear units and scale in both frames.
<code>spatialContext</code> may declare local linear units. Camera coordinates are native Euclidean,
with positive X right, Y down and Z forward.</p>
<p><code>matches.leftRows</code> and <code>matches.rightRows</code> are packed <code>uint32</code> row IDs into the respective
coordinate columns. <code>matches.status.count</code> sets the live prefix. To use
<a href="/luma-contributors/docs/api/gpu-raster/image-feature-match#gpuimagefeaturematch"><code>GPUImageFeatureMatch</code></a>, pass its <code>output.matches</code>
and the two corresponding keypoint coordinate views. The producer reads the IDs and depth
values directly and leaves their bits unchanged.</p>
<p>Depth is sampled at the nearest pixel center. At an exact half-pixel tie it picks the
larger index. The pinhole lift uses the original fractional coordinates, so
<code>(X, Y, Z) = ((column - cx) * Z / fx, (row - cy) * Z / fy, Z)</code>. An invalid row ID, out-of-bounds
pixel lookup, masked texel or unusable depth excludes that match. Lifted components and input
depth are bounded by 10⁸ in magnitude.</p>
<p>Write the nine <code>float32</code> parameter words with <code>getGPUDepthOdometryParameterValues</code>. They hold
focal length X and Y and principal point X and Y for each camera, followed by the inlier radius
in depth units. Focal lengths range from 10⁻⁴ to 10⁸ pixels and principal points have magnitudes
up to 10⁸ pixels. Inlier radii range from 10⁻⁶ to 10⁸ in depth units. Graph construction fixes grid
sizes, view shapes and optional ports. Input view contents can change between submissions.</p>
<h3 id="outputs-and-path-composition">Outputs and path composition</h3>
<ul>
<li><code>output.relativeTransform</code> maps points from the first camera into the second.
<code>output.validity</code> flags a usable relative transform. <code>output.inlierCount</code> counts the matches
within the radius of the published fit and is zero when the fit is unavailable.</li>
<li><code>output.path.transform</code> maps the path origin into the second camera. At the first step the
first camera is the origin. To extend the path, pass the previous step's <code>output.path</code> as
<code>previousPose</code>. Composition is <code>relativeTransform × previousPose.transform</code>. When
replaying across submissions, carry the accepted path into distinct prior-pose storage.
An invalid prior suppresses the path and drift while an independently valid local fit can
still be published.</li>
<li>Provide <code>knownPose</code> and <code>output.drift</code> together. The known pose maps the path origin
into the current second camera. The two drift words are the distance between camera centers in depth
units and the relative orientation angle in radians. Malformed known-pose contents suppress
drift while an independently valid estimated path remains usable.</li>
</ul>
<p>Each transform contains 12 <code>float32</code> words in row-major 3 × 4 <code>[R | translation]</code> order and
applies to column points. Path rotation checks use a Gram-matrix tolerance of 0.001 and require
a proper rotation. Accepted prior and known rotations are projected to proper rotations to
float32 precision, and composition corrects the result before publication. Pose translation
components are limited to magnitude 10¹² in depth units. Unavailable transforms and drift
are NaN and their one-word <code>uint32</code> validity flags are zero.</p>
<h3 id="fit-bounds-and-status">Fit bounds and status</h3>
<p>Each image axis and each keypoint or match capacity supports 1–4096. A maximum-sized packed
depth band or mask uses 64 MiB. The fit reuses the Horn quaternion solve from
<a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudicp"><code>GPUPointCloudICP</code></a>. It fits all usable pairs,
trims by the 3D residual radius, refits once and checks support again against the published
transform. Each check requires at least four pairs and <code>abs(det(C)) / ||C||F³ > 1e-5 / (2√2)</code>
for centered cross-covariance <code>C</code>. The mean Frobenius norm also has a floor of 10⁻¹⁶ in
squared depth units. Planar and poorly conditioned support are withheld. Outliers can
prevent the initial approximate fit from finding a usable consensus.</p>
<ul>
<li><code>status.complete</code> is one when the relative pose, path and any requested drift are valid
for the supplied list.</li>
<li><code>status.approximation</code> is one whenever a relative fit is published.</li>
<li><code>status.invalidCount</code> counts live matches discarded during input checks. Residual outliers
contribute to the fit decision independently.</li>
<li><code>status.inputIncomplete</code> is one when the match count exceeds capacity, a supplied
<code>requiredCount</code> disagrees with <code>count</code>, a supplied <code>complete</code> is zero, or a supplied <code>overflow</code>
or <code>candidateOverflow</code> is nonzero. This suppresses all poses and drift and zeroes
<code>inlierCount</code> and <code>invalidCount</code>. With optional match evidence absent, results describe the
supplied list only.</li>
</ul>
<p>{/* lens:GPUDepthOdometry */}</p>
<p>{/* parameters: GPUDepthOdometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudepthodometry-parameters"><code>GPUDepthOdometry</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUDepthOdometry</code>.</p>
<ul>
<li>Packer: <code>getGPUDepthOdometryParameterValues(parameters)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDepthOdometryParameterValues</code>:</p>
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
<td><code>first</code></td>
<td><code>GPUDepthOdometryIntrinsics</code></td>
<td>-</td>
</tr>
<tr>
<td><code>second</code></td>
<td><code>GPUDepthOdometryIntrinsics</code></td>
<td>-</td>
</tr>
<tr>
<td><code>inlierRadius</code> (optional)</td>
<td><code>number</code></td>
<td>3D residual threshold in the shared depth units. Defaults to 0.05.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};