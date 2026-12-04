var e={slug:`api/gpu-raster/image-geometry`,title:`Monocular metric image geometry`,html:`<h1 id="monocular-metric-image-geometry">Monocular metric image geometry</h1>
<h2 id="gpuimagegeometryestimate"><code>GPUImageGeometryEstimate</code></h2>
<p><code>GPUImageGeometryEstimate</code> from <code>@luma-contributors/analysis/raster-analysis</code> estimates metric
depth, 3D points, normals and camera field of view from one RGB image using caller-supplied
MoGe-2 weights. Add it with <code>graph.add(new GPUImageGeometryEstimate(props))</code>.</p>
<h3 id="image-and-settings">Image and settings</h3>
<p>Set <code>grid.width</code> and <code>grid.height</code> to the original image dimensions. Supply red, green and blue
as three planar <code>float32</code> buffer bands with identity scale and offset and <code>width * height</code> rows
each. Each band may carry a packed <code>uint32</code> validity mask of the same length. Global attention
makes each result depend on the full image. A masked, nonfinite or out-of-range RGB sample
invalidates the image. RGB values must be in [0, 1].</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Default</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>model</code></td>
<td><code>IMAGE_GEOMETRY_SMALL_MODEL</code></td>
<td>MoGe-2 ViT-S normal topology. Match this to the supplied weights.</td>
</tr>
<tr>
<td><code>tokenBudget</code></td>
<td><code>1200</code></td>
<td>Target encoder patch count from 1 to 3600. Aspect-ratio rounding limits the realized count to 4096 before the class token.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td><code>28</code></td>
<td>Maximum ternary camera refinements after the fixed coarse search, from 0 to 64.</td>
</tr>
</tbody>
</table>
<p>Each axis accepts 1 to 1024 pixels. Device limits can lower the usable dimensions, model size or
token budget. Grid, device, model, budgets, weight layout and view topology are fixed at
construction. RGB, masks and weight buffer contents can change between submissions.</p>
<h3 id="output-views">Output views</h3>
<p>Allocate the following caller-owned views. The image grid preserves the input's top-to-bottom,
row-major pixel order. XYZ uses a local camera frame with X right, Y down and Z forward.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.pointMap</code></td>
<td><code>float32x3</code> per pixel. The model estimates a metric scale for the image.</td>
</tr>
<tr>
<td><code>output.depth</code></td>
<td><code>float32</code> per pixel. The Z component of <code>pointMap</code>.</td>
</tr>
<tr>
<td><code>output.normals</code></td>
<td><code>float32x3</code> per pixel. Unit camera-space normals on valid pixels, zero otherwise.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>uint32</code> per pixel. One for finite, positive-depth geometry that passes the learned mask and has a finite learned normal of length at least <code>1e-12</code>.</td>
</tr>
<tr>
<td><code>output.fieldOfView</code></td>
<td>One <code>float32x2</code> row with horizontal and vertical angles in degrees for a centered, undistorted pinhole camera.</td>
</tr>
<tr>
<td><code>output.cameraBoundary</code></td>
<td>One <code>uint32</code> row. One when a settled camera fit selects a shift-domain endpoint.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One when the camera converges within its bounds, at least one pixel is usable and publication has no numerical failure.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One when the bounded search publishes a camera fit.</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One when the fit lies in the domain interior and the log-distance bracket meets the tolerance.</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>Executed ternary refinements. Initial and fallback probes are excluded. Invalid RGB yields zero.</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One when a best-effort fit exhausts the refinement budget before the bracket reaches the tolerance.</td>
</tr>
</tbody>
</table>
<p>Each status view holds one <code>uint32</code>. Missing XYZ and depth are NaN, missing normals are zero,
and both field-of-view angles are NaN when the camera cannot be identified. Every submission
rewrites all views. A mask-passing pixel with a shorter normal yields missing XYZ and depth and
a zero normal, and clears <code>complete</code>. A best-effort fit remains readable at a domain endpoint or when the
refinement limit is reached. Consumers can require <code>complete</code> before using the geometry.</p>
<h3 id="encoder-and-camera-recovery">Encoder and camera recovery</h3>
<p>The encoder resizes the image with half-pixel antialiased bilinear sampling onto a patch grid
chosen from the token budget and image aspect ratio. DINOv2 uses bicubic position interpolation
with a 0.1 offset on nonnative grids. The default encoder uses 12 blocks with width 384 and six
heads. The decoder combines projected features from blocks 6 and 12 with normalized view-plane
coordinates. It has separate point, normal and mask heads. The class token supplies a log metric
scale. The heads are resized before geometry remapping.</p>
<p>Camera recovery uses a fixed 64 × 64 nearest sample on the GPU with source index
<code>floor(sampleIndex * inputSize / 64)</code> on each axis. The camera fit and publication share the
binary32 sigmoid mask predicate. The first accepted float32 logit has bit pattern <code>0x33c00001</code>.</p>
<p>The fitter minimizes pinhole reprojection error. A fixed 64-lane reduction solves focal length
for each trial shift. The positive-depth domain spans normalized distances from <code>1e-6</code> to <code>128</code>
past the nearest sampled depth. If none of the 25 logarithmic probes yields a feasible focal
length, the fitter checks seven evenly spaced log-distance probes per coarse interval. It
then refines the best feasible probe with a log-distance bracket tolerance of <code>1e-4</code>. The squared relative orthogonal
component of the projection Jacobian must exceed <code>1e-10</code>, using centered moments weighted by
lateral projection strength. The GPU search uses the reference objective with a bounded
positive-depth domain. The reference implementation solves it on the CPU using
Levenberg–Marquardt. Publication reconstructs fitted depth as <code>(rawDepth - nearestRawDepth) + nearestFittedDepth</code>
and uses exponent-scaled arithmetic for metric depth and lateral coordinates.</p>
<p>For point-cloud analysis, compact XYZ and normals using <code>validity</code> and preserve source pixel
indices. <code>GPUPointCloudNeighborhoods</code> and <code>GPUPointCloudFeatures</code> can then compute local
descriptors. To build an image mesh, tessellate the valid pixels in the image plane with
<code>GPUDelaunayTessellation</code>, then lift triangle indices into the corresponding XYZ rows. Filter
triangles that cross depth discontinuities and keep the camera and validity status with the result.</p>
<p>{/* lens:GPUImageGeometryEstimate */}</p>
<h2 id="gpuimagegeometryestimateoperation"><code>GPUImageGeometryEstimateOperation</code></h2>
<p>Use <code>GPUImageGeometryEstimateOperation</code> when composing a <code>GPUGraph</code> with named values. Supply
the same grid, model, budgets and shard layout. Each RGB entry names its <code>values</code> and optional
<code>validity</code> input. <code>weights.buffers</code> lists graph value names in layout order. Name all output and
status ports with the same nesting as the contributor. The operation declares the formats and
row counts listed above.</p>
<h3 id="weights-and-resource-limits">Weights and resource limits</h3>
<p>Use <code>getImageGeometryWeightLayout(model, maximumShardBytes)</code> to compute shard sizes and each
tensor's slot. The default shard limit is 16 MiB. Tensors start on 256-byte boundaries. Dense
matrices use [input, output] order, convolution retains OIHW and transposed convolution retains
IOHW. The default nine shards use 140,417,536 packed bytes, including alignment padding.</p>
<p>The offline converter packs the <a href="https://huggingface.co/Ruicheng/moge-2-vits-normal">MoGe-2 ViT-S normal checkpoint</a>
for the <a href="https://github.com/microsoft/MoGe">Microsoft MoGe implementation</a>. Both declare MIT.
The converter reads tensor storage without executing pickled code. It writes shards into a new
generation directory before atomically publishing the JSON layout. Load its <code>shardFiles</code> in
order and verify their <code>sha256</code> digests. Upload each shard to a packed <code>float32</code> storage view and
pass the views and layout together. The library and website require no bundled checkpoint.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">python3</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> -I</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> modules/analysis/test/gpu-raster/image-geometry/extract-moge-weights.py</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> \\</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  path/to/moge-2-vits-normal.pt</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> path/to/packed-moge</span></span></code></pre>
<p>Construction preflights tensor shapes, aligned nonoverlapping ranges, binding sizes, launch
dimensions and peak logical live activation bytes. The peak excludes weights, caller ports and
allocator slack. The GPU spec compares intermediate stages and outputs with an independent
NumPy reference. Set <code>VITE_MOGE_WEIGHTS</code> to the extracted directory to opt in to its checkpoint
comparison.</p>
<h2 id="gpuimageheightsurface"><code>GPUImageHeightSurface</code></h2>
<p>Import <code>GPUImageHeightSurface</code> from <code>@luma-contributors/analysis/raster-analysis</code>. Add it with
<code>graph.add(new GPUImageHeightSurface(props))</code>. Choose <code>mode: 'nadir'</code> for a georeferenced height
regression band or <code>mode: 'oblique'</code> for a posed depth image and a bare-earth DEM. In both modes
the affine of <code>grid</code> governs placement and row order.</p>
<h3 id="nadir-predictions-and-band-calibration">Nadir predictions and band calibration</h3>
<p>Supply a packed float32 <code>prediction</code> band with one score per cell, already aligned to <code>grid</code>.
The contributor converts the supplied scores to metres. Several canopy-height model releases
use non-commercial terms. Supply predictions from a model licensed for the intended use.
The package bundles no checkpoints or weights.</p>
<p>Each prediction, depth and DEM band accepts an optional packed <code>uint32</code> validity mask and
a float32 <code>calibration</code> view. Nonzero validity keeps a sample. Pack the three calibration words
with <code>getGPUImageHeightSurfaceBandParameterValues({scale, offset, noDataValue})</code>. The shader
compares the raw sample with the float32 nodata sentinel before applying scale and offset.
The defaults are one, zero and NaN respectively. A NaN sentinel disables finite sentinel
matching. Without <code>calibration</code>, supply calibrated samples and mark missing cells with
the validity mask or NaN. Use the calibration view for scale, offset and raw nodata.
Static band fields for these settings are rejected.</p>
<h3 id="oblique-depth-and-terrain">Oblique depth and terrain</h3>
<p>Supply <code>imageGrid</code> for the undistorted depth image and <code>terrain</code> in metres on <code>grid</code>. Pack
the perspective camera and inverse DEM affine with
<code>getGPUImageHeightSurfaceParameterValues(camera, grid)</code>. Use the actual image intrinsics after
any crop or resize. Camera axes are x right, y down and z forward. Use a right-handed planar
metre frame with world z up and the same vertical datum for camera and DEM. When the DEM
declares a CRS, its units must be metres and its authority must agree with the declared
camera frame authority. Camera rotation is scene-to-camera and uses the shared splat
correction for accepted nonorthonormal poses. Camera translation is localized before float32
packing. Rotated and sheared DEM affines are supported. Point pixels have footprints
centered on the sample.</p>
<p>Choose <code>depthKind: 'relative-inverse-z'</code> for a near-is-large <code>GPURasterMonocularDepth</code> prediction.
Supply 2–32 packed <code>uint32x2</code> rows as <code>anchors</code>, or set <code>groundControls</code> to discover them.
Each supplied pair is a row-major <code>[imagePixel, terrainCell]</code> correspondence for visible bare
ground. At least two supplied controls must survive masks, camera clipping and the check that
each ray meets its declared cell at positive depth. The fit is equal-weight affine least squares
in inverse optical-axis depth. The solver subtracts the minimum control prediction and scales by
the control span. That span must be finite, positive and normal in float32. The fitted slope and
each recovered inverse depth must be positive.</p>
<p>Choose <code>depthKind: 'metric-z'</code> for a band already calibrated to optical-axis depth in metres.
<code>GPUImageGeometryEstimate</code> can supply metric depth when its estimated intrinsics and depth
agree with the posed camera. Convert any upstream terrain-anchored Euclidean range to
optical-axis depth before using this route. Pass the upstream validity view with its band.
Set <code>inputComplete</code> to the upstream completeness port when available.</p>
<p>The oblique route samples pixel centers, assigns each usable projected point to a containing
DEM cell and subtracts that cell's terrain elevation. It keeps the largest height in the
cell. Cells without usable depth and terrain support are nodata. Terrain is piecewise constant.
Oblique projection leaves gaps and applies neither visibility filtering to the height scatter
nor interpolation. Terrain visibility is evaluated when discovering ground controls.</p>
<h3 id="discover-ground-controls-for-relative-inverse-depth">Discover ground controls for relative inverse depth</h3>
<p>Set <code>groundControls</code> on the oblique <code>relative-inverse-z</code> route. The explicit <code>anchors</code> input and
discovery are mutually exclusive. Supply an image-aligned packed <code>uint32</code> mask and packed
<code>float32</code> confidence plane, each with one value per pixel. A nonzero mask marks eligible ground.
Confidence must be finite and in <code>[0, 1]</code>. Depth and terrain use their usual validity and
calibration checks. Pack the two live float32 threshold words in <code>groundControls.parameters</code> with
<code>getGPUImageHeightSurfaceControlParameterValues</code>. <code>minimumConfidence</code> defaults to <code>0.5</code> and is
inclusive. <code>relativeDepthTolerance</code> defaults to <code>0.02</code> and accepts <code>2^-16</code> through <code>0.5</code>, inclusive.
It bounds <code>abs(fitted inverse camera z / DEM inverse camera z - 1)</code>.</p>
<p>Discovery traces eligible descending rays through the piecewise-constant DEM from the camera,
including terrain in front of the near plane. A control comes from the first visible cell top
within the camera depth interval. A higher cell entered from below blocks the ray. Visibility
is modelled within the DEM footprint. The walk evaluates positive-length cell intervals and
uses the half-open DEM cell convention to assign top intersections. It checks the owner of the
inclusive far-plane point when needed. A DEM hole, ambiguous or invalid traversal arithmetic,
or an exhausted <code>maximumSteps</code> budget can leave visibility unresolved. Float32 crossing ambiguity
can include an exact interior corner.</p>
<p>Set <code>tileColumns</code> and <code>tileRows</code> to partition DEM columns and rows. Each dimension is at most
its corresponding DEM axis and the product is 3–32. Each tile retains its two highest-confidence
visible pixels, breaking confidence ties by lower row-major image index. Discovery scores the
positive least-squares fit of the primary pixels and positive lines through pairs of candidates
from different tiles. A hypothesis uses the highest-confidence inlier from each tile and wins by
number of supported tiles, then by 16-bit quality
<code>floor(65535 * clamp(1 - mean((relativeResidual / tolerance)^2), 0, 1))</code>. A quality tie favours the
pooled fit, then pair order by ascending second candidate index and first candidate index.
Candidate indices list primaries by tile, then backups by tile. The winner is refitted by least
squares and controls outside tolerance are removed until stable. A fit requires at least three
controls and a strict majority of populated tiles. This bounded search can miss feasible fits
outside its candidate set and hypotheses.</p>
<p>Allocate one packed <code>uint32x2</code> row per tile in <code>groundControls.output.anchors</code>, ordered by tile row
then column. Accepted rows contain <code>[imagePixel, terrainCell]</code> in the supplied-anchor layout. Empty
and rejected rows contain <code>0xffffffff</code> in both words. Allocate one packed <code>uint32</code> word for
<code>groundControls.output.status.unresolvedCount</code>. It counts eligible rays whose visibility was
unresolved. A valid discovery fit can still write heights with a nonzero count, in which case
<code>output.status.complete</code> is zero and <code>output.status.approximation</code> is one. A failed fit writes
missing anchor pairs and nodata heights with both height status words zero. An input certificate
other than one also writes zero unresolved rays.</p>
<p><code>maximumSteps</code> accepts 1–4096 and defaults to 512 terrain intervals per eligible ray, with one
possible additional far-plane owner check. The tile lattice, budget and view layouts are fixed
at construction. Rewrite the mask, confidence and threshold words between submissions, along
with the other live oblique inputs. Discovery uses 12 bytes per image pixel for candidate records
and four bytes per pixel for visibility flags, plus scratch for up to 64 tile candidates,
2,017 hypothesis keys and hierarchical reductions. Packed candidate addressing caps discovery
at <code>floor(2^32 / 3)</code> image pixels. Device storage binding, dispatch and 256-thread reduction
limits apply. <code>estimatedCommandNodeCount</code> includes the selected bands' normalization passes
and both discovery reduction hierarchies.</p>
<h3 id="outputs-and-limits">Outputs and limits</h3>
<p>Allocate distinct packed buffers for the outputs, disjoint from the inputs.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.heights</code></td>
<td>One float32 height in metres per cell. Finite negative heights clamp to zero. Nodata is NaN.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One uint32 per cell. One marks a usable height, including zero.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One uint32. One when frame preparation succeeds, the optional input certificate equals one when supplied, and discovery reports zero unresolved rays when enabled. Coverage may be partial or empty.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One uint32. One on a successful oblique frame.</td>
</tr>
</tbody>
</table>
<p>Failed frame preparation or an input certificate other than one produces nodata in every
cell and zeroes both status words. Grid shapes, route and view topology are fixed at
construction. Rewrite input views, calibration words, camera parameters, anchors and the
optional completeness word between submissions. The camera record is checked on replay.
Each packed ray basis vector needs a normal, nonzero maximum component magnitude. The
absolute determinant after scaling each vector by that magnitude must exceed <code>2^-20</code>.</p>
<p>Each axis allows up to <code>2^23</code> samples and each grid has at most <code>2^32 - 1</code> cells before
device limits. Every packed data and scratch buffer must fit the device's storage binding
limit. An uncalibrated band with inferred validity also needs the raster neighborhood's
8 × 8 workgroup and two-dimensional dispatch to fit.</p>
<p>{/* lens:GPUImageHeightSurface */}</p>
<p>{/* parameters: GPUImageHeightSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimageheightsurface-parameters"><code>GPUImageHeightSurface</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageHeightSurface</code>.</p>
<ul>
<li>Packer: <code>getGPUImageHeightSurfaceBandParameterValues({ scale = 1, offset = 0, noDataValue = NaN }?)</code>, writes <code>GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
<li>Packer: <code>getGPUImageHeightSurfaceControlParameterValues({ minimumConfidence = 0.5, relativeDepthTolerance = 0.02 }?)</code>, writes <code>GPU_IMAGE_HEIGHT_SURFACE_CONTROL_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
<li>Packer: <code>getGPUImageHeightSurfaceParameterValues(camera, grid)</code>, writes <code>GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH</code> (16) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageHeightSurfaceBandParameterValues({   scale = 1,   offset = 0,   noDataValue = NaN }?)</code>:</p>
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
<td><code>scale</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>offset</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>noDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUImageHeightSurfaceControlParameterValues({   minimumConfidence = 0.5,   relativeDepthTolerance = 0.02 }?)</code>:</p>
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
<td><code>minimumConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum input confidence in [0, 1], inclusive.</td>
</tr>
<tr>
<td><code>relativeDepthTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Threshold for abs(fitted inverse z / DEM inverse z - 1), in [2^-16, 0.5], inclusive.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUImageHeightSurfaceParameterValues</code>:</p>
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
<td><code>viewMatrix</code></td>
<td><code>readonly number[]</code></td>
<td>Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down, z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within the validation tolerance. Packing corrects excess Gram error before float32 encoding.</td>
</tr>
<tr>
<td><code>principalPoint</code></td>
<td><code>readonly [number, number]</code></td>
<td>Pixel coordinates <code>[cx, cy]</code> of the camera-space origin, with half-integer pixel centers.</td>
</tr>
<tr>
<td><code>kind</code></td>
<td><code>'perspective'</code></td>
<td>-</td>
</tr>
<tr>
<td><code>focalLength</code></td>
<td><code>readonly [number, number]</code></td>
<td>Focal lengths <code>[fx, fy]</code> in pixels.</td>
</tr>
<tr>
<td><code>near</code></td>
<td><code>number</code></td>
<td>Nearest accepted centre depth; positive.</td>
</tr>
<tr>
<td><code>far</code></td>
<td><code>number</code></td>
<td>Farthest accepted centre depth.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterspatialsuperresolution"><code>GPURasterSpatialSuperResolution</code></h2>
<p>Import <code>GPURasterSpatialSuperResolution</code> from <code>@luma-contributors/analysis/raster-analysis</code>.
Size the caller-owned output views with <code>getGPURasterSpatialSuperResolutionGrid(grid)</code>, pack
the live settings with <code>getGPURasterSpatialSuperResolutionParameterValues</code>, and add the
contributor with <code>graph.add(contributor)</code>. The contributor exposes the refined <code>outputGrid</code>
and a borrowed <code>outputBand</code> backed by <code>output.values</code> and <code>output.validity</code>.</p>
<p>Supply one packed float32 buffer band in physical units with scale one and offset zero.
<code>source.validity</code> and a raw <code>source.noDataValue</code> are optional. Nonfinite, masked and
raw-sentinel source samples are nodata. Use separate, disjoint destinations for the refined
float32 <code>values</code>, uint32 <code>validity</code> and <code>synthesized</code>, and one-row uint32 status ports.</p>
<h3 id="refined-grid-and-source-centers">Refined grid and source centers</h3>
<p>An area raster has refined dimensions <code>3 × width</code> and <code>3 × height</code>. Its source centers land at
<code>(3 × column + 1, 3 × row + 1)</code>. A point raster has dimensions <code>3 × (width − 1) + 1</code> and
<code>3 × (height − 1) + 1</code>, with source centers at <code>(3 × column, 3 × row)</code>. Divide both affine axis
vectors by three and keep the origin and CRS. This supports shear and either row direction.
Both input and refined affine determinants must be finite and nonzero. The refined grid omits
source overview and tile metadata. The output is bounded to 4,294,967,232 cells before device
storage and dispatch limits.</p>
<p>Every source center retains its original float32 word, including masked values, sentinels,
nonfinite values and NaN payloads. Its validity is evaluated separately and its synthesized
flag is zero. A usable inserted cell has synthesized one, including a bilinear-only value.
An invalid inserted cell carries a quiet NaN, with validity and synthesized both zero. Read
validity alongside the raw values.</p>
<h3 id="bounded-residual-and-replay">Bounded residual and replay</h3>
<p>The bilinear baseline clamps to the source-center extent and requires valid samples at every
positive-weight tap. For an inserted cell, use the nearest source center and its corresponding
gain for the fine-cell phase. The eight phases are in row-major order over the 3 × 3 offsets
<code>(-1, 0, +1)</code> on each fine axis, omitting the center. Each axis contributes its centered second
difference <code>before + after − 2 × center</code> when both neighbors are in bounds and usable. Sum the
available axes and divide by eight. The GPU multiplies by the phase gain, clamps to the absolute
residual cap and adds the result to the baseline with finite float32 saturation. Constant fields
and affine ramps have zero curvature in exact arithmetic. Beyond the outer source centers, the
baseline clamps to the edge.</p>
<p>Pack eight gains in <code>[-1, 1]</code> and one nonnegative absolute cap in source units. Each packed
value must be zero or normal float32, with nonzero magnitude at least <code>2^-126</code>. A zero cap
selects bilinear interpolation. Replay can change the values, validity and packed parameters
while the grid, band metadata and view topology stay fixed.</p>
<p><code>output.status.complete</code> reports whether the packed settings allowed evaluation of every cell.
Nodata coverage is carried by <code>output.validity</code>. Invalid live settings preserve the source-center
words and invalidate every inserted cell. <code>output.status.approximation</code> is one when the
settings are usable and the lattice has inserted locations. <code>output.synthesized</code> identifies
which inserted cells are usable on that replay.</p>
<h3 id="optional-reference-comparison">Optional reference comparison</h3>
<p>Supply <code>reference.grid</code> with the refined dimensions, pixel interpretation, affine and CRS,
plus a co-registered fine band, its own packed parameters and report destinations. The
<a href="/luma-contributors/docs/api/gpu-raster/representation-error#gpurepresentationerrorreport">raster reconstruction error report</a>
accepts a tile side of 1–64 cells and applies its own tile, device and numerical limits. It
publishes per-tile and global maximum absolute error, RMSE, PSNR, signed bias, tolerance
exceedance counts and validity agreement. Replay can change the reference samples, any
reference validity values and the packed report parameters.</p>
<p>Inspect refinement and report completeness separately, along with the report's validity
and coverage. The report can fully classify the delivered band and its nodata regardless
of the refinement completeness word. Synthesized samples keep their provenance when a
reference is supplied. Learned model selection and real-image evaluation remain open.</p>
<p>{/* lens:GPURasterSpatialSuperResolution */}</p>
<p>{/* parameters: GPURasterSpatialSuperResolution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterspatialsuperresolution-parameters"><code>GPURasterSpatialSuperResolution</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSpatialSuperResolution</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSpatialSuperResolutionParameterValues({ coefficients, maximumAbsoluteResidual })</code>, writes <code>GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSpatialSuperResolutionParameterValues({   coefficients,   maximumAbsoluteResidual })</code>:</p>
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
<td><code>coefficients</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>Eight signed gains in [-1, 1], each encoded as zero or a normal float32. Read the 3 by 3 phase grid in row-major order, skipping its center. Phase coordinates are (-1, 0, +1) fine cells from the nearest source center.</td>
</tr>
<tr>
<td><code>maximumAbsoluteResidual</code></td>
<td><code>number</code></td>
<td>Maximum absolute correction in source units. Zero selects the bilinear baseline.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};