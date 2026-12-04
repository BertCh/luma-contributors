var e={slug:`api/gpu-raster/expansion`,title:`Raster, terrain and geometry expansion`,html:`<h1 id="raster-terrain-and-geometry-expansion">Raster, terrain and geometry expansion</h1>
<p>These experimental command-graph contributors keep inputs and results on the GPU. They add
bounded analytical operations and explicit completeness evidence. They have small independent
reference fixtures; they do not yet establish a speed advantage or large-domain production parity.
All outputs are caller-owned, packed graph views. Input/output buffers must be distinct.
Constructors reject views whose element formats disagree with their named ports, including
status leaves. A buffer band's values must match its declared float32, sint32 or uint32
format; validity is uint32. <code>makeGPURasterBand</code> applies the same scalar/validity checks before
borrowing a grid-sized prefix, preserving byte offsets and exact-sized view identities.
Required named ports fail at construction when omitted; optional status words remain optional.
Fractional coverage status accessors are captured once and validated like ordinary fields.
Fractional zonal <code>quantity</code> accepts only <code>'extensive'</code>, <code>'density'</code> or <code>'intensive'</code>. Import
raster contributors from <code>@luma-contributors/analysis/raster-analysis</code>, terrain contributors from
<code>@luma-contributors/analysis/gpu-terrain</code>, and hull/mesh contributors from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p><code>GPURasterRankFilter</code>, <code>GPURasterFillNoData</code> and <code>GPURasterReprojection</code> accept the published
<code>GPURasterBand</code>: either packed buffer storage or a selected channel of a single-mip, single-layer
2D <code>r32float</code>/<code>rgba32float</code>, <code>r32uint</code>/<code>rgba32uint</code>, or <code>r32sint</code>/<code>rgba32sint</code> texture matching
the band's scalar format. Texture extents must equal the input grid (the source grid for
reprojection). Channels are zero-based; single-channel textures require channel zero. Texture
handles must include <code>Texture.SAMPLE</code> usage; <code>Texture.COPY_DST</code> alone is insufficient. Supplied
<code>input.scale</code> and <code>input.offset</code> must remain finite when converted to float32.
The published <code>GPURasterTextureToBuffer</code> adds one graph conversion pass, compares nodata in the
raw selected channel, combines it with the band's optional <code>validity</code> mask, and applies scale
and offset once. These continuous-value operators produce calibrated float32 values and uint32
validity; integer category/label operators retain their separate exact-integer input contracts.
Texture shape, format, channel and mask are validated at construction; graph ownership is checked
before any conversion scratch or nodes are created. Updating texture contents or mask flags and
resubmitting the compiled graph recomputes the result.
Input band metadata and its storage descriptor are captured at construction, including channel,
calibration, nodata and view/mask identities. Declared fields are read by property access, including
inherited and non-enumerable values on both the band and its storage descriptor. Mutating the caller's
descriptors does not change the measurement read by a wired graph; update the captured GPU contents
or rebuild the contributor.
The surface-preparation recipe validates the texture, target graph and caller-provided output
boundary, including each supplied view's format, packing and exact row count, before allocating
default outputs. A rejected texture or invalid output can be corrected and retried on the same
graph with the same recipe ID.</p>
<h2 id="choose-a-task">Choose a task</h2>
<ul>
<li><a href="#morphology-and-surface-preparation">Morphology and surface preparation</a>: fill missing values,
filter, reconstruct, fill holes, thin or measure medial disks (C05, C06, C22, C26).</li>
<li><a href="#costs-and-travel">Costs and travel</a>: directed walking cost (C21).</li>
<li><a href="#hydrology">Hydrology</a>: drainage distances/networks and watershed partitions (C07, C08, C25).</li>
<li><a href="#geometry-and-coverage">Geometry and coverage</a>: fractional quantities, outlines and constrained
triangulation (C04, C10, C24). <a href="#gpurasterreprojection">Reprojection</a> covers C23.</li>
</ul>
<h2 id="operations-and-contracts">Operations and contracts</h2>
<p>The rank filter's optional <code>output.changed</code> is one where a valid result differs from its
calibrated input center, zero for an unchanged or invalid center. Omitting it still computes
the same <code>output.values</code> and <code>output.validity</code>.
Skeleton <code>output.status.iterationCount</code>, when supplied, counts whole thinning rounds, including
the round that confirms no deletion. An isolated center reports one; a solid 3 by 3 block that
thins to its center reports two. Omitting this diagnostic does not change the skeleton.
The required nodata-fill <code>status</code> object may be empty when <code>invalidCount</code> is not needed.
Focal-pair count and status outputs accompany any nonempty subset of float metrics: requesting
only covariance, correlation, slope, intercept, R-squared or residual sum of squares uses the
same paired windows and normalization as requesting every metric. Scalar-ridge strength and
walking-cost iteration/invalid-count diagnostics can likewise be omitted without changing their
required results.</p>
<table>
<thead>
<tr>
<th>Proposal</th>
<th>Public API</th>
<th>Contract and current boundary</th>
</tr>
</thead>
<tbody>
<tr>
<td>C04</td>
<td><code>GPURasterFractionalCoverage</code>, <code>GPURasterFractionalZonalStatistics</code></td>
<td>Triangulates polygons including holes, clips every triangle to affine raster cells, and emits compact <code>(zoneId, cellId, fraction)</code> tuples. Overlapping features retain separate tuples. Coverage candidates are explicitly capped at 4,194,304 zone/cell pairs; positive pairs are compacted in parallel (flag, scan, scatter) in zone-major, cell-ascending order. Weighted aggregation distinguishes extensive cell totals from density/intensive area integrals.</td>
</tr>
<tr>
<td>C05</td>
<td><code>GPURasterFillNoData</code></td>
<td>Disk search of original valid donors, with nearest or all-donor inverse-distance interpolation. Radius 1–256 pixels. Preserves observed calibrated values; returns filled mask, validity and the remaining invalid count in <code>status.invalidCount</code>. The IDW method is <strong>not</strong> GDAL's four-quadrant method.</td>
</tr>
<tr>
<td>C06</td>
<td><code>GPURasterRankFilter</code></td>
<td>Square footprints with radius 0–8. Quantile selects <code>min(floor(q*n),n-1)</code> (upper middle for an even median). Clamp or nodata borders. Missing neighbors propagate by default or can be ignored. Invalid centers stay invalid.</td>
</tr>
<tr>
<td>C07</td>
<td><code>GPUTerrainFlowDistance</code></td>
<td>D8 paths stop at streams or terminal cells. Defaults to planar affine distance; explicit nonnegative transition costs support other units. Cycles, unresolved directions/stream masks, numerical overflow and budget exhaustion remain unresolved.</td>
</tr>
<tr>
<td>C08</td>
<td><code>GPUTerrainStreamNetwork</code></td>
<td>Compact polylines between headwaters, junctions and outlets, with source/target raster cell IDs, vertex offsets, affine cell-center positions and lengths. Valid D8 stream paths only. Reach order is source-cell order. Stream order can be gathered from the source-cell IDs.</td>
</tr>
<tr>
<td>C10</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#hull-construction"><code>GPUConcaveHull</code>, <code>GPUGroupConcaveHull</code></a></td>
<td>Alpha-complex area hulls retain Delaunay triangles by maximum circumradius. Directed boundary edges preserve holes and disconnected components. This is radius-based alpha geometry, not GEOS ratio-based concave hull. Collinear/isolated points emit no area.</td>
</tr>
<tr>
<td>C21</td>
<td><code>GPURasterWalkingCost</code></td>
<td>Directed eight-neighbor movement from elevation and friction. Tobler time or explicitly supplied GRASS-style energy coefficients; nonnegative finite edges only. Whole-grid Jacobi rounds are gated on the GPU and stop once a round changes nothing; the current costs are always published and <code>status.converged</code> tells whether they are final. Required <code>parameters</code> (packed by <code>getGPURasterWalkingCostParameterValues</code>, 16 float32 values) carry the affine, row edges, <code>frictionWeight</code> and GRASS coefficients per frame, so a changed georeference does not recompile. Optional <code>cellSizeMode</code> (<code>'uniform'</code> default, <code>'web-mercator'</code>, <code>'geographic'</code>) converts steps and slopes to WGS84 ground meters per row.</td>
</tr>
<tr>
<td>C22</td>
<td><code>GPURasterReconstruction</code>, <code>GPURasterFillHoles</code></td>
<td>Grayscale geodesic dilation/erosion under a mask. Hole filling reconstructs background from the boundary. <code>connectivity</code> is 4 or 8. Reconstruction defaults to 8 (the 3 x 3 square, the default footprint of <code>skimage.morphology.reconstruction</code> and of the published <code>GPURasterDilation</code>). It defaulted to 4 before 2026-11-10. Hole filling defaults to a 4-connected background (the rule of <code>scipy.ndimage.binary_fill_holes</code>). The current values are always published. <code>status.converged = 0</code> marks an unfinished run, whose hole mask reports unreached background as holes. <code>status.iterationCount</code> includes the verification pass. Fill holes keeps its border flood because published connected-component labeling in luma.gl 10.0.0 clears all labels on exhaustion.</td>
</tr>
<tr>
<td>C23</td>
<td><code>GPURasterReprojection</code></td>
<td>Generates destination centers, applies an explicit inverse <code>CompiledProjection</code>, inverts a nonsingular source affine and samples with nearest, bilinear, Keys cubic or Lanczos-3. Supports rotated grids. One caller-selected source tile; no tile fetching. Same-CRS composition is computed on the host in float64; explicit projections use local float32 or double-single coordinates, subtracting the split source origin before tile-relative float32 sampling. Grids in the same CRS are differenced at their origins in float64, so large projected origins (UTM northings) keep sub-cell accuracy; with an inverse projection, keep <code>destinationGrid</code> in a local frame and set the projection's <code>destinationOrigin</code> near the source grid origin.</td>
</tr>
<tr>
<td>C24</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#constrained-delaunay-triangulation"><code>GPUConstrainedDelaunayTriangulation</code></a></td>
<td>Existing shell/hole triangulation followed by bounded constrained Lawson flips. Boundary edges remain fixed. Per-polygon triangulation validity and Delaunay convergence are separate; exhaustion retains a valid initial/refined mesh with <code>output.status.converged=0</code>.</td>
</tr>
<tr>
<td>C25</td>
<td><code>GPURasterWatershedSegmentation</code></td>
<td>Default <code>'fifo'</code> and opt-in <code>'scikit-image'</code> are marker-controlled priority floods for GPU grids of up to 16,384 cells. <code>'minimum-spanning-forest'</code> uses parallel rooted Boruvka contraction with linear scratch and device-sized domains. All three support four- or eight-neighbor connectivity and fixed markers. See <a href="#watershed-methods">Watershed methods</a> for the plateau rules and parity limits.</td>
</tr>
<tr>
<td>C26</td>
<td><code>GPURasterSkeleton</code>, <code>GPURasterMedialAxis</code></td>
<td>Zhang–Suen thinning is separate from maximal Euclidean disk centers. The thinning is the 1984 algorithm unchanged, so an isolated 2 x 2 block is deleted completely and two-pixel-thick strokes can vanish. Medial axis uses an exact distance transform and an integer lattice-step containment test, with linear storage and dimensions up to 32,768 subject to device storage limits. Exterior pixels are background; radii remain in pixel units. Even-width plateaus can retain multiple centers.</td>
</tr>
</tbody>
</table>
<h2 id="hydrology">Hydrology</h2>
<p>See also <a href="#drainage-outputs">drainage outputs</a>.</p>
<h3 id="watershed-methods">Watershed methods</h3>
<p>Use <code>GPURasterWatershedSegmentation</code> for a direct GPU contributor.
<code>CPURasterWatershedSegmentationOperation</code> and <code>GPURasterWatershedSegmentationOperation</code>
expose the same methods through named graph values and report whether the segmented result converged.</p>
<p>For marked tile cores, use
<a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpurasterwatershedseamevidence"><code>GPURasterWatershedSeamEvidence</code></a> to attach
caller-supplied global marker identities for seam reconciliation.</p>
<p>The default <code>method: 'fifo'</code> and opt-in <code>method: 'scikit-image'</code> order pending cells by the
maximum elevation along their flood path, then by discovery age. Both seed the heap in raster
row-major order. FIFO gives successive ages to the seeds. The scikit-image method gives all
seeds age zero and uses strict binary heap comparisons. Marker values are basin IDs. With
eight-connectivity, the scikit-image method visits orthogonal neighbors first and diagonals
second, in row-major order within each group.</p>
<p>On a flat four-cell row with markers <code>[90, 3, 0, 70]</code>, FIFO gives <code>[90, 3, 3, 70]</code> and the
scikit-image method gives <code>[90, 3, 70, 70]</code>. See the pinned
<a href="https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/segmentation/_watershed_cy.pyx">flood</a>,
<a href="https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/segmentation/heap_watershed.pxi">heap comparator</a>,
and <a href="https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/morphology/_util.py">neighbor order</a>.</p>
<p><code>method: 'scikit-image'</code> matches completed <code>skimage.segmentation.watershed</code> results in
scikit-image 0.26.0 with explicit markers, standard four- or eight-neighbor connectivity,
<code>compactness=0</code>, and <code>watershed_line=False</code>. Use the same valid domain and identical
post-calibration elevations in the normal float32 range or zero. Use marker IDs from <code>1</code>
through <code>0xfffffffd</code> and <code>0</code> for unmarked pixels. Mask invalid pixels and reserved marker words
in the reference input. The CPU twin rounds the scikit-image route's calibration multiply and
add separately to nearest-even float32. WGSL can round differently or fuse those operations,
which can change ties. GPU comparisons can flush subnormals to zero. The CPU FIFO and forest
routes retain float64 arithmetic. See <a href="https://www.w3.org/TR/WGSL/#floating-point-evaluation">WGSL floating-point evaluation</a>.</p>
<p>The direct contributor accepts buffer and sampled-texture bands. Buffer bands require exactly
one value and, when supplied, one validity flag per grid cell. The CPU and GPU graph operation
forms use buffer bands, and labels follow the input raster order.</p>
<p>Both GPU priority floods accept up to 16,384 cells. Each runs in one invocation with
O(N log N) heap work and O(N) queue storage. <code>maximumSteps</code> is a positive integer that bounds
queue pops and defaults to the grid cell count. The GPU caps pops at that count. A drained
queue sets <code>status.converged = 1</code> and <code>status.iterationLimitReached = 0</code>, including domains with
no seeds. Exhaustion with pending work sets <code>status.converged = 0</code> and
<code>status.iterationLimitReached = 1</code>, preserves marker IDs, and assigns <code>0xfffffffe</code> to usable
non-marker cells. Invalid cells, reserved marker barriers and unseeded components in completed
floods have label zero.</p>
<p>For larger domains, select <code>method: 'minimum-spanning-forest'</code>. Grid edges are ordered by
maximum endpoint elevation, then by canonical edge ID: four times the row-major source cell plus
the direction index (right, down-left, down, down-right). Four-connectivity omits diagonal edges.
Signed zero elevations compare equally. Parallel contraction keeps each marker fixed and excludes
invalid pixels and reserved marker words. Unseeded connected components retain label zero.
The static edge order can give plateaus different basin assignments from either priority flood.</p>
<p>The forest method accepts <code>maximumIterations</code> from 1 through 32 on the GPU, defaulting to
<code>ceil(log2(width * height)) + 1</code>. It requires fewer than 2^30 cells and scratch buffers that fit
the device's storage binding limits. <code>maximumSteps</code> applies only to the priority floods.
<code>maximumIterations</code> applies only to the forest. Independent tiles produce independent basin
ownership.</p>
<p>The CPU function and CPU/GPU operation forms honor explicit queue-pop and contraction budgets.
A forest run with contractions pending publishes the same exhaustion flags and unresolved
labels as a priority flood with work pending. For elevations <code>[5, 0, 0]</code> and markers <code>[7, 0, 0]</code>,
one forest round joins cells 1 and 2 and leaves their component unseeded. Two rounds finish
with labels <code>[7, 7, 7]</code>. Without an explicit CPU forest budget, the complete Kruskal solution
retains its existing tie order. The direct and graph operation forms accept <code>converged</code> and
optional <code>iterationLimitReached</code> as the writable status fields.</p>
<p>CPU and GPU watershed operations capture these budgets at construction; changing the original
props object later does not change the operation's budget.
They also capture each band's raw nodata, calibration and logical port names, and every output
name, including inherited and non-enumerable properties. A raw nodata barrier therefore remains
a barrier through either operation form; later nested metadata or output-name edits do not change
the declared operation. Direct GPU contributors capture their budgets, band metadata, storage
and output descriptors too. Both operation forms and the direct contributor copy grid dimensions
and affine coordinates before validation; later caller edits cannot resize a validated raster.
GPU views retain their identities and their contents can still change between runs.
The direct watershed and walking constructors require <code>output.status.converged</code> and validate
all captured status views, including inherited properties: each must hold a <code>uint32</code> word and
must not overlap raster outputs or inputs. Missing or malformed convergence ports are rejected
at construction, before command nodes are generated.
Both CPU and GPU operation forms require non-empty logical output names. Every raster and
status output must have its own name, distinct from all inputs; optional status names may be
omitted but cannot be empty. Validation precedes keyed declarations so a convergence word cannot
silently replace a raster vector with the same name.
CPU forest relabeling compresses shared parent paths, so a long flat row resolves roots once
instead of repeatedly walking the full chain for each cell.</p>
<h3 id="drainage-outputs">Drainage outputs</h3>
<p><code>GPUTerrainFlowDistance</code> returns dense <code>distance</code>, <code>validity</code>, and <code>terminalCells</code>.
<code>0xffffffff</code> is invalid; <code>0xfffffffe</code> is unresolved. <code>maximumSteps</code> defaults to the cell count.
A resolved stream cell has distance zero. If no streams are supplied, outlets/pits stop the path.
Distances use the full affine's planar lengths; geographic and Mercator physical corrections are
not implicit.</p>
<p><code>GPUTerrainStreamNetwork</code> takes <code>flowDirections</code>, <code>streams</code> and the same grid. Allocate
<code>sourceCells</code>, <code>targetCells</code>, <code>lengths</code> to a reach capacity, <code>vertexOffsets</code> to capacity plus one,
and <code>positions</code> to a separate vertex capacity. It returns scalar reach/vertex counts, <code>status.overflow</code> and
unresolved-cell count. Junction cells appear in every incident polyline. Isolated stream cells have
no line reach. Cycles and paths crossing unknown directions or stream status are omitted with
unresolved evidence. Cross-tile drainage and branching D-infinity/MFD are not implied.</p>
<h2 id="morphology-and-surface-preparation">Morphology and surface preparation</h2>
<p>See <a href="#preparing-continuous-surfaces">preparing continuous surfaces</a> for a fill example.</p>
<h3 id="gpurastersuperpixels"><code>GPURasterSuperpixels</code></h3>
<p>Add <code>new GPURasterSuperpixels({grid, bands, seedSpacing, parameters, output})</code> to a GPU command
graph. Supply one to four packed float32 feature bands on a single grid of at most 4,194,304
cells, subject to device storage and dispatch limits. Use identity band calibration and supply
features in their intended distance units. The contributor consumes the features as supplied,
without resampling, normalization or RGB-to-Lab conversion. A cell participates when every band
has a usable value. Optional uint32 band validity, raw nodata, nonfinite values and magnitudes
above 2^50 can exclude cells. Outputs use row-major source order, and the source affine places
the result. Spatial distance uses column and row indices in pixel units.</p>
<p>Allocate a float32 <code>GPUParameterBuffer</code> with <code>GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH</code> words.
Write <code>getGPURasterSuperpixelsParameterValues({compactness, noDataValues})</code> and pass the imported
view as <code>parameters</code>. The nine words hold compactness followed by four <code>[hasNoData, noDataValue]</code>
pairs in band order. Use the packed sentinels and leave <code>bands[].noDataValue</code> unset. An undefined
or NaN sentinel disables that band's raw comparison. Compactness accepts zero or a positive
float32 in [2^-58, 2^50]. The squared distance adds squared Euclidean feature distance to
<code>(compactness / seedSpacing)^2</code> times squared pixel-index distance. Feature, validity and parameter
contents can change on replay. Grid and view layouts, spacing, connectivity and budgets are fixed
at construction.</p>
<p><code>seedSpacing</code> is an integer from 1 to 32. Seeds start at offset <code>floor(seedSpacing / 2)</code> on both
axes in tiles anchored at row and column zero. Ragged tiles clamp the offset to their last cell.
The seed feature vector comes from that cell and starts at zero when the cell is missing. Each
cell searches its home tile and adjacent tiles. Equal distances select the lowest row-major seed
ID. Centroids take the arithmetic mean of assigned positions and features. The feature reduction
uses fixed-order float32 sums of deviations from the first assigned cell to preserve constant
bands. Near ties can differ across backends or from a float64 reference. Empty clusters keep their
previous centroids. Clustering stabilizes when an assignment round leaves every label unchanged.</p>
<p>With <code>connectivity: 4</code> (default), each four-connected equal-seed group receives its minimum
row-major cell index. With <code>connectivity: 'none'</code>, valid cells retain their zero-based seed IDs,
which can span disconnected groups. Missing cells have label <code>0xffffffff</code> and validity zero.
Label zero is valid when validity is one. <code>maximumIterations</code> defaults to 10, and
<code>maximumConnectivityIterations</code> defaults to 32 and applies only with <code>connectivity: 4</code>. Each
budget accepts integers from 1 to 64.</p>
<p>Allocate distinct source-sized uint32 views in <code>output.labels</code> and <code>output.validity</code> and one-row
uint32 views for each <code>output.status</code> field. Co-bound outputs require disjoint aligned bindings.
Output buffers must be disjoint from input buffers.</p>
<ul>
<li><code>iterationCount</code> totals the executed clustering and connectivity rounds.</li>
<li><code>converged</code> and <code>complete</code> are one when every selected stage stabilizes.</li>
<li><code>iterationLimitReached</code> is one if either selected stage exhausts its budget before stabilizing.
Clustering publishes the last assignments. Connectivity publishes the four-connected groups
joined so far. Each join uses a real edge between roots from an immutable parent snapshot.
Pointer doubling resolves the minimum-cell labels after the last join.</li>
<li><code>approximation</code> is one for the bounded seed-tile search. Invalid runtime compactness skips both
stages, marks all cells missing and clears all five status words.</li>
</ul>
<p>The comparison fixture pairs a 6 × 6 grayscale raster in [0, 1] with step 3, zero initial seed
features and connectivity postprocessing disabled. The specs use a versioned scikit-image 0.26.0
fixture and an independent implementation. The hand-derived boundaries are column 1 at compactness
0.25 and column 3 at compactness 2.0. The fixture generator is
<code>modules/analysis/test/gpu-raster/superpixels/generate-scikit-image-superpixels.py</code>.</p>
<h4 id="seeded-class-refinement">Seeded class refinement</h4>
<p>Supply both <code>refinement</code> and <code>output.refinement</code> with <code>connectivity: 4</code> (the default).
The views follow the source affine and row-major cell order. Set <code>refinement.classCount</code>
to an integer from 1 through 8 and <code>refinement.maximumIterations</code> to an integer from 0
through 64 (default 32). Class count, round budget, connectivity and view layouts are
fixed at construction. The contributor reads seed and affinity contents on each submission.</p>
<p><code>refinement.seeds</code> is a source-sized packed <code>uint32</code> view. Use zero-based class IDs
less than <code>classCount</code> and <code>0xffffffff</code> for unseeded cells. Any valid cell in a region
can seed it. A region with a consistent seed class is clamped to that class for the
whole run. Conflicting or out-of-range seeds leave their region unresolved and block
propagation. The contributor ignores seeds in missing cells.</p>
<p><code>refinement.weights</code> is a source-sized packed <code>float32x2</code> view. Each cell supplies its
right and down face affinities in that order. A face between valid cells in different
regions has the same affinity in both directions. Both signed zeros disable the face.
Negative and nonfinite affinities on these faces are rejected and counted by the
owning cell. Faces off the grid, within one region or touching missing cells are ignored.</p>
<p>An unseeded region takes the class with the unique strongest path from a clamped seed.
A path starts in a consistently seeded region, and every subsequent region must be
unseeded. Path strength is the smallest affinity along the path. For each class the
contributor keeps the maximum strength across paths, so parallel faces combine by
maximum. Each round offers the minimum of the last committed source strength and
the face affinity, retaining the maximum of all offers and the previous strength.
An unseeded tied region can relay all its class strengths. Comparing the accepted
float32 encodings as unsigned integers preserves exact ties.</p>
<p>Provide three caller-owned, source-sized packed <code>uint32</code> views in <code>output.refinement</code>.
<code>classLabels</code> holds the assigned class or <code>0xffffffff</code>, and <code>validity</code> is one wherever
a class was assigned, including provisional winners at exhaustion. <code>diagnostics</code> uses
<code>GPU_RASTER_SUPERPIXEL_CLASS_DIAGNOSTICS</code>, exported from
<code>@luma-contributors/analysis/raster-analysis</code>.</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>missing</code> (0)</td>
<td>Missing source cell.</td>
</tr>
<tr>
<td><code>classified</code> (1)</td>
<td>Assigned class.</td>
</tr>
<tr>
<td><code>noSeedPath</code> (2)</td>
<td>No path from a seed has been found within the executed rounds.</td>
</tr>
<tr>
<td><code>tied</code> (3)</td>
<td>Multiple classes share the highest positive strength.</td>
</tr>
<tr>
<td><code>conflictingSeeds</code> (4)</td>
<td>The region has multiple in-range seed classes.</td>
</tr>
<tr>
<td><code>invalidSeed</code> (5)</td>
<td>The region has an out-of-range seed class.</td>
</tr>
</tbody>
</table>
<p>Each <code>output.refinement.status</code> field uses a one-row packed <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Propagation rounds executed, including the confirming round when one runs.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when a round makes no changes on the current partition.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a usable source reaches the budget without a confirming round. A zero budget publishes seed classifications and reports exhaustion.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the SLIC partition is complete, propagation has converged, and both counts below are zero.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Number of valid regions without an assigned class.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of valid cells with an out-of-range seed or at least one rejected owned face. Each such cell counts once.</td>
</tr>
</tbody>
</table>
<p>At exhaustion the class outputs describe the last committed round. Refinement can
use a partial connected SLIC partition, with <code>complete</code> set to zero. Invalid runtime
compactness yields missing class labels, zero class validity, <code>missing</code> diagnostics
and zero refinement status words. The SLIC labels, validity and status are published
in their original views.</p>
<p>The 4,194,304-cell cap and device limits apply. Refinement adds two cell-by-class
<code>uint32</code> scratch planes and two two-word-per-cell <code>uint32</code> planes. Both diagnostic
reductions reuse one cell-sized flag plane. Use disjoint writable views with disjoint
aligned bindings within each group of co-bound outputs.</p>
<p>{/* lens:GPURasterSuperpixels */}</p>
<p>{/* parameters: GPURasterSuperpixels generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurastersuperpixels-parameters"><code>GPURasterSuperpixels</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSuperpixels</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSuperpixelsParameterValues(parameters)</code>, writes <code>GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSuperpixelsParameterValues</code>:</p>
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
<td><code>compactness</code></td>
<td><code>number</code></td>
<td>Spatial weight is (compactness / seedSpacing)^2. Accepts zero or [2^-58, 2^50].</td>
</tr>
<tr>
<td><code>noDataValues</code> (optional)</td>
<td><code>readonly (number)[]</code></td>
<td>Raw nodata sentinels in band order. Missing entries and NaN disable sentinel comparison.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="preparing-continuous-surfaces">Preparing continuous surfaces</h3>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFillNoData} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevationBand</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'input'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> preparedValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> preparedValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> filled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'filled'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFillNoData>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'invalidCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> preparation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFillNoData</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: elevationBand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nearest'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values: preparedValues, validity: preparedValidity, filled, status: {invalidCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(preparation);</span></span></code></pre>
<h3 id="choose-a-neighborhood-statistic">Choose a neighborhood statistic</h3>
<table>
<thead>
<tr>
<th>Task</th>
<th>Public import entry and class</th>
<th>Radius in source pixels</th>
<th>Missing center and physical edge</th>
</tr>
</thead>
<tbody>
<tr>
<td>Moving mean, sum, extrema, population standard deviation</td>
<td><code>GPUFocalStatistics</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code></td>
<td>Compiled <code>maximumRadius</code> (0–64); per-frame <code>radius</code> in <code>getGPUFocalStatisticsParameterValues</code>, clamped to that cap</td>
<td>Clips the window and skips invalid neighbors; fills a missing center unless per-frame <code>propagateCenterNoData</code> is true.</td>
</tr>
<tr>
<td>Covariance, correlation, regression</td>
<td><code>GPURasterFocalPairs</code> from <code>@luma-contributors/analysis/raster-analysis</code></td>
<td>Compiled <code>radius</code> (0–8)</td>
<td>Default clipped jointly valid pairs; compiled <code>propagateCenterNoData</code> defaults to false. See <a href="/luma-contributors/docs/api/gpu-raster/focal-pairs#missing-pairs-and-borders">paired focal statistics</a>.</td>
</tr>
<tr>
<td>Rank or median</td>
<td><code>GPURasterRankFilter</code> from <code>@luma-contributors/analysis/raster-analysis</code></td>
<td>Compiled <code>radius</code> (0–8)</td>
<td>Default clamp at physical edges; a missing center stays invalid even with <code>noDataPolicy: 'ignore'</code>.</td>
</tr>
</tbody>
</table>
<p>For <code>[1, NaN, 3]</code> at radius 1, the ordinary moving mean at the center is <code>(1 + 3) / 2 = 2</code>
when center propagation is disabled. With response <code>[2, NaN, 6]</code>, paired statistics use the two
surviving positions: center sample covariance <code>4</code>, slope <code>2</code>, paired count <code>2</code>. Rank filtering
keeps that center invalid (NaN and validity 0). These policies differ even on the same footprint.</p>
<p>At internal tile boundaries, expand the source by each contributor's advertised <code>requiredHalo</code>
(<code>maximumRadius</code> for ordinary moving statistics, <code>radius</code> for paired statistics and rank).
Execute on the expanded grid and crop back to the core before stitching outputs or accumulating
counts. Physical-edge border policies do not replace the halo at an internal boundary.</p>
<p>Rank filtering accepts <code>'propagate'</code> or <code>'ignore'</code>. Reprojection accepts <code>'propagate'</code> or
<code>'renormalize'</code>. Propagation makes a result nodata when a participating sample is missing.
Renormalization redistributes the remaining interpolation weights. Reprojection methods are
<code>'nearest'</code> and <code>'bilinear'</code>; fill methods are <code>'nearest'</code>, <code>'inverse-distance'</code> and
<code>'gdal-four-quadrant'</code>. Unknown option strings must be rejected rather than selecting a
default; consult the installed method type before copying settings between these operations.</p>
<p>All-donor interpolation never uses a newly filled cell as a donor. A tile requires a halo at least
<code>maximumDistance</code> wide to match the full-domain result on its core. Rank filtering requires its
radius as a halo. These contributors do not assemble tiles or suppress halo counts automatically.
Filling nodata and hydrological depression filling remain different operations. The surface
preparation recipe exposes provenance through both stages.</p>
<h3 id="exact-medial-disk-containment">Exact medial disk containment</h3>
<p><code>GPURasterMedialAxis</code> composes the exact banded distance transform with one candidate check per
pixel. Given a nearest background pixel, any disk containing the current pixel's disk must lie on
the ray directly away from that background pixel. The first lattice point along that ray suffices
to decide containment using integer squared distances. This removes both dense all-pairs searches.</p>
<p>Containment follows the mathematical Euclidean-disk definition, correcting previous float32
comparisons at tangent disks. Output radii are correctly rounded float32 values. The grid affine
does not rescale pixel-unit distances. This operation does not perform thinning and does not
promise a one-pixel-wide or topology-preserving skeleton. Storage is linear in cell count, but the
distance-transform scratch still needs to fit device limits; the dimension bound alone is not a
memory or throughput guarantee.</p>
<h3 id="gpurasterskeletonnetwork"><code>GPURasterSkeletonNetwork</code></h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>. A buffer-backed <code>uint32</code> raster band
provides one value per cell. A nonzero sample is foreground when it passes the optional validity
and nodata filters.</p>
<p>Pack the ten float32 words with
<code>getGPURasterSkeletonNetworkParameterValues({grid, cellSizeMode, spatialContext, localOrigin, minimumSpurLength})</code>.
Create a <code>GPUParameterBuffer&#x3C;'float32'></code> from them and pass its imported view as <code>parameters</code>.
The raster affine maps area-pixel centres at <code>column + 0.5, row + 0.5</code> and point-pixel centres
at <code>column, row</code>. Row order follows the affine. The packer subtracts <code>localOrigin</code> in float64
before packing the placement. Choose a nearby origin if the float32 placement fails the
quarter-cell precision check. Both node positions and vertices are relative to this origin
in the declared affine frame. Add it back in float64 for coordinates in that frame. If the
frame itself uses relative storage, also add its storage origin for absolute CRS coordinates.</p>
<p>For nodata filtering, use a one-word <code>GPUParameterBuffer&#x3C;'uint32'></code> initialized with
<code>getGPURasterSkeletonNetworkUint32ParameterValues(input.noDataValue)</code> and pass its imported
view as <code>uint32Parameters</code>. With this view present, its word is the authoritative sentinel.
The exact <code>input.noDataValue</code> metadata, when declared, requires the view and supplies the
initial value for the caller to pack. Zero disables nodata filtering. Repack either parameter
buffer on replay with the same grid dimensions, pixel interpretation, cell size mode, spatial
context, output origin, and port shapes. Call <code>graph.add(new GPURasterSkeletonNetwork(props))</code>
before compiling and submitting the graph. Destroy the compiled graph before destroying
application-owned buffers.</p>
<p><code>GPURasterSkeleton</code> performs Zhang–Suen thinning. Its diagonal, border and small-stroke
behaviour carries through to the network. In the result, all eight immediate foreground
neighbours contribute to a cell's degree, including diagonal contacts at right-angle corners.
An endpoint has one neighbour. A junction has at least three. The contributor merges connected
junction cells into one node at their minimum row-major index. A cycle made only of degree-two
cells gets a node at its minimum cell and one closed self-edge. The result retains isolated nodes
and orders nodes by representative index. The smaller attachment arc determines each edge's
orientation and order, using row-major cell and clockwise direction starting north as the key.
Parallel edges and self-edges can occur.</p>
<p>Each edge follows the original cell centres between its attachment cells. A junction's
attachment and representative can be distinct. Edge lengths are attachment-to-attachment
costs for the contracted graph, which assigns zero travel cost inside a junction cluster.
The <code>uniform</code> mode sums affine step lengths, including shear and rotation. The <code>web-mercator</code>
(EPSG:3857) and <code>geographic</code> (WGS84 longitude/latitude degrees) modes use WGS84 scale at each
step midpoint. Geographic cell centres must be within latitude ±90°. These two modes require an
axis-aligned affine, publish approximate ground metres and set <code>output.status.approximation</code>.
Any supplied ground-mode CRS declarations must identify EPSG:3857 for Web Mercator or
EPSG:4326/OGC:CRS84 for geographic longitude/latitude. WKT and PROJJSON declarations need
a compatible top-level authority identifier. An east/north EPSG:3857 frame may declare
an origin-relative northing. The packer restores that origin for metric scaling and keeps
an independent northing parameter so local output placement has no effect on lengths.</p>
<p>A pruning round discards every edge strictly shorter than <code>minimumSpurLength</code> with one
degree-one end and another end of degree greater than one. The threshold uses the same units
as the edge lengths. Degree counts self-edges twice. A standalone edge with two degree-one
endpoints stays even below the threshold. Pruning removes nodes that lose their final edge and
retains nodes that were isolated before pruning. Surviving junction nodes keep their identities
even if their degree falls to two. The threshold defaults to zero.
<code>maximumIterations</code> defaults to 8 and can be 0 through 64. The final probe reports
whether another removal round would change the result. <code>maximumThinningIterations</code>
defaults to 64 and can be 1 through 1,024.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>nodes.positions</code></td>
<td><code>float32x2</code>, one row per node capacity</td>
</tr>
<tr>
<td><code>edges.endpoints</code></td>
<td><code>uint32x2</code>, indices into the published node prefix</td>
</tr>
<tr>
<td><code>edges.polylineOffsets</code></td>
<td><code>uint32</code>, edge capacity plus one, starting at zero and ending at the published vertex count</td>
</tr>
<tr>
<td><code>edges.vertices</code></td>
<td><code>float32x2</code>, packed polyline vertices, including both attachments</td>
</tr>
<tr>
<td><code>edges.lengths</code></td>
<td><code>float32</code>, one attachment-to-attachment cost per edge capacity</td>
</tr>
<tr>
<td><code>edges.sourceFeatureRows</code></td>
<td><code>uint32</code>, input row-major cell of the canonical start attachment per edge</td>
</tr>
<tr>
<td><code>edges.endAttachmentCells</code></td>
<td><code>uint32</code>, input row-major cell of the canonical end attachment per edge</td>
</tr>
<tr>
<td><code>nodes.status</code>, <code>edges.status</code></td>
<td>Scalar <code>uint32</code> views for <code>count</code>, <code>requiredCount</code> and <code>overflow</code>. Edges also publish <code>vertexCount</code> and <code>requiredVertexCount</code></td>
</tr>
<tr>
<td><code>status</code></td>
<td>Scalar <code>uint32</code> views for <code>complete</code>, <code>converged</code>, <code>iterationCount</code>, <code>iterationLimitReached</code> and <code>approximation</code></td>
</tr>
</tbody>
</table>
<p>The live edge prefix ends before the first edge that would reference an omitted node,
overflow edge capacity or split a polyline at vertex capacity. Required counts describe
the current post-pruning result before truncation. Read the published prefixes and the
terminal offset. If thinning exhausts its budget, the graph describes the current skeleton.
If component labels fail to stabilize, the result is empty. If pruning exhausts its budget,
the current edges are published. Every such case clears <code>converged</code> and sets
<code>iterationLimitReached</code>. <code>iterationCount</code> counts executed pruning rounds, excluding the final
probe. <code>complete</code> requires convergence and capacity for the full result.</p>
<h4 id="routing-and-accessibility">Routing and accessibility</h4>
<p>Check <code>output.status.complete</code> before building a full-network topology. Read the live
node and edge prefixes. Skip routing when the live node count is zero. For routing on the
contracted graph, group the two directed copies of each undirected edge by source node.
Emit <code>offsets</code> with exactly <code>nodeCount + 1</code> uint32 rows, <code>neighbors</code> with one uint32
target per directed slot, and <code>weights</code> with the aligned float32 attachment costs. Each
row's slots occupy <code>[offsets[node], offsets[node + 1])</code>. Keep both copies of a self-edge
for undirected degree semantics, or omit it for shortest-path routing with nonnegative
costs. Parallel edges can stay in network CSR. Set optional <code>nodePositions</code> from the live
node prefix in the same coordinate frame as downstream queries. Pass the resulting
<code>GPUNetworkTopology</code> to <code>GPUNetworkCostMatrix</code>. Feed its costs and convergence certificate
to <code>GPUNetworkAccessibility</code> as <code>costs</code> and <code>costsComplete</code>.</p>
<p>For travel measured along the skeleton, preserve each directed edge's entry and exit cells
from <code>sourceFeatureRows</code> and <code>endAttachmentCells</code>, swapping them for the reverse copy. Recover
junction cells from the same thinned mask (same input filters and thinning budget) and retain
their eight-neighbour links as connector arcs between the attachments. Use the expanded
junction graph for routing when connector costs can change the chosen path. For a fixed
route, insert the connector path between consecutive attachment cells before measuring its
distance. On the unit-grid plus fixture the contracted west-to-east cost is 6. The junction
path <code>39 → 40 → 41</code> contributes two more units, so the reconstructed route measures 8.</p>
<h4 id="known-limits">Known limits</h4>
<p>The grid is limited to 262,144 cells. Junction and foreground component labelling each have a
64-round budget. Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel-wide
strokes. The parameter packer and constructor refuse an affine whose conservative upper bound
on a single ground-step component exceeds 2^126. This keeps large divisors within WGSL's float32
division accuracy range. Repacking a per-frame affine applies the same check.</p>
<p>{/* lens:GPURasterSkeletonNetwork */}</p>
<p>{/* parameters: GPURasterSkeletonNetwork generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterskeletonnetwork-parameters"><code>GPURasterSkeletonNetwork</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSkeletonNetwork</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSkeletonNetworkParameterValues(options)</code>, writes the <code>float32</code> parameter view.</li>
<li>Packer: <code>getGPURasterSkeletonNetworkUint32ParameterValues(noDataValue?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>noDataValue</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSkeletonNetworkParameterValues</code>:</p>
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
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>-</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>-</td>
</tr>
<tr>
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>-</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Additional float64 origin subtracted from the affine in its declared frame. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>minimumSpurLength</code> (optional)</td>
<td><code>number</code></td>
<td>Remove terminal branches shorter than this value. Zero disables pruning.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="prepare-and-stitch-road-tiles">Prepare and stitch road tiles</h2>
<h3 id="gpuroadtilepreparation"><code>GPURoadTilePreparation</code></h3>
<p>Add <code>GPURoadTilePreparation</code> from <code>@luma-contributors/analysis/raster-analysis</code> to the graph.
Supply resident probability tile cores with half-open <code>pixelBounds</code> in a shared overview-level
pixel lattice. Cores at one <code>grade</code> must be disjoint. Different grades may overlap and are
prepared independently. The default grade is zero. Each core supplies a packed float32 band with
optional validity, no-data, scale and offset. Supplied calibration values must be finite.
Invalid, missing, nonfinite and out-of-range calibrated samples are missing observations.</p>
<p>Hysteresis propagates strong seeds through valid weak cells with eight-neighbour connectivity.
Within a grade it follows paths across side and corner seams for up to <code>maximumIterations</code>
rounds, including chains longer than the morphology halo. Nearby same-grade cores share a
dense window when within the closing dependency distance. Square closing uses a two-pass halo
of twice <code>closingRadius</code>, clipped at the dataset edges. Unowned cells are missing, invalid
neighbours are skipped, and missing centres remain missing. Radius zero bypasses closing.</p>
<p>Supply <code>output.tiles</code> in input order. Allocate three exact core-sized packed uint32 views per
tile. <code>hysteresis</code> is the pre-closing mask, <code>values</code> is the closed mask, and <code>validity</code> is
their shared observation validity. Keep each tile's validity in a separate physical buffer
from its masks. Use one graph import handle for distinct writable views of a shared buffer.</p>
<p>Allocate one packed uint32 word per <code>output.status</code> field. <code>validity</code> certifies the threshold
pair, <code>converged</code> reports stabilization across all windows, and <code>complete</code> certifies the masks.
<code>iterationCount</code> is the maximum executed round count across the windows, including a fixed-point
verification round when needed. On exhaustion, <code>iterationLimitReached</code> is set and <code>complete</code> is
cleared. Closing uses all seeds and weak cells reached so far. An invalid threshold pair clears
both masks and the validity, completion, convergence and limit flags. Observation validity is
still available. Probability, source validity and threshold contents may change on replay.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Accepted range or required capacity</th>
</tr>
</thead>
<tbody>
<tr>
<td>Cores</td>
<td>1 to 64, counting grades separately.</td>
</tr>
<tr>
<td>Dense window area</td>
<td>At most 262,144 cells summed across all padded windows, including holes and separate grades.</td>
</tr>
<tr>
<td>Overview grid cell count</td>
<td>1 to 4,294,967,295.</td>
</tr>
<tr>
<td><code>grade</code></td>
<td>0 to 4,294,967,294, default 0.</td>
</tr>
<tr>
<td><code>thresholds</code></td>
<td>Two float32 words with <code>0 &#x3C;= lowThreshold &#x3C;= highThreshold &#x3C;= 1</code>, both inclusive.</td>
</tr>
<tr>
<td><code>closingRadius</code></td>
<td>0 to 8 pixels, default 1.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>1 to 1,024 propagation rounds per window, default 64.</td>
</tr>
</tbody>
</table>
<p>WebGPU requires at least seven storage buffers per shader stage and 8 × 8 workgroup support.
Aggregate graph command, device dispatch and binding limits apply. Larger dense windows need
a different tile reconciliation strategy.</p>
<h3 id="gpuroadendpointstitching"><code>GPURoadEndpointStitching</code></h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>. Give each halo-free tile half-open
global pixel bounds and the <code>outputs</code> from <code>addRoadExtractionRecipe</code> as its <code>network</code>. Use
one affine lattice, pixel interpretation, spatial context, local origin and distance mode across
all tiles. The tile-wide <code>grade</code> defaults to zero and accepts integers through 4,294,967,294.
Tile bounds within one grade must be disjoint. Bounds on different grades can overlap at the
same global cells. Supply separate extractions for different grades.</p>
<p>A touching same-grade component is retraced when every tile supplies <code>stitchingMask</code> and the
component has no explicit attachment maps. Cells retain their global indices. The joined mask
is thinned and its edges and junctions traced again, including branches into the interiors of
local edges and across corner seams. The retrace contracts junction cells and excludes travel
inside those junctions from edge lengths. Zhang–Suen thinning can erase isolated 2 × 2 blocks
and some two-pixel strokes. A single-tile invocation preserves the original CSR words.</p>
<p>For direct links, supply a packed <code>uint32</code> <code>attachmentNodes</code> view with one value per tile cell.
At the border, each value is a live tile-local node row or <code>0xffffffff</code> for no attachment.
Interior values are ignored. An explicit map selects direct linking throughout its touching
same-grade component. Direct linking retains the local edges and adds one affine step per
linked eight-neighbour border-cell pair. If either side of a direct seam lacks a map, the
stitcher uses the available local skeleton attachment IDs and sets <code>complete = 0</code>.</p>
<p>Call <code>getGPURoadEndpointStitchingCapacity(grid, tiles)</code> before allocating the output views.
Use <code>nodeCapacity</code> rows for <code>topology.nodePositions</code>, <code>nodeCapacity + 1</code> for
<code>topology.offsets</code>, and <code>2 * edgeCapacity</code> for both <code>topology.neighbors</code> and <code>topology.weights</code>.
Supply one-row <code>uint32</code> views for <code>nodes.status.count</code>, <code>pieces.status.count</code> and all
<code>status</code> fields. Pack the global affine and spur length into <code>parameters</code>. Add the contributor
with <code>graph.add(stitching)</code>. Its <code>outputTopology</code> can feed <code>addRoadExtractionCostMatrix</code>
with the live node count and build status.</p>
<p>The node count and <code>status.count</code> delimit the live CSR prefixes. The directed CSR stores both
directions for ordinary edges and one slot for a self-edge. <code>pieces.status.count</code> counts live
undirected edges. <code>complete</code> accounts for source evidence, capacity and retrace convergence.
<code>overflow</code> reports capacity loss. <code>inputIncomplete</code> reports incomplete extraction, missing
seam evidence or malformed live input. <code>converged</code> and <code>iterationLimitReached</code> report the
retrace outcome. <code>uncertainCount</code> is zero. Uniform weights use affine units. Geographic and
Web Mercator modes use approximate latitude-scaled ground metres and set <code>approximation</code>.
Those modes require axis-aligned affines and ground-step components bounded by 2^126.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Accepted range or required capacity</th>
</tr>
</thead>
<tbody>
<tr>
<td>Tile count</td>
<td>1 to 64.</td>
</tr>
<tr>
<td>Total tile cells</td>
<td>Up to 1,048,576, counting each grade's tiles separately.</td>
</tr>
<tr>
<td>Planned undirected edges</td>
<td>Up to 1,048,576 local, retraced and candidate seam edges.</td>
</tr>
<tr>
<td>Retracing window</td>
<td>Up to 262,144 cells per component, including gaps in its bounding rectangle.</td>
</tr>
<tr>
<td>Global grid cell count</td>
<td>1 to 4,294,967,295.</td>
</tr>
<tr>
<td><code>maximumThinningIterations</code></td>
<td>1 to 1,024 per retraced component, default 64.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>0 to 64 spur-pruning rounds per retraced component, default 8.</td>
</tr>
</tbody>
</table>
<p>WebGPU with at least eight storage bindings per shader stage is required. Shared device
binding, command budget and affine precision limits apply. Tile order determines dense node
order, with a retraced component placed at its earliest input tile. View contents can change
on replay. For bounded cross-tile hysteresis and closing, use
<a href="#gpuroadtilepreparation"><code>GPURoadTilePreparation</code></a> then
<a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#addpreparedroadextractionrecipe"><code>addPreparedRoadExtractionRecipe</code></a>, and pass the latter's
<code>outputs</code> as the tile's <code>network</code>. Grade inference and travel restrictions require
application work.</p>
<h2 id="geometry-and-coverage">Geometry and coverage</h2>
<p>Use a common local frame for coverage geometry and its raster. The versioned parameter packet
retains the absolute Y placement for ground-area calculations:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPURasterFractionalCoverageParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> absoluteGrid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, affine: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], pixelInterpretation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localOrigin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> originalVertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float64Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000.75</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4_600_000.75</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localVertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(originalVertices, (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localOrigin[index </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">%</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sharedParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterFractionalCoverageParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(absoluteGrid, {localOrigin});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sharedStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'shared-coverage-area-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: sharedParameters</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sharedView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sharedStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload localVertices as part of the four-level polygon geometry; Y remains .25 and .75.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both coverage and area consumers: grid: absoluteGrid, parameters: sharedView.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Ground-area statistics: cellSizeMode: 'web-mercator' for this meter-coordinate example.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Destroy sharedStorage after its compiled graph is destroyed.</span></span></code></pre>
<p>See also <a href="#group-outlines-and-recipes">group outlines and recipes</a>.</p>
<h3 id="fractional-quantities">Fractional quantities</h3>
<p><code>GPURasterFractionalCoverage</code> accepts <code>grid</code> and <code>zones</code> using the shared four-level polygon
layout. Allocate <code>zoneIds</code>, <code>cellIds</code>, and <code>fractions</code> with a common tuple capacity, plus scalar
<code>status.count</code>, <code>status.requiredCount</code>, <code>status.overflow</code>, optional <code>status.candidateOverflow</code>, and
per-feature <code>zoneValidity</code>. A failed polygon triangulation invalidates its feature; that feature
contributes no tuples. On final tuple-capacity overflow, <code>requiredCount</code> counts positive tuples:
increase the tuple capacity to that count and rerun. On indexed candidate exhaustion,
<code>candidateOverflow = 1</code>, <code>requiredCount = 0xffffffff</code>, and <code>overflow</code> may remain zero. Increase
the candidate budget and rerun <strong>before interpreting requiredCount as a tuple allocation size</strong>.
The sentinel is not a request for a 0xffffffff-row tuple buffer. Keep the two overflow flags separate.
A vertex whose pixel coordinate is
within <code>min(1e-5, 4 * 2^-23 * max(|k|, 1))</code> pixels of a cell boundary is placed on that boundary:
integers for area grids, half-integers for point grids. This removes boundary slivers only when
the inverse-affine error is within that cap. Decimal cells can exceed the cap even with zero
origin: at width 0.3, <code>[39.3, 39.6]</code> can leave about 1.53e-5 coverage in column 130 beside the
intended column 131. Every positive sliver occupies a tuple and can exhaust an otherwise exact
tuple capacity; allocate spare tuple capacity, checking candidateOverflow before requiredCount/overflow. Device division can
change these tiny supports. The exact identity
affine <code>[1, 0, 0, 0, 1, 0]</code> bypasses snapping, preserving all representable subpixel coordinates.
For other affines, snapping compares displacement from the nearest lattice point and moves a
vertex by at most 1e-5 pixel per axis, independently of pixel index. Clipping uses cell-local
coordinates. The snap cannot
absorb rounding already lost at upload. Subtract a common origin from original binary64 polygon
vertices <strong>before</strong> constructing a Float32Array, and use the same relative origin in coverage
parameters. At northing 4,600,000, absolute <code>.25</code>/<code>.75</code> offsets round to 0/1 in float32;
subtracting first preserves the half-cell strip. Pack with
<code>getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})</code> and give the same
ten-word view to clipping and area consumers. Words 0–6 hold
<code>[relativeOriginX, relativeOriginY, a, b, d, e, determinant]</code>; word 7 remains ignored legacy
padding, word 8 is the layout discriminator <code>2</code>, and word 9 restores absolute Y. Clipping
inverts the actual packed axes, using integer significand products where cancellation would erase
the determinant or a numerator. Normal significands and separate binary exponents keep division
finite when the determinant is subnormal and its reciprocal would overflow. Word 6 remains the separately consumed original-grid area metadata.
The no-options packer returns eight words when it allocates the destination. In a caller-provided
destination it also zeros any present extension words at indices 8 and 9 to clear version-2
metadata. Words at index 10 and above retain their previous values. Repacking either layout moves
the georeference without recompiling when dimensions and pixel interpretation stay fixed.
Public coverage and patch-metrics packets retain the signed physical determinant of the original
affine in word 6. Clipping inverts the packed axes independently. The analysis-core resolver's
coordinate packet instead carries its packed-axes determinant and exposes <code>affineDeterminant</code>
separately.
The website coverage runs distinguish pending readback, incomplete polygon coverage and a valid
empty intersection. Pending/incomplete readouts show that state and clear the highlighted support;
only complete coverage may display zero cells and zero area.</p>
<p><code>GPURasterFractionalZonalStatistics</code> consumes those views, a calibrated band, <code>zoneCount</code>, and
<code>quantity</code>. It returns <code>totals</code>, coverage-weighted raw-value <code>mean</code>, <code>coveredArea</code>, <code>validArea</code>,
and <code>validity</code>. Extensive cell totals use <code>value * fraction</code>; density and intensive integrals use
<code>value * fraction * cellArea</code>. Missing values reduce observed area and remain unknown.
Means divide the value/fraction sum by observed fractions. Empty or wholly unobserved zones have
invalid totals/means; covered/observed areas remain available. Incomplete coverage invalidates all
aggregates. The default <code>cellSizeMode: 'uniform'</code> uses source-coordinate units squared.
The scalar input can be a packed buffer band or supported sampled-texture band. Raw nodata
and mask are tested before calibration; scale/offset are applied exactly once to continuous
float32 results. Native integer labels require nearest reprojection with identity calibration and
matching <code>output.labels</code> (see the checked <a href="#gpurasterreprojection">reprojection example</a>);
bilinear interpolation is continuous and cannot preserve arbitrary uint32 identities.
Scalar, categorical and distribution consumers require <code>count &#x3C;= tuple capacity</code>,
<code>requiredCount == count</code>, zero <code>overflow</code>, zero optional <code>candidateOverflow</code>, and nonzero
zone validity. Prepared-coverage operation ports preserve optional candidateOverflow. Missing
candidate evidence is accepted only when that optional input is not supplied. A clean subsequent
submission restores usable results. Means divide by the actual positive fraction sum, including
normal float32 sums below 1e-30; only zero support uses a safe denominator.
<code>'geographic'</code> (longitude/latitude degrees) and <code>'web-mercator'</code> (EPSG:3857 meters) use WGS84
ground square meters at each row center, with the same approximation as the fractional categorical
and distribution contributors. Geographic cell area is <code>abs(a*e-b*d)</code> times WGS84
longitude and latitude meters-per-degree at the row center. Whole-cell zonal statistics instead
uses an authalic latitude strip with <code>R = 6371007.180918475 m</code>; a <code>.001°</code> square has
fractional/whole-cell ratios <code>.995530</code> at 0° and <code>1.008584</code> at 80°. Counts, area sums and
value-times-area totals are distinct measures. Both modes require an axis-aligned grid. Alternatively, supply
positive finite <code>cellAreas</code>, exactly one per raster cell, in caller-declared area units; this requires
uniform mode. An invalid explicit area suppresses the affected zone's result (NaN areas and
totals/means, validity zero). <code>coveredArea</code> and <code>validArea</code> use the selected area units; density
and intensive <code>totals</code> have input units times area, while extensive totals retain input units.
Means remain coverage-fraction weighted in input units for every area model.
The default planar determinant is that of <code>grid.affine</code>, fixed at compile time, unless
an optional <code>parameters</code> view supplies the per-frame georeference. Prefer the shared version-2
view shown above for rebased geometry: geographic/Web Mercator consumers restore absolute Y
from word 9 only when word 8 is <code>2</code>; word 7 is always ignored. Update that shared packet when
cell size or absolute latitude changes. Separate local coverage and absolute area views remain
a valid alternative for legacy packets, which carry no absolute-Y extension. For a 1 m² EPSG:3857
cell centered at Y <code>4,600,000.5</code>, WGS84 ground area is about <code>.617505 m²</code>; using a legacy packet
with rebased Y center <code>.5</code> instead gives <code>.993306 m²</code>.
Ground-mode row centers follow the origin y, signed row step and versioned absolute Y offset
in <code>parameters</code>.
Explicit <code>cellAreas</code> override the affine area and must be updated by the caller when needed.
With explicit areas the unused affine determinant need not fit float32. Ground modes also check
the per-frame cross-axis words: a repacked non-axis-aligned affine suppresses all scalar results
(NaN aggregates and validity zero). Each zone's published areas and, when observed, total/mean
must fit finite float32; an unrepresentable aggregate suppresses that zone, preserving usable
zones. Empty or wholly missing zones retain their finite area outputs and validity zero.</p>
<p>{/* parameters: GPURasterFractionalCoverage generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterfractionalcoverage-parameters"><code>GPURasterFractionalCoverage</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFractionalCoverage</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFractionalCoverageParameterValues(grid)</code>, writes <code>GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
<li>Packer: <code>getGPURasterFractionalCoverageParameterValues(grid, options)</code>, writes <code>GPU_RASTER_FRACTIONAL_COVERAGE_LOCAL_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFractionalCoverageParameterValues(grid, options)</code> for <code>GPURasterFractionalCoverageParameterOptions</code>:</p>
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
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Subtract this binary64 world origin from vertices before converting them to float32.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="group-outlines-and-recipes">Group outlines and recipes</h3>
<p><code>GPUGroupConcaveHull</code> uses one group-aware Delaunay build and preserves original point rows without
readback. Its default fixed layout reserves <code>T = max(0, 2*pointCount-5)</code> triangle slots and <code>3*T</code>
boundary slots per group. With <code>layout: 'packed'</code>, those reservations cover all groups together;
retained triangles and boundary edges form separate compact group-major lists. The four views in
<code>output.groups</code> (<code>triangleOffsets</code>, <code>triangleCounts</code>, <code>edgeOffsets</code>, <code>edgeCounts</code>) each have one row
per group. Packed <code>status.count</code> and <code>requiredCount</code> count boundary edges and <code>overflow</code> is zero
with the required full reservation. <code>status.converged</code> has one row per group; incomplete groups
emit no geometry. Validity marks the used compact prefix, with zero padding. The triangle
reservation is bounded by 715,827,882 rows for uint32 addressing and by device binding sizes.</p>
<p><code>addClusterAndOutlineRecipe</code> accepts <code>outline: {kind: 'alpha', maximumCircumradius}</code>. The result's
<code>outlineType</code> identifies the selected mode. Alpha geometry lives in <code>concaveHull</code>; <code>areas</code>,
<code>perimeters</code>, and <code>centroids</code> describe its retained area. In alpha mode the legacy single-ring
<code>hullOffsets</code> and <code>hullCounts</code> are empty, because one ring cannot represent holes and disconnected
components. Default convex behavior is unchanged. Empty area has zero area/perimeter and undefined
centroid. Nonconverged groups report invalid measures.</p>
<h2 id="costs-and-travel">Costs and travel</h2>
<h3 id="gpurasterwalkingcost-georeference"><code>GPURasterWalkingCost</code> georeference</h3>
<p>Walking cost reads the grid's linear affine terms, its row edges, <code>frictionWeight</code> and the GRASS
coefficients from <code>parameters</code>, a <code>GPUParameterBuffer</code> view written with
<code>getGPURasterWalkingCostParameterValues(settings, grid)</code>. Rewriting it between encodings moves the
same compiled graph to a new georeference, cell size or friction weight without recompiling. Only
<code>model.kind</code> (Tobler or GRASS) and <code>cellSizeMode</code> change the kernels. <code>cellSizeMode: 'uniform'</code> (the
default) treats affine units as meters; <code>'geographic'</code> (degrees) and <code>'web-mercator'</code> (EPSG:3857
meters) scale each step on the WGS84 ellipsoid at the latitude between the two cell centres, so
slopes divide meters of rise by meters of run.</p>
<p><code>GPURasterWalkingCost</code>, <code>GPURasterWalkingCostOperation</code>, <code>CPURasterWalkingCostOperation</code> and
<code>computeRasterWalkingCostOnCPU</code> require perpendicular pixel axes. The absolute normalized dot
product of the axes must be at most <code>1e-6</code>. Uniform mode accepts rotated perpendicular grids.
Geographic and Web Mercator modes require columns to run along world x and rows along world y,
with finite packed row edges.</p>
<p><code>getGPURasterWalkingCostParameterValues</code> snapshots the affine and checks it before and after
component-wise float32 packing. Each packed axis must have a finite float32 length and at least
one component with magnitude at least <code>2^-126</code>, the smallest normal float32. The packer writes
the same 16 words in every mode. The compiled <code>cellSizeMode</code> determines which alignment and
row-edge checks apply to the live words. In uniform mode, the CPU and GPU both compare the
packed angle against the <code>1e-6</code> tolerance using exact integer arithmetic.</p>
<p>Against the retained 35-cell fixture from the old kernel, the live parameters gave bit-identical
Tobler costs on the measured Metal adapter. Eight GRASS cells differed by one ULP. The portable
comparison allows four ULPs.</p>
<p>Pack <code>parameters</code> for the compiled <code>model.kind</code>. Slots 8 to 12 identify the model with all zeros
for Tobler or a negative threshold and finite coefficients for GRASS. Both executors check the
live model and affine on each execution. Invalid words block relaxation and set the optional
<code>status.invalidCount</code> to 1. Passable source cells retain zero cost, other passable cells retain
<code>+Infinity</code>, and <code>validity</code> continues to describe passability. The first unchanged round sets
<code>converged</code> to 1 and leaves <code>iterationLimitReached</code> at 0. A later execution with valid parameters
clears <code>invalidCount</code> and computes costs from the new words.</p>
<p>The GPU preparation pass uses seven storage bindings. One single-invocation dispatch checks the
parameters, caches the result in an extra float32x2 surface row and writes <code>status.invalidCount</code>
when supplied. The GPU command-node budget includes this dispatch and allows <code>maximumIterations</code>
up to 26,207 with or without the optional diagnostic. The loop can run up to
<code>maximumIterations + 1</code> rounds, including the verification round.</p>
<p>The packer requires each GRASS coefficient to remain finite and the threshold to remain finite
and strictly negative after rounding to float32. A rejected setting leaves the destination array
untouched.</p>
<p>{/* parameters: GPURasterWalkingCost generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterwalkingcost-parameters"><code>GPURasterWalkingCost</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterWalkingCost</code>.</p>
<ul>
<li>Packer: <code>getGPURasterWalkingCostParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_WALKING_COST_PARAMETER_LENGTH</code> (16) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): Grid whose georeference is packed. Its width and height must match the compiled one.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterWalkingCostParameterValues</code>:</p>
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
<td><code>frictionWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Coefficient multiplying additive average-friction * ground-distance cost. Default 1.</td>
</tr>
<tr>
<td><code>model</code> (optional)</td>
<td><code>GPURasterWalkingCostModel</code></td>
<td>Movement model; only the GRASS coefficients and threshold are packed. Default Tobler.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="reproject-rasters">Reproject rasters</h2>
<h3 id="gpurasterreprojection"><code>GPURasterReprojection</code></h3>
<p>Nearest interpolation alone does not preserve native integer identity in <code>output.values</code>.
Request matching <code>output.labels</code> and read it with <code>output.validity</code>. This uint32 example
uses identity calibration; sint32 input similarly requires a sint32 labels view:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterReprojection, makeGPURasterBand, makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'warp-input'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">33554432</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">33554433</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labelStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'warp-labels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> valueStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'warp-values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validityStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'warp-validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reprojection</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterReprojection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceGrid: grid, destinationGrid: grid, method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nearest'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), grid, {scale: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, offset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    labels: labelStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), values: valueStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity: validityStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(reprojection);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labelBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> labelStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validityBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> validityStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> valueBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> valueStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(labelBytes.buffer, labelBytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(validityBytes.buffer, validityBytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(valueBytes.buffer, valueBytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; row</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (validity[row] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(labels[row], values[row]);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Native labels: [33554432,33554433]; continuous values: [33554432,33554432].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Invalid rows have unspecified labels; always check validity before using them.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">reprojection.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); labelStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); valueStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); validityStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<p>The sampling transform is read from a float32 parameter view packed by
<code>getGPURasterReprojectionParameterValues({sourceGrid, destinationGrid, inverseProjection})</code>.
Write new words into a <code>GPUParameterBuffer</code> between encodings to change origins, rotation, shear
or resolution. Shapes, CRS, pixel interpretation and the inverse projection stay fixed. Affines
whose packed float32 axes are singular are rejected before encoding. The packer
composes the entire destination-to-source transform in float64 for same-CRS sampling, including
origin differences and area/point sample shifts. Evaluation is centered on a destination pixel
near source support before packing, preserving cancellation between large scales and translations.
Identical grids therefore
preserve sample coordinates on wide sheared strips within float32 sampling-index precision.
With an explicit projection, the source inverse linear affine is computed in float64 before packing;
the packer rejects a source inverse whose packed coefficients form a singular matrix.
Double-single outputs subtract a split
source origin. Projection inputs should still use a local frame; ill-conditioned source affines can
amplify float32 projection error, so choose a source lattice that resolves the required cells.
Without <code>parameters</code> the contributor owns a buffer containing the initial affines. Call <code>destroy()</code>
after destroying its compiled graph, including for same-CRS sampling. Tile reprojection forwards
this same parameter view to its sampler; source tile bounds stay fixed in source pixel coordinates.</p>
<p><code>GPURasterReprojection.destroy()</code> attempts to release both owned parameter buffers and retries
cleanup of a buffer left live by a failed parameter upload. Registration preserves the upload
error and blocks replacement allocation while cleanup is pending. After a failed allocation,
call <code>destroy()</code> to finish cleanup before retrying registration. If the buffer from that failed
allocation is still live, or if both owned buffers are still live, <code>destroy()</code> throws an
<code>AggregateError</code> that counts all pending buffers for the contributor. When the only cleanup
failure is a single owned buffer that remains live, <code>destroy()</code> propagates its error. If the
backend throws after luma.gl has marked a buffer destroyed, cleanup is terminal. Later <code>destroy()</code>
calls retain the error in <code>AggregateError.errors</code>, and further registration is blocked.</p>
<p>An explicit <code>inverseProjection</code> also makes the contributor allocate a projection parameter
buffer. If the projection upload fails before the parameter buffers are imported and rollback
releases them, <code>graph.add(reprojection)</code> throws the original upload error and you can retry with
the same graph and contributor. After a successful run, destroy the compiled graph, then the
contributor, then the caller-owned source and output buffers.</p>
<p>The 20-word packed layout is now <strong>version 3</strong>, exposed as
<code>GPU_RASTER_REPROJECTION_PARAMETER_VERSION</code>, with the version stored in word 17. Repack manual
parameter buffers using the current packer. A different version produces NaN values and validity
zero. Versions 1 (separate axes/determinant) and 2 (unanchored composition) must be repacked.</p>
<table>
<thead>
<tr>
<th>Words</th>
<th>Same CRS (no inverse projection)</th>
<th>Explicit inverse projection</th>
</tr>
</thead>
<tbody>
<tr>
<td>0–3</td>
<td>Composed sample matrix <code>[a, b, d, e]</code></td>
<td>Destination world matrix <code>[a, b, d, e]</code></td>
</tr>
<tr>
<td>4–5</td>
<td>Source sample position at the destination anchor, including pixel shifts</td>
<td>Destination world origin</td>
</tr>
<tr>
<td>6–9</td>
<td>Reserved zeros</td>
<td>Source inverse matrix <code>[a, b, d, e]</code></td>
</tr>
<tr>
<td>10</td>
<td>Reserved zero</td>
<td>Reserved zero</td>
</tr>
<tr>
<td>11–12</td>
<td>Zeros</td>
<td>Local-f32 projection-origin minus source-origin shift; zeros for double-single</td>
</tr>
<tr>
<td>13–16</td>
<td>Zeros</td>
<td>Source origin <code>[xHigh, xLow, yHigh, yLow]</code> for double-single; zeros for local-f32</td>
</tr>
<tr>
<td>17</td>
<td>Version 3</td>
<td>Version 3</td>
</tr>
<tr>
<td>18–19</td>
<td>Destination pixel anchor <code>[column, row]</code></td>
<td>Reserved zeros</td>
</tr>
</tbody>
</table>
<p>Without an inverse projection, subtract words 18–19 from integer destination column/row,
multiply by words 0–3, and add words 4–5 to obtain source sample column/row directly.
Area centers and the source half-cell shift
are already included. With a projection, generate destination centers as before, project, subtract
the source origin, apply words 6–9, and subtract 0.5 for an area-interpreted source grid.</p>
<p>Nearest sampling compares the coordinate's fractional part to 0.5 before incrementing its floor,
on both axes. Exact ties select the higher index. This avoids rounding a coordinate just below
the half-cell boundary up when adding 0.5 in float32.</p>
<h4 id="interpolation-and-nodata">Interpolation and nodata</h4>
<p><code>method</code> accepts <code>'nearest'</code>, <code>'bilinear'</code> (default), <code>'cubic'</code> and <code>'lanczos-3'</code> in both
reprojection contributors. Cubic uses the separable four-tap Keys kernel with <code>a = -0.5</code>.
Lanczos-3 uses six taps per axis with kernel <code>sinc(d) sinc(d / 3)</code> for <code>|d| &#x3C; 3</code>, where
<code>sinc(d) = sin(πd) / (πd)</code> and <code>sinc(0) = 1</code>. Both signed filters can overshoot the input range.
On either axis, an exact integer sample coordinate uses only the center tap. The supplied
affines and pixel interpretations govern both axes.</p>
<p>The default <code>'propagate'</code> requires all nonzero-weight taps, including negative weights, to be
valid. <code>'renormalize'</code> divides by the signed sum of valid weights, which can be negative. The
signed filters return NaN with validity zero when the sum's magnitude is at most <code>1e-6</code> times
the sum of absolute valid weights. Source edges and uncovered tile cells count as missing support.</p>
<p>Cubic and Lanczos-3 limit each source axis to <code>2^24</code> cells. Under either policy, a valid tap
with nonzero weight and calibrated magnitude above <code>2^122</code> (about <code>5.32e36</code>) invalidates the
destination. A nonfinite normalized result also yields NaN and validity zero. For tiled sources,
see <a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection#automatic-source-windows">automatic source windows</a>.</p>
<p>{/* parameters: GPURasterReprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterreprojection-parameters"><code>GPURasterReprojection</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterReprojection</code>.</p>
<ul>
<li>Packer: <code>getGPURasterReprojectionParameterValues(settings)</code>, writes <code>GPU_RASTER_REPROJECTION_PARAMETER_LENGTH</code> (20) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterReprojectionParameterValues</code>:</p>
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
<td><code>sourceGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Input grid whose affine maps source pixel coordinates into its CRS.</td>
</tr>
<tr>
<td><code>destinationGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Output grid whose affine maps destination pixel coordinates into its CRS.</td>
</tr>
<tr>
<td><code>inverseProjection</code> (optional)</td>
<td><code>CompiledProjection</code></td>
<td>Same compiled inverse projection used by the contributor.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="projection-ownership-and-incomplete-iteration">Projection ownership and incomplete iteration</h3>
<p><code>GPURasterReprojection</code> accepts an inverse projection already compiled for destination-to-source
coordinates. Without one, CRS metadata must match. Source pixels outside the provided support and
invalid projection domains remain nodata. The interpolation and nodata rules above also apply to
projected samples. A projection-bearing contributor registers once and owns its projection
parameter buffer. Destroy the contributor after destroying its compiled graph.
Bilinear renormalization divides by the actual positive weight, so a lone value of 7 remains 7
even at normal float32 weight 1e-32. Zero support remains invalid.</p>
<p>Reconstruction, fill holes, thinning and walking perform an additional check round to establish the
final fixed point. The rounds run as GPU-gated iterations: once a round changes nothing, later rounds
dispatch no work, so a generous <code>maximumIterations</code> costs only command nodes (see the contributor's
<code>estimatedCommandNodeCount</code>, checked against the 32,768-node budget). The largest accepted
<code>maximumIterations</code> is 26,207 for walking cost and fill holes and 10,920 for skeletonization.
For reconstruction, the limit is 26,209 with two raw views, 26,208 with one raw view and one band,
and 26,207 with two bands. Each band conversion uses one node. Construction rejects a budget
one round above the applicable limit. The current values are
<strong>always published</strong>, whether or not the run converged. <code>output.status.converged</code> is 1 only when a
round changed nothing before the limit. Optional <code>output.status.iterationLimitReached</code> (1 when the
limit stopped an unconverged run) and <code>output.status.iterationCount</code> (rounds that ran, including the
verifying round; thinning counts full two-phase iterations) are written when supplied. An unconverged
walking cost holds <code>+Infinity</code> for cells the front has not reached and upper bounds elsewhere, an
unconverged reconstruction holds the partially spread marker, and an unconverged thinning holds a
partially thinned mask. Earlier releases published all-NaN or <code>0xfffffffe</code> output instead; callers
that relied on that must now test <code>converged</code>. Watershed segmentation leaves original
markers identifiable but publishes unresolved non-marker pixels when its step budget is exhausted.</p>
<p>The CPU walking-cost function and operation honor an explicit <code>maximumIterations</code> with the same
<code>maximumIterations + 1</code> round limit as the GPU contributor and operation. A flat six-cell unit-cost
line seeded at cell 0 with a budget of one publishes <code>[0, 1, 2, Infinity, Infinity, Infinity]</code>,
<code>iterationCount=2</code>, <code>converged=0</code> and <code>iterationLimitReached=1</code>. A complete solve needs five
advances and one unchanged pass. Without an explicit CPU budget the existing complete solve is
retained. <code>invalidCount</code> is independently 1 for a parameter block packed for the other model,
and 0 for a matching block; that diagnostic does not count unreachable cells.
Both walking-cost operation forms capture <code>maximumIterations</code> at construction.
The direct GPU walking contributor captures it too. Band metadata and declared output/status
names are captured by property access, including inherited names; later nested caller edits do
not rename the graph's outputs. All walking forms also capture grid dimensions/affine. Operation
constructors default only an omitted model to Tobler; supplied models must have kind <code>'tobler'</code>
or <code>'grass'</code>, checked before capturing model-specific options. Changing the caller's model from
GRASS to Tobler cannot invalidate an already constructed GRASS operation. GPU-resident values,
masks and parameter contents remain dynamic. Both CPU and GPU walking and watershed operation
forms require nonempty selected input and output graph names. Optional validity is selected
whenever it is not <code>undefined</code>, so <code>''</code> is rejected. Repeated reads of one input are allowed;
outputs must be distinct and cannot overwrite an input. These name checks add no GPU capacities
to CPU admission.</p>
<p>For reconstruction and fill holes, <code>maximumIterations</code> bounds the published propagation distance
in neighbor steps. The extra verification pass only checks whether the budgeted result is a fixed
point; it never advances that result. <code>iterationCount</code> includes this check and can therefore be
<code>maximumIterations + 1</code>. With marker <code>[1, 0, 0, 0]</code>, mask <code>[1, 1, 1, 1]</code> and a one-round dilation
budget, reconstruction publishes <code>[1, 1, 0, 0]</code>, count 2, <code>converged=0</code> and
<code>iterationLimitReached=1</code>. The CPU reconstruction and hole-fill twins obey the same budget and
default of 64 rounds; they drop only the GPU command-node cap. For an unfinished hole fill,
background farther than the budget from the boundary is still marked as a hole.
CPU reconstruction band calibration follows GPU float32 conversion order: convert the raw
sample, scale and offset to float32 before multiplication/addition, then determine usable
marker/mask pairs. Native integer nodata is compared before conversion. Thus marker 33554433
with offset -33554432 and mask 0 yields usable value 0, because the integer rounds to 33554432
first. Both reconstruction forms read only the grid prefix of padded values/validity arrays.
The CPU hole-fill queue stops at that frontier and only inspects immediate neighbors there to
verify completeness; it does not traverse the remaining connected component. Construction captures
the grid, iteration budget and nested port names in both operation forms and contributors.
Reconstruction and fill-hole operation forms capture documented band/storage and convergence
names by property access, including inherited getters, and retain those names through lowering.
Reconstruction selects marker and mask validity whenever the name is not <code>undefined</code>; an
explicitly empty name is rejected rather than dropping the validity input.
The website's fill-hole and reconstruction previews return convergence, label unfinished propagation,
and withhold final fill/cut counts and their derived overlays until convergence.
The showcase's missing-observations scene likewise omits the reconstruction bar from its selected-cell
chart until convergence, matching its map and readout even when the partial value is finite.</p>
<p>Reconstruction band inputs in both operation forms use the first <code>grid.width * grid.height</code> samples
and validity flags. Each supplied values/validity view must contain at least that many entries; spare
capacity is ignored. CPU calibration borrows that logical prefix at the supplied typed-array offset,
so a nonzero offset in either values or validity remains meaningful. Undersized bands are rejected.</p>
<h3 id="gpurpc00bforward"><code>GPURPC00BForward</code></h3>
<p>Evaluate a caller-decoded RPC00B camera on packed <code>float32x3</code> ground positions in normalized
longitude, latitude, height order. Supply four arrays of 20 finite coefficients in RPC00B order.
Each denominator needs a nonzero coefficient, and all scales must be finite and positive.
Ground coordinates before normalization use the camera's geographic datum, degrees for longitude
and latitude, and ellipsoidal meters for height. <code>normalizeRPC00BGround(model, ground)</code> normalizes
in binary64 before upload and applies the GDAL-style single longitude wrap for differences beyond
±270°. For orthometric DEM heights, apply the geoid correction first. A forward vertical
<a href="/luma-contributors/docs/api/geospatial"><code>GPUDatumGridTransform</code></a> with meter input adds the supplied target-minus-source
undulation. Carry geoid-invalid rows through the orthorectification pipeline.</p>
<p>Pack the camera with <code>getGPURPC00BParameterValues(model, options)</code>. The full-image safe-integer
<code>imageOrigin</code> is <code>[line, sample]</code> and defaults to <code>[0, 0]</code>. The default <code>point</code> convention puts
zero at the first pixel center. The <code>area</code> convention adds half a pixel to both axes and agrees
with GDAL's transformer convention. A fused resampler uses <code>[sample, line]</code> as column and row,
subtracting half a pixel from each axis first when using <code>area</code> coordinates.</p>
<p>For each axis the packer forms <code>scale * numerator + (offset - origin + pixelShift) * denominator</code>
in binary64, with a common power-of-two divisor for both polynomials. The shader separately
sums the rounded local numerator and its stored rounding residuals, combines those sums, then
divides by the denominator. This keeps the calculation local even near image pixel 40,000.
Input rounding, term accumulation and ill-conditioned coefficients still affect GPU accuracy.</p>
<p>The parameter view holds exactly 121 <code>float32</code> words. Blocks starting at 0, 20, 40 and 60 hold the
line numerator, line denominator, sample numerator and sample denominator. Word 80 holds
<code>denominatorTolerance</code>. Words 81–100 and 101–120 hold the line and sample numerator residuals.
Repack earlier 81-word payloads. The layout, ID and spatial context are fixed at construction.
The optional <code>spatialContext</code> accepts longitude/latitude with <code>metric: 'none'</code> and defaults to that
context. Supply distinct input and output storage ranges.
Write the complete packed view and matching normalized positions to change cameras at submission.</p>
<p>Each output view has exactly one row per input. <code>output.lineSample</code> is <code>float32x2</code> in
<code>[line, sample]</code> order relative to the tile origin. <code>output.validity</code> is <code>uint32</code>, with zero and
both coordinates set to NaN for a failed evaluation. For each axis the GPU requires the absolute
denominator to exceed the sum of absolute denominator contributions times the larger of the
requested tolerance and the float32 roundoff allowance <code>(nonzeroTermCount + 4) * 2^-24</code>.
<code>denominatorTolerance</code> defaults to <code>1e-6</code>, accepts zero, and otherwise must round to a float32 in
<code>(0, 1)</code>. Exact poles, nonfinite inputs and nonfinite evaluations are invalid. Validity only
certifies the numerical evaluation. The caller checks image support and the calibration envelope.</p>
<p>The row limit is <code>GPU_RPC00B_MAXIMUM_POSITION_COUNT</code> (11,184,789), subject to the device's binding
limits. Nonempty views use one dispatch with one invocation per row, four storage bindings, and
zero scratch or readback. Empty views require graph ownership and declare zero dispatches.</p>
<p>For a fused shader, include <code>RPC00B_LOCAL_WGSL</code> and supply <code>isFiniteValue</code>, <code>getNaN</code> and
<code>readRPC00BParameter(word: u32) -> f32</code>. <code>evaluateRPC00BLocal(vec3f)</code> returns <code>lineSample</code> and
<code>validity</code>. Check validity before sampling the image.</p>
<p><code>createRPC00BReference(model, options)</code> snapshots the camera and evaluates absolute ground
coordinates in binary64. It subtracts the tile origin from the image offset before adding the
scaled coordinate. Numerator sums and sums of absolute denominator contributions must stay
finite. If they overflow, the reference returns zero validity and two NaNs even when the
mathematical ratio would be finite. The separate float32 numerator-residual sum targets cases
such as the synthetic <code>1/2048</code>-pixel displacement after cancellation near line 40,000.</p>
<p>The synthetic pinhole fixture records three <code>[line, sample]</code> points from GDAL 3.12.4 via
Rasterio 1.5.1 <code>RPCTransformer(camera).rowcol(longitude, latitude, zs=height, op=float)</code> and
includes independent closed-form ground-to-image displacements. See the
<a href="https://gdal.org/en/stable/development/rfc/rfc22_rpc.html">RPC metadata convention</a>,
<a href="https://github.com/OSGeo/gdal/blob/v3.12.4/alg/gdal_rpc.cpp">GDAL transformer implementation</a>
and <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-model/rpc-model-oracle.ts">fixture</a>.</p>
<p>{/* parameters: GPURPC00BForward generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurpc00bforward-parameters"><code>GPURPC00BForward</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURPC00BForward</code>.</p>
<ul>
<li>Packer: <code>getGPURPC00BParameterValues(model, options?)</code>, writes <code>GPU_RPC00B_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>options</code> (<code>RPC00BForwardOptions</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURPC00BParameterValues</code>:</p>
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
<td><code>groundOffset</code></td>
<td><code>RPC00BGround</code></td>
<td>-</td>
</tr>
<tr>
<td><code>groundScale</code></td>
<td><code>RPC00BGround</code></td>
<td>-</td>
</tr>
<tr>
<td><code>imageOffset</code></td>
<td><code>RPC00BLineSample</code></td>
<td>Pixel-center offsets as stored in LINE_OFF and SAMP_OFF.</td>
</tr>
<tr>
<td><code>imageScale</code></td>
<td><code>RPC00BLineSample</code></td>
<td>-</td>
</tr>
<tr>
<td><code>lineNumerator</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>-</td>
</tr>
<tr>
<td><code>lineDenominator</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>-</td>
</tr>
<tr>
<td><code>sampleNumerator</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>-</td>
</tr>
<tr>
<td><code>sampleDenominator</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurastergcpwarp"><code>GPURasterGCPWarp</code></h3>
<p>Import <code>GPURasterGCPWarp</code> and <code>fitRasterGroundControlPoints</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Supply a resident raster band, source dimensions
and pixel interpretation, paired control points, destination grid metadata and caller-owned
output views. Image coordinates are fractional <code>[column, row]</code> in the source affine convention.
The top-left pixel center is <code>[0.5, 0.5]</code> for an area grid and <code>[0, 0]</code> for a point grid.
Ground coordinates <code>[x, y]</code> use the destination grid's planar coordinate system, axis order and
units. The controls determine the source affine.</p>
<p>The constructor fits unweighted least squares in float64 by centering and scaling the offsets and
orthogonalizing the two image axes. The host fit uses work and memory linear in the control count.
<code>fitRasterGroundControlPoints(controlPoints)</code> exposes the same fit separately. The host result
<code>warp.fit</code> includes <code>affine</code> in raster metadata order
<code>[a, b, c, d, e, f]</code>, one signed fitted-minus-observed ground vector in <code>residuals</code> per control,
and <code>rootMeanSquareError</code> in ground units. RMS measures Euclidean residuals across the supplied
controls, including absolute origin rounding. Use a withheld control to assess extrapolation.</p>
<p>Supply at least three finite controls. The centered image design must have rank 3 and the fitted
ground linear transform must have rank 2. Both checks use a scale-normalized relative tolerance
of <code>1e-12</code>. The ground transform also has a float64 solve-error floor. Each nonzero image
axis span, measured as the largest absolute offset from the first control, must be at least
<code>2^-1022</code>. Rounding of the absolute ground origin must move the fitted position by less than
half a source pixel along each image axis.</p>
<p>Add the contributor with <code>graph.add(warp)</code>. It inverts the fitted source affine and samples
destination centers with <a href="#gpurasterreprojection">the reprojection sampler</a>. The default is bilinear
with <code>noDataPolicy: 'propagate'</code>. Nearest, Keys cubic, Lanczos-3 and <code>'renormalize'</code> follow
the same sampler rules. Bilinear support includes both adjacent taps along each fractional axis
and one tap along each exact axis, so even a tiny contributing tap counts under <code>'propagate'</code>.
Keep the interpolation support resident. Supply destination-sized
<code>float32</code> values and <code>uint32</code> validity views. Invalid cells receive NaN and validity zero.
Optional native labels require explicit nearest sampling, an integer band with identity
calibration and a matching integer labels view. Read validity before accessing a native label.</p>
<p>Each destination axis is limited to <code>2^24 + 1</code> cells to preserve exact pre-anchor float32
indices. Grid and device limits also apply. Cubic and Lanczos-3 limit each source axis to
<code>2^24</code> cells and invalidate output if a participating calibrated value has magnitude above
<code>2^122</code>. Signed-filter renormalization also rejects a valid weight sum whose magnitude is at
most <code>1e-6</code> times the sum of absolute valid weights. The composed destination-to-source linear
matrix must be invertible after it is packed in float32.</p>
<p>Control points, grid shapes, coordinate system, pixel interpretations, sampler options and
bound views are fixed at construction. Buffer and validity contents can change between
submissions. For destination-affine replay, bind a caller-owned packed float32 <code>parameters</code> view
with at least <code>GPU_RASTER_GCP_WARP_PARAMETER_LENGTH</code> (20) words. Upload
<code>warp.getParameterValues()</code> before the first submission and
<code>warp.getParameterValues(nextAffine)</code> before sampling a new affine. The fit remains fixed
and the same invertibility check applies when repacking. Destroy the compiled graph before
calling <code>warp.destroy()</code>.</p>
<p>{/* lens:GPURasterGCPWarp */}</p>
<p>{/* parameters: GPURasterGCPWarp generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurastergcpwarp-parameters"><code>GPURasterGCPWarp</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterGCPWarp</code>.</p>
<ul>
<li>Packer: <code>instance.getParameterValues(destinationAffine?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>destinationAffine</code> (<code>GPURasterMetadata['affine']</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="reference-evidence">Reference evidence</h2>
<p><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/raster-terrain-expansion.py"><code>raster-terrain-expansion.py</code></a>
records exact package versions and produces committed fixtures using SciPy median/hole filling,
scikit-image reconstruction/watershed, NetworkX path lengths, Shapely intersections/CDT, and a
SciPy-Delaunay/Shapely alpha-complex composition. The matching browser tests execute actual GPU
kernels. Other cases test boundary masks, directed costs, capacities, provenance, cyclic receivers
and forced nonconvergence. The maximal-disk medial axis has a direct SciPy radius reference and
structural center tests; it does not claim direct scikit-image medial-axis parity.</p>
<p>Performance gates remain open: measure compilation, upload, execution, readback and repeated runs
on representative large domains. Bounded priority queues, disk searches, grouped tessellation and
per-path walks are useful complete reference implementations; their existence is not a performance
claim. No hidden CPU analysis, GPU readback or implicit command submission occurs in these APIs.</p>
<p>For explicitly supplied tiles on one shared source lattice, <a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">GPURasterTileReprojection</a> assembles a bounded mosaic on GPU before sampling. <a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Nodata filling</a> documents the optional original-donor four-quadrant method.</p>`};export{e as default};