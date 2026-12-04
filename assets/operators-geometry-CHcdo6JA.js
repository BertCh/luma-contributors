var e={slug:`api/gpu-spatial-analysis/operators-geometry`,title:`GPU Spatial Analysis: Geometry utilities`,html:`<h1 id="geometry-utilities">Geometry utilities</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>Direct GPU classes are contributors: construct, then <code>graph.add</code>. Where a class accepts a
parameter buffer, update it with the matching <code>getGPU...ParameterValues</code> helper for per-frame values.
Operation forms below declare named graph inputs and outputs; see
<a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation forms and CPU twins</a> for compilation and execution.</p>
<p>Use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-flow-cartogram"><code>GPUFlowCartogram</code></a> to deform a planar polygon coverage toward
weighted target areas. It publishes moved vertices, raster cell displacement and area error.</p>
<p>Use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-cartogram-quality-report"><code>GPUCartogramQualityReport</code></a> to compare original and
moved regions, measure their errors and identify transverse boundary crossings.</p>
<p>For equality after normalization, <code>GPUCanonicalGeometryEquality</code> and <code>GPUCanonicalPolygonEquality</code>
default to <code>toleranceMetric: 'per-coordinate'</code>. Select <code>'euclidean'</code> to match the distance metric of
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpugeometrypredicates"><code>GPUGeometryPredicates.equalsExact</code></a>.
Tolerance uses planar position units: displacement <code>(0.75,0.75)</code> passes a per-coordinate tolerance
of 1 but fails Euclidean tolerance 1. Canonicalization changes ordering policy independently of this metric.</p>
<h2 id="gpuabsoluteposeconsensus"><code>GPUAbsolutePoseConsensus</code></h2>
<p>Estimate a rotation and translation from paired observations with outliers. Supply packed
<code>float32x3</code> source points in a local, right-handed Cartesian frame and one target per source row.
An optional <code>uint32</code> mask keeps rows with nonzero entries.</p>
<table>
<thead>
<tr>
<th>Mode</th>
<th>Target</th>
<th>Fit</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>p3p</code></td>
<td><code>float32x2</code> pixels</td>
<td>World-to-camera pose with known intrinsics. Each draw uses three rows and reserves four hypothesis slots.</td>
</tr>
<tr>
<td><code>dlt</code></td>
<td><code>float32x2</code> pixels</td>
<td>World-to-camera pose with known principal point and focal aspect ratio. Normalized DLT uses six rows and fits a common focal scale within <code>focalScaleRange</code>.</td>
</tr>
<tr>
<td><code>rigid</code></td>
<td><code>float32x3</code> coordinates</td>
<td>Proper source-to-target motion in native units. Each draw uses three rows. The <code>GPUAbsolutePoseConsensus.fromRigidCorrespondences(props)</code> factory selects this mode.</td>
</tr>
</tbody>
</table>
<p>Pack the per-frame <code>uint32</code> parameter view with
<code>getGPUAbsolutePoseConsensusParameterValues(mode, settings)</code>. It contains
<code>ABSOLUTE_POSE_PARAMETER_LENGTH</code> words. <code>inlierThreshold</code> uses pixels for cameras and native
units for rigid fitting. Its float32 range starts at 2⁻⁶². Use
<code>getGPUAbsolutePoseConsensusMaximumInlierThreshold(correspondenceCount)</code> for the upper bound,
and pass the same row count to the packer. Omitting the count packs for the largest supported
row count. Camera intrinsics use right/down/forward axes and pixel principal point coordinates.</p>
<p>Set <code>hypothesisCount</code> for the expected outlier and mask rates. <code>seed</code> and <code>scenario</code> key replayable
draws with distinct rows within each sample. A draw with masked or nonfinite rows is unavailable.
Degenerate samples can leave empty slots. Normalized DLT needs a numerically full-rank,
noncoplanar sample. The default <code>hypothesisBatchSize</code> is <code>min(256, hypothesisCount)</code>.</p>
<p>Each slot is scored against all correspondences by the sum of squared residuals truncated at the
squared threshold. A residual strictly below the cutoff is an inlier. Nonpositive camera depth
adds the full truncated cost. Masked and nonfinite rows add zero cost and have zero inlier flags.
Candidates need at least the sample size in inliers. Ties favor more inliers, then the earliest
slot. Improving batch winners enter local optimization. A final camera pass uses componentwise
Cauchy Levenberg–Marquardt on the frozen radial inlier set. Rigid refinement recenters the
current consensus and fits a proper rotation with Horn's quaternion method.</p>
<p>Allocate distinct caller-owned buffers for the following outputs. Add the contributor with
<code>graph.add(producer)</code>. All fit stages execute on the GPU. Input and parameter contents can change
between submissions, and view shapes and budgets are fixed at construction.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>transform</code></td>
<td>13 <code>float32</code> words: <code>[r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz, focalScale]</code>. Camera projection uses <code>R * source + translation</code>, with each focal length multiplied by <code>focalScale</code>. The scale is one for P3P and rigid.</td>
</tr>
<tr>
<td><code>inliers</code>, <code>inlierCount</code></td>
<td>One <code>uint32</code> flag per correspondence and one exact <code>uint32</code> count.</td>
</tr>
<tr>
<td><code>truncatedCost</code>, <code>validity</code></td>
<td>One <code>float32</code> cost and one <code>uint32</code> validity word. A failed solve writes NaN transform and cost and zero flags, count, validity and status.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One <code>uint32</code> each for <code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code>. A valid pose survives budget exhaustion with <code>converged = 0</code> and <code>iterationLimitReached = 1</code>.</td>
</tr>
<tr>
<td><code>hypotheses</code></td>
<td>Optional raw transforms, counts and costs in slot order. Empty slots have NaN transform and cost and zero count. Optional <code>sampleRows</code> holds <code>hypothesisCount * sampleSize</code> row IDs in draw order.</td>
</tr>
</tbody>
</table>
<p><code>maximumIterations</code> defaults to 24 and counts attempted refinement steps. Local search uses up
to half the budget, with one attempt when the budget is one. Final refinement can use all
remaining attempts. A zero budget publishes the best raw hypothesis. Scratch and supported
problem sizes depend on storage binding sizes, uint32 dispatch indexing and the graph node
limit. Initial score scratch uses two words per scored slot per 64-row correspondence tile.
Use a nearby Cartesian origin for float32 precision.</p>
<p>The solver uses Grunert's P3P, normalized Direct Linear Transform, Horn's quaternion absolute
orientation and locally optimized RANSAC. Its camera refinement and score batching adapt the
MIT-licensed Rigi implementation.</p>
<p>{/* lens:GPUAbsolutePoseConsensus */}</p>
<p>{/* parameters: GPUAbsolutePoseConsensus generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuabsoluteposeconsensus-parameters"><code>GPUAbsolutePoseConsensus</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUAbsolutePoseConsensus</code>.</p>
<ul>
<li>Packer: <code>getGPUAbsolutePoseConsensusParameterValues(mode, parameters)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>mode</code> (<code>GPUAbsolutePoseConsensusMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAbsolutePoseConsensusParameterValues</code>:</p>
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
<td><code>inlierThreshold</code></td>
<td><code>number</code></td>
<td>Pixels for cameras. Native coordinate units for rigid registration.</td>
</tr>
<tr>
<td><code>correspondenceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Row count for the threshold bound. Omit to pack for any supported row count.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Counter stream key.</td>
</tr>
<tr>
<td><code>scenario</code> (optional)</td>
<td><code>number</code></td>
<td>Counter stream scenario key. Assign distinct scenarios to independent uses.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative objective and absolute step tolerance for refinement. Default 1e-5.</td>
</tr>
<tr>
<td><code>camera</code> (optional)</td>
<td><code>{ focalLengthX: number; focalLengthY: number; principalPointX: number; principalPointY: number; }</code></td>
<td>OpenCV pixel intrinsics. Required for P3P and DLT. DLT fits one common focal multiplier.</td>
</tr>
<tr>
<td><code>focalScaleRange</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Inclusive bounds on the DLT focal multiplier, also enforced during LM. Default [0.2, 5].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="build-hulls-from-points">Build hulls from points</h2>
<p><a id="hull-construction"></a></p>
<p>For planar point sets, use <code>GPUGroupConvexHull</code> for an enclosing convex ring, or <code>GPUConcaveHull</code>
and <code>GPUGroupConcaveHull</code> for an alpha-complex area hull: retain Delaunay triangles with
<code>maximumCircumradius</code> in planar position units. Triangle and directed boundary-edge rows retain
original source point indices; <code>triangleValidity</code> and <code>edgeValidity</code> mask their fixed reservations.
The area hull may have holes and disconnected components; isolated points and collinear sets
produce no area boundary. <code>status.converged</code> must pass before consuming it. The grouped packed
route has separate triangle/edge ranges; see <a href="/luma-contributors/docs/api/gpu-raster/expansion#group-outlines-and-recipes">group outlines and output limits</a>.</p>
<p>For ratio-based erosion instead, use <a href="/luma-contributors/docs/api/gpu-geometry-refinement"><code>GPURatioConcaveHull</code></a>:
<code>ratio</code> is a fraction in <code>[0,1]</code>, not a radius. It removes exposed Delaunay triangles in parallel
rounds, so it can retain different triangles from GEOS's largest-first erosion. See that guide
for hole policy, bounded status and input restrictions. For an existing valid planar polygon,
<a href="/luma-contributors/docs/api/gpu-geometry-refinement"><code>GPUSubdividePolygons</code></a> produces bounded convex pieces rather than
a new point-set hull. The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/geometry-refinement-lenses#gpuratioconcavehull">geometry refinement examples</a>
include ratio erosion; historical C10 hull examples remain reachable at the
<a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">raster-expansion URL</a>.
For a polygon interior mesh, go to <a href="#constrained-delaunay-triangulation">constrained Delaunay triangulation</a>.</p>
<h3 id="gpuoutlinegeometry"><code>GPUOutlineGeometry</code></h3>
<p>Compact output layouts are opt-in; offsets and counts describe only emitted geometry. Position
addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.</p>
<p>Builds round-joined triangle outlines around points, lines or polygon rings at a fixed distance, for drawing only.</p>
<p><a href="/luma-contributors/fn/outline-geometry">View Outline geometry (result)</a></p>
<p>Buffer-like outline geometry for drawing (turf <code>buffer</code> and <code>lineOffset</code>, PostGIS <code>ST_Buffer</code> as a
picture). Props: <code>positions</code>, <code>geometryType</code> (<code>'points'</code>, <code>'lines'</code> or <code>'polygons'</code>; lines take <code>lineOffsets</code>, polygons the four-level
<code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>), <code>spatialContext</code> (omitted is planar; <code>{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> gives meters on a sphere of <code>sphereRadius</code>, default the mean Earth radius; this replaces
the removed <code>coordinateSystem</code> and <code>radius</code> props, and other contexts throw), <code>joinSegments</code> (default 16),
<code>parameters</code> (<code>getGPUOutlineGeometryParameterValues({distance})</code>) and <code>output.positions</code>. The default fixed-stride layout writes a
non-indexed triangle list with exactly <code>positions.length * getGPUOutlineGeometryVerticesPerInput(joinSegments)</code>
vertices: per input vertex a round-join disc fan plus a quad to the next vertex, with unused triangles
degenerate. Fixed-stride output has no capacity or overflow. With <code>output.layout: 'compact'</code>,
<code>vertexOffsets</code> and status delimit the emitted triangle vertices; <code>sourceRows</code> is optional.
Compact capacity overflow retains a bounded prefix and reports required counts. Overlaps are not unioned, so it is for drawing only;
queries use <code>dwithin</code> and <code>GPUBufferSelection</code>. Spherical mode converts meters with each vertex's local
east and north scale (equirectangular, not geodesic; wrong near the poles and across the antimeridian).
It measures distance, so <code>local-lambert-equal-area</code> frames throw. There are no negative buffers. A one-sided offset line is <a href="#gpuoffsetcurve-and-gpuvertexsnap"><code>GPUOffsetCurve</code></a>.</p>
<p>Pass optional <code>spatialContext</code> to <code>getGPUOutlineGeometryParameterValues(settings)</code> to warn on short <code>distance</code> values; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUOutlineGeometry */}</p>
<p><a href="/luma-contributors/fn/outline-geometry">View Outline geometry (datum)</a></p>
<p><a href="/luma-contributors/fn/outline-geometry">View Outline geometry (formula)</a></p>
<p><a href="/luma-contributors/fn/outline-geometry">View Outline geometry (kernel)</a></p>
<p><a href="/luma-contributors/fn/outline-geometry">View Outline geometry (graph)</a></p>
<p>{/* parameters: GPUOutlineGeometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuoutlinegeometry-parameters"><code>GPUOutlineGeometry</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUOutlineGeometry</code>.</p>
<ul>
<li>Packer: <code>getGPUOutlineGeometryParameterValues(settings)</code>, writes <code>GPU_OUTLINE_GEOMETRY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUOutlineGeometryParameterValues</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values.</td>
</tr>
<tr>
<td><code>distance</code></td>
<td><code>number</code></td>
<td>Offset distance, in position units (planar context) or in the context's <code>units</code> on its sphere (longitude/latitude context, meters by default). Must be non-negative; <code>0</code> draws nothing visible.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuoffsetcurve-and-gpuvertexsnap"><code>GPUOffsetCurve</code> and <code>GPUVertexSnap</code></h3>
<p><code>GPUOffsetCurve</code>: Compact output is opt-in; vertex offsets/counts bound written vertices while
line/ring slots follow the input layout. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit
uint32.</p>
<p><code>GPUOffsetCurveOutput</code> is the default fixed-stride output: <code>positions</code> is <code>float32x2</code>, with
<code>inputVertexCount * getGPUOffsetCurveRowsPerVertex(...)</code> rows, and optional <code>counts</code> is <code>uint32</code>
with one row per input vertex. Each vertex's unused stride rows repeat its last point. This
type has no compact count or overflow status; allocate the full fixed layout.</p>
<p><code>GPUOffsetCurveCompactOutput</code> (<code>layout: 'compact'</code>) has <code>float32x2</code> positions and <code>uint32</code>
<code>lineOffsets</code>. It preserves one slot per input line or polygon ring, including empty or fully
truncated lines: <code>count</code> and optional <code>requiredCount</code> equal the input line/ring count.
<code>lineOffsets</code> must have exactly that count plus one rows, including the terminal offset; a shorter
or longer view fails construction. Only vertex capacity can set this route's <code>overflow</code> word.
Optional <code>status.vertexCount</code> and <code>status.requiredVertexCount</code> give written and required vertex
counts. All these status words belong to the compact <code>GPUOffsetCurve</code> route only.
Use adjacent offsets <code>[lineOffsets[i],lineOffsets[i+1])</code> to read each line's written vertices.
For two two-vertex lines and two output vertex slots, offsets are <code>[0,2,2]</code>, both line-count
words are 2 and overflow is 1: the second line slot has no written geometry.
Unused position capacity is unspecified.
Optional <code>sourceLineIndices</code> names input line/ring rows and <code>sourceRows</code> names input vertex rows.
The compact type refuses <code>measures</code> and declares <code>status.approximation</code> as optional <code>never</code>,
matching its runtime refusal even for prepared output variables.</p>
<p><strong><code>GPUOffsetCurve</code></strong> — Offsets lines or polygon rings to one side by a signed distance, with round, mitre or bevel joins.</p>
<p><a href="/luma-contributors/fn/offset-curve">View Offset curve (result)</a></p>
<p><strong><code>GPUVertexSnap</code></strong> — Moves each vertex onto the nearest reference vertex closer than a tolerance, keeping the layout unchanged.</p>
<p><a href="/luma-contributors/fn/vertex-snap">View Vertex snap (result)</a></p>
<p><code>GPUOffsetCurve</code> is a one-sided offset of lines (<code>lineOffsets</code>) and polygon rings (<code>geometryType: 'polygons'</code> with the four-level
layout; the ring count is preserved, so the input <code>featureOffsets</code> and <code>polygonOffsets</code> describe the output rings)
(<code>shapely.offset_curve</code>, geo <code>OffsetCurve</code>);
a positive distance is to the left of the path direction. Per vertex it writes a round arc
(<code>quadSegments</code> per quarter circle, at most <code>GPU_OFFSET_CURVE_MAXIMUM_QUAD_SEGMENTS</code> = 256), a mitre (clipped beyond <code>mitreLimit</code>, default 5) or a bevel on the
outside of a turn, the single intersection point on the inside, and a plain normal offset at path ends.
Size fixed-stride output with <code>getGPUOffsetCurveRowsPerVertex(joinStyle, quadSegments, insideTurns)</code>
rows per input vertex. Round joins use <code>2q + 1</code> rows; bevel and mitre use 2 with the default
<code>insideTurns: 'intersection'</code>, or 3 for <code>insideTurns: 'buffer'</code> (offset end, original vertex,
offset start). The optional
<code>output.counts</code> gives the distinct points per vertex and padding repeats the last point. Distance and mitre
limit are per-frame. Which side of a vertex is the inside of its turn is an exact orientation sign, so
the join is on the right side where two edges nearly reverse (the tip of a sliver thinner than one float32
step). It is render-grade: GEOS loop removal is not done, so tight inside corners can
self-cross. GEOS clamps <code>quad_segs</code> to at least 8, so round-join parity is pinned at 8 and 16; GEOS
leaves the corner at a ring's first vertex open on the outside and this closes it. Points were within 2e-4
of Shapely 2.1.2. Planar only (<code>spatialContext</code> defaults to planar; a longitude/latitude context throws,
so project first with <code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>), rings are implicit-closed.
Both <code>GPUOffsetCurve</code> and <code>GPUVertexSnap</code> measure distance and reject <code>local-lambert-equal-area</code> frames.</p>
<p><code>GPUVertexSnap</code> is the vertex-to-vertex subset of <code>shapely.snap</code>: each vertex with a reference vertex
strictly closer than the per-frame <code>tolerance</code> moves to the nearest one (lowest row on ties) and the layout
is unchanged. Optional pairwise mode (<code>featureOffsets</code> and <code>referenceOffsets</code>) and <code>output.referenceRows</code>.
Its <code>GPUVertexSnapOutput</code> contains <code>positions: GraphDataView&#x3C;'float32x2'></code>, one row per input
vertex, and optional <code>referenceRows: GraphDataView&#x3C;'uint32'></code> in that same input-vertex domain.
The latter indexes <code>referencePositions</code>, or is <code>GPU_VERTEX_SNAP_NO_REFERENCE</code> (<code>0xffffffff</code>)
when no reference wins. It has no compact status, offsets, count or overflow output.
The outputs may share a buffer if their aligned storage binding ranges are disjoint.
The tolerance must be non-negative and round to a finite <code>float32</code>. Distance comparisons use
squared <code>float32</code> distances with scaling at extreme magnitudes.
Pairwise mode and global reference sets of at most 64 vertices use a linear search. Larger global
reference sets use a BVH. Segment insertion and snapping onto segments, which GEOS also does, are out of scope.
It matched Shapely on 60 random lines.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUOffsetCurve */}</p>
<p><a href="/luma-contributors/fn/offset-curve">View Offset curve (datum)</a></p>
<p><a href="/luma-contributors/fn/offset-curve">View Offset curve (kernel)</a></p>
<p><a href="/luma-contributors/fn/offset-curve">View Offset curve (graph)</a></p>
<p>{/* lens:GPUVertexSnap */}</p>
<p><a href="/luma-contributors/fn/vertex-snap">View Vertex snap (datum)</a></p>
<p><a href="/luma-contributors/fn/vertex-snap">View Vertex snap (formula)</a></p>
<p><a href="/luma-contributors/fn/vertex-snap">View Vertex snap (kernel)</a></p>
<p><a href="/luma-contributors/fn/vertex-snap">View Vertex snap (graph)</a></p>
<p>{/* parameters: GPUOffsetCurve generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuoffsetcurve-parameters"><code>GPUOffsetCurve</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUOffsetCurve</code>.</p>
<ul>
<li>Packer: <code>getGPUOffsetCurveParameterValues(settings)</code>, writes <code>GPU_OFFSET_CURVE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUOffsetCurveParameterValues</code>:</p>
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
<td><code>distance</code></td>
<td><code>number</code></td>
<td>Signed offset in position units: positive is the left of the line direction, negative the right.</td>
</tr>
<tr>
<td><code>mitreLimit</code> (optional)</td>
<td><code>number</code></td>
<td>Mitre length over <code>abs(distance)</code> beyond which a mitre corner is clipped. Default 5, at least 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPUVertexSnap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuvertexsnap-parameters"><code>GPUVertexSnap</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUVertexSnap</code>.</p>
<ul>
<li>Packer: <code>getGPUVertexSnapParameterValues(parameters)</code>, writes <code>GPU_VERTEX_SNAP_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVertexSnapParameterValues</code>:</p>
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
<td><code>tolerance</code></td>
<td><code>number</code></td>
<td>Snap radius in position units. A vertex snaps when a reference vertex is strictly closer.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupolygonoverlay-and-gpubuffersurface"><code>GPUPolygonOverlay</code> and <code>GPUBufferSurface</code></h3>
<p><code>GPUPolygonOverlay</code>: Optional <code>featureSources</code> publishes representative retained-boundary source row,
operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and
positive shader values must survive float32 conversion.</p>
<p><code>GPUBufferSurface</code>: Optional <code>featureSources</code> publishes representative retained-boundary source row,
operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and
positive shader values must survive float32 conversion.</p>
<p><strong><code>GPUPolygonOverlay</code></strong> — Computes intersection, union, difference, symmetric difference or dissolve of planar polygon sets as compact polygons.</p>
<p><a href="/luma-contributors/fn/polygon-overlay">View Polygon overlay (result)</a></p>
<p><strong><code>GPUBufferSurface</code></strong> — Buffers lines or polygons by a signed distance into dissolved polygons, with round, mitre or bevel joins.</p>
<p><a href="/luma-contributors/fn/buffer-surface">View Buffer surface (result)</a></p>
<p>Maximum (<code>GPUPolygonOverlay</code>): both operands together have at most <code>getGPUSegmentIntersectionMaximumVertexCount(device)</code> (4194304 on a default device: the 32-byte segment-table row per vertex must fit one storage binding) <code>positions</code> rows plus one per ring. Those rows plus <code>capacity.intersections</code> must also fit <code>floor(device.limits.maxStorageBufferBindingSize / 128)</code>: snap rounding keeps four diagonal vertices per hot pixel in the segment table. This is a device-derived limit of 1,048,576 on a 128 MiB device or 8,388,608 on a 1 GiB device, not a fixed row cap. The 23-bit lattice keys encode coordinates, independently of the row count.</p>
<p><code>GPUBufferSurface</code> maximum: the boundary rows (raw offset-curve rows plus one closing vertex per raw ring, <code>(1 + 2 * rowsPerVertex) * vertices + 3 * rings</code> for polygons) plus <code>capacity.intersections</code> are at most <code>getGPUBufferSurfaceMaximumBoundaryRowCount(device)</code> (1,048,576 on a default device, a quarter of the overlay's segment table); 17 rows per vertex for the default round joins.</p>
<p>Both classes are planar only: <code>spatialContext</code> defaults to native planar coordinates and a longitude-latitude context throws. <code>GPUBufferSurface</code> measures distance and rejects <code>local-lambert-equal-area</code> frames; its distance is in position units, so project first (<code>createGPULocalFrame</code>, <code>GPULocalFrameProjection</code>) and buffer in the frame's meters; buffering degrees gives an ellipse on the ground.</p>
<p><code>GPUPolygonOverlay</code> produces polygon geometry for <code>intersection</code>, <code>union</code>, <code>difference</code>,
<code>symmetric-difference</code>, and unary <code>dissolve</code>. It combines both operand boundaries and nodes them by
snap rounding on a lattice (<code>vertexTolerance</code> is the grid: the step is the smallest power of two
that is at least <code>vertexTolerance</code>, at least 2^-22 of the input extent and at least 2^-24 of the
largest coordinate magnitude (one float32 step there, so every lattice point is a float32 value),
anchored at a multiple of the step, so a power-of-two <code>vertexTolerance</code> reproduces shapely
<code>grid_size</code> and GEOS fixed precision whenever float32 can store that grid at the coordinates of the
data; at a projected northing of 4,000,000 the step is 0.25 to 0.5 whatever the tolerance, so use
coordinates relative to a local origin for a finer result). Vertices and crossings are rounded to the lattice, every edge is rerouted through the
hot pixels it passes, and the resulting pieces meet only at shared lattice vertices; coincident
pieces are bit-identical. The faces are then labelled without testing pieces against rings: one
ray toward +x per group of coincident pieces finds the nearest group to its right (exact predicates
on the lattice, a BVH walk), and pointer jumping along those parents sums the winding number of
each polygon beside each group and then the number of covering polygons of each operand. A group
is kept where the Boolean result changes across it, oriented with the result interior on the left,
and the kept edges are assembled into shells and holes by exact vertex matching. The result is
compact polygon geometry rather than a face mask, with every vertex on the lattice. For valid
pointwise lattice-rounded operands, the result equals GEOS OverlayNG with <code>grid_size</code> applied to
those operands (shapely on <code>set_precision(..., mode='pointwise')</code> inputs). Invalid rounded rings
retain the specified winding-rule meaning on their snap-rounded linework; GEOS polygon overlay on
invalid operands is not the oracle. In the three <code>crowded-pixel</code> intersection fixtures (grid sizes
0.25, 1 and 1/64), rounding makes both star rings self-touch with retraced spikes. The even-odd
result has one ring and lattice area 2.5, while GEOS 3.14.1 returns four polygons with area 53.5.
For example, lattice point <code>(31.25, 29.5)</code> has operand windings <code>(0, 1)</code> yet lies in that GEOS
intersection. GEOS raises for union, difference and symmetric difference on these same inputs.
The fixtures retain the GEOS output, validity reasons and counterexample alongside an independent
exact rational snap-rounding and winding oracle; this difference is specific to invalid operands.
<code>output.boundary</code> retains the operand and source feature of one row per kept group (the first piece
of the group in lattice order, so a boundary shared by two features reports one of them).</p>
<p>Operand membership follows <code>fillRule</code>, applied to the winding number <code>w</code> of all rings of one
polygon (counter-clockwise +1, clockwise -1). The default <code>'even-odd'</code> keeps <code>w</code> odd, which is the
shell-and-holes reading for valid polygons and also defines self-touching or self-crossing rings,
holes outside their shell and overlapping holes. <code>'positive'</code>, <code>'negative'</code> and <code>'nonzero'</code> keep <code>w > 0</code>, <code>w &#x3C; 0</code> and <code>w != 0</code>,
so regions a raw boundary covers twice stay inside; a point is in the operand when it is inside any
polygon. Every decision is exact: coordinates are lattice integers, crossings are rounded by exact
integer division and ordered along the ray with 96-bit integer arithmetic. Noding reports
uncertain segment pairs, non-finite vertices and candidate loss from either intersection BVH
through <code>candidateOverflow</code>, and final output capacity loss
through <code>overflow</code>. An uncertainty counter is diagnostic; omitting it does not clear incompleteness.
<code>uncertainCount</code> counts uncertifiable retained segment pairs, rather than rejected input vertices.
The current snap-rounding path classifies finite integer endpoints in <code>[0, 2^22 + 1]</code>, within the
exact predicate's supported exponent span, so its expected uncertainty count is zero. Non-finite
or unrepresentable input still sets <code>candidateOverflow</code> even when <code>uncertainCount</code> is zero and
even when the counter is omitted. After correcting the input, the next submission rewrites both
diagnostics. Always inspect <code>candidateOverflow</code> as well as <code>overflow</code> before consuming results.
The optional <code>output.status.requiredRingCount</code> is the unclamped ring (shell plus hole) requirement
of the assembly, for sizing the output ring capacity, and the optional <code>ringCount</code> is the number of
rings written. There is no <code>output.status.requiredCount</code>: contributor contract rule 8 reserves it
for features, and the unclamped feature count is not known once rings were dropped. An output
polygon is a piece of operand unions and can cover several input features, so it has no single
source row and <code>output.geometry</code> has no <code>sourceIds</code> (a view passed there throws); provenance is per
boundary edge (<code>output.boundary.operandIds</code>, <code>sourceFeatureIds</code>). <strong>Breaking (2026-11-10):</strong>
<code>status.requiredCount</code> (it held the ring requirement) and the deprecated <code>geometry.sourceIds</code> (it
held the output row index) are removed. A <code>GPULabelPoint</code> joined to each operand with
<code>GPUPointInPolygonJoin</code> identifies features containing that point, not every source under the output
polygon. For example, dissolving adjacent parcels <code>[0,1] × [0,1]</code> and <code>[1,2] × [0,1]</code> yields one shell,
but the interior point <code>(0.5,0.5)</code> belongs only to the first parcel. Even all matches at that point
cannot recover the second parcel. For membership, join each output polygon to each operand with an
explicit polygon relation, such as positive-area interior intersection, and record boundary-only
contacts separately. Attribute preservation requires a relation with output feature row, operand
and source row. Optional <code>featureSources</code> reports a representative retained boundary owner and
whether retained boundary ownership is mixed; it does not enumerate that membership relation.
Boundary <code>sourceFeatureIds</code> maps each retained edge through its operand's caller <code>sourceIds</code> when
supplied, falling back to its feature row otherwise. Representative <code>featureSources.sourceRows</code>
always contains row indices, selected before caller identities are published. Assembly and
representative-owner selection use source rows internally; the final row-to-caller-ID publication
maps boundary <code>sourceFeatureIds</code> through the corresponding operand's <code>sourceIds</code>, after assembly
and representative selection. Each supplied identity view must hold at least one entry per feature
and be disjoint from output buffers.</p>
<p>Both operand geometry maps and their view identities are captured once at construction,
including inherited accessor-backed ID columns. Deleting or replacing caller map entries
later does not change published boundary provenance. Buffer contents remain GPU-resident data.
Assembly and representative selection retain source rows; only final boundary publication
maps those rows through the captured caller-ID views.
<code>GPUBufferSurface</code> has the same output and dissolves all features into one surface.
Both classes accept only the status views they publish: top-level <code>count</code>, <code>overflow</code>,
<code>candidateOverflow</code>, optional <code>ringCount</code>, <code>requiredRingCount</code>, <code>uncertainCount</code> and
<code>nodedSegmentRequiredCount</code>; boundary status has <code>count</code>, <code>requiredCount</code>, <code>overflow</code> and
<code>candidateOverflow</code>. Other status views throw at construction, including <code>invalidCount</code>,
<code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>approximation</code>, because this pipeline
does not compute those diagnostics. Omit them and inspect the documented overflow flags and
top-level uncertainty counter. Boundary uncertainty is included in <code>candidateOverflow</code>; a
boundary <code>uncertainCount</code> view is refused.
Status fields are captured once at construction, including inherited and non-enumerable known
fields. Supplying a refused view through either form still throws. Replacing a status member on
the caller's object afterwards does not redirect deferred graph construction.
Declared constructor fields, the output descriptor and its boundary descriptor are also read
once. Inherited options such as <code>fillRule</code> retain their value, and endpoint bindings use the same
boundary descriptor as the validated status views. Result-only ring counters are refused at the
boundary location, including inherited and non-enumerable views.
The buffer and overlay demos suppress drawable rings while either completeness flag is set;
clearing both flags allows retained geometry to be drawn on the next submission.
Optional <code>output.status.nodedSegmentRequiredCount</code> reports the unclamped piece count for
<code>capacity.nodedSegments</code> (exact when <code>candidateOverflow</code> is zero). Once boundary overflow is zero,
size the three output offset arrays to <code>requiredRingCount + 1</code> and positions to
<code>output.boundary.status.requiredCount + requiredRingCount</code> (one closing vertex per ring).
Ring capacity is independent of input feature count: the A/B star-grid intersection at 1,000
vertices per operand needs 521 rings, exceeding its former 512-ring allocation. Each additional
ring needs 12 bytes across the caller's offset arrays, plus assembly scratch. For the
snap noder, expanded input rows <code>V</code> and crossing capacity <code>I</code> reserve <code>V + I</code> hot pixels; their
diagonal segment table alone needs <code>128 * (V + I)</code> bytes. Incidence capacity is
<code>max(nodedSegments + V, 2 * (V + I))</code>, with twice that many candidate pairs. Size from reported
requirements before timing repeated runs; reject truncated candidate plans. Boundary groups are
already unique, so overlay assembly skips the redundant opposing-edge cancellation search.</p>
<p><code>GPUBufferSurface</code> is the topology-producing counterpart of <code>GPUOutlineGeometry</code> and
<code>GPUOffsetCurve</code>. Consecutive duplicate vertices are dropped from lines and rings first, and a
polygon ring's closing vertex is dropped when it repeats the first (GeoJSON and GeoArrow rings are
closed, the offset curve needs open rings). Lines receive independent left and right offsets plus
<code>round</code>, <code>flat</code>, or <code>square</code> caps and emit their clockwise outline. Polygons are a union of simple
pieces: the polygon itself (rings normalized to counter-clockwise shells and clockwise holes, then
reversed) plus the stroke of every ring, the region between its two closed offset rings at <code>+|d|</code>
and <code>-|d|</code>; a positive distance keeps polygon plus strokes, a negative one polygon minus strokes.
Inside turns of buffer offsets meet at the offset-line intersection while it lies on both offset
segments and are otherwise routed through the input vertex (the GEOS buffer rule), so tight
switchbacks keep a consistent winding. A ring whose envelope is narrower than <code>2|d|</code> (the GEOS eroded-ring
test) drops its offset toward its own interior, so the stroke covers that whole interior. Both paths
finish with the same noding and dissolve as overlay, using the <code>'negative'</code> winding fill rule, so
regions the raw boundaries cover twice (hairpins closer than twice the distance, self-crossing lines,
slots narrower than twice the distance) stay inside, holes a positive buffer collapses disappear, holes
a negative buffer merges through a thin wall join, and necks thinner than twice the distance split, as
in <code>shapely.buffer</code>. Checked on hairpin, figure-eight, slot, thin-neck, collapsed-hole and thin-wall
shapes. A polygon ring of <code>n</code> vertices contributes <code>n (1 + 2 rowsPerVertex)</code> raw boundary rows, so
size <code>capacity</code> for about twice the segments of a plain ring offset. Joins are <code>round</code>, <code>mitre</code>, or <code>bevel</code>; round resolution is controlled by <code>quadSegments</code>.
Positive polygon distances grow shells and shrink holes, negative distances do the reverse, and
non-positive line distances produce an empty surface.</p>
<p>Both contributors are planar float32 operations with explicit <code>intersections</code> and <code>nodedSegments</code>
workspace capacities plus caller-owned boundary, ring, and vertex capacities. <code>candidateOverflow</code>
means arrangement construction was incomplete, including uncertifiable predicates and non-finite
input, as well as open assembly edges and continuation conflicts. Those assembly losses set
<code>candidateOverflow</code> even when final vertex, ring and boundary capacities have spare room; increasing
only final capacity does not certify the result. Geometry, boundary provenance and representative
<code>featureSources</code> are eligible only when both <code>output.status.overflow</code> and
<code>output.status.candidateOverflow</code> are zero.
<code>overflow</code> covers capacity loss in noded segments, compact boundary or
polygon capacity. Capacity, optional outputs, join/cap style, and topology are compile-time; distance
and mitre limit remain GPU parameters and can change per encoding.</p>
<p>Plan overlays before allocating recipe resources with the published dimensions-only planner, then
preflight existing views before registering stages. Their public signatures are:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPolygonOverlayPlanningProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPolygonOverlayProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPolygonOverlayPlan</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planGPUPolygonOverlay</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayPlanningProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> preflightGPUPolygonOverlay</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>Import both functions and their overlay types from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>; <code>Device</code> is from <code>@luma.gl/core</code> and
<code>GPUCommandGraph</code> from <code>@luma.gl/graph/gpu-core</code>. The planner needs only the device and dimensions:
<code>left: {vertexCount, ringCount}</code>, optional <code>right</code> with the same fields,
<code>output: {vertexCapacity, ringCapacity, boundaryCapacity}</code>, <code>capacity: {intersections, nodedSegments}</code>,
<code>operation</code> and <code>vertexTolerance</code>, plus optional <code>id</code>, <code>fillRule</code>, <code>leafCapacity</code>, <code>spatialContext</code>
and <code>rightSpatialContext</code>. Operand counts are total allocated rows, including padding, not live
counts; output capacities are vertex, ring and segment rows respectively. Dissolve accepts only
<code>left</code>; other operations require <code>right</code>. The planner validates options, dimensions and derived
device scratch-binding limits without a graph or allocation, so a recipe can plan every overlay
before its first allocation. Resident preflight takes the full constructor props, additionally
checks resident binding ranges and graph ownership, and does not mutate the graph.</p>
<p>Both return a frozen <code>GPUPolygonOverlayPlan</code> with <code>expandedVertexCount</code>, <code>inputRingCount</code>,
<code>hotPixelCapacity</code>, <code>nodedSegmentCapacity</code>, <code>boundaryCapacity</code>, <code>outputRingCapacity</code> and
<code>outputVertexCapacity</code>. <code>expandedVertexCount</code> is allocated operand vertex rows plus input ring
rows; <code>hotPixelCapacity</code> adds <code>capacity.intersections</code>. These allocation checks do not certify
runtime completeness: read both overflow flags after each submission.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUPolygonOverlay */}</p>
<p><a href="/luma-contributors/fn/polygon-overlay">View Polygon overlay (datum)</a></p>
<p><a href="/luma-contributors/fn/polygon-overlay">View Polygon overlay (kernel)</a></p>
<p><a href="/luma-contributors/fn/polygon-overlay">View Polygon overlay (graph)</a></p>
<p>{/* lens:GPUBufferSurface */}</p>
<p><a href="/luma-contributors/fn/buffer-surface">View Buffer surface (kernel)</a></p>
<p><a href="/luma-contributors/fn/buffer-surface">View Buffer surface (graph)</a></p>
<p>{/* parameters: GPUBufferSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpubuffersurface-parameters"><code>GPUBufferSurface</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUBufferSurface</code>.</p>
<ul>
<li>Packer: <code>getGPUOffsetCurveParameterValues(settings)</code>, writes <code>GPU_OFFSET_CURVE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUOffsetCurveParameterValues</code>:</p>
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
<td><code>distance</code></td>
<td><code>number</code></td>
<td>Signed offset in position units: positive is the left of the line direction, negative the right.</td>
</tr>
<tr>
<td><code>mitreLimit</code> (optional)</td>
<td><code>number</code></td>
<td>Mitre length over <code>abs(distance)</code> beyond which a mitre corner is clipped. Default 5, at least 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupolygonoverlaywithmembership"><code>GPUPolygonOverlayWithMembership</code></h3>
<p>Compute even-odd planar overlay and look up the original feature rows that contribute interior
area to each assembled polygon. Import <code>GPUPolygonOverlayWithMembership</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply the same packed operands, operation,
snap tolerance, arrangement capacities, geometry, boundary and status ports as for
<a href="#gpupolygonoverlay-and-gpubuffersurface"><code>GPUPolygonOverlay</code></a>, with the additional
<code>output.membership.left</code> port and, for binary operations, <code>output.membership.right</code>. Each
operand also needs polygon input that satisfies the predicate join’s validity rules. Omit the
right operand, its membership port and its candidate capacity for <code>dissolve</code>.</p>
<p>Each relation has equal-capacity packed <code>uint32</code> views <code>leftRows</code> and <code>rightRows</code>, ordered by
assembled polygon row and then input feature row. Use <code>rightRows</code> to look up source IDs or
attribute columns in that operand. A wholly interior source can be a member without supplying a
retained edge. The relation compares the snapped result against the original input, so a
snap-induced sliver can affect membership. Point and edge contacts contribute no pairs.</p>
<table>
<thead>
<tr>
<th>Membership status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of live pairs that fit the destination.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Matches among retained candidates before pair truncation. Candidate loss makes this a lower bound.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Pair capacity dropped matches.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>The join lost candidates or inherited an incomplete overlay result.</td>
</tr>
<tr>
<td><code>uncertainCount</code></td>
<td>Candidate classifications that used the uncertified fallback.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when pair overflow, candidate overflow and uncertainty are all zero.</td>
</tr>
</tbody>
</table>
<p>All supplied scalar status destinations have exactly one <code>uint32</code> row. Use distinct writable
ranges disjoint from the original operands. Both source and assembled polygons must satisfy the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpuspatialpredicatejoin"><code>GPUSpatialPredicateJoin</code></a> geometry contract.
<code>candidateCapacity</code> sets optional independent caps for <code>left</code> and <code>right</code>. The length of each
pair view sets that operand's pair cap. The overlay and both joins share the 32,768-command
budget. <code>estimatedCommandNodeCount</code> includes all stages and certificates. Input view contents
can change between submissions. View shapes, capacities, operation and tolerance are fixed at
construction.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPolygonOverlayWithMembership,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonOverlayWithMembershipProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOverlayWithMembership</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayWithMembershipProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonOverlayWithMembership</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>{/* lens:GPUPolygonOverlayWithMembership */}</p>
<h3 id="gpubuffersurfacewithmembership"><code>GPUBufferSurfaceWithMembership</code></h3>
<p>Buffer packed planar lines or polygons and look up the original feature rows that intersect each
result polygon’s interior. Import <code>GPUBufferSurfaceWithMembership</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply the geometry, shared parameters,
joins and caps, snap tolerance, arrangement capacities and caller-owned output ports of
<a href="#gpupolygonoverlay-and-gpubuffersurface"><code>GPUBufferSurface</code></a>, plus <code>output.membership</code>.
Allocate <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code> with the same length, one more
than the ring capacity. Supply <code>count</code>, <code>overflow</code> and <code>candidateOverflow</code> in both geometry
and boundary status, plus <code>requiredCount</code> in boundary status. Use one <code>uint32</code> per status field.</p>
<p>The optional <code>distances</code> view holds one packed <code>float32</code> value per logical input feature,
including empty features. All parts of a multipart feature share its value. Each value
overrides <code>parameters[0]</code>, and <code>parameters[1]</code> remains the shared mitre limit. Distances use
planar position units. Negative polygon distances erode. Zero carries a polygon through the
snap-rounded arrangement. Non-positive line distances produce empty buffers. A nonfinite
per-feature distance withholds its source buffer and sets geometry <code>candidateOverflow</code>. The same flag
reports nonfinite owned line positions even when the distance suppresses the stroke. The
independent path drops triangular insets at the inradius threshold.</p>
<p>With the default <code>dissolve: true</code> and a scalar distance, geometry, ordering and boundary IDs
come directly from <code>GPUBufferSurface</code>. With per-feature distances, one arrangement repairs each
source buffer before a final union. Set <code>dissolve: false</code> to retain overlaps. This path publishes
whole source buffers in input order, using the ordinary assembler’s order within each source.
Destination overflow retains a prefix of whole source buffers. An incomplete independent
arrangement withholds that source, and loss in a source arrangement becomes geometry candidate
loss in the dissolved result. Final dissolve reports noding exhaustion as <code>candidateOverflow</code>.
Selected edge counts and required versus written ring counts preserve destination overflow
diagnostics even when noding also runs out of capacity. On the independent route, the optional
<code>output.status.uncertainCount</code> saturating-adds
evidence from every source arrangement, including withheld sources, and the final dissolve when
used. <code>output.status.nodedSegmentRequiredCount</code> reports peak noding demand across those
arrangements and can be a lower bound after candidate loss.</p>
<p>Supply valid packed planar geometry for the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpuspatialpredicatejoin"><code>GPUSpatialPredicateJoin</code></a>. <code>leftRows</code> and
<code>rightRows</code> are equal-capacity packed <code>uint32</code> views of <code>(output polygon row, original logical feature row)</code> pairs in that order. Polygon sources must share positive interior area and line
sources must share positive length through the output interior. A wholly covered source can
appear without supplying a boundary edge. The join uses topology tests at stored coordinates and
reports uncertified classifications. Snap rounding can change membership near a touch.
<code>sourceIds</code>, when supplied, control the boundary identity column. Optional <code>featureSources</code>
records representative boundary provenance separately from the compact relation.</p>
<p>Each membership status destination holds one <code>uint32</code>. The published relation ends before the
first output polygon affected by candidate or pair truncation. Read only the first <code>count</code> pairs.</p>
<table>
<thead>
<tr>
<th>Membership status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of published pairs in whole output polygon groups.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Classified matches before publication. This can be a lower bound after candidate loss.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>The pair destination was too small for the classified matches.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Candidates were lost or geometry generation reported incomplete output.</td>
</tr>
<tr>
<td><code>uncertainCount</code></td>
<td>Number of candidate classifications using the uncertified fallback.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when geometry, the candidate join, classification and pair publication preserved the whole relation. Retained pairs are provisional when this is zero.</td>
</tr>
</tbody>
</table>
<p><code>candidateCapacity</code> bounds the join’s bounding-box candidates. The command estimate for
arrangements, the join and publication is capped at 32,768. The independent route sizes its
work from the allocated inputs and outputs, including spare capacity. Each source arrangement
shares the caller’s ring and vertex capacity limits. Dissolve reserves those capacities once per
source in its grouped workspace and remains subject to device binding limits. Contents of the
input geometry, source IDs, parameter and distance buffers can change on replay. View shapes,
options, capacities and spatial context are fixed at construction.</p>
<p>{/* lens:GPUBufferSurfaceWithMembership */}</p>
<p>{/* parameters: GPUBufferSurfaceWithMembership generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpubuffersurfacewithmembership-parameters"><code>GPUBufferSurfaceWithMembership</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUBufferSurfaceWithMembership</code>.</p>
<ul>
<li>Packer: <code>getGPUOffsetCurveParameterValues(settings)</code>, writes <code>GPU_OFFSET_CURVE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUOffsetCurveParameterValues</code>:</p>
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
<td><code>distance</code></td>
<td><code>number</code></td>
<td>Signed offset in position units: positive is the left of the line direction, negative the right.</td>
</tr>
<tr>
<td><code>mitreLimit</code> (optional)</td>
<td><code>number</code></td>
<td>Mitre length over <code>abs(distance)</code> beyond which a mitre corner is clipped. Default 5, at least 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpufeatureconflation"><code>GPUFeatureConflation</code></h3>
<p>Compare building footprints, parcels or other bounded polygon features in one planar frame. Pass
baseline geometry as <code>left</code> and revised geometry as <code>right</code>. Each packed port has float32 XY
<code>positions</code> and <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>. Each polygon's first ring
is its shell. Either winding is accepted for shells and holes. Rings close implicitly. A repeated
closing vertex counts against the vertex budget. Supply valid OGC polygons with holes inside their
shells and disjoint multipolygon interiors.</p>
<p>Use a float32 <code>GPUParameterBuffer</code> of length <code>GPU_FEATURE_CONFLATION_PARAMETER_LENGTH</code>, packed by
<code>getGPUFeatureConflationParameterValues</code>. Add the contributor with <code>graph.add(contributor)</code>.
Changes to coordinates, offsets and packed thresholds can replay on the compiled graph. Rebuild to
change graph views, spatial contexts, <code>maximumVerticesPerFeature</code> or <code>maximumIterations</code>.</p>
<p>The spatial-join BVH indexes eligible right features. A pair qualifies when the gap between the
original bounding boxes on each axis is at most <code>searchDistance</code>. Touching intervals have zero gap.
The count and write passes use the same predicate, with exact stored-coordinate comparisons at
rounding ties. The pair prefix has uint32 <code>leftRows</code> and <code>rightRows</code> in lexicographic row order.</p>
<table>
<thead>
<tr>
<th>Pair view</th>
<th>Packed columns</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>distances</code> (<code>float32x4</code>)</td>
<td>Boundary Hausdorff, centroid distance, principal-axis separation in radians, centroid-aligned boundary Hausdorff.</td>
</tr>
<tr>
<td><code>scores</code> (<code>float32x3</code>)</td>
<td>Intersection over union (IoU), smaller area divided by larger area, combined similarity.</td>
</tr>
</tbody>
</table>
<p>IoU uses signed triangle intersections with ring-local origins. A pair is unresolved if translating
a fan materially changes its area. Both Hausdorff distances follow the GEOS discrete boundary
definition with default vertex sampling, taking the larger directed vertex-to-segment distance over
all boundary rings. For the aligned distance, each footprint is centered on its own centroid.
Orientation is the shortest separation between undirected area principal axes. When either
central moment tensor's eigenvalue gap is at most 10⁻⁵ times its trace, the orientation difference
is zero. All distances use the input coordinate unit.</p>
<p>The combined score is <code>0.35 × IoU + 0.20 × distanceSimilarity(Hausdorff) + 0.20 × distanceSimilarity(centroidOffset) + 0.10 × (1 − angle/(π/2)) + 0.15 × areaRatio</code>,
where <code>distanceSimilarity(d) = max(0, 1 − d/distanceScale)</code>. Each feature picks its highest
eligible float32 score at or above <code>minimumMatchScore</code>, breaking ties by the smaller opposite
feature index. One mutual-best pass keeps a pair when both features choose it.</p>
<p>The overlap graph includes every pair with positive IoU at or above <code>minimumGroupIoU</code>, independent
of the matches. The component ID is the smallest node in the component, with all left rows followed
by all right rows. A component with one left and several right features is a split. A component
with several left and one right feature is a merge. A component with several features on both sides
is reshaped. Outside these groups, matched rows are unchanged if they meet the unchanged IoU and
boundary thresholds. A moved match exceeds <code>unchangedDistance</code> in centroid displacement and meets
the aligned boundary, area and orientation thresholds. Other matches are reshaped. Unmatched left
and right rows are removed and added, respectively.</p>
<p><code>output.left</code> and <code>output.right</code> each contain a uint32 row per input feature in <code>matchRows</code>,
<code>componentRows</code>, <code>changeClasses</code> and <code>validity</code>. Interpret the classes with
<code>GPU_FEATURE_CONFLATION_CHANGE</code>. Missing matches, isolated components and invalid class codes use
<code>GPU_FEATURE_CONFLATION_NO_ROW</code>.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>requiredCount</code>, <code>overflow</code></td>
<td>Live candidate prefix, exact pair requirement over indexed features, and whether capacity truncated that prefix.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Features excluded for unsafe offsets, empty or degenerate geometry, vertex cap, or unsupported coordinates or moments.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Retained pairs with NaN metrics due to numerical uncertainty or invalid packed parameters.</td>
</tr>
<tr>
<td><code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code></td>
<td>Executed component rounds and whether overlap labelling reached a fixed point within the budget. The final edge check can certify the last productive round.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>All inputs admitted, parameters valid, all indexed candidates retained and scored, and overlap labelling converged.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for discrete boundary Hausdorff.</td>
</tr>
</tbody>
</table>
<p>Read <code>complete</code> before accepting the full result. Pair overflow, bad parameters or unresolved
pairs clear every feature validity and publish missing row and class codes. On component budget
exhaustion, the contributor retains matches and provisional labels and classes with <code>complete = 0</code>.
Provisional component roots can vary with GPU execution order. Pair output tails are unspecified.
Poorly conditioned slivers and float32 rounding near thresholds can affect decisions.</p>
<p>Each side accepts at most 16,384 features. <code>maximumVerticesPerFeature</code> accepts 3 to 64
(default 64), <code>maximumIterations</code> accepts 0 to 256 (default 32), and all four pair columns must
have the same capacity of 1 to 262,144 rows. Device storage limits apply. Component labelling
with both sides populated and a positive budget requires 256-invocation compute workgroups.
Coordinates must be zero or normal float32 values with magnitude at most 10¹². Each ring and
feature needs a normal float32 area. Distance settings accept [0, 4 × 10¹²], with a minimum of
10⁻³⁰ for <code>distanceScale</code>. IoU, combined score and area ratio use [0, 1]. Orientation uses [0, π/2].</p>
<p>{/* lens:GPUFeatureConflation */}</p>
<p>{/* parameters: GPUFeatureConflation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpufeatureconflation-parameters"><code>GPUFeatureConflation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFeatureConflation</code>.</p>
<ul>
<li>Packer: <code>getGPUFeatureConflationParameterValues(parameters?)</code>, writes <code>GPU_FEATURE_CONFLATION_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFeatureConflationParameterValues</code>:</p>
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
<td><code>searchDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Expand the left bounding box by this distance on each axis. Default 1.</td>
</tr>
<tr>
<td><code>distanceScale</code> (optional)</td>
<td><code>number</code></td>
<td>Length at which the boundary and centroid distance similarity terms reach zero. Default 2.</td>
</tr>
<tr>
<td><code>minimumMatchScore</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum combined score for a pair to compete in mutual-best matching. Default 0.35.</td>
</tr>
<tr>
<td><code>minimumGroupIoU</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum positive IoU for an edge in the overlap graph. Default 0.15.</td>
</tr>
<tr>
<td><code>minimumUnchangedIoU</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum IoU for an unchanged match. Default 0.98.</td>
</tr>
<tr>
<td><code>unchangedDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum boundary distance for unchanged, and minimum exclusive centroid displacement for moved. Default 0.05.</td>
</tr>
<tr>
<td><code>maximumMovedShapeDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum centroid-aligned boundary distance for moved. Default 0.1.</td>
</tr>
<tr>
<td><code>minimumMovedAreaRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum area ratio for moved. Default 0.95.</td>
</tr>
<tr>
<td><code>maximumMovedOrientationDifference</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum axial angle difference in radians for moved, in [0, π/2]. Default 0.1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuobjectlineage"><code>GPUObjectLineage</code></h3>
<p>Chain adjacent polygon surveys into stable object IDs, change events and per-object geometry
histories. Import <code>GPUObjectLineage</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>Declare each epoch with packed float32 <code>areas</code> and <code>lengths</code> in the same feature order as the
conflation inputs. <code>lengths</code> holds polygon perimeters, including hole boundaries. Keep units
consistent across epochs. Add one <a href="#gpufeatureconflation"><code>GPUFeatureConflation</code></a> per adjacent
pair to the same command graph. Pass each producer's <code>output</code> as <code>transitions[k].conflation</code>
and its original parameter view as <code>transitions[k].parameters</code>. Transition <code>k</code> connects
epoch <code>k</code> with epoch <code>k + 1</code>. Add <code>new GPUObjectLineage({epochs, transitions, output})</code>
with <code>graph.add(contributor)</code>.</p>
<p>The operator uses direct overlap edges in components with multiple members on either side.
Each edge must meet the conflation run's group IoU threshold. Other components use certified
mutual-best matches. A mutual match touching a multi-member component must also qualify as
a group edge. Candidate IoU and similarity must be finite in <code>[0, 1]</code>.</p>
<p>An observation row is the zero-based feature index across the concatenated epochs. Each
parent offers its ID to its lowest-index linked child. Each child takes the smallest
offered ID or starts a new ID at its own observation row. Lower IDs correspond to earlier
birth epochs, then earlier feature rows. IDs are unique within each epoch, and appending an
epoch preserves earlier IDs. The assignment can start fresh IDs in a many-to-many component
even when a different assignment could retain more IDs. An observation after a gap starts a
fresh identity.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>objectIds</code></td>
<td>One uint32 ID per observation in input order.</td>
</tr>
<tr>
<td><code>history</code></td>
<td>One row per observation, sorted by object ID and epoch. Columns are <code>objectIds</code>, <code>observationRows</code>, <code>epochs</code>, float32x2 <code>geometryMetrics</code> (area, perimeter) and uint32 <code>validity</code>.</td>
</tr>
<tr>
<td><code>events</code></td>
<td>Equal-capacity columns <code>epochs</code>, <code>eventTypes</code>, <code>sourceObservationRows</code>, <code>destinationObservationRows</code> and float32 <code>confidence</code>. Endpoint rows index <code>output.objectIds</code>.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One uint32 row each for <code>count</code>, <code>requiredCount</code>, <code>overflow</code>, <code>complete</code>, <code>inputIncomplete</code>, <code>invalidCount</code> and <code>approximation</code>.</td>
</tr>
</tbody>
</table>
<p><code>GPU_OBJECT_LINEAGE_EVENT</code> defines appear, disappear, split, merge, modify and move.
<code>GPU_OBJECT_LINEAGE_NO_ROW</code> (<code>0xffffffff</code>) marks a missing endpoint or ID. Event epochs refer
to the destination epoch. Within an epoch, disappearances are ordered by source row,
appearances by destination row and structural and match events by candidate order. An edge
that both splits and merges emits split before merge. An unchanged link continues its ID
without an event. The first epoch records an appearance for each feature. The last observed
epoch closes the sequence without a terminal disappearance. Confidence is IoU for split
and merge, combined similarity for move and modify, and 1 for certified presence or absence.</p>
<p>Read events through <code>status.count</code>. <code>status.requiredCount</code> reports the total before the
capacity clamp, and <code>overflow</code> flags dropped events. An uncertified transition, malformed
evidence or conflicting association sets <code>inputIncomplete</code>, writes missing IDs and invalid
history in input order, and publishes zero events. Nonfinite or negative metrics invalidate
their history row, replace both metrics with NaN and increment <code>invalidCount</code>. Either sign of
zero is valid. Bad metric rows preserve IDs and events when transitions are certified.
<code>complete</code> certifies the full history and event table when the input is certified, all
metrics are valid and all events fit. <code>approximation</code> is inherited from the conflation runs.</p>
<p>The operator accepts 1–64 epochs, including empty epochs, up to 262,144 observations in
total and up to 262,144 candidate slots per transition. Event slots are the first epoch's row
count plus each transition's left row count, right row count and candidate capacity. The sum
must fit in 1,048,576 slots. Event output capacity is 0–2,097,152 rows. Device storage limits
also apply. Epoch order, views and capacities are fixed at construction. Contents can change
on replay. The history covers area and perimeter from adjacent snapshots. Missing or
occluded observations break the chain across a gap.</p>
<p>{/* lens:GPUObjectLineage */}</p>
<h3 id="gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup"><code>GPUAffineTransform</code>, <code>GPUGeometryOrientation</code>, and <code>GPUGeometryCleanup</code></h3>
<p><strong><code>GPUAffineTransform</code></strong> — Applies a scale, skew, rotation and translation to every vertex, about a point, center or centroid.</p>
<p><a href="/luma-contributors/fn/affine-transform">View Affine transform (result)</a></p>
<p><strong><code>GPUGeometryOrientation</code></strong> — Reverses rings, or orients polygon exteriors clockwise or counter-clockwise, keeping the layout.</p>
<p><a href="/luma-contributors/fn/geometry-orientation">View Geometry orientation (result)</a></p>
<p><strong><code>GPUGeometryCleanup</code></strong> — Snaps vertices to a grid and removes repeated vertices, compacting positions and republishing offsets.</p>
<p><a href="/luma-contributors/fn/geometry-cleanup">View Geometry cleanup (result)</a></p>
<p>All three classes are planar only: <code>spatialContext</code> defaults to native planar coordinates and a longitude-latitude context throws; <code>GPUAffineTransform</code> forwards the resolved context (and its frame) to its measures. <code>GPUGeometryOrientation</code> <code>'orient-polygons'</code> judges ring winding at the lexicographically smallest vertex with exact orientation, so sliver rings are not misjudged by f32 shoelace cancellation (a bow-tie ring is judged by that vertex, like <code>shapely.is_ccw</code>, not by its signed area).</p>
<p>Geometry edits that keep the GeoArrow layout. Polygon inputs take the four-level layout (<code>positions</code>,
<code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>), lines take <code>lineOffsets</code> (plus optional
<code>featureOffsets</code> for multi-lines) and points take <code>positions</code> (plus optional <code>featureOffsets</code>); the output
keeps the input offsets, so pass them with the output <code>positions</code> to the next contributor.
<code>GPUAffineTransform</code> is <code>shapely.affinity</code> (<code>affine_transform</code>,
<code>translate</code>, <code>scale</code>, <code>rotate</code>, <code>skew</code>): either one per-frame matrix packed by
<code>getGPUAffineTransformParameterValues({rotate, scale, skew, translate, origin})</code> (applied as scale, skew,
rotate, translate about one origin) or per-feature <code>featureTransforms</code> (6 floats per feature, Shapely
order). The origin is a point, or <code>'center'</code> or <code>'centroid'</code> computed per feature on the GPU (compile-time
<code>origins</code>); it is computed once from the input, where Shapely recomputes <code>'center'</code> at each step, which
differs only for skew about the center. Agreement was within 0.03 at coordinates near 1e5 (f32 spacing
0.0078).</p>
<p><code>getGPUAffineTransformParameterValues</code> composes the matrix in float64. It throws before writing to the destination array if any matrix, translation or origin word would become nonfinite in float32.</p>
<p><code>GPUGeometryOrientation</code> is <code>shapely.reverse</code> (<code>mode: 'reverse'</code>, polygons or lines) or <code>orient_polygons</code>
(<code>mode: 'orient-polygons'</code>, which needs the four-level polygon layout and a per-frame <code>exteriorClockwise</code>
set by <code>getGPUGeometryOrientationParameterValues</code>). The layout is
unchanged and <code>reversedRings</code> flags are optional. The sign comes from the exact turn at the
lexicographically smallest vertex; self-intersecting rings still need an explicit fill convention.</p>
<p><code>GPUGeometryCleanup</code> is <code>remove_repeated_points(tolerance)</code> and <code>set_precision(grid_size, mode='pointwise')</code>:
The cleanup grid origin is zero (coverage snapping instead uses its first ring vertex as origin).
Grid rounding certifies half-grid boundaries against the original float32 operands, rather than
trusting a rounded fractional quotient; this also handles reciprocal-division backends. Certification
runs only when the magnitude of the computed float32 quotient is strictly below <code>2^24</code>.
At or above that magnitude, the shader uses the rounded float32 quotient's half-up candidate
without original-operand certification, then multiplies it by the packed spacing in float32.
That fallback can differ from the nearest grid cell of the packed operands: for
<code>x = 167772.1875</code> and <code>gridSize = 0.01</code>, the nearest cell is 16777219 and its coordinate rounds
to 167772.1875, but the fallback emits 167772.203125. Accepted packer settings do not certify
this larger cell range; <code>overflow</code> diagnoses output capacity, not snapping precision.
Within the certified range, exact
ties go toward positive infinity, including negative halves: at <code>gridSize = 1</code>, <code>-0.5</code> snaps to
<code>0</code> and <code>-1.5</code> to <code>-1</code>. It preserves already integral grid coordinates instead of
adding 0.5 in float32: with <code>gridSize = 1</code>, <code>8388609</code> stays <code>8388609</code>, the immediate float32
predecessor of 0.5 (<code>0.4999999701976776</code>) rounds to 0, and 0.5 rounds to 1. At spacing 41,
20.5 selects cell 1 (coordinate 41); at spacing 7, 58720228 stays in its exact cell 8388604.
This is pointwise snapping, not polygon topology repair. Grid size and repeat tolerance use
planar position units.
<code>getGPUGeometryCleanupParameterValues</code> preserves explicit zero for <code>gridSize</code> (disable snapping)
and <code>tolerance</code> (exact-repeat removal). Both settings must be nonnegative and finite before and
after float32 conversion; a positive value that rounds to zero is rejected instead of becoming
a disable control. NaN, infinity and finite values that convert to infinity are rejected before
the target is written. <code>getGPULineSimplificationParameterValues</code> applies the same zero,
positive-underflow and finite-conversion rules to its position-unit <code>tolerance</code>.
<code>getGPURectangleClipParameterValues</code> rectangle bounds must also remain finite after float32 conversion;
all four bounds use position units, and <code>maxX >= minX</code>, <code>maxY >= minY</code> are required.
Within the certified range, <code>gridSize</code> snaps half-up on the packed operands; <code>tolerance</code> removes repeats with the exact GEOS semantics (first
and last kept, inclusive tolerance against the previous kept vertex). Even when snapping makes every
vertex coincide, a line with at least two input vertices retains both endpoints: its required vertex
count is 2, so capacity 1 publishes <code>[count, requiredCount, overflow] = [1, 2, 1]</code>.
Polygon inputs repeat the first vertex at the end: a closed triangle therefore has four coordinate
rows and requires four output rows before any snapping or repeat removal changes it.
Line and polygon output is compacted
<code>positions</code> with republished <code>lineOffsets</code> (lines) or <code>ringOffsets</code> (polygons) and <code>status: {count, overflow, requiredCount, collapsedCount}</code> (polygon rings with fewer than 3 surviving vertices are emptied, where GEOS
raises; the input <code>featureOffsets</code> and <code>polygonOffsets</code> stay valid). GEOS <code>set_precision(pointwise)</code>
does not drop repeats, so use <code>removeRepeatedPoints: false</code> for exact parity. With <code>geometryType: 'points'</code>,
each position row is an independent Point: the direct O(n) kernel applies only precision snapping, preserves
coincident rows, and publishes <code>positions</code> and <code>status: {count, overflow, requiredCount?}</code> without offsets
outputs. The sequential per-ring walk (latency grows with the largest ring) runs when <code>tolerance > 0</code>; at
<code>tolerance = 0</code> (exact repeats after snapping, the default) a vertex-parallel path does constant work per
vertex: a vertex repeats when its snapped position equals the previous vertex's (<code>-0</code> equals <code>+0</code>; NaN and
infinite coordinates never repeat), a per-ring step applies the closing-vertex and polygon-collapse rules, and a
per-vertex step clears the affected flags. Both paths are compiled and the GPU chooses per frame from the
<code>tolerance</code> word, with output bitwise identical to the sequential walk. Line and polygon cleanup matched Shapely exactly on 5 parameter sets by 24 features; point tests
cover dynamic snapping, ties, duplicate preservation and capacity overflow. <code>normalize</code> is not provided.</p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUAffineTransform */}</p>
<p><a href="/luma-contributors/fn/affine-transform">View Affine transform (datum)</a></p>
<p><a href="/luma-contributors/fn/affine-transform">View Affine transform (formula)</a></p>
<p><a href="/luma-contributors/fn/affine-transform">View Affine transform (kernel)</a></p>
<p><a href="/luma-contributors/fn/affine-transform">View Affine transform (graph)</a></p>
<p>{/* lens:GPUGeometryOrientation */}</p>
<p><a href="/luma-contributors/fn/geometry-orientation">View Geometry orientation (datum)</a></p>
<p><a href="/luma-contributors/fn/geometry-orientation">View Geometry orientation (formula)</a></p>
<p><a href="/luma-contributors/fn/geometry-orientation">View Geometry orientation (kernel)</a></p>
<p><a href="/luma-contributors/fn/geometry-orientation">View Geometry orientation (graph)</a></p>
<p>{/* lens:GPUGeometryCleanup */}</p>
<p><a href="/luma-contributors/fn/geometry-cleanup">View Geometry cleanup (kernel)</a></p>
<p><a href="/luma-contributors/fn/geometry-cleanup">View Geometry cleanup (graph)</a></p>
<p>{/* parameters: GPUAffineTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuaffinetransform-parameters"><code>GPUAffineTransform</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUAffineTransform</code>.</p>
<ul>
<li>Packer: <code>getGPUAffineTransformParameterValues(settings?)</code>, writes <code>GPU_AFFINE_TRANSFORM_PARAMETER_LENGTH</code> (12) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAffineTransformParameterValues</code>:</p>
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
<td><code>rotate</code> (optional)</td>
<td><code>number</code></td>
<td>Rotation angle, counter-clockwise in a y-up system. Degrees unless <code>useRadians</code>. Default 0.</td>
</tr>
<tr>
<td><code>useRadians</code> (optional)</td>
<td><code>boolean</code></td>
<td>Interpret <code>rotate</code>, <code>skew</code> as radians. Default false (degrees, as shapely).</td>
</tr>
<tr>
<td><code>scale</code> (optional)</td>
<td><code>number | readonly [number, number]</code></td>
<td>Scale factors <code>[x, y]</code>, or one number for both. Default 1.</td>
</tr>
<tr>
<td><code>skew</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Shear angles <code>[x, y]</code> (<code>shapely.affinity.skew</code>: <code>xs</code>, <code>ys</code>). Default 0.</td>
</tr>
<tr>
<td><code>translate</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Translation <code>[x, y]</code> applied last. Default <code>[0, 0]</code>.</td>
</tr>
<tr>
<td><code>origin</code> (optional)</td>
<td><code>readonly [number, number] | 'center' | 'centroid'</code></td>
<td>Fixed point of the scale, skew and rotation: a coordinate, the per-feature bounding box <code>'center'</code>, or the per-feature <code>'centroid'</code> of the input geometry. Default <code>[0, 0]</code> (shapely defaults to <code>'center'</code>; ask for it explicitly). <code>'center'</code> and <code>'centroid'</code> only work when the contributor was created with the matching entry in <code>origins</code>; otherwise they act as <code>[0, 0]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPUGeometryCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeometrycleanup-parameters"><code>GPUGeometryCleanup</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeometryCleanup</code>.</p>
<ul>
<li>Packer: <code>getGPUGeometryCleanupParameterValues(settings?)</code>, writes <code>GPU_GEOMETRY_CLEANUP_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeometryCleanupParameterValues</code>:</p>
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
<td><code>gridSize</code> (optional)</td>
<td><code>number</code></td>
<td>Grid size to snap every vertex to, <code>round(x / gridSize) * gridSize</code> with ties rounding up as in GEOS (<code>shapely.set_precision(mode='pointwise')</code>). <code>0</code> (default) disables snapping.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Distance within which a vertex counts as a repeat of the previously kept vertex (<code>shapely.remove_repeated_points(tolerance)</code>). <code>0</code> (default) removes exact repeats only. Ignored for point input because every row is an independent feature.</td>
</tr>
<tr>
<td><code>removeRepeatedPoints</code> (optional)</td>
<td><code>boolean</code></td>
<td>Whether to drop repeated vertices after snapping. Default true. <code>false</code> with a <code>gridSize</code> reproduces <code>set_precision(mode='pointwise')</code>, which snaps but keeps repeated vertices. Ignored for point input.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPUGeometryOrientation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeometryorientation-parameters"><code>GPUGeometryOrientation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeometryOrientation</code>.</p>
<ul>
<li>Packer: <code>getGPUGeometryOrientationParameterValues(settings?)</code>, writes <code>GPU_GEOMETRY_ORIENTATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeometryOrientationParameterValues</code>:</p>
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
<td><code>exteriorClockwise</code> (optional)</td>
<td><code>boolean</code></td>
<td>Winding of polygon exteriors in a y-up coordinate system: <code>false</code> (default) is counter-clockwise exteriors with clockwise holes (GeoJSON RFC 7946, <code>exterior_cw=False</code>), <code>true</code> is clockwise exteriors with counter-clockwise holes (shapefile, <code>exterior_cw=True</code>).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuminimumbounds"><code>GPUMinimumBounds</code></h3>
<p>Computes each feature's minimum-area rotated rectangle, minimum bounding circle and longest line
from its hull, plus an envelope of the finite source coordinates.</p>
<p><a href="/luma-contributors/fn/minimum-bounds">View Minimum bounds (result)</a></p>
<p>Per polygon feature (the four-level layout: <code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>) or
per <code>uint32</code> label group (<code>positions</code>, <code>labels</code> and <code>groupCount</code>; use it for points and lines): the minimum-area rotated rectangle (<code>rectangleCorners</code>, four counter-clockwise
corners, and <code>rectangleSizes</code> = width, height, angle, area), the minimum bounding circle (<code>circles</code> = cx, cy,
r), the longest line (<code>longestLines</code>, <code>diameters</code>) and the envelope (<code>sourceBounds</code>). Equivalents: Shapely
<code>oriented_envelope</code>, <code>minimum_rotated_rectangle</code>, <code>minimum_bounding_circle</code>, <code>minimum_bounding_radius</code>;
Sedona <code>ST_LongestLine</code>, <code>ST_MaxDistance</code>. It is built on <code>GPUGroupConvexHull</code> (exact lattice hull) with one
thread per group over the hull. Hulls over <code>maximumHullVertices</code> (default 2048) set
<code>output.status.overflow</code> to 1 and write NaN to hull-derived shape outputs; source bounds remain
independent. Optional <code>output.status.groupOverflow</code> names this hull-limit
condition and has the same 0/1 value. Both are rewritten each frame. <code>hullSizes</code> optionally reports the
true hull vertex counts. The GPU and CPU operation forms accept the optional diagnostic; the CPU twin
computes hulls without a size limit and reports both statuses as zero. Rectangle ties (areas
within 1e-6 relative) go to the lowest hull edge, and the circle is Welzl in a hash-shuffled fixed order
with the radius recomputed as the largest hull distance, so it always covers. Parity is by area and radius,
not vertex order: rectangle area within 2e-4 relative, radius 1e-4, diameter 1e-4. Cost is <code>O(h^2)</code> per
group, and near-collinear circumcenters fall back to the diametral circle.</p>
<p>Planar only: a longitude/latitude <code>spatialContext</code> throws at construction; project first with
<code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>. <code>output.status</code> has no <code>count</code>: every column has one row per group.</p>
<h4 id="operation-forms">Operation forms</h4>
<p><code>GPUMinimumBoundsOperation</code> and <code>CPUMinimumBoundsOperation</code> are public from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>, with <code>MinimumBoundsOperationProps</code>.
They take graph value names for <code>positions</code> plus <code>rowCount</code>, and either <code>labels</code>/<code>groupCount</code>
or the three polygon offset columns plus <code>featureCount</code>. Requested output names declare live
columns: <code>rectangleCorners</code> has four <code>float32x2</code> rows per group; <code>rectangleSizes</code> (width, height,
angle in radians, area), <code>sourceBounds</code> and <code>longestLines</code> are <code>float32x4</code>;
<code>circles</code> is <code>float32x3</code>; <code>diameters</code> is <code>float32</code>; <code>hullSizes</code> and optional <code>precisionLimited</code>
are <code>uint32</code>. All except corners have one row per group.
The optional input <code>labelsComplete</code> and output <code>labelsComplete</code> each name one <code>uint32</code> word for the whole partition,
independent of the number of groups. The input is a graph value name (declared internally as
<code>inputLabelsComplete</code>); <code>output.labelsComplete</code> names the forwarded completion output.
Zero means the labels are provisional, nonzero means complete; omitted input means complete.
Bounds can be finite with <code>status.overflow = 0</code> and <code>labelsComplete = 0</code>: they describe the
current partition, not its final groups. Check label completion independently of hull overflow
before treating a grouped result as final. Request the completion output or retain the input
completion value alongside the result.
Lengths use planar position units, areas their square. Required <code>status.overflow</code> and optional
<code>status.groupOverflow</code> each have one <code>uint32</code> row for the whole operation, not one per group.
Both forms capture the shape, route and output names at construction; input values remain live.
The GPU form lowers to the contributor and enforces its hull/device budgets. The CPU form uses
float64 shape arithmetic, rounds output once, and has no hull budget: <code>maximumHullVertices</code> does
not truncate it and both status words are zero. Hull quantization and zero-area residuals can
differ between forms; compare area, radius and distance rather than corner order.</p>
<p><code>sourceBounds</code> reports source-position bounds <code>[minX,minY,maxX,maxY]</code>, reducing finite source
coordinates per group independently of hull quantization and hull-capacity loss.
A <code>[0,0.01]^2</code> square beside a distant group at <code>(10,000,000,0)</code> retains its source envelope
<code>[0,0,f32(0.01),f32(0.01)]</code>; it no longer collapses with the quantized hull. Optional per-group
<code>precisionLimited</code> is 1 when the shared lattice moved a finite source coordinate, warning that
hull-dependent shapes may lose detail even when both overflow words are zero. Use separate
conditioning per group when group extents differ greatly.</p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUMinimumBounds */}</p>
<p><a href="/luma-contributors/fn/minimum-bounds">View Minimum bounds (datum)</a></p>
<p><a href="/luma-contributors/fn/minimum-bounds">View Minimum bounds (formula)</a></p>
<p><a href="/luma-contributors/fn/minimum-bounds">View Minimum bounds (kernel)</a></p>
<p><a href="/luma-contributors/fn/minimum-bounds">View Minimum bounds (graph)</a></p>
<h3 id="gpupolygontriangulation"><code>GPUPolygonTriangulation</code></h3>
<p>Triangulates polygons with holes into vertex-index triangles using Earcut, with a monotone fallback for large polygons.</p>
<p><a href="/luma-contributors/fn/polygon-triangulation">View Polygon triangulation (result)</a></p>
<p>Earcut on the GPU (<code>earcut</code>, deck.gl <code>PolygonLayer</code> tessellation, geo <code>TriangulateEarcut</code>, Sedona
<code>ST_TriangulatePolygon</code> as earcut, not constrained Delaunay). Props: the four-level layout (<code>positions</code>,
<code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>), <code>output: {indices, valid, triangleCount?, triangleOffsets?}</code> and
<code>maximumWork</code> (default 4M steps, roughly rings of a few thousand vertices). Slices, <code>valid</code> and
<code>triangleCount</code> are per polygon; the polygons of feature <code>f</code> are <code>[featureOffsets[f], featureOffsets[f + 1])</code>. The first ring is the shell and the others holes, with any winding.
<code>GPUPolygonTriangulationOperation</code> and <code>CPUPolygonTriangulationOperation</code> capture their
shape, work/routing options, spatial context and graph port names at construction.
Both are public from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>, with
<code>PolygonTriangulationOperationProps</code>: geometry columns are graph value names, <code>polygonCount</code>
and <code>indexCapacity</code> declare the shape, and output names declare <code>uint32</code> <code>indices</code>, per-polygon
<code>valid</code> and optional <code>triangleCount</code>/<code>triangleOffsets</code> (the latter includes a terminal entry).
There is no global compact count; read each polygon's live triangle prefix in its own slice.
Later edits to the caller's props or output map cannot change the declared outputs or
the lowered/executed operation. Input graph values still supply fresh geometry each run;
construct a new operation to change its shape, options or ports.
The CPU function and operation enforce a positive uint32 <code>maximumWork</code> per polygon (default
4,000,000 elementary steps). Budget exhaustion publishes <code>valid = 0</code>, <code>triangleCount = 0</code>
and first-vertex failure padding, discarding partial triangles. The budget resets for each
polygon. The CPU reference uses un-hashed Earcut; its work count can differ from the GPU's hashed
path. Both forms honor <code>largePolygonMethod</code> (default <code>'monotone'</code>), its vertex threshold and total
routed raw-vertex capacity. With <code>'none'</code>, both fail the committed <code>wavy_grid_holes</code> case at 1,000
steps; the monotone retry completes it. Both operation constructors reject
zero budgets; dynamic geometry contents still change on every run.
The ear search's diagonal-midpoint inside test is an exact parity (the Simulation-of-Simplicity rule of
<code>utils/exact-geometry-wgsl.ts</code>), not an f32 ray crossing.
The hole bridge is exact as well: the shell edge that the ray from a hole's leftmost vertex meets first, the
vertices inside the bridge triangle, the candidate with the smallest angle to the ray (collinear candidates
keep the nearer one, as in Earcut) and the order of holes that share their leftmost vertex are decided by
orientation tests, so a hole a few float32 steps from a shell edge, two shell edges that the ray crosses
closer than float32 resolution, and bridge candidates in almost the same direction are bridged correctly.
CPU and GPU layout preparation skip degenerate rings and scan triangle slice capacities. A ring is degenerate
when it has fewer than three vertices or every first-vertex fan triangle has exact orientation zero;
uncertified orientations are retained, matching <code>GPUStudyWindowPreparation</code>. Empty polygons and polygons
with a degenerate shell contribute zero triangles, including any holes, and complete with <code>valid = 1</code>.
Other polygons own <code>3 * (vertices + 2 * holes - 2)</code> index slots after the skipped rings are removed.
Both Earcut and monotone triangulation retain that live-ring selection. Skipped rings do not become
monotone holes, and output indices still refer to original position rows. Their raw vertices continue
to count toward <code>monotoneMaximumVertices</code> when the polygon is routed to monotone.
Optional <code>triangleOffsets</code> has <code>polygonCount + 1</code> triangle offsets, including the terminal; polygon <code>p</code>
starts at index <code>3 * triangleOffsets[p]</code>. Non-degenerate layouts retain their original slices and triangles.
<code>getPolygonTriangulationIndexCount(vertexCount, ringCount, polygonCount)</code> returns a safe capacity:
<code>3 * max(0, vertexCount + 2 * ringCount - 4)</code> when polygons exist, otherwise zero. Smaller legacy buffers
are still accepted, with insufficient slices flagged invalid. Indices refer to rows of <code>positions</code>.
Unused polygon slots hold <code>(first, first, first)</code>; spare capacity is zeroed. With no positions, the used
triangle count is zero and nothing should be drawn. <code>valid[p]</code> is 0 for untriangulable rings, a hole that
cannot be joined to the shell, non-finite coordinates, scratch
overflow or exceeded <code>maximumWork</code> (the slice is then all degenerate, unless the monotone path completes it). One
invocation per polygon, so Earcut scales with polygon count, not ring size; ear tests use Earcut's z-order hash
above 80 vertices (<code>useZOrderHash</code>). Orientation tests use the exact predicate of
<code>GPUSegmentIntersection</code>. Empty rings and polygon slots from <code>GPURectangleClip</code> are accepted directly.
Triangle area equaled Shapely <code>area</code> and the triangle count equaled the <code>earcut</code> npm
package on 14 hand-built cases (order differs), and area matched on 60 random polygons. A seeded search
(<code>gpu-polygon-triangulation-search.spec.ts</code>) triangulates random polygons with up to 12 holes, on an integer
lattice and at projected-metre magnitude down to float32 resolution, and checks in exact arithmetic that the
triangles tile the polygon (non-zero areas, every triangle inside, no two overlapping, areas summing to the
polygon area), with the triangle count of the <code>earcut</code> package (3.2.4) where that package tiles the polygon.</p>
<p>A result flagged <code>valid = 1</code> is a tiling of the polygon whenever the polygon is valid (simple rings, holes
inside the shell and outside each other; any winding). Rings may touch at single points, vertex to vertex or
a vertex of one ring inside an edge of another. More precisely, the positive-area triangles tile the polygon outside its holes;
the monotone route may also emit counted zero-area rows at collinear vertices or touching holes.
These counted zero-area rows retain their original source indices, including distinct input rows
with equal coordinates. They are geometry rows, not failure padding: padding is outside <code>triangleCount</code>
in each polygon's slice. In the ten-by-ten square with two two-by-two holes touching at <code>(4,4)</code>,
monotone emits 14 rows (12 positive-area and 2 zero-area), versus Earcut's 12; both cover area 92.
The zero-area source triples are <code>[9,6,8]</code> and <code>[11,8,6]</code>, with rows 6 and 8 coincident but distinct.
Here input rows are the shell <code>[(0,0),(10,0),(10,10),(0,10)]</code>, then hole
<code>[(2,2),(2,4),(4,4),(4,2)]</code>, then hole <code>[(4,4),(4,6),(6,6),(6,4)]</code>.
Do not replace these triples with <code>(first,first,first)</code> or weld their source rows when preserving provenance.
Consumers that require positive-area faces, such as an area-sampling frame, must filter these rows.
Three departures from Earcut make the Earcut tiling contract hold. Where Earcut
cures a local self-intersection of its working ring by writing a triangle across it, the port flags the
polygon: that triangle is the only step after which the triangles written and the ring that remains no
longer add up to the polygon boundary. A hole that cannot be joined to the shell flags the polygon instead of
being dropped, and so does a predicate that cannot be certified. What is left writes only counter-clockwise
ears of exact positive area whose boundaries sum to the polygon boundary, so the number of triangles over a
point is the polygon's winding number there. An invalid polygon (rings that cross, a hole outside its shell)
is flagged, or covered as often as its rings wind: <strong>behavior change</strong> for such input, which Earcut's cure
used to return as valid.</p>
<p>A hole whose leftmost vertex lies inside an edge of another ring is joined there: the vertex is inserted into
the edge (exact on-segment test) and the bridge has zero length. Two holes that share their leftmost vertex
are ordered by the edge that leaves it, also when that vertex is repeated, and of two edges that the bridge
ray meets at one point the one whose side holds the hole is taken. On 126,382 valid polygons with up to
twelve holes (90,985 on integer lattices and lattice shears with coordinates up to six million, 35,397 of
them again at projected-metre magnitude, half of those at float32 resolution; four in five with touching
rings) the Earcut port returned 126,381
tilings and flagged one, a 32-vertex, six-hole sliver at float32 resolution. The diagonal midpoint
rounds before the exact parity test. The regression in
<code>polygon-triangulation-midpoint-rescue.node.spec.ts</code> checks a reference tiling in exact arithmetic.
The default WGSL route retries the projected sliver and reports <code>valid = 0</code> and
<code>triangleCount = 0</code>. The <code>earcut</code> package (3.2.4) returned a wrong triangulation
for 641 of them. Before these rules the port flagged 535 and returned 32 wrong triangulations as valid.
The pinned sample is <code>gpu-polygon-triangulation-touching-rings.spec.ts</code> (Shapely validity and area,
<code>test/oracles/polygon-triangulation-touching-rings.py</code>). Delaunay variants
are separate because this contributor preserves polygon constraints and holes.</p>
<p>Large polygons (<code>largePolygonMethod</code>, default <code>'monotone'</code>; <code>'none'</code> keeps <code>valid = 0</code> past <code>maximumWork</code>).
A polygon with at least <code>monotoneMinimumVertices</code> vertices (default 4096, all rings) skips Earcut, and every
polygon on which Earcut fails (<code>maximumWork</code> exceeded or no valid split) is retried, by a parallel y-monotone
decomposition (de Berg et al., chapter 3) followed by a linear stack triangulation of each monotone piece.
The output contract is unchanged: the same slice, <code>valid</code> and <code>triangleCount</code>, unused slots degenerate, and
polygons that Earcut triangulates are bit-identical to <code>'none'</code>. The steps are data parallel and dispatched
over the vertices of routed polygons only, sized by GPU-resident counts: clean the rings (consecutive
duplicates and the closing vertex dropped), rank the vertices in sweep order (y descending, x ascending, row
last, a total order that needs no special case for equal y), orient the rings (shell counter-clockwise, holes
clockwise) and classify every vertex as start, end, split, merge or regular with the exact orientation, find
the edge directly left of every split, merge and right-boundary vertex through the shared edge-slab index,
derive the helper diagonals from the members of each left edge sorted by (edge, rank), order the at most four
diagonals of a vertex by exact angle, label the pieces by pointer jumping on the half-edge <code>next</code> pointers
(rounds in GPU-gated pairs), and triangulate each piece on one invocation. A piece is triangulated by one
invocation, so a single huge convex piece is linear but not parallel. Triangles are counter-clockwise, and a
polygon with collinear points keeps zero-area triangles (<code>triangleCount</code> counts them), which Earcut would
have filtered. <code>valid</code> is 0 when the piece triangles do not add up to <code>vertices + 2 * holes - 2</code>, a chain is
not monotone, a predicate is uncertain, a diagonal is out of order, a walk does not close, a ray finds no
edge, or a triangle would be clockwise. The triangles of the pieces sum to the polygon boundary by
construction (every ring edge is in one piece, every diagonal in two with opposite directions, and each
triangle replaces two consecutive edges of its piece by the third side), so with no clockwise triangle a
valid result tiles a valid polygon; triangles of zero area between collinear vertices add nothing. Not
detected: rings that cross or overlapping holes that leave all of these consistent, which are then covered
as often as the rings wind. Not supported (flagged invalid by the monotone path): most polygons whose rings
touch at a vertex (87 of every 100 in the search above; the others are tiled). The clockwise test is what
flags the rest of them: without it the path alone returned 106 wrong triangulations as valid on those 126,382
polygons, and one in the default configuration on a polygon of 4,306 vertices that <code>'none'</code> tiles. A polygon that
skipped Earcut and that the monotone path flags
(or that exceeds the capacity) is then given to Earcut within <code>maximumWork</code> in a second pass, so <code>'monotone'</code>
never does worse than <code>'none'</code>: it is valid wherever <code>'none'</code> is, and a polygon the monotone path returns as
valid is a tiling. Cost: the sweep sort, the member sort and the scans are sized by the capacity
(<code>monotoneMaximumVertices</code>, default all vertices, at most <code>getGPUPolygonTriangulationMonotoneMaximumVertexCount(device)</code>,
3,355,443 on a default device), so they run even when no polygon is large; pass <code>largePolygonMethod: 'none'</code> or a
smaller capacity for inputs known to be small. Large polygons beyond the capacity (in row order) go to the
Earcut fallback pass. Inputs with more rows than that limit skip the monotone path entirely and behave like <code>'none'</code>; only an explicit <code>monotoneMaximumVertices</code> above the limit throws. Scratch is roughly 100 <code>uint32</code> words per vertex (the largest binding, the pointer-jumping arrays,
is 40 bytes per vertex). The GPU spec <code>gpu-polygon-triangulation-monotone.spec.ts</code> checks polygons of 5,000 to
200,000 vertices against the area of Shapely and of <code>shapely.constrained_delaunay_triangles</code>
(<code>test/oracles/geometry-triangulation-large.py</code>), the exact triangle count, and the cancellation of the directed
triangle edges to the polygon boundary (which proves coverage without overlap); the CPU model of the algorithm
and the WGSL kernels (in a WGSL interpreter) are checked on adversarial polygons: combs, spirals, stars, 50 holes,
collinear runs, equal heights, duplicate vertices and random polygons.</p>
<p>Maximum: the scratch holds <code>2 * vertices + 5 * (rings - polygons) + 8 * polygons</code> nodes (<code>getPolygonTriangulationNodeCount</code>; one node per hole more than before 2026-11-11, for the vertex inserted into a touched edge), at most <code>getGPUPolygonTriangulationMaximumNodeCount(device)</code> (4,793,490 on a default device, 28 bytes per node; 8,388,608 with <code>useZOrderHash: false</code>). <code>GPURandomPointsInPolygon</code> and <code>GPUDotDensity</code> triangulate internally and apply the same limit under their own ID.</p>
<p>Planar only: <code>spatialContext</code> defaults to native planar coordinates and a longitude-latitude context throws; project to a planar frame first (<code>createGPULocalFrame</code>, <code>GPULocalFrameProjection</code>). Orientation signs are exact.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUPolygonTriangulation */}</p>
<p><a href="/luma-contributors/fn/polygon-triangulation">View Polygon triangulation (datum)</a></p>
<p><a href="/luma-contributors/fn/polygon-triangulation">View Polygon triangulation (kernel)</a></p>
<p><a href="/luma-contributors/fn/polygon-triangulation">View Polygon triangulation (graph)</a></p>
<p><a id="constrained-delaunay-triangulation"></a></p>
<h3 id="gpuconstraineddelaunaytriangulation"><code>GPUConstrainedDelaunayTriangulation</code></h3>
<p>Use <code>GPUConstrainedDelaunayTriangulation</code> for a valid planar polygon's interior mesh, retaining
shell and hole boundaries as constraints. It starts with the polygon triangulation above, then
performs bounded Lawson flips of strictly illegal interior edges; cocircular diagonals stay put.
The input is the four-level polygon layout, not an unconstrained point cloud. Output indices
refer to original position rows. <code>valid</code>, <code>triangleCount</code>, optional <code>triangleOffsets</code>, padding
and counted zero-area rows follow <a href="#gpupolygontriangulation"><code>GPUPolygonTriangulation</code></a>.
The per-polygon <code>output.status.converged</code> is independent of <code>valid</code>. If illegal edges remain
after <code>maximumFlips</code>, the mesh stays valid and reports <code>converged = 0</code>.
The GPU's <code>flipMethod: 'auto' | 'serial' | 'parallel'</code> selects scheduling, not another constraint rule.</p>
<p><code>GPUConstrainedDelaunayTriangulationOperation</code> and <code>CPUConstrainedDelaunayTriangulationOperation</code>
are public from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>, with
<code>ConstrainedDelaunayTriangulationOperationProps</code>. They take graph names for <code>positions</code>,
<code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>, compile-time <code>polygonCount</code>/<code>indexCapacity</code>,
and graph output names for scalar <code>uint32</code> indices, per-polygon <code>valid</code>, optional <code>triangleCount</code>,
optional terminal <code>triangleOffsets</code>, and required per-polygon <code>status.converged</code>.
Read only <code>triangleCount[p]</code> triples from polygon <code>p</code>'s slice; indices outside that prefix are padding.
Both graph forms require at least one polygon slot and one index row; empty polygon slots are
allowed. Their pure CPU function also accepts zero-length outputs.</p>
<p>The GPU form lowers to the bounded contributor. The CPU form uses budgeted un-hashed Earcut
and the selected monotone route for the initial mesh. Both forms accept an integer
<code>maximumFlips</code> from 1 to 4,294,967,294 per polygon and check for an illegal edge after the last
permitted flip. The GPU defaults to 4,096 flips per polygon. The CPU flips to completion when
the option is omitted. The CPU uses arbitrary-precision predicate fallbacks for all finite
float32 exponent spans, while the GPU's incircle fallback is bounded to span 55. Initial triangulations
can differ with GPU hashing. Both forms preserve slice allocation and hole exclusion.
See the <a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">historical raster-expansion route</a>
for capability C24; this task destination preserves that page's URL.</p>
<h3 id="gpudelaunaytessellation-and-gpuvoronoidiagram"><code>GPUDelaunayTessellation</code> and <code>GPUVoronoiDiagram</code></h3>
<p><code>GPUDelaunayTessellation</code>: Scratch triangles are bounded by 1,073,741,823 and output triangles by
1,431,655,765, in addition to device bindings.</p>
<p><code>GPUVoronoiDiagram</code>: Triangle and segment counts are bounded by 357,913,941 and 1,073,741,823
respectively, with device bindings imposing lower limits.</p>
<p><strong><code>GPUDelaunayTessellation</code></strong> — Triangulates planar points into counter-clockwise triples of point rows, with exact predicates.</p>
<p><a href="/luma-contributors/fn/delaunay-tessellation">View Delaunay tessellation (result)</a></p>
<p><strong><code>GPUVoronoiDiagram</code></strong> — Derives clipped Voronoi edges from Delaunay triangles and optionally publishes bounded polygon cells with source-site rows.</p>
<p><a href="/luma-contributors/fn/voronoi-diagram">View Voronoi diagram (result)</a></p>
<p><code>GPUDelaunayTessellation</code> builds an unconstrained planar point triangulation by parallel insertion
and flipping. Exact duplicate coordinates use first-row ownership. Collinear input produces no
triangles, so the Voronoi edge output is empty. The optional <a href="#bounded-voronoi-cells">bounded polygon output</a>
constructs cells from collinear sites directly. Simulation of Simplicity on row order (a lifted
perturbation) breaks cocircular ties, giving a unique perturbed triangulation for any parallel
schedule. Every output triangle is counter-clockwise, rotated so its smallest row comes first, and the
rows are sorted by their first two indices.
<code>output.status</code> uses canonical <code>count</code>, exact <code>requiredCount</code>, <code>overflow</code>, and optional
<code>invalidCount</code>; <code>status.duplicateCount</code> reports discarded site rows. Optional <code>status.converged</code>
is one only for successful convergence, <code>status.iterationCount</code> counts active steps, and
<code>status.iterationLimitReached</code> distinguishes budget exhaustion from invalid input. Use
<code>getDelaunayMaximumTriangleCount(pointCount)</code> for the general-position upper bound.
Grouped <code>triangleCounts</code> and <code>triangleOffsets</code> describe the unclamped required layout, even when
output capacity truncates the stored triangles. Intersect each group's range
<code>[triangleOffsets[g], triangleOffsets[g] + triangleCounts[g])</code> with <code>[0, status.count)</code> before
indexing the triangle output. For required counts <code>[2,2,0]</code>, offsets <code>[0,2,4]</code> and capacity one,
the readable group lengths are <code>[1,0,0]</code>.</p>
<h4 id="delaunay-operation-forms">Delaunay operation forms</h4>
<p><code>GPUDelaunayTessellationOperation</code> and <code>CPUDelaunayTessellationOperation</code> are public from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>, with <code>DelaunayTessellationOperationProps</code>.
They take a <code>positions</code> graph value name (<code>float32x2</code>, planar position units), triangle <code>capacity</code>,
and optional <code>groups: {ids, count}</code> (<code>uint32</code> labels). <code>output.triangles</code> declares <code>capacity</code>
<code>uint32x3</code> source-row triples. Required one-row <code>uint32</code> <code>status.count</code>, <code>requiredCount</code> and
<code>overflow</code> delimit the readable prefix and its unclamped requirement. Optional diagnostics
use the same status names described above. Grouped input and <code>output.groups</code> are supplied together;
group <code>triangleCounts</code>, optional <code>triangleOffsets</code>, and <code>status.converged</code> have one <code>uint32</code> row
per group. Their required ranges must still be intersected with the global readable prefix.</p>
<p>The GPU form uses parallel insertion and bounded Lawson rounds. The CPU form uses sequential
cavities, exact arbitrary-precision predicate fallbacks, and no GPU step/scratch/command budget;
<code>iterationCount</code> counts inserted distinct finite sites rather than GPU active rounds, and
<code>iterationLimitReached</code> is always zero. It retains first-row duplicate ownership and row-order
cocircular tie breaking. CPU padding is zeroed; GPU rows beyond <code>status.count</code> are unspecified.
Both Delaunay graph forms accept <code>capacity: 0</code>, as does the pure CPU function. This count-only
route allocates no triangle rows; read <code>status.requiredCount</code> for demand, <code>status.count</code> for the
stored prefix and <code>status.overflow</code> for truncation. Three noncollinear sites such as
<code>(-1,0),(1,0),(0,3)</code> give <code>count = 0</code>, <code>requiredCount = 1</code>, <code>overflow = 1</code> at zero capacity.
This measures the result's required triangle capacity without claiming that any triangles were stored.</p>
<h4 id="construction-and-voronoi-consumption">Construction and Voronoi consumption</h4>
<p>The first three steps insert a seed simplex: the first and last distinct sites in the coordinate-bit
sort, then the first site not collinear with that edge (exact orientation). This puts a lone apex
into the triangulation before bulk insertion of collinear sites, preventing the former linear flip
chain. Collinear input simply skips the third seed. Subsequent steps insert, in parallel, one site into every triangle that still contains one (the site of
smallest pseudo-random priority, a bijective hash of its row; a site on an edge splits both triangles of
the edge), then runs one parallel Lawson flip pass: an edge whose quad fails the exact in-circle test
flips when it holds the smallest key of both of its triangles. Insertion is valid in any triangulation
and exact Lawson flipping converges from any planar triangulation, so no repair stage is needed (gDel2D
needs star splaying only because its float flips are inexact). Steps stop on the GPU when every site is
in and no edge is illegal: the remaining steps are indirect dispatches of nothing. The initial budget
<code>B = 4 ceil(log2(n + 2)) + 32 + ceil(sqrt(n) / 2)</code> now continues on those same GPU state words up to
<code>T = min(4096, max(B, 2n + 32))</code> steps for nonempty input. Eligibility for the short parallel
schedule and serial GPU continuation requires both <code>pointCount ≤ 2048</code> sites and allocated scratch triangles
<code>2 * pointCount + max(groupCount, 1) + 7 ≤ 4104</code>, including empty groups. On that route
<code>P = min(B, T)</code> rounds are encoded in parallel. The two bounded GPU continuation kernels are added
only when <code>P &#x3C; T</code>; they finish any remaining insertion
and then exact Lawson legalization with one active invocation each. They reuse the topology and
predicates, without CPU readback or
reducing the iteration limit. For 3 sites, <code>P = 45</code> and <code>T = 45</code>: no continuation kernels are
encoded. For 10 sites, <code>P = 50</code> and <code>T = 52</code>: two continuation kernels are encoded.
Empty input encodes zero rounds and no continuation kernels.
At 1,000 sites this encodes 794 iteration nodes instead of 18,288.
Exceeding either bound retains parallel execution for every allowed round, with nine nodes per
round. For 2040 sites, 17 groups allocate 4104 scratch triangles and encode 99 parallel rounds;
18 groups allocate 4105 scratch triangles and encode 4096 parallel rounds. The GPU phase counter
keeps parallel steps on the same nine pipelines; no host iteration enters shader source or overrides.
Active work is O(n) per pass, with no universal logarithmic convergence claim. The rare small-input continuation trades
parallel throughput for fewer encoded dispatches; its worst-case latency remains input-dependent.
At the documented maximum, unconverged work retains the currently accepted real triangles,
increments <code>invalidCount</code>, and publishes <code>converged = 0</code>, <code>iterationLimitReached = 1</code>,
<code>approximation = 1</code> and the actual <code>iterationCount</code>. This partial triangulation may omit sites
and need further legalization; consumers requiring a complete Delaunay triangulation must reject it.
This is a bounded
safety net, not a proof that every arbitrary Lawson chain finishes in 4096 steps. The CPU WGSL executor
checks 2000 collinear-plus-apex sites against <code>T = 2n - 2 - h</code> (1998 triangles) and exact empty circles.</p>
<p>The starting super triangle is symbolic: its three vertices are points at infinity (towards +x, +y and
-x, with infinitesimally tilted directions and hierarchically growing radii), never finite coordinates.
Every orientation or incircle test that touches one reduces to exact comparisons of real coordinates:
a triangle with one infinite vertex has the half-plane left of its real edge as circumcircle (a site on
the edge's line is inside only when strictly between the endpoints), and a triangle with two or three
infinite vertices is decided by one exact orientation sign. Real hull triangles are therefore never
lost to a finite super vertex, so the result is the complete Delaunay triangulation of the convex hull,
<code>2n - 2 - h</code> triangles for <code>n</code> distinct sites and <code>h</code> hull-boundary points. An earlier finite
supertriangle (corners at 32 extents) dropped hull triangles, for example 2 of about 1200 for 600
uniform points and 51 of 185 for a 1e-2-thick band.</p>
<p><code>GPUVoronoiDiagram</code> consumes those triangle rows and their GPU-resident count without readback.
Optional Delaunay <code>candidateOverflow</code> and <code>uncertainCount</code> receive zero; <code>approximation</code> is one
when iteration exhaustion retains partial topology and zero after a successful solve. These
diagnostics are also available on the Delaunay GPU operation and CPU form.</p>
<p>Forward the triangle producer's available failure evidence through <code>triangleStatus</code>. Either
<code>overflow != 0</code> or <code>candidateOverflow != 0</code> reports upstream capacity loss. <code>converged = 0</code>
reports solver exhaustion, and any supplied <code>complete</code> word other than one reports a failed
certificate. Each condition suppresses derived geometry. When <code>triangleStatus</code> is supplied,
requesting more rows than the triangle view contains also suppresses derived geometry and reports
upstream capacity loss. Solver exhaustion and certificate failure alone clear both capacity flags.</p>
<p>For otherwise valid triangles, let <code>R</code> be the required clipped segment count from complete input
and <code>C</code> the final segment capacity. These counts refer to the edge output. The optional status
fields appear when their views are supplied.</p>
<table>
<thead>
<tr>
<th>Input/result condition</th>
<th><code>count</code></th>
<th><code>requiredCount</code></th>
<th><code>converged</code></th>
<th><code>complete</code></th>
<th><code>overflow</code></th>
<th><code>candidateOverflow</code></th>
</tr>
</thead>
<tbody>
<tr>
<td>Complete input and sufficient final capacity</td>
<td><code>R</code></td>
<td><code>R</code></td>
<td><code>1</code></td>
<td><code>1</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
</tr>
<tr>
<td>Reported solver exhaustion or failed certificate, with sufficient storage</td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
</tr>
<tr>
<td>Reported triangle capacity loss, or oversized requested count with <code>triangleStatus</code> supplied</td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>0</code></td>
<td><code>1</code></td>
<td><code>1</code></td>
</tr>
<tr>
<td>Final segment overflow with complete input</td>
<td><code>C</code></td>
<td><code>R > C</code></td>
<td><code>1</code></td>
<td><code>0</code></td>
<td><code>1</code></td>
<td><code>0</code></td>
</tr>
</tbody>
</table>
<p>Completeness reflects the requested count, local validation and the producer evidence actually
supplied. A producer that already clamped its triangle count can hide capacity loss if its
capacity status is omitted. Zero required segments under suppression describes the current
publication. Without <code>triangleStatus</code>, an oversized <code>triangleCount</code> uses the readable prefix for
edges. <code>requiredCount</code> describes that prefix, <code>count</code> is clamped to <code>C</code>, <code>candidateOverflow = 1</code>,
<code>converged = 0</code>, and <code>complete = 0</code>. In this case <code>overflow</code> reflects final segment capacity and
the polygon output is suppressed. The Voronoi lens supplies Delaunay overflow and convergence.</p>
<p>Voronoi performs no iterative solve: optional <code>iterationCount</code>, <code>iterationLimitReached</code>,
<code>uncertainCount</code> and <code>approximation</code> receive zero, even after upstream solver exhaustion. Those
local zeros do not replace the producer's solver evidence. Optional <code>converged</code> is one only when
no input triangle was rejected (<code>invalidCount = 0</code>), the requested triangle count fits the view
and supplied upstream evidence is successful; it does not certify final capacity. Optional
<code>complete</code> additionally requires the segment demand to fit the final capacity. Ordinary float32
rounding still applies. <code>converged</code> must use a separate physical buffer from <code>invalidCount</code>. <code>complete</code> must use a
separate physical buffer from both <code>invalidCount</code> and <code>requiredCount</code>, even for disjoint byte
ranges, because its publication reads both diagnostics. A disjoint packed
<code>requiredCount</code>/<code>converged</code> layout remains supported when no completeness destination aliases
those reads. <code>count</code> and <code>overflow</code> must use a separate physical buffer from <code>requiredCount</code>.
<code>unresolvedCount</code> is unsupported and rejected at construction. Status fields are
rewritten on every submission. Output slots beyond <code>count</code> are not written.
Internal edges connect adjacent circumcenters; hull bisectors extend to a dynamic one-row
<code>clipBounds</code> view. Its compact <code>float32x4</code> segments retain the two source site IDs and canonical
bounded status. Input triples may have either winding; hull rays always point away from the
opposite site. Voronoi and alpha hull share independently power-of-two-scaled edge equations,
preserving the short-axis component when edge lengths differ greatly. The center is restored after
adding its origin in a scaled frame, so an overflowing relative offset or radius does not invalidate
a representable center. Hull directions use scaled endpoints when subtraction would overflow;
ray exits come from the clip bounds without a fixed distance cap.
Collinear triangles, an uncertifiable orientation, or an unrepresentable final center produce no
Voronoi edges and increment <code>status.invalidCount</code> when supplied. The solve remains float32;
exact orientation does not promise an exact center for nearly collinear triangles.</p>
<p>Circumcircle conditioning matters independently of the predicate sign. Two nearly cancelling
products may produce a zero cross or a nonzero but inaccurate cross after edge subtraction rounds.
The shared Voronoi/alpha-hull construction detects cancellation when the cross magnitude is at
most <code>2^-10</code> times the sum of the product magnitudes. It chooses an origin incident to the edge
with the smallest maximum component magnitude, preserving the nearby vertices' separation, and
recomputes the product difference with integer significands. Correcting the products alone cannot
recover an edge component already lost during subtraction. Scaled center restoration then adds
that selected origin before returning to the original coordinate scale.</p>
<p>The two integer controls are <code>(0,0),(8192,8191),(8191,8190)</code> and
<code>(0,0),(8388608,8388607),(8388607,8388606)</code>: both have exact determinant -1 and
exercise product cancellation. Separate symmetric dyadic probes use <code>(1,1),(u,0),(0,u)</code>,
<code>u = 2^-26</code>, with analytic center <code>(0.5000000037252903,0.5000000037252903)</code>.
The asymmetric dyadic probes use <code>(1,1),(0,2^-26),(2^-24,0)</code>, with center
<code>(0.2000000247359275,0.7999999871850011)</code> and radius <code>0.8246211042342516</code>;
an earlier construction returned <code>(0,1)</code> and radius 1 despite a nonzero cross. Both dyadic
families test all three cyclic orders. Public-consumer probes separately check clipped Voronoi
bisectors and alpha-hull retention at circumradius 0.9. The earlier thin-integer helper test log
records a device pass for its tested revision; it does not qualify the later origin-selection
change or public-consumer outputs. Only retained device readbacks qualify the specific fixture,
revision and output fields read. Current dyadic/cyclic-order and public-consumer device readbacks
remain pending; interpreter and arithmetic-model results are not device qualification.</p>
<p>For adjacency, require a positive-length shared Voronoi boundary. Cocircular triangles can have
equal circumcenters, so a Delaunay diagonal alone does not establish Voronoi neighbors. The square
probes check both triangulations and retain active segment rows, site IDs and counts when run.
No retained device observation here establishes whether a counted zero-length diagonal is emitted;
do not infer one from the triangle indices or present it as an observed row.</p>
<p>Both operations are deterministic for a fixed row order and use finite planar float32 coordinates.
Delaunay orientation and incircle tests are adaptive exact on those coordinates. Project longitude/latitude
input to a planar frame with <code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code> before supplying it.</p>
<h4 id="bounded-voronoi-cells">Bounded Voronoi cells</h4>
<p>Supply <code>output.polygons</code> alongside the required edge views to publish one closed, counter-clockwise
convex ring per distinct site whose float32 intersection with the clip rectangle has positive area.
Site positions and the dynamic <code>clipBounds</code> row share a planar frame. Each coordinate must be zero or a finite normal
float32 value, and each minimum bound must be strictly below its maximum. Clipping uses the closed
rectangle. A site outside the rectangle can still own a cell. Coincident sites, including signed
zeros, use the lowest source row.</p>
<p>The polygon pass reuses the sorted Delaunay edge topology. It starts each cell at the rectangle
and clips it against the bisector half-plane of every incident neighbor. Supply triangles for the
complete, ungrouped site set. With zero active triangles, a single distinct site owns the
rectangle, and exactly collinear sites use the preceding and following distinct sites in
lexicographic coordinate order. Noncollinear sites require triangle topology. The headless
comparison fixture checks cell ownership and total area against independent all-site float64
half-plane clipping.</p>
<p>Import <code>GPUVoronoiPolygonOutput</code> and <code>GPUVoronoiPolygonStatus</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Set <code>geometry.kind</code> to <code>'polygons'</code>. For feature
capacity <code>F</code>, supply <code>sourceFeatureRows</code> as <code>F</code> packed <code>uint32</code> rows and
<code>geometry.featureOffsets</code>, <code>geometry.polygonOffsets</code> and <code>geometry.ringOffsets</code> as <code>F + 1</code>
packed <code>uint32</code> rows each. Supply <code>geometry.positions</code> as a packed <code>float32x2</code> view with its own
vertex capacity. Every feature has one polygon and every polygon has one ring. Ring <code>r</code> occupies
<code>[ringOffsets[r], ringOffsets[r + 1])</code>, including its repeated first vertex. Read source ownership
in ascending row order through the first <code>status.count</code> rows. Unused source rows contain
<code>0xffffffff</code>, and unused vertex bytes are unspecified.</p>
<p>Each submission writes the full offset tables. The feature and polygon offsets increase by one
through the live terminal and repeat <code>status.count</code> from there onward. Ring offsets repeat
<code>status.vertexCount</code> from the live terminal onward. Empty output zeros all three tables. The unused
slots therefore describe empty ranges when the full geometry views feed a consumer such as
<code>GPUBufferSurface</code> on the same graph, including after a smaller replay. Use nonoverlapping writable
views and keep their aligned binding ranges disjoint when used together in a dispatch.</p>
<p>Each polygon status view contains one <code>uint32</code> word. Edge and polygon final capacities and status
are independent.</p>
<table>
<thead>
<tr>
<th><code>output.polygons.status</code> field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>requiredCount</code></td>
<td>Written feature count and feature demand before final publication.</td>
</tr>
<tr>
<td><code>vertexCount</code>, <code>requiredVertexCount</code></td>
<td>Written vertex count and vertex demand before final publication, including closing vertices.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Final feature or vertex capacity truncated the output to a prefix of whole rings.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when all eligible cells fit and the supplied input and polygon construction passed their checks.</td>
</tr>
<tr>
<td><code>invalidCount</code> (optional)</td>
<td>Rejected site rows and active triangles, plus one for an invalid clip window.</td>
</tr>
<tr>
<td><code>candidateOverflow</code> (optional)</td>
<td>Inherited triangle capacity loss or a site above the neighbor limit.</td>
</tr>
<tr>
<td><code>unresolvedCount</code> (optional)</td>
<td>Rows with missing, inconsistent or unsupported neighborhoods or numerical construction failure. Each row touching one or more edges incident to more than two triangles is counted once.</td>
</tr>
</tbody>
</table>
<p>Upstream loss, invalid inputs and detected structurally incomplete topology suppress all cells.
Topology checks detect missing site owners, references to non-owning duplicates and edges incident
to more than two triangles. The caller supplies valid Delaunay coverage. A triangle with an
unrepresentable circumcenter is rejected by the shared validity stage. A per-site neighbor-cap or
numeric failure can omit just that cell. Required counts then cover the rings that reached
publication. Check polygon <code>complete</code> before treating the published subset as the full diagram.</p>
<p>A cell uses at most 64 distinct neighbors and 69 vertices including closure. Ring scratch takes
552 bytes per site, and neighbor-link scratch takes 16 bytes per slot of
<code>max(siteCount, 3 * triangleCapacity)</code>. Device binding limits apply in addition to the edge limits
above. Clipping uses float32 with power-of-two scaling. Axis-aligned bisectors check rounded zero
evaluations with the exact orientation predicate and report a rounded false tie as unresolved. A
ring entirely inside the cancellation band of an oblique bisector is unresolved. Individual
oblique crossings and boundary classifications use float32, and independently clipped rings can
differ by roundoff along their shared boundary. View
contents and clip bounds may change per submission. View shapes, the presence of <code>output.polygons</code>
and the planar spatial context are fixed at construction.</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUDelaunayTessellation */}</p>
<p><a href="/luma-contributors/fn/delaunay-tessellation">View Delaunay tessellation (datum)</a></p>
<p><a href="/luma-contributors/fn/delaunay-tessellation">View Delaunay tessellation (kernel)</a></p>
<p><a href="/luma-contributors/fn/delaunay-tessellation">View Delaunay tessellation (graph)</a></p>
<p>{/* lens:GPUVoronoiDiagram */}</p>
<p><a href="/luma-contributors/fn/voronoi-diagram">View Voronoi diagram (datum)</a></p>
<p><a href="/luma-contributors/fn/voronoi-diagram">View Voronoi diagram (kernel)</a></p>
<p><a href="/luma-contributors/fn/voronoi-diagram">View Voronoi diagram (graph)</a></p>
<h3 id="gpumeshdifferentialoperators"><code>GPUMeshDifferentialOperators</code></h3>
<p>Add <code>GPUMeshDifferentialOperators</code> to a command graph with <code>graph.add</code>. Supply packed
<code>float32x3</code> positions and <code>uint32x3</code> triangle indices. Use a native Cartesian coordinate frame
with the same linear unit on all three axes. An explicit <code>spatialContext</code> uses <code>planar</code> coordinates
with the <code>native</code> metric. Height participates in the intrinsic mesh metric.
Either triangle winding is accepted. For named-value graphs, use
<code>GPUMeshDifferentialOperatorsOperation</code> and declare <code>vertexCount</code>, <code>triangleCount</code> and the input
and output value names.</p>
<p>Supply caller-owned packed output views with the following shapes.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.laplacian.rowOffsets</code></td>
<td><code>uint32</code></td>
<td><code>vertexCount + 1</code></td>
</tr>
<tr>
<td><code>output.laplacian.columnIndices</code>, <code>output.laplacian.values</code></td>
<td><code>uint32</code>, <code>float32</code></td>
<td><code>getMeshDifferentialEntryCapacity(vertexCount, triangleCount)</code> each</td>
</tr>
<tr>
<td><code>output.mass</code></td>
<td><code>float32</code></td>
<td><code>vertexCount</code></td>
</tr>
<tr>
<td><code>output.gradient</code>, with <code>vertexValues</code></td>
<td><code>float32x3</code></td>
<td><code>triangleCount</code></td>
</tr>
<tr>
<td><code>output.divergence</code>, with <code>faceVectors</code></td>
<td><code>float32</code></td>
<td><code>vertexCount</code></td>
</tr>
<tr>
<td><code>output.geodesic.distance</code>, <code>output.geodesic.validity</code>, with <code>geodesic</code></td>
<td><code>float32</code>, <code>uint32</code></td>
<td><code>vertexCount</code> each</td>
</tr>
<tr>
<td>Each named status view</td>
<td><code>uint32</code></td>
<td>1</td>
</tr>
</tbody>
</table>
<p>Inputs use separate storage from outputs. Packed outputs can share a buffer at disjoint logical
offsets if used in separate dispatches. Outputs written together require disjoint aligned
bindings. Put divergence and its read-only mass view in separate buffers.</p>
<p>CSR rows contain strictly ascending columns and an explicit diagonal. The final row offset gives
the live entry count. The matrix stores the signed coefficients of the cotangent stiffness
<code>K = Gᵀ A G</code>, positive semidefinite in exact arithmetic, where <code>G</code> is the piecewise-linear
gradient and <code>A</code> is the face-area matrix. The strong Laplace–Beltrami operator is <code>−M⁻¹K</code>.
Each retained triangle contributes one third of its area to the lumped mass <code>M</code> at each corner.
The optional gradient is tangential and uses one scalar per vertex. The optional divergence
applies the mass-normalized negative adjoint <code>−M⁻¹GᵀA</code> to one ambient XYZ vector per triangle.
Its normal component contributes zero. A vertex with zero mass or a nonfinite incident vector
receives NaN divergence. Invalid faces, nonfinite scalars, or differences and gradients outside
float32 range produce NaN at the affected gradient rows.</p>
<p>The mesh accepts 3–65,535 vertices and 1–131,072 triangles. Allocate
<code>vertexCount + 9 × triangleCount</code> CSR columns and values. Malformed indices, repeated corners,
nonfinite coordinates and nearly degenerate or ill-scaled triangles are omitted and counted in
<code>output.status.invalidCount</code>. The greatest absolute edge component over the three edges must lie
within <code>[1e-8, 1e8]</code>. After dividing both edges from one corner by that scale, their cross-product
norm must be at least <code>1e-6</code>.</p>
<p>Assembly <code>status.code</code> is 1 if a vertex exceeds 128 retained incident triangles. CSR, mass and
divergence are unusable on that route. Code 2 marks unsupported stiffness. Each retained element
must have a conservative nonzero eigenvalue ratio bound <code>(3/4) / trace(K_face)²</code> of at least
<code>2^-22</code>. A diagonal sum that rounds away an entire positive incident contribution also triggers
code 2. This route writes CSR for diagnosis and suppresses geodesics. Mass and differential fields
still describe the retained geometry. Code 1 takes precedence over code 2. Assembly
<code>status.complete</code> is one when the code is zero and all supplied triangles participated.</p>
<p>For geodesics, pack <code>sourceVertex</code> and <code>timeStep</code> into a two-word <code>float32</code> parameter view.
The time step is in squared coordinate units, accepts <code>[1e-16, 1e16]</code> and is typically the square
of the mean edge length. The source must have retained incident mass. The heat step uses backward
Euler with natural boundary conditions. The two systems use Jacobi PCG, with the heat system
scaled by the time step and the Poisson unknown scaled by its square root. A zero or nonfinite
heat gradient contributes zero direction and clears completeness if it occurs on a retained
face in the source component. The Poisson system removes both couplings at the source and uses
a unit source diagonal. A component-wide additive shift puts the minimum at zero and preserves
potential differences. A source more than <code>1e-5 × sqrt(timeStep)</code> above this minimum triggers the
material undershoot status. Unseeded components publish NaN and zero validity.
<a href="https://arxiv.org/abs/1204.6216">Geodesics in Heat, Crane, Weischedel and Wardetzky (2013)</a></p>
<p>The graph can replay with updated positions, indices, fields, source and time step. Component
labeling uses up to 32 rounds. Each PCG solve defaults to <code>maximumIterations: 64</code> and accepts
1–128 iterations. <code>toleranceSquared</code> is the absolute squared residual tolerance of the scaled
systems and defaults to <code>1e-12</code>. The published luma.gl 10.0.0 <code>GPUJacobiPCG</code> takes that tolerance
as a host number. Both solves capture the same float32 threshold at construction, including for
status. A different tolerance or iteration budget requires rebuilding the graph.</p>
<table>
<thead>
<tr>
<th>Geodesic status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>code</code></td>
<td>0 ordinary estimate, 1 invalid source or time step, 2 source has zero retained mass, 3 unsupported assembly, 4 component budget exhausted, 5 heat solve failure, 6 Poisson solve failure, 7 nonfinite distance, 8 unresolved heat direction, 9 material undershoot below the source</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Both PCG residuals meet the threshold, heat directions resolve and distances are finite in the source component.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>Component labeling or a finite PCG solve exhausted its budget before meeting its convergence criterion.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>Code zero, converged distances cover the source component and all supplied triangles participated.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>The heat method produced a distance field.</td>
</tr>
</tbody>
</table>
<p>A finite budget exit or codes 8 and 9 can retain valid per-vertex estimates with
<code>complete = 0</code>. Code 8 takes precedence over code 9. Omitted triangles also clear completeness
even if the retained mesh produces usable distances.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUMeshDifferentialOperators,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUMeshDifferentialParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  MESH_DIFFERENTIAL_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMeshDifferentialOperatorsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addMeshDistances</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUMeshDifferentialOperatorsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geodesic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMeshDifferentialOperatorsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUMeshDifferentialOperatorsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geodesic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mesh-heat-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">MESH_DIFFERENTIAL_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUMeshDifferentialParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({sourceVertex: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, timeStep: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMeshDifferentialOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">props,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    geodesic: {parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameters;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Destroy the returned buffer when the graph no longer uses it.</p>
<p>{/* lens:GPUMeshDifferentialOperators */}</p>
<p>{/* parameters: GPUMeshDifferentialOperators generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumeshdifferentialoperators-parameters"><code>GPUMeshDifferentialOperators</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMeshDifferentialOperators</code>.</p>
<ul>
<li>Packer: <code>getGPUMeshDifferentialParameterValues(props)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>geodesic.parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMeshDifferentialParameterValues</code>:</p>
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
<td><code>sourceVertex</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumeshhelmholtzhodge"><code>GPUMeshHelmholtzHodge</code></h3>
<p><code>GPUMeshHelmholtzHodge</code> projects a piecewise-constant vector field on a triangle surface onto
gradients of a continuous piecewise-linear vertex potential. Add the contributor to a command
graph with <code>graph.add</code>. For named graph values, use <code>GPUMeshHelmholtzHodgeOperation</code> with
<code>vertexCount</code>, <code>triangleCount</code>, and names for every input and output leaf.
Import both classes from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x3</code></td>
<td>One native Cartesian XYZ row per vertex in a common linear unit</td>
</tr>
<tr>
<td><code>triangles</code></td>
<td><code>uint32x3</code></td>
<td>One vertex-index triplet per triangle, either winding</td>
</tr>
<tr>
<td><code>faceVectors</code></td>
<td><code>float32x3</code></td>
<td>One ambient Cartesian vector in triangle input order</td>
</tr>
<tr>
<td><code>output.potential</code></td>
<td><code>float32</code></td>
<td>One per vertex</td>
</tr>
<tr>
<td><code>output.gradient</code>, <code>output.residual</code></td>
<td><code>float32x3</code></td>
<td>One per triangle</td>
</tr>
<tr>
<td><code>output.residualSquared</code></td>
<td><code>float32</code></td>
<td>One squared Euclidean norm of the integrated weak residual</td>
</tr>
<tr>
<td>Each <code>output.status</code> field</td>
<td><code>uint32</code></td>
<td>One</td>
</tr>
</tbody>
</table>
<p>The packed outputs are caller-owned and use storage separate from the inputs. Writable views
must be disjoint. Views written together by one dispatch require disjoint aligned bindings.
The mesh admits 3–65,535 vertices and 1–131,072 triangles with up to 128 incident faces per
vertex. It requires the complete, numerically supported assembly described in
<a href="#gpumeshdifferentialoperators"><code>GPUMeshDifferentialOperators</code></a>, including its face scale,
degeneracy and stiffness checks. The device must support eight storage bindings per shader
stage and the required packed storage sizes.</p>
<p>With per-face areas <code>A</code>, piecewise-linear gradient <code>G</code>, and lumped mass <code>M</code>, the stiffness is
<code>K = Gᵀ A G</code> and divergence at positive-mass vertices is <code>−M⁻¹Gᵀ A</code>. The projection solves
<code>K u = Gᵀ A X</code> and minimizes the area-weighted squared difference between the input field <code>X</code>
and the gradient <code>G u</code>. It forms the integrated right-hand side directly, avoiding a float32
division and multiplication by mass. Up to 32 labeling rounds identify components of the
structural vertex graph. The solve imposes a symmetric zero-potential constraint at the
lowest vertex ID in each component. Isolated vertices have zero potential.</p>
<p>The weak formulation includes boundary test functions, giving natural co-normal flux matching
<code>∂ν u = X · ν</code> at open boundaries, where <code>ν</code> is the outward tangent co-normal. The residual
<code>X − G u</code> retains any ambient-normal component and contains the remaining solenoidal and
harmonic contributions together. After Jacobi PCG, the operation measures
<code>||Gᵀ A (X − G u)||₂²</code> over all vertices, including the constraint vertices.</p>
<p>The safe magnitude for an integrated load at a free vertex is <code>2 ** 63 / sqrt(vertexCount)</code>,
rounded to float32. Larger finite loads are flagged before PCG squares them. The internal PCG
threshold is <code>min(toleranceSquared / (4 * vertexCount), 2 ** 62)</code>. The cap keeps the upstream
shader literal representable. The full weak residual check uses the caller's float32 tolerance.</p>
<table>
<thead>
<tr>
<th><code>status.code</code></th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Converged result or finite PCG budget exit</td>
</tr>
<tr>
<td>1</td>
<td>Incomplete mesh assembly, including an omitted face, excess incidence or unsupported stiffness</td>
</tr>
<tr>
<td>2</td>
<td>Component labeling failed to reach a fixed point in 32 rounds</td>
</tr>
<tr>
<td>3</td>
<td>Nonfinite face vector or integrated right-hand side</td>
</tr>
<tr>
<td>4</td>
<td>Free-row load exceeds the safe magnitude, PCG breaks down, or the solver residual is nonfinite</td>
</tr>
<tr>
<td>5</td>
<td>Nonfinite potential, projected field or measured weak residual</td>
</tr>
<tr>
<td>6</td>
<td>The PCG recurrence met its threshold and the full weak residual check failed</td>
</tr>
</tbody>
</table>
<p>A converged projection sets <code>complete = converged = 1</code>. A finite PCG budget exit publishes the
last iterate and sets <code>iterationLimitReached = 1</code> with <code>complete = converged = 0</code>. The residual
is provisional in that case. A nonzero code from <code>MESH_HODGE_CODE</code> clears <code>complete</code> and <code>converged</code> and
writes NaN to the numeric result fields. Code 2 also sets <code>iterationLimitReached = 1</code>.
Every run rewrites the fields and status. The operation performs no readback.</p>
<p>{/* lens:GPUMeshHelmholtzHodge */}</p>
<h4 id="gpumeshhelmholtzhodge-parameters"><code>GPUMeshHelmholtzHodge</code> parameters</h4>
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
<td><code>maximumIterations</code> (optional)</td>
<td><code>number</code></td>
<td>Jacobi PCG round budget in <code>[1, 128]</code>. Default <code>64</code>.</td>
</tr>
<tr>
<td><code>toleranceSquared</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance on the measured squared weak residual, in the squared units of the integrated load. Accepts values from float32 <code>1e-20</code> through the largest finite float32. Default <code>1e-12</code>.</td>
</tr>
</tbody>
</table>
<p>The context, port identities, row counts, budget and tolerance are compile-time. As with mesh
heat geodesics, the published luma.gl 10.0.0 PCG requires a host scalar tolerance. Changing
either solver parameter rebuilds the graph. Positions, indices and vectors can all change
between submissions on the same graph.</p>
<h3 id="gpumeshmeasures"><code>GPUMeshMeasures</code></h3>
<p>Import <code>GPUMeshMeasures</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add
<code>graph.add(new GPUMeshMeasures({mesh, output}))</code> after the mesh producer. The contributor reads
the GPU-reported live position and triangle prefixes. Use the producer's Cartesian storage
frame with one linear scale across all three axes. Recognized XYZ and compass labels must be
right-handed in storage order. For custom labels the caller must supply right-handed order.
Bounds use stored coordinates and exclude vertices unreferenced by usable faces. The frame
origin is metadata. Area and volume use squared and cubed storage units, respectively.</p>
<h4 id="gpumeshmeasures-parameters"><code>GPUMeshMeasures</code> parameters</h4>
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
<td><code>id</code> (optional)</td>
<td><code>string</code></td>
<td>Graph contributor ID. Default <code>mesh-measures</code>.</td>
</tr>
<tr>
<td><code>mesh</code></td>
<td><code>GPUIndexedMeshPort</code></td>
<td>Packed <code>float32x3</code> positions, <code>uint32x3</code> triangles, frame and six required one-row <code>uint32</code> status views. Supply all three smoothing status views together when present. Normals and source rows are unused.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUMeshMeasuresOutput</code></td>
<td>Caller-owned, one-row packed destinations with disjoint aligned binding ranges. Use buffers separate from all mesh views, including companions, and one graph import handle per writable buffer.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>area</code></td>
<td><code>float32</code></td>
<td>Area of usable faces. Zero for an empty usable prefix.</td>
</tr>
<tr>
<td><code>minimum</code>, <code>maximum</code></td>
<td><code>float32x3</code></td>
<td>Referenced bounds in storage-axis order. Each component is NaN when no face is usable.</td>
</tr>
<tr>
<td><code>signedVolume</code></td>
<td><code>float32</code></td>
<td>Algebraic volume in the supplied winding. NaN when <code>validity = 0</code>.</td>
</tr>
<tr>
<td><code>boundaryEdgeCount</code>, <code>nonManifoldEdgeCount</code>, <code>inconsistentWindingEdgeCount</code></td>
<td><code>uint32</code></td>
<td>Counts of distinct indexed edges with one incident face, more than two, or exactly two with the same direction, respectively.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One when signed volume meets the input, topology and numerical conditions below.</td>
</tr>
<tr>
<td><code>status.complete</code>, <code>status.inputIncomplete</code>, <code>status.invalidCount</code></td>
<td><code>uint32</code></td>
<td>Completeness of area, bounds and incidence, upstream loss flag, and number of excluded faces.</td>
</tr>
<tr>
<td><code>status.converged</code>, <code>status.iterationLimitReached</code>, <code>status.unresolvedCount</code> (optional)</td>
<td><code>uint32</code></td>
<td>Component-labeling diagnostics and count of withheld face-volume terms. Both iteration flags are zero when labeling is skipped.</td>
</tr>
</tbody>
</table>
<p>The mesh has capacity for at most 8,388,608 positions and 1,048,576 triangles, subject to the
device's packed storage and scratch limits. The status-capture kernel can use eight storage
bindings when smoothing status is supplied. Work scales with the supplied capacities. Live
counts are clamped to capacity. Missing producer completeness, overflow, mismatched required
counts or a smoothing budget exit sets <code>status.inputIncomplete</code>. Faces with bad indices,
repeated corners, nonfinite coordinates, coordinate magnitude above <code>2 ** 30</code>, or a degenerate
or unsupported normal are excluded. The largest absolute normal component must be at least
<code>2 ** -120</code>. Area and edge counts are zero with no usable faces. Complete open and empty inputs
can give <code>status.complete = 1</code> while volume is unavailable. Every output is rewritten on replay.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>Face normals use filtered projected determinants and share mesh sampling's exact fallback on the
original coordinates for cancellation-prone projections. The fallback rounds the determinant
toward zero to float32. Exactly collinear faces contribute no area or edges. Faces whose exact
fallback is unsupported are included in <code>status.invalidCount</code>. The same stored normal is used for
area and volume. Two stable luma.gl sorts group canonical pairs of vertex indices. Coincident
positions with different indices remain distinct. Weld a triangle soup before measuring shared edges.</p>
<p><code>validity = 1</code> requires complete input, at least one usable face, two oppositely directed incidents
per edge, component convergence within 32 GPU-gated rounds and usable signed terms. The volume
sum anchors each component at its lowest-indexed vertex. A face term is withheld if a nonzero
factor is subnormal, if any nonzero displacement-normal product has a sum of factor exponents
below <code>-123</code>, or if the nonzero computed determinant has an exponent below <code>-123</code>. This
conservative screen keeps terms away from subnormal float32 after division by six. Any withheld
term clears volume validity. Wide components and opposing large terms can lose precision in float32.</p>
<p>Inward shells contribute negatively and separate components can cancel. Self-intersections,
duplicate sheets, non-manifold vertices, nesting and physical solid volume require separate
checks. A consistently inward shell may have a valid negative volume and still needs reorientation
for the outward-positive mesh signed-distance classifier. Mesh differential assembly accepts open
surfaces and either winding under its own contract.</p>
<p>The synthetic comparison fixtures use referenced bounds, indexed edge multiplicities and the
projected-flux volume integral used by trimesh's mass-properties convention. The expected
tetrahedron volumes are <code>+4</code> and <code>-4</code> for the two windings, including the outward case with padded
capacity. The open sheet has four boundary edges. Three faces sharing one edge have six boundary
edges and one non-manifold edge. Trimesh's <code>is_volume</code> requires positive volume. This contributor's
validity flag also accepts an interpretable negative volume and publishes NaN on open surfaces.</p>
<p>{/* lens:GPUMeshMeasures */}</p>
<h3 id="gpumeshsampling"><code>GPUMeshSampling</code></h3>
<p>Add <code>new GPUMeshSampling({mesh, parameters, sampleCount, output})</code> to a
<code>GPUCommandGraph</code>. Pass the complete <code>GPUIndexedMeshPort</code> with packed <code>float32x3</code> vertices,
packed <code>uint32x3</code> triangles, the frame of the stored positions and the producer's live status
views. The stored XYZ axes must be Cartesian and use one linear scale. The contributor exposes
the captured mesh frame as <code>frame</code>. Construction fixes the frame, view identities and layouts,
and <code>sampleCount</code>. Pack the seed, scenario and starting sample ID into a caller-owned <code>uint32</code>
<code>GPUParameterBuffer</code>. Positions, triangles, live mesh status and the three parameter words can
change on replay.</p>
<p>The sampler measures the live triangles in stored 3D coordinates with a scaled cross-product
norm. Ambiguous projected determinants use the shared exact orientation arithmetic. Published
GPU reductions and a split-word scan build an inclusive fixed-point area CDF in original
triangle order. The counter stream uses the absolute sample ID as its cell, with step and draw
both zero. One word selects a face by area. The high 24 bits of each of the next two words
place a point in a unit square, which is folded into the unit triangle to produce barycentric
weights. Every draw is with replacement. On the same device,
keep the live mesh, its order, seed and scenario fixed to reproduce each sample across packed
output slices. Set <code>sampleIdOffset</code> to the first absolute ID of each slice. Use separate seeds or
scenarios for independent uses of the counter stream.</p>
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
<td><code>positions</code></td>
<td><code>float32x3</code></td>
<td>Sample positions in the captured mesh frame. Edge-relative interpolation preserves constant axes.</td>
</tr>
<tr>
<td><code>ids</code></td>
<td><code>uint32</code></td>
<td>Absolute sample IDs.</td>
</tr>
<tr>
<td><code>sourceTriangleRows</code></td>
<td><code>uint32</code></td>
<td>Rows in the supplied triangle view.</td>
</tr>
<tr>
<td><code>barycentricCoordinates</code></td>
<td><code>float32x3</code></td>
<td>Three weights in source triangle index order.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One in the live prefix and zero throughout spare capacity.</td>
</tr>
<tr>
<td>Each <code>status</code> field</td>
<td><code>uint32</code></td>
<td>One caller-owned row.</td>
</tr>
</tbody>
</table>
<p>Every sample column has the capacity of <code>output.ids</code>. After <code>status.count</code>, float lanes are
NaN and both ID columns contain <code>0xffffffff</code>. Use <code>positions</code> and <code>validity</code> as the positions
and mask of <code>GPUPointCloudRasterize</code> in a compatible frame. For <code>GPUPointCloudFeatures</code>,
build the neighborhood index and queries over the live position prefix.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>requiredCount</code></td>
<td>Requested draws when positive-weight support exists and the ID range is valid. Otherwise zero.</td>
</tr>
<tr>
<td><code>count</code></td>
<td>The required count clamped to output capacity.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when output capacity drops requested rows.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>Upstream loss, inconsistent live extents, a smoothing budget exit (<code>iterationLimitReached</code>) or a reserved sample-ID range. Surface nets with default disabled smoothing remain eligible for certification.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Live triangles rejected for indices outside the live vertex prefix or nonfinite or out-of-range coordinates.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Live triangles skipped because of subnormal coordinates or an ambiguous determinant outside the exact helper's normal float32 output range or 200-bit exponent span.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the input is certified, no live faces are rejected or unresolved, the ID range is valid and capacity suffices. This includes a well-formed zero-area or empty mesh.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One when any sample was emitted.</td>
</tr>
</tbody>
</table>
<p>Finite collinear faces contribute zero weight. Positive area below the normal range can produce
an unresolved face. Relative area quantization and the finite 32-bit area draw can make
extremely small intervals unreachable. Usable faces can still yield samples after upstream
loss, provided the ID range is valid. A zero-vertex-capacity mesh is valid with zero live faces.</p>
<p>Vertex capacity, triangle capacity, output capacity and requested count each have a maximum of
8,388,608. Referenced coordinates must be finite with absolute value at most <code>2 ** 60</code>.
Seed and scenario are uint32 words. The largest sample ID is <code>0xfffffffe</code>. The packer refuses a
reserved first ID, and the GPU suppresses a request whose range would reach <code>0xffffffff</code>.
Views and CDF scratch must fit the device's storage limits. Output views may share a backing
buffer when their logical ranges are disjoint. Views written in the same pass also need separate
aligned bindings. Only used, nonempty mesh and output columns are bound. Execution does no
readback.</p>
<p>{/* lens:GPUMeshSampling */}</p>
<p>{/* parameters: GPUMeshSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumeshsampling-parameters"><code>GPUMeshSampling</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMeshSampling</code>.</p>
<ul>
<li>Packer: <code>getGPUMeshSamplingParameterValues(seed, scenario?, sampleIdOffset?)</code>, writes <code>GPU_MESH_SAMPLING_PARAMETER_LENGTH</code> (3) <code>uint32</code> values.
<ul>
<li><code>seed</code> (<code>number</code>)</li>
<li><code>scenario</code> (<code>unknown</code>)</li>
<li><code>sampleIdOffset</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpumeshsimplification"><code>GPUMeshSimplification</code></h3>
<p>For mesh field or containment queries, import the mesh views into the consumer
graph and use <code>getGPUIndexedMeshSignedDistanceInputs</code> or
<code>getGPUIndexedMeshWindingNumberInputs</code> with the simplifier's latest status.</p>
<p>Add <code>GPUMeshSimplification</code> to a command graph with <code>graph.add</code>. It takes an oriented
<code>GPUIndexedMeshPort</code> with packed <code>float32x3</code> positions, <code>uint32x3</code> triangle indices and six live
geometry status words. The three axes must use the same Cartesian linear scale. An explicit
<code>spatialContext</code> must resolve to the same frame. A producer such as <code>GPUVolumeIsosurface</code> can
supply the input via <code>getGPUVolumeIsosurfaceMesh</code>. Use <code>GPUMeshSimplificationOperation</code> in named
graphs and declare the frame, capacities and value names. The named form also accepts all three
smoothing status names together.</p>
<p>The mesh admits up to 131,072 position rows, 262,144 triangle rows and 32 incident faces per vertex.
Position components must be zero or normal float32 values within ±2²⁰. The device must fit the
packed views and scratch bindings and support eight storage buffers per shader stage.
Each output geometry capacity covers its corresponding input capacity within the same limits.
Supply one source row per output geometry slot and one remap row per input position slot. All
views belong to the command graph. Writable logical ranges must be distinct and their aligned
ranges must be disjoint within each dispatch. Borrowed inputs, including optional normals and
provenance, require backing buffers separate from all writable views.</p>
<p>The round sums incident face-plane quadrics in input face order. Each edge scores its rounded
midpoint and both endpoints. A mixed boundary/interior edge is pinned to its boundary endpoint,
and an interior chord between boundary vertices is refused. Candidates must satisfy the link
intersection check and preserve the orientation of surviving faces. The normalized normal dot
product must exceed 0.05. Input and moved faces require a scaled cross-product norm of at least
0.0001 and a largest absolute edge component of at least 2⁻³⁰. A winding-preserving cyclic order
starting at the lexicographically first position makes the conditioning rule independent of the
submitted starting corner.</p>
<p>An edge wins only if it ranks first across the union of both closed vertex stars. For an edge,
ties prefer lower displacement, then midpoint, first endpoint and second endpoint. Across edges,
the source face row and cyclic edge corner break equal scores. The selected stars are disjoint.
The survivor uses the lower original vertex row. Compaction preserves source order, and provenance
refers to the immediate input. Isolated vertices are kept. For nearly equal quadric costs,
float32 backend arithmetic can affect the rank.</p>
<p>The packed <code>maximumError</code> is a per-submission limit in stored units in [0, 2²⁴]. The packer rounds
downward. An edge's displacement bound is the larger endpoint movement, rounded conservatively
outward. The mapping of a triangle moves each point by a convex combination of the vertex
displacements. A removed face maps to an edge in a surviving triangle and each new triangle is
the image of a surviving input triangle. The reported maximum bounds both directed surface
deviations for this round. At ordinary scales the endpoint norm is inflated by 1.00001. A unit
midpoint movement is refused at a limit of 1 and admitted at 1.00002 when otherwise legal. The
limit applies even to zero quadric cost. Global self-intersection checks, attribute simplification
and multi-round scheduling are outside this operation's scope. Later rounds can encounter a
vertex that exceeds the input incidence cap.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Rows or meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code>, <code>triangles</code></td>
<td><code>float32x3</code>, <code>uint32x3</code></td>
<td>Compact mesh prefixes at the published counts</td>
</tr>
<tr>
<td><code>vertexSourceRows</code>, <code>triangleSourceRows</code></td>
<td><code>uint32</code></td>
<td>Representative input vertex and surviving input triangle, respectively</td>
</tr>
<tr>
<td><code>remap</code></td>
<td><code>uint32</code></td>
<td>Old vertex to compact output vertex, with <code>0xffffffff</code> for inactive or withheld rows</td>
</tr>
<tr>
<td><code>maximumDisplacement</code></td>
<td><code>float32</code></td>
<td>One conservative bound in stored units, zero when unchanged and NaN when withheld</td>
</tr>
<tr>
<td><code>status</code></td>
<td>one <code>uint32</code> per field</td>
<td>Counts, completion and diagnostics below</td>
</tr>
</tbody>
</table>
<p><code>vertexCount</code> and <code>count</code> give the live prefixes. <code>requiredVertexCount</code> and <code>requiredCount</code> match
them and <code>overflow</code> is zero because destinations cover the input capacities. <code>complete</code> certifies a
finished round with valid vertex links. A valid round can finish unchanged. <code>errorLimitReached</code>
reports that at least one edge had legal placements and the bound blocked all of them.
<code>collapseCount</code> counts applied edges and <code>approximation</code> is one if any edge collapsed.</p>
<p>An invalid vertex link clears <code>complete</code> and blocks affected candidate neighborhoods. Independent
legal collapses may still publish compact geometry, remap and displacement. <code>invalidCount</code>
counts positions, triangles or links in the first failing validation phase. A bad position or
triangle, invalid parameter, incidence overflow (<code>candidateOverflow</code>) or refused upstream
certificate, live counts or smoothing budget (<code>inputIncomplete</code>) withholds all rows, clears the
live counts, writes an all-missing remap and publishes NaN displacement. Geometry and provenance
tails remain untouched.</p>
<p>The contributor exposes <code>mesh</code> with the input axes and units and the compact geometry and source
views. Regenerate normals from the emitted topology when needed. For a static consumer, read a
coherent status snapshot for the same submission and pass it to <code>mesh.getLiveViews(graph, statusValues)</code>
to obtain exact-length views and the accompanying status. Check <code>complete</code> before handing the
prefixes to a consumer that requires a certified result. Parameter values can be rewritten
between submissions of the same compiled graph.</p>
<p>{/* lens:GPUMeshSimplification */}</p>
<p>{/* parameters: GPUMeshSimplification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumeshsimplification-parameters"><code>GPUMeshSimplification</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMeshSimplification</code>.</p>
<ul>
<li>Packer: <code>getGPUMeshSimplificationParameterValues(maximumError)</code>, writes <code>GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li><code>maximumError</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpulabelpoint"><code>GPULabelPoint</code></h3>
<p>featureCount is at most 67,108,863 and gridSize at most 65,535; the output and squared grid address
space must also fit the device.</p>
<p>Finds an interior label point for each polygon, its pole of inaccessibility, with the inscribed radius around it.</p>
<p><a href="/luma-contributors/fn/label-point">View Label point (result)</a></p>
<p>A label point inside each polygon, the pole of inaccessibility (turf <code>pointOnFeature</code>, Shapely
<code>representative_point</code>, polylabel). Props: the four-level polygon layout (<code>positions</code>, <code>featureOffsets</code>,
<code>polygonOffsets</code>, <code>ringOffsets</code>), <code>initialGridSize</code> (16), <code>refinementGridSize</code> (8), <code>refinementRounds</code> (6), <code>refinementCandidates</code> (4) and
<code>output: {points, publishedCenterClearance?, precisionLimited?, degenerate?}</code>. The rule is even-odd across rings. It starts from seeds
(scanline interval midpoints, guaranteed interior), then a coarse grid, then refines the best cells whose
bound can still win. If no part of an archipelago is hit by the three feature scanlines, they are repeated
through the bounds of the largest ring before the search falls back to the first vertex. The inside test
is an f32 even-odd crossing that only places candidates (it is not a topology claim; the exact rule is
<code>utils/exact-geometry-wgsl.ts</code>). <code>publishedCenterClearance</code> is the inscribed radius at the written point,
and <code>degenerate = 1</code> means the published point has no positive clearance (including empty or
unusable labels). It tests label usability, not polygon validity or the mathematical existence
of an interior point. It is planar and greedy: on long multi-lobed shapes it can miss the true pole (the worst ratio to
Shapely <code>polylabel</code> was above 0.97 in the random test), so raise <code>initialGridSize</code> or
<code>refinementCandidates</code>. Cost is sequential per feature, except that polygons with more than
<code>smallFeatureVertexLimit</code> vertices (default 32) use a workgroup path with bit-identical results.</p>
<p>Label bounds use the contiguous vertex interval from the feature's first ring offset to its final
ring offset. If the final offset is at or below the first, the feature publishes a NaN point and
clearance and sets <code>degenerate = 1</code>, even if an individual ring contains vertices.
<code>CPULabelPointOperation</code> defaults to the GPU's resident offset semantics and accepts
<code>storage: 'compact'</code> to check the full hierarchy. <code>computeLabelPointOnCPU</code> defaults to compact
validation and accepts
<code>storage: 'resident-capacity'</code> for resident snapshots.</p>
<p>Clearance is recomputed at the published float32 center after rounding the search candidate.
<code>publishedCenterClearance</code> has one <code>float32</code> row per feature, in planar
position units; optional <code>precisionLimited</code> is one <code>uint32</code> row per feature and is 1 when the
reported clearance is below the search clearance. Currently this includes clearance scalar rounding:
the diamond <code>(±3,0),(0,±3)</code> keeps center <code>(0,0)</code> but sets the flag when <code>3/sqrt(2)</code> rounds downward.
The flag alone does not prove the center moved. Both clearance spellings must use the same
destination if supplied together.
A square starting at
<code>(1048576,1048576)</code> with side 0.125 has true center <code>(1048576.0625,1048576.0625)</code> and radius
0.0625, but no float32 coordinate strictly between its edges. Its published point is a boundary
corner: the CPU twin now reports clearance 0, <code>degenerate = 1</code> and <code>precisionLimited = 1</code>, rather
than assigning the unrounded center's positive radius to that point. Subtract a common local origin before
float32 upload, perform the search and downstream predicates in that frame, and restore the
origin only for presentation. More search rounds cannot recover an unrepresentable coordinate.
Representability and the distinction between search error and roundoff are described for
<a href="/luma-contributors/docs/api/gpu-geometry-refinement#circle-outputs-and-coordinate-precision"><code>GPUMaximumInscribedCircle</code></a>.</p>
<p>Planar only: a longitude/latitude <code>spatialContext</code> throws at construction; project first with
<code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>. Declares <code>measure: 'distance'</code>: a Lambert
equal-area local frame throws; use an azimuthal-equidistant frame.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPULabelPoint */}</p>
<p><a href="/luma-contributors/fn/label-point">View Label point (datum)</a></p>
<p><a href="/luma-contributors/fn/label-point">View Label point (kernel)</a></p>
<p><a href="/luma-contributors/fn/label-point">View Label point (graph)</a></p>
<h3 id="gpulabelconflictgraph"><code>GPULabelConflictGraph</code></h3>
<p>Use <code>GPULabelConflictGraph</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> to
find overlaps between candidate label boxes before placement or displacement. Supply
packed <code>float32x4</code> boxes in <code>[minX, minY, maxX, maxY]</code> order and one packed
<code>uint32</code> owner in <code>featureIds</code> per candidate. Two candidates conflict when their
interiors overlap along both axes and their owners differ. Edge and corner contact is
allowed. Use screen pixels or projected planar units consistently across the boxes and
the grid. The optional <code>spatialContext</code> declares that frame.</p>
<p>Write <code>getGPULabelConflictGraphParameterValues({cellSize, gridOrigin})</code> to a three-word
<code>float32</code> <code>GPUParameterBuffer</code> and import its view as <code>parameters</code>. The origin defaults
to <code>[0, 0]</code>, each origin axis may have magnitude up to 2⁶⁰, and the cell side must be in
[2⁻⁶⁰, 2⁶⁰]. Choose a cell size that keeps typical boxes within four cells per axis.
The spatial hash uses conservative cell ranges within [−16,384, 16,383] and pads range
endpoints for WGSL rounding. Valid boxes outside safe hash coverage use exact GPU
comparisons. Dense cells and fallback comparisons can require quadratic work.</p>
<p>Add the contributor with <code>graph.add(contributor)</code>. Give it distinct caller-owned
packed <code>uint32</code> output buffers that are disjoint from the inputs.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Length</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>leftRows</code>, <code>rightRows</code></td>
<td><code>maximumPairs</code> each</td>
<td>Retained pairs of input row indices, with the smaller row first and pairs in lexicographic order.</td>
</tr>
<tr>
<td><code>degrees</code></td>
<td>Candidate count</td>
<td>Retained neighbor count per candidate.</td>
</tr>
<tr>
<td><code>offsets</code></td>
<td>Candidate count + 1</td>
<td>Start of each row's neighbor list, with a final sentinel of <code>2 * count</code>.</td>
</tr>
<tr>
<td><code>neighbors</code></td>
<td><code>2 * maximumPairs</code></td>
<td>Both directions of every retained pair, sorted by neighbor row within each list.</td>
</tr>
</tbody>
</table>
<p>Each status view has one <code>uint32</code> row.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of retained pairs.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Exact number of conflicts among eligible rows before truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when <code>requiredCount</code> exceeds <code>maximumPairs</code>.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Rows excluded for an owner ID of <code>0xffffffff</code>, nonfinite endpoints, or nonpositive area. Invalid grid parameters exclude every row.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the parameters and every row are usable and all conflicts were retained.</td>
</tr>
</tbody>
</table>
<p>Read the pair columns through <code>count</code> and the adjacency column through <code>2 * count</code>.
Overflow keeps the lexicographically first pairs and builds the adjacency from that
same subset. Zero capacity still computes <code>requiredCount</code>. Invalid grid parameters
clear <code>complete</code> even on empty input. Endpoint comparisons preserve float32 subnormals
and treat signed zeros as the same endpoint.</p>
<p>The operator accepts at most 16,384 candidates and 1,048,576 retained pairs, subject to
device limits. Box, owner and parameter contents can change between submissions. Rebuild
when view identities, lengths or <code>maximumPairs</code> change.</p>
<p>{/* lens:GPULabelConflictGraph */}</p>
<p>{/* parameters: GPULabelConflictGraph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulabelconflictgraph-parameters"><code>GPULabelConflictGraph</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULabelConflictGraph</code>.</p>
<ul>
<li>Packer: <code>getGPULabelConflictGraphParameterValues({ cellSize, gridOrigin = [0, 0] })</code>, writes <code>GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULabelConflictGraphParameterValues({   cellSize,   gridOrigin = [0, 0] })</code>:</p>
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
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>gridOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointlabelplacement"><code>GPUPointLabelPlacement</code></h3>
<p>Place axis-aligned label boxes around points in descending priority order. Supply packed
<code>float32x2</code> <code>anchors</code> and <code>labelSizes</code> (width, height) and one <code>float32</code> priority per row.
Equal priorities, including signed zeros, are ordered by ascending input row. An optional
<code>uint32</code> <code>mask</code> keeps nonzero rows, and optional <code>float32x4</code> <code>obstacleBoxes</code> reserve
<code>[minX, minY, maxX, maxY]</code> rectangles. Measure each label before calling the contributor.
Use <code>coordinateUnits: 'screen'</code> for x-right, y-down pixels or <code>'map'</code> for x-right, y-up
planar map coordinates. An optional planar <code>spatialContext</code> describes the map frame. Anchors,
sizes, obstacles and parameters use the same coordinates and units.</p>
<p>Add the contributor with <code>graph.add(new GPUPointLabelPlacement(props))</code>. Supply caller-owned
<code>output.chosenPositions</code> (<code>uint32</code>) and <code>output.boxes</code> (<code>float32x4</code>) with one row per input.
Each output has a separate buffer disjoint from the inputs. The default candidate order is
upper-right, lower-right, upper-left, lower-left, right, left, above, below. The
<code>candidatePositions</code> prop accepts an ordered subset of one to eight unique positions. The
output indices always refer to <code>GPU_POINT_LABEL_POSITIONS</code>. An unplaced row receives
<code>GPU_POINT_LABEL_NOT_PLACED</code> and four NaNs. Boxes may touch at their edges.</p>
<p>Write <code>getGPUPointLabelPlacementParameterValues({gridOrigin, cellSize, gap, refinementStep})</code>
to the <code>float32</code> parameter view of a <code>GPUParameterBuffer</code> before encoding. Input contents and
these parameters may change on replay. The gap applies on each axis where the box lies to one
side of its anchor. The square grid defaults to 64 cells per side and origin <code>[0, 0]</code>.
Each box's exact width and height must fit within one cell. Box minima outside the grid are indexed
in the closest edge cell. Coordinates and origins have magnitude at most 2^60, cell size is
in [2^-60, 2^60], and the gap is in [0, cellSize].</p>
<p>The contributor accepts up to 131,072 labels, 131,072 obstacles, 256 cells per side,
256 indexed boxes per cell, and 256 priority rounds, subject to device storage limits.
<code>maximumCellOccupancy</code> defaults to 128 and counts all indexed positions and obstacles before
conflict retirement. Exceeding the occupancy limit suppresses placement. Malformed unmasked
labels and labels with no eligible positions contribute to <code>invalidCount</code>. Invalid obstacle
geometry suppresses placement.</p>
<p>Each round considers each label's first available position. It commits that position if no
higher-priority candidate conflicts, then retires the label's alternatives and the conflicting
lower-priority candidates. Obstacles retire their conflicts before the first round. The round
budget (<code>maximumIterations</code>) defaults to 32 and accepts zero. At exhaustion, committed boxes stay
published and labels with remaining candidates are counted as unresolved. Exact completion certifies the
sequential greedy result. Every eligible position of an unplaced label intersects an
obstacle or a higher-priority placement.</p>
<p>Candidate edges round outwards when necessary, so collision checks use a box enclosing
the requested footprint. A candidate is omitted if its enclosing box exceeds the accepted
range or its arithmetic cannot be certified. Subnormal obstacle coordinates are unsupported.
Positive <code>refinementStep</code> values up to 0.25 add one force-directed adjustment after discrete
convergence. A spring toward the anchor and repulsion from nearby boxes propose a translation
bounded by a quarter cell per axis. The translation must be exact on both edges, preserve
clearance and retain the higher-priority conflicts that justified rejecting eligible positions.
An accepted translation keeps the box on the chosen compass side and preserves the full encoded
anchor gap along each specified axis.</p>
<p>Each status field uses a separate one-row <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Placed rows.</td>
</tr>
<tr>
<td><code>unplacedCount</code></td>
<td>All input rows without a box, including masked, invalid and pending rows.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Eligible labels still pending, or all unmasked rows when packed parameters are invalid.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Invalid unmasked labels and invalid obstacles, evaluated with usable parameters.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Encoded parameters and all obstacle boxes are usable.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>The grid exceeded its cell occupancy limit.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Priority rounds executed.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Controls and capacity were usable, and all eligible labels were resolved.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>Controls and capacity were usable, but eligible labels remain pending.</td>
</tr>
<tr>
<td><code>approximation</code> (optional)</td>
<td>A candidate needed outward rounding or could not be encoded safely.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>Discrete convergence with no invalid rows, capacity loss or candidate precision loss.</td>
</tr>
</tbody>
</table>
<p>{/* lens:GPUPointLabelPlacement */}</p>
<p>{/* parameters: GPUPointLabelPlacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointlabelplacement-parameters"><code>GPUPointLabelPlacement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPointLabelPlacement</code>.</p>
<ul>
<li>Packer: <code>getGPUPointLabelPlacementParameterValues({ gridOrigin = [0, 0], cellSize, gap = 0, refinementStep = 0 })</code>, writes <code>GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointLabelPlacementParameterValues({   gridOrigin = [0, 0],   cellSize,   gap = 0,   refinementStep = 0 })</code>:</p>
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
<td><code>gridOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Minimum corner of the grid. Rows outside the grid are indexed in its nearest edge cell.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell side, at least as large as both dimensions of every label and obstacle box.</td>
</tr>
<tr>
<td><code>gap</code> (optional)</td>
<td><code>number</code></td>
<td>Separation from the anchor on each non-centered axis. Defaults to zero.</td>
</tr>
<tr>
<td><code>refinementStep</code> (optional)</td>
<td><code>number</code></td>
<td>One optional force-directed displacement, in fractions of a cell side per axis. Defaults to zero. The largest step is one quarter of a cell side.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputemporallabelplacement"><code>GPUTemporalLabelPlacement</code></h3>
<p>Use <code>GPUTemporalLabelPlacement</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>
for a sequence of screen-space label layouts. Supply one packed <code>float32x2</code> anchor and
measured size per feature, and one <code>uint32</code> priority tier from 0 to 255. Use native,
unframed screen pixels with x to the right and y down. Update the projected anchors
and optional obstacle boxes as the camera moves. Optional <code>mask</code> and <code>visibilityFractions</code>
views use the same row order as the anchors. Visibility fractions in [0, 1] can come
from the caller's depth stage.</p>
<p>Add the contributor with <code>graph.add(new GPUTemporalLabelPlacement(props))</code>. Import the
same caller-owned <code>uint32x4</code> state across ordered frame submissions and keep the same
feature in each row. Zero all four words before the row's first use or when reassigning
its slot. The words store compass index plus one (zero means missing), admission,
opacity in units of 2⁻²⁴, and the visibility latch. Use distinct writable buffers for
state and each output view, including each one-row <code>uint32</code> status view.</p>
<p>Write <code>getGPUTemporalLabelPlacementParameterValues</code> to a float32 <code>GPUParameterBuffer</code>
with <code>GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH</code> words. Bind its view as
<code>parameters</code>. The first five words hold grid origin x and y, cell side, gap and a zero
refinement setting. The remaining words hold opacity increase, opacity decrease, show
threshold, hide threshold, maximum appearances and maximum disappearances. Opacity
steps round down to multiples of 2⁻²⁴. A hidden row becomes eligible at or above
<code>showThreshold</code>, and an eligible row stays eligible through <code>hideThreshold</code>. A zero
mask or malformed visibility fraction excludes the row and clears its latch on a
usable frame. Malformed tiers and malformed geometry on eligible rows contribute to
<code>invalidCount</code>.</p>
<p><code>GPUPointLabelPlacement</code> proposes a fresh layout with incumbency included in the
rank. The temporal pass first tries an incumbent's previous compass position at its
current anchor, then a position from the converged fresh layout, then the remaining
legal positions. If the fresh pass is unfinished, the temporal pass tries the full
configured candidate order after the historical preference. Higher tiers lead
proposals. Within a tier, incumbents lead newcomers and lower stable slot indices
break ties.</p>
<p>Both budgets count changes to the admission bit. Admissions favor higher tiers and
departures favor lower tiers, with ascending slot order for ties. The operator limits
the newcomer shortlist before checking the departure budget. When the shortlist
would exceed that budget or a replacement remains unsettled, a protected layout
places eligible incumbents ahead of newcomers. This can defer competing replacements
even when a subset fits the budgets. Independent newcomers can still use free
positions. A row with no legal placement before label competition can depart while
other choices remain pending.</p>
<p>Opacity steps toward one for admitted rows and zero for other rows. Fading or
displaced rows can draw their historical footprint if it clears obstacles and drawable
primary placements. Remaining fade overlaps resolve in ascending stable slot order.
Geometry, mask and visibility can suppress drawing while admission is retained.
Draw <code>output.boxes</code> with <code>output.opacity</code> only where <code>output.validity</code> is one.
Suppressed rows have <code>GPU_POINT_LABEL_NOT_PLACED</code> and four NaN box coordinates.
Drawable <code>output.chosenPositions</code> index <code>GPU_POINT_LABEL_POSITIONS</code>.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Drawable rows.</td>
</tr>
<tr>
<td><code>appearanceCount</code>, <code>disappearanceCount</code></td>
<td>Admissions and departures in this frame.</td>
</tr>
<tr>
<td><code>validity</code>, <code>invalidCount</code></td>
<td>Whether frame controls and obstacles are usable, and the count of invalid inputs.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>The placement grid exceeded its cell occupancy limit.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Rows with an unsettled temporal choice, deferred transition or pending fading footprint, counted once each.</td>
</tr>
<tr>
<td><code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code></td>
<td>Total executed rounds across the passes, whether placement converged and whether a pass hit the round limit with work pending.</td>
</tr>
<tr>
<td><code>approximation</code>, <code>complete</code></td>
<td>Precision loss and whether the frame's placement and admission decisions are certified. Opacity may still be changing in a complete frame.</td>
</tr>
</tbody>
</table>
<p>Unusable parameters or obstacles, or cell overflow, freeze history and emit no
drawable boxes. At a round limit, known placements remain usable and the unresolved
work is reported. Supply up to 16,384 labels and 16,384 obstacles subject to device
binding limits. Candidate positions are a unique ordered subset of one to eight compass
positions. Label and obstacle extents must fit one grid cell. <code>gridSize</code> and
<code>maximumCellOccupancy</code> each accept 1–256. <code>maximumIterations</code> accepts 0–64 per pass
and defaults to 32. Up to five passes may execute per frame.</p>
<p>{/* lens:GPUTemporalLabelPlacement */}</p>
<p>{/* parameters: GPUTemporalLabelPlacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputemporallabelplacement-parameters"><code>GPUTemporalLabelPlacement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTemporalLabelPlacement</code>.</p>
<ul>
<li>Packer: <code>getGPUTemporalLabelPlacementParameterValues({ gridOrigin = [0, 0], cellSize, gap = 0, opacityIncrease = 0.25, opacityDecrease = 0.25, showThreshold = 0.6, hideThreshold = 0.4, maximumAppearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT, maximumDisappearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT })</code>, writes <code>GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTemporalLabelPlacementParameterValues({   gridOrigin = [0, 0],   cellSize,   gap = 0,   opacityIncrease = 0.25,   opacityDecrease = 0.25,   showThreshold = 0.6,   hideThreshold = 0.4,   maximumAppearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,   maximumDisappearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT })</code>:</p>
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
<td><code>gridOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Minimum corner of the grid. Rows outside the grid are indexed in its nearest edge cell.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell side, at least as large as both dimensions of every label and obstacle box.</td>
</tr>
<tr>
<td><code>gap</code> (optional)</td>
<td><code>number</code></td>
<td>Separation from the anchor on each non-centered axis. Defaults to zero.</td>
</tr>
<tr>
<td><code>opacityIncrease</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum opacity increase per frame, in [0, 1]. Defaults to 0.25.</td>
</tr>
<tr>
<td><code>opacityDecrease</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum opacity decrease per frame, in [0, 1]. Defaults to 0.25.</td>
</tr>
<tr>
<td><code>showThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>A hidden row becomes eligible at or above this fraction. Defaults to 0.6.</td>
</tr>
<tr>
<td><code>hideThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>An eligible row becomes hidden below this fraction. Defaults to 0.4.</td>
</tr>
<tr>
<td><code>maximumAppearances</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum admissions in one frame. Defaults to the label count cap.</td>
</tr>
<tr>
<td><code>maximumDisappearances</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum departures in one frame. Defaults to the label count cap.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpufeaturedisplacement"><code>GPUFeatureDisplacement</code></h3>
<p>Separate conflicting point symbols in a native planar frame with <code>GPUFeatureDisplacement</code>
from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Pass packed <code>float32x2</code> point
centers and optionally declare their planar <code>spatialContext</code>. Supply caller-owned
<code>output.positions</code> (<code>float32x2</code>), <code>output.displacementMagnitude</code> (<code>float32</code>) and
<code>output.validity</code> (<code>uint32</code>), with exactly one row per input, in input order. Each
<code>output.status</code> view holds one <code>uint32</code> row. Use separate buffers for inputs and writable
destinations. Bound views require storage usage and must fit the device's aligned binding limit.</p>
<p>Write the five words from <code>getGPUFeatureDisplacementParameterValues</code> to a caller-owned
<code>GPUParameterBuffer</code> and import it into the graph as <code>parameters</code>. The word order is
<code>minimumSeparation</code>, <code>maximumDisplacement</code>, <code>anchorWeight</code>, <code>movementTolerance</code> and
<code>separationPaddingRatio</code>. The first two settings are required. Positive distances and
movement tolerance lie in [2^-20, 2^30] in position units. A zero displacement cap holds the
original positions and dispatches no Jacobi rounds. Dimensionless <code>anchorWeight</code> lies in
[2^-10, 2^10] and defaults to 1/16. <code>movementTolerance</code> defaults to 2^-16. The padding ratio
lies in [0, 1] and defaults to 1/16.</p>
<p>The grid bucket width is <code>2 * (minimumSeparation + 2 * maximumDisplacement)</code>. Eligible
coordinates are finite and lie at most 2^18 bucket widths from the origin on each axis.
Shift positions to a nearer planar origin if needed. Buckets wrap modulo <code>gridSide</code>, so
distant rows can share buckets and consume candidate capacity. The contributor accepts at most
1,048,576 input rows. <code>gridSide</code> accepts 3 to 512 and defaults to 64. <code>candidateCapacity</code>
accepts 1 to 256 other rows per nine-bucket neighborhood and defaults to 64. Its scratch
requires <code>4 * positions.length * (candidateCapacity + 1)</code> bytes in one storage binding.
<code>maximumIterations</code> accepts 0 to 256 and defaults to 64.</p>
<p>A pair initially conflicts when its distance is strictly below <code>minimumSeparation</code>. Each such
pair supplies a least-squares row along its original direction and targets
<code>minimumSeparation * (1 + separationPaddingRatio)</code>. Coincident centers use opposing x
directions in input-row order. The anchor weight penalizes movement. Damped Jacobi iterations
project each row's displacement onto its own cap disk. Distance comparisons near float32
rounding ties use exact integer arithmetic on the represented coordinates to check separation
and the cap. Rounding a proposal to fit the cap adjusts only components that moved. Movement
can shrink or vanish when the cap is finer than the position precision.</p>
<p>The final pass checks the published float32 coordinates. If any eligible pair would create a
new conflict or increase an existing shortfall, the contributor publishes the original layout
for every row. Linearization, regularization, caps and the fallback can leave conflicts
unresolved. The result is deterministic for a fixed GPU and inputs.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>candidateOverflow</code></td>
<td>One when a coarse neighborhood exceeds capacity. The solver stays idle and publishes the original layout.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Distinct eligible pairs still strictly below <code>minimumSeparation</code>. A lower bound on overflow.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Excluded input rows, which retain their input positions with NaN displacement magnitude and <code>output.validity = 0</code>. Invalid parameter contents exclude every row.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Jacobi rounds executed. Zero for conflict-free eligible inputs, a zero cap and disabled solves. The GPU stops launching row sweeps after a sweep reproduces every displacement.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One for eligible inputs with no conflicts or a zero cap, or when the accepted solve's last step moved every feature by at most <code>movementTolerance</code>. Unresolved conflicts can remain.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a solve exhausts its budget without numerical convergence, including a zero-budget solve with conflicts. Overflow and invalid settings clear this flag. A rejected proposal at an early fixed point clears both stopping flags.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for the linearized method.</td>
</tr>
</tbody>
</table>
<p>Add the contributor with <code>graph.add(contributor)</code>. Rewrite the position or parameter
buffer between submissions of the compiled graph. Rebuild to change the shape, views,
spatial context, grid side, candidate capacity or iteration budget.</p>
<p>{/* lens:GPUFeatureDisplacement */}</p>
<p>{/* parameters: GPUFeatureDisplacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpufeaturedisplacement-parameters"><code>GPUFeatureDisplacement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFeatureDisplacement</code>.</p>
<ul>
<li>Packer: <code>getGPUFeatureDisplacementParameterValues(parameters)</code>, writes <code>GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFeatureDisplacementParameterValues</code>:</p>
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
<td><code>minimumSeparation</code></td>
<td><code>number</code></td>
<td>Strict Euclidean conflict threshold, in position units.</td>
</tr>
<tr>
<td><code>maximumDisplacement</code></td>
<td><code>number</code></td>
<td>Maximum Euclidean movement from each original position, in position units.</td>
</tr>
<tr>
<td><code>anchorWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Relative penalty for original-position movement. Default 1/16.</td>
</tr>
<tr>
<td><code>movementTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum last-iteration movement used to report numerical convergence. Default 2^-16.</td>
</tr>
<tr>
<td><code>separationPaddingRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Extra separation targeted for initially conflicting pairs, as a fraction of minimumSeparation. Default 1/16.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupredictionreconciliation"><code>GPUPredictionReconciliation</code></h3>
<p>Compares predicted and reference polygon footprints using mutual-best correspondence and publishes
feature, global and zonal reconciliation scores. Use the class and both parameter packers from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>Pack both Polygon or MultiPolygon inputs in one native planar frame. Each offset view needs its
terminal entry, and the rings must be simple, with holes inside their shells and disjoint
multipolygon interiors within each feature. Upload both geometries and allocate the output views
on the command graph. Use <code>getGPUPredictionReconciliationParameterValues</code> to fill the caller-owned
float32 parameter buffer and add the contributor with <code>graph.add(new GPUPredictionReconciliation(props))</code>.
Replay can change the contents of the views. Rebuild when a view shape, capacity, zone mode or
raster dimension or pixel convention changes.</p>
<p>For a fixed polygon count, declare the <code>GPURasterMaskPolygons</code> producer first and pass a numeric
count to <code>addGPUPredictionReconciliationPolygonInput</code>. The adapter creates identity feature
offsets, trims the polygon offsets to the live prefix and returns <code>predictionCount: undefined</code>
when spread into reused props. Both adapter forms preserve positions and ring offsets, including
holes, and forward producer status.</p>
<p>For a variable count on the same graph, pass the producer’s <code>status.count</code> view. Import
<code>GPURasterMaskPolygons</code> from <code>@luma-contributors/analysis/raster-analysis</code> and the adapter from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterMaskPolygons,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterMaskPolygonsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPredictionReconciliation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  addGPUPredictionReconciliationPolygonInput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPredictionReconciliationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonizerProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMaskPolygonsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reconciliationProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  GPUPredictionReconciliationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'prediction'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'predictionCount'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'predictionStatus'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMaskPolygons</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(polygonizerProps));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> polygonizerProps.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictionInput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addGPUPredictionReconciliationPolygonInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'prediction-polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygons.status.count,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygons</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPredictionReconciliation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">reconciliationProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">predictionInput}));</span></span></code></pre>
<p>Size each <code>output.prediction</code> view to <code>polygons.polygonOffsets.length - 1</code> in this form.
For another packed prediction producer, supply <code>predictionCount</code> as a single packed <code>uint32</code>
row on the graph and set <code>prediction.featureOffsets.length</code> to one more than the prediction
capacity. Every submission reads the count and the live terminal feature offset on the GPU.
The inactive suffix contributes no correspondence or zone events. Its output rows have validity
zero, <code>0xffffffff</code> for match, change and zone words, and quiet NaN (<code>0x7fc00000</code>) for metrics and
distances. A count above capacity sets <code>status.inputIncomplete</code> and withholds feature and summary
results. A valid zero count allows eligible reference omissions, skips overlap component rounds
and publishes an <code>iterationCount</code> of zero. With competing overlap edges and a finite round
budget, scheduling can affect component iteration and stopping diagnostics. Mutual-best
correspondence and reconciliation scores are computed independently of those diagnostics.</p>
<p>Dispatch and scratch sizes follow the declared capacities. The live path adds a masked feature
offset view of <code>predictionCapacity + 1</code> words and one control word.</p>
<p>The conflation settings control candidate search and match acceptance. The highest mutual
scores match, with ties preferring the lower opposite row. Unmatched reference rows are missing
and unmatched prediction rows are extra, including unmatched fragments and duplicates. Matched
rows are flagged when centroid displacement or centroid-aligned discrete boundary Hausdorff
distance strictly exceeds its respective threshold. Both flags can apply to one match.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Row layout</th>
</tr>
</thead>
<tbody>
<tr>
<td>Feature <code>matchRows</code>, <code>changeFlags</code>, <code>zoneRows</code>, <code>validity</code></td>
<td>Four separate <code>uint32</code> views. Flags are missing (1), extra (2), shifted (4) and reshaped (8). The key <code>0xffffffff</code> marks absent rows and withheld flags.</td>
</tr>
<tr>
<td>Feature <code>metrics</code></td>
<td><code>float32x3</code> with completeness, correctness and quality.</td>
</tr>
<tr>
<td>Feature <code>distances</code></td>
<td><code>float32x2</code> with centroid displacement and aligned boundary distance in the input distance unit.</td>
</tr>
<tr>
<td>Summary <code>counts</code>, <code>changeCounts</code></td>
<td><code>uint32x3</code> with matched, missing and extra, and <code>uint32x2</code> with shifted and reshaped.</td>
</tr>
<tr>
<td>Summary <code>metrics</code>, <code>validity</code></td>
<td><code>float32x3</code> with completeness, correctness and quality, and a separate <code>uint32</code> flag.</td>
</tr>
<tr>
<td>Each named status</td>
<td>One <code>uint32</code> row in its own view.</td>
</tr>
</tbody>
</table>
<p>Feature completeness divides intersection area by reference area. Correctness divides it by
predicted area, and quality divides it by union area. An unmatched feature has zero quality
and zero coverage on the present side, with NaN for the absent-side coverage and both distances.
If the smaller-to-larger area ratio is below the normal float32 range, smaller-footprint coverage
is NaN. This increments <code>status.unresolvedCount</code> once per affected match and clears
<code>status.complete</code>. Per-feature validity and object counts remain available in that case.</p>
<p>Summary metrics use object counts. With TP matches, FN omissions and FP commissions, completeness
is TP/(TP+FN), correctness is TP/(TP+FP), and quality is TP/(TP+FN+FP). Empty denominators give NaN.
A shifted or reshaped match still contributes one TP. The global summary includes unassigned rows.
The footprint and object-count ratios adapt the corresponding road extraction measures.
<a href="https://www.unibw.de/visual-computing/publikationen-vortraege/publikationen-1/pdf-dateien-publikationen/isprs-1997-xxxii-part3-4w2.pdf">Heipke, Mayer, Wiedemann and Jamet (1997)</a></p>
<p>With polygon zones, supply live-sized, packed planar polygons and a zone candidate capacity.
Every offset level starts at zero and ends at the live length of the next level. The lowest
containing row wins and closed boundaries count as contained. Containment translates the zone
vertices and both centroid words relative to the first zone vertex. If the local float32
operands cannot represent this translation exactly, or the local coordinates exceed the supported
range, zoning is withheld. Spatially local zone tiles can preserve the required precision.</p>
<p>With raster zones, supply a single packed, uncalibrated <code>uint32</code> buffer band with dense labels.
Set <code>zones.grid</code> to the dimensions and pixel interpretation and pack its authoritative forward
affine with <code>getGPUPredictionReconciliationRasterParameterValues</code> into the separate 18-word buffer.
Area pixels use containing cells. Point pixels use nearest centers. Exact edge or midpoint ties
go to the increasing-index cell. Sheared and southward rasters follow the affine. If the arithmetic
bounds straddle an edge or cannot certify the determinant sign, zoning is withheld. Outside-grid
centroids, invalid cells, no-data labels and labels outside <code>zoneCount</code> go unassigned. A match
uses its reference centroid for both rows. Unmatched features use their own centroids. Empty
zones produce zero counts, NaN ratios and validity one.</p>
<p>Each upstream status view is optional. Supplied <code>complete</code> and <code>converged</code> must be one, and
supplied <code>overflow</code>, <code>candidateOverflow</code>, <code>invalidCount</code>, <code>unresolvedCount</code> and
<code>iterationLimitReached</code> must be zero. Upstream loss, candidate loss, invalid inputs or
parameters, and unresolved pair scores withhold the correspondence and summaries as applicable.
Zoning-only failure withholds the zone table and preserves the global summary. Withheld
summaries have zero counts, NaN ratios and validity zero. The component labelling iteration
budget can be exhausted after the mutual-best pairs have been determined. Its iteration
diagnostics describe that separate work. Deliberate approximation in correspondence sets
<code>status.approximation</code>.</p>
<p>The caps are 16,384 features per input, 3 to 64 stored vertices per feature, 1 to 262,144
correspondence candidates and 0 to 256 overlap labelling rounds. Zoning supports up to 16,384
zones, with up to 16,777,216 raster cells or 1 to 262,144 polygon candidate slots. The
device's storage, workgroup and dispatch limits can further constrain these sizes.</p>
<p>{/* lens:GPUPredictionReconciliation */}</p>
<p>{/* parameters: GPUPredictionReconciliation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupredictionreconciliation-parameters"><code>GPUPredictionReconciliation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPredictionReconciliation</code>.</p>
<ul>
<li>Packer: <code>getGPUPredictionReconciliationParameterValues(parameters?)</code>, writes <code>GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
<li>Packer: <code>getGPUPredictionReconciliationRasterParameterValues(grid)</code>, writes <code>GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH</code> (18) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPredictionReconciliationParameterValues</code>:</p>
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
<td><code>conflation</code> (optional)</td>
<td><code>GPUFeatureConflationParameters</code></td>
<td>-</td>
</tr>
<tr>
<td><code>maximumUnshiftedDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Exclusive centroid displacement threshold, in native units. Default 0.05.</td>
</tr>
<tr>
<td><code>maximumUnreshapedDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Exclusive aligned boundary deviation threshold, in native units. Default 0.1.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPredictionReconciliationRasterParameterValues</code>:</p>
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
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuobjectagreement"><code>GPUObjectAgreement</code></h3>
<p>Use <code>GPUObjectAgreement</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> to score
one class from certified one-to-one matches. Add <code>GPUPredictionReconciliation</code> and the scorer
to the same graph. Pass the producer's <code>output</code> as <code>reconciliation</code>. The scorer borrows
<code>prediction.matchRows</code>, <code>prediction.metrics</code>, <code>prediction.validity</code>, <code>summary.counts</code> and
<code>status.complete</code>. It scores the live prediction rows using their validity words and reads
IoU from the third word of each prediction metric row. The global summary holds the counts
of matched, missing and extra objects before scoring.</p>
<p>Upload <code>getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold})</code> to
<code>parameters</code>, a packed one-row float32 view. A pair qualifies when its stored IoU is strictly
greater than the threshold in [0, 1]. Use 0.5 for the standard strictly-greater-than-half
criterion. Standard panoptic quality requires the supplied same-class matches to retain
all eligible pairs. Reconciliation uses its own mutual-best score and candidate settings.
Each supplied pair rejected at the scoring threshold adds one false positive and one false
negative. PQ divides the sum of accepted IoUs by <code>TP + (FP + FN) / 2</code>.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Packed layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>counts</code></td>
<td>One uint32x3 row in (TP, FP, FN) order</td>
</tr>
<tr>
<td><code>metrics</code></td>
<td>One float32x2 row in (summed accepted IoU, PQ) order</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One uint32 row, with 1 for a certified score and 0 for withheld results</td>
</tr>
</tbody>
</table>
<p>The scorer allows up to 16,384 objects per side, emits up to eleven command nodes and
uses float32 for the IoU reduction. Capacity and packed view layouts are fixed at
construction. The contents of the views, including the threshold, can change on replay.
At zero prediction capacity, the empty prediction views must belong to the graph and
can start at the end of their buffers. The publisher reads the summary and threshold
without binding the empty views. Supply caller-owned output buffers separate from the inputs
and keep the aligned output binding ranges disjoint.</p>
<p>A certified empty class has zero counts, zero summed IoU and NaN PQ. When either side
contains objects and no pair qualifies, PQ is zero. An upstream certificate other than
1, an invalid threshold, out-of-range summary counts or a mismatch between the summary's
match count and the number of readable matches with finite IoU in [0, 1] clears
<code>complete</code>, zeroes the counts and writes NaN to both metric words.</p>
<p>{/* lens:GPUObjectAgreement */}</p>
<p>{/* parameters: GPUObjectAgreement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuobjectagreement-parameters"><code>GPUObjectAgreement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUObjectAgreement</code>.</p>
<ul>
<li>Packer: <code>getGPUObjectAgreementParameterValues({ intersectionOverUnionThreshold })</code>, writes <code>GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUObjectAgreementParameterValues({   intersectionOverUnionThreshold })</code>:</p>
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
<td><code>intersectionOverUnionThreshold</code></td>
<td><code>number</code></td>
<td>A supplied match qualifies when its stored IoU is strictly greater than this threshold.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpubinaryextentagreement"><code>GPUBinaryExtentAgreement</code></h3>
<p>Use <code>GPUBinaryExtentAgreement</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>
to compute critical success index (CSI) and frequency bias for one event class.
Pass <code>GPUClassificationAgreement</code>'s two-class output as <code>agreement</code>. The scorer reads a
packed <code>confusionMatrix</code> of four float32 cells and the one-row uint32 <code>status.complete</code>.
Use <code>getGPUBinaryExtentAgreementParameterValues({positiveClassIndex})</code> to write the
event class's zero-based index in the producer's <code>classOrder</code> to <code>uint32Parameters</code>, one
packed uint32 row. Update the word to switch the event class on replay.</p>
<p>The matrix has reference rows and prediction columns. The event diagonal is a hit,
the off-diagonal in its row is a miss, and the off-diagonal in its column is a false
alarm. CSI is <code>hits / (hits + misses + false alarms)</code>. Frequency bias is
<code>(hits + false alarms) / (hits + misses)</code>.</p>
<p>Supply a caller-owned float32x2 <code>output.metrics</code> row in (CSI, frequency bias) order and
a uint32 <code>output.status.complete</code> row. All four cells must be finite and in
[0, 2⁵⁶], including both endpoints. This covers the classification producer's supported
weighted sample mass and keeps the float32 sums finite. A certified table with zero
union has NaN CSI. Zero observed event mass or a bias outside the float32 range yields
NaN bias. An upstream certificate other than 1, an index above 1 or an invalid cell
clears the output certificate and writes two NaNs.</p>
<p>Layouts are fixed at construction. The class index, cells and upstream certificate
are per-frame views. The scorer uses one work item and no scratch. Supply output
buffers separate from the inputs and keep the aligned output binding ranges disjoint.</p>
<p>{/* lens:GPUBinaryExtentAgreement */}</p>
<p>{/* parameters: GPUBinaryExtentAgreement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpubinaryextentagreement-parameters"><code>GPUBinaryExtentAgreement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUBinaryExtentAgreement</code>.</p>
<ul>
<li>Packer: <code>getGPUBinaryExtentAgreementParameterValues({ positiveClassIndex })</code>, writes <code>GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUBinaryExtentAgreementParameterValues({   positiveClassIndex })</code>:</p>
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
<td><code>positiveClassIndex</code></td>
<td><code>number</code></td>
<td>The index (0 or 1) of the event class in agreement's classOrder.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumapgeneralization"><code>GPUMapGeneralization</code></h3>
<p>Generalize small groups of planar building footprints at a target map scale with
<code>GPUMapGeneralization</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Add it with
<code>graph.add(new GPUMapGeneralization(props))</code>. Supply packed <code>float32x2</code> <code>positions</code> and
<code>uint32</code> <code>ringOffsets</code> with a contiguous run per feature. Offsets start at zero and end at
<code>positions.length</code>. The input has 1–32 strictly convex single rings with 3–16 distinct
vertices per ring and optional duplicate closure. Use a native planar Euclidean metric. For
collapse the frame must use linear units, and local Lambert azimuthal equal-area and azimuthal
equidistant frames are both supported. Absolute coordinates are bounded by 2^24, input area
must be at least 2^-81 squared native units, and nonzero measured determinants must be normal
float32 values.</p>
<ul>
<li><strong>Typification</strong> selects original footprints in a square grid sized from the requested count.
It orders footprints within each cell by centroid distance to the cell center and interleaves
the cells. A greedy clearance test can leave places unfilled even when a different selection
would meet the requested count. The requested count is clamped to the input count.</li>
<li><strong>Aggregation</strong> links occupied footprints within <code>aggregationDistance</code>, including contact,
overlap and containment. Each connected group proposes one convex hull, represented by its
lowest source row. The emitted hull must enclose its members in the original float32
coordinates. A proposed hull that contacts or comes within <code>minimumSeparation</code> of an outside
original or another proposal is vetoed. A vetoed group retains its original polygons.</li>
<li><strong>Collapse</strong> proposes an area centroid below <code>minimumArea</code>. For the remaining polygons it
proposes a straight-skeleton segment when the minimum width between parallel supports is
below <code>minimumWidth</code>. It prefers the terminal ridge, then the longest individual arc. Ties
use the canonical endpoints in lexicographic order. Replacements must stay inside the source
and clear every outside original. Existing source contacts and overlaps are protected.
A veto or an unusable skeleton retains the source polygon.</li>
</ul>
<p>Write the five words from <code>getGPUMapGeneralizationParameterValues</code> into a caller-owned
<code>GPUParameterBuffer</code>. Use matching linear units on the map and in the input plane. The packer
multiplies map lengths by <code>targetScale</code> and map area by its square, then rounds each threshold
once to float32. Native distances are bounded by 2^30 and native area by 2^50. Clearance is
inclusive, so equality vetoes the candidate, and zero clearance still vetoes contact. Mode,
spatial context, view identities and sizes are fixed at construction. Rewrite coordinates,
offsets or parameters between submissions of the compiled graph.</p>
<p>For N input features and V supplied vertices, provide V rows for <code>output.positions</code>, N + 1
for <code>geometryOffsets</code>, and N each for <code>geometryTypes</code>, <code>sourceFeatureRows</code> and
<code>representativeRows</code>. The compact output is in ascending representative source-row order and
has <code>status.count</code> features. The offset at that count ends the written vertex prefix. Geometry
types are 1 for a point, 2 for a two-vertex line and 3 for an implicitly closed polygon.
<code>representativeRows</code> maps each input to its compact output row or <code>0xffffffff</code> when excluded.
Members of an accepted aggregation share a compact output row.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>requiredCount</code></td>
<td>Published features.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Zero because construction requires sufficient output capacity.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Rejected input features.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Rejected aggregation groups or collapse edits, or unfilled typification places.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for the bounded generalization algorithm.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One for usable input and settings with zero unresolved work.</td>
</tr>
</tbody>
</table>
<p>Every status view is one <code>uint32</code> word. Malformed offsets publish an empty result. Invalid
rings or packed settings suppress edits and retain usable inputs. If aggregation's connectivity
solver exhausts its fixed N + 1 rounds, the contributor retains the originals and counts the
connectivity stage as one unresolved item. <code>complete</code> covers the selected pass and its
algorithm's checks.</p>
<p>{/* lens:GPUMapGeneralization */}</p>
<p>{/* parameters: GPUMapGeneralization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumapgeneralization-parameters"><code>GPUMapGeneralization</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMapGeneralization</code>.</p>
<ul>
<li>Packer: <code>getGPUMapGeneralizationParameterValues({ targetScale, minimumArea = 0, minimumSeparation = 0, minimumWidth = 0, aggregationDistance = 0, targetFeatureCount = 1 })</code>, writes <code>GPU_MAP_GENERALIZATION_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMapGeneralizationParameterValues({   targetScale,   minimumArea = 0,   minimumSeparation = 0,   minimumWidth = 0,   aggregationDistance = 0,   targetFeatureCount = 1 })</code>:</p>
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
<td><code>targetScale</code></td>
<td><code>number</code></td>
<td>Denominator of the representative fraction, e.g. 10000 for 1:10000.</td>
</tr>
<tr>
<td><code>minimumArea</code> (optional)</td>
<td><code>number</code></td>
<td>Map area below which collapse proposes a point. Defaults to zero.</td>
</tr>
<tr>
<td><code>minimumSeparation</code> (optional)</td>
<td><code>number</code></td>
<td>Map distance through which a neighbouring footprint vetoes a replacement or selection.</td>
</tr>
<tr>
<td><code>minimumWidth</code> (optional)</td>
<td><code>number</code></td>
<td>Map width below which collapse proposes a straight-skeleton segment. Defaults to zero.</td>
</tr>
<tr>
<td><code>aggregationDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Map distance through which polygon footprints are connected for aggregation. Defaults to zero.</td>
</tr>
<tr>
<td><code>targetFeatureCount</code> (optional)</td>
<td><code>number</code></td>
<td>Desired number of retained polygons in typification, clamped to the input count. Default 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumapbufferclosing"><code>GPUMapBufferClosing</code></h3>
<p>Import <code>GPUMapBufferClosing</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add it with
<code>graph.add(new GPUMapBufferClosing(props))</code>. The operation expands planar footprints by a round
radius, dissolves the expanded footprints, and contracts the union by the same radius. Use it
to close gaps and round concave notches. It is a separate contributor from
<a href="#gpumapgeneralization"><code>GPUMapGeneralization</code></a>.</p>
<p>Supply valid, finite, simple planar rings in packed <code>float32x2</code> <code>positions</code>. Each polygon starts
with its shell, followed by its holes. A feature can group several polygons. The packed <code>uint32</code>
offsets start at zero, and the <code>featureOffsets</code> and <code>polygonOffsets</code> terminals must cover the
allocated polygon and ring tables, respectively. Source capacity is 32 features, 64 polygon
rows, 64 ring rows and 1024 vertices.</p>
<p>Pack one <code>float32</code> radius with <code>getGPUMapBufferClosingParameterValues({radius})</code>. The radius must
be in <code>[2^-20, 2^24]</code> native linear units. Geometry and parameter contents can change between
submissions. Both stages use round joins with <code>quadSegments</code> in <code>[1, 8]</code>, defaulting to 8. Each
overlay chooses a snap step at least as large as <code>vertexTolerance</code>, which must be in
<code>[2^-126, 2^127]</code>. Local planar coordinates preserve finer detail. Arc segmentation and snap
rounding can leave narrow holes or gaps near the resolution of the computation.</p>
<p>The expansion and contraction each support up to 64 rings and 1024 vertices, with separate limits
of 16384 intersections and 16384 noded segments per stage. The noded-segment budget also bounds
the corresponding overlay boundary. Set the expansion’s ring and vertex capacities in
<code>capacity.expansion</code>. The contraction derives its ring and vertex capacities from <code>output.geometry</code>.
Before winding assembly, both buffers check shrinking convex rings for a feasible inward offset.
Triangles use an inradius check. For other convex rings the operation clips shifted edge lines
against the inward half-planes, with a small extent-relative tolerance near tangency. This
check is bounded to 1024 vertices per ring. Other rings use the envelope and winding repair.</p>
<p>Allocate each output view in a separate buffer, disjoint from the inputs. The output geometry
contains one polygon per feature, with its shell and any holes. All three geometry offset views
must have the same length, one greater than the final ring capacity. Status fields are one-row
<code>uint32</code> views.</p>
<table>
<thead>
<tr>
<th>Geometry status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Written features, which can be provisional after capacity loss.</td>
</tr>
<tr>
<td><code>ringCount</code>, <code>requiredRingCount</code></td>
<td>Retained rings and the final assembly’s ring requirement. Upstream loss can make the requirement a lower bound.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Final ring or vertex capacity dropped rings.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Expansion, contraction noding, boundary or other topology loss.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>One when the resident radius is invalid, otherwise zero.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>Always one.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the geometry is complete at the computation’s precision.</td>
</tr>
</tbody>
</table>
<p><code>output.membership.leftRows</code> and <code>rightRows</code> are equal-length <code>uint32</code> views. Their capacity can
range from 1 to the final ring capacity times the input feature count, at most 2048 pairs. The
live prefix is sorted by closed feature row then original feature row. A pair requires
positive-area intersection with the original footprint. This includes wholly contained sources
and distinguishes parts that separate during contraction. Edge and point contacts add no pair.
Snap rounding can change near-boundary membership.</p>
<p>Membership has its own <code>count</code>, <code>requiredCount</code> and <code>overflow</code>. Candidate loss, including
incomplete geometry, is reported in <code>candidateOverflow</code>. Geometry loss withholds all pairs.
<code>unresolvedCount</code> includes uncertified predicates and, when pair storage and candidates are
complete, polygons with no input overlap. Closing can create a detached polygon in a gap.
Its lineage is unresolved even when the geometry is complete. <code>membership.status.complete</code>
certifies exhaustive overlap membership with at least one source row for every result polygon.</p>
<p>{/* lens:GPUMapBufferClosing */}</p>
<p>{/* parameters: GPUMapBufferClosing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumapbufferclosing-parameters"><code>GPUMapBufferClosing</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMapBufferClosing</code>.</p>
<ul>
<li>Packer: <code>getGPUMapBufferClosingParameterValues({ radius })</code>, writes <code>GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMapBufferClosingParameterValues({   radius })</code>:</p>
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
<td><code>radius</code></td>
<td><code>number</code></td>
<td>Positive dilation and erosion radius in native planar position units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpushapedescriptors"><code>GPUShapeDescriptors</code></h3>
<p>Moment routing selects 256-edge tiles from 4,096 rows when scratch fits; the explicit serial route
remains. Moment tile count is uint32 bounded, and reduction scratch must fit the device.</p>
<p>Computes compactness, elongation, orientation, convexity and sliver flags for each polygon from its rings.</p>
<p><a href="/luma-contributors/fn/shape-descriptors">View Shape descriptors (result)</a></p>
<p>Shape indices per polygon (momepy compactness, QGIS shape metrics, esda <code>shape</code>). Props: the four-level
polygon layout (<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>; ring role by position),
<code>parameters</code> (<code>getGPUShapeDescriptorsParameterValues({sliverThreshold})</code>) and an <code>output</code> with any of <code>areas</code>,
<code>perimeters</code>, <code>polsbyPopper</code>, <code>schwartzberg</code>, <code>elongation</code>, <code>orientation</code>, <code>convexity</code>, <code>clockwise</code> and
<code>sliver</code>. It builds on <code>GPUGeometryMeasures</code> (area, perimeter, centroid) plus central second moments.
Both shape operation backends capture supported output columns by name at construction,
including prototype getters; inherited columns are declared and written like own properties.
<code>elongation = 1 - sqrt(lambda2 / lambda1)</code>. <code>orientation</code> is the major axis in radians in <code>(-pi/2, pi/2]</code>, and exactly 0 when the second moments are
isotropic (an axis-aligned square or a circle).
<code>convexity = area / hull area</code> uses a private gift-wrapping hull (<code>O(n * h)</code> per feature) for small features and <code>GPUGroupConvexHull</code> (<code>O(n log n)</code>, balanced) for large ones: <code>convexityMethod: 'auto'</code> chooses the monotone chain when features average at least 256 vertices, or when the optional <code>maximumVerticesPerFeature</code> prop declares a largest feature of at least <code>GPU_SHAPE_DESCRIPTORS_MONOTONE_CHAIN_LARGEST_VERTICES</code> (1024) vertices, so one huge feature among many small ones is not walked by a single invocation. The moments node still integrates one feature per invocation; a segmented-sum version (per-edge terms reduced with <code>sorted-segment-sums</code>) would balance it. Outputs have one row per feature and no <code>status.count</code>. <code>clockwise</code> is
read from the first ring (y up), and <code>sliver</code> is set when Polsby-Popper is below the per-frame threshold.
Coordinates are planar and degenerate features give NaN. A longitude/latitude <code>spatialContext</code> throws at
construction. Project first with <code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>.
If <code>frame.unit</code> or a recognized <code>frame.crs</code> identifies an angular unit in a planar context, the
constructor rejects <code>areas</code>, <code>perimeters</code>, <code>polsbyPopper</code>, <code>schwartzberg</code>, <code>sliver</code> and <code>convexity</code>.
Project the positions to a planar linear frame for those outputs. For <code>orientation</code> alone, use
<code>coordinateSpace: 'planar'</code> and <code>metric: 'none'</code> with the angular frame and omit <code>units</code>. For example,
a planar <code>EPSG:4326</code> frame works in that context. Changing its metric to <code>'native'</code> throws at
construction. The resolved context, including its <code>frame</code> identity,
reaches the internal <code>GPUGeometryMeasures</code>. The gift-wrapping hull picks each next vertex with the
exact orientation predicate (<code>orientSign</code>) on the original positions.</p>
<p>Both hull methods use the contiguous vertex interval from the first ring offset to the final ring
offset. A final offset at or below the first gives an empty hull interval and NaN convexity. Area,
perimeter and moments are computed from the individual rings, so an earlier ring can still
contribute. If resident feature windows go out of order, the GPU uses per-feature gift wrapping
so that each window can use all its vertices, including rows shared with another window.
<code>CPUShapeDescriptorsOperation</code> defaults to these resident offset semantics and
accepts <code>storage: 'compact'</code> to check the full hierarchy.
<code>computeShapeDescriptorsOnCPU</code> checks the compact hierarchy by default and accepts
<code>storage: 'resident-capacity'</code> for resident snapshots.</p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUShapeDescriptors */}</p>
<p><a href="/luma-contributors/fn/shape-descriptors">View Shape descriptors (datum)</a></p>
<p><a href="/luma-contributors/fn/shape-descriptors">View Shape descriptors (formula)</a></p>
<p><a href="/luma-contributors/fn/shape-descriptors">View Shape descriptors (kernel)</a></p>
<p><a href="/luma-contributors/fn/shape-descriptors">View Shape descriptors (graph)</a></p>
<p>{/* parameters: GPUShapeDescriptors generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpushapedescriptors-parameters"><code>GPUShapeDescriptors</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUShapeDescriptors</code>.</p>
<ul>
<li>Packer: <code>getGPUShapeDescriptorsParameterValues(settings?)</code>, writes <code>GPU_SHAPE_DESCRIPTORS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUShapeDescriptorsParameterValues</code>:</p>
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
<td><code>sliverThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Polsby-Popper compactness below which a polygon is flagged as a sliver. Default <code>GPU_SHAPE_DESCRIPTORS_DEFAULT_SLIVER_THRESHOLD</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulinedensity"><code>GPULineDensity</code></h3>
<p><code>output.status.requiredCount</code> counts reserved traversal records, including zero-length records
at an interior grid corner. For <code>(.5,.5)</code> to <code>(1.5,1.5)</code> on a unit <code>2 × 2</code> grid, two positive
cell spans require three records because the traversal advances both axes at the corner.
A <code>recordCapacity</code> of two therefore sets <code>overflow=1</code>; capacity three fits. Use the reserved
count, rather than the number of positive cell contributions, when sizing this buffer.</p>
<p><code>GPU_LINE_DENSITY_PARAMETER_SCHEMA</code> exposes typed <code>GPUSpatialParameterSchema&#x3C;'float32'></code>
metadata, including <code>wordLength</code> and <code>fields</code>, through the public spatial-analysis entry point.
Its type is preserved for native NodeNext TypeScript consumers as well as workspace imports.</p>
<p>Sums street length per grid cell and divides by cell area, producing a line-density raster.</p>
<p><a href="/luma-contributors/fn/line-density">View Line density (result)</a></p>
<p>Line length per grid cell and its density (length in the cell over cell area; not the QGIS or ArcGIS "Line density" tool, see Semantics). Props: <code>positions</code>, <code>lineOffsets</code>,
<code>columns</code>, <code>rows</code>, optional <code>spatialContext</code> (native planar by default, or longitude-latitude with the great-circle metric),
<code>recordCapacity</code>, <code>parameters</code>
(<code>getGPULineDensityParameterValues({minX, minY, cellWidth, cellHeight})</code>) and
<code>output: {lengths, densities?, status: {overflow, requiredCount?}}</code>. Segments are clipped to the grid and walked cell
by cell, and the lengths are summed per cell by a stable sort and a fixed-order reduction, so results are
bitwise reproducible. Spherical mode measures each clipped piece in the context's length unit using
the mean radius (<code>radius</code>); cell areas use <code>getGPUAuthalicSphereRadius</code> (the new <code>areaRadius</code> field),
in that unit squared. Lengths default to meters and cell areas to square meters; <code>units: 'kilometers'</code>
gives kilometers and square kilometers. A longitude/latitude segment is cut by the grid along the
straight line between its vertices in degrees and each piece is measured as a great circle, so the
total of a long segment depends on the grid (the segment (0, 60) to (90, 60) is 4,605 km as one piece and
about 5,004 km when cut by 1 degree cells): densify long segments first. Exceeding <code>recordCapacity</code> sets <code>status.overflow</code> and under-counts the
last segments. The intended physical boundary policy assigns an interior horizontal boundary
to the physical northern cell and an interior vertical boundary to the physical eastern cell.
Output row and column order only permutes the classified cells; see the float32 classification
limitation below. Closed rings are not special (pass ring edges as lines). Length per polygon is
<a href="#gpulinelengthperpolygon"><code>GPULineLengthPerPolygon</code></a>.</p>
<p>For axis-aligned raster metadata, pair <code>getGPULineDensityParameterValues(grid)</code> with
<code>getGPULineDensityRasterOutputMapping(grid)</code> and matching dimensions:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPULineDensityParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPULineDensityRasterOutputMapping</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  affine: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pixelInterpretation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rasterSettings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  columns: grid.width,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rows: grid.height,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPULineDensityRasterOutputMapping</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Spread into GPULineDensity props; upload these packed parameters separately.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPULineDensityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(grid);</span></span></code></pre>
<p>Both parameter overloads and the raster mapping helper reject a minimum whose float32 encoding
moves it by at least one original or encoded cell size; subtract a common local origin from
positions and grid placement. The mapping helper also rejects an independently encoded zero
step even if the two corners round to different float32 values.</p>
<p>The packer retains <code>[minimumX, minimumY, positiveCellWidth, positiveCellHeight]</code>; the mapping
helper supplies <code>outputRowOrder: 'north-first' | 'south-first'</code> and
<code>outputColumnOrder: 'east-first' | 'west-first'</code> to match raster storage. Legacy settings default
to south-first rows and west-first columns. For a <code>1 × 2</code> north-up area grid with affine
<code>[1,0,0,0,-1,2]</code>, the packed values are <code>[0,0,1,1]</code> and mapping is north-first/west-first.
Interior segment <code>(.25,1.5) → (.75,1.5)</code> and boundary segment <code>(.25,1) → (.75,1)</code> each contribute
length <code>.5</code> to the physical northern cell: both give <code>[.5,0]</code> north-first; the boundary gives
<code>[0,.5]</code> south-first. Likewise, on a unit <code>2 × 1</code> grid, boundary segment
<code>(1,.25) → (1,.75)</code> belongs to the physical eastern cell, giving <code>[0,.5]</code> west-first and
<code>[.5,0]</code> east-first. Reversing storage order changes indices, not cell ownership or lengths.</p>
<p>These unit-grid examples have exactly representable grid coordinates. General float32 grids can
misclassify an exact physical boundary before permutation: for a <code>1 × 4</code> grid with
<code>h = Math.fround(0.11)</code>, <code>minY = -h</code>, <code>cellHeight = h</code>, a horizontal segment of length <code>.5</code> at
<code>y = 2*h</code> lies on boundary 3. Rounded division produces 2.999999761581421 before <code>floor</code>, so the
current traversal assigns south-first row 2 or north-first row 1, rather than the intended rows
3 and 0. The storage permutation cannot repair that earlier classification. The north/east
ownership policy is therefore not an exact-boundary guarantee for arbitrary float32 spacing/origins.</p>
<p>Maximum: <code>columns * rows</code> is at most <code>GPU_LINE_DENSITY_MAXIMUM_CELL_COUNT</code> (16,777,215), a device-independent constant: the per-cell sum dispatches one 256-thread workgroup per cell and the invocation index is a <code>u32</code>.</p>
<p>Uses <code>resolveGPUSpatialContext</code> and its shared validation errors. Declares <code>measure: 'area'</code>:
an azimuthal-equidistant local frame throws; project into a Lambert equal-area frame.</p>
<p><strong>Semantics.</strong> <code>densities</code> is the line length inside the cell divided by the cell area, a box kernel
with the grid cell as its support, in context length units per square unit (meters per square meter
by default for longitude/latitude, kilometers per square kilometer with <code>units: 'kilometers'</code>). It is not the ArcGIS or QGIS circular-search-radius line density,
which spreads each line over a disk and is smooth; those need a smoothing step. For a smooth field,
rasterize <code>lengths</code> (or <code>densities</code>) and convolve it with <code>GPUConvolution</code> (with the same cell-index and
zero-boundary caveats as <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpupointdensity"><code>GPUPointDensity</code></a> smoothing), or sample line points with
<code>GPURandomPointsOnLine</code> and use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukerneldensity"><code>GPUKernelDensity</code></a>.</p>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPULineDensity */}</p>
<p><a href="/luma-contributors/fn/line-density">View Line density (datum)</a></p>
<p><a href="/luma-contributors/fn/line-density">View Line density (formula)</a></p>
<p><a href="/luma-contributors/fn/line-density">View Line density (kernel)</a></p>
<p><a href="/luma-contributors/fn/line-density">View Line density (graph)</a></p>
<p>{/* parameters: GPULineDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulinedensity-parameters"><code>GPULineDensity</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULineDensity</code>.</p>
<ul>
<li>Packer: <code>getGPULineDensityParameterValues(settings)</code>, writes <code>GPU_LINE_DENSITY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
<li>Packer: <code>getGPULineDensityParameterValues(grid)</code>, writes <code>GPU_LINE_DENSITY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULineDensityParameterValues(settings)</code> for <code>GPULineDensitySettings</code>:</p>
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
<td><code>minX</code></td>
<td><code>number</code></td>
<td>X of the grid's lower-left corner.</td>
</tr>
<tr>
<td><code>minY</code></td>
<td><code>number</code></td>
<td>Y of the grid's lower-left corner.</td>
</tr>
<tr>
<td><code>cellWidth</code></td>
<td><code>number</code></td>
<td>Cell width in position units (degrees for <code>'spherical'</code>).</td>
</tr>
<tr>
<td><code>cellHeight</code></td>
<td><code>number</code></td>
<td>Cell height in position units (degrees for <code>'spherical'</code>).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulinelengthperpolygon"><code>GPULineLengthPerPolygon</code></h3>
<p>Sums the street length inside each polygon, with the count of segments that contribute.</p>
<p>Optional <code>featureOffsets</code> maps feature rows to linestring parts, while <code>lineOffsets</code> still maps
parts to vertices. Every part's clipped length contributes; empty features contribute zero.
With grouping, <code>lineWeights</code> has one value per feature and weights every segment of every part
of that feature. Without grouping it retains one value per linestring. <code>segmentCounts</code> counts
contributing segments, including separate overlapping parts; it does not count distinct features.
Candidate loss in any part sets <code>status.candidateOverflow</code> and <code>status.overflow</code> for the complete
operation. Retained lengths remain partial when either status reports capacity loss.
An edge with either endpoint nonfinite contributes nothing and consumes no candidate slot.
An all-empty multiline batch clears the polygon outputs and capacity statuses. Boundary-coincident
pieces use closed clipped-intersection semantics: outer/hole edges count, and a shared edge
contributes to both polygons. Point-only touches have zero length and do not count as segments.</p>
<p><a href="/luma-contributors/fn/line-length-per-polygon">View Line length per polygon (result)</a></p>
<p>The 448 sampled street centrelines span Lincoln Park (area 7), Logan Square (22), and West Town (24).
Both inputs use UTM 16N metres with the same false origin. Lengths describe this street extract,
not each community area's entire network. Regenerate only this extract with
<code>python3 scripts/lens-data/s3-geometry-data.py --line-length-per-polygon-only</code>.</p>
<p>Total line length inside each polygon (QGIS "Sum line lengths", PostGIS
<code>sum(ST_Length(ST_Intersection(line, polygon)))</code>). Props: <code>positions</code>, <code>lineOffsets</code>, <code>polygons</code> (a four-level
<code>GPUPolygonGeometryPort</code>), optional <code>lineWeights</code>, <code>spatialContext</code> (omitted: planar/native; or
longitude-latitude with the great-circle metric, replacing the former <code>coordinateSystem</code> and <code>radius</code>),
<code>pairCapacity</code>
(default <code>max(1024, 8 * positions.length)</code>), <code>maximumCrossingCount</code> (default 64, at most 1024: the crossings live in private memory) and
<code>output: {clippedLengths, weightedLengths?, segmentCounts?, status: {overflow}}</code>. Every vertex row that is not the last of its path
is a segment. Segments meet polygons through <code>GPUSpatialJoinCandidates</code>, are cut at every ring-edge crossing, and
each piece whose midpoint is inside (even-odd over all rings, so holes and multipolygons work, decided by the
exact point-in-ring rule of <code>utils/exact-geometry-wgsl.ts</code>; the cut parameters are f32 and only place pieces) is kept. Lengths
are summed per polygon by a stable sort and a fixed-order segmented sum, so results are bitwise reproducible
(segment counts use integer atomics). <code>weightedLengths</code> is <code>sum(clipped segment length * featureWeight)</code>: with <code>featureOffsets</code>,
one feature-row weight applies to every segment of every part owned by that feature; without it,
each linestring is its own feature. <code>segmentCounts</code> counts segments with positive length inside. A longitude-latitude context clips straight in
longitude/latitude, as <code>GPULineDensity</code> does, and measures each piece as the great-circle distance between its
endpoints. <code>status.overflow</code> is 1 when the candidate, BVH or crossing capacity was exceeded, and lengths can then be low.
Optional <code>status.candidateOverflow</code> isolates the candidate stage (pair capacity or BVH); it is 0 when only the
crossing bound was exceeded. The output is per polygon, so there is no per-row flag.</p>
<p><code>computeLineLengthPerPolygonOnCPU</code> accepts the same typed-array line/feature offsets, polygon
hierarchy, optional feature weights and explicit pair/crossing budgets. It returns <code>clippedLengths</code>,
weighted lengths, contributing-segment counts and both overflow diagnostics. Float64 clipping and
accumulation round once into float32 output; near-edge fractions may differ from the GPU.
Boundary-coincident pieces use the same closed intersection on both backends. Invalid offset
hierarchies throw and valid empty arrays are accepted.
Internal <code>createLineLengthPerPolygonOperation</code> and <code>createCPULineLengthPerPolygonOperation</code> share
one packed planar contract. Geographic lengths remain available through the contributor.</p>
<p>Maxima: <code>positions</code> has at most <code>getGPULineLengthPerPolygonMaximumPositionCount(device)</code> (8,388,608 on a default device) rows and <code>pairCapacity</code> is at most <code>getGPULineLengthPerPolygonMaximumPairCapacity(device)</code> (16,777,216; the default is clamped to it). <code>maximumCrossingCount</code> is in [1, 1024].</p>
<p>Longitude/latitude edges must be linear. Prepare polygons that cross ±180 or enclose a pole with
<code>GPULonLatPolygonPreparation</code>; optional one-row <code>uint32</code> fields
<code>output.status.antimeridianUncertainCount</code> / <code>output.status.poleUncertainCount</code> report unprepared
rings. They are cleared and rewritten every encoding in lon/lat contexts. Supplying them with a
planar context is allowed and leaves them untouched.</p>
<p>Declares <code>measure: 'distance'</code>: a Lambert equal-area local frame throws; use an azimuthal-equidistant
frame. Longitude/latitude requires <code>metric: 'great-circle'</code>; other metrics throw the shared
<code>resolveGPUSpatialContext</code> error. Lengths use the context's length unit (meters by default for
longitude/latitude, kilometers with <code>units: 'kilometers'</code>).</p>
<p>Limits: lines are not unioned, so overlaps count once per line, as in QGIS; f32 precision (about
1e-6 of the segment length). The spec
checks 150 paths against 40 polygons against a float64 oracle at 5e-4 relative with exact counts, and spherical
lengths against a haversine oracle. No QGIS pin.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPULineLengthPerPolygon,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULineLengthPerPolygonProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: graph-owned geometry views and caller-owned output views.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULineLengthPerPolygonProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> clippedLengths</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULineLengthPerPolygon</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({positions, lineOffsets, polygons, output: {clippedLengths, segmentCounts, status: {overflow}}}));</span></span></code></pre>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPULineLengthPerPolygon */}</p>
<p><a href="/luma-contributors/fn/line-length-per-polygon">View Line length per polygon (datum)</a></p>
<p><a href="/luma-contributors/fn/line-length-per-polygon">View Line length per polygon (formula)</a></p>
<p><a href="/luma-contributors/fn/line-length-per-polygon">View Line length per polygon (kernel)</a></p>
<p><a href="/luma-contributors/fn/line-length-per-polygon">View Line length per polygon (graph)</a></p>
<h3 id="group-medoids">Group medoids</h3>
<p>For a representative point from each planar group, request
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpugroupgeometry"><code>GPUGroupGeometry.output.medoidIndices</code></a>. The medoid
minimizes the sum of distances to the group's other points. Very small and very large group spreads
use a shared power-of-two scale to keep squared distances in range.</p>
<h3 id="gpugridgenerator"><code>GPUGridGenerator</code></h3>
<p>Generates square, hexagon, triangle or point grids from an origin and cell size, flagging cells that touch a polygon.</p>
<p><a href="/luma-contributors/fn/grid-generator">View Grid generator (result)</a></p>
<p>Grid geometry (turf <code>squareGrid</code>, <code>hexGrid</code>, <code>triangleGrid</code>, <code>pointGrid</code>, QGIS create grid, PostGIS
<code>ST_SquareGrid</code>). Props: <code>gridType</code> (<code>'square'</code>, <code>'hex'</code>, <code>'triangle'</code> or <code>'point'</code>), <code>columns</code>, <code>rows</code>,
<code>parameters</code> (<code>getGPUGridGeneratorParameterValues({minX, minY, cellWidth, cellHeight})</code>) and
<code>output: {positions?, centers?, corners?, intersects?, cornerIntersects?}</code>. Size cell outputs with
<code>getGPUGridCellCount</code> and <code>getGPUGridVerticesPerCell</code>; size the unique square or hex vertex lattice
with <code>getGPUGridCornerCount</code>. Hexagons are pointy-top by default (<code>cellWidth</code> is flat to flat), triangles come in
alternating strips with half-cell row shifts (not turf's exact layout), and the point grid sits at cell
centers. Construction captures dimensions, orientation, the extent descriptor and view identities.
The graph reads the current contents of the captured parameter and extent views on every
submission. Output slices must have disjoint logical byte ranges. Views bound together in one
pass, including a geometry view read by its mask pass, must also have disjoint aligned binding
ranges. Separate passes can write disjoint slices of the same buffer.
The lattice is planar: <code>spatialContext</code> accepts only a planar
context (the default) and throws for longitude/latitude, so project first or use <code>GPUPointToCell</code>.</p>
<p>The bounded axes are <code>columns</code> and <code>rows</code>, not the total number of cells. Construction enforces
these shape/orientation limits so every integer lattice index converted to float32 is at most
<code>2^24</code>, where consecutive integers are exactly representable:</p>
<table>
<thead>
<tr>
<th>Grid shape and orientation</th>
<th>Maximum <code>columns</code></th>
<th>Maximum <code>rows</code></th>
</tr>
</thead>
<tbody>
<tr>
<td>Square without <code>output.centers</code></td>
<td>16,777,216 (<code>2^24</code>)</td>
<td>16,777,216 (<code>2^24</code>)</td>
</tr>
<tr>
<td>Point, or square with <code>output.centers</code></td>
<td>8,388,608 (<code>2^23</code>)</td>
<td>8,388,608 (<code>2^23</code>)</td>
</tr>
<tr>
<td>Triangle</td>
<td>8,388,607 (<code>2^23 - 1</code>)</td>
<td>16,777,216 (<code>2^24</code>)</td>
</tr>
<tr>
<td>Pointy hexagon (default)</td>
<td>8,388,607</td>
<td>5,592,405</td>
</tr>
<tr>
<td>Flat hexagon</td>
<td>5,592,405</td>
<td>8,388,607</td>
</tr>
</tbody>
</table>
<p>Triangle columns use half-width lattice steps; hexagons use doubled and tripled indices, with
the axes swapped for flat hexagons. These are index-precision bounds, not a promise that the
allocation fits a device. Cell/output counts and storage bindings impose additional limits.
Polygon vertices and unique corners share the lattice calculation. Pointy-top and flat-top hex
centers use that lattice too when a large offset could overflow before canceling against a negative
origin. Triangle centers use a scaled vertex mean at large magnitudes. Float32 rounding can still
merge nearby positions when <code>minX</code> or <code>minY</code> is large relative to the cell dimensions. Use a local
origin and representable cell dimensions.
The center-specific admission bound applies to every point grid and to square grids requesting
<code>output.centers</code>: construction rejects either axis above 8,388,608 cells so half-cell indices
stay exact. Without this bound, even with origin zero and unit width, the center expressions at
zero-based columns 8,388,609 and 8,388,610 would both round to 8,388,610. A local origin alone
cannot fix this index-magnitude limit; split the grid into smaller locally indexed tiles.
Square corner-only requests and square polygon output without centers retain the larger integer
lattice bound. Before allocating views, call
<code>GPUGridGenerator.getMaximumAxisCellCounts({gridType, hexOrientation, centers})</code>; it returns
<code>{columns, rows}</code> maxima, where <code>centers</code> indicates whether center output is requested (point
grids always use the smaller bound). Coordinate scaling and translation can still round even
within these index limits; they do not promise distinct coordinates for arbitrary origins/sizes.</p>
<ul>
<li><code>hexOrientation: 'flat'</code> (GeoPandas <code>make_grid(flat_topped=True)</code>): <code>cellWidth</code> is still the
flat-to-flat distance (GeoPandas <code>cell_size</code>), columns step <code>1.5 * R</code>, rows step <code>cellWidth</code>, odd
columns shift up half a cell, and the ring is counter-clockwise from angle 0. The lattice is anchored at
<code>(minX - R / 2, minY)</code>, where GeoPandas starts half a cell off the offset. Matched GeoPandas to 1e-5 on
16 cells.</li>
<li><code>extent</code> (a nested <code>{kind: 'polygons', positions, featureOffsets, polygonOffsets, ringOffsets}</code> port) and
<code>output.intersects</code> (GeoPandas <code>make_grid(intersect=True)</code>): a per-cell <code>uint32</code> flag
against a polygon (even-odd rings, holes, multi-polygon) with exact orientation predicates. Boundary
contact counts, and point grids test the center. Cost is cells times extent edges. It is a flag, not a
compaction: compact it with <code>GPUCompaction</code> for the subset. Matched Shapely <code>intersects</code> on five grid
types (240 cells).</li>
<li><code>output.corners</code> implements GeoPandas <code>make_grid(feature_type='corners')</code> for square and hex grids.
It emits every shared and boundary vertex exactly once using an integer lattice, without sorting or
floating-point hashing. <code>output.cornerIntersects</code> independently tests those points against <code>extent</code>,
including polygon and hole boundaries. Triangle and point grids do not expose corner output.</li>
<li>Cell polygons compute every vertex from the same integer-lattice expression as <code>output.corners</code>, so
neighbouring cells share bit-identical vertices (no 1-ulp cracks or overlaps along seams).</li>
</ul>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUGridGenerator */}</p>
<p><a href="/luma-contributors/fn/grid-generator">View Grid generator (datum)</a></p>
<p><a href="/luma-contributors/fn/grid-generator">View Grid generator (formula)</a></p>
<p><a href="/luma-contributors/fn/grid-generator">View Grid generator (kernel)</a></p>
<p><a href="/luma-contributors/fn/grid-generator">View Grid generator (graph)</a></p>
<p>{/* parameters: GPUGridGenerator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugridgenerator-parameters"><code>GPUGridGenerator</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGridGenerator</code>.</p>
<ul>
<li>Packer: <code>getGPUGridGeneratorParameterValues(settings)</code>, writes <code>GPU_GRID_GENERATOR_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGridGeneratorParameterValues</code>:</p>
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
<td><code>minX</code></td>
<td><code>number</code></td>
<td>X of the lower-left corner of the grid.</td>
</tr>
<tr>
<td><code>minY</code></td>
<td><code>number</code></td>
<td>Y of the lower-left corner of the grid.</td>
</tr>
<tr>
<td><code>cellWidth</code></td>
<td><code>number</code></td>
<td>Cell width. For <code>'hex'</code> it is the distance between opposite flat sides of a hexagon (the horizontal width when pointy-top, the vertical height when flat-topped; GeoPandas <code>make_grid(cell_size)</code>); for <code>'triangle'</code> the base of one triangle.</td>
</tr>
<tr>
<td><code>cellHeight</code></td>
<td><code>number</code></td>
<td>Cell height. Ignored by <code>'hex'</code> (a regular hexagon's pitch follows from <code>cellWidth</code>); for <code>'triangle'</code> it is the height of one strip (use <code>cellWidth * sqrt(3) / 2</code> for equilateral).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpushapegenerator"><code>GPUShapeGenerator</code></h3>
<p>Generates circle, sector or ellipse rings around centres and radii, with segment count set per frame.</p>
<p><a href="/luma-contributors/fn/shape-generator">View Shape generator (result)</a></p>
<p>Circles, sectors and ellipses around per-feature centers and radii (turf <code>circle</code>, <code>sector</code>, <code>ellipse</code>).
Props include <code>shape</code> (<code>GPUShapeType</code>), <code>centers</code>, <code>radii</code>, optional sector <code>bearings</code> and ellipse
<code>rotations</code>, <code>spatialContext</code> (planar by default, or <code>{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> with spherical destination and radii in the context's length unit, meters by default on the mean Earth radius; this replaces
the removed <code>coordinateSystem</code> prop and <code>GPU_SHAPE_GENERATOR_EARTH_RADIUS</code>), compile-time <code>maximumSegments</code> and per-frame <code>parameters</code>
(<code>getGPUShapeGeneratorParameterValues</code>). The segment count and the radius scale are per-frame, up to
<code>maximumSegments</code>; size outputs with <code>getGPUShapeVertexCount</code> and <code>getGPUShapeMinimumSegments</code>. The output
is packed rings plus GeoArrow-style vertex <code>offsets</code> (feature <code>f</code> starts at <code>f * V</code>) and an optional
<code>vertexCount</code>. Use <code>output.offsets</code> as <strong><code>ringOffsets</code> only</strong>. For one ring and one polygon per
feature, <code>polygonOffsets</code> and <code>featureOffsets</code> are identity offsets <code>[0,1,...,featureCount]</code>;
they index rings and polygons respectively, not vertices. For two closed four-segment diamonds,
the three-level descriptor is:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeLabelPointOnCPU,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUShapePolygonIdentityOffsets</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Two generated rings, five stored XY vertices each (including closure).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> generatedPolygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">    1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">    11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ringOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rings -> vertices</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygonOffsets: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUShapePolygonIdentityOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0,1,2], polygons -> rings</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  featureOffsets: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUShapePolygonIdentityOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0,1,2], features -> polygons</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeLabelPointOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(generatedPolygons);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// labels.points = [0, 0, 10, 0]; both features survive the handoff.</span></span></code></pre>
<p>For graph consumers, import/upload these offset columns as <code>uint32</code> views alongside the generated
<code>float32x2</code> positions. Changing the segment count changes vertex offsets, not identity offsets.
Circles and sectors match turf 7.4 exactly (pinned). Ellipses default to the original
equal-parameter sampling; <code>ellipseSpacing: 'arc-length'</code> builds a normalized 257-sample quarter-ellipse
table per feature and inverts it for approximately equal edge lengths. The table is built before rotation
and, for geodesic shapes, before spherical destination; it costs 1028 transient bytes per feature and one
additional compute pass. Coincident sector bearings keep their center spokes. Geodesic f32 coordinates
round to about 0.5 m.</p>
<p>Declares <code>measure: 'distance'</code>: a Lambert equal-area local frame throws; use an
azimuthal-equidistant frame.</p>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPUShapeGenerator */}</p>
<p><a href="/luma-contributors/fn/shape-generator">View Shape generator (datum)</a></p>
<p><a href="/luma-contributors/fn/shape-generator">View Shape generator (formula)</a></p>
<p><a href="/luma-contributors/fn/shape-generator">View Shape generator (kernel)</a></p>
<p><a href="/luma-contributors/fn/shape-generator">View Shape generator (graph)</a></p>
<p>{/* parameters: GPUShapeGenerator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpushapegenerator-parameters"><code>GPUShapeGenerator</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUShapeGenerator</code>.</p>
<ul>
<li>Packer: <code>getGPUShapeGeneratorParameterValues(settings)</code>, writes <code>GPU_SHAPE_GENERATOR_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUShapeGeneratorParameterValues</code>:</p>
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
<td><code>segmentCount</code></td>
<td><code>number</code></td>
<td>Segments (arc intervals) per shape this frame, clamped on the GPU to <code>[minimum, maximumSegments]</code> (minimum 3 for circles and ellipses, 1 for sectors).</td>
</tr>
<tr>
<td><code>radiusScale</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier applied to every radius. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuhilbertkeys"><code>GPUHilbertKeys</code></h3>
<p>Computes the Hilbert curve index of each point or box centre, optionally sorting rows into curve order.</p>
<p><a href="/luma-contributors/fn/hilbert-keys">View Hilbert keys (result)</a></p>
<p>2D Hilbert curve index (order 1 to 16, <code>uint32</code>) of <code>positions</code>, or of feature box centers (<code>minima</code> and
<code>maxima</code>), within per-frame <code>bounds</code> <code>[minX, minY, maxX, maxY]</code> (or the GPU-reduced bounds of the valid
items when omitted; items outside are clamped to the border cells). <code>output.keys</code> holds the keys,
bit-exact against the CPU <code>xy2d</code> on exactly representable data, and optional <code>sortedRows</code> and <code>sortedKeys</code>
give the stable curve-order permutation from a radix <code>GPUSort</code>. Invalid items get key <code>4^order</code>
(<code>getGPUHilbertInvalidKey(order)</code>) and sort last. The default order is <code>GPU_HILBERT_DEFAULT_ORDER</code> (15), so the
invalid key never collides with a curve cell; at order 16 the invalid key <code>0xffffffff</code> equals the last cell. Cell borders depend on the f32
<code>(v - min) / extent</code>, and keys beyond order 16 (two words) are not provided.</p>
<p><code>spatialContext</code> accepts planar coordinates or longitude/latitude with metric <code>'none'</code> (plain
coordinates for ordering; no antimeridian wrap). Metric contexts throw.</p>
<p>The Hilbert order clusters better than Morton: a CPU tree-cost proxy (sum of node perimeters of a complete
binary BVH over 16,000 boxes) was 27 percent lower on uniform, 21 percent on clustered and 15 percent on
road-like data. The joins' <code>spatialSort</code> now uses it by default (see
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#spatial-sort-default">Spatial sort default</a>).</p>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUHilbertKeys */}</p>
<p><a href="/luma-contributors/fn/hilbert-keys">View Hilbert keys (datum)</a></p>
<p><a href="/luma-contributors/fn/hilbert-keys">View Hilbert keys (kernel)</a></p>
<p><a href="/luma-contributors/fn/hilbert-keys">View Hilbert keys (graph)</a></p>
<h3 id="gpulonlatpolygonpreparation"><code>GPULonLatPolygonPreparation</code></h3>
<p>Prepares lon/lat polygons for planar consumers by densifying edges, splitting at the antimeridian and capping pole rings.</p>
<p><a href="/luma-contributors/fn/lon-lat-polygon-preparation">View Lon/lat polygon preparation (result)</a></p>
<p>Prepares longitude/latitude polygon rings for linear-degree containment, rasterization and other
polygon consumers. All classification, densification, capping and splitting runs on the GPU;
construction validates only declared properties and view lengths. Non-pole edges take the short
longitude path. A degree-plane edge along the same pole retains its raw longitude step, so
Natural-Earth-style Antarctica needs no extra cap or split.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code></td>
<td><code>GPUPolygonGeometryFields</code>; implicit ring closure, shell first and holes afterward.</td>
</tr>
<tr>
<td><code>spatialContext</code> (required)</td>
<td>Declare <code>coordinateSpace: 'longitude-latitude'</code>, metric <code>'none'</code> or <code>'great-circle'</code>, and optional <code>edgeModel: 'linear'</code> (default) or <code>'great-circle'</code>. Omission has no default and throws at construction.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Four float32 words from <code>getGPULonLatPolygonPreparationParameterValues(edgeModel, settings?, target?)</code>; <code>GPU_LON_LAT_POLYGON_PREPARATION_PARAMETER_LENGTH = 4</code>.</td>
</tr>
<tr>
<td><code>maximumPieceCount</code></td>
<td>Integer in <code>[1, 65536]</code>, default <code>1024</code>, caps pieces per original edge.</td>
</tr>
<tr>
<td><code>antimeridian</code></td>
<td><code>'split'</code> (default) or <code>'reject'</code> crossing features.</td>
</tr>
<tr>
<td><code>poleRings</code></td>
<td><code>'cap'</code> (default) or <code>'reject'</code> pole-enclosing features.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPULonLatPolygonPreparationOutput</code>, caller-owned views and status scalars.</td>
</tr>
<tr>
<td><code>id</code></td>
<td>Defaults to <code>'lon-lat-polygon-preparation'</code>.</td>
</tr>
</tbody>
</table>
<p><code>GPULonLatPolygonPreparationSettings.maximumSegmentDegrees</code> is the largest longitude or central-angle
step in degrees: default <code>0.1</code> for great-circle input and <code>0</code> for linear input. Zero disables
densification; great-circle input with zero is passed through as linear and sets <code>approximation</code>.
The helper rejects negative or NaN steps with
<code>getGPULonLatPolygonPreparationParameterValues maximumSegmentDegrees must be >= 0</code>.</p>
<p>The output <code>spatialContext</code> preserves the input metric, units and datum and declares
<code>edgeModel: 'linear'</code>. <code>output.positions</code> is a capacity-sized <code>float32x2</code> view with written longitudes
in <code>[-180, 180]</code>. Given F features, P polygons and R rings, allocate <code>featureOffsets</code> with F + 1
rows, <code>polygonOffsets</code> with 2P + 1 rows and <code>ringOffsets</code> with 2R + 1 rows. Each input feature keeps
its row: <code>featureOffsetsOut[f] = 2 * featureOffsetsIn[f]</code>. Within a feature, all main polygon copies
come first, then all east copies. Ring roles are preserved, including zero-vertex east copies for
noncrossing polygons. Unused rings and polygons stay in the topology. Any invalid ring empties its
whole feature; ambiguity, width greater than 360 degrees, nonfinite coordinates, latitude outside
<code>[-90, 90]</code>, or either reject option can cause this.</p>
<p>Optional <code>ringFlags</code> has R uint32 rows: bit 0 crossing, bit 1 pole-capped, bit 2 ambiguous edge,
bit 3 wider than 360 degrees, bit 4 nonfinite coordinate or invalid latitude, bit 5 densification
clamped. <code>status.overflow</code> is required; optional <code>count</code> reports vertices written, <code>requiredCount</code>
reports the exact final total when no intermediate stage overflowed, <code>invalidCount</code> counts rejected
features once each, and <code>approximation</code> is one when great-circle densification was clamped or disabled.
Dense, cap and both copies' clip streams each have capacity <code>output.positions.length</code>; clipping runs
only against longitude -180 and 180 because classification validates latitudes. Overflow from any
stage, including final merge, sets <code>overflow = 1</code>; all offsets remain monotone and within capacity.
Status is rewritten each encoding. If an intermediate stage overflowed, <code>requiredCount</code> instead
reports the conservative bound <code>8 * (D + 3 * R)</code>, saturated at <code>0xffffffff</code>, where D is the unclamped dense vertex count
(after <code>maximumPieceCount</code>) and R is the input ring count. Capping adds at most three vertices per
ring, each longitude boundary at most doubles a stream, and there are two copies. When representable,
this bound fits every intermediate stream and the final output on a rerun with the same input and parameters.
Size <code>output.positions</code> from <code>requiredCount</code>; transient memory scales with it. Dense scan offsets
also saturate at <code>0xffffffff</code>, preserving the written prefix after a uint32 carry. Additional source-row
scan arrays and topology metadata scale with input vertices and rings, without a <code>maximumPieceCount</code>
multiplier. An overflowed intermediate result is incomplete; use the resized rerun for analysis.</p>
<p>For example, a four-vertex square without seam crossings needs four output vertices. Capacity three
already overflows the dense stream and reports the conservative requirement <code>8 * (4 + 3) = 56</code>.
With sufficient capacity, disabling great-circle densification still writes the four original
vertices and sets <code>approximation = 1</code>; this does not reject the feature or set <code>invalidCount</code>.
Linear edges with no densification instead give <code>approximation = 0</code>. These status words and each
full <code>ringFlags</code> word overwrite previous caller values on resubmission.</p>
<p>Applications can format readback diagnostics with these exact messages (the library does not log):</p>
<ul>
<li><code>\${n} features rejected: ambiguous or over-wide rings</code></li>
<li><code>\${n} rings cross the antimeridian; prepare polygons first</code> (consumer <code>antimeridianUncertainCount</code>)</li>
<li><code>\${n} rings enclose a pole; prepare polygons first</code> (consumer <code>poleUncertainCount</code>)</li>
<li><code>densification clamped; raise maximumPieceCount</code></li>
</ul>
<p>Sutherland-Hodgman clipping can leave zero-width bridges on the seam. The half-open containment
rule assigns a point at -180 to the west side only; a point at +180 belongs to neither side.
Kept canonical vertices retain their exact float32 bits. Wrapped longitude plus integer turns
persists through intermediate buffers; reconstructed longitudes exist only in shader registers.</p>
<p>A ring winding once around longitude is capped at the nearer pole, using the sign of its
mid-latitude <code>(minLat + maxLat) / 2</code>; exactly zero is ambiguous. The cap retains the unwrapped
closing endpoint before the two pole vertices, preserving the final edge. The heuristic ignores
winding direction and can choose the wrong cap for an intended complement. Represent that
complement as a world shell with the ring as a hole, or choose <code>poleRings: 'reject'</code>.
Great-circle minor arcs through a pole, and antipodal endpoints, are ambiguous in v1.</p>
<p>Edge models matter for long edges. At 45 degrees latitude, an east-west edge spanning 1 degree
bows about 120 m as a great circle; 10 degrees gives about 12 km. A 60-degree edge reaches about
49.1 N instead of 45 N, a deviation of about 455 km. Approximate H3 average-edge deviations at 45 N:</p>
<table>
<thead>
<tr>
<th>Resolution</th>
<th>Average edge length</th>
<th>Great-circle / linear-degree deviation</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>1281 km</td>
<td>about 32 km</td>
</tr>
<tr>
<td>1</td>
<td>483 km</td>
<td>about 4.6 km</td>
</tr>
<tr>
<td>2</td>
<td>183 km</td>
<td>about 660 m</td>
</tr>
<tr>
<td>3</td>
<td>69 km</td>
<td>about 93 m</td>
</tr>
<tr>
<td>4</td>
<td>26 km</td>
<td>about 13 m</td>
</tr>
<tr>
<td>5</td>
<td>9.9 km</td>
<td>about 1.9 m</td>
</tr>
</tbody>
</table>
<p>Multiply these estimates by about 1.7 at 60 degrees. The originally proposed 1.2 m bound for a
0.1-degree step is slightly low: the binary64 oracle measures 1.336 m on the 60-degree edge at
45 N. Use <strong>about 1.3 m</strong> for that fixture (the regression limit is 1.4 m), before float32 position
rounding; this is not a universal certified error bound. See the longitude/latitude precision
notes for the additional coordinate quantization error.</p>
<h4 id="how-it-computes-15">How it computes</h4>
<p>{/* lens:GPULonLatPolygonPreparation */}</p>
<p><a href="/luma-contributors/fn/lon-lat-polygon-preparation">View Lon/lat polygon preparation (datum)</a></p>
<p><a href="/luma-contributors/fn/lon-lat-polygon-preparation">View Lon/lat polygon preparation (kernel)</a></p>
<p><a href="/luma-contributors/fn/lon-lat-polygon-preparation">View Lon/lat polygon preparation (graph)</a></p>
<p>{/* parameters: GPULonLatPolygonPreparation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulonlatpolygonpreparation-parameters"><code>GPULonLatPolygonPreparation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULonLatPolygonPreparation</code>.</p>
<ul>
<li>Packer: <code>getGPULonLatPolygonPreparationParameterValues(edgeModel, settings?)</code>, writes <code>GPU_LON_LAT_POLYGON_PREPARATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>edgeModel</code> (<code>GPUSpatialEdgeModel</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULonLatPolygonPreparationParameterValues</code>:</p>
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
<td><code>maximumSegmentDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum longitude or central-angle step in degrees; zero disables densification.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurectangleclip"><code>GPURectangleClip</code></h3>
<p>Clips lines or polygon rings to an axis-aligned rectangle, rejoining the surviving line pieces.</p>
<p><a href="/luma-contributors/fn/rectangle-clip">View Rectangle clip (result)</a></p>
<p>Clips lines or polygons to a rectangle (turf <code>bboxClip</code>, Shapely <code>clip_by_rect</code>, PostGIS <code>ST_ClipByBox2D</code>).
Props: <code>geometryType</code> (<code>'lines'</code> with <code>positions</code> and <code>lineOffsets</code>, or <code>'polygons'</code> with the four-level
<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>), <code>parameters</code>
(<code>getGPURectangleClipParameterValues({minX, minY, maxX, maxY})</code>) and <code>output: GPURectangleClipOutput</code>
(<code>positions</code>, <code>lineOffsets</code>, <code>status</code> with <code>count</code> (output lines, or rings for polygons), <code>overflow</code>, optional <code>requiredCount</code> (unclamped lines or rings), <code>vertexCount</code> and <code>requiredVertexCount</code>, and, for lines,
<code>sourceLineIndices</code>). Lines use Liang-Barsky, and the pieces are re-joined into lines, so a line that leaves and
re-enters becomes several lines. When the line slots fill, vertex emission, <code>status.vertexCount</code>,
and the terminal line offset stop at the first rejected line's vertex start, or at vertex capacity
if reached first. Both <code>requiredCount</code> and <code>requiredVertexCount</code> report the full unclamped totals.</p>
<p>Polygons use Sutherland-Hodgman in four count, scan and emit stages. Each input ring keeps an
output slot, which can be empty. <code>output.lineOffsets</code> holds the output ring offsets, while the
input <code>featureOffsets</code> and <code>polygonOffsets</code> still describe the hierarchy. Concave shapes can retain
zero-width bridges along clip edges. The bridges preserve the filled region subject to float32
rounding. All stages share the capacity of <code>output.positions.length</code>. Input and output position
views are each limited to <code>2^31 - 1</code> vertices. Polygon clipping budgets up to 45 graph command
nodes, including two for the invalid-ring mask.</p>
<p>The line clipper tracks the faces that constrain each retained segment. A piece continues through
an input fix when the fix is inside the rectangle and both neighboring segments survive. An outside
fix separates the pieces on either side. Single-vertex lines and segments that touch the rectangle
at a single point are dropped. Ordinary in-bounds line crossings keep their float32 interpolation
words. Publication corrects clip points that round outside the rectangle.</p>
<p>When rounded clipping parameters make a crossing ambiguous, such as when competing faces tie or
a crossing parameter reaches zero or one, the clipper evaluates the active face from the
represented coordinates. Recovery writes the represented bound on the constrained axis and rounds
the free coordinate to the nearest float32 value, with ties to even. Line face selection considers
up to four faces, and free-coordinate recovery uses at most 31 search steps. Fast-path division
uses divisor magnitudes from <code>2^-126</code> through <code>2^126</code>. Subnormal endpoint coordinates and subnormal
bounds on the active face use face recovery. Clip comparisons treat <code>-0</code> and <code>+0</code> as the same
coordinate, including on a zero-width boundary.</p>
<p>Polygon intersections write the represented bound in the constrained axis and use the same
lexicographic interpolation direction on shared edges in either winding. Each polygon stage
publishes float32 vertices for the next face, so intermediate rounding can affect later crossings.
A line fix containing NaN or infinity drops both incident segments, where present. A polygon ring
containing any nonfinite coordinate publishes an empty ring slot. Clipping uses straight planar
edges, including when the units are longitude and latitude.</p>
<p>Both modes require <code>output.status.count</code> and <code>output.status.overflow</code>; output <code>lineOffsets</code> must
have a terminal row (zero output lines with one terminal row is valid), and in polygon mode the
input <code>featureOffsets</code> and <code>polygonOffsets</code> must each have a terminal row (<code>ringOffsets</code> at least
two rows). With <code>output.polygonFeatures</code>, <code>sourceRows</code>, <code>status</code> and <code>status.count</code> are required.
Omissions raise a named <code>AnalysisValidationError</code> at construction.</p>
<p>With <code>output.polygonFeatures</code> wired, <code>getPolygonOutput()</code> publishes a <code>GPUGeneratedGeometryPort</code>.
Its <code>sourceFeatureRows</code> view is <code>output.polygonFeatures.sourceRows</code>. It holds the input feature row
for each retained feature slot, including empty features. Write feature counts to
<code>output.polygonFeatures.status.count</code> and optionally <code>output.polygonFeatures.status.requiredCount</code>.
The counts under <code>output.status</code> describe the rings.</p>
<p><code>output.sourceRows</code>, <code>output.measures</code> and <code>output.status.approximation</code> are refused and typed as
optional <code>never</code>, including when callers prepare the output in a variable. Clipped
vertices can lie between input rows, and this operation has no input measure column from which
to interpolate measures. For line provenance request <code>sourceLineIndices</code>; omit vertex-row and
measure views. No approximation diagnostic is computed; inspect <code>overflow</code> for capacity loss.
The contributor-specific output type omits these three fields as well as rejecting them at runtime.</p>
<p><code>spatialContext</code> defaults to native planar coordinates. A longitude-latitude context is accepted: the rectangle is in the same degrees as the input and edges are straight in longitude and latitude (turf <code>bboxClip</code>), with no antimeridian handling; a context declaring great-circle edges throws.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURectangleClip,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURectangleClipParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURectangleClipOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// parameters is the four-word float32 graph view of viewportBuffer.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURectangleClipOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> viewportBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">minY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURectangleClip</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({positions, geometryType: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, featureOffsets, polygonOffsets, ringOffsets, parameters, output}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">viewportBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURectangleClipParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({minX, minY, maxX, maxY}));</span></span></code></pre>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPURectangleClip */}</p>
<p><a href="/luma-contributors/fn/rectangle-clip">View Rectangle clip (datum)</a></p>
<p><a href="/luma-contributors/fn/rectangle-clip">View Rectangle clip (kernel)</a></p>
<p><a href="/luma-contributors/fn/rectangle-clip">View Rectangle clip (graph)</a></p>
<p>{/* parameters: GPURectangleClip generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurectangleclip-parameters"><code>GPURectangleClip</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURectangleClip</code>.</p>
<ul>
<li>Packer: <code>getGPURectangleClipParameterValues(settings)</code>, writes <code>GPU_RECTANGLE_CLIP_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURectangleClipParameterValues</code>:</p>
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
<td><code>minX</code></td>
<td><code>number</code></td>
<td>Left edge.</td>
</tr>
<tr>
<td><code>minY</code></td>
<td><code>number</code></td>
<td>Bottom edge.</td>
</tr>
<tr>
<td><code>maxX</code></td>
<td><code>number</code></td>
<td>Right edge, at least <code>minX</code>.</td>
</tr>
<tr>
<td><code>maxY</code></td>
<td><code>number</code></td>
<td>Top edge, at least <code>minY</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugeometryquantization"><code>GPUGeometryQuantization</code></h3>
<p>Compresses tile-local planar points, polylines and polygon boundaries into per-feature delta
streams and reconstructs them on the GPU. Round-trip mode writes one to four levels and reports
each level's geometric error against the input.</p>
<p>The round-trip behavior and limits below describe the default configuration with
<code>simplification</code> omitted. The opt-in coverage mode has additional requirements.</p>
<p>Pass packed <code>float32x2</code> <code>positions</code> and strict <code>uint32</code> partitions <code>featureOffsets</code> and
<code>partOffsets</code>. Each starts at zero and ends at the length of the next array. Each feature has at
least one part. Use <code>GPU_GEOMETRY_QUANTIZATION_PART_KIND</code> for the <code>partKinds</code> rows. A point
has one vertex, a line has at least two, and a shell or hole has at least four including its
repeated closing vertex. Ring roles determine area sign regardless of winding.</p>
<p>Import a float32 <code>GPUParameterBuffer</code> view packed by
<code>getGPUGeometryQuantizationParameterValues({extent, tolerances})</code>. Supply one nonnegative
tolerance in position units for each level. Zero preserves all source vertices. Positive
tolerances select vertices with shared Douglas–Peucker importance. Each ring also keeps its two
highest-priority interior rows, with ties going to the earlier row, so the retained ring rows are
nested across increasing tolerances. Each inclusive extent axis maps to the integer lattice
<code>[0, 2^bits - 1]</code>. The nearest lattice point is selected, with exact halfway cases rounding
upward based on the stored float32 operands.</p>
<p>Pass one <code>output.levels</code> descriptor per level and use a separate buffer for every writable view.
Allocate at least twice the source vertex count in <code>words</code> and at least the source vertex count
in decoded <code>positions</code>. Use one row per feature in <code>byteCounts</code> and <code>errors</code>, one row per
feature plus a terminal row in <code>wordOffsets</code>, and one row per input part plus a terminal row in
the decoded <code>partOffsets</code>. The terminal offsets delimit the populated word and vertex prefixes.
<code>output.sourceFeatureRows</code> preserves the original feature row order. Check <code>output.validity</code>
before consuming a row. Invalid rows have empty stream and position ranges and four NaNs in
<code>errors</code>.</p>
<p>Each feature starts on a uint32 word boundary with its delta predictor set to (0, 0). The
predictor carries across parts within that feature. The stream writes x then y as ZigZag-mapped
unsigned base-128 varints in vertex order. Bytes have little-endian significance within a word.
The final word's spare bytes are zero. <code>byteCounts</code> excludes that padding.</p>
<p>To decode later, persist the words, word offsets, byte counts, decoded part offsets, original
feature offsets, extent and bits of the saved level. Keep part tags and any polygon or application
metadata alongside the stream. Set <code>mode: 'decode'</code> with those views, a separate position
destination, row-aligned <code>validity</code> and <code>sourceFeatureRows</code>, and one-word <code>invalidCount</code> and
<code>complete</code> destinations. The decode parameter view uses its first four float32 values as the
extent. Larger backing views are supported when the live terminal offsets fit both the codec
and binding limits. A malformed partition rejects the batch. Missing or malformed payload
rejects the feature, including noncanonical or truncated varints, out-of-range deltas, nonzero
padding and disagreement with the saved vertex offsets. Rejected position ranges are unspecified.</p>
<table>
<thead>
<tr>
<th>Error column</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Continuous symmetric Hausdorff distance over feature boundaries in position units.</td>
</tr>
<tr>
<td>1</td>
<td>Reserved zero.</td>
</tr>
<tr>
<td>2</td>
<td>Decoded minus source area in square position units, using shell shoelace magnitudes minus hole magnitudes.</td>
</tr>
<tr>
<td>3</td>
<td>Decoded minus source length in position units, using the sum of line and ring edge lengths.</td>
</tr>
</tbody>
</table>
<p>The distance compares complete edges in both directions against the opposing boundary.
It evaluates endpoints, projection boundaries and intersections of squared-distance pieces.
Polygon interiors are outside this measure. The event calculation uses float32, so roots and
distances round and subnormal results may flush. Area and length retain accumulation residuals
through the final subtraction. Snapping and simplification can collapse vertices, create
crossings or otherwise change topology.</p>
<p>Round-trip <code>status.invalidCount</code> counts rejected features. <code>status.complete</code> certifies that
every feature was processed successfully and simplification converged. <code>status.approximation</code>
is one for the lossy result. <code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code>
describe the shared simplification pass. Decode reports the number of rejected features and
whether every feature decoded successfully.</p>
<p>Round-trip accepts 1 to 32,767 source vertices, up to 32 vertices per feature including closing
rows, and 1 to 16 bits per axis. Decode enforces the same live vertex and per-feature limits.
Coordinates must lie in the inclusive extent, within ±2²⁰. The float32 extent span on each axis
must be at least 2⁻²⁰. Device binding limits apply. Buffer contents, extent and tolerances may
change on replay. Rebuild when changing mode, view shapes, level count or bits.</p>
<h4 id="opt-in-coverage-simplification">Opt-in coverage simplification</h4>
<p>Set <code>simplification: 'coverage'</code> in round-trip mode to simplify shared boundaries before
snapping each level to its grid. Supply one valid, edge-matched planar polygon coverage per
tile. Each feature must have exactly one shell followed by its holes. Use identical vertices
on both sides of every shared edge, including a vertex at every contact. Close every ring
explicitly. Coordinates must be normal float32 values or zero. The mode accepts up to 96 source
rows per tile and 32 per feature, including closing rows, with one to four levels and one to
16 bits per axis. The extent, output capacity and device binding limits above also apply.</p>
<p>At each level, <code>GPUCoverageSimplification</code> proposes a common keep mask. The codec compares
snapped results from the proposed mask and the full source vertex set. It checks shared source
chains, new contacts and crossings, cyclic order at junctions, ring winding and containment.
Features that share a source vertex choose one route as a component. The codec audits the
combined tile and considers both uniform routes as fallbacks. Levels choose routes independently.</p>
<p>Each level's tolerance bounds the reported continuous symmetric boundary Hausdorff distance
in planar units, subject to float32 rounding. Zero keeps every source vertex before snapping.
A topology-safe level over tolerance retains its payload and errors and sets <code>status.complete</code>
to zero. If no tested route certifies topology, the entire level has zero byte counts, empty
word and decoded vertex intervals, and four NaNs per error row. Use each level's <code>byteCounts</code>
to find its published feature payloads. <code>output.validity</code> covers all levels, so a withheld level
clears validity across the tile. <code>output.sourceFeatureRows</code> still maps rows to the input in order.
A malformed feature makes the coverage tile unusable.</p>
<p><code>status.iterationCount</code> counts proposed levels on a usable tile. <code>converged</code> and
<code>iterationLimitReached</code> reflect the coverage proposal's line and topology repair budgets.
<code>status.complete</code> requires a usable tile, convergence, and topology and tolerance checks to
pass at every level. Rebuild the graph to change <code>simplification</code>.</p>
<p>Each saved coverage feature payload starts with the bytes <code>80 00 02</code>. The first two bytes
form a noncanonical varint in the legacy format. The third byte identifies version 2. Coverage
certification and version 2 decoding interpolate the exact lattice coordinate between the
stored float32 extent endpoints and round once to float32, with ties to even. The saved-stream
decoder reads the version from each payload and rejects unknown versions. <code>byteCounts</code>
includes the version header and excludes word padding. Untagged payloads use the original
float32 interpolation, including in the default round trip.</p>
<p>{/* lens:GPUGeometryQuantization */}</p>
<p>{/* parameters: GPUGeometryQuantization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeometryquantization-parameters"><code>GPUGeometryQuantization</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeometryQuantization</code>.</p>
<ul>
<li>Packer: <code>getGPUGeometryQuantizationParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeometryQuantizationParameterValues</code>:</p>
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
<td><code>extent</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td>-</td>
</tr>
<tr>
<td><code>tolerances</code></td>
<td><code>readonly number[]</code></td>
<td>One planar tolerance per level, in positions' units. Zero keeps every source vertex. For coverage simplification, this also bounds the measured source-to-decoded boundary error.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuprobabilisticgeometry"><code>GPUProbabilisticGeometry</code></h3>
<p>Evaluates four predicates for aligned pairs under independent isotropic Gaussian point error.
Construct the contributor with caller-owned packed graph views, then call <code>graph.add(contributor)</code>.
Row <code>i</code> of <code>points</code> gives the mean for row <code>i</code> of the predicate's operands. Use a planar
<code>spatialContext</code> with the native metric. Express coordinates, radii and standard deviations in
the same linear units. A standard deviation of zero represents a fixed point.</p>
<table>
<thead>
<tr>
<th><code>predicate.kind</code></th>
<th>Additional inputs</th>
<th>Probability and interval</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>distance</code></td>
<td><code>otherPoints</code>, <code>otherStandardDeviation</code>, <code>radii</code></td>
<td>Probability that the two independently uncertain points lie within the inclusive radius. The Rice scale is the root sum of the two variances. The interval repeats the estimate.</td>
</tr>
<tr>
<td><code>half-plane</code></td>
<td><code>lineStarts</code>, <code>lineEnds</code></td>
<td>Normal CDF of the signed perpendicular distance divided by sigma. The positive side is left of the directed line and includes the boundary for a fixed point. The interval repeats the estimate.</td>
</tr>
<tr>
<td><code>segment-buffer</code></td>
<td><code>lineStarts</code>, <code>lineEnds</code>, <code>radii</code></td>
<td>Midpoint of a lower and upper enclosure for the closed capsule, subject to CDF error and float32 rounding. The lower shape combines the central rectangle and two inscribed rectangles. The upper shape is the bounding rectangle. A zero-length segment uses disk mass. A fixed point uses the closed-segment distance.</td>
</tr>
<tr>
<td><code>polygon</code></td>
<td><code>polygon</code>, <code>parameters</code>, optional <code>intersection</code>, <code>sampleCount</code> and <a href="#polygon-vertex-uncertainty"><code>vertexUncertainty</code></a></td>
<td>Proportion of draws covered by the operand. With <code>intersection</code>, the same point draw must be covered by both operands. Usable rows report a clipped two-sided 95% Hoeffding interval when any contributing uncertainty is positive and a point interval when all contributing uncertainties are zero.</td>
</tr>
</tbody>
</table>
<p>Distance uses the equivalent noncentral chi-square CDF with two degrees of freedom. The
implementation uses a positive Poisson mixture for moderate standardized arguments and fixed
conditional-normal quadrature over the disk otherwise. Near the radius it recovers the signed
gap from a squared-distance residual. Half-plane and capsule projections evaluate the signed
determinant before dividing by line length. A half-plane with coincident endpoints is unresolved.
Extreme tails can round to zero or one in float32.</p>
<p>Polygon offsets start at zero, are nondecreasing and include terminal entries. Use
<code>geometryOffsets</code> from pairs to polygons, <code>polygonOffsets</code> from polygons to rings and
<code>ringOffsets</code> from rings to packed vertex <code>positions</code>. A pair may have an empty polygon span.
Rings close implicitly and use even/odd fill within a polygon, including self-crossings.
Polygons within an operand are unioned. Boundaries recognized by the upstream predicate count
as covered. A malformed offset invalidates the operand batch. Uncertified classifications,
including degeneracies detected by the upstream predicate, are unresolved.</p>
<p>The polygon packer writes <code>[seed, scenario]</code> into <code>predicate.parameters</code>. Philox addresses normal
draws by pair row, sample ordinal and axis, so reordering pairs changes their draws. For positive
sigma, the reported interval clips <code>estimate ± sqrt(log(40) / (2 * sampleCount))</code> to <code>[0, 1]</code>.
This covers binomial sampling error per row under the independent Bernoulli model. The finite
normal sampler, float32 rounding and geometric classification contribute separate numerical error.
Omitting <code>predicate.vertexUncertainty</code> keeps the polygon vertices fixed.</p>
<p>Each destination column has at least one row per pair. <code>output.probabilityInterval</code> stores
<code>[lower, upper]</code> in <code>float32x2</code>. Invalid rows write NaN to all probability components and zero to
<code>output.validity</code>. Both status views have exactly one uint32 row. <code>output.status.unresolvedCount</code>
counts invalid rows. <code>output.status.approximation</code> is one for nonempty segment-buffer and polygon
batches and zero for distance, half-plane and empty batches. Unused destination capacity stays
untouched.</p>
<p>The view layouts, pair count, spatial context, predicate kind, optional intersection and sample
count are construction-time choices. All view contents can change between submissions. The
maximum pair count and total polygon draw count are each 1,048,576. <code>sampleCount</code> defaults to
1,024 and accepts 1–4,096. Each operand per pair supports at most 8 polygons, 16 rings and
256 vertices. Across all draws, each operand can replicate at most 1,048,576 rows at each
hierarchy level. Active buffers must also fit the device's storage binding limit.</p>
<p>Point means and line endpoints must be finite with component magnitudes at most 2^60.
Standard deviations and radii must be zero or in [2^-60, 2^60]. Distance point views and polygon
vertex views start at an eight-byte-aligned offset. Differences below the normal float32 range
can be unresolved. A positive-sigma polygon row is unresolved if
<code>max(abs(mean.x), abs(mean.y)) * 2^-23 > sigma / 64</code>. Translating the point and polygons to a
shared local origin can restore draw resolution.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUProbabilisticGeometry,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUProbabilisticGeometryOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> points</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> otherPoints</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standardDeviation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> otherStandardDeviation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> radii</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUProbabilisticGeometryOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUProbabilisticGeometry</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  points,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  standardDeviation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spatialContext: {coordinateSpace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'planar'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metric: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  predicate: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, otherPoints, otherStandardDeviation, radii},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>{/* lens:GPUProbabilisticGeometry */}</p>
<h4 id="polygon-vertex-uncertainty">Polygon vertex uncertainty</h4>
<p>Set <code>predicate.vertexUncertainty</code> on a planar <code>kind: 'polygon'</code> predicate with one operand.
Omit <code>predicate.intersection</code>. Vertex positions are means. Point error remains independent
of the vertex errors. Set the point standard deviation to zero for a fixed query.</p>
<table>
<thead>
<tr>
<th><code>vertexUncertainty.kind</code></th>
<th>Packed input</th>
<th>Sampling model</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>independent</code></td>
<td><code>standardDeviation</code> with one <code>float32x2</code> row <code>[sigmaX, sigmaY]</code> per vertex</td>
<td>Each coordinate of each vertex uses its own standard normal draw.</td>
</tr>
<tr>
<td><code>covariance-factor</code></td>
<td><code>covarianceFactor</code> with a <code>float32x2</code> row <code>[xLoading, yLoading]</code> at <code>vertex * factorCount + factor</code></td>
<td>Interleave the x and y loadings as rows of <code>L</code>. The displacement is <code>Lz</code> and the joint covariance is <code>LLᵀ</code>, where <code>z</code> is a vector of independent standard normal values. <code>factorCount</code> can be 1–16. Singular covariances and zero-variance coordinates are supported.</td>
</tr>
</tbody>
</table>
<p>For each sample ordinal, the covariance-factor route shares the same <code>z</code> across all vertex
rows, including across polygons and query pairs. Pair estimates can therefore be correlated.
Philox draws are reproducible for fixed input ordering, seed and scenario. Point errors use
slots 0 and 1, independent vertex errors use slots 2 and 3 keyed by flattened vertex row, and
covariance modes use slots 4 and higher. Layout, uncertainty kind and factor count are fixed
at construction. Buffer contents, including uncertainty values and seed/scenario, may change
between submissions.</p>
<p>The polygon limits above apply to both error models. These include 1–4,096 samples per pair
(default 1,024), at most 1,048,576 pairs, 1,048,576 pair draws, and 1,048,576 replicated rows per
hierarchy level. A pair supports up to 8 polygons, 16 rings and 256 vertices. Active input,
output and scratch bindings must fit the device's storage binding limit. Each vertex mean
component must be finite with absolute value at most 2^60. Deviations and absolute factor
loadings must be zero or in [2^-60, 2^60]. A moving coordinate is unresolved if
<code>abs(mean) * 2^-23 > marginalStandardDeviation / 64</code>. For a factor, the marginal standard
deviation is the Euclidean norm of that coordinate's loadings.</p>
<p>Supply <code>output.drawCounts</code> with at least one packed <code>uint32x3</code> row per pair on this route.
The row stores <code>[invalidCount, unresolvedCount, boundaryCount]</code>. The three counts are disjoint.
Omit this destination for the other routes.</p>
<ul>
<li>Invalid draws include malformed offset hierarchies, hierarchy work above the per-pair
limits, polygons without rings, rings with fewer than three vertices, invalid points or
vertex means, and invalid uncertainty values. A pair may have an empty polygon span. When
the batch has no vertices, its zero-row vertex inputs still require the specified layouts and
graph ownership. They stay unbound.</li>
<li>Unresolved draws include insufficient float32 spacing, an upstream uncertain classification,
and boundary contacts that the vertex-sampling route cannot certify. An upstream boundary
label requires a fixed query that coincides with a fixed vertex or lies on an axis-aligned
edge with a fixed normal coordinate. The endpoints must bracket the query after accounting
for their draw-rounding bounds. This check can withhold genuine contacts, including
non-axis-aligned edge contacts away from fixed vertices.</li>
<li><code>boundaryCount</code> counts draws with at least one certified component-ring contact, including
a contact inside the polygon union. Such a draw counts as contained. Rings close implicitly,
with even/odd fill within each polygon and union across polygons.</li>
</ul>
<p>Any invalid or unresolved draw sets the pair's validity to zero and writes NaN to its
probability and interval. <code>status.unresolvedCount</code> counts the pair once. A usable stochastic row
reports the hit fraction and <code>estimate ± sqrt(log(40) / (2 * sampleCount))</code> clipped to <code>[0, 1]</code>.
The interval covers binomial sampling error for that row. Float32 and finite-normal-sampler
errors are outside the interval. Usable rows with zero point and vertex uncertainty report a
point interval. The scalar <code>status.approximation</code> flags a nonempty polygon batch. Each
submission writes the active rows and preserves destination capacity beyond them.</p>
<h4 id="signed-polygon-area-and-delta-method-variance">Signed polygon area and delta-method variance</h4>
<p>Set <code>output.areaVariance</code> alongside <code>output.drawCounts</code> on the single-operand polygon route with
<code>predicate.vertexUncertainty</code>. Supply a <code>GPUProbabilisticGeometryAreaVarianceOutput</code> with packed
<code>float32</code> views <code>signedArea</code> and <code>variance</code> and a packed <code>uint32</code> view <code>validity</code>, each with at least
one row per aligned pair. Supply exactly one packed <code>uint32</code> row in each of
<code>output.areaVariance.status.approximation</code> and <code>output.areaVariance.status.unresolvedCount</code>.
Choose the port at construction. Updated vertices, hierarchy offsets and uncertainty values take
effect on the next submission. For local projected frames, use <code>local-lambert-equal-area</code> with
this port and <code>local-azimuthal-equidistant</code> for the route with the port omitted.</p>
<p>The signed shoelace sum closes each ring implicitly and evaluates area at the mean vertices.
Counterclockwise rings contribute positive area, and clockwise rings contribute negative area.
Use opposite winding for holes that should subtract. Overlapping rings and component polygons
contribute algebraically. The kernel accumulates exact products of the stored float32 coordinates
across rings and polygons before converting the final signed area to float32. <code>signedArea</code> uses
squared native coordinate units, and <code>variance</code> uses native coordinate units to the fourth power.</p>
<p>For vertex <code>i</code>, the gradient uses the preceding and following vertices in the same ring.
It is <code>gᵢ = ((y_next − y_prev) / 2, (x_prev − x_next) / 2)</code>. With independent axis errors,
the kernel sums <code>(gᵢₓ σᵢₓ)² + (gᵢᵧ σᵢᵧ)²</code> over vertices in float32. With a covariance factor
<code>L</code>, the variance is <code>‖Lᵀg‖²</code>. Each varying column sums exact signed products across all rings
and polygons. The projection is rounded to float32 before squaring, with subnormal projections
contributing zero. Identical loadings at every vertex represent a rigid translation and contribute
exactly zero. The computation uses the supplied factor directly.</p>
<p>Area validity is independent of point error and containment diagnostics. A valid empty polygon
span publishes zero area, zero variance and validity one. Malformed hierarchy offsets or a failed
producer completeness check withhold the whole area batch. A component polygon without rings, a
ring with fewer than three vertices, an invalid vertex or uncertainty value, or a per-pair limit
violation withholds its area row. Publication requires finite float32 area and variance. A nonzero
signed area with magnitude below <code>2^-126</code> before rounding also withholds the row. Each withheld
row writes two NaNs and validity zero. <code>approximation</code> is one for a submission with any pairs, and
<code>unresolvedCount</code> counts the withheld area rows. Both status words are zero for an empty batch.
The area pass writes only active output rows and uses the existing seeded containment route and
draw-count rules.</p>
<p>The existing polygon, draw and numeric input limits apply. Each pair can contain up to 8 polygons,
16 rings and 256 vertices. The vertex-error factor has 1–16 columns. The area pass uses two
transient float32 values per pair plus the valid-row reduction scratch. The area kernel for
nonempty vertex buffers uses 32 lanes per workgroup and seven storage bindings, with up to
3,904 bytes of workgroup memory at 16 factor columns. Device limits still apply.</p>
<p>The delta method reports first-order variance for a fixed ring topology. Higher-order variance,
shifts in expected area, topology-change probabilities and geodesic area are outside its scope.</p>
<h4 id="resident-capacity-polygon-inputs">Resident-capacity polygon inputs</h4>
<p>The <code>GPUProbabilisticGeometryPolygon.storage</code> default is <code>'compact'</code>, which requires the terminal
offsets to cover the supplied child allocations exactly. Use <code>'resident-capacity'</code> for
fixed-capacity producer views. The terminal pair offset gives the live polygon count, its polygon
offset gives the live ring count, and that ring offset gives the live vertex count. Each reachable
offset prefix starts at zero, is nondecreasing and stays within the allocation. The reachable
prefixes determine the geometry. If the operand supplies <code>status.complete</code>, use a packed one-row
<code>uint32</code> view. The operand is usable only when that word is one.</p>
<p>For block polygons from <code>GPUSpatialCrossValidation</code>, pass <code>geometry.featureOffsets</code> as
<code>geometryOffsets</code> and use the producer's other polygon views and <code>status.complete</code> directly.
Align point rows with feature slots and size the uncertainty views to the allocated vertex count.
Live counts can change between submissions. Resident capacity reserves one point, polygon and ring
slot per draw for classification. The copied polygon and ring row limits include those slots.</p>
<p>{/* parameters: GPUProbabilisticGeometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuprobabilisticgeometry-parameters"><code>GPUProbabilisticGeometry</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUProbabilisticGeometry</code>.</p>
<ul>
<li>Packer: <code>getGPUProbabilisticGeometryParameterValues(seed?, scenario?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>number</code>)</li>
<li><code>scenario</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpumeshsigneddistancefield"><code>GPUMeshSignedDistanceField</code></h2>
<p>For a welded or simplified mesh, spread
<code>getGPUIndexedMeshSignedDistanceInputs(graph, mesh, status, frame)</code> into the
contributor props. Import the resident mesh views into the consumer graph and
pass the resulting mesh port with the field's frame. The helper checks compatible
Cartesian frames, refuses lossy producer status and borrows the live vertex and
triangle prefixes from a fresh producer status snapshot.</p>
<p><code>GPUMeshSignedDistanceField</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> samples Euclidean
distance to indexed triangles on a dense Cartesian grid. Add it with
<code>graph.add(new GPUMeshSignedDistanceField(props))</code>. Supply packed <code>float32x3</code> positions,
<code>uint32x3</code> triangle indices, and one local coordinate frame with the same linear unit across
all axes. An explicit CRS must resolve to linear units or, when its unit is unknown, carry
a positive finite <code>frame.unit.metersPerUnit</code>. Use a local origin when world coordinates
are large.</p>
<p>Set <code>grid.dimensions</code> to <code>[width, height, depth]</code>. The index is
<code>x + width * (y + height * z)</code>. Pack the origin, positive axis spacings and <code>windingTolerance</code>
into seven <code>float32</code> words with <code>getGPUMeshSignedDistanceFieldParameterValues(settings)</code>.
For <code>lattice-point</code> sampling the origin is the first sample, and for <code>cell-center</code> sampling
the origin is the minimum cell corner. Placement rounds each packed origin-plus-spacing
expression once. Dimensions, placement mode, buffer layouts and tile budget are fixed at
construction. Rewrite packed parameters, positions or indices between encodings.</p>
<p>With a full traversal, a certified surface point publishes positive zero. Degenerate triangles
contribute their closed edges or point to distance and zero to winding. For cancellation-prone
face distances, the kernel uses the original-coordinate volume determinant and the projected
areas. An edge residual or underflow that rounds to zero without an exact surface hit leaves
the sample unresolved. Raw subnormal origin or tolerance words invalidate the frame. Nonzero
constructed coordinates below the normal float32 range invalidate the affected samples.</p>
<p>Elsewhere, <code>GPUWindingNumber</code> supplies signed winding, with outward-oriented faces contributing
positive winding. Winding above <code>0.5 + windingTolerance</code> gives negative distance and winding below
<code>0.5 - windingTolerance</code> gives positive distance. The inclusive band leaves sign unresolved and
retains the available unsigned magnitude. The tolerance defaults to 0.125 and accepts zero or
a positive normal float32 below 0.5. Open or flipped faces can affect the classification.
Topology and orientation remain the caller's responsibility. Float32 rounding can affect the
magnitudes and threshold decisions.</p>
<p>Provide one packed view per port and separate physical buffers for all writable views, disjoint
from the inputs. The grid-sized outputs are <code>distances</code>, <code>unsignedDistances</code> and <code>windingNumber</code>
(<code>float32</code>) and <code>validity</code> (<code>uint32</code>). <code>validity = 0</code> accompanies NaN signed distance. The winding
diagnostic is NaN on a detected surface or winding failure. Invalid placement or a malformed
processed triangle invalidates the affected magnitudes. Empty geometry publishes NaN distances,
zero winding on valid samples and zero signed validity.</p>
<p>The five <code>uint32</code> status views each have one row. <code>iterationCount</code> counts winding tiles.
<code>converged</code> requires full winding traversal and no indexed distance query that exhausted its
node budget. <code>iterationLimitReached</code> reports exhaustion of either budget. A short tile budget
withholds all signed samples and retains available prefix magnitudes and winding. In exact
arithmetic, a prefix magnitude is an upper bound on the full-mesh distance. <code>unresolvedCount</code>
counts missing signed samples, excluding valid placements on an empty mesh. <code>complete</code> is 1
when every signed sample is usable or the grid is valid and the mesh is empty.</p>
<p>The limits are 8,192 samples per axis, 65,536 samples total, 1,048,576 positions and 16,384
triangles. Coordinates are bounded by 2⁴⁰ per component. The <code>maximumIterations</code> budget
accepts 0–256 tiles of up to 64 triangles and defaults to 256. Each traversal may process at
most 16,777,216 sample/processed-triangle pairs. Device admission checks storage bindings
(including eight for publication), the grid dispatch, and reduction support for 256 lanes
and 3,072 bytes of workgroup storage before reserving scratch IDs.</p>
<p>{/* lens:GPUMeshSignedDistanceField */}</p>
<h3 id="gpumeshsigneddistancefieldoperation"><code>GPUMeshSignedDistanceFieldOperation</code></h3>
<p>Bind <code>grid.parameters</code>, <code>positions</code> and <code>triangles</code> by graph value name. The logical form lowers to
<code>GPUMeshSignedDistanceField</code> with the same settings and publishes four grid-sized planes and
five scalar status outputs. Give each output its own graph value.</p>
<h3 id="indexed-mesh-distance">Indexed mesh distance</h3>
<p>Set <code>distanceSearch: {}</code> at construction on <code>GPUMeshSignedDistanceField</code> or
<code>GPUMeshSignedDistanceFieldOperation</code> to index the unsigned distance search. Omitting the option
selects exhaustive triangle distance. The options type is <code>GPUMeshSignedDistanceFieldSearchOptions</code>.
Each encoding builds triangle bounding boxes and refits a complete binary <code>GPUBVH</code> over the prefix
selected by the top-level <code>maximumIterations</code> tile budget. Winding visits that prefix separately.</p>
<p>The distance traversal visits the child with the smaller lower bound first. A nonempty subtree is
pruned only when its downward-rounded box bound strictly exceeds an upward-rounded upper bound
from a tested triangle's vertex or the zero bound from a certified surface hit. Equal bounds remain
eligible. Surviving triangles use the same selected distance and exact surface predicates as the
exhaustive route, including for degenerate segments and points. Leaves follow input triangle order.
Spatial grouping can improve pruning. Overlapping boxes and loose vertex bounds can require a full
walk. The device must also accommodate the BVH scratch views and refit dispatch.</p>
<p><code>distanceSearch.maximumIterations</code> is a construction-time integer in <code>[0, 32767]</code>. It counts nodes
popped per sample, including pruned nodes, and defaults to a full tree budget. A sample that
exhausts this budget keeps its best available unsigned magnitude and publishes NaN signed distance
with <code>validity = 0</code>. A zero node budget with a nonempty triangle prefix yields no distance. Samples
whose distance walk finishes can still publish signed results if winding covers the full mesh and
the sign resolves or the sample is a certified surface point.</p>
<h3 id="numerical-compatibility-and-cancellation-recovery">Numerical compatibility and cancellation recovery</h3>
<p>The default <code>robustNumerics: false</code> preserves the original exhaustive triangle, segment and
winding-band formulas. Indexed search uses those formulas on the triangles it visits. In this mode,
face-side cancellation can produce a triangle distance below its geometric box bound, so pruning
can change the result.</p>
<p>Set <code>robustNumerics: true</code> at construction on either form to certify near-edge projected membership
using exact signs on the original packed coordinates and to recover cancellation-prone segment
residuals using the original-coordinate cross product. For packed <code>windingTolerance</code> values of 0.25
or greater, the lower side of the inclusive ambiguity band compares winding directly with the exact
float32 endpoint <code>0.5 - windingTolerance</code>. Both choices use the same winding accumulator and
diagnostic output. The numerical option applies with either distance route.</p>
<p>{/* parameters: GPUMeshSignedDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpumeshsigneddistancefield-parameters"><code>GPUMeshSignedDistanceField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMeshSignedDistanceField</code>.</p>
<ul>
<li>Packer: <code>getGPUMeshSignedDistanceFieldParameterValues(settings)</code>, writes <code>GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMeshSignedDistanceFieldParameterValues</code>:</p>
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
<td><code>origin</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>Position of sample (0,0,0) for lattice points, or the minimum corner for cell centers.</td>
</tr>
<tr>
<td><code>spacing</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>-</td>
</tr>
<tr>
<td><code>windingTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive half-width of the uncertain band around signed winding 0.5. Defaults to 0.125.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastermaskpolygonsimplification"><code>GPURasterMaskPolygonSimplification</code></h2>
<p>Import <code>GPURasterMaskPolygonSimplification</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Add <code>GPURasterMaskPolygons</code> to the graph, then add
<code>new GPURasterMaskPolygonSimplification({input: polygonizerOutput, parameters, output})</code> to the
same graph. Pack the Douglas–Peucker distance with
<code>getGPULineSimplificationParameterValues({tolerance})</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Use planar units matching the packed positions.
The input geometry, its status and the tolerance can change between submissions. Set the view
shapes, optional planar <code>spatialContext</code>, <code>simplifyBoundary</code>, <code>maximumIterations</code> and
<code>topologyPairCapacity</code> when constructing the contributor.</p>
<p>The adapter reads live counts on the GPU, drops the repeated closure vertex for the coverage
solver and supplies one coverage feature per source polygon, including its holes. Adjacent
polygons use the same vertex decisions on a shared arc, so they publish identical XY words
in opposite directions. Unshared boundaries stay fixed by default. Set <code>simplifyBoundary: true</code>
to let the solver simplify the tile perimeter or boundaries around no-data holes.</p>
<p>The output uses separate caller-owned buffers. It retains polygon order, <code>polygonClassValue</code>,
<code>sourceFeatureRows</code> and the original cell-derived area in <code>sourcePolygonArea</code>. The simplified
planar area may differ. <code>positions</code> contains interleaved float32 XY in explicitly closed rings.
Both <code>ringOffsets</code> and <code>polygonOffsets</code> include a terminal entry. Read the live geometry and
counts for <code>materializeGPURasterMaskPolygonsGeoArrow</code>, using the polygonizer's local origin.</p>
<p>Each side accepts up to 1,310,720 position rows and 262,144 ring and polygon rows, with one
additional offset per offset view. The Douglas–Peucker budget is 1–1,024 rounds and defaults
to 64. The topology solver has four repair rounds and a final check. Its pair capacity
defaults to <code>max(256, 4 * input.positions.length)</code>. Scratch and work are sized by capacity.
The device must allow eight storage bindings per shader stage and fit the views and scratch
within its storage-binding and allocation limits. Tiles are simplified independently.</p>
<p>The output keeps the longest prefix of whole polygons that fits the polygon, ring and
position capacities. <code>count</code>, <code>ringCount</code> and <code>vertexCount</code> describe the written prefix.
<code>requiredCount</code>, <code>requiredRingCount</code> and <code>requiredVertexCount</code> describe the selected geometry
available to this stage before its own truncation. Vertex counts include closure vertices.
<code>overflow</code> reports final-output loss. For incomplete source input, the adapter copies the
available prefix subject to its own output capacities, sets <code>inputIncomplete</code> and clears
<code>complete</code>. Read upstream required counts from the input status.</p>
<p>Zero tolerance copies the live source geometry words subject to output capacity. For positive
tolerance, each nonzero packed XY magnitude must lie in [2^-16, 2^22]. The original tile
geometry is selected outside that window or if the topology pair list overflows, in which case
<code>candidateOverflow</code> is set. The original is also selected if conflicts remain, contacts or
contact-delimited loops change, ring winding cannot be certified, or coincident shortcuts do
not cover the same original vertex words in opposite directions. A change to a ring that
revisits a point triggers the same fallback. <code>approximation</code> reports an accepted shortcut in
the written prefix. <code>complete</code> reports whole-tile coverage for the selected geometry.
<code>converged</code> and <code>iterationLimitReached</code> describe the line solve. A pass-through without a
solve writes 1 and 0 respectively. Each status field occupies one <code>uint32</code> row.</p>
<p>{/* lens:GPURasterMaskPolygonSimplification */}</p>
<p>{/* parameters: GPURasterMaskPolygonSimplification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastermaskpolygonsimplification-parameters"><code>GPURasterMaskPolygonSimplification</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURasterMaskPolygonSimplification</code>.</p>
<ul>
<li>Packer: <code>getGPULineSimplificationParameterValues(settings)</code>, writes <code>GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>tolerance</code>; other settings in the shared layout are ignored.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULineSimplificationParameterValues</code>:</p>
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
<td><code>tolerance</code></td>
<td><code>number</code></td>
<td>Finite, non-negative Douglas–Peucker distance in the units of the packed planar positions. Zero preserves the original live rings subject to output capacity.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpufootprintregularization"><code>GPUFootprintRegularization</code></h2>
<p>Add the regularizer after <code>GPURasterMaskPolygonSimplification</code> in the same graph. Use the
simplifier's whole output as <code>input</code>. Pass separate writable views for positions, per-polygon
change words and scalar status. Coordinates and distances use one planar frame. Each polygon
has one explicitly closed shell followed by its explicitly closed holes. Live offsets start at
zero, increase strictly within the live prefix and end at its ring or vertex count. The regularizer
borrows the ring and polygon offsets, class values, source rows, optional source IDs and
optional source area attribute by identity. The source area attribute is carried through
independently of the geometric area checks.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  addGPUPredictionReconciliationPolygonInput,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUFootprintRegularization,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUFootprintRegularizationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> simplifiedPolygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFootprintRegularizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'input'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFootprintRegularizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFootprintRegularizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> regularizer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFootprintRegularization</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: simplifiedPolygons,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(regularizer);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prediction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addGPUPredictionReconciliationPolygonInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'regularized-prediction'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  regularizer.polygons.status.count,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  regularizer.polygons</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>For the live reconciliation handoff, size the simplifier and regularizer for at most 16,384
polygon slots. The adapter checks <code>polygonOffsets.length - 1</code> during graph construction. The
regularizer alone accepts up to 1,310,720 position rows and 262,144 ring and polygon rows, with
one terminal entry per offset view. It requires seven storage bindings per shader stage and
declares at most 12 command nodes. Device storage-binding and allocation limits apply.
Shapes, view identities and spatial context are set at construction. The live prefix, coordinates,
upstream status and tolerances can change on each submission.</p>
<p>The length-weighted fourth moment of the shell's edge directions sets a common orthogonal
frame for the shell and holes. The operation fits lines through the weighted midpoints of
consecutive edges on each axis and intersects those lines to form corners. It scales each
ring around its candidate vertex mean to recover the original signed area. It checks the
rounded float32 result against directed edge angle, vertex displacement, unchanged winding,
per-ring and net footprint area, and simple boundaries with strictly contained, disjoint
holes. The angle check uses a conservative sine bound. The area check includes float32
error bounds for the ring fan sums and their combination. Small tolerances can leave too
little room for the rounding bound and select the original.</p>
<p>The operation keeps the original coordinate words for the entire footprint when a check
fails, including self-intersections, collapsed holes and excessive vertex movement. It
also keeps footprints that already share an orthogonal frame within float32 comparison
precision, those with an ambiguous dominant orientation, and those with more than 64
stored vertices including holes and closure rows. Fitting requires nonzero coordinate
magnitudes in [2⁻³², 2³⁰] and rounded edge directions within approximately 0.001 radians
of their fitted axis. A zero tolerance or invalid packed settings selects the original.
Each building is fitted independently. Shared walls between buildings can move independently.</p>
<p>The position view has the same capacity as the input. Position and <code>regularized</code> writes
cover only the live prefix. A <code>regularized</code> word is one when the footprint's coordinate
words changed. Writable buffers must be separate from all supplied input buffers, including
the simplifier's required counts and approximation word.</p>
<p>Each writable status field occupies one <code>uint32</code> row. <code>complete</code> certifies a usable live
layout with upstream <code>complete = 1</code>, <code>overflow = 0</code> and zero <code>inputIncomplete</code> when supplied.
A simplifier fallback carrying that final certificate remains eligible for fitting.
Candidate overflow and iteration diagnostics describe the simplification attempt. An incomplete
upstream result with usable ranges passes its live prefix through and sets <code>inputIncomplete</code>.
Malformed live counts or offsets withhold the entire prefix and publish zero live counts.
The resident <code>polygons.status</code> port aliases <code>requiredCount</code>, <code>requiredRingCount</code> and
<code>requiredVertexCount</code> to the corresponding published counts. This stage performs no capacity
truncation and writes zero <code>overflow</code>. <code>approximation</code> reports whether any footprint changed.</p>
<p>{/* lens:GPUFootprintRegularization */}</p>
<p>{/* parameters: GPUFootprintRegularization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpufootprintregularization-parameters"><code>GPUFootprintRegularization</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFootprintRegularization</code>.</p>
<ul>
<li>Packer: <code>getGPUFootprintRegularizationParameterValues({ angleTolerance, maximumDisplacement, areaTolerance = 0.001 })</code>, writes <code>GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFootprintRegularizationParameterValues({   angleTolerance,   maximumDisplacement,   areaTolerance = 0.001 })</code>:</p>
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
<td><code>angleTolerance</code></td>
<td><code>number</code></td>
<td>Maximum change in a directed edge's angle in radians, in [0, pi/4].</td>
</tr>
<tr>
<td><code>maximumDisplacement</code></td>
<td><code>number</code></td>
<td>Maximum vertex movement in planar coordinate units, in [0, 2^31].</td>
</tr>
<tr>
<td><code>areaTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative area change in [0, 1] for every ring and the filled footprint. Defaults to 0.001.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpupointcloudsection">GPUPointCloudSection</h2>
<p>Import <code>GPUPointCloudSection</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add it to a caller-owned command graph with <code>graph.add(producer)</code>.
Supply packed <code>float32x3</code> point positions and the packed <code>float32x2</code> vertices of one
polyline in the same local planar frame. The optional aligned <code>uint32</code> mask admits nonzero
rows. Write <code>[halfWidth]</code> with <code>getGPUPointCloudSectionParameterValues</code> into a caller-owned
float32 <code>GPUParameterBuffer</code> and pass its graph view as <code>parameters</code>. Input contents can
change on replay. View identities and lengths, mask presence, output and candidate capacities,
and spatial context are fixed at construction.</p>
<p>Each point is tested in XY against the nearest finite segment. For a segment from A to B,
the foot is <code>A + t × (B − A)</code>, where <code>t = clamp(dot(P − A, B − A) / dot(B − A, B − A), 0, 1)</code>.
The slab admits distances up to and including <code>halfWidth</code>, with round end caps and rounded
outer bends. Chainage adds <code>t</code> times the leg length to the cumulative length at A. Equal
distances prefer the earliest segment. Close candidates use exact squared-distance fractions
from the original XY coordinates to resolve their order.</p>
<p>A repeated vertex forms a zero-length segment with its start as the foot and zero signed
offset. For a nonzero leg, offset magnitude is the horizontal distance to the clamped foot.
The directed segment determines its sign from the original XY coordinates. Left is positive,
right is negative, and collinear extensions have zero signed offset. Chainage and offset use
native Euclidean units and are rounded to float32. Elevation is copied from Z in its original
units and datum.</p>
<p>Allocate the four output columns at the same capacity, with separate one-row <code>uint32</code> views
for <code>output.validity</code> and each status field. Use distinct destination buffers disjoint from the inputs. The live
prefix <code>[0, status.count)</code> is in ascending input row order, with zero-based source rows in
<code>output.ids</code>. <code>requiredCount</code> is the number of rows found before output truncation.
<code>overflow</code> flags output truncation. With <code>candidateOverflow = 1</code>, <code>requiredCount</code> is only a
lower bound and a returned row may have a second-best foot. Increase <code>candidateCapacity</code> for
candidate loss and the output column capacity for output truncation. <code>complete = 1</code> certifies
a valid frame with no candidate or output loss. An unusable alignment or half-width sets
<code>output.validity = 0</code> and produces an empty section. Masked rows, nonfinite XYZ and point XY outside
the supported range are excluded.</p>
<p>Limits are 0–1,048,576 points and output rows, 2–4096 alignment vertices, and 1–8,388,608
bounding-box candidates. XY must be within ±2^40 and <code>halfWidth</code> must be in [0, 2^62].
A nonzero alignment leg needs at least one component step of at least 2^-63 for a normal
squared leg length in the chainage prefix. Use a local origin and a scale where meaningful
lengths resolve in float32. Device storage-binding and allocation limits also apply.</p>
<p>The bent-alignment fixture uses hand-derived PDAL crop rows and a host projection. It treats
the section's inclusive circular boundary separately because the PDAL circle predicate is
strict. Independent PDAL capture and computation lens coverage are pending.</p>
<p>{/* lens:GPUPointCloudSection */}</p>
<p>{/* parameters: GPUPointCloudSection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupointcloudsection-parameters"><code>GPUPointCloudSection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPointCloudSection</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudSectionParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudSectionParameterValues</code>:</p>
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
<td><code>halfWidth</code></td>
<td><code>number</code></td>
<td>Inclusive horizontal distance from the finite alignment, in native position units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputilefeaturemerge"><code>GPUTileFeatureMerge</code></h2>
<p>{/* lens:GPUTileFeatureMerge */}</p>
<p>Use <code>TileFeatureMergePlan</code> to normalize decoded Polygon and MultiPolygon features and their
declared tile cores into one planar frame. The plan removes tile-buffer geometry by clipping to
the normalized cores and groups retained fragments by stable provider, layer and feature ID.
<code>GPUTileFeatureMerge</code> dissolves one group with the planar overlay's even-odd fill rule. The caller
selects and loads the tiles, handles missing tile responses, and supplies valid XY polygon rings
and compatible core bounds.</p>
<h3 id="decoded-tiles-and-identity">Decoded tiles and identity</h3>
<p>Pass a decoded feature array or GeoJSON table as <code>tiles[].data</code>. For loader-local output from
<code>MVTSource</code> or <code>PMTilesSource</code>, supply the full MVT options bag
<code>{mvt: {shape: 'geojson-table', coordinates: 'local', layerProperty: 'layerName'}}</code> in
<code>core.loadOptions</code>. Use <code>coordinates: 'planar'</code> on the plan tile, its actual local core bounds,
and an axis-aligned scale and translation into the common planar frame. A negative scale can
convert downward tile Y. For decoded longitude/latitude, use <code>coordinates: 'wgs84'</code> and degree
core bounds at most 360 degrees wide, with latitudes strictly between −90 and 90 degrees.
Longitudes must be consistently unwrapped across the batch. Supply each tile's correct
<code>tileIndex</code> when overriding the loader options for a WGS84 decode. The plan projects to Web
Mercator metres before planar clipping. The optional transform maps projected features and
cores to the common frame, for example relative to a nearby origin. Declare that normalized
frame in <code>spatialContext</code>.</p>
<p>Scope a provider key to one comparable dataset and revision. The layer property defaults to
<code>layerName</code>. Set a tile's <code>featureIdIsStable: true</code> only if its provider guarantees top-level ID
stability across tiles in the layer. Alternatively, select a guaranteed stable property with
<code>featureIdProperty</code> on the plan. That property takes precedence over the top-level ID. Supported
IDs are nonblank strings and safe integers. Pass exact decimal strings for uint64 IDs beyond
JavaScript's safe integer range. Missing layers or IDs and untrusted top-level IDs give each
admitted fragment its own group with null identity. The group records the original feature row
within each tile, including admitted coincident duplicates. Non-area features and features
without a retained clipped shell are omitted.</p>
<h3 id="construction-and-materialization">Construction and materialization</h3>
<p>Supply the plan, a zero-based <code>groupIndex</code>, the overlay's intersection and noded-segment
<code>capacity</code>, and caller-owned <code>output</code> views. The output contains packed float32 XY polygon
geometry, selected boundary segments and scalar overlay status. The polygon offset views
share one ring capacity and each status view is exactly one uint32 row. Optional
<code>featureSources</code> reports representative overlay boundary ownership. Use the plan and
materialized <code>features</code> sidecar for group-wide lineage.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTileFeatureMerge,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  materializeTileFeatureMerge,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTileFeatureMergeProps,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> MaterializeTileFeatureMergeOptions</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  prepareGeoArrowGeometryPort,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  TileFeatureMergePlan,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> TileFeatureMergePlanProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tiles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TileFeatureMergePlanProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'tiles'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> spatialContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TileFeatureMergePlanProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spatialContext'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> allocateOverlayOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  groupIndex</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTileFeatureMergeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'capacity'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> resolveBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> MaterializeTileFeatureMergeOptions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'resolveBuffer'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TileFeatureMergePlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({tiles, spatialContext, vertexTolerance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> merges</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> plan.groups.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">_</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">groupIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> merge</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTileFeatureMerge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    plan, groupIndex, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">allocateOverlayOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(groupIndex)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(merge);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> merge;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> merged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> materializeTileFeatureMerge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(plan, {merges, resolveBuffer});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (merged.status.complete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(merged.features, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">feature</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> feature.groupIndex);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reference</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGeoArrowGeometryPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(merged.table, {sourceIds});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Use merged.spatialContext for the reference and keep merged.features for lineage.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Pass one submitted producer per planned group. Resolve every output destination to its
actual physical buffer for that submission, and keep all output ranges disjoint and live
through the read. The caller retires compiled graphs before destroying merge instances
and output buffers. The producer owns its immutable input uploads.</p>
<p>Raw overlay counts are polygon counts within each group. Explicit materialization assembles
all parts and holes into one native GeoArrow MultiPolygon row per nonempty group with complete
overlay geometry, in first-admitted identity order. The row-aligned <code>features</code> sidecar includes
the group index, identity and source rows. <code>status.count</code> counts emitted rows. Either overlay
overflow flag withholds the group's geometry while retaining its flags. The plan remains
available for lineage on withheld groups. <code>status.unresolvedCount</code> includes each admitted
unkeyed fragment, even if its group collapses on the snap grid or is withheld.</p>
<h3 id="limits-and-completeness">Limits and completeness</h3>
<ul>
<li>One plan accepts up to 4,096 tiles, 16,384 decoded features, 262,144 decoded ring positions
and 262,144 positions after clipping. Each group inherits the overlay's noding, device and
caller-owned destination limits. Its command-node estimate counts face-labelling and
ring-assembly pointer jumps and reserves 8,192 nodes for other overlay stages. Schedule many
groups in bounded graph batches.</li>
<li><code>vertexTolerance</code> is a power-of-two snap cell between 2⁻¹⁰⁰ and 2⁷⁰ in normalized units.
Clipped normalized coordinates must be within 2²¹ cells of zero on each axis. Buffered
normalized coordinates and core bounds must be within 2²⁴ cells of zero.</li>
<li>Clipped coordinates round half-up in binary64 before float32 upload. The grid can move
vertices or collapse narrow features. Overlay snap rounding can reroute an oblique edge
through an off-segment hot pixel, including an uncut ring with on-grid vertices. The plan
flags snap movement or any unverified oblique edge as <code>approximation</code>.</li>
<li><code>status.complete</code> is zero when <code>overflow</code>, <code>candidateOverflow</code>, <code>approximation</code> or
<code>unresolvedCount</code> is nonzero. A complete result covers the supplied cores under the declared
grid policy. Exact oblique seam reconstruction and general identity inference remain open.</li>
</ul>`};export{e as default};