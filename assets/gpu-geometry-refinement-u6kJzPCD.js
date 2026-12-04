var e={slug:`api/gpu-geometry-refinement`,title:`GPU geometry refinement`,html:`<h1 id="gpu-geometry-refinement">GPU geometry refinement</h1>
<p>The contributors in <code>@luma-contributors/analysis/gpu-spatial-analysis</code> add bounded geometry
processing to caller-owned <code>GPUCommandGraph</code> buffers. They return command nodes;
they never submit, read back or run a CPU geometry fallback. All geometric
measurements use planar coordinates. Use a local coordinate frame for numerical
stability. Output capacities and compile-time budgets belong to the caller.</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Input and output contract</th>
<th>Limits and status</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUNormalizePolygons</code></td>
<td>Four-level polygon layout → canonical coordinates, ring offsets and polygon offsets. Reuse input feature offsets. Shells become clockwise, holes counterclockwise; rings start at their smallest vertex; holes and parts sort descending.</td>
<td>Finite inputs, valid offsets. Feature order, empty parts, repeated vertices and closure conventions are preserved. Use <code>GPUNormalizeGeometry</code> for mixed collections and line/point normalization.</td>
</tr>
<tr>
<td><code>GPUCanonicalPolygonEquality</code></td>
<td>Pair corresponding normalized features; compare structure and coordinates without hashes. Absolute <code>tolerance</code> uses <code>toleranceMetric: 'per-coordinate'</code> by default; <code>'euclidean'</code> is also supported.</td>
<td>Output 1 equal, 0 unequal, 2 nonfinite. Canonical structure and closure must agree.</td>
</tr>
<tr>
<td><code>GPUSubdividePolygons</code></td>
<td>Triangulate polygon interiors, then merge adjacent triangles into convex pieces of at most <code>maximumVertices</code> (3–128). A piece occupies a fixed block of that many position slots.</td>
<td><code>pieces</code> rows are <code>[vertexCount, sourceFeature, sourcePolygon, sourceSeedTriangle]</code>; <code>status</code> is <code>[written, required, capacityOverflow, invalidPolygonCount]</code>. Holes remain excluded from the piece union. Rectilinear leaf offsets and the required piece total saturate at <code>0xffffffff</code>; capacity overflow preserves the output prefix. <code>method: 'rectilinear'</code> uses a bounded GPU queue to split convex seeds by axis-aligned clips (minimum limit 4). Bit 31 of the final status word reports incomplete splitting. The seed decomposition and piece ordering differ from PostGIS; the union and per-piece vertex bound are the comparison contracts.</td>
</tr>
<tr>
<td><code>GPULinePrecisionReduction</code></td>
<td>Grid-round lines, remove successive repeats, preserve source line slots.</td>
<td><code>valid-output</code> drops collapsed lines; <code>keep-collapsed</code> retains two equal endpoints for collapsed input lines. Per-line status 0 regular/empty, 1 dropped collapse, 2 kept collapse, 3 nonfinite. Output position capacity must cover the input length.</td>
</tr>
<tr>
<td><code>GPUPolygonPrecisionReduction</code></td>
<td>Materialize ring closures, hot-pixel node boundaries and reconstruct even-odd polygon faces. Reuses bounded polygonization geometry, provenance and remnant diagnostics.</td>
<td>Any positive finite float32 <code>gridSize</code>; <code>lattice = [originX, originY, actualStep, 0]</code> may report a larger step for large extents. Both collapse modes drop collapsed polygons. The topology operates in grid-normalized units and converts coordinates, provenance endpoints and the actual lattice back to input units. At all three status levels, <code>uncertainCount</code> is the optional predicate counter; <code>invalidCount</code>, <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>approximation</code> are refused because the topology pipeline does not publish them. Omit those fields and inspect <code>candidateOverflow</code> and <code>uncertainCount</code> for incomplete input. Intermediate <code>nodedSegments.status</code> and <code>directedEdges.status</code> accept <code>requiredCount</code> for segment/edge demand and reject <code>requiredRingCount</code>, including inherited destinations. Only <code>output.status.requiredRingCount</code> reports final ring demand. Empty rings do not contribute lattice candidates or loss. Both precision routes certify half-up cells from original float32 coordinates and the grid step, including negative half ties; already divided coordinates are not used to decide a tie. Polygon cells from 2^23 publish the certified integer when the half boundary is not representable; line precision returns an input that is already an exact grid multiple unchanged from 2^24 cells (other inputs there keep the uncertified quotient candidate).</td>
</tr>
<tr>
<td><code>GPUSegmentSnap</code></td>
<td>Snap endpoints to nearest references, then insert nearby unique references in segment projection order. Equal-distance ties choose the first reference row.</td>
<td>Fixed <code>maximumVerticesPerLine</code> blocks; <code>counts</code> are <code>[written, required, overflow, nonfinite]</code>. Optional <code>issueCode</code> bits report collapse (1), nonfinite input (2) and incomplete capacity or candidates (4); decode with <code>decodeGPUSegmentSnapIssueCode</code> or <code>GPU_SEGMENT_SNAP_ISSUE</code>. Optional <code>validity</code> is 1 only when no issue is present. Empty lines are usable; self-crossing lines remain usable. Inclusive planar tolerance. GEOS safety heuristics are not implemented and topology validity is not certified.</td>
</tr>
<tr>
<td><code>GPULineLoopRemoval</code></td>
<td>Exact-predicate noding followed by chronological loop erasure for open curves, including prepared raw offsets. Direction, source line IDs through the offset layout, and original edge IDs are retained.</td>
<td><code>status</code> is <code>[writtenVertices, requiredVertices, outputOverflow, incompleteNoding]</code>. Whole lines that exceed remaining output capacity are omitted. Use <code>GPUOffsetCurveComponents</code> for distance-band clipping and multipart component selection.</td>
</tr>
<tr>
<td><code>GPURatioConcaveHull</code></td>
<td>Delaunay border erosion using <code>minimumEdge + ratio * (maximumEdge - minimumEdge)</code>, independent of alpha-complex circumradius. Erosion runs in parallel rounds (each round removes every removable border triangle that is the largest around its three vertices), so the hull is a valid erosion hull for the ratio but not the largest-first sequence of GEOS <code>ConcaveHull</code>: it can keep different triangles than <code>shapely.concave_hull</code>. Optional interior erosion seeds holes.</td>
<td>Uses the same masked triangle/boundary-edge shape as <code>GPUConcaveHull</code>. <code>converged</code> covers tessellation and erosion budget. Ratio 1 yields the convex area hull. Point/collinear sets have no area boundary.</td>
</tr>
<tr>
<td><code>GPUMaximumInscribedCircle</code></td>
<td>Per-feature best-first search returns <code>(centerX, centerY, radius, remainingSearchError)</code>, nearest boundary witness, and status. Holes and multipart boundaries use even-odd fill.</td>
<td>0 tolerance success, 1 cell/iteration exhaustion, 2 empty, 3 nonfinite. The remaining bound includes all unresolved cells. It bounds geometric search discretization, <strong>not floating-point roundoff</strong>; this is not an interval-arithmetic certificate.</td>
</tr>
<tr>
<td><code>GPUConvexStraightSkeleton</code></td>
<td>Parallel edge wavefronts return skeleton arcs, original bounding edge IDs, and an inward polygon offset at <code>offsetDistance</code>. Simultaneous rectangle collapses produce a terminal ridge.</td>
<td>Strictly convex simple polygons, up to 64 vertices. The GPU contributor and CPU twin accept one optional closing vertex and reject any remaining repeated vertex. Status <code>[writtenArcs, requiredArcs, offsetVertices, flags]</code>: unsupported 1, capacity 2, budget 4, numerical 8. Holes, nonconvex split events and collinear corners remain unsupported.</td>
</tr>
<tr>
<td><code>GPUNormalizeGeometry</code></td>
<td>Postorder tree with point, line, ring, polygon, multi and collection nodes; stable source IDs remain in the input node table. Normalize leaf direction/winding and sort children by GEOS type, coordinate count and coordinates.</td>
<td>Nesting at most 64; empty nodes remain explicit. Status per node: 0 success, 1 nonfinite leaf, 2 invalid structure/range/depth, uncertain orientation or invalid child. Leaf position ranges must be disjoint.</td>
</tr>
<tr>
<td><code>GPUCanonicalGeometryEquality</code></td>
<td>Compare pairs of successful normalized tree roots with absolute <code>tolerance</code> and <code>toleranceMetric</code> set to <code>'per-coordinate'</code> or <code>'euclidean'</code> (default <code>'per-coordinate'</code>).</td>
<td>1 equal, 0 unequal, 2 invalid structure/nonfinite. Geometry structure matters; source IDs do not participate.</td>
</tr>
<tr>
<td><code>GPUOffsetCurveComponents</code></td>
<td>Node prepared raw offsets, analytically split against source segment distance bands, reject covered and collapsed fragments, then assemble directed multipart curves.</td>
<td><code>original</code> and <code>raw</code> have aligned source line order/direction. <code>rowsPerVertex</code> maps join padding to original source edges. Status rows: <code>[writtenComponents,writtenVertices,requiredComponents,requiredVertices]</code>, <code>[overflow,incompleteNoding,iterationLimitReached,0]</code>. Only complete components are published.</td>
</tr>
<tr>
<td><code>GPUVectorStraightSkeleton</code></td>
<td>Linked wavefronts process edge collapse, reflex split, hole merge, collinear motion and simultaneous terminal ridges. Return skeleton arcs and original bounding edge IDs, plus linked inward-offset loops.</td>
<td>Valid planar polygons with holes; maximum 1024 original vertices and 4096 events per polygon. Status <code>[writtenArcs,requiredArcs,activeOffsetVertices,flags]</code>: input 1, capacity 2, work 4, numerical 8. <code>eventTolerance</code> controls float32 event grouping.</td>
</tr>
</tbody>
</table>
<p>For polygon precision, <code>output.nodedSegments.sourceEdgeIds</code> identifies the original input
position row at the start of each edge, including the last distinct vertex of an implicitly
closed ring. Materializing closures and removing unused input padding preserve those identities.
For a nonbinary precision step, normalization compares the stored float32 coordinate against
the exact half-grid boundary before rounding, so division roundoff cannot collapse a surviving
face by moving an original vertex across that boundary. Lattice sizing uses unperturbed bounds;
the half-grid correction applies only to snapping, after the actual lattice step is selected.
Precision props and nested input/output records are captured at construction. Replacing a member
on the caller's records later does not redirect the validated graph views. Frame metadata getters
are read once and nested origin, area-of-use and unit values are copied. Final polygon status
refuses <code>requiredCount</code>; use <code>requiredRingCount</code> for ring capacity.
Precision polygonization recursively peels degree-one fringes as dangles. Internal edges exposed
by peeling are dangles too; cut edges are the bridges that remain after that pruning.
Diagnostics count noded source-segment occurrences, including repeated traversals: a three-edge chain
traversed out and back contributes six dangles and zero cuts. A bridge between two square loops
traversed in both directions contributes two cut occurrences. <code>closedRingCount</code> likewise counts
source segments belonging to bounded polygon faces, rather than the number of rings.
For one isolated square, <code>closedRingCount</code> is four source edges, final <code>count</code> is one polygon
feature, and <code>requiredRingCount</code> is two directed walks (bounded interior and exterior).</p>
<p>CPU skeletons honor explicitly supplied iteration/event budgets after offset capture and before
arc emission: zero work can retain an early offset snapshot while reporting <code>[0,0,offsetCount,4]</code>.
The CPU circle search honors explicit iteration and cell budgets before subdivision, retains its
last-vertex fallback if the bounds-center seed has not improved it, and reports status 1 with the
remaining search bound at exhaustion. The CPU ratio hull counts triangle removals, including a
whole simultaneous round or none; exhausted work leaves the current mesh with <code>converged=0</code>.
An explicit zero removal budget can still report <code>converged=1</code> when no eligible removal exists:
a three-site simplex must retain its sole triangle, and a collinear set has no triangle to erode.
For sites <code>(0,0),(6,0),(0,4),(1,1)</code> at ratio zero, the unique longest exterior edge is
between sites 1 and 2. Budget zero keeps all three Delaunay triangles with <code>converged=0</code>;
budget one invalidates triangle <code>{1,2,3}</code>, retains <code>{0,1,3}</code> and <code>{0,2,3}</code>, and converges.
Circle cell capacities 1–3 can hold the root but cannot subdivide it; when the root remains
unresolved they report status 1 and retain its error bound. CPU execution and GPU operation
lowering capture work options at construction; mutating the caller's budget later has no effect.
Pure CPU functions remain uncapped when their corresponding optional work limits are omitted.</p>
<h2 id="composition">Composition</h2>
<p><strong>Breaking (2026-11-17):</strong> segment snap's former diagnostic <code>output.validity</code> is now
<code>output.issueCode</code>; <code>output.validity</code> has nonzero-usable semantics. The contributor, GPU operation
and CPU twin share both ports. <code>computeSegmentSnapOnCPU</code> returns both arrays.
The third <code>counts</code> word is final vertex-capacity overflow only (<code>required > maximumVerticesPerLine</code>).
Candidate exhaustion alone leaves it zero; <code>status.candidateOverflow</code> reports the candidate loss,
while <code>issueCode</code> bit 4 and <code>validity = 0</code> identify suppressed incomplete lines. Growing the vertex
output cannot repair a candidate budget. Conversely, final vertex truncation sets the third word
even when every candidate fits.
When grid suppression is possible, construction requires at least one per-line signal:
<code>output.validity</code>, <code>output.issueCode</code>, or <code>output.status.candidateOverflow</code> (the legacy alias is
also accepted). This applies to the contributor and both operation forms. Suppression is possible
when input positions are nonempty, reference count exceeds <code>candidateCapacity</code>, and either policy
is <code>incomplete</code> or the exhaustive work bound is exceeded. Required outputs alone remain sufficient
for empty input, a list that can hold all references, guaranteed bounded fallback, or explicit
brute force. Policy, input references and nested output/status maps are captured at construction;
later caller mutations do not change the declared operation.
Nonfinite query lines have no candidate search: their <code>candidateOverflow</code> is zero, their
<code>issueCode</code> includes nonfinite (2), and their usability is zero. All output views are retained at
construction; replacing the caller's output map does not redirect later stages. Disjoint aligned
counts and diagnostic views may share a buffer; the publication pass uses compatible read-write
storage bindings for that layout.</p>
<p>Normalize each operand before canonical equality; structural equality requires the
same representation and precision. To compare geometry after precision reduction,
check topology status, normalize the reconstructed outputs and then compare them.
Both canonical equality contributors accept <code>toleranceMetric: 'per-coordinate' | 'euclidean'</code>;
unknown strings reject at construction. The existing default, <code>'per-coordinate'</code>, requires each
absolute XY difference to be at most <code>tolerance</code>. <code>'euclidean'</code> requires the planar distance of
each corresponding XY pair to be at most <code>tolerance</code>, matching the metric of
<code>GPUGeometryPredicates</code>'s <code>equalsExact</code> comparison. Tolerance has the same unit as the planar
positions. At tolerance 1, displacement <code>(0.75, 0.75)</code> passes per-coordinate comparison but
fails Euclidean comparison because <code>sqrt(0.75² + 0.75²) ≈ 1.06066</code>. Choose the metric explicitly
when switching between normalization-based equality and <code>equalsExact</code>; normalization and the
distance metric are independent choices. This option leaves the existing output codes unchanged.
Tree ring winding uses the shared exact extreme-vertex orientation predicate,
avoiding float32 signed-area cancellation after large translations. An uncertain
predicate result propagates invalid status to the containing geometry.
A zero polygon count with overflow set is incomplete work, not an empty geometry.</p>
<p>Subdivision metadata preserves both feature and polygon identity. Join each piece
against the query set, map results back to <code>sourceFeature</code>, and deduplicate feature
pairs. Unused fixed position slots are padding and must never be interpreted as
vertices. Successful piece unions reconstruct successful source triangulations;
failed polygons are explicitly counted.</p>
<p><code>GPULineLoopRemoval</code> consumes explicit open curves. To use it after <code>GPUOffsetCurve</code>,
scale the input line offsets by <code>getGPUOffsetCurveRowsPerVertex</code> and pass the raw
output positions. Repeated join padding is removed during noding/traversal. For complete offset selection, pass the raw curve and original line to
<code>GPUOffsetCurveComponents</code>, including the signed distance and an absolute tolerance
covering round-join chord error. Mitre, bevel and round joins have direct reference
fixtures for both signs, inner corners, self-crossings and multipart results.</p>
<p>Loop removal accepts <code>lines.featureOffsets</code> and optional <code>output.featureOffsets</code>; logical
features retain the same part rows, including erased or capacity-dropped empty parts. Loop
erasure restarts at each part and never connects disconnected parts. Both operation forms accept
the same ports and require <code>featureCount</code> with input feature offsets. With ungrouped input they
infer an optional output identity hierarchy from <code>lineCount</code>; the direct CPU function requests
the same hierarchy with <code>includeFeatureOffsets: true</code>. The CPU function accepts optional
<code>featureOffsets</code> and an optional <code>intersectionCapacity</code>: an explicit pair budget binds exact CPU
noding too. Exhausting it suppresses CPU geometry and sets status word 4 (incomplete noding) to 1;
the GPU can retain an incomplete prefix with the same flag. Omitting the CPU budget is uncapped.</p>
<p>Terminal-only ungrouped input <code>lineOffsets=[0]</code> with zero positions is also accepted by the
direct CPU loop-removal function, returning offsets <code>[0]</code> and all-zero status. Track similarity
still requires at least one ungrouped part. With grouping, both offset arrays must start at zero;
the terminal feature offset selects the active part prefix, and capacity padding must repeat its
terminal vertex offset. Both CPU consumers reject nonzero grouped starts or nonconstant padding.</p>
<p><code>GPUBufferSurface</code> accepts multiline <code>geometry.featureOffsets</code>. Each part generates its own
two-sided stroke and caps, then the existing dissolve unions all strokes. Grouping preserves
logical feature ownership in boundary provenance and optional representative <code>featureSources</code>;
part rows and stable caller IDs are not substituted for feature rows. An empty input feature
contributes no boundary. Empty parts and parts stored with only one vertex reserve no logical
raw-boundary rows, so they cannot change the snap lattice of another part. A stored line with at
least two finite vertices that deduplicates to one point retains its square or round cap at a
positive distance; a flat cap has zero area. Nonfinite ring-owned or line-owned vertices set both candidate
overflow flags before compaction, even if deduplication removes them or their part has no stroke.
Unused leading/trailing position padding is not input and does not set this flag. Correcting the
owned coordinates clears the flag on the next submission. Dissolved output polygons still follow
the existing union semantics and can combine several input features; inspect the mixed-provenance flag when needed.
Buffer <code>status.ringCount</code> and <code>requiredRingCount</code> count assembled shells plus holes. Two
disconnected rectangle strokes without holes therefore write and require two rings, even though
a polygonize face-cycle inventory can also include exterior cycles.</p>
<p>For buffer boundaries, <code>sourceFeatureIds</code> publishes caller feature IDs (logical rows when no
IDs are supplied); optional <code>sourceFeatureRows</code> retains the logical row. Representative
<code>featureSources.sourceRows</code> remains a row, independent of caller IDs. The buffer adapts the
overlay's internal row provenance without changing the overlay contributor's public port.</p>
<p><code>GPUOffsetCurveComponents</code>, its GPU operation and CPU twin accept optional <code>featureOffsets</code>
on both <code>original</code> and <code>raw</code>. Both arrays must encode identical feature-to-line-part grouping,
including empty features; raw and original parts stay aligned. As in GEOS, each part is offset
independently. Component metadata is <code>[firstVertex, vertexCount, sourceLine, sourceFeature]</code>:
<code>sourceLine</code> is the input part row and <code>sourceFeature</code> is its logical feature row. Without
<code>featureOffsets</code> the fourth word remains 0. Output capacities and completeness status continue
to count components and vertices, so multiple components may belong to one feature.</p>
<p>Offset components use shared endpoint coordinates for duplicate/reversed-fragment
cancellation and component chaining in both the GPU contributor and CPU twin. Both
coordinates must compare equal; proximity alone never establishes connectivity. Clipping
copies stored noded endpoints at cut parameters <code>0</code> and <code>1</code> instead of recomputing them.
The GPU materializes each interior cut coordinate once and shares it between adjacent
fragments. Accepted nonzero intervals are retained even below <code>1e-7</code> of a segment's length;
discarding those intervals could leave numerical gaps in a continuous component.
Circle cuts store their geometric intersection directly, rather than reconstructing it
from a rounded parameter. In particular, this keeps tangent endpoints identical on
reversed traversals. Equal cut parameters share one stored coordinate.
This preserves tiny shared endpoints of long edges, keeps narrow hairpins distinct,
and prevents chaining across intervals removed by clipping. Endpoint matching uses no
distance tolerance or coordinate-unit floor; the distance-band <code>tolerance</code> applies only
to fragment selection. Exactly reversed spurs still cancel. Float32 representation and
clipping roundoff still limit numerical precision.
Circle intersections use along-segment and perpendicular distances to avoid subtracting
large nearly equal squared quantities at tangencies. Outer joins omit cuts from the two
source edges exempted by their distance test. GPU outward probes also account for float32
coordinate spacing, so a probe can move at projected-coordinate magnitudes; this probe
step does not affect endpoint matching.
An interval that passes the distance-band test and is no longer than the outward probe
is retained: that probe cannot resolve the interval's local two-sided coverage. This
preserves the actual tiny connecting segment instead of joining distinct endpoints by
proximity. Reversed coincident fragments are still removed by endpoint identity.
Near a distance-band tangency, float32 clipping can insert extra collinear subdivision
vertices compared with the float64 CPU twin. Those vertices preserve the directed curve
and source-edge provenance; a minimal vertex count is not guaranteed.</p>
<p><code>GPUMaximumInscribedCircle</code> stores its live cells in graph-owned scratch storage,
using <code>featureCount * cellCapacity * 16</code> bytes. The search supports up to 4096 live
cells per feature and 65536 splits; insufficient capacity or work reports the
unresolved geometric error.</p>
<h3 id="circle-outputs-and-coordinate-precision">Circle outputs and coordinate precision</h3>
<p><code>circles</code> has one float32 row <code>[centerX, centerY, radius, remainingSearchError]</code> per source
feature; <code>witnesses</code> has one XY boundary point and <code>status</code> one code in the same feature domain.
Coordinates, radius and error use the input planar unit. The fourth component bounds unresolved
geometric search work, not the precision of the published center, witness or radius. Increasing
cell capacity or decreasing tolerance cannot create a float32 coordinate between adjacent values.</p>
<p>Import <code>CPUMaximumInscribedCircleOperationProps</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to type the CPU graph operation's constructor input.</p>
<p>The CPU twin recomputes boundary clearance and its nearest witness at the published float32
center, using that clearance as the radius. For a square with corner <code>(1048576,1048576)</code> and side
<code>0.125</code>, the true center is <code>(1048576.0625,1048576.0625)</code> and true radius <code>0.0625</code>. No float32
center lies strictly inside that square: coordinate spacing is <code>0.125</code>. At tolerance <code>0.000002</code>,
the CPU result is <code>circles = [1048576, 1048576, 0, 0]</code>, <code>publishedCenterClearance = [0]</code>,
<code>precisionLimited = [1]</code> and legacy <code>status = [0]</code>. The published center is a boundary corner,
so its radius is zero. The fourth component is zero because the geometric search has no unresolved
work; publication loss does not become search error. This corrects the earlier positive radius
at a rounded boundary center and can reduce a caller's returned radius.</p>
<p>If rounding places a searched interior center outside the polygon, the CPU twin falls back to
a representable source boundary vertex and recomputes clearance there, yielding radius zero.
Its additive per-feature <code>precisionLimited</code> word reports reduced clearance from center publication
or loss of absolute-witness precision. The legacy codes remain 0 (search completed), 1 (search
budget or resolution limit), 2 (empty) and 3 (nonfinite input); status 0 alone does not certify
that the published center remains strictly interior.</p>
<p>The CPU result returns <code>witnessOffsets</code>, one float32 XY row per feature: nearest boundary witness minus the published center, in the input position unit. Raw GPU and named CPU/GPU circle forms accept optional <code>publishedCenterClearance</code> (float32), <code>precisionLimited</code> (uint32) and <code>witnessOffsets</code> (float32x2), all in the feature row domain. Clearance and witness are evaluated at the actual written float32 center; an exterior rounded center falls back to a representable source boundary vertex. Empty/nonfinite rows have NaN clearance/relative witness and precision flag 0. Use relative offsets when the absolute witness rounds onto the center; subtracting the already rounded absolute witness cannot recover that displacement. GPU search runs in a local frame and retains its cell-search bound in component four; CPU additionally caps bounds by half the shorter envelope side, so the two search-error values need not agree.</p>
<p>GPU <code>precisionLimited</code> is also 1 when the stored witness on an oblique edge is not certified,
by exact integer arithmetic, as that edge's closest point to the stored center (its float32
coordinates cannot represent the foot, or the exponents span more than 384 bits). Vertex and
axis-aligned witnesses are exact. Both routes project from the nearer edge endpoint.</p>
<p>Canonical zero-row circle, polygon-normalization and segment-snap operation forms are
supported. Offset tables retain one terminal zero at every empty level; zero parents and one
declared empty parent remain distinct. An empty circle feature writes NaN geometry, status 2
and precision flag 0. A declared empty snap line with empty references writes counts <code>[0,0,0,0]</code>,
validity 1, issue code 0 and <code>candidateOverflow</code> 0; zero lines produce zero per-line rows. Compact
skeleton <code>[0]</code> is valid only over zero children at that level, and provenance interval slack
uses the position-unit <code>eventTolerance</code>. A terminal two-vertex arc retains both surviving source
supports, including oblique pairs; it does not require parallel opposing edges.</p>
<p>Subtract a local origin in binary64 <strong>before</strong> float32 conversion, run refinement in that local
frame, and restore the origin in binary64 after readback:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeMaximumInscribedCircleOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> origin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceXY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float64Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576.125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  1048576.125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576.125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1048576.125</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localXY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourceXY, (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> origin[index </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">%</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localCircle</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeMaximumInscribedCircleOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions: localXY,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    ringOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    polygonOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    featureOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  },</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  0.000002</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// localCircle.circles is [0.0625, 0.0625, 0.0625, 0],</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// precisionLimited [0], status [0]: the local interior center and radius are representable.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> publishedLocalCenter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localCircle.circles.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> worldCenter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float64Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(publishedLocalCenter, (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> origin[index]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// worldCenter is [1048576.0625, 1048576.0625]; keep it in float64.</span></span></code></pre>
<h2 id="representation-and-bounded-work">Representation and bounded work</h2>
<p>A <code>GPUCanonicalGeometryTree</code> stores <code>nodes: uint32x4</code> rows as
<code>[type, firstVertexOrChildSlot, vertexOrChildCount, stableSourceId]</code> and a separate
<code>children: uint32</code> adjacency list. <code>GPU_CANONICAL_GEOMETRY_TYPE</code> gives the GEOS
comparison order. Child IDs precede their parent, and polygon children are shell
first followed by holes. Reuse the original node buffer with normalized positions
and child IDs. Normalization preserves the source IDs and explicit empty nodes.</p>
<p>Rectilinear subdivision first constructs a convex decomposition of the polygon
interior, including holes, then clips oversized seeds at the midpoint of their
longest bounding-box axis. A depth-first storage queue has 128 slots;
<code>maximumSplits</code> (default 4096, maximum 65536) bounds operations per seed. Collinear
clip vertices are removed. Every successful leaf has at most <code>maximumVertices</code>
vertices and carries feature/polygon provenance. Incomplete status invalidates
any claim that the output union reconstructs the entire input.</p>
<p>Offset component scratch is explicit. With <code>S = segmentCapacity</code> and
<code>C = 6 * original.positions.length + 2</code>, cut parameters and shared coordinates
occupy <code>12SC</code> bytes, and fragments plus provenance occupy <code>32S(C - 1)</code> bytes.
Noding requires additional storage. Size these capacities to the workload.
The selector expects directed raw offsets generated from the aligned source
lines at the same signed distance. Distance-band clipping retains the
coordinate-dependent float32 rounding floor.</p>
<p><code>maximumIterations</code> is an optional compile-time budget for fragment commits
across all components. The contributor, both operation forms and
<code>computeOffsetCurveComponentsOnCPU</code> accept integers from 0 through 4,294,967,295.
The GPU defaults to the reserved fragment count and clamps the budget to that
count. The CPU defaults to the generated fragment count and clamps to that
count. Clipping and cancellation have separate bounds. Both operation forms
require a positive integer <code>lineCount</code> and exactly <code>lineCount + 1</code> rows in each
original and raw line-offset view, including the terminal offset.</p>
<p>A component can close after the final permitted commit. A zero budget yields
an empty result and exhausts the budget if a surviving fragment still needs
traversal. On exhaustion, packed status word 6 (zero-based,
<code>iterationLimitReached</code>) is set and both written counts are cleared.
<code>requiredComponents</code> then counts components finished before exhaustion, and
<code>requiredVertices</code> includes vertices reached in any unfinished component.
An invalid GPU clipping span also sets word 6 and clears the written counts.
Read geometry within the written counts and use
<code>decodeGPUOffsetCurveComponentsStatus</code> to check <code>complete</code> and the separate
noding-loss and output-overflow flags.</p>
<p>The GPU uses a reference route at up to 256 reserved fragments. The workgroup
route covers 8,192 through 131,072 slots and runs up to 32 cancellation or
traversal rounds per dispatch, with at most 1,024 rows per lane per scan.
The workgroup uses 64 lanes through 65,536 slots and 128 lanes above that.
Other reservations above 256 slots use the split-dispatch route, subject to
the GPU's storage limits. The GPU writes indirect dispatch dimensions so
subsequent traversal dispatches on the continuation routes launch zero
workgroups after completion or exhaustion. The host still encodes the fixed
schedule of gate updates and indirect commands. Assembly compute passes
record at most 2,048 dispatches each.</p>
<p>CPU and GPU selection retain each noded fragment's recorded raw edge when mapping it through
<code>rowsPerVertex</code> to the original source edge. Coincident or retraced raw traversals keep their
own identity: if raw edges 0 and 1 cancel and edge 2 survives, its vertices report source edge 2
when <code>rowsPerVertex</code> is one.</p>
<p><code>CPUOffsetCurveComponentsOperation</code> honours the same explicit noding budgets as its GPU
form. <code>segmentCapacity</code> retains at most that many noded segments in traversal order;
loss sets status word 5 (<code>incompleteNoding</code>) while final-output <code>overflow</code> remains zero
unless output capacity also drops rows. When the intersection-pair count exceeds
<code>intersectionCapacity</code>, the CPU twin suppresses all geometry and sets <code>incompleteNoding=1</code>.
The GPU may retain a spatial-index-dependent pair prefix; the CPU does not replay that
partial ordering. Component/vertex requirements after noding loss describe the retained
result, not the missing complete geometry. Adjacent segments meeting only at their shared
vertex consume no pair capacity; adjacent overlaps do. The standalone
<code>computeOffsetCurveComponentsOnCPU</code> accepts both capacities optionally and remains
uncapped when they are omitted. Its exact rational noding skips degenerate edges before checking adjacency.
The GPU looks ahead up to 1,024 raw vertex slots for the next usable segment.
Across a longer run of duplicate vertices, the GPU can charge a shared
endpoint to the intersection-pair budget.</p>
<p>The vector skeleton uses 76 bytes per internal wavefront slot and one 4-byte count
per polygon. When source-position ranges use fewer slots than maximum-vertex
blocks, internal initial-vertex storage follows those ranges (including closing
vertices); each polygon additionally reserves <code>2 * maximumEvents</code> event slots.
Otherwise initial-vertex storage reserves <code>maximumVertices</code> slots per polygon.
Slots are initialized when vertices are created, so unused event capacity does
not add a full clearing pass. Caller-owned offset outputs retain fixed
<code>maximumVertices + 2 * maximumEvents</code> blocks per polygon.</p>
<p>An ascending active-vertex list skips retired vertices during event searches.
Stable nondegenerate components are measured once per event. A conservative
rounding envelope keeps the original ordered checks for components close enough
to the zero-area tolerance that rotating the sum could change its classification.
Edge and split candidate comparisons retain their original ordered tolerance
rules. Polygons execute independently in parallel; each polygon's event chain
remains sequential, and reflex/edge search can still require quadratic work per
event. These changes reduce storage and redundant work without promising scalable
latency for one arbitrarily complex polygon.</p>
<p><code>offsetLinks</code> contains previous/next slot IDs local to that polygon's block;
<code>0xffffffff</code> marks inactive slots. Coordinates in inactive slots are unspecified;
read <code>offsetPositions</code> only for slots with active links. The CPU twin zeroes unused
coordinates, while caller-owned GPU buffers can retain their previous contents there.
Traverse active cycles to recover multiple
inward offset components, including holes. Invalid/self-intersecting polygon
repair is a separate operation. Event ordering is float32 and tolerance-based,
not an exact-arithmetic skeleton guarantee.
Vector skeleton source-edge pairs identify the caller's original outgoing edges regardless of
shell/hole traversal reversal. A terminal ridge reports the opposing supporting edges that meet
along each live wavefront interval, rather than either endpoint's corner pair. Adjacent collinear
caller edges retain separate source identities on their respective ridge intervals.
The convex helper compacts surviving edges in place and reuses event-position
storage for new trace origins, avoiding three additional per-invocation arrays.
Its simultaneous-event grouping and source-edge attribution are unchanged.</p>
<h2 id="independent-references-and-scaling-evidence">Independent references and scaling evidence</h2>
<p><code>geometry-refinement.py</code> and <code>geometry-advanced.py</code> directly execute pinned
Shapely 2.1.2; fixtures record GEOS and NumPy versions. Tests cover nested and empty
geometry trees, normalization idempotence, arbitrary grids 0.1/0.3/2.5, polygon
collapse policies, 36 signed offset/join cases, 42 ratio hull endpoint/degenerate
cases, and circle success/exhaustion bounds. Offset assertions include component
count, length, bidirectional coordinate distance and open-curve orientation.
Subdivision compares area and 841 independent Shapely membership queries per
fixture, including holes and concavities. Direct PostgreSQL 16.6/PostGIS 3.5.3
fixtures are generated by <code>geometry-subdivision-postgis.py</code> against GEOS 3.14.1.
The twelve <code>ST_Subdivide</code> cases use closed-ring limits 5/9/17, validate <code>ST_Equals</code>
union reconstruction, <code>ST_IsValid</code>, vertex limits and 841 <code>ST_Covers</code> queries each.
The GPU tests combine all four source geometries in one batch at each limit and
verify per-feature provenance, area and union membership. Engine pieces omit the
closing duplicate, so their corresponding limits are 4/8/16. Different partitions
and piece ordering are permitted; the direct-reference union contract is verified.</p>
<p><code>geometry-straight-skeleton.cpp</code> calls CGAL 6.0.1 directly using
<code>Exact_predicates_inexact_constructions_kernel</code>, with Boost 1.87.0 as the isolated
number backend. <code>geometry-straight-skeleton.py</code> records ten complete arc and inward
offset fixtures: rectangle, triangle, reflex notch, concave L/C, one or two holes,
collinear corners and asymmetric events. The GPU tests match the full arc sets and
traverse reciprocal offset links to compare complete closed rings. Reference dependencies remain external; no CGAL implementation
has been copied into shipped source. Reproduction commands are in the oracle file.
<code>straight-skeleton-storage.node.spec.ts</code> also executes these kernels against the
CGAL fixtures on the CPU interpreter, checks packed mixed-polygon storage, and
reuses the same graph after shrinking source ranges to detect stale snapshot links.</p>
<p><code>geometry-scaling.spec.ts</code> executes subdivision, inscribed circles and concave
straight skeletons on batches of 16, 64 and 256 polygons (96–1536 vertices), checks
every completion status, and times upload, construction, compilation, first/warm
execution, changed inputs and readback separately. The selective GPU bounding-box
join has 50% fewer candidates after subdivision at all three scales. On the
recorded Apple/Metal WebGPU run, warm combined geometry times were 6.2, 5.4 and
12.9 ms. Warm unsplit/subdivided join times were 0.6/0.3, 0.5/0.3 and 0.2/1.3 ms:
candidate reduction does not guarantee faster joins when piece scanning dominates.
First-use execution includes shader compilation and took 2.87–3.20 seconds.
See <code>geometry-scaling-evidence.json</code> beside the oracle fixtures for the complete
measurement record. These are observations on one device, not a universal envelope.</p>
<p>The circle's remaining error bounds geometric search discretization, excluding
float32 rounding. Ratio hulls return area boundaries, so point and collinear
results have no area edges. Segment snapping deliberately uses the documented
nearest/tie/insertion rule, without GEOS's optional safety heuristics or a universal
topology-preservation guarantee. These are explicit contracts rather than silent
CPU fallbacks.</p>`};export{e as default};