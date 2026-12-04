var e={slug:`api/gpu-spatial-analysis/urban-morphology`,title:`Urban morphology recipes`,html:`<h1 id="urban-morphology-recipes">Urban morphology recipes</h1>
<p>Related tasks: <a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology">landscape metrics and connectivity</a> · <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">workflow recipes</a>.</p>
<p>These graph recipes operate on projected planar coordinates. They append GPU work to the supplied
command graph and retain caller-owned inputs. Returned graph-owned outputs stay on the GPU; callers
that need readback must add a copy into a caller-owned readback buffer, or pass an <code>output</code> prop
(see below) so the results are written into views the caller owns. Horizontal coordinates and
building heights must use compatible physical units. No recipe submits work or reads data on the CPU.</p>
<p>The implementations retain explicit capacities and approximation controls. Direct pinned momepy
0.10.0 fixtures cover street width and nonconvex/holed tessellation areas; independent Shapely,
NetworkX and analytical tests cover additional geometry and graph invariants. This is evidence for
the documented modes, not complete momepy or depthmapX library equivalence.</p>
<h2 id="caller-owned-outputs-limits-and-obstacle-index">Caller-owned outputs, limits and obstacle index</h2>
<p>Each recipe takes an optional <code>output</code> prop. Every entry is a view the caller created in the same
graph, with the format and length of the recipe's transient view of that name; an absent entry is a
graph-owned transient view, as before. The <code>outputs</code> of the result are the views actually used.</p>
<table>
<thead>
<tr>
<th>Recipe</th>
<th><code>output</code> entries</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>addBuildingTessellationReferenceRecipe</code> (or dispatcher's reference route)</td>
<td><code>overlays</code> (one final <code>GPUPolygonOverlay</code> output per building), <code>samples</code>, <code>owners</code>, <code>fragments</code>, <code>fragmentCounts</code>, <code>samplingStatus</code>, <code>complete</code></td>
</tr>
<tr>
<td><code>addLocalBuildingTessellationRecipe</code> (or dispatcher's local route)</td>
<td><code>positions</code>, <code>cells</code>, <code>buildingStatus</code>, <code>samplingStatus</code>, and optional <code>status</code> scalars; fixed convex-piece slots, with <a href="#local-certification-and-loss-evidence">local certification and loss evidence</a></td>
</tr>
<tr>
<td><code>addStreetProfilesRecipe</code></td>
<td><code>profiles</code>, <code>buildings</code>, <code>validity</code>, <code>canyon</code>, <code>frontage</code>, and with <code>streetSegment</code> <code>facadeLengths</code>, <code>facadeFrontage</code></td>
</tr>
<tr>
<td><code>addBuildingAdjacencyRecipe</code></td>
<td><code>pairs</code>, <code>lengths</code>, <code>morphology</code>, <code>components</code>, <code>complete</code>, and with <code>structures</code> <code>structurePerimeters</code></td>
</tr>
<tr>
<td><code>addIsovistsRecipe</code></td>
<td><code>endpoints</code>, <code>distances</code>, <code>segments</code>, <code>validity</code>, <code>localMeasures</code>, <code>angles</code>, <code>viewpointClassifications</code></td>
</tr>
<tr>
<td><code>addVisibilityGraphRecipe</code> reference route</td>
<td><code>adjacency</code>, <code>edges</code>, <code>metrics</code>, <code>choice</code>, <code>integration</code>, <code>normalizedChoice</code>, <code>viewpointClassifications</code>, <code>extendedIntegration</code>, <code>status</code></td>
</tr>
<tr>
<td><code>addVisibilityGraphRecipe</code> spatial <code>mode: 'csr'</code></td>
<td><code>offsets</code>, <code>neighbors</code>, <code>weights</code>, <code>degree</code>, <code>gridVisits</code>, <code>viewpointClassifications</code>, named <code>status</code> scalars</td>
</tr>
</tbody>
</table>
<p>Limits are named constants and are rejected with a message that starts with the recipe ID and names
the prop. Reference tessellation: 64 buildings (one overlay per building), 32 total enclosure vertices
and 128 total boundary samples per call (thread-private polygons and a samples-squared fragment
table). The local route has the separate limits listed below. Adjacency: 1,024 buildings
(buildings-squared pair table), and 64 buildings with <code>structures</code>. Visibility graph: 256 viewpoints
on the dense reference route; CSR adjacency allows at most 1,000,000 viewpoints and 16,777,216
directed edge slots, with at most 65,536 candidate grid visits per viewpoint query. Device binding
limits may lower these route limits. Isovists: 4,096 rays per viewpoint with <code>sampling: 'vertices'</code> and 65,536 otherwise. Street profiles:
1,024 obstacle segments with <code>streetSegment</code>. Every recipe accepts at most 16,777,216 obstacle segments.</p>
<p><code>addIsovistsRecipe</code> and <code>addStreetProfilesRecipe</code> take <code>obstacleIndex</code>: <code>'brute-force'</code> tests every
segment for every ray, <code>'bvh'</code> builds a Morton-sorted segment BVH (<code>GPUBVH</code>) and traverses it, and the
default <code>'auto'</code> uses brute force up to 4,096 segments and the BVH above that. Both give identical
hits: the nearest segment wins and the lowest segment row breaks ties. Segment finiteness is checked
once per segment, not once per ray. <code>addVisibilityGraphRecipe</code> takes the same <code>obstacleIndex</code> and
applies it to its sightlines. In the isovists and the visibility graph the free-space classification
uses the same index: with the BVH each viewpoint visits only the segments that meet the horizontal ray to its right
(the ones that change its winding number or lie within the tolerance), and one reduction finds
non-finite segments. The classification is identical either way.</p>
<h2 id="addbuildingtessellationrecipe--ur01"><code>addBuildingTessellationRecipe</code> — UR01</h2>
<p>Import <code>addBuildingTessellationReferenceRecipe</code> for the reference route or
<code>addLocalBuildingTessellationRecipe</code> for the local route from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Both have separate prop and result types.
<code>addBuildingTessellationRecipe</code> also retains its reference and local overloads. Reference results
contain dissolved polygon rings; local results contain fixed-stride convex polygon pieces with
variable vertex counts. Explicit
<code>mode: 'reference'</code> selects reference even when <code>candidateRadius</code> is present; explicit
<code>mode: 'local'</code> selects local; otherwise the presence of <code>candidateRadius</code> selects local, and its
absence selects reference.</p>
<p>The reference route accepts at most 64 buildings, 32 total enclosure vertices and 128 total boundary
samples per call. Local mode accepts at most 1,000,000 buildings and 16,777,216 total samples per
call; its enclosure has at most 32 total vertices and 32 rings. Each building may use at most 32
own samples and 256 candidate samples; each convex piece has at most 128 vertices. Each indexed
query attempt visits at most 8,192 rows. Local mode uses an adaptive candidate index and supports
bounded simple nonconvex or holed enclosures. Device storage limits may lower these bounds;
certification and overflow status still apply.</p>
<p>Both routes take closed building boundary <code>segments</code>, their <code>segmentBuildingIds</code>, a
<code>buildingCount</code>, and one <code>enclosure</code>. Segment endpoints are sampled at intervals no larger than
<code>sampleSpacing</code>; repeated segment end vertices are avoided. Sample spacing determines the boundary
approximation: halve it for a convergence check. Run separate enclosures independently.
Street-network enclosure construction and automatic building shrinking remain upstream geometry
operations.</p>
<h3 id="addbuildingtessellationreferencerecipe"><code>addBuildingTessellationReferenceRecipe</code></h3>
<p>The reference route returns <code>outputs[buildingId]</code>, a packed polygon result from
<code>GPUPolygonOverlay</code>; its array index identifies the building. It clips each boundary-sample Voronoi
cell to the enclosure, groups fragments by building, and dissolves their internal boundaries.
Use this route when downstream consumers need dissolved shell/hole rings.</p>
<p>Convex counterclockwise enclosures use the default fast path. Set <code>enclosureMode: 'simple'</code> for a
nonconvex ring; <code>enclosureRingOffsets</code> describes the exterior followed by holes. Simple mode clips
cells to the bounding box, dissolves by building, then intersects with the actual enclosure through
<code>GPUPolygonOverlay</code>. Ring offsets must describe one valid polygon; the recipe does not repair it.
Holes and disconnected pieces retain the same building array index.</p>
<p><code>sampleCapacity</code> is explicit and at most 128 total samples per call; the enclosure has 3–32 total
vertices and a call supports at most 64 buildings. <code>capacity.intersections</code>, <code>nodedSegments</code>,
<code>vertices</code> and <code>rings</code> separately bound overlay work and output. The recipe-generated default
<code>outputs[i].status</code> exposes <code>count</code>, <code>overflow</code>, <code>candidateOverflow</code> and <code>requiredRingCount</code>.
For caller-owned overlays, <code>requiredRingCount</code> is optional: supply a one-row <code>uint32</code> view at
<code>output.overlays[i].status.requiredRingCount</code> when the unclamped ring requirement is needed.
The supplied overlay object is returned as supplied; the recipe does not add that optional view.
Caller-owned geometry status can instead retain optional <code>ringCount</code> (written rings),
<code>uncertainCount</code> (uncertified intersection pairs) and <code>nodedSegmentRequiredCount</code> (unclamped noded
pieces, exact only with <code>candidateOverflow == 0</code>). These provide separate evidence; <code>ringCount</code>
is a written count and cannot replace the missing unclamped <code>requiredRingCount</code> for sizing.
Independently inspect <code>outputs[i].boundary.status.requiredCount</code>: it counts selected boundary
edges needed before ring assembly. For generated default buffers this fits
<code>capacity.nodedSegments</code>; for a caller-owned overlay it must fit <code>boundary.endpoints.length</code>.
The supplied boundary's <code>count</code>, <code>requiredCount</code>, <code>overflow</code> and <code>candidateOverflow</code> are required fields,
not optional alternatives. For example, four selected edges and three rows in a supplied boundary
still overflow even when <code>capacity.nodedSegments = 64</code>. Grow the supplied boundary storage and its
matching provenance views when rebuilding. This is distinct from
feature counts: <code>outputs[i].status.count</code> counts written polygon features, and this overlay has
no separate unclamped feature requirement. The boundary requirement is also distinct from the
geometry ring requirement <code>outputs[i].status.requiredRingCount</code>. Generated default ring capacity
is <code>capacity.rings</code>; supplied geometry instead uses <code>geometry.ringOffsets.length - 1</code>, with its
position and other offset views also required to fit the assembled geometry. An adequate ring or
feature capacity cannot certify an incomplete boundary-edge list. Retain all required boundary and
geometry loss words and the available requirement words; one capacity's zero-overflow flag cannot
certify the others.
The recipe-level <code>status</code> instead contains <code>sampling</code> (the packed
<code>[written, required, overflow, invalidSegments]</code> row) and <code>complete</code> (one word per building).
<code>status.complete[i]</code> combines sampling, fragment validity, dissolve and final intersection capacity
evidence; treat a polygon as complete only when that word is one.</p>
<p>The returned intermediates retain sample positions, owners, fragments and fragment counts.
Fragment-count <code>0xffffffff</code> denotes invalid enclosure geometry, incompatible duplicate sites or a
fragment-capacity failure; zero denotes an empty/duplicate cell. Duplicate sites owned by different
buildings invalidate the result. <code>vertexTolerance</code> controls the reference overlay snap grid and
sliver collapse independently of sample spacing. A building may have an empty cell when no sampled
support owns area within the enclosure.</p>
<p>See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses#addbuildingtessellationreferencerecipe">eight-sample reference lens</a>.</p>
<h3 id="addlocalbuildingtessellationrecipe"><code>addLocalBuildingTessellationRecipe</code></h3>
<p>The local route returns fixed <code>outputs.positions</code>, <code>outputs.cells</code> and <code>outputs.buildingStatus</code>.
A building's region is the union of its convex pieces; shared internal edges remain. These pieces
are neither dissolved polygons nor a shell/hole hierarchy. Convex enclosures use one piece slot per
own sample. In <code>enclosureMode: 'simple'</code>, the recipe triangulates the enclosure once and intersects
each sample cell with its triangles; <code>enclosureRingOffsets</code> can describe a shell and holes in either
winding. <code>provenance.piecesPerBuilding</code> gives the fixed stride.</p>
<p>Each <code>cells</code> row is <code>[vertexCount, requiredVertexCount, sourceBuildingId, sourceSampleRow]</code>.
The first word is the live vertex count, not a fixed triangle count. Piece slot <code>piece</code> starts at
<code>piece * cellVertexCapacity</code> in <code>positions</code>; read exactly <code>vertexCount</code> rows from that position
slice, ignoring its unused capacity tail. Unused slots have zero
counts and source sample <code>0xffffffff</code>. Read the <a href="#local-certification-and-loss-evidence">certification and status contract</a>
before consuming any building's pieces; the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses#addlocalbuildingtessellationrecipe">local lens</a>
exercises this representation.</p>
<h4 id="local-certification-and-loss-evidence">Local certification and loss evidence</h4>
<p><code>candidateRadius</code> is measured around the midpoint of a building's sample bounding box. The adaptive
index gathers nearby sample sites; an overfull rank-grid search retries the shorter sorted
coordinate interval. A triangle-inequality / twice-cell-radius certificate must prove that every
excluded site cannot clip the published cell. Increase <code>candidateRadius</code> when that certificate
fails, and <code>candidateCapacity</code> when the larger search needs more sites. <code>maximumGridVisits</code> bounds
each indexed search attempt separately (at most 8,192 row visits), rather than all work for a
building. <code>vertexTolerance</code> is the coordinate slack for this certificate, not the reference snap
lattice.</p>
<p><code>buildingStatus</code> is <code>[validity, overflow, candidateOverflow, invalid]</code>, four boolean words per
building. Consume pieces only when validity is one. Failed buildings publish zero vertex counts
for every piece and use required-vertex sentinel <code>0xffffffff</code> when uncertified. The recipe-level
scalar statuses keep causes separate:</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Usable building rows, whose fixed positions are identified by <code>buildingStatus</code>; not the piece count</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Requested <code>buildingCount</code>, including uncertified rows</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td><code>cellVertexCapacity</code> discarded geometry</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Sampling, own-sample capacity, candidate capacity, index visits or radius certification was insufficient</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Building rows invalidated by input or non-finite clipping arithmetic</td>
</tr>
</tbody>
</table>
<p><code>status.sampling</code> retains the packed sampling row. Increasing output vertex capacity alone cannot
resolve candidate loss. The per-call and per-building limits above still apply, and device binding
sizes can lower them. Compare the two routes geometrically at the declared coordinate tolerance,
allowing reference snap-grid quantization; raw ring order and vertex counts differ by design.</p>
<h2 id="addstreetprofilesrecipe--ur02"><code>addStreetProfilesRecipe</code> — UR02</h2>
<p>Pass centerline sample <code>positions</code>, left-pointing <code>normals</code>, building <code>segments</code>,
<code>segmentBuildingIds</code>, and <code>buildingHeights</code>. <code>sampleSpacing</code> records caller sampling provenance;
<code>maximumDistance</code> bounds each perpendicular sightline. Normals are normalized on the GPU.</p>
<ul>
<li><code>profiles</code>: <code>[leftDistance, rightDistance, leftHeight, rightHeight]</code> per sample.</li>
<li><code>buildings</code>: left and right stable building IDs, or <code>0xffffffff</code> for an absent side.</li>
<li><code>validity</code>: bit 0 left hit, bit 1 right hit, bit 2 viewpoint on a boundary, bit 3 invalid input.</li>
<li><code>canyon</code>: <code>[observedWidth, meanHeight, heightToWidthRatio, rangeCensoredWidth]</code>.</li>
<li><code>frontage</code>: <code>[leftFrontage, rightFrontage]</code> per building, summing <code>sampleSpacing</code> for each valid hit.</li>
</ul>
<p>An absent side has the finite range limit as its censored distance and NaN height. Observed canyon
width and ratio are NaN unless both sides hit and the viewpoint is valid. Missing/negative heights
preserve widths and invalidate height-dependent measures. Shared segment endpoints are closed
obstacles; collinear rays stop at the closest forward overlap. Stable segment order resolves ties.
Frontage is a sampled centerline measure: each sample represents an interval of <code>sampleSpacing</code>.
Use interval-midpoint samples to avoid double-counting endpoints; it is not exact facade arc length.
Invoke the recipe per street when separate street-level frontage is required.</p>
<p>For exact facade arc length along one straight street, provide <code>streetSegment</code> (one <code>float32x4</code>
start/end row). <code>facades.lengths</code> and <code>facades.frontage</code> then contain left/right visible facade length
per segment and per building. The GPU splits facade segments at corridor endpoints, range/side
crossings, obstacle endpoint projections and segment intersections, and tests visibility inside each
resulting interval. If any segment owner is outside <code>buildingHeights.length</code>, all exact facade
lengths and all building facade summaries are NaN, matching the profile input-invalid flag. An
absent side still reports <code>0xffffffff</code> as its building ID. An occluded wall contributes no facade
length. This is exact for the declared straight rectangular corridor up to the shared geometric
tolerance, rather than a sample-count
estimate. It supports at most 1,024 obstacle segments; curved streets require explicit subdivision
and ownership at joins so facade intervals are not counted twice.</p>
<p>A stretch of wall is visible when no other segment crosses the perpendicular from the street axis
before it. The facade kernel works relative to the street start, so the same geometry gives the same
lengths at the origin and at projected-metre coordinates (the inputs are still float32: near
4,500,000 a coordinate resolves 0.5). Two rules use a tolerance that scales with the geometry
(<code>tolerance</code> plus 1e-5 of a length):</p>
<ul>
<li>A wall perpendicular to the street, within that slack of its own length, is edge-on and has no
visible length.</li>
<li>Where segments coincide, the lowest segment row owns the stretch and the others report 0 there.
Segments coincide when their distances along the sightline are within that slack (of the larger
of the street length and <code>maximumDistance</code>) of the nearest one; a segment farther than that
behind the nearest one is hidden. Ownership is decided against the one nearest hit, so any number
of coincident walls has exactly one owner. Two walls that meet at a corner are each counted once.</li>
<li>A segment within <code>tolerance</code> of the point where a sightline leaves the street axis blocks that
sightline at distance 0, on either side of the axis.</li>
</ul>
<h2 id="addbuildingadjacencyrecipe--ur03"><code>addBuildingAdjacencyRecipe</code> — UR03</h2>
<p>Compose the existing <code>GPUSharedPaths</code> result with a common <code>lineBuildingIds</code> mapping and axial
<code>orientations</code> in radians, normally from the existing shape-descriptor contributor. Supply each
unordered building-boundary pairing once; repeated runs would double-count wall length. Each dense
<code>pairs[first * buildingCount + second]</code> row contains
<code>[sharedWallLength, axialAngleDifference, hasSharedWall, valid]</code>. Axial differences wrap modulo π
into <code>[0, π/2]</code>. A point touch contributes zero wall length and is not wall adjacency. Missing
orientation affects the angle only. Any supplied upstream <code>overflow</code>, <code>candidateOverflow</code> or
<code>uncertainCount</code> evidence makes <code>complete</code> zero and suppresses the adjacency metrics as NaN.
Supplied <code>requiredCount</code> must not exceed the written run <code>count</code>; supplied <code>vertexCount</code> must fit
the run-position capacity, and <code>requiredVertexCount</code> must not exceed <code>vertexCount</code> (or the
run-position capacity when no vertex count is supplied).</p>
<p>Certification requires either the producer's aggregate loss word <code>sharedPaths.status.overflow</code>
equal to zero, or the full alternative set of
<code>requiredCount</code>, <code>vertexCount</code>, <code>requiredVertexCount</code>, <code>candidateOverflow</code> and <code>uncertainCount</code>.
For that alternative, the run and vertex requirements must fit the written counts, the vertex
count must fit the run-position capacity, and both candidate and uncertainty words must be zero.
All supplied checks must pass even when the aggregate word is present, and <code>count</code> must fit the
run capacity. Count alone, including zero, leaves <code>complete=0</code> and adjacency metrics suppressed
as NaN. These status views remain optional at construction; available loss evidence is always
consumed. <code>lengths</code> retains each measured shared run.</p>
<p>The recipe does not recompute a shape orientation or replace the shared-path topology algorithm.
The line mapping must use the same row identities for both operands, and all upstream capacity
status should be supplied when completeness is required.</p>
<p><code>morphology</code> contains <code>[totalSharedWalls, cardinalOrientationDegrees, meanCardinalAlignmentDegrees, structureExteriorPerimeter]</code>. Cardinal orientation folds the supplied axial shape direction into
0–45 degrees; alignment averages absolute cardinal-deviation differences over neighbors, with zero
for an isolate (momepy convention). This reuses the caller's existing minimum-rectangle/shape
orientation rather than fitting a second rectangle. <code>contiguity</code> optionally supplies undirected
Queen/custom building pairs; otherwise positive shared walls define neighbors. Point contacts can
therefore connect a structure without becoming shared walls. Out-of-range neighborhood IDs produce
sentinel components and undefined alignment/perimeter.</p>
<p>Optional <code>structures</code> accepts one packed polygon feature per building, a snap tolerance and explicit
intersection/noded-segment/vertex/ring capacities. GPU connected components drive a positive-winding
polygon union for each building's component; only exterior rings contribute to perimeter, so
courtyards are excluded. Input shells must be counterclockwise and holes clockwise. This matches the
bounded <code>momepy.perimeter_wall(..., buffer=0)</code> workflow, including isolated footprints. Desired buffer
or repair operations are explicit upstream geometry preparation. At most 64 buildings are supported
in this optional branch (1,024 for adjacency alone). To supply <code>output.structurePerimeters</code>,
include <code>structures</code>. Caller-owned destinations must have disjoint logical byte ranges from
recipe inputs and other destinations. <code>structures.overlays</code> returns every union's
geometry and independent capacity evidence; incomplete unions publish NaN perimeter. Returned
<code>components</code> preserves the canonical smallest building ID.</p>
<h2 id="addisovistsrecipe-and-addvisibilitygraphrecipe--ur05"><code>addIsovistsRecipe</code> and <code>addVisibilityGraphRecipe</code> — UR05</h2>
<p><code>addVisibilityGraphRecipe</code>: The <code>gpu-network</code> recipe of the same name supports budgeted exact CSR all-source metrics or
deterministic sampled estimates via metricsMode auto/exact. Auto samples when the exact command
budget cannot fit; sampled maximum depth is a lower bound. Approximation, overflow and convergence
are separate statuses; explicit exact rejects an insufficient budget.</p>
<p>Isovists cast <code>rayCount</code> uniformly spaced rays counterclockwise from +X, clipped by closed segment
obstacles and a finite circular <code>maximumDistance</code>. <code>endpoints</code>, <code>distances</code>, hit <code>segments</code>, and
per-ray <code>validity</code> preserve every sampled ray. <code>localMeasures</code> is
<code>[polygonArea, polygonPerimeter, maximumRayDistance, valid]</code> per viewpoint. The polygon joins adjacent
ray endpoints, but measures are computed from local <code>angles</code> and <code>distances</code> before adding the
viewpoint origin. Absolute <code>endpoints</code> are for drawing and can round away short offsets at large
projected coordinates. Four range-limited rays with radius 0.1 have area 0.02, perimeter
<code>0.4 * sqrt(2)</code> and maximum distance 0.1 even at origin <code>(5_000_000, 5_000_000)</code>.
With <code>sampling: 'uniform'</code> it can miss an obstacle between rays. With
<code>sampling: 'vertices'</code>, the GPU adds before/at/after rays at every segment endpoint and sorts all
angles; <code>angularEpsilon</code> defaults to <code>1e-5</code> radians. This resolves narrow endpoint events while
retaining uniform rays for the circular range boundary. Total rays are <code>rayCount + 6*segmentCount</code>
and at most 4,096 in this mode. Returned <code>angles</code> records the actual sampling. It remains a
controlled angular approximation, not an exact circular-arc polygon. Viewpoints on
an obstacle are invalid. Without <code>region</code>, segment input checks boundary contact only. Set
<code>region: {fillRule: 'even-odd' | 'nonzero', freeSpace: 'inside' | 'outside'}</code> to classify closed
segment rings explicitly. Outside mode models filled obstacles; inside mode models an enclosure.
Even-odd supports nested holes, while nonzero uses directed shell/hole winding. Rings must be closed
and topologically valid. <code>viewpointClassifications</code> reports 0 free, 1 blocked, 2 boundary, or 3
nonfinite input. Both isovists and visibility graphs consume this shared GPU classification.</p>
<p>Size each per-ray output with
<code>positions.length * getGPUIsovistRayCount(rayCount, segments.length, sampling)</code> (import the helper
from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>). This applies to <code>endpoints</code>, <code>distances</code>,
hit <code>segments</code>, <code>validity</code> and <code>angles</code>; <code>localMeasures</code> and <code>viewpointClassifications</code> each have
<code>positions.length</code> rows. The helper and recipe require a base <code>rayCount</code> integer in [3, 65,536]
and a segment count integer in [1, 16,777,216]. With vertex sampling, the expanded count must
also be at most 4,096. All caller output lengths are checked before classification or BVH nodes
are added. For one viewpoint, <code>rayCount: 3</code> and one segment, vertex sampling needs nine rows in
each per-ray output. Provenance records <code>baseRayCount</code> for the uniform rays and <code>rayCount</code> for
the total; <code>angularSpacing</code> is <code>2π / baseRayCount</code>, the spacing of the uniform subset. Use the
returned <code>angles</code> for the actual, nonuniform vertex-sampled angles. <code>localMeasures</code> contains area
in squared coordinate units, perimeter and range in coordinate units, and a dimensionless validity word.</p>
<p>Every output must have disjoint logical byte ranges from inputs and other outputs; for example,
<code>angles</code> and <code>localMeasures</code> cannot alias the same 16 bytes even when both view lengths are correct.
Views bound together in a dispatch also need disjoint aligned binding ranges, and a physical buffer
cannot be both a read-only and a writable binding in that dispatch. When disjoint outputs share an
allocation, create their subviews on one graph buffer handle; separate imports of a physical buffer
are rejected when either handle is written. All supplied output layouts, graph ownership and alias
rules are checked before reserving transient resource IDs or adding commands. Correcting a rejected
override permits retrying with the same recipe ID on the same graph. Inputs must be single packed
views: <code>positions</code> uses <code>float32x2</code> and <code>segments</code> uses <code>float32x4</code>. Both formats and packed layouts
are checked before any output is resolved, so correcting an invalid input also permits a retry
with the same recipe ID on the same graph.
The reference tessellation and building adjacency recipes prepare the complete declaration on a
separate graph using the caller's device before adding caller commands. Before creating recipe
resources, every dissolve and optional enclosure clip is planned from its padded operand and
actual destination dimensions with <code>planGPUPolygonOverlay</code>; resident preflight then checks the
created views and their bindings. This includes every polygon overlay's scratch-byte and
vertex-count limits, for both convex/simple tessellation and
adjacency with <code>structures</code>. A device-limit rejection leaves caller nodes and resources unchanged;
correcting capacities permits retrying the same recipe ID. Reference results return each supplied
<code>output.overlays</code> record itself, preserving its identity and all leaf views. Foreign input errors
name the recipe ID and input field before preparation begins.
Overlay storage checks use actual supplied destination lengths. Unused default vertex/ring
capacities do not require buffers when a convex reference building has its own overlay output;
simple-enclosure mode still allocates the default dissolve intermediate before the final clip.</p>
<p>The spatial <code>addVisibilityGraphRecipe</code> keeps its reference overload and also accepts
<code>mode: 'csr'</code> for graph construction without reference centrality. CSR outputs use directed
<code>offsets</code>, <code>neighbors</code>, unit <code>weights</code>, <code>degree</code> and named status, not the reference packed status.
A safe retry sequence is: inspect <code>candidateOverflow</code> first; if nonzero, increase
<code>maximumGridVisits</code> (up to 65,536 per viewpoint query) and rebuild, since <code>requiredCount</code> is then
unknown (<code>0xffffffff</code>). Decode the five scalar words in <code>[count, requiredCount, overflow, candidateOverflow, invalidCount]</code> order. The public <code>decodeGPUVisibilityGraphAdjacencyCSRStatus</code>
returns a shared requirement observation: nonzero <code>candidateOverflow</code> means <code>'unknown'</code>; otherwise a
<code>requiredCount</code> of <code>0xffffffff</code> means <code>'saturated'</code>; other counts are <code>'exact'</code>.
Unknown requirements need candidate recovery first; saturated requirements are only a lower bound,
never an allocation request; exact requirements permit sizing checks. Before increasing
<code>edgeCapacity</code>, check both the route cap of 16,777,216 directed slots and device limits (each
neighbor/weight buffer needs four bytes per slot, and all offset/scratch bindings must fit too).
A complete visible graph of 4,097 viewpoints needs <code>4097 * 4096 = 16,781,312</code> directed slots,
which cannot fit this route despite being exact. Report the limit or reduce the requested graph;
never retry an unsupported allocation. Only when an exact requirement fits all limits, grow the
producer allocation, rebuild/rebind affected consumers and rerun. Accept the graph only when both
loss flags are zero and <code>invalidCount</code> is zero. CSR loss suppresses publication (<code>count = 0</code>); it is not a usable prefix.</p>
<p>Import <code>GPUVisibilityGraphAdjacencyCSRProps</code>, <code>GPUVisibilityGraphAdjacencyCSROutput</code> and
<code>GPUVisibilityGraphAdjacencyCSRStatus</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>Feed the decoded observation directly to the shared planner. This example plans final directed
slots; reconstruction must still pass the recipe's full scratch/binding preflight:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUVisibilityGraphAdjacencyCSRStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSpatialWeightsCapacityPlan,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  VISIBILITY_GRAPH_CSR_MAXIMUM_EDGE_CAPACITY</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pointCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> currentEdgeCapacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Pack reads from the five separate scalar ports, in the order documented above.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scalarReads</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUVisibilityGraphAdjacencyCSRStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scalarReads);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUSpatialWeightsCapacityPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: pointCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  capacity: currentEdgeCapacity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  requiredCount: decoded.requirement,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  headroom: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (decoded.requirement.kind </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'saturated'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Reduce the graph: the saturated requirement exceeds this CSR route.'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (plan.retryStage </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'candidates'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Restore candidate coverage: increase maximumGridVisits or reduce the graph.'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (decoded.invalidCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Correct invalid viewpoints or parameters before accepting the graph.'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bindingByteLimit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slotLimit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  VISIBILITY_GRAPH_CSR_MAXIMUM_EDGE_CAPACITY</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floor</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bindingByteLimit </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (plan.capacity </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> slotLimit </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> plan.offsetsByteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> bindingByteLimit) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Reduce the graph: exact directed slots or offsets exceed route/device limits.'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nextEdgeCapacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> plan.capacity;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// If allocation changes, rebuild the producer and rebind consumers in a new graph using</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// nextEdgeCapacity; rerun and accept only when both loss flags and invalidCount are zero.</span></span></code></pre>
<p>Radius may change through the live parameter view. Tolerance must match the obstacle-index build;
a different runtime tolerance invalidates the run until reconstructed with that tolerance.
Use the distinct network-owned recipe for exact/sampled centrality on CSR; the reference route
below retains exact dense measures. The spatial dispatcher's existing reference spelling (<code>addVisibilityGraphRecipe</code> with omitted
mode or <code>mode: 'reference'</code>) remains available.</p>
<p>The reference visibility graph evaluates all pairs among at most 256 supplied free-space viewpoints. An
obstacle contact, including a tangent or endpoint contact, blocks a pair. Coincident viewpoints do
not create an edge. <code>adjacency</code> is the complete dense visibility matrix; <code>edges</code> contains the bounded
upper-triangle edge list. <code>status</code> is <code>[writtenEdges, requiredEdges, overflow, invalidViewpoints]</code>.
Dense analysis remains valid when only the edge-list capacity overflows, but an incomplete edge list
must not be consumed as a complete network. Invalid viewpoints invalidate all graph summary metrics: when any viewpoint is invalid (<code>status</code>
word 3 is not 0), <code>metrics</code>, <code>choice</code>, <code>integration</code>, <code>extendedIntegration</code> and <code>normalizedChoice</code> are NaN
for every viewpoint, and <code>normalizedChoice</code> is also NaN for every viewpoint when fewer than 3
viewpoints are given. In a valid graph a viewpoint that sees nothing scores 0. Only the invalid
viewpoints' adjacency rows and columns are <code>0xffffffff</code>; the edge list keeps the valid pairs. In
<code>mode: 'csr'</code> an invalid viewpoint likewise gets an empty row and appears in no other row, the
rest of the CSR graph is published, and <code>status.invalidCount</code> counts the invalid viewpoints.</p>
<p><code>metrics</code> contains <code>[degree, reachableOtherVertices, sumHopDistances, reachableHopCloseness]</code>.
Closeness is reachable count divided by total hop distance, and is NaN for an isolated point.
<code>choice</code> is unnormalized undirected Brandes betweenness (excluding source and target endpoints).
<code>normalizedChoice</code> divides undirected choice by <code>(N-1)(N-2)/2</code>, using the supplied graph's full
vertex count. <code>integration</code> is <code>[meanDepth, relativeAsymmetry, realRelativeAsymmetry, HHIntegration]</code>
on each reachable component. For component size <code>n</code>, mean depth is <code>totalHopDepth/(n-1)</code>, relative
asymmetry is <code>2*(meanDepth-1)/(n-2)</code>, and the Hillier–Hanson diamond normalization is
<code>2*(n*(log2((n+2)/3)-1)+1)/((n-1)*(n-2))</code>. HH integration is its reciprocal normalized asymmetry.
Components smaller than three return NaN for normalized asymmetry/integration; a complete component
has zero asymmetry and infinite HH integration. These are topological VGA measures; angular segment
NACh/NAIn are different segment-graph definitions and are not relabeled as VGA.
<code>extendedIntegration</code> is <code>[pyramidIntegration, TeklenburgIntegration, PennNormalization, maximumShortestPathDepth]</code>. Pyramid integration divides
<code>2*(n-log2(n)-1)/((n-1)*(n-2))</code> by relative asymmetry. Teklenburg is
<code>log(0.5*(n-2))/log(totalDepth-n+1)</code>. Penn is <code>(Dmax-totalDepth)/(Dmax-(n-1))</code>, with
<code>Dmax=r*(n-(r+1)/2)</code> and the actual maximum BFS depth <code>r</code>. These additional normalizations use
NaN where depthmapX marks the value unavailable (small/complete components or a zero denominator);
HH retains its existing infinite complete-component result. The Penn formula is the named axial
normalization applied to the supplied topological graph, not metric Penn distance.
The distinction follows the <a href="https://github.com/SpaceGroupUCL/depthmapX/blob/master/docs/howdoi.md">depthmapX metric documentation</a>.</p>
<h2 id="reference-and-execution-evidence">Reference and execution evidence</h2>
<p><code>modules/analysis/test/oracles/urban-ecology-advanced.py</code> executes momepy 0.10.0 directly with
<code>shrink=0</code>, <code>segment=1</code>, and explicit enclosure polygons, including a hole. It also directly compares street-profile width and strict shared-wall totals, including a
point-only contact, and executes the pinned segregation package described in the ecology documentation. The native advanced suite tests
nonconvex/holed areas, occluded facade intervals, narrow angular events, and HH normalization.
Capacity overflow and boundary-viewpoint tests remain in the original urban/ecology suite.
<code>urban-depthmap.py</code> downloads the pinned v0.9.1 mathematical header, records its SHA-256, compiles
and directly executes its HH/P-value/Teklenburg/palm-tree helpers for a known visibility path graph.
This is direct upstream normalization evidence, not a full GUI/CLI graph-import comparison. The
momepy fixture also executes zero-buffer joined-structure perimeter, cardinal orientation and
alignment, including an isolated courtyard footprint. No city-wide tessellation throughput is claimed.</p>`};export{e as default};