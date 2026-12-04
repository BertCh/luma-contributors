var e={slug:`api/gpu-raster/label-surface-nets`,title:`Label surface nets`,html:`<h1 id="label-surface-nets">Label surface nets</h1>
<h2 id="gpulabelsurfacenets"><code>GPULabelSurfaceNets</code></h2>
<p>Import <code>GPULabelSurfaceNets</code> from <code>@luma-contributors/analysis/raster-analysis</code> and attach it
with <code>graph.add(new GPULabelSurfaceNets(props))</code>. Supply the grid dimensions <code>nx</code>, <code>ny</code>,
<code>nz</code> and packed <code>uint32</code> labels. Sample <code>(x, y, z)</code> uses row <code>x + nx * (y + ny * z)</code>.
Each axis needs 2–1,024 samples, with at most 2,097,152 samples in total.</p>
<p>An optional packed <code>uint32</code> validity view uses the same row order. A zero validity word or
a label of <code>0xffffffff</code> marks a missing sample. Zero is a usable label. A cell touching a
missing sample is ineligible. The contributor accepts a local planar spatial context with a
native metric. Positions are in unit sample-index coordinates. Apply the volume transform
to the positions to recover their physical coordinates.</p>
<h3 id="mesh-construction-and-capacity">Mesh construction and capacity</h3>
<p>Each eligible cell with differing corner labels contributes one vertex at the mean of its
crossing-edge midpoints. A sample edge with different endpoint labels contributes a quad
when all four incident cells exist and are eligible. Both labels share the quad. Its diagonal
runs from the highest-row incident cell to the opposite cell. Vertices are ordered by
x-fastest cell row. Triangles are ordered by owning cell and then by edge axis X, Y, Z.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Packed format</th>
<th>Rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x3</code></td>
<td>Vertex capacity</td>
</tr>
<tr>
<td><code>triangles</code></td>
<td><code>uint32x3</code></td>
<td>Triangle capacity</td>
</tr>
<tr>
<td><code>labelPairs</code></td>
<td><code>uint32x2</code></td>
<td>Triangle capacity, with each pair in ascending order</td>
</tr>
<tr>
<td><code>sourceCellRows</code></td>
<td><code>uint32</code></td>
<td>Triangle capacity, with each row identifying the owning cell in the <code>(nx - 1, ny - 1, nz - 1)</code> grid</td>
</tr>
<tr>
<td>Each <code>status</code> view</td>
<td><code>uint32</code></td>
<td>One</td>
</tr>
</tbody>
</table>
<p>Triangle index order follows the interface direction from the lower label to the higher
label. Reverse the order to take the other side. A zero-area triangle has no geometric
normal.</p>
<p>Allocate distinct one-row views for the nine status fields.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>vertexCount</code></td>
<td>Stored position prefix, clamped to vertex capacity.</td>
</tr>
<tr>
<td><code>count</code></td>
<td>Stored prefix of triangles, label pairs and source rows. It ends at triangle capacity or the first triangle referencing an unavailable vertex.</td>
</tr>
<tr>
<td><code>requiredVertexCount</code>, <code>requiredCount</code></td>
<td>Exact vertex and triangle totals before truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when either capacity drops rows.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the full eligible mesh fits at the attained smoothing iteration.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of smoothing sweeps executed.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when smoothing is enabled and the mesh is empty or a sweep leaves positions unchanged.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when the last permitted sweep still moves vertices. The contributor publishes the resulting mesh.</td>
</tr>
</tbody>
</table>
<p>The two primary capacities are independent and capped at 11,184,810 rows each, subject
to device binding limits. Dense label changes can require more triangles than one binding
can hold. Zero capacity can be used to query the exact totals. An odd triangle capacity can
retain one triangle of the last quad. Output rows beyond the reported prefixes are
unspecified.</p>
<h3 id="smoothing-and-replay">Smoothing and replay</h3>
<p><code>maximumIterations</code> defaults to zero and accepts integers up to 32. Each Jacobi sweep proposes
moving a vertex halfway toward the mean of its eligible neighbors across crossed faces, then
clamps the proposal to its generating cell. The sweep accepts a move only when it preserves
incident triangle winding for every combination of old and proposed positions at the other
vertices of those triangles. Smoothing preserves indices and label pairs.
A sweep that leaves float32 positions unchanged stops subsequent sweeps. An empty mesh
converges in zero sweeps. All three smoothing status words are zero when smoothing is
disabled.</p>
<p>Label and validity contents can change between submissions. The dimensions, optional
view presence, all view identities and shapes, spatial context and smoothing budget are
fixed at construction.</p>
<p>Supply a shell of a real background label around a foreground to extract its exterior.
Volume boundaries and missing data can produce open edges or unreferenced vertices.
At material junctions, multiple surfaces can meet at an edge or vertex. Checkerboard
faces can give a single pair four incident triangles on one edge. Disconnected interfaces
in the same cell share its vertex. Smoothing may create coincident vertices or zero-area
triangles. The <code>complete</code> word certifies extraction coverage under these rules.</p>
<p>See <a href="https://arxiv.org/abs/2401.14906">A High-Performance SurfaceNets Discrete Isocontouring Algorithm</a> by Schroeder, Tsalikis, Halle and Frisken.</p>
<p>{/* lens:GPULabelSurfaceNets */}</p>`};export{e as default};