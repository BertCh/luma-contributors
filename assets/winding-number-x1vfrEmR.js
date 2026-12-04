var e={slug:`api/gpu-spatial-analysis/winding-number`,title:`Winding number`,html:`<h1 id="winding-number">Winding number</h1>
<h2 id="gpuwindingnumber"><code>GPUWindingNumber</code></h2>
<p>Import <code>GPUWindingNumber</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and attach it
with <code>graph.add(new GPUWindingNumber(props))</code>. Evaluate one geometry against a batch of queries
in a shared Cartesian frame. Outward mesh triangles and counterclockwise rings contribute
positive winding. Reversing orientation negates the contribution, so nested geometry can
reinforce or cancel. Open meshes can yield fractional winding.</p>
<table>
<thead>
<tr>
<th><code>kind</code></th>
<th><code>positions</code> and <code>queries</code></th>
<th>Geometry index</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>polygon-rings</code></td>
<td>Packed <code>float32x2</code> in a plane</td>
<td>Packed <code>uint32</code> <code>ringOffsets</code> starting at zero and ending at the position count</td>
</tr>
<tr>
<td><code>triangle-mesh</code></td>
<td>Packed <code>float32x3</code> in local Cartesian coordinates</td>
<td>Packed <code>uint32x3</code> <code>triangles</code> indexing oriented vertex triples</td>
</tr>
</tbody>
</table>
<p>Every ring has at least three vertices and closes implicitly. A repeated closing vertex adds a
zero-length edge. Zero-length edges and zero-area triangles contribute zero. Empty geometry has
zero winding for finite queries and a finite threshold.</p>
<h3 id="outputs-and-replay">Outputs and replay</h3>
<p>Supply packed caller-owned views with disjoint writable binding ranges and separate backing
buffers for inputs and outputs. Rows beyond the query prefix are left untouched. The caller
compiles and submits the graph and owns all imported buffers and any readback.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Packed format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.windingNumber</code></td>
<td><code>float32</code> per query</td>
<td>Signed winding from the processed primitives</td>
</tr>
<tr>
<td><code>output.inside</code></td>
<td><code>uint32</code> per query</td>
<td>One when a valid winding is at least the signed threshold</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>uint32</code> per query</td>
<td>One when the published result can be used</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>One <code>uint32</code></td>
<td>Number of dispatched primitive tiles</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One <code>uint32</code></td>
<td>One when the whole range was scheduled, including empty geometry or an empty query batch</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One <code>uint32</code></td>
<td>One when the tile budget truncated the traversal</td>
</tr>
</tbody>
</table>
<p>The default inside threshold is <code>0.5</code>. To change it on replay, upload the result of
<code>getGPUWindingNumberParameterValues(threshold)</code> to a one-row <code>float32</code> <code>GPUParameterBuffer</code>
and pass its imported view as <code>parameters</code>. Nonfinite thresholds or queries, detected
boundaries and malformed processed geometry produce NaN winding and zero inside and validity.
A malformed ring offset table invalidates the batch. The three status words report traversal
independently of row validity. A truncated traversal publishes its prefix sum and a provisional
inside flag.</p>
<h3 id="traversal-and-numerical-limits">Traversal and numerical limits</h3>
<p><code>maximumIterations</code> defaults to 64 and accepts 0–256 iterations. Each iteration processes
one tile of up to 64 primitives. The contributor
accepts up to 65,536 queries, 16,384 triangles or ring vertices, and 1,048,576 indexed mesh
positions. It evaluates each query against every processed primitive. Tiles and primitives within
each tile are accumulated in input order. Scratch uses one word per query and, for rings, one
word per processed edge plus one topology word. Ring successors are prepared once per replay.</p>
<p>The mesh route sums half solid angles with the Van Oosterom–Strackee formula. The ring route
sums signed angles between successive vertex rays. Both divide the sum by 2π. The kernels
rescale large coordinate operands before subtracting and use exact integer products of the
original <code>float32</code> significands when orientation is ambiguous. Exact coplanarity uses a projected
point-in-triangle test, and ring boundaries require exact collinearity and segment membership.
Winding accumulation and threshold comparisons use <code>float32</code>, so values near the threshold are
sensitive to rounding. Devices can flush subnormal intermediates.</p>
<p>See <a href="https://users.cs.utah.edu/~ladislav/jacobson13robust/jacobson13robust.html">Jacobson, Kavan and Sorkine-Hornung (2013)</a>
and <a href="https://doi.org/10.1109/TBME.1983.325207">Van Oosterom and Strackee (1983)</a>.</p>
<p>{/* lens:GPUWindingNumber */}</p>
<p>For a mesh produced by welding or simplification, use
<code>getGPUIndexedMeshWindingNumberInputs(graph, mesh, status, frame)</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Import the resident mesh views
into the consumer graph and pass the resulting mesh port, a complete status
snapshot and the query frame. The helper checks frame compatibility, borrows the
exact live prefixes and returns the triangle-mesh input fields. Refresh the status
after each producer submission.</p>
<p>{/* parameters: GPUWindingNumber generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuwindingnumber-parameters"><code>GPUWindingNumber</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUWindingNumber</code>.</p>
<ul>
<li>Packer: <code>getGPUWindingNumberParameterValues(threshold?, id?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>threshold</code> (<code>number</code>)</li>
<li><code>id</code> (<code>string</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};