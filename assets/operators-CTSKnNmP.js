var e={slug:`api/gpu-network/operators`,title:`GPU Network operators`,html:`<h1 id="gpu-network-operators">GPU Network operators</h1>
<p>For the <a href="/luma-contributors/docs/api/gpu-network/concepts#traversal-phases-limits-and-usable-results">phase-by-phase traversal limits and usable results</a>,
distinguish dispatch rounds from a hop radius. Cost search uses 1–1,024 rounds; <code>activeIterations</code>
clamps only that phase in reachability. Optional parent ties use an independent 1–1,024 rounds.
Service areas additionally use 1–1,024 label rounds, clamped independently by <code>activeIterations</code>.
Completion aggregates every requested phase: a stopped cost search can leave infinity or finite
overestimates, and stopped ties can leave unresolved parents.</p>
<p>The GPU fragments below accept typed application inputs: import each backing buffer once into the
shown graph, keep caller-owned output buffers alive, then compile, encode and submit in the application.
The <a href="/luma-contributors/docs/api/gpu-network">family quick start</a> supplies that device and submission lifecycle.</p>
<p>See <a href="/luma-contributors/docs/api/gpu-network/status-oracles">Network status and count checks</a> for the independent fixtures that
distinguish completion, truncation, invalid input and unwritten diagnostic buffers.</p>
<h3 id="gpunetworktraversaladapter"><code>GPUNetworkTraversalAdapter</code></h3>
<p>Adapt a caller-owned directed graph to the packed CSR topology used by
<code>GPUNetworkReachability</code> and <code>GPUNetworkNeighborhood</code>. Add one adapter to the command graph before
adding its consumers. Pass the adapter itself as their <code>topology</code>.</p>
<p>In <code>kind: 'csr'</code> mode, the adapter borrows offsets, destinations, any node positions and any
supplied float32 weights. A weighted CSR adds zero command nodes. For unit costs, omit
<code>topology.weights</code> and provide an <code>output.weights</code> view with one float32 row per destination slot.
The fill writes one to every slot, including padding. Offsets, destinations and unit weights may
share one imported buffer in disjoint logical ranges. The caller guarantees offsets start at
zero, are monotonic and end within the destination slot capacity. The adapter refuses
<code>topology.status</code>. Pass a status-bearing producer result through a handoff that preserves its
status, such as the consumer's noded-topology port for a noded result.</p>
<p>In <code>kind: 'dense'</code> mode, supply a packed row-major square adjacency view. A nonzero uint32
cell supplies a unit edge. A finite nonnegative float32 cell supplies its own cost, including
either signed zero. Negative or nonfinite float32 cells denote absence. At <code>[source, destination]</code>
the output slot is <code>source * nodeCount + destination</code>, including diagonal self-loops. Each absent
slot publishes destination <code>0xffffffff</code> and cost <code>+Infinity</code>. Edge masks and edge IDs use this
slot convention. Reachability's <code>relaxationCount</code> includes scanned absent slots and
<code>reachedEdgeCount</code> counts only destinations in node range.</p>
<p>The dense route rewrites <code>nodeCount + 1</code> offsets and <code>nodeCount²</code> destinations and costs on every
submission. It takes one pass, four packed storage views and no scratch. Its storage and work grow
quadratically. The terminal offset sets a 65,535-node ceiling, and aligned storage binding and
buffer limits usually impose a smaller one. On a 128 MiB storage binding, the largest zero-prefix
square column has 5,792 nodes. Keep adjacency in a separate buffer from all three outputs, with
disjoint aligned ranges for the output bindings.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkNeighborhood,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkReachability,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkTraversalAdapter,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkTraversalAdapterOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nodeCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> adjacency</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTraversalAdapterOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startNodes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hops</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hopDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTraversalAdapter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'dense'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodeCount, adjacency, output});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(topology);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkReachability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology, startNodes, output: {costs}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkNeighborhood</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology, startNodes, hops, output: {hopDistances}}));</span></span></code></pre>
<p>{/* lens:GPUNetworkTraversalAdapter */}</p>
<h3 id="gpuriverreaches"><code>GPURiverReaches</code></h3>
<p>Build downstream weighted CSR from the live reach table of <code>GPUTerrainStreamNetwork</code> or
<code>addDrainageNetworkRecipe</code>. On the same command graph, pass the terrain output or the recipe's
<code>outputs.network</code> as <code>reaches</code>. <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">Terrain processing</a>
and <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#drainage-network-analysis">drainage network analysis</a>.</p>
<p>Distinct valid endpoint cells become compact nodes in ascending cell ID order.
Intermediate polyline cells stay in the terrain geometry. Each directed edge keeps the
stored length in the producer's affine or ground-distance units. <code>output.reachIds</code> maps
each edge to its zero-based row in the input reach table. Parallel reaches within a CSR row
retain their input order.</p>
<h4 id="gpuriverreaches-parameters"><code>GPURiverReaches</code> parameters</h4>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td><code>string</code> (optional)</td>
<td>Contributor identifier, default <code>river-reaches</code>.</td>
</tr>
<tr>
<td><code>cellCount</code></td>
<td><code>number</code></td>
<td>Raster width times height, including cells outside the stream mask.</td>
</tr>
<tr>
<td><code>reaches</code></td>
<td><code>GPURiverReachesInput</code></td>
<td>Endpoint and length views, live reach count, unresolved cell count, overflow and optional completeness.</td>
</tr>
<tr>
<td><code>attributes</code></td>
<td><code>GPURiverReachesAttributes</code> (optional)</td>
<td>GPU columns for stream order, slope or contributing area, with their indexing mode.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPURiverReachesOutput</code></td>
<td>Caller-owned CSR, cell IDs, reach IDs, matching attribute views and one-row status views.</td>
</tr>
</tbody>
</table>
<p>The first <code>reaches.reachCount</code> rows participate, clamped to <code>reaches.sourceCells.length</code>.
The target and length views may have extra rows. Rows with out-of-grid endpoints or a negative
or nonfinite stored float32 length are rejected. Both signed zero lengths are valid. Each
output view uses a distinct buffer, separate from inputs. Allocate <code>nodeCapacity + 1</code>
offsets, <code>nodeCapacity</code> cell IDs and <code>edgeCapacity</code> rows for each of neighbors, weights,
reach IDs and any requested attribute columns. Port bindings, capacities, cell count and
attribute indexing modes are fixed when constructing the contributor. View contents can
change on each submission.</p>
<p>For each attribute, supply <code>{values, indexBy}</code> and its matching output view. Use <code>'reach'</code>
for a reach-capacity column or <code>'source-cell'</code> or <code>'target-cell'</code> for a full-grid column.
The recipe's <code>outputs.streamOrder</code> can supply an endpoint-indexed column. Stream order
uses uint32. Slope and contributing area use float32. The copies preserve the caller's
units and missing-value encodings.</p>
<p>The adapter keeps the lowest cell IDs if node capacity is short, removes reaches incident
to omitted cells, then keeps the edge prefix that fits in CSR order. A retained node can
be isolated by either capacity limit. Padding rows have empty ranges. Read cell IDs
through <code>nodes.status.count</code> and all edge columns through <code>status.count</code>, which equals
the terminal CSR offset.</p>
<ul>
<li><code>nodes.status.requiredCount</code> counts distinct valid endpoints before node clipping, and
<code>nodes.status.overflow</code> indicates dropped endpoints.</li>
<li><code>status.requiredCount</code> counts reaches with both endpoints retained before edge clipping.
<code>status.overflow</code> indicates clipping at that step. Earlier input loss can make either
required count a lower bound.</li>
<li><code>status.candidateOverflow</code> combines producer overflow, an input count beyond reach
capacity and node clipping. <code>status.unresolvedCount</code> forwards upstream stream <strong>cells</strong>.
<code>status.invalidCount</code> counts malformed live reach <strong>rows</strong>.</li>
<li><code>status.complete</code> certifies the supplied reach graph and its reported loss. When the
input provides <code>reaches.status.complete</code>, the word must equal <code>1</code> on that submission.
Consult the other drainage recipe stage statuses for the validity of computed order or
accumulation values.</li>
</ul>
<p>All status views are one-row uint32. The bounds are 1–4,294,967,294 raster cells,
0–1,073,741,824 input reach slots and output edge slots, and 0–4,294,967,293 node slots.
Device buffer and binding limits apply. The largest private bindings take two uint32 words
per input reach or <code>nodeCapacity + 2</code> uint32 offsets when building CSR. The declared
command-node allowance is 232, including the published luma.gl sort, scan, reduction and
COO-to-CSR primitives.</p>
<p>For downstream searches, allocate costs per physical CSR row and restrict starting nodes
to the live prefix. Pass through the completeness word and check the search's
<code>inputIncomplete</code> before interpreting costs or paths, even if the search converged.
Inspect the adapter status for the cause of any loss. Use a reversed topology to trace
upstream.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkReachability,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURiverReaches,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURiverReachesProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> river</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURiverReachesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startNodes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputIncomplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURiverReaches</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(river));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">topology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">status</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> river.output;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkReachability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">topology, status: {complete: status.complete}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs, status: {inputIncomplete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The original 7 × 7 D8 fixture uses 3 × 4 cells and profiles <code>[9,16,24]</code>, <code>[18,24]</code> and
<code>[24,31,38,39]</code>. The stored NetworkX reference from these profiles has edge lengths
9, 5 and 11, with downstream distances of 20 and 16 from cells 9 and 18 to the outlet at
39. The fixture's TypeScript oracle derives profiles directly from the raster directions.
Independent PySheds extraction remains a follow-up.</p>
<p>{/* lens:GPURiverReaches */}</p>
<h3 id="gpunetworkreachability"><code>GPUNetworkReachability</code></h3>
<p>Compute travel-time costs, bands and predecessors from one start intersection over a directed road network.</p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (result)</a></p>
<p>Maximum: <code>output.costs</code> has at most <code>getGPUNetworkReachabilityMaximumNodeCount(device)</code> (16777216 on a default device) rows, <code>laneCount * nodeCount</code>, because the frontier queues take 8 bytes per row.
With <code>output.predecessors</code>, the tie levels and final costs also share a binding of
<code>8 * nodeCount</code> bytes, subject to the same device storage-binding limit.</p>
<p>Single- or multi-source shortest-path costs over a directed CSR road network with isochrone bands,
band counts, predecessors, and a convergence flag. Relaxation is chaotic Bellman-Ford over a compact
GPU frontier queue with a round-stamped visited set: each of the <code>maximumIterations</code> rounds is one
indirect dispatch sized by the previous round's pushes, so converged frames dispatch nothing and
nothing is read back. Within a round each workgroup chains up to <code>localIterations</code> (default 32)
hops through workgroup memory, so a path of <code>h</code> hops needs about
<code>ceil(h / (0.7 * localIterations)) + 4</code> rounds (the budget of <code>recommendReachabilityIterations</code>,
which <code>GPUNetworkServiceAreas</code> and <code>GPUNetworkIsochrones</code> share); converged costs
are identical for every setting. A smaller exhausted budget can retain different incumbents. Predecessors are cycle-safe: the smallest strictly cheaper tight
in-neighbor, or across equal-cost (zero-weight) edges the smallest tight in-neighbor one BFS level
closer to a strict entry or a source, found in up to <code>maximumTieIterations</code> extra rounds (default 4).
<code>maximumIterations</code> counts rounds, one graph node each, not hops. With the default <code>localIterations</code>,
a budget of about <code>h / 22</code> plus a few rounds suffices; 48 covers the demo networks. The optional
<code>output.unresolvedCount</code> (one <code>uint32</code> row, requires <code>output.predecessors</code>) counts reached nodes that still have no
predecessor because the tie phase stopped at <code>maximumTieIterations</code>; 0 means every reached node has its
tie-rule predecessor. Exhausting the tie phase also clears <code>status.converged</code> and raises
<code>status.iterationLimitReached</code>, even when the distance labels have already settled.
<code>recommendReachabilityIterations()</code> suggests a first-guess <code>maximumIterations</code> from the network size, and
<code>adaptReachabilityIterations()</code> grows or shrinks it from the last frame's <code>output.status.iterationCount</code> and
<code>output.status.converged</code> readback. <code>startCount</code> is a number (compiled in) or a one-row view (per frame).
Prepare whole edge records with the host helper below before upload. <code>GPUCOOToCSR</code> requires
row-sorted COO: it does not sort neighbors and weights for you. Sort reversed records independently
for a transpose; swapping columns of a forward-sorted COO is insufficient.
The contributor and both operation forms capture named constructor budgets and port/status maps
once, including inherited getters. Later props mutation cannot raise the validated round limit;
<code>activeIterations</code> remains a per-frame buffer control clamped to that limit.
Each round reads its index from its own 256-byte dispatch slot (<code>[x, y, z, round]</code>), never from the
WGSL text, so every round of a phase shares one pipeline: one reachability compiles one relax and one
tie-level pipeline at any <code>maximumIterations</code>, and so do the label rounds of <code>GPUNetworkServiceAreas</code>.</p>
<p>A certified topology such as <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpucellweights"><code>GPUCellWeights.networkTopology</code></a>
provides a one-row <code>topology.status.complete</code> view. Supply a separate one-row uint32
<code>output.status.inputIncomplete</code> whenever that view is present. Each submission writes one when the
certificate is zero and zero otherwise. The search and its convergence flag describe the retained
CSR. Check <code>inputIncomplete</code> before using costs, bands or predecessors for the whole network.</p>
<p>For the same certified topology, <code>addNetworkStopTourLegPathRecipe</code> exposes
<code>leg-reachability.status.complete</code>. Both forward and reverse leg extraction require a converged
search and a complete topology.</p>
<p>The optional <code>output.status.relaxationCount</code> and <code>output.status.reachedEdgeCount</code> (two <code>uint32</code> rows each, a 64-bit
count as low and high words) are an inflation probe. <code>relaxationCount</code> is every edge scanned by every relax visit,
including the chained hops and all lanes; <code>reachedEdgeCount</code> is the out-degree sum of every node with a finite final
cost, the edges a label-setting Dijkstra scans once. <code>getGPUNetworkReachabilityInflation(relaxationCount, reachedEdgeCount)</code>
returns their ratio (1 is work-efficient, NaN when nothing was reached). Delta-stepping or near-far is only worth
building when the measured inflation exceeds 3. The counters add one atomic per workgroup per round, so leave them off in production.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkReachability} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkTopology} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload the forward CSR returned by prepareNetwork below; keep the buffers until graph teardown.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'road-offsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'road-neighbors'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'road-seconds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {offsets: offsets.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighbors: neighbors.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), weights: weights.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> starts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'starts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkReachability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology, startNodes: starts.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">48</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {costs: costs.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {converged: converged.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}}}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After the application compiles and submits, require converged=1 before using [0, 2, 5].</span></span></code></pre>
<h4 id="prepare-directed-edges-before-routing">Prepare directed edges before routing</h4>
<p>Keep an explicit vertex list: its order defines dense vertex rows and retains isolated vertices.
Application IDs may be strings or large numbers; map them before creating uint32 arrays. Stable
source sorting moves the entire edge record, including cost and caller edge identity. The reverse
layout is a separately sorted transpose, with its own slot-to-edge-ID map. Use these same layouts
for centrality and for the direction examples below. Costs here are seconds.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeNetworkReachabilityOnCPU, computeNetworkCostMatrixOnCPU}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Road</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">VertexId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">EdgeId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> VertexId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> VertexId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">cost</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> EdgeId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">VertexId</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> extends</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">EdgeId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  vertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> VertexId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[], </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">edges</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Road</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">VertexId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">EdgeId</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (vertices.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> >=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xffffffff</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> edges.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> >=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Prepared network must fit uint32 rows and slots'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vertexRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(vertices.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">vertex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">row</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [vertex, row]));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (vertexRows.size </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> vertices.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Vertex IDs must be unique'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> records</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> edges.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">edge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">arrivalRow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> vertexRows.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">get</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(edge.source);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> vertexRows.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">get</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(edge.target);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (source </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> target </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Edge endpoint is absent from vertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(edge.cost </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isFinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">fround</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(edge.cost))) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Road cost must be nonnegative and finite in float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {source, target, cost: edge.cost, id: edge.id, arrivalRow};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> layout</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">reversed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> boolean</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sorted</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> records.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> reversed</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      ?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">record, source: record.target, target: record.source} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">record});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sorted.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">sort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">left</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">right</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> left.source </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> right.source </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> left.arrivalRow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> right.arrivalRow);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(vertices.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> +</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sorted) offsets[record.source </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> vertices.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; row</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) offsets[row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> offsets[row];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {offsets, neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sorted, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> record.target),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sorted, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> record.cost),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      slotToEdgeIds: sorted.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> record.id)};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {vertexIds: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">vertices], vertexRows, forward: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">layout</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), reverse: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">layout</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {source: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, target: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cost: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'second-road'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {source: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, target: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cost: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'first-road'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shortest</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: prepared.forward, startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (shortest.converged[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Search is unfinished'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">prepared.forward.offsets]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0, 1, 2, 2]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">shortest.costs]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0, 2, 5]: hand sum 2 + 3 = 5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(prepared.forward.slotToEdgeIds); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ['first-road', 'second-road']</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(prepared.reverse.slotToEdgeIds); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ['first-road', 'second-road'] for this fixture only</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> od</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkCostMatrixOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: prepared.forward,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), targetNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)}, {rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (od.converged[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'OD search is unfinished'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">od.costs]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [2, 5, Infinity, 0]: origins [0,2] × targets [1,2]</span></span></code></pre>
<p>Appending isolated vertex <code>3</code> gives forward offsets <code>[0,1,2,2,2]</code>, retaining its empty row.
Do not cast external IDs directly to uint32: for example <code>4294967296</code> would wrap to <code>0</code>.
When using <code>GPUCOOToCSR</code> instead of this host CSR, upload sorted source, target, cost and ID columns
from the same permutation; independently sort reversed records before the transpose conversion.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUNetworkReachability */}</p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (datum)</a></p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (formula)</a></p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (iterations)</a></p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (graph)</a></p>
<h4 id="spacetime-network-wavefront">Space–time network wavefront</h4>
<p>Set <code>view="network-wavefront-space-time-view"</code> on a full-size <code>iterations</code> lens,
or pass the same ID as <code>viewId</code> to <code>mountLadderLens</code>. For a caller-owned registry,
use <code>registry.registerPack(createViewPack())</code> from the network computation pack.
The pack entry point <code>@luma-contributors/lenses/gpu-network/computation-pack/index</code>
also exports <code>NETWORK_WAVEFRONT_SPACE_TIME_VIEW</code>,
<code>buildNetworkWavefrontSpaceTimeModel</code> and <code>NetworkWavefrontSpaceTimeModel</code>.</p>
<p>The network plane uses captured native XY positions. A solid mark's height shows
the first observed round with a finite value at that node. An open circle on the
plane marks a node with no finite readback. Height uses elapsed round numbers,
and dashed segments show gaps between observations. Separate replay panels hatch
finite replay values. A replay at a missing round leaves that gap intact.</p>
<p>The view requires one context graph readback with a full zero-based node layout
and valid CSR offsets and targets from the same observation frame or static
captures. Coordinates must be finite and have magnitude at most 2^52 native
units. The layout must match any declared node count. Supply at least two distinct,
nonnegative safe-integer round numbers from one series of full zero-based scalar
float32 node readbacks. Use <code>valuesCapture</code> to identify the series when several
are present. A tap after zero-based loop iteration <code>i</code> records completed round
<code>i + 1</code>. An explicit <code>&#x3C;name>-round-&#x3C;round></code> capture ID can identify a round tap
when producer loop metadata is absent. Finalization and loop-gate captures are
excluded, and the declared iteration axis size bounds round numbers when present.
Encoded graphs require structured loop nodes. Matching replay captures are optional.</p>
<p>The full-size view draws up to 512 edges, 256 reached nodes, 96 nodes without a
finite readback, 40 observation ticks, 40 missing-range marks and three replay
panels. A datum pin in the <code>node</code> key space or a single resolved node selection
can retain one additional node mark. Projection and replay picks use absolute
node keys. The model retains the complete geometry, node arrival values,
observed round numbers, inclusive missing ranges and matching replay captures.
It uses captures already on the host. Replace the loaded record object when
updating its captures so the view rechecks the evidence.</p>
<p>The existing frame view and generic fallbacks have default priority, including
for thumbnails. The checked-in Chicago reachability archive has only an end
readback and uses the existing iterations fallback. To show this projection in
an example, use an archive with numbered round taps.</p>
<h3 id="gpunetworkcentrality"><code>GPUNetworkCentrality</code></h3>
<p>Measure outward closeness of sampled pivot intersections from weighted road searches over the network and its transpose.</p>
<p><a href="/luma-contributors/fn/network-centrality">View Network centrality (result)</a></p>
<p>Radius-bounded betweenness and closeness centrality of a directed weighted CSR network, exact from every
node as a pivot or estimated from a sample. Distance-only requests need forward CSR alone
(<code>topology</code>) and <code>pivotNodes</code>. Node or edge betweenness additionally requires its exact transpose
(<code>reverseTopology</code>, the same edges reversed with bitwise-identical weights, for example from
prepared sorted records); an undirected network listing both directions with equal weights may
pass one topology twice. Outputs (at least one): <code>betweenness</code> (per node), <code>closeness</code>,
<code>harmonicCloseness</code> and <code>reachedCounts</code> (per pivot), and <code>status.converged</code>.</p>
<p>Optional one-row <code>uint32</code> <code>output.status.iterationLimitReached</code> records any reachability,
path-count or dependency phase that exhausted its round budget. It can be requested without
<code>converged</code> or <code>zeroWeightCycle</code>. A detected zero-weight cycle alone clears <code>converged</code> and sets
<code>zeroWeightCycle</code>, while leaving <code>iterationLimitReached = 0</code>; more rounds cannot fix that cycle.
If different batches encounter both conditions, both diagnostic flags can be 1. A zero limit flag
alone does not certify defined betweenness; request <code>converged</code> or <code>zeroWeightCycle</code> as well. The contributor
publishes incumbent centralities on a round-limit exit and rewrites every requested port on each
encoding. The graph operation has the same ports. The CPU twin runs to completion when
<code>maximumIterations</code> is omitted; an explicit value bounds search rounds with 256-slot local
queues (<code>localIterations</code> defaults to 16), and independently bounds each dependency phase
to one edge per round. It sets <code>iterationLimitReached</code> when any frontier remains at that budget;
a zero-cycle result alone does not set the limit flag. Status views must use separate physical
buffers from inputs and other outputs, even when imported with different graph IDs.</p>
<p>Pivots run <code>laneCount</code> at a time (default <code>recommendLaneCount()</code>, about 1M expanded nodes per batch; closeness
outputs are bit-identical for every lane count). Each batch runs one lane-expanded <code>GPUNetworkReachability</code>
(<code>costLimit</code> is the radius, <code>maximumIterations</code> and <code>localIterations</code> as there; the defaults are 64 and 16).
Closeness comes straight from those costs: one workgroup per lane reduces the reached count, cost sum and
harmonic sum in a fixed order. The direct graph and the continuation scale large partial cost sums before
addition and carry the scale through the closeness division. A pivot that reaches four nodes at cost
<code>2^126</code> each therefore has closeness <code>2^-126</code>, even though the sum exceeds float32 range. Ordinary
costs keep the same float32 additions and division. Betweenness adds Brandes' (2001) accumulation on
the tight edges, those with <code>cost[u] + weight == cost[w]</code> in f32, with either a strict cost increase
or an exactly zero-weight edge on an equal-cost plateau, exactly as the relaxation computes it. The
sigma phase (path counts) is a push-ready, pull-sum frontier schedule: a node is queued when its last tight
predecessor releases it through an <code>atomicSub</code> on a counter that starts at its tight in-degree, then sums
its predecessors' sigma in reverse-CSR order. The delta phase mirrors it from the nodes without tight
out-edges, summing <code>sigma(v) / sigma(w) * (1 + delta(w))</code> in forward-CSR order. Each batch adds the
lane-ordered sum of its deltas (skipping each lane's own pivot) times <code>betweennessScale</code> to the output,
zeroed once, so results are deterministic for a given <code>laneCount</code>. Both phases use <code>maximumIterations</code>
rounds each, one pipeline for every round and batch. Scratch memory is the frontier state, three
<code>laneCount * nodeCount</code> word arrays, and a packed copy of both CSRs made once per encoding.</p>
<p>Compile cost: every round of every batch is an unrolled command node, so the graph holds about
<code>batchCount * phases * min(maximumIterations, nodeCount)</code> nodes, where <code>phases</code> is 1 for the reachability search
alone and 3 with betweenness (search, sigma and delta), plus a few nodes per batch. The exact count is the
read-only property <code>estimatedCommandNodeCount</code>, and the constructor throws above 32,768 nodes (for example 64
batches x 3 phases x 1,000 rounds would be about 192,000). Exact all-pivot betweenness on graphs above roughly
15,000 to 20,000 nodes with the default <code>laneCount</code> now exceeds the cap, so large graphs need sampled pivots, a
lower <code>maximumIterations</code> or a higher <code>laneCount</code>. A graph continuation (re-entering the graph until
convergence, which would remove the need to unroll rounds) would remove the limit, but the published luma.gl
compiler does not provide one yet. Per-dispatch gating exists but does not reduce the node count.</p>
<p>Conventions (oracle <code>test/oracles/network-centrality.py</code>, networkx 3.7):</p>
<ul>
<li>Betweenness equals <code>networkx.betweenness_centrality(G, weight='weight', normalized=False)</code> on a <code>DiGraph</code> when
every node is a pivot, and <code>betweenness_centrality_subset(G, sources=pivots, targets=list(G), ...)</code> for a
sample, times <code>betweennessScale</code>. Endpoints are not counted and no 1/2 factor is applied (halve the result for
an undirected graph that lists both directions). For estimates from a sample use
<code>sampling: 'sampled'</code> and <code>betweennessScale: nodeCount / pivotCount</code>. Request
<code>output.status.approximation</code>: it records declared sampling provenance, independently of convergence.
The default <code>'exact'</code> is not a coverage audit; even nodeCount duplicate pivots do not prove coverage.
Claim whole-network exactness only after verifying that every vertex appears exactly once.</li>
<li>Distance-only outputs (closeness, harmonic closeness and reached counts) need only the forward
topology. Node or edge betweenness requires the exact transpose as <code>reverseTopology</code>.
Distances run outward from the pivots. networkx's <code>closeness_centrality</code> and <code>harmonic_centrality</code> on a
<code>DiGraph</code> use incoming distances, so the oracle compares with <code>nx.closeness_centrality(G.reverse(), u=p, distance='weight', wf_improved=False)</code> and
<code>nx.harmonic_centrality(G.reverse(), nbunch=[p], distance='weight')[p]</code>. Swap <code>topology</code> and <code>reverseTopology</code>
to get networkx's incoming convention. <code>closeness</code> is <code>(r - 1) / S</code> for <code>r</code> reached nodes (the pivot
included) and cost sum <code>S</code>, 0 when <code>S</code> is 0; the Wasserman-Faust factor is not applied.</li>
<li><code>costLimit</code> (a one-row per-frame view) is an inclusive radius: nodes beyond it and paths longer than it
are not counted. networkx has no radius option; the oracle uses an explicit Brandes over a cutoff search
that equals networkx when the radius is infinite.</li>
<li>Edges of weight exactly zero between two nodes of equal cost are tight and
are counted like any other edge on a shortest path: on <code>s -1-> a -1-> m -0-> t -1-> u</code> the pivot <code>s</code> gives
<code>a</code>, <code>m</code>, <code>t</code> the dependencies 3, 2, 1, as networkx does. A positive weight below half an ulp of the cost,
which float32 absorbs (1 at a cost of 2^24, 3 mm at 100 km in metres), is never tight: the edge is left out of
the path counts, a node reached only across it is a root with one path, and the run still converges.
Counting zero-weight edges needs the zero-weight tight edges to form no
cycle. With a cycle (an undirected zero-weight edge listed in both directions is one) the number of shortest
paths is not defined (networkx requires positive weights for the same reason): <code>status.zeroWeightCycle</code> is 1,
<code>status.converged</code> is 0 and the betweenness values are incomplete. Give such edges a positive weight or merge
their end nodes. Self-loops are never on a shortest path. Harmonic closeness skips nodes of cost 0, and
parallel edges count as separate paths.</li>
<li>Out-of-range pivots are ignored and their per-pivot rows are 0. <code>status.converged</code> is 1 when every batch's
reachability and, with <code>betweenness</code>, both phases finished within <code>maximumIterations</code> and ordered every
reached node.</li>
<li>Path counts (sigma) are a float32 mantissa with a separate base-2 exponent: exact below 2^24 paths per pair,
rounded to 24 bits beyond, and never out of range (the corner-to-corner count of a 67 x 67 unit lattice
exceeds the float32 maximum). Delta rounds once per division (within 2.5 ULP in WGSL), addition
and multiplication and once per added term, all terms positive, so a node's relative error is at most
<code>h (7 + K) 2^-24</code> for a longest tight chain of <code>h</code> hops and largest tight out-degree <code>K</code>, plus
<code>(pivotCount + 2) 2^-24</code> for the sum over pivots.</li>
<li>The sigma and delta phases run one hop per round (<code>localIterations</code> applies to the search only), so
a node's sum reads its predecessors' values only after a dispatch boundary; each phase needs about
<code>h + 1</code> of the <code>maximumIterations</code> rounds for a longest tight chain of <code>h</code> hops.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkCentrality} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {CPUNetworkReachabilityInput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkTopology} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Pass prepareNetwork's result here. Keep uploads alive until the application tears down the graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">forward</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">reverse</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">packed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">])</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-offsets\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: packed.offsets.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: packed.offsets});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-neighbors\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: packed.neighbors.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: packed.neighbors});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-weights\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: packed.weights.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: packed.weights});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {offsets: offsets.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), neighbors: neighbors.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: weights.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> forwardTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'centrality-forward'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, prepared.forward);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reverseTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'centrality-reverse'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, prepared.reverse);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nodeCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> prepared.forward.offsets.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> -</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pivotRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// nonempty sampled vertex rows, not application IDs</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pivots</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled-pivots'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: pivotRows.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: pivotRows});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pivotView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> pivots.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> betweennessBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled-betweenness'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: nodeCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> closenessBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled-closeness'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: pivotRows.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> approximationBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled-approximation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> convergedBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled-converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> betweenness</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> betweennessBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> closeness</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> closenessBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> approximation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> approximationBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> convergedBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCentrality</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: forwardTopology, reverseTopology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pivotNodes: pivotView, sampling: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampled'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, betweennessScale: nodeCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> pivotRows.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {betweenness, closeness, status: {converged, approximation}}}));</span></span></code></pre>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUNetworkCentrality */}</p>
<p><a href="/luma-contributors/fn/network-centrality">View Network centrality (datum)</a></p>
<p><a href="/luma-contributors/fn/network-centrality">View Network centrality (formula)</a></p>
<p><a href="/luma-contributors/fn/network-centrality">View Network centrality (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-centrality">View Network centrality (graph)</a></p>
<h3 id="gpunetworkcentralityschedulestep"><code>GPUNetworkCentralityScheduleStep</code></h3>
<p><a href="/luma-contributors/lens/gpu-network.network-centrality-schedule-step">View network centrality schedule step (result)</a></p>
<p><code>planNetworkCentralitySchedule({pivotCount, laneCount})</code> lazily partitions pivot rows into fixed-lane
submissions. Compile one step, upload each batch into its pivot buffer, pad the final batch with
<code>0xffffffff</code>, update the one-word <code>reset</code> view, and submit the same graph on the same queue. Set reset
nonzero only on the first submission of a run. Node/edge betweenness and status accumulate on GPU;
per-pivot outputs describe the current batch and must be copied or consumed before the next submission.</p>
<p>For sampled estimates keep <code>betweennessScale = nodeCount / originalPivotCount</code> across all steps.
Each batch must still converge within <code>maximumIterations</code>. <code>createNetworkCentralityContinuation</code>
provides host-controlled continuation for longer paths. Do not interleave runs sharing output buffers;
inspect the final accumulated status before consuming the result.</p>
<p>Construction captures continuation options and port bindings. Each batch reads the current contents of
the captured GPU views. The optional <code>output.status</code> map accepts <code>converged</code>, <code>zeroWeightCycle</code>,
<code>iterationLimitReached</code>, and <code>approximation</code>.</p>
<p>Continuation owns the command encoder for each submission and destroys it when the submission attempt ends, including on an encoding error.
Once <code>runner.destroy()</code> starts, the runner is closed to new batches. Teardown attempts every compiled
graph and owned buffer, reports cleanup failures together, and retries failed disposals on a later
<code>destroy()</code> call. If construction and cleanup both fail, the thrown <code>AggregateError</code> includes the
original construction error as <code>cause</code> and provides <code>retryCleanup()</code>. Call that method on the
original error to retry the remaining disposals. It throws an <code>AggregateError</code> if any still fail and
can be called again. After successful cleanup, further calls have no effect.</p>
<p>Continuation accepts each planner descriptor directly: upload that step's pivots, then
<code>await runner.runBatch(step)</code>. The planner emits <code>reset: 1</code> for the first batch and <code>reset: 0</code> for
later batches. The runner also accepts booleans: <code>true</code>/<code>1</code> replaces totals and status (the default
when reset is omitted); <code>false</code>/<code>0</code> adds node/edge totals, takes the minimum <code>converged</code>, and retains
earlier failure and approximation flags. Its per-pivot outputs still describe only the current batch.</p>
<h4 id="gpu-gated-dependency-windows">GPU-gated dependency windows</h4>
<p>The continuation bounds each phase of a pivot batch with <code>maximumIterations</code> (1 to 4,294,967,294,
defaulting to the topology node count). Each window contains at most <code>roundsPerStep</code> rounds
(1 to 1,023, default 64) and reads one <code>uint32</code> frontier count. Frontier and score storage persist
across windows. A phase that exhausts its budget publishes incumbent scores with
<code>output.status.iterationLimitReached = 1</code> when that status view is supplied. Zero-weight cycles
have a separate status flag.</p>
<p>With luma.gl 10.0.0, the public runner uses conditioned dispatch in every phase, including when
the optional boolean <code>iterationBatch</code> is set to <code>true</code>. This lets the runner destroy the command
encoder if encoding throws.</p>
<p>The internal <code>GPUIterationBatch</code> pilot applies only to the sigma (path-count) and delta (dependency
accumulation) phases when either node or edge betweenness is requested and the topology node count
times the pivot view capacity is at most 256. Cost search and larger expanded frontiers use
conditioned dispatch. The pilot reuses the existing kernels, tight-edge order and scratch layout.
A GPU acknowledgement records the next queue count, queue parity and phase flag. A zero count
gates the remaining visits in that window. Between windows, the carry pass rebases the queue and
clears stamps. The pilot caches a batch for each required window length, including a shorter
final window, and releases them with the runner.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUNetworkCentralityScheduleStep */}</p>
<p><a href="/luma-contributors/lens/gpu-network.network-centrality-schedule-step">View network centrality schedule step (datum)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.network-centrality-schedule-step">View network centrality schedule step (formula)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.network-centrality-schedule-step">View network centrality schedule step (kernel)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.network-centrality-schedule-step">View network centrality schedule step (graph)</a></p>
<h3 id="gpunetworkpathextraction-gpunetworkserviceareas-gpunetworkneighborhood-and-gpunetworkanalyticscolumns"><code>GPUNetworkPathExtraction</code>, <code>GPUNetworkServiceAreas</code>, <code>GPUNetworkNeighborhood</code>, and <code>GPUNetworkAnalyticsColumns</code></h3>
<p>Network analysis over the same directed CSR road network as <code>GPUNetworkReachability</code>.</p>
<ul>
<li>
<p><code>GPUNetworkPathExtraction</code> walks a reachability predecessor array from per-frame targets. It
publishes ordered (source to target) node lists and resolved CSR edge lists as <code>GPUCompactOutput</code>s,
together with per-target offsets, costs, and found flags. Each walk is bounded by a compile-time
<code>maximumPathLength</code>, which defaults to 1024 on both CPU and GPU. Walk truncation sets optional
<code>status.candidateOverflow</code> on both GPU ports independently of final <code>status.overflow</code>, which
reports insufficient output capacity or an unrepresentable total. When a batch requires more than
4,294,967,295 node rows, the CPU twin throws and the GPU suppresses the batch with overflow flags.
Split the targets into smaller batches and retry in either case. The per-target <code>lineOffsets</code>,
<code>pathCosts</code> and <code>pathFound</code> are in <code>output</code>, and <code>targetCount</code> is a number or a one-row view.
Pass the search's <code>output.status.converged</code> flag as <code>predecessorsComplete</code>. A value of 0 clears
the found flags because a chain can end at a node the truncated search never linked.</p>
<p>Routing readouts must check search convergence and <code>candidateOverflow</code> before treating an empty
path as unreachable. After a converged search, each target with <code>pathFound=1</code> keeps its certified
cost even if another target loses its walk. Candidate and final capacity flags describe the
batch, so unfound targets are qualified as “incomplete batch” rather than assigned an individual
failure. The explorer and showcase distinguish walk-budget loss (4096 nodes per explorer path,
2048 per showcase path) from final output capacity loss; geometry statistics require complete
output. The showcase clears its turn-comparison chart whenever either route lacks a usable edge
sequence. Only a completed search without batch loss reports “no route found” for <code>pathFound=0</code>.
The path-extraction lens retains the candidate flag and refuses captures whose walk budget was
exhausted.</p>
</li>
<li>
<p><code>GPUNetworkServiceAreas</code> assigns every node from its nearest per-frame facility along the supplied
CSR direction (outgoing: facility to node; incoming: node to facility). Assignment values are
facility-table rows. The label pass chooses the smallest facility row from tight incoming
predecessors' labels and any facility seeds at the node whose seed cost equals its shortest cost.
An edge is tight when adding its weight to its source's shortest cost in float32 gives its target's
shortest cost. For valid CSR (non-overlapping rows), optional <code>predecessors</code> follow tight edges
within the chosen assignment back to the facility that <code>assignments</code> names. The contributor also
reports per-facility node counts and total cost served in <code>output</code>. It composes
<code>GPUNetworkReachability</code> with a frontier-based
minimum-label pass. <code>maximumLabelIterations</code> bounds the label rounds (default
<code>min(maximumIterations, 32)</code>) and <code>localIterations</code> sets the hops chained per round in both
phases (default 16), so large-diameter grids converge at the defaults.</p>
</li>
<li>
<p><code>GPUNetworkNeighborhood</code> publishes k-hop ego networks around per-frame <code>startNodes</code> (<code>startCount</code> a number or a view), with per-frame <code>k</code> up to a compile-time <code>maximumHops</code>. <code>output</code> holds hop distances, masks, and compact node and induced-edge IDs.</p>
</li>
<li>
<p><code>GPUNetworkAnalyticsColumns</code> publishes node-aligned <code>degree</code>, <code>inDegree</code> and weak <code>components</code> columns directly on the caller's <code>topology</code> (and optional <code>reverseTopology</code>) with analysis-owned kernels, so a transient CSR built in the same graph by <code>GPUCOOToCSR</code> works as well as imported buffers. A degree counts the live slots of a row (a slot whose neighbor is <code>>= nodeCount</code> is not an edge) and a self-loop slot once, the rule of <code>GPUGraphAlgorithmsDegree</code>; <code>GPUNetworkStatistics</code> counts an undirected self-loop twice. Each column can be normalized to <code>[0, 1]</code> with a GPU extent. PageRank, core number and label propagation are luma.gl <code>GPUGraphAlgorithms*</code> operations that accept only physical topology; run them from <code>@luma.gl/graph/gpu-graph-algorithms</code>.</p>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkReachability, GPUNetworkPathExtraction}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// All views are imported once into this graph. Paths and edge paths have distinct compact status.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> search</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkReachability>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> route</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkPathExtraction>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predecessors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predecessorEdges</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// authoritative CSR slots</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkReachability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">search,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">search.output, costs, predecessors, predecessorEdges, status: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">search.output.status, converged}}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkPathExtraction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">route, costs, predecessors, predecessorEdges,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  predecessorsComplete: converged}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission: check converged, both compact overflow flags and both candidateOverflow flags.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Read only each compact status.count prefix; lineOffsets describe required paths, not stored capacity.</span></span></code></pre>
<h4 id="cpu-network-execution-budgets">CPU network execution budgets</h4>
<p><code>computeNetworkFlowOnCPU</code> and <code>CPUNetworkFlowOperation</code> resolve <code>solver</code> and costed <code>mode</code> before
selecting an explicit budget. Reference and costed successive-shortest-path use
<code>maximumAugmentations</code>; uncosted parallel uses <code>maximumRelabels</code>; costed primal-dual uses
<code>maximumCostPhases</code>. The latter two modes ignore <code>maximumAugmentations</code>, including zero.
<code>auto</code> selects the same route as the contributor (including topology, mode and size triggers).
After selection, reference mode refuses <code>maximumRelaxationRounds</code>, <code>maximumRelabels</code>, <code>mode</code>
and <code>maximumCostPhases</code> in both backends. In particular, <code>maximumRelabels</code> alone does not opt
<code>auto</code> into parallel mode; select <code>solver: 'parallel'</code> to supply that budget. Both operation
forms reject incompatible reference settings at construction, before lowering or execution.
CPU parallel phases serially exhaust shortest residual paths of equal cost and hop count;
GPU phases use parallel preflow discharges, so allocation and progress can differ. An explicit
<code>maximumRelaxationRounds</code> binds each synchronous CPU search, including its final unchanged sweep.
A budget exit retains feasible flow, reports the
remaining finite demand in <code>unserved</code>, clears summary <code>complete</code> and status <code>converged</code>, and
sets <code>iterationLimitReached</code>. A finite request already served or an exhausted residual network
is complete even at the budget boundary. Omitted CPU budgets run to completion.</p>
<h4 id="gpunetworkpathextraction"><code>GPUNetworkPathExtraction</code></h4>
<p>Convert reachability predecessors and target intersections into ordered start-to-target node paths with offsets, costs and found flags.</p>
<p>For CPU reachability, explicit <code>maximumIterations</code> and per-frame <code>activeIterations</code> bind the
search to at most <code>localIterations</code> hops per round (default 32); the active count is clamped to
the compiled maximum (default 64). Explicit <code>maximumTieIterations</code> similarly bounds zero-cost
predecessor tie levels. Budget exits retain current labels, clear <code>converged</code>, and set
<code>iterationLimitReached</code>; path extraction suppresses paths when that certificate is clear.
CPU frontier scheduling is synchronous and can advance further than GPU workgroups within a
round. With no explicit CPU budgets, searches run to completion.
CPU reachability, service areas, cost matrix and cost table accept
<code>costPrecision: 'float32-per-edge' | 'float64'</code> on their inputs; their CPU operation forms
capture the same option in props.
The inclusive cutoff is the same in both modes; precision controls the addition <strong>before</strong> that
comparison and the tight-edge predecessor test. Omission preserves float64 routing arithmetic
for reachability, matrices and service areas, and float32-per-edge for tables; all final costs
are float32. GPU named forms accept only <code>'float32-per-edge'</code> and reject explicit <code>'float64'</code>
with a CPU alternative.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeNetworkReachabilityOnCPU, computeNetworkCostMatrixOnCPU,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeNetworkCostTableOnCPU, computeNetworkServiceAreasOnCPU}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> input</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {topology: {offsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), costLimit: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rounded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">input, costPrecision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32-per-edge'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> wide</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">input, costPrecision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float64'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> defaultResult</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(input);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// IEEE-754: binary64 sum of those binary32 edges = 0.5000000074505806;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rounding each addition to binary32 gives exactly 0.5, inside the inclusive cutoff.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">actual</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ArrayLike</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">expected</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[], </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">label</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (actual.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> expected.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      expected.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">some</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Object.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">is</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(actual[index], value))) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">label</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}: unexpected rows or values\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// NaN cannot match a finite expectation</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> roundedCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.10000000149011612</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> wideCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.10000000149011612</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">Infinity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(rounded.costs, roundedCosts, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32 reachability'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(wide.costs, wideCosts, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float64 reachability'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(defaultResult.costs, wideCosts, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'default reachability'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costPrecision</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32-per-edge'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float64'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkCostMatrixOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">input, costPrecision}, {rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> service</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkServiceAreasOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: input.topology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    facilities: input.startNodes, costLimit: input.costLimit, costPrecision});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkCostTableOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: input.topology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    costLimit: input.costLimit, costPrecision}, {capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> includesEndpoint</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> costPrecision </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'float32-per-edge'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> expectedCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> includesEndpoint </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> roundedCosts </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> wideCosts;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matrix.costs, expectedCosts, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">costPrecision</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} matrix\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(service.costs, expectedCosts, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">costPrecision</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} service areas\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // First table row is the complete ordered set, not just membership of target 2.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstTargets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> table.targets.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(table.offsets[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], table.offsets[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> table.costs.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(table.offsets[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], table.offsets[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(firstTargets, includesEndpoint </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">costPrecision</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} table targets\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  requireValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(firstCosts, includesEndpoint </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> roundedCosts </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.10000000149011612</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">    \`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">costPrecision</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} table costs\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Zero active rounds never certify a search, including an empty start set.
<code>unresolvedCount = 0</code> is not by itself a convergence certificate: on the zero-weight cycle
<code>0→1→0</code>, node 1 already has a predecessor after one tie hop, but its outgoing tie edge is
still pending. One tie round reports <code>[unresolvedCount, converged, iterationLimitReached] = [0, 0, 1]</code>; two report <code>[0, 1, 0]</code>.</p>
<p>For authoritative edge provenance, request reachability <code>output.predecessorEdges</code> and bind it
as extraction <code>predecessorEdges</code>, together with the same topology in <code>edges</code>. These are CSR slots,
not caller IDs. Search selects the minimum passable parallel weight and then the lowest slot on
ties; extraction validates that the supplied slot links the recorded parent and child.
The CPU extractor and CPU operation require <code>predecessorEdges</code> for edge output. In the GPU
contributor's edges-only inference, rounded cost differences can fail to identify a parallel edge
and trigger the smallest-slot fallback.</p>
<p>Per-target <code>lineOffsets</code> are required compact-row boundaries before capacity clipping. A found
path can therefore be only partially stored. For target <code>t</code>, intersect
<code>[lineOffsets[t], lineOffsets[t+1])</code> with <code>[0, status.count)</code> before slicing payloads; it is fully
stored only if its required end is within the readable prefix. For offsets <code>[0,2,3]</code> and count 1,
neither target is fully stored, even with both found flags set. Require node and edge storage
completeness before drawing complete route geometry. <code>pathFound=1</code> with a converged search still
certifies that target's cost even when another target exhausts the walk budget. Tails beyond count
are unspecified. Use <code>edgeRows</code>, not an application edge ID, to identify unresolved edges: a caller
may legitimately use <code>0xffffffff</code> as an ID.</p>
<p>If the found paths in a GPU batch require more than 4,294,967,295 node rows in total, the
checked total suppresses the entire batch, including any requested edge output. On each
bound compact output, <code>status.count</code> and optional <code>status.requiredCount</code> are zero, and
optional <code>lineOffsets</code> are zero through the terminal offset. Optional <code>output.pathFound</code> is
zero and optional <code>output.pathCosts</code> is <code>+Infinity</code> for every target. The readable payload
prefix is empty. Each bound compact output sets <code>status.overflow</code> to 1 and sets optional
<code>status.unrepresentable</code> to 1. Optional <code>status.candidateOverflow</code> still reports walk-budget
exhaustion independently.</p>
<p>Read <code>status.overflow</code> and request <code>status.unrepresentable</code> to distinguish checked-total
failure from a capacity shortfall. When <code>status.unrepresentable</code> is 1, split the targets
into smaller batches and retry before decoding paths. Treat the zero <code>status.requiredCount</code>
as a suppression value.</p>
<p>Use the public checked decoder rather than slicing the required offsets as though they were
written counts. This fixture has two found paths, required node offsets <code>[0, 2, 3]</code>, and just
one stored node. Its edge payload has its own count and offsets, independent of node capacity:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {decodeGPUNetworkPathExtractionOutput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> paths</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUNetworkPathExtractionOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ids: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), nodeRows: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), nodeDomain: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pathFound: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), lineOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  count: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  edges: {ids: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), edgeRows: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    lineOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), count: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> actual</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> paths.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">path</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({found: path.found, fullyStored: path.fullyStored,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  nodeDomain: path.nodeDomain, nodes: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">path.nodes], edges: path.edges </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fullyStored: path.edges.fullyStored, ids: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">path.edges.ids], edgeRows: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">path.edges.edgeRows],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    resolutionValidity: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">path.edges.resolutionValidity]}}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> expected</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {found: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, fullyStored: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodeDomain: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodes: [],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    edges: {fullyStored: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, ids: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], edgeRows: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], resolutionValidity: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {found: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, fullyStored: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodeDomain: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodes: [],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    edges: {fullyStored: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, ids: [], edgeRows: [], resolutionValidity: []}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (paths.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> JSON</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">stringify</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(actual) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> JSON</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">stringify</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(expected)) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Require exactly these two paths, with independently bounded node and edge payloads'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both node paths are incomplete; the first edge payload is nevertheless fully stored.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The second one-node path requires no edges and has a complete empty edge payload.</span></span></code></pre>
<p>The decoder also accepts <code>Uint8Array</code> or <code>ArrayBuffer</code> readbacks, preserving their byte window
and checking whole-element byte lengths, offsets and counts. Request <code>edges.output.edgeRows</code> from
the producer: an edge row of <code>0xffffffff</code> is unresolved, regardless of its application ID.
Require complete node storage, complete edge storage and nonzero edge <code>resolutionValidity</code>
before publishing a complete route geometry.</p>
<p><code>output.ids</code> contains caller node identities (<code>nodeIds[row]</code>, or the identity mapping when no
map is supplied); optional <code>output.nodeRows</code> separately contains raw node rows for positional
gathers. With edge extraction, <code>edges.output.ids</code> contains caller edge identities and optional
<code>edges.output.edgeRows</code> contains CSR edge slots. Each row output must match its identity output's
capacity and use a separate buffer. The CPU twin always returns <code>nodeRows</code> and, with edges,
<code>edges.edgeRows</code>; graph operations declare those ports when requested. Use rows to gather
positions or attributes, including when caller IDs happen to equal row indices.
Operation props use <code>NetworkPathExtractionNodeOperationOutput</code> for the node bag and
<code>NetworkPathExtractionEdgeOperationOutput</code> for the edge bag. Swapped row fields are rejected
by TypeScript and at runtime before lowering. Both operation forms and the contributor capture
their declared scalar fields, output/status maps and topology maps at construction; later caller
mutation cannot change validated graph declarations. Input view contents remain per-frame.</p>
<p>A stopped parent phase must not turn its unfinished chain into a route. This CPU fixture checks
that certificate wiring independently of device scheduling:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeNetworkReachabilityOnCPU, computeNetworkPathExtractionOnCPU}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {offsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> search</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology, startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {localIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumTieIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> paths</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkPathExtractionOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({predecessors: search.predecessors,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costs: search.costs, predecessorsComplete: search.converged,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">search.converged], [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">paths.pathFound], paths.count[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0], [0], 0</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// All distances are zero, but a single tie hop cannot finish the three-edge parent chain.</span></span></code></pre>
<p><a href="/luma-contributors/fn/network-path-extraction">View Network path extraction (result)</a></p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUNetworkPathExtraction */}</p>
<p><a href="/luma-contributors/fn/network-path-extraction">View Network path extraction (datum)</a></p>
<p><a href="/luma-contributors/fn/network-path-extraction">View Network path extraction (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-path-extraction">View Network path extraction (graph)</a></p>
<h4 id="gpunetworkserviceareas"><code>GPUNetworkServiceAreas</code></h4>
<p>Assign every road intersection from the nearest facility along the supplied directed CSR, with
facility-table rows, minimum costs and optional service totals.</p>
<p>With a certified topology, <code>topologyComplete</code> exposes the producer's one-row
<code>topology.status.complete</code> view. A supplied one-row uint32 <code>output.status.inputIncomplete</code> is
written on each submission and is one when that certificate is zero. Assignments, costs, totals
and convergence describe the retained CSR. Check the certificate before using them as whole
service areas.</p>
<p>With <code>output.predecessors</code>, tie levels and costs require one storage binding of <code>8 * nodeCount</code>
bytes. Labels and weights require a separate binding of <code>4 * (nodeCount + edgeCount)</code> bytes, so
the combined node and stored edge count must be at most 33,554,432 at construction. Without
predecessors, node and edge bindings are sized independently. Graph declaration checks against the
actual device limit (134,217,728 bytes per storage binding on the default device).</p>
<p>“Nearest” needs a travel direction: <strong>facility → node uses outgoing CSR; node → facility uses
incoming CSR</strong>. A converged answer can still answer the opposite journey. For costs alone use
multi-source reachability; request service areas when the winning facility is also needed.
Upload the independently prepared layouts above, then choose explicitly:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkReachability, GPUNetworkServiceAreas, computeNetworkServiceAreasOnCPU}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkTopology} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {CPUNetworkReachabilityInput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Reuse prepareNetwork and uploadNetwork printed above (typed inputs for this standalone fence).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNetwork</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">vertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[], </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">edges</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">cost</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}[]) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">forward</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">reverse</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">packed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNetworkReachabilityInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {source: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, target: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cost: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, id: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {source: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, target: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cost: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, id: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outgoing</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-outgoing'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, prepared.forward);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incoming</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadNetwork</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-incoming'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, prepared.reverse);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facilities'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: facilities});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// SAME facility-table rows in all three calls</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> costsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> labelsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> completeBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costsOnly</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> costsBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs-only'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outwardCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> costsBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'outward-costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inwardCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> costsBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'inward-costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outwardAssignments</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> labelsBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'outward-assignments'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inwardAssignments</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> labelsBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'inward-assignments'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costsOnlyComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> completeBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs-only-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outgoingComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> completeBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'outgoing-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incomingComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> completeBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'incoming-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkReachability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs-from-facilities'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, topology: outgoing,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: facilityView, output: {costs: costsOnly, status: {converged: costsOnlyComplete}}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkServiceAreas</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-to-node'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, topology: outgoing, facilities: facilityView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs: outwardCosts, assignments: outwardAssignments, status: {converged: outgoingComplete}}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkServiceAreas</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'node-to-facility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, topology: incoming, facilities: facilityView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs: inwardCosts, assignments: inwardAssignments, status: {converged: incomingComplete}}}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// For costs-only node → facility, use incoming with the SAME facilityView as startNodes.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outward</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkServiceAreasOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: prepared.forward, facilities});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inward</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkServiceAreasOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: prepared.reverse, facilities});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [outward, inward]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (result.converged[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Withhold unfinished facility allocation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> assignment</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> result.assignments[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// facility TABLE row, not a vertex row</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (assignment </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(facilities[assignment], result.costs[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>For this direction fixture, prepare <code>0→1→2</code> with costs <code>2,5</code>: facility <code>[2]</code> gives outward costs
<code>[Infinity,Infinity,0]</code> and inward costs <code>[7,5,0]</code>, with convergence 1 in both cases. On the
asymmetric fixture <code>0→1:2, 1→0:8, 1→2:3, 2→1:9</code>, facilities <code>[2,0]</code> give vertex 1 facility row
<strong>1</strong>, cost <strong>2</strong>, outgoing, and row <strong>0</strong>, cost <strong>3</strong>, incoming. Thus the corresponding facility
vertex rows are 0 and 2. Check convergence and <code>0xffffffff</code> before indexing <code>facilities[assignment]</code>.
The recipe below computes <strong>facility to demand</strong> travel, using outgoing roads.</p>
<p>Optional one-row <code>uint32</code> ports <code>output.status.converged</code> and
<code>output.status.iterationLimitReached</code> cover all three phases: cost relaxation, facility-label
propagation and, when requested, predecessor tie levels. <code>iterationLimitReached</code> is exactly
<code>1 - converged</code> and can be requested alone. A budget exit retains the current costs, assignments
and predecessors. With a nonzero round budget, an empty active facility set converges. Both
ports reset on every encoding.
The graph operation and CPU twin expose the same scalar ports. Explicit <code>maximumIterations</code>,
<code>maximumLabelIterations</code> and <code>maximumTieIterations</code> bind CPU cost, label and requested predecessor
phases, using synchronous hops bounded by <code>localIterations</code> (default 16). Per-frame <code>activeIterations</code>
clamps both cost and label rounds. Omitted CPU budgets retain exact traversal. On <code>0→1→2</code> with
one facility at 0, zero active rounds retain costs <code>[0, Infinity, Infinity]</code>, facility count <code>[1]</code>
and status <code>[converged, iterationLimitReached] = [0, 1]</code>; four one-hop rounds complete with
costs <code>[0, 1, 2]</code>, count <code>[3]</code> and status <code>[1, 0]</code>.
An unassigned node (<code>assignments=0xffffffff</code>) has no predecessor, even if an adjacent node is
also unassigned. On <code>0→1→2→3</code> with settled unit costs and one label hop, assignments are
<code>[0,0,NONE,NONE]</code>, parents are <code>[NONE,0,NONE,NONE]</code>, and the facility count is <code>[2]</code>.
Both operation forms capture input bindings, nested output maps and phase budgets at construction;
later props mutation does not change execution or repeated lowering. Bound input contents remain
per-frame values. The CPU twin uses float64 additions <strong>by default</strong>: float32 edges <code>0.1,0.4</code>
at cutoff <code>0.5</code> exclude the final node (sum <code>0.5000000074505806</code>). Set
<code>costPrecision: 'float32-per-edge'</code> on the pure input or named CPU props to round before the
inclusive cutoff and admit that node at <code>0.5</code>, as GPU float32 addition does. The selected
arithmetic also governs facility labels and predecessor witnesses. Likewise, on weights
<code>[1, 2**-25]</code> with cutoff <code>1</code>, the
float64 default excludes the last node, while the explicit float32-per-edge mode admits it at
cost <code>1</code>. See the <a href="#gpunetworkpathextraction">full-array precision controls</a>.
The CPU implementation caps its derived cost-hop allowance at the graph's node
count, which suffices to exhaust a nonnegative search, so large valid round budgets do not overflow
an internal hop bound. GPU round and device limits still apply to GPU construction.
When no predecessor output is requested, neither operation runs the predecessor phase and
convergence depends only on costs and labels. The pure CPU function's <code>computePredecessors: false</code>
likewise skips tie search and returns <code>NONE</code> in every uncomputed predecessor row.</p>
<p><a href="/luma-contributors/fn/network-service-areas">View Network service areas (result)</a></p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUNetworkServiceAreas */}</p>
<p><a href="/luma-contributors/fn/network-service-areas">View Network service areas (datum)</a></p>
<p><a href="/luma-contributors/fn/network-service-areas">View Network service areas (formula)</a></p>
<p><a href="/luma-contributors/fn/network-service-areas">View Network service areas (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-service-areas">View Network service areas (graph)</a></p>
<h4 id="gpunetworknearestpois"><code>GPUNetworkNearestPOIs</code></h4>
<p>Rank distinct points of interest by directed travel cost from each query node using
<code>GPUNetworkNearestPOIs</code> from <code>@luma-contributors/analysis/gpu-network</code>. Supply a weighted
CSR topology, <code>queryNodes</code>, and aligned <code>poiNodes</code> and <code>poiIds</code> views. Multiple rows with
one application ID represent different entrances to the same POI. The least-cost entrance
wins, with ties resolved by smallest input row. Equal costs between distinct identities
are ordered by unsigned ID. Zero-cost edges are traversable. Negative or nonfinite weights
are impassable, and POI rows with out-of-range nodes or ID <code>0xffffffff</code> are skipped.</p>
<p>Allocate <code>queryNodes.length * neighborCount</code> rows for each rank column. Rank <code>rank</code> of
query <code>query</code> is at <code>query * neighborCount + rank</code>. An empty rank has <code>0xffffffff</code> in
<code>output.poiIds</code> and <code>output.poiRows</code>, positive infinity in <code>output.costs</code>, and zero in
<code>output.validity</code>. Every submission overwrites all rank and status rows.</p>
<p><code>output.status</code> contains three one-row <code>uint32</code> views. <code>converged</code> covers all query
batches. <code>iterationCount</code> sums rounds that dispatched relaxation work. A batch with
no valid query nodes contributes zero rounds. If <code>iterationLimitReached</code> is one, treat
the returned ranks as the best found so far.</p>
<p>Supply at least one query and 1–64 POI rows. <code>neighborCount</code> defaults to 1 and can be
1–16. <code>maximumIterations</code> defaults to 64 with a range of 1–1024. <code>localIterations</code>
defaults to 16 with a range of 1–64 hops per round. An optional one-word
<code>activeIterations</code> view can set a smaller budget on each submission, including zero.
<code>laneCount</code> controls how many queries share a batch. Total work is limited to 32,768
command nodes, and query batches must fit the device storage bindings. View shapes and
batch settings are fixed at construction.</p>
<p>{/* lens:GPUNetworkNearestPOIs */}</p>
<h4 id="gpunetworkneighborhood"><code>GPUNetworkNeighborhood</code></h4>
<p>Find intersections within a hop radius of road-network starts and return hop distances, membership masks and induced edges.</p>
<p><a href="/luma-contributors/fn/network-neighborhood">View Network neighborhood (result)</a></p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUNetworkNeighborhood */}</p>
<p><a href="/luma-contributors/fn/network-neighborhood">View Network neighborhood (datum)</a></p>
<p><a href="/luma-contributors/fn/network-neighborhood">View Network neighborhood (formula)</a></p>
<p><a href="/luma-contributors/fn/network-neighborhood">View Network neighborhood (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-neighborhood">View Network neighborhood (graph)</a></p>
<h4 id="gpunetworkanalyticscolumns"><code>GPUNetworkAnalyticsColumns</code></h4>
<p>Compute node-aligned degree and min-max normalized columns from road connectivity.</p>
<p>Construction captures the forward and reverse topology bindings, the requested columns and status
bindings, and <code>components.maximumIterations</code>. Each execution reads the current contents of the
captured CSR views. The optional <code>components.status</code> map accepts <code>converged</code>.</p>
<p>Degree normalization returns zero for a constant column. When the maximum degree exceeds 2²⁴,
it subtracts in uint32 before converting the differences to float32 for division.</p>
<p><a href="/luma-contributors/fn/network-analytics-columns">View Network analytics columns (result)</a></p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUNetworkAnalyticsColumns */}</p>
<p><a href="/luma-contributors/fn/network-analytics-columns">View Network analytics columns (datum)</a></p>
<p><a href="/luma-contributors/fn/network-analytics-columns">View Network analytics columns (formula)</a></p>
<p><a href="/luma-contributors/fn/network-analytics-columns">View Network analytics columns (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-analytics-columns">View Network analytics columns (graph)</a></p>
<h3 id="gpunetworkstatistics"><code>GPUNetworkStatistics</code></h3>
<p>Summarize road connectivity into component counts, degree histograms and maxima in one GPU-written table of words.</p>
<p><a href="/luma-contributors/fn/network-statistics">View Network statistics (result)</a></p>
<p>Statistics for a graph panel over the same CSR as <code>GPUNetworkAnalyticsColumns</code>, reduced on the GPU
into one caller-owned <code>uint32</code> summary. It reports live node, edge and slot counts, weak component
count and largest component size, isolated nodes, maximum degrees, out-, in- and total-degree
histograms (<code>'linear'</code> or <code>'log2'</code> bins), and the modularity of a caller-supplied community
labeling. Optional <code>nodeMask</code> and <code>edgeMask</code> restrict every statistic to live rows. Components run analysis-owned masked minimum-label propagation over weak adjacency, so masking
a bridge node splits its component; labels remain incumbents until <code>componentsConverged</code> is true. Modularity is accumulated with exact integer atomics and a fixed-order f32 finish,
so it is deterministic. On undirected graphs a self-loop adds 2 to the degree, the histograms, the
maxima and the modularity volumes, as in networkx and <code>GPUGraphAlgorithmsModularity</code>; slot and edge counts count
the stored slot once. (The <code>degree</code> column of <code>GPUNetworkAnalyticsColumns</code> counts a self-loop slot once,
as <code>GPUGraphAlgorithmsDegree</code> does, so the two differ on nodes with self-loops.) The resolution
and linear bin width are per-frame parameters (<code>getGPUNetworkStatisticsParameterValues</code>). Read the
summary back and decode it with <code>decodeGPUNetworkStatisticsFromBytes</code> (or the checked words reader). Scratch (the masked adjacency, labels
and convergence flag) is graph transients; the contributor owns no buffers. Components run at most
<code>maximumComponentIterations</code> rounds.
The statistics packer requires resolution finite after float32 conversion. <code>degreeBinWidth</code> must be
finite; after flooring and clamping to at least 1 it must fit uint32 (at most 4,294,967,295).
Use the same <code>degreeBinCount</code> for allocation, construction and decoding: 64 bins need
<code>getGPUNetworkStatisticsLength(64)</code> words, including all three histograms. Successfully read the
whole summary before decoding; an unread or truncated summary cannot certify zero counts.
Prefer <code>decodeGPUNetworkStatisticsFromBytes({bytes: await buffer.readAsync()})</code> for byte reads
or <code>decodeGPUNetworkStatisticsWords(words)</code> for an exact logical uint32 view.
Numeric word arrays are also accepted. The logical layout is
16 header words plus three degree histograms; bin counts are integers in 1–4,096. On an exact
record the decoder can infer <code>(wordLength - 16) / 3</code>. Bound the logical view before decoding padded storage.
The slot loops are load-balanced, so a hub row spreads over many workgroups; <code>topology.offsets</code> must be non-decreasing.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkStatistics, decodeGPUNetworkStatisticsFromBytes, getGPUNetworkStatisticsLength}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> degreeBinCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'stats'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNetworkStatisticsLength</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(degreeBinCount)});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, degreeBinCount, degreeBinning: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'log2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: summary.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Call only after the application has submitted and awaited the encoding.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> summary.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUNetworkStatisticsFromBytes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({bytes}, {degreeBinCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">statistics.componentsConverged) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Component summary is incomplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> statistics;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPUNetworkStatistics */}</p>
<p><a href="/luma-contributors/fn/network-statistics">View Network statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/network-statistics">View Network statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/network-statistics">View Network statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-statistics">View Network statistics (graph)</a></p>
<p>{/* parameters: GPUNetworkStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworkstatistics-parameters"><code>GPUNetworkStatistics</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkStatistics</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkStatisticsParameterValues(settings?)</code>, writes <code>GPU_NETWORK_STATISTICS_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkStatisticsParameterValues</code>:</p>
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
<td><code>resolution</code> (optional)</td>
<td><code>number</code></td>
<td>Modularity resolution <code>gamma</code>, finite in float32. Defaults to 1.</td>
</tr>
<tr>
<td><code>degreeBinWidth</code> (optional)</td>
<td><code>number</code></td>
<td>Finite linear degree bin width, floored and clamped to at least 1; encoded width at most 4294967295. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpustreetstatistics"><code>GPUStreetStatistics</code></h3>
<p>Summarize grouped physical road segments with <code>GPUStreetStatistics</code> from
<code>@luma-contributors/analysis/gpu-network</code>. Supply <code>streetOffsets</code> from zero to the number of
segment rows, with at least one street. Repeated offsets represent empty streets. Supply
<code>segmentLengths</code> and <code>segmentEndpointDistances</code> in the same spatial model and unit.
For two-way streets, supply each physical segment once. Zero-length measurement views
must belong to the graph and may start at the end of their backing buffer.</p>
<p>Each output column has one row per street. <code>segmentCount</code> counts all assigned rows.
<code>validCount</code> counts rows with zero or normal float32 measurements satisfying
<code>0 &#x3C;= endpointDistance &#x3C;= segmentLength &#x3C;= 2^95</code>. The length cap keeps both reduction
totals representable for supported segment counts. <code>sum</code> and <code>mean</code> use the accepted segment
lengths, and <code>mean</code> divides by <code>validCount</code>. <code>circuity</code> divides total segment length by
total endpoint distance over the same accepted rows. A zero distance sum or a ratio above
<code>2^127</code> yields NaN for circuity. A street with no accepted rows writes a zero sum, NaN
mean and circuity, and zero <code>output.validity</code>.</p>
<p>Malformed offsets invalidate the whole partition. The one-row <code>output.status.complete</code>
is one when the partition is valid, every supplied segment is accepted, and every defined
circuity fits the limit. A street may still have usable length results when completeness
is zero. View lengths stay fixed while offsets and measurements may change on replay.
Device storage bindings bound the view sizes.</p>
<p>{/* lens:GPUStreetStatistics */}</p>
<h3 id="gpustreetsimplification"><code>GPUStreetSimplification</code></h3>
<p><code>GPUStreetSimplification</code> from <code>@luma-contributors/analysis/gpu-network</code> contracts eligible
degree-two physical street chains. A degree-two node contracts when its two distinct links
permit matching directed continuations. Parallel links to the same neighbor, self-loops and
explicitly preserved nodes are barriers. A pure cycle becomes a loop anchored at its lowest
original node row. Retain the original node table for endpoint identities and isolated nodes.</p>
<h4 id="gpustreetsimplification-parameters"><code>GPUStreetSimplification</code> parameters</h4>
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
<td><code>edgeNodes</code></td>
<td><code>GraphDataView&#x3C;'uint32x2'></code></td>
<td>Original endpoint node rows. Supply one row per physical link, including a two-way link once.</td>
</tr>
<tr>
<td><code>edgeIds</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Application ID per physical link. IDs may repeat. <code>0xffffffff</code> is reserved.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td><code>GraphDataView&#x3C;'float32x2'></code></td>
<td>Forward and reverse costs in endpoint order. Positive infinity closes one direction.</td>
</tr>
<tr>
<td><code>nodePositions</code></td>
<td><code>GraphDataView&#x3C;'float32x2'></code></td>
<td>XY by original node row in one planar native frame.</td>
</tr>
<tr>
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Planar coordinates with the native metric.</td>
</tr>
<tr>
<td><code>preservedNodes</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Nonzero flags preserve origins, destinations and other significant nodes.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUStreetSimplificationOutput</code></td>
<td>Chain rows, ordered CSR provenance and scalar status views.</td>
</tr>
</tbody>
</table>
<p>Allocate <code>ids</code>, <code>chainNodes</code>, <code>chainCosts</code> and <code>endpointBearings</code> with the same chain capacity.
Rows sort by <code>ids</code>, the canonical outward half-edge encoded as twice the original edge row
plus one for reverse order. <code>chainNodes</code> holds the chain endpoints and <code>chainCosts</code> holds both
directional float32 tree sums. <code>endpointBearings</code> holds the outward XY displacement of the first
usable segment at each end, in input units. Coincident segments are skipped. An entirely
coincident chain has zero bearing vectors.</p>
<p>Allocate chain capacity plus one row for <code>chainOffsets</code> and one row per input physical edge for
each provenance column. Read the chain prefix through <code>status.count</code> and the provenance prefix
through <code>chainOffsets[status.count]</code>. <code>sourceEdgeIds</code> and <code>sourceEdgeRows</code> identify the application
edge and original physical row respectively. <code>sourceEdgeDirections</code> is 0 in source endpoint order
and 1 in reverse order. Each published chain has its full provenance.</p>
<p><code>status.requiredCount</code> reports the count before truncation, <code>status.overflow</code> flags omitted chains
and <code>status.invalidCount</code> counts rejected physical links. Zero chain capacity still reports the
required count and any losses. A complete result accepts every edge,
publishes every chain and preserves directed reachability between retained nodes. Routing that
depends on the original per-edge float32 rounding and tie order must use the original directed
graph in its original order. The instance's <code>routingSource</code> retains the input <code>edgeNodes</code>,
<code>edgeIds</code>, <code>weights</code> and <code>nodeCount</code> for constructing that graph. A scalar <code>chainCosts</code> shortcut
can change the winning route.</p>
<p>The physical edge and output chain capacities are each capped at 2^20 rows, and the node table
at 2^22 rows. Each of the two gated doubling stages takes at most
<code>ceil(log2(max(1, edgeCount)))</code> rounds. Costs may be zero, normal nonnegative float32 up to
2^95, or positive infinity for a closed direction. Every physical edge needs an open direction.
Each coordinate component must be zero or have magnitude between 2^-103 and 2^120, inclusive,
so nonzero component differences remain normal. Invalid nodes referenced by links, invalid
coordinates, reserved application IDs and invalid costs reject those links. Device storage
bindings also apply. View extents stay fixed while contents may change on replay.</p>
<p>{/* lens:GPUStreetSimplification */}</p>
<h3 id="gpustreetturnangles"><code>GPUStreetTurnAngles</code></h3>
<p><code>GPUStreetTurnAngles</code> from <code>@luma-contributors/analysis/gpu-network</code> evaluates caller-requested
directed transitions using the terminal segments of simplified chains. Use <code>GPUStreetStatistics</code>
alongside it with separate physical length and distance inputs when length and circuity are needed.</p>
<h4 id="gpustreetturnangles-parameters"><code>GPUStreetTurnAngles</code> parameters</h4>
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
<td><code>streets</code></td>
<td><code>Pick&#x3C;GPUStreetSimplificationOutput, 'chainNodes' | 'chainCosts' | 'endpointBearings' | 'status'></code></td>
<td>Chain columns and all five simplification status words.</td>
</tr>
<tr>
<td><code>turnPairs</code></td>
<td><code>GraphDataView&#x3C;'uint32x2'></code></td>
<td>Incoming and outgoing oriented chain rows. Encode each as twice the chain row plus one for reverse travel.</td>
</tr>
<tr>
<td><code>turnOffsets</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Nondecreasing CSR partition from zero through the pair count, with at least one group.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUStreetTurnAnglesOutput</code></td>
<td>Per-pair signed angles, per-group summaries and scalar status views.</td>
</tr>
</tbody>
</table>
<p><code>signedAngles</code> has one radian angle per pair. Counterclockwise turns in XY are positive, straight
travel gives zero and exact U-turns give +π. Near reversal, an integer orientation predicate
recovers the sign from the stored float32 displacements. Out-of-range pairs, closed directions,
mismatched junctions, missing bearings and near reversals outside the predicate's exponent span
yield NaN. Pair and group counts are each capped at 2^22, the input chain capacity is capped at
2^20, and device storage bindings apply. The supplied terminal vectors must have normal nonzero
magnitudes up to 2^121 to represent a usable bearing.</p>
<p>Each group gets a <code>validCount</code>, an absolute angle <code>sum</code> and <code>mean</code>, and a <code>validity</code> flag. Empty
groups have zero sum, NaN mean and zero validity. A malformed partition suppresses all angles
and sets every group sum and mean to NaN. A valid pair inside a partial chain prefix can still
contribute. <code>status.inputIncomplete</code> reports an incomplete chain input. For a well-formed
partition <code>status.invalidCount</code> counts rejected pairs. <code>status.complete</code> requires a valid
partition, all pairs usable and a complete chain input.</p>
<p>{/* lens:GPUStreetTurnAngles */}</p>
<h3 id="gpunetworksubgraphfilter"><code>GPUNetworkSubgraphFilter</code></h3>
<p>Keep road edges and intersections that pass range predicates, returning consistent node and edge masks with live counts.</p>
<p><a href="/luma-contributors/fn/network-subgraph-filter">View Network subgraph filter (result)</a></p>
<p>Turns attribute and time predicates on node and edge rows into a consistent induced subgraph of a forward CSR network.</p>
<ul>
<li>Node <code>v</code> is live when its caller <code>nodeMask</code> is nonzero and every enabled node range accepts its f32 column value. Ranges are half-open (<code>min &#x3C;= value &#x3C; max</code>); NaN never passes.</li>
<li>Slot <code>u -> v</code> is live when its caller mask is nonzero, every enabled edge range and time gate accepts it, and both endpoints are live. The f32 <code>edgeTimes</code> window and the exact Int64 <code>edgeTimeWords</code> window are closed (<code>start &#x3C;= t &#x3C;= end</code>).</li>
<li>Undirected graphs list each edge in both slots. By default an edge is live only if both slots pass, so <code>edgeMask</code> is always symmetric; set <code>pairUndirectedSlots: false</code> to skip the O(degree) pairing when columns are already symmetric.</li>
<li><code>dropIsolated</code> also kills nodes with no live incident slot.</li>
<li>Prefer <code>nodeAttributeRanges</code>, <code>edgeAttributeRanges</code> (half-open, in their attribute columns'
units), and <code>closedEdgeTimeWindow</code> (closed, in <code>edgeTimes</code> units). Attribute bounds round upward
to float32; the closed time start rounds upward and its end downward, preserving the requested
membership on stored float32 columns.</li>
<li>Ranges live in one f32 <code>parameters</code> view (<code>getGPUNetworkSubgraphFilterParameterValues</code>) and the time-word window in <code>uint32Parameters</code> (<code>getGPUTimeWindowFilterWordParameterValues</code>); rewriting them never recompiles.</li>
<li>Outputs: <code>output.nodeMask</code> and <code>output.edgeMask</code> (1 live, 0 dead; feed <code>GPUNetworkStatistics</code> and <code>filterMask</code>), <code>counts</code> (decode with <code>decodeGPUNetworkSubgraphFilterCountsWords</code>), compact <code>liveNodes</code> and <code>liveEdgeSlots</code> (stable ascending, overflow-reporting), and an <code>inducedTopology</code> (<code>offsets</code>, <code>neighbors</code> over the original node ids, optional <code>sourceSlots</code>, <code>status.overflow</code>) built with a prefix sum over live degree. Rows past the live totals (<code>edgeMask</code> slots past <code>offsets[nodeCount]</code>, induced CSR rows past the live slot count) are written every frame: 0 and <code>0xffffffff</code>.</li>
<li>Before binding an <code>inducedTopology</code> to an unchecked row walker or adjacency matrix, successfully
read its <code>status.overflow</code> and require zero on that submission. Offsets retain required slot counts
on overflow and can exceed stored neighbor capacity; recheck after each changed input.</li>
<li>Results are exact: integer arithmetic and comparisons only.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkSubgraphFilter, getGPUNetworkSubgraphFilterParameterValues, decodeGPUNetworkSubgraphFilterCountsFromBytes}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// topology, population/speed columns and caller-owned output masks/counts are graph-local views.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkSubgraphFilter>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> layout</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {nodeColumnCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, edgeColumnCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, hasEdgeTimes: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'filter'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNetworkSubgraphFilterParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(layout,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {nodeAttributeRanges: [[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">Infinity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]], edgeAttributeRanges: [[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]]})});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkSubgraphFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, dropIsolated: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// inputs.nodeColumns must contain the one population column; inputs.edgeColumns the one speed column.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission, read the count allocation as four logical uint32 words.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> countBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">decodeGPUNetworkSubgraphFilterCountsFromBytes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({bytes: countBytes.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)}));</span></span></code></pre>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPUNetworkSubgraphFilter */}</p>
<p><a href="/luma-contributors/fn/network-subgraph-filter">View Network subgraph filter (datum)</a></p>
<p><a href="/luma-contributors/fn/network-subgraph-filter">View Network subgraph filter (formula)</a></p>
<p><a href="/luma-contributors/fn/network-subgraph-filter">View Network subgraph filter (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-subgraph-filter">View Network subgraph filter (graph)</a></p>
<p>{/* parameters: GPUNetworkSubgraphFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworksubgraphfilter-parameters"><code>GPUNetworkSubgraphFilter</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkSubgraphFilter</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkSubgraphFilterParameterValues(layout, state?)</code>, writes <code>getGPUNetworkSubgraphFilterParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>state</code> (<code>GPUNetworkSubgraphFilterState</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkSubgraphFilterParameterValues</code>:</p>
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
<td><code>nodeColumnCount</code></td>
<td><code>number</code></td>
<td>Number of node columns.</td>
</tr>
<tr>
<td><code>edgeColumnCount</code></td>
<td><code>number</code></td>
<td>Number of edge columns.</td>
</tr>
<tr>
<td><code>hasEdgeTimes</code></td>
<td><code>boolean</code></td>
<td>Whether an f32 edge time column exists.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworkcoarsening"><code>GPUNetworkCoarsening</code></h3>
<p>Aggregate road intersections by zone label into supernode counts, centroids and sorted weighted superedges.</p>
<p>Construction captures coarsening topology descriptors and nested compact-output, output and status
maps. Later mutation of those objects cannot replace bindings; writes to the originally bound
views remain live across submissions.</p>
<p><code>output.edges.status.overflow</code> reports final superedge capacity loss. Optional
<code>output.edges.status.candidateOverflow</code> reports excluded labels and edges; <code>requiredCount</code> counts
retained superedges and is a lower bound on the full requirement when labels were excluded.
<code>labelsComplete</code> carries an upstream partition solver's completion word.
<code>partitionProvenance.labelsComplete</code> retains that evidence (or the optional output copy); a zero
word means the grouped graph is provisional even when both edge loss flags are zero. With no
solver word, caller-supplied categorical labels are treated as complete.
The coarsening lens retains both overflow flags and refuses capture when either is nonzero;
nonempty retained groups alone cannot certify that all live input labels were included.</p>
<p><a href="/luma-contributors/fn/network-coarsening">View Network coarsening (result)</a></p>
<p>Maximum: with <code>output.edgeWeights</code>, <code>output.edges.ids</code> has at most <code>getGPUNetworkCoarseningMaximumWeightedEdgeCapacity(device)</code> (16777216 on a default device) rows, because the 64-bit weight accumulators take 8 bytes per superedge.</p>
<p>Summarizes a network <code>topology</code> (weights and <code>nodePositions</code> optional) by a node group label (a community, component or spatial cell) for compound nodes when zoomed out. Every result is in <code>output</code>. Supernode outputs: <code>groupNodeCount</code> plus optional <code>groupIntraEdgeCount</code>, <code>groupIntraWeight</code>, <code>groupCentroid</code> (<code>float32x2</code>), <code>groupBounds</code> (<code>float32x4</code>) and <code>groupValueSum</code>, each with exactly <code>groupCapacity</code> rows. Superedges are a bounded <code>edges</code> output (<code>ids</code> is the source group) with <code>edgeTargetGroups</code>, <code>edgeCounts</code> and optional <code>edgeWeights</code>, sorted by <code>(source, target)</code>; undirected superedges have <code>source &#x3C; target</code>. An optional 8-word <code>summary</code> reports live and overflowed nodes, counted/dropped/intra/inter edges, group count and the unclamped superedge count.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkCoarsening, decodeGPUNetworkCoarseningSummaryFromBytes}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Ordinary topology/labels and named caller-owned group outputs, already imported into graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkCoarsening>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'labelsComplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> solverLabelsComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// completion of the solver that wrote inputs.labels</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceGroups</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.edges.ids;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coarsening</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCoarsening</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, labelsComplete: solverLabelsComplete,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs.output, edges: {ids: sourceGroups, status: {count, overflow, candidateOverflow}}}});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(coarsening);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labelsComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> coarsening.partitionProvenance.labelsComplete;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Require successfully read labelsComplete != 0, overflow == 0 and candidateOverflow == 0.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both edge flags can be zero while the solver's groups are still provisional.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submitting, read the optional summary allocation (eight logical uint32 words).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summaryBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUNetworkCoarseningSummaryFromBytes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({bytes: summaryBytes.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(summary);</span></span></code></pre>
<p>Labels are dense group IDs below the compile-time <code>groupCapacity</code>. Its exported addressing ceiling is
<code>GPU_NETWORK_COARSENING_MAXIMUM_GROUP_CAPACITY = floor(0xffffffff / 10)</code> (429,496,729 groups),
because the per-group accumulator uses ten uint32 words. Each per-group output and scratch binding
must also fit the device storage-binding and buffer limits, which usually impose a lower capacity.
The existing large-group headless regression uses 131,072 groups with separate source/target keys;
the addressing ceiling alone is not an allocation guarantee.</p>
<p>A live node with <code>label >= groupCapacity</code> is excluded and sets <code>edges.status.candidateOverflow</code>; final <code>edges.status.overflow</code> remains zero when the retained superedges fit. Undirected CSRs list each edge in both directions and each edge counts once. Counts are integer exact. Weight, position and value sums use 64-bit fixed-point atomics, so they are bitwise reproducible. By default the unit of each sum follows the data (a power of two derived on the GPU from the largest term that is summed, the rule of the shared fixed-point accumulator), so 1,000 weights of 1e-4 sum to 0.1; pass <code>fixedPointScale</code> (a power of two, 65536 was the former default) only to pin a fixed rounding step of <code>1 / fixedPointScale</code> per addend; an addend larger than about <code>4e18</code> steps (6.1e13 at 65536) then saturates at that value. Superedges use a stable sort and segment, so order and the kept prefix on overflow are deterministic. CSR slots past <code>offsets[nodeCount]</code> take the sentinel key and never become superedges. Inputs must be finite.</p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUNetworkCoarsening */}</p>
<p><a href="/luma-contributors/fn/network-coarsening">View Network coarsening (datum)</a></p>
<p><a href="/luma-contributors/fn/network-coarsening">View Network coarsening (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-coarsening">View Network coarsening (graph)</a></p>
<h3 id="gpugraphsignalfilter"><code>GPUGraphSignalFilter</code></h3>
<p>Smooth signals on an undirected weighted graph, select a frequency band, or compute
spectral graph wavelet responses at named scales. The operator applies a shared Chebyshev
recurrence to the symmetric normalized Laplacian, with sparse GPU matrix–vector products.
The calculation uses vertex indices and dimensionless scales.</p>
<p>Supply packed CSR with <code>vertexCount + 1</code> offsets and exactly one neighbor and positive
<code>float32</code> weight per stored slot. Each row must contain strictly ascending, unique neighbor
IDs. Reciprocal slots must carry identical weights. Sum parallel edges before upload.
Supply one finite <code>float32</code> signal value per vertex. A self loop contributes once to the
degree and cancels in the diagonal numerator. A vertex with no non-self edge has a zero
Laplacian row. Heat preserves its signal and band-pass and wavelet responses are zero.
Degree sums use float32, so weights below a sum's local rounding resolution can disappear
from the denominator. The diagonal numerator sums non-self weights separately.</p>
<p>Bind fixed names, kinds and order with <code>filters</code>. Pack the live scales into <code>parameters</code>,
a caller-owned <code>GPUParameterBuffer</code> view with <code>1 + 2 * filters.length</code> float32 rows.
The first word is the absolute quotient tolerance in [0, 2], default <code>1e-4</code>. Each band
uses <code>scale</code> and a second word that holds <code>longScale</code> for band-pass and zero otherwise.
The long scale must exceed the short scale after float32 rounding.
The CSR, certificate, signal and parameter contents can change between submissions.</p>
<table>
<thead>
<tr>
<th>Kind</th>
<th>Transfer at eigenvalue <code>lambda</code></th>
</tr>
</thead>
<tbody>
<tr>
<td><code>heat</code></td>
<td><code>exp(-scale * lambda)</code>.</td>
</tr>
<tr>
<td><code>bandPass</code></td>
<td>Short-scale heat minus long-scale heat.</td>
</tr>
<tr>
<td><code>wavelet</code></td>
<td><code>g(scale * lambda)</code>, using <code>g(x) = x</code> up to 1, a matching cubic on [1, 2], and <code>2/x</code> from 2 onward.</td>
</tr>
</tbody>
</table>
<p>The wavelet cubic matches both endpoint values and slopes (1 and −1/2) under the
conditions described by <a href="https://doi.org/10.1016/j.acha.2010.04.005">Hammond, Vandergheynst and Gribonval (2011), sections 6 and 8.1</a>.</p>
<p>The sparse power phase applies the nonnegative comparison matrix <code>B = abs(L)</code>, with
entrywise absolute values. For a positive vector <code>v</code>, the maximum component of <code>(Bv)/v</code>
bounds the spectral radius of <code>B</code> and thus the maximum Laplacian eigenvalue. The operator
uses <code>(I+B)v</code> to update the positive vector. It keeps the smallest observed upper quotient
or the universal bound of 2, with float32 padding. Isolates are excluded from the quotient
spread. Disconnected components may have
different comparison spectral radii, so the spread may stay above tolerance. Loopless
graphs can retain the universal bound. When the topology stores no slots, the interval
is exactly zero.</p>
<p>Supply caller-owned <code>output.filtered</code> and <code>output.validity</code>, each with
<code>filters.length * vertexCount</code> rows. Row <code>filterIndex * vertexCount + vertex</code> holds a
<code>float32</code> response and a <code>uint32</code> validity word. Invalid responses are NaN with validity
zero. <code>output.lambdaUpperBound</code> is a one-row <code>float32</code> view. A malformed CSR row, invalid
signal or parameter values, or an optional <code>topology.status.complete</code> word different from
one invalidates all bands and the bound.</p>
<table>
<thead>
<tr>
<th>One-row <code>uint32</code> status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when every requested response is finite and usable.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One when the polynomial is evaluated on a nonzero interval.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of bad vertex rows.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>The float32 quotient spread met tolerance, or the topology stores no slots.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of power evaluations performed.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>Valid input exhausted the power budget. The returned bound remains usable.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>The supplied topology certificate differed from one.</td>
</tr>
</tbody>
</table>
<p>Set <code>polynomialDegree</code> from 0 to 128 (default 48) and <code>maximumIterations</code> from 0 to 64
(default 16). Degree zero uses the transfer at zero for every vertex. Approximation error
depends on the transfer function, scale and degree. The operator accepts 1–1,048,576 vertices,
up to 8,388,608 stored slots, at most 256 slots per row, and 1–8 filters. Supported scales
are 2^-16 through 16, weights are 2^-40 through 2^40, and signal magnitude is at most
2^60. Shapes and budgets must also fit the device storage limits and the shared
32,768-command budget. The API provides forward responses at caller-selected scales.
See <a href="#gpugraphfourier">GPUGraphFourier</a> for projection onto supplied Laplacian modes.
Inverse wavelet synthesis and automatic scale placement remain open.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGraphSignalFilter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUGraphSignalFilterParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGraphSignalFilterProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ports</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGraphSignalFilterProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'signal'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [{kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bandPass'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scale: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, longScale: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUGraphSignalFilterParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'graph-signal-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphSignalFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">ports,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  filters: [{kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bandPass'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, name: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mid-band'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>{/* lens:GPUGraphSignalFilter */}</p>
<p>{/* parameters: GPUGraphSignalFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugraphsignalfilter-parameters"><code>GPUGraphSignalFilter</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUGraphSignalFilter</code>.</p>
<ul>
<li>Packer: <code>getGPUGraphSignalFilterParameterValues(settings, tolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>settings</code> (<code>readonly GPUGraphSignalFilterBandParameters[]</code>)</li>
<li><code>tolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpugraphfourier"><code>GPUGraphFourier</code></h3>
<p>Project a real vertex signal onto supplied orthonormal eigenvectors of the same weighted
undirected graph's symmetric normalized Laplacian. For weighted adjacency <code>W</code> and degree
matrix <code>D</code>, use <code>L = D^(-1/2) (D - W) D^(-1/2)</code>, as in
<a href="#gpugraphsignalfilter">GPUGraphSignalFilter</a>. An isolated vertex has a zero Laplacian row.
A self loop contributes once to the degree and cancels in <code>D - W</code>.</p>
<p>For mode <code>m</code>, the coefficient is the float32 inner product of the signal and the contiguous
basis vector beginning at <code>m * vertexCount</code>. The contributor exposes <code>normalization</code> as
<code>'orthonormal'</code> and preserves the supplied order and signs with direct Euclidean inner
products. A complete basis supports reconstruction with the same vectors. A subset
supports reconstruction of the projection onto its span. Within a repeated eigenspace,
the individual coefficients follow the supplied basis. The projection and total coefficient
energy for the entire eigenspace are invariant under rotations of its orthonormal basis.</p>
<h4 id="gpugraphfourier-parameters"><code>GPUGraphFourier</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>signal</code></td>
<td>Packed <code>float32</code> with one finite value per vertex and magnitude at most <code>2^60</code>.</td>
</tr>
<tr>
<td><code>basis.vectors</code></td>
<td>Packed <code>float32</code> with one contiguous vector per mode, in signal vertex order. The caller supplies the eigenvectors and guarantees graph provenance and mutual orthogonality.</td>
</tr>
<tr>
<td><code>basis.status</code></td>
<td>Optional upstream producer status record. The contributor reads its packed, one-row <code>uint32</code> <code>complete</code> view.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned packed views with exactly one row per mode in <code>coefficients</code>, <code>basisNormSquared</code> and <code>validity</code>, and one <code>uint32</code> row per status field.</td>
</tr>
<tr>
<td><code>id</code></td>
<td>Optional command prefix. Defaults to <code>graph-fourier</code>.</td>
</tr>
</tbody>
</table>
<p>The operator obtains squared basis norms by float32 reductions. A mode passes when the
float32 distance from one is at most <code>1e-4</code>. For example, the squared norm of
<code>Float32Array.of(1, 0.01)</code> rounds to <code>1.000100016593933</code> and fails the cutoff.
<code>basisNormSquared</code> reports the measured norm for passing modes independently of signal and
certificate validity. It is NaN for a failing mode. An unusable coefficient is NaN and has
<code>validity = 0</code>. A bad mode norm affects its own coefficient. A bad signal vertex or
an incomplete certificate suppresses every coefficient.</p>
<table>
<thead>
<tr>
<th>One-row <code>uint32</code> status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when every requested mode is usable, including when requesting a subset.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of nonfinite or out-of-range signal vertices.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>One when a supplied input certificate's <code>complete</code> value differs from one.</td>
</tr>
</tbody>
</table>
<p>Contents can change on replay. The view identities and lengths and the presence of the
certificate are fixed at construction. The contributor computes coefficients with the public
luma.gl <code>GPUMatVec</code> and squared norms with a segmented sum. Results stay GPU-resident.
For <code>V</code> vertices and <code>K</code> modes, the work and dense storage are both <code>O(VK)</code> and the
largest scratch view is capped at 16 MiB.</p>
<p>Use 1–16,384 vertices and 1–<code>vertexCount</code> modes, with at most 4,194,304 basis elements.
The device must support 256 lanes along X and per workgroup, 3 KiB of workgroup storage
and at least six storage bindings per shader stage, or seven with an input certificate.
Device buffer size and storage binding limits also apply.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraphFourier, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGraphFourierProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ports</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGraphFourierProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'signal'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'basis'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphFourier</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(ports));</span></span></code></pre>
<p>{/* lens:GPUGraphFourier */}</p>
<h3 id="gpugraphcoarsening"><code>GPUGraphCoarsening</code></h3>
<p>Builds a hierarchy of deterministic heavy-edge contractions. Supply directed CSR in
<code>topology.offsets</code> and <code>topology.neighbors</code>. For an undirected graph, supply both directions.
Optional <code>topology.weights</code> supplies one cost and matching strength per slot. Optional
<code>nodeWeights</code> supplies one mass per node. Each defaults to one. Live weights and masses can
be zero or positive normal float32 values from 2^-126 through 2^96. Slots beyond the terminal
offset and neighbors outside the node range are ignored.</p>
<p>Unmatched nodes propose to unmatched neighbors across reciprocal arcs. Pair strength is the
maximum affinity in either direction, including parallel slots. Ties favor the smaller neighbor
ID. Mutual proposals become disjoint pairs. Proposal rounds continue until the matching is
maximal or the target is reached. When the last round would pass the target, keep pairs in
ascending order of their larger endpoint. The smaller endpoint represents the pair. Surviving
representatives get dense IDs in increasing order. Internal arcs disappear and directed parallel
crossing arcs share a single output slot.</p>
<p><code>targetNodeCount</code> is an integer from one through the original node count or a packed one-row
<code>uint32</code> view with that value for each submission. <code>maximumIterations</code> sets the number of level
slots, from 0 to 32. <code>maximumMatchingIterations</code> sets the proposal-round budget per level,
from 1 to 32 with a default of 16. Construct with exactly <code>maximumIterations</code> output levels.
On replay, the input CSR, weights, and target view contents can change while the allocated
views and iteration budgets stay fixed.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraphCoarsening, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGraphCoarseningProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphCoarseningProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphCoarseningProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphCoarsening</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetNodeCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: output.levels.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Read the prefix of <code>output.levels</code> given by <code>output.status.count</code>. Each published level
has dense directed CSR, summed crossing affinities, summed node masses, original crossing
cost extrema, intra-group diameter bounds, and a <code>fineToCoarse</code> map. Its <code>nodeCount</code> and
<code>edgeCount</code> delimit the active rows and slots. The remaining CSR offsets repeat the
terminal offset. Pass both <code>topology</code> and <code>nodeMask</code> to a mask-aware CSR consumer such as
<code>GPUNetworkStatistics</code>. Each map addresses the previous level's live rows and pads the tail
with <code>0xffffffff</code>. Compose the maps to trace an original node through multiple levels.
Unused levels have zero node and edge counts on each submission. Their array contents
are unspecified.</p>
<p>Each merged group is strongly connected. Directed reachability between original nodes
equals directed reachability between their groups, including a zero-edge path within one
group. The shortest quotient path weighted by <code>edgeMinimum</code> gives a lower bound on original
shortest-path cost. An upper bound sums <code>edgeMaximum</code> along any quotient path and adds
<code>diameterUpperBound</code> for every group visited, including both endpoints and a single group
for a zero-edge path. Each merge adds the two child diameter bounds and the larger
directed bridge maximum with upward rounding. Accumulate these path bounds in sufficient
precision or round outward.</p>
<p>Affinity sums use data-scaled fixed-point accumulation over crossing slots. For the
largest crossing addend's binary exponent <code>E</code> and the edge-slot capacity's bit length <code>h</code>,
the quantization step is <code>2^(E + 1 + h - 63)</code>. A positive addend at or below half that step
can round to zero. Node masses use an independent scale based on the largest node addend
and the node capacity. Edge costs for the path bounds and reachability follow the
original crossing slots independently of quantized affinities.</p>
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
<td>Number of published levels.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of levels that entered matching, including an unpublished attempt.</td>
</tr>
<tr>
<td><code>converged</code> and <code>complete</code></td>
<td>One when valid input reaches <code>targetNodeCount</code>.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when either budget expires before reaching the target. A level with remaining pairs after the matching limit is withheld.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>One when an attempted source row has more than 256 CSR slots. Earlier published levels remain available.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Count of malformed offsets, invalid live edge weights, invalid node masses and invalid live targets.</td>
</tr>
</tbody>
</table>
<p>Each status field is a one-row <code>uint32</code> view. A stalled hierarchy can publish fewer levels
than the budget allows when no reciprocal pair remains. In that case <code>complete</code> and
<code>iterationLimitReached</code> are both zero. A published quotient can have a row wider than 256 slots, with
the limit checked when another contraction is attempted. The original graph supports
up to 1,048,576 nodes and 1,048,576 edge slots. Each level reserves those original capacities
and requires a distinct buffer for every output view. The device's storage, workgroup and
memory limits can lower usable capacity.</p>
<p>{/* lens:GPUGraphCoarsening */}</p>
<h3 id="gpugraphneuraloperator"><code>GPUGraphNeuralOperator</code></h3>
<p>Evaluates one message-passing layer on a caller-supplied irregular spatial graph. Let <code>A</code> be the
receiver-major adjacency after removing edges incident to masked vertices. Let <code>P</code> divide each
nonempty row of <code>A</code> by its retained weight sum and keep empty rows zero. For vertex features <code>X</code>,
the layer computes <code>M = (P X) W_message</code> and <code>Y = activation([X, M] W_update + updateBias)</code>.
The update concatenates the self channels first. A retained vertex with no retained neighbors
receives its learned self update and the bias. Each stored self edge counts once in the weighted mean.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>topology.offsets</code></td>
<td>One <code>uint32</code> per vertex plus a terminal offset. Starts at zero, is nondecreasing and ends at the stored slot count.</td>
</tr>
<tr>
<td><code>topology.neighbors</code></td>
<td>Sorted, unique <code>uint32</code> source vertex indices per receiver row. Directed rows and explicit self edges are supported.</td>
</tr>
<tr>
<td><code>topology.weights</code></td>
<td>One positive <code>float32</code> per slot in the inclusive range 2^-40 to 2^40.</td>
</tr>
<tr>
<td><code>topology.status.complete</code></td>
<td>Optional one-word <code>uint32</code> view. When supplied, only one admits the submission.</td>
</tr>
<tr>
<td><code>inputChannelCount</code>, <code>messageChannelCount</code>, <code>outputChannelCount</code></td>
<td>Input feature, message and output feature widths. Each must be an integer from 1 to 64.</td>
</tr>
<tr>
<td><code>input</code></td>
<td><code>float32</code> laid out as <code>[vertexCount, inputChannelCount]</code>.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional <code>uint32</code> per vertex. A nonzero word retains a vertex as a source and receiver.</td>
</tr>
<tr>
<td><code>weights.message</code></td>
<td><code>float32</code> laid out as <code>[inputChannelCount, messageChannelCount]</code>.</td>
</tr>
<tr>
<td><code>weights.update</code></td>
<td><code>float32</code> laid out as <code>[inputChannelCount + messageChannelCount, outputChannelCount]</code>.</td>
</tr>
<tr>
<td><code>weights.updateBias</code></td>
<td>One signed finite <code>float32</code> per output channel.</td>
</tr>
<tr>
<td><code>activation</code></td>
<td><code>identity</code> by default or <code>relu</code> after the affine update.</td>
</tr>
<tr>
<td><code>output.values</code></td>
<td>Caller-owned <code>float32</code> laid out as <code>[vertexCount, outputChannelCount]</code>.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Caller-owned <code>uint32</code> per vertex. One marks a usable row.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>Separate one-word <code>uint32</code> views. <code>complete</code> certifies admitted topology and finite inference for all retained vertices. <code>inputIncomplete</code> reports a supplied topology certificate other than one.</td>
</tr>
</tbody>
</table>
<p>Views are packed and exactly sized. Use distinct writable buffers disjoint from the input buffers.
Any bound input contents, including the CSR, mask, matrices and bias, can change between submissions.
Rebuild the graph when channel counts, activation, view bindings or optional view presence change.</p>
<p>The operator accepts 1–1,048,576 vertices, up to 8,388,608 stored slots and at most 256 slots per row.
Shapes must also fit the device's buffer, storage-binding and workgroup limits and the shared
32,768-command budget. Retained features, model matrices and update bias must be finite with
absolute magnitude at most 2^32. With a conservative coefficient bound of two, absolute sums
before rounding are bounded by 2^41 for the sparse mean, 2^79 for the message and 2^118 + 2^32
for the affine update. Float32 products and sums can round or underflow. Malformed CSR, rejected
operands or a nonfinite stored intermediate suppress the whole inference. Masked rows and suppressed
results carry NaN values and zero validity.</p>
<p>The GPU route uses published luma.gl adaptive sparse matrix-vector multiplication for retained
neighbor means and the analysis package's shared neural matrix multiplication for the dense maps.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGraphNeuralOperator,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGraphNeuralOperatorProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ports</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  GPUGraphNeuralOperatorProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'topology'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'input'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'mask'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'weights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraphNeuralOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">ports,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  inputChannelCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  messageChannelCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  outputChannelCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>{/* lens:GPUGraphNeuralOperator */}</p>
<h3 id="gpuadjacencymatrix-and-gpuadjacencymatrixorder"><code>GPUAdjacencyMatrix</code> and <code>GPUAdjacencyMatrixOrder</code></h3>
<p>Bins a forward <code>topology</code> into an <code>R x R</code> matrix image for a matrix view linked to a node-link view. Row-major <code>uint32</code> counts (<code>row * R + column</code>), optional fixed-point weight sums, one-row maxima for color normalization, and an optional <code>r32float</code> storage texture. The optional <code>order</code> view maps node to matrix position (a permutation computed by the caller, for example with <code>GPUAdjacencyMatrixOrder</code> or <code>computeAdjacencyMatrixOrder</code>; identity by default). Per-frame zoom is a four-word window <code>[rowStart, rowEnd, colStart, colEnd)</code> in matrix positions, the <code>parameters</code> view (<code>getGPUAdjacencyMatrixParameterValues</code>); position <code>p</code> lands in bin <code>floor((p - start) * R / (end - start))</code> and positions outside the window are dropped, so panning and zooming never recompile.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUAdjacencyMatrix, getGPUAdjacencyMatrixParameterValues}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Supply graph-local topology/order and distinct caller-owned counts, sums and maxima.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAdjacencyMatrix>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'resolution'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> windowParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'matrix-window'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAdjacencyMatrixParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {rowStart: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowEnd: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, colStart: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, colEnd: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAdjacencyMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: windowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}));</span></span></code></pre>
<p>Requesting <code>weightSums</code>, <code>maximumWeightSum</code> or a weight-sum texture requires topology weights;
A maximum or weighted texture can omit public <code>weightSums</code>: the contributor then shares one
transient weighted-bin view. Count-only adjacency accepts unweighted CSR. Extent-only <code>GPUNetworkAnalyticsColumns</code> normalization requests still perform the extent
reduction even when no normalized column is requested.</p>
<p>Undirected graphs follow the convention that the CSR lists both directions, so each slot is written once and the matrix is symmetric; pass <code>mirrorSlots: true</code> for an edge-list CSR that lists each edge once and each slot is also written transposed (self-loops once). Directed: row = source. Masks follow the <code>GPUNetworkStatistics</code> liveness rule. Counts are exact <code>u32</code> atomics. Weight sums are fixed-point <code>u32</code> atomics of <code>round(weight * weightScale)</code> (default scale 1024), so results are bit-identical regardless of thread order; the cost is half a step of quantization per edge and wraparound at 2^32. <code>GPUAdjacencyMatrixOrder</code> builds <code>order</code> from a <code>uint32</code> group label and an optional tie key with two stable <code>GPUSort</code> passes and matches <code>computeAdjacencyMatrixOrder</code> exactly.</p>
<h4 id="gpuadjacencymatrix"><code>GPUAdjacencyMatrix</code></h4>
<p>Bin directed road connections into a small adjacency matrix of edge counts, in a chosen node order.</p>
<p><a href="/luma-contributors/fn/adjacency-matrix">View Adjacency matrix (result)</a></p>
<p>{/* parameters: GPUAdjacencyMatrix generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuadjacencymatrix-parameters"><code>GPUAdjacencyMatrix</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUAdjacencyMatrix</code>.</p>
<ul>
<li>Packer: <code>getGPUAdjacencyMatrixParameterValues(settings)</code>, writes <code>GPU_ADJACENCY_MATRIX_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAdjacencyMatrixParameterValues</code>:</p>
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
<td><code>rowStart</code></td>
<td><code>number</code></td>
<td>First row position.</td>
</tr>
<tr>
<td><code>rowEnd</code></td>
<td><code>number</code></td>
<td>One past the last row position.</td>
</tr>
<tr>
<td><code>colStart</code></td>
<td><code>number</code></td>
<td>First column position.</td>
</tr>
<tr>
<td><code>colEnd</code></td>
<td><code>number</code></td>
<td>One past the last column position.</td>
</tr>
<tr>
<td><code>resolution</code></td>
<td><code>number</code></td>
<td>Matrix resolution <code>R</code> of the <code>GPUAdjacencyMatrix</code>, used to bound the window extents.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPUAdjacencyMatrix */}</p>
<p><a href="/luma-contributors/fn/adjacency-matrix">View Adjacency matrix (datum)</a></p>
<p><a href="/luma-contributors/fn/adjacency-matrix">View Adjacency matrix (formula)</a></p>
<p><a href="/luma-contributors/fn/adjacency-matrix">View Adjacency matrix (kernel)</a></p>
<p><a href="/luma-contributors/fn/adjacency-matrix">View Adjacency matrix (graph)</a></p>
<h4 id="gpuadjacencymatrixorder"><code>GPUAdjacencyMatrixOrder</code></h4>
<p>Sort intersections by group label into a stable node-to-matrix-position permutation.</p>
<p><a href="/luma-contributors/fn/adjacency-matrix-order">View Adjacency matrix order (result)</a></p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPUAdjacencyMatrixOrder */}</p>
<p><a href="/luma-contributors/fn/adjacency-matrix-order">View Adjacency matrix order (datum)</a></p>
<p><a href="/luma-contributors/fn/adjacency-matrix-order">View Adjacency matrix order (kernel)</a></p>
<p><a href="/luma-contributors/fn/adjacency-matrix-order">View Adjacency matrix order (graph)</a></p>
<h3 id="gpunetworksnapping-gpunetworkcostmatrix-and-gpunetworkaccessibility"><code>GPUNetworkSnapping</code>, <code>GPUNetworkCostMatrix</code>, and <code>GPUNetworkAccessibility</code></h3>
<p>For <code>GPUNetworkSnapping.maximumSnapDistance</code>, no warning is possible because the distance is a GPU view; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<p>Accessibility over the same directed CSR road network as <code>GPUNetworkReachability</code>, in three steps.</p>
<ul>
<li><code>GPUNetworkSnapping</code> snaps planar points (origins, facilities, opportunities) to the nearest
network edge of a <code>topology</code> with <code>nodePositions</code> (edge costs are <code>topology.weights</code>, or the
edge length when the topology has no weights). For each point it
outputs the edge row (ties go to the smallest row, so a point on a node takes the smallest
incident edge), the fraction along the edge, the snap distance, the snapped position, and the
two start costs: <code>fraction * edgeCost</code> to the edge source and <code>(1 - fraction) * edgeCost</code> to the
target, all in <code>output</code>. <code>output.startNodes</code> / <code>output.startCosts</code> (two rows per point) feed a
search directly. <code>startDirection</code> picks which endpoints count: <code>'both'</code> for undirected
networks, <code>'forward'</code> for a point that leaves along a one-way edge, <code>'reverse'</code> for a point that
a one-way edge arrives at. For a reverse OD matrix use <code>startDirection: 'reverse'</code> on the
original roads and search the transpose. The default <code>'both'</code> assumes both endpoint journeys
are legal with the same edge cost; use it only when that assumption holds. Without <code>candidateCapacity</code>, every point scans every edge, which is
exact. With it, candidates come from <code>GPUNearestFeatureJoin</code> over the edge segments within a
per-frame <code>maximumSnapDistance</code>, and the required <code>output.status.overflow</code> reports when capacity runs out. With <code>candidateCapacity</code>,
<code>getGPUNetworkSnappingMaximumCandidateEdgeCount(device)</code> reports the edge limit for one BVH bounds
binding. The BVH rounds the edge count up to a power-of-two leaf capacity. A 128 MiB or 192 MiB
binding supports up to 8,388,608 edges. Great-circle snapping also requires its packed node and
query traversal table to fit in one binding. With
<code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> points and nodes
are degrees: the closest point of an edge is found in the point's local equirectangular frame
(longitudes wrapped at +-180), and snap distances, <code>maximumSnapDistance</code> and default edge costs are
in the context's length unit (meters or kilometers). Edges should be road-length. With <code>candidateCapacity</code> the context is passed to
<code>GPUNearestFeatureJoin</code>, whose great-circle search ignores the capacity. Edge rows past
<code>offsets[nodeCount]</code> (a CSR shorter than <code>neighbors</code>) are not part of the network:
every edge-source row is cleared before the expansion, so no stale row becomes a phantom edge.</li>
<li><code>GPUNetworkCostMatrix</code> computes a bounded many-to-all cost matrix: one shortest-path search per
row, from that row's starts (<code>startRows</code>, or <code>startsPerRow: 2</code> for snapped points) to every node.
It batches <code>laneCount</code> rows (default <code>recommendLaneCount()</code>: about 1M expanded nodes per batch,
at least 32 lanes, within 128 MB of scratch, at most <code>rowCount</code>, rounded down to make
<code>laneCount * nodeCount</code> a multiple of 64 when there are several batches) into one <code>GPUNetworkReachability</code> over a lane-expanded
copy of the CSR. Lane <code>l</code>, node <code>u</code> becomes node <code>l * nodeCount + u</code>, so the frontier rounds,
hop chaining, per-frame <code>costLimit</code>, and convergence flag serve all lanes at once. The matrix is
bit-identical for every <code>laneCount</code>. Every batch runs at the full lane count (a short last batch
masks its lanes) on 64-element-aligned sub-views, so all batches share one set of pipelines. A
batch whose block of <code>costs</code> is not 256-byte aligned searches into a scratch block and is copied.
<code>targetNodes</code> (a compile-time length <code>targetCount</code>, per-frame node IDs) makes <code>output.costs</code> the
compact <code>[rowCount x targetCount]</code> matrix: column <code>t</code> is the cost to <code>targetNodes[t]</code>, <code>+Infinity</code>
when unreached or out of range, bit-identical to that column of the dense matrix. Each batch
searches into one <code>laneCount * nodeCount</code> scratch block and a gather kernel writes its rows, so
memory is that block plus <code>rowCount * targetCount</code> instead of <code>rowCount * nodeCount</code>; lower
<code>laneCount</code> to shrink the scratch block. <code>columnCount</code> reports the column count.
Compile cost: every round of every batch is an unrolled command node. The exact count is the
read-only property <code>estimatedCommandNodeCount</code>, and the constructor throws above 32,768 (for
example 600 one-lane batches at the default 64 rounds); raise <code>laneCount</code> or lower <code>maximumIterations</code>.
Rows set the number of searches, so put the smaller side on
rows. To score every node, put opportunities or facilities on rows and search the reverse CSR
(an undirected network can reuse its CSR).
The CPU cost-matrix function and operation search to completion when <code>maximumIterations</code> is
omitted. An explicit value bounds each row to <code>maximumIterations</code> rounds, chaining up to
<code>localIterations</code> hops per 256-entry chunk (<code>localIterations</code> defaults to 16). A local queue
holds 256 discoveries; overflow waits for the next round on both backends. GPU workgroup
ordering can change partial labels with competing discoveries. <code>output.status.converged</code> is 1 only after every row's frontier empties;
<code>iterationLimitReached</code> is its complement. Either optional scalar can be requested alone.
The matrix CPU default uses float64 path additions before output rounding; the cost-table
CPU default rounds each addition to float32. Set CPU <code>costPrecision</code> explicitly to select
either arithmetic in both forms; GPU operation forms accept only <code>'float32-per-edge'</code>. See the <a href="#gpunetworkpathextraction">explicit CPU precision fixture</a>
for the same inclusive <code>0.5</code> cutoff under both precisions and the preserved reachability default.
Precision changes cutoff membership, not the cost unit of the supplied weights.
For sparse cost tables with explicit float64 routing, a finite path cost that cannot be stored
as finite float32 is omitted from the sparse CSR and clears <code>complete</code>. <code>requiredCount</code> counts representable entries;
<code>converged</code> and final-capacity <code>overflow</code> retain their independent meanings. Reducing cost units
can restore representability.
Both operation backends and the GPU contributor validate <code>maximumIterations</code> in 1–1024 and
<code>localIterations</code> in 1–64 at construction; the CPU function uses the same limits.
CPU and GPU operations capture graph-value names, nested status and budgets at construction;
later caller mutations do not change lowering, and getter-backed status is read once.</li>
<li><code>GPUNetworkAccessibility</code> scores a retained matrix with per-frame parameters
(<code>getGPUNetworkAccessibilityParameterValues</code>: threshold, decay <code>'none' | 'exponential' | 'power'</code>,
beta, minimum cost for power decay). It outputs cumulative opportunities within the threshold,
gravity accessibility, and the two- or three-step floating catchment area (<code>catchment</code>: <code>method</code>
<code>'2sfca'</code> (default) or <code>'3sfca'</code>, supply on rows, demand per node, per-facility ratios, and
per-node accessibility, with the decay applied inside each catchment). The catchment composes
<code>GPUNetworkCostWeights</code> (the matrix as facility weights and their transpose, <code>rowCount x nodeCount</code>
transient slots each) with <code>GPUCatchmentAccessibility</code>, the one floating catchment kernel; for a
large matrix build sparser weights and run the two directly. <code>orientation: 'origin-rows'</code> scores a
forward matrix whose rows are origins.
Per-node sums gather rows in ascending order. Per-row sums use one workgroup and a fixed tree.
Neither uses float atomics, so results are bitwise reproducible. Non-finite opportunity, supply or
demand weights are missing values and are skipped. For exponential or power decay, supply an
explicit finite nonnegative <code>beta</code>, including <code>beta: 0</code> when constant weights are intended.
The power-decay <code>minimumCost</code> must encode as a positive finite float32 (default 1).</li>
</ul>
<p>Encode the matrix graph when the network or the opportunity set changes. Encode the scoring graph
every frame: threshold, decay, and beta changes never re-run a search. The threshold must not
exceed the fixed horizon the retained matrix was built with. Keep that horizon unchanged while
reusing the allocation; changing a live request without rebuilding cannot extend the certificate.
The example deliberately uses ordinary CSR and exact snapping. For indexed snapping require its
overflow word to be zero as well. For noded input require both source build completeness and
routing convergence (see noding below); a search fixpoint alone does not certify those inputs.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkSnapping, GPUNetworkCostMatrix, GPUNetworkAccessibility, getGPUNetworkAccessibilityParameterValues}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkTopology} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView, GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Two graphs on the same device/queue. Inputs are ordinary CSR: all declared rows are real vertices.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload prepareNetwork.forward and prepareNetwork.reverse independently into buildGraph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> buildGraph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoreGraph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> originalTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">nodePositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reverseTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// exact transpose, same vertex-row space and edge costs</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// buildGraph view, one row per facility</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityOpportunities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// scoreGraph view, same facility order</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityPositions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nodeCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> originalTopology.offsets.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> -</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startNodesStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-endpoints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startCostsStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-endpoint-costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> snappedEdgesStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-snapped-edges'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: facilityCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startNodes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> startNodesStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> startCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> startCostsStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// startNodes are ROAD ENDPOINT rows, two slots grouped per facility; NONE marks excluded endpoints.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrixStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'retained-costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: facilityCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> nodeCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrixConvergedStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'retained-converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> buildHorizonSeconds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// fixed build horizon for this retained matrix</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fixedHorizonStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'retained-horizon'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildHorizonSeconds)});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Exact snapping: no candidateCapacity, candidate clipping or noded-capacity inputs in this example.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// On one-way 0→1 of cost 6, a facility exactly at 1 must seed 1 at zero as well as 0 at 6.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">buildGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkSnapping</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: originalTopology, positions: facilityPositions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startDirection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'reverse'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, intersectionAware: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {startNodes, startCosts,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    snappedEdges: snappedEdgesStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph)}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">buildGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: reverseTopology, startNodes, startCosts,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startsPerRow: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, direction: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-to-start'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, costLimit: fixedHorizonStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs: matrixStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {converged: matrixConvergedStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buildGraph)}}}));</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The SAME allocations get new logical imports in scoreGraph; never reuse buildGraph views there.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoring</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'accessibility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNetworkAccessibilityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({threshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, decay: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exponential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, beta: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.002</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cumulative</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cumulative'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: nodeCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> gravity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gravity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: nodeCount});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoresComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'scores-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">scoreGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkAccessibility</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({costs: matrixStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  opportunityWeights: facilityOpportunities, parameters: scoring.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cumulative: cumulative.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph), gravity: gravity.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costsComplete: matrixConvergedStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costLimit: fixedHorizonStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph), status: {complete: scoresComplete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreGraph)}}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// First submit/await buildGraph, then scoreGraph. A beta change rewrites scoring and runs scoreGraph only.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// NEVER rewrite fixedHorizonStorage while reusing costs. For a different horizon, rebuild and await</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the matrix before scoring. A live request view is not a retained matrix's build certificate.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireCompleteScores</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scoresComplete.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// after scoreGraph submission</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Missing accessibility certificate'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> DataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, bytes.byteLength).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (complete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Withhold incumbent accessibility scores and ratios'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h4 id="gpunetworksnapping"><code>GPUNetworkSnapping</code></h4>
<p>Project point locations onto the nearest road edges and return edge rows, fractions, distances and search start costs.</p>
<p>Without <code>candidateCapacity</code> every point scans every edge, which is exact and needs no radius, so the contributor refuses <code>positions</code> times edges above <code>GPU_NETWORK_SNAPPING_MAXIMUM_UNINDEXED_WORK</code> (2^27). Above it, pass <code>candidateCapacity</code>, <code>maximumSnapDistance</code> and <code>output.status.overflow</code> to find candidate edges through a BVH; both paths return the same edges, with ties going to the smallest edge row. <code>maximumUnindexedWork</code> (default the same constant) raises the limit for a contributor that embeds the snapping and must keep accepting configurations it accepted before the limit existed; the network K function does, so its events times edges is not capped by this limit. The drive-time catchment recipe forwards its own <code>candidateCapacity</code> and so meets the limit when it is not given.</p>
<p><a href="/luma-contributors/fn/network-snapping">View Network snapping (result)</a></p>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUNetworkSnapping */}</p>
<p><a href="/luma-contributors/fn/network-snapping">View Network snapping (datum)</a></p>
<p><a href="/luma-contributors/fn/network-snapping">View Network snapping (formula)</a></p>
<p><a href="/luma-contributors/fn/network-snapping">View Network snapping (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-snapping">View Network snapping (graph)</a></p>
<h5 id="float64-nearest-segment">Float64 nearest segment</h5>
<p>Import <code>computeNearestSegmentOnCPU</code> from <code>@luma-contributors/analysis/gpu-network</code>. Call
<code>computeNearestSegmentOnCPU(segments, point, maximumDistance, seed?)</code> with original Float64 XY
coordinates in one projected frame. Supply one closed segment per adjacent pair of polyline
vertices. Each segment carries its <code>edgeIndex</code>, its ending vertex index <code>endIndex</code>, and its
<code>start</code> and <code>end</code> positions. An optional seed must belong to the supplied iterable.</p>
<p>A hit returns the caller's original segment, its local fraction from <code>start</code>, and its distance
in frame units. A miss returns <code>null</code>. The radius is inclusive and <code>Infinity</code> allows an
unbounded lookup. At zero radius the point must be exactly collinear and inside the closed
segment bounds. A zero-length segment has fraction zero. Equal distances select the lowest edge
index, then the lowest ending vertex index. Nonfinite queries and negative or NaN radii produce
a miss. Nonfinite segments are skipped.</p>
<p>The search checks segment bounds in linear time per query with constant scratch. Overlapping
error bounds trigger exact squared-distance comparisons on the binary64 coordinates for radius
and candidate order. Near determinant cancellation the projection also recovers the distance
from the exact squared distance. Use a frame where coordinate differences, interior projection
dot products and determinants remain finite. An unrepresentable interior projection or distance
disqualifies that segment. For example, the interior dot product overflows for a diagonal from
<code>(0, 0)</code> to <code>(1e308, 1e308)</code> queried at <code>(9e307, 9e307)</code>.</p>
<p><code>getCPUNearestSegmentProjection(point, segment)</code> returns the local fraction and distance for a
known segment. <code>getCPUNearestSegmentLowerBound(segment, point)</code> provides the bounding-box filter
and returns a nonpositive bound inside the box. This is a standalone host API. The caller owns the
coordinate frame, source-coordinate interpolation and conversion to whole-edge fractions.</p>
<h4 id="gpunetworkcostmatrix"><code>GPUNetworkCostMatrix</code></h4>
<p>Compute row-major travel costs from snapped facility starts to every road intersection or to selected target nodes.</p>
<p>Supply exactly one network input. Use <code>topology</code> for an exact-size CSR or pass
<code>nodedTopology: noding.outputTopology</code> with the noded CSR, its live node count and source build
evidence. The noded form requires <code>output.status.sourceComplete</code>.</p>
<p><code>+Infinity</code> in <code>costs</code> can mean an unreachable node, a cost above <code>costLimit</code>, an out-of-range
<code>targetNodes</code> row, or an unfinished search (which can also leave finite overestimates). Either
<code>status.converged = 0</code> or the independently requestable <code>status.iterationLimitReached = 1</code> diagnoses
matrix-wide round exhaustion; neither identifies the cause of an individual infinite entry.
For ordinary CSR, pass <code>converged</code> to consumers as <code>costsComplete</code>, or invert
<code>iterationLimitReached</code> first (<code>1 - flag</code>). A noded search also needs its source build certificate:
require the conjunction of <code>converged</code> and <code>sourceComplete</code>, or use the public adapter below,
which combines them on-device. Convergence over incomplete topology alone cannot certify a score.</p>
<p>The borrowed <code>result</code> handle retains <code>values</code>, <code>rowCount</code>, <code>columnCount</code>, <code>startNodes</code>,
<code>startRows</code>/<code>startsPerRow</code>, <code>targetNodes</code>, <code>direction</code>, convergence, source completeness and horizon.
Rows index start groups; columns index <code>targetNodes</code> in supplied order, or vertex rows when
omitted. Set <code>direction: 'target-to-start'</code> for reverse-CSR searches whose physical trip is from
a column to a start; <code>'start-to-target'</code> is the default. Transposing storage exchanges axes,
not the physical trip direction. No buffer ownership transfers.</p>
<p>If requested on the producer, <code>result.iterationLimitReached</code> retains the same one-word view
even when <code>converged</code> is omitted.</p>
<p>For demand-to-facility trips on a forward CSR, put demand starts on rows and facility targets
on columns. This public adapter transposes <strong>storage</strong> to facility rows for catchment scoring;
it does not reverse a physical trip. The borrowed <code>matrix.result</code> keeps its original axis maps,
direction, producer horizon and convergence. Noded source evidence, when present, is combined
with convergence on the GPU. Always read the separate score certificate after submission.
CPU matrix operations currently reject GPU <code>nodedTopology</code> and <code>output.status.sourceComplete</code>
metadata; use the GPU operation for that handoff.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkCostMatrix, addNetworkCatchmentAdapter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUNetworkAccessibilityParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// all imports and outputs below belong to this graph</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Directed roads: demand 0 -> facilities 2/3 costs 3/10; demand 1 -> 2/3 costs 1/1.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrixCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> searchComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> producerHorizon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-horizon'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-matrix'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, topology: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  offsets: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-offsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighbors: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-neighbors'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-starts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetNodes: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-targets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  direction: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'start-to-target'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, costLimit: producerHorizon.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs: matrixCosts.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {converged: searchComplete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}}});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matrix);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoreComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> integers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-score-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-scores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// demand-row domain</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-scoring'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUNetworkAccessibilityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({threshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// same cost unit; within horizon 10</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addNetworkCatchmentAdapter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-catchment'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, matrix: matrix.result,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  facilityAxis: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'columns'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, trips: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'demand-to-facility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  supply: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-supply'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  demand: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'directed-demand'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output: scores.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  complete: scoreComplete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Submit/await graph using the application's graph runner before calling this function.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireDirectedScoresComplete</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scoreComplete.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> DataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, bytes.byteLength).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Withhold directed catchment scores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoreBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scores.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (scoreBytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Require exactly two demand scores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> DataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scoreBytes.buffer, scoreBytes.byteOffset, scoreBytes.byteLength);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (values.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0.5</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> values.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Expected demand scores [0.5, 1.5]; verify the facility-axis transpose'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The corresponding demand-major matrix is <code>[3, 10, 1, 1]</code>. For a one-facility p-median
allocation on these same directed trips, facility 0 (network node 2) has objective <code>3 + 1 = 4</code>,
while facility 1 (node 3) has <code>10 + 1 = 11</code>: the selected facility mask is <code>[1, 0]</code> and the
objective is 4. With the example's finite producer horizon 10, this allocation answer is an
<strong>incumbent</strong>: p-median needs unbounded cost coverage for a complete certificate, even when
all these particular costs fit. Rebuild with an unbounded producer horizon (<code>costLimit</code> omitted
or a fixed positive <code>Infinity</code> horizon) and retain source/search evidence for a certified
allocation; do not relabel a retained finite horizon as unbounded.</p>
<p>At the catchment scoring threshold 3, facility 0 serves both unit-demand rows, so its ratio is
<code>1 / 2</code>; facility 1 serves only demand 1, so its ratio is <code>1 / 1</code>. Demand scores are therefore
<code>[0.5, 1.5]</code>. Skipping the required storage transpose gives <code>[1.5, 0.5]</code>, which the checked
score readback rejects. Transposing storage must preserve the original directed trips.</p>
<p><a href="/luma-contributors/fn/network-cost-matrix">View Network cost matrix (result)</a></p>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPUNetworkCostMatrix */}</p>
<p><a href="/luma-contributors/fn/network-cost-matrix">View Network cost matrix (datum)</a></p>
<p><a href="/luma-contributors/fn/network-cost-matrix">View Network cost matrix (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-cost-matrix">View Network cost matrix (graph)</a></p>
<h4 id="gpulinkclosurecriticality"><code>GPULinkClosureCriticality</code></h4>
<p>Import <code>GPULinkClosureCriticality</code> from <code>@luma-contributors/analysis/gpu-network</code>. Supply packed,
exact-size directed CSR, one uint32 vertex per origin row and destination column, and nonnegative
float32 demand in origin-major order. Each candidate's <code>edgeRow</code> is a one-word uint32 buffer
containing the CSR slot to close. Each candidate starts from the original weights. Parallel links
keep their own slots. Roads represented by several directed slots require a multi-edge intervention.</p>
<p>Supply a caller-owned <code>baseline.costs</code> matrix with the same inputs and OD order, zero additional
closures, and an unbounded travel horizon. The baseline must use the same device float32
arithmetic, rounding after each edge relaxation. A complete <code>GPUNetworkCostMatrix</code> run on that
device provides this baseline. Encode impassable weights as <code>-1</code> and normalize signed zero
to zero for the baseline run. Set the scalar uint32 <code>baseline.complete</code> to 1 only for a complete
baseline. Refresh both buffers when shared routing inputs change. The closure model treats
negative and nonfinite weights as impassable. A positive finite weight above the supported bound
is also treated as impassable and invalidates the comparison.</p>
<table>
<thead>
<tr>
<th>Per-candidate output</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>costs</code></td>
<td>Float32 origin-major route labels. On an exhausted search, finite labels are provisional and positive infinity marks pairs the search has yet to reach.</td>
</tr>
<tr>
<td><code>reachableDemandDelta</code></td>
<td>Float32 scenario reachable demand minus baseline reachable demand. A demand loss is negative.</td>
</tr>
<tr>
<td><code>finiteCostDelta</code></td>
<td>Float32 sum of scenario minus baseline costs over pairs finite in both matrices, including pairs with zero demand.</td>
</tr>
<tr>
<td><code>newlyDisconnectedPairs</code></td>
<td>Uint32 count of baseline-reachable pairs that the closure makes unreachable, including pairs with zero demand.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>Uint32 word. A value of 1 certifies the three aggregate metrics and includes the finite-cost delta in the ensemble fold.</td>
</tr>
<tr>
<td><code>status.inputIncomplete</code></td>
<td>Uint32 word. A value of 1 indicates that <code>baseline.complete</code> differs from 1.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>Uint32 word. A value of 1 indicates that scenario routing reached its float32 fixpoint.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>Uint32 word. A value of 1 indicates that the scenario exhausted its round budget before convergence.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Uint32 count of invalid OD rows, an out-of-range candidate slot and oversized passable weights.</td>
</tr>
</tbody>
</table>
<p>Check <code>status.complete</code> before interpreting the aggregates. An uncertified candidate writes
NaN deltas and zero to the disconnected-pair counter. Its route labels remain available for
inspection. For valid converged routing, positive infinity marks unreachable pairs.</p>
<p>Supply 1–128 candidates and positive declared counts. Each of the edge count, the expanded vertex
count (<code>originCount * topology.nodeCount</code>) and the OD pair count (<code>originCount * targetCount</code>) is
limited to 1,048,576. Use 1–1,024 routing rounds (default 64) with 1–64 local iterations (default
16). Passable costs lie in <code>[0, 2 ** 80]</code>. Finite OD costs and demand per pair lie in
<code>[0, 2 ** 100]</code>. The device storage and allocation limits and the 32,768-command budget also apply.</p>
<p>Buffers contain packed prefixes from byte zero. Keep outputs and writable fold storage disjoint
from inputs and one another under the <code>GPUScenarioEnsemble</code> rules. Supply storage and copy-source
usage on <code>finiteCostDelta</code> and <code>status.complete</code>, plus a one-word uint32 <code>seed</code> for the
deterministic model. Size the one-cell fold with <code>getGPUEnsembleFoldStateLengths</code> and pack
<code>fold.parameters</code> using the same configuration with <code>maximumIterations: candidates.length</code>.
The fold summarizes certified finite-cost deltas only. Use up to 64 histogram bins and 16
thresholds, and configure histogram and moment coverage for the expected finite deltas.</p>
<p>Use <code>graph.add(contributor)</code> or <code>contributor.submit()</code>. Counts, budgets, buffer identities,
candidate membership and fold layout are fixed at construction. Rewrite the edge-slot words to
reorder closures on replay. Release compiled graphs before destroying the contributor and the
caller-owned buffers.</p>
<p>The original fixtures include bridge, parallel and irrelevant links, a float32 edge-by-edge
CPU Dijkstra oracle, and a standalone NetworkX MultiDiGraph checker for the exact-cost cases.</p>
<p>{/* lens:GPULinkClosureCriticality */}</p>
<p>{/* parameters: GPULinkClosureCriticality generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpulinkclosurecriticality-parameters"><code>GPULinkClosureCriticality</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPULinkClosureCriticality</code>.</p>
<ul>
<li>Packer: <code>getGPUEnsembleFoldParameterValues(configuration, settings)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li>Import <code>getGPUEnsembleFoldParameterValues</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</li>
<li>Input port: <code>fold.parameters</code>.</li>
<li><code>configuration</code> (<code>GPUEnsembleFoldConfiguration</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEnsembleFoldParameterValues</code>:</p>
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
<td><code>histogramRange</code></td>
<td><code>readonly [minimum: number, maximum: number]</code></td>
<td>Inclusive histogram range, with endpoints rounded to float32.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Moment quantization unit is 2^momentUnitExponent.</td>
</tr>
<tr>
<td><code>momentOrigin</code> (optional)</td>
<td><code>number</code></td>
<td>Float32 center of the moment coverage, default zero. Independent of the histogram.</td>
</tr>
<tr>
<td><code>thresholds</code> (optional)</td>
<td><code>readonly GPUEnsembleFoldThreshold[]</code></td>
<td>Exactly configuration.thresholdCount named predicates, in output order.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="gpunetworkaccessibility"><code>GPUNetworkAccessibility</code></h4>
<p>Reduce a facility-by-node cost matrix and opportunity weights into cumulative, gravity or floating-catchment accessibility scores.</p>
<p>Optional <code>costsComplete</code> (the matrix <code>status.converged</code>) and <code>costLimit</code> (the matrix horizon view)
drive <code>status.complete</code>. On the exact-snapping, ordinary-CSR route above, matrix convergence
is the complete input certificate. With other input producers, certify their loss separately or
combine their source completion with search convergence before passing <code>costsComplete</code>.
It is 1 only when the search is complete and the scoring threshold fits
within that horizon; requesting <code>status.complete</code> requires <code>costsComplete</code>. With this public
certificate, cumulative, gravity, catchment accessibility and supply-to-demand ratios retain
incumbents when it is zero: withhold every dependent score until the certificate is nonzero.
Without a public certificate, supplied convergence/horizon loss suppresses all those outputs with NaN.
A NaN horizon disables the producer cutoff but fails the consumer threshold comparison, so cannot
certify scores. Positive infinity is an unbounded horizon.</p>
<p>Keep matrix costs, producer horizon, consumer threshold and power-decay floor in the same cost
unit. For seconds → minutes divide all four by 60; multiply exponential beta by 60 (inverse cost
units), and rescale any power-decay outputs as required by their cost exponent. Physical snapping
distance remains a separate length unit.</p>
<p>Selecting <code>'exponential'</code> or <code>'power'</code> requires an explicit finite nonnegative <code>beta</code> in both
network accessibility and cost-weights settings. Explicit zero is valid and deliberately gives
constant weights. Omitting decay keeps the binary <code>'none'</code> default; it needs no rate. Exponential
beta has inverse cost units; power beta is a dimensionless exponent. These calls all use seconds
for their cutoff (and the default power floor is 1 second):</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUNetworkAccessibilityParameterValues, getGPUNetworkCostWeightsParameterValues}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exponential</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkAccessibilityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({threshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decay: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exponential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, beta: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.002</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// inverse seconds</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> power</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkCostWeightsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({costLimit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decay: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'power'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, beta: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumCost: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zeroRate</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkAccessibilityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({threshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decay: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exponential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, beta: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// valid: weight 1 for every reached in-cutoff cost</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> binary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkCostWeightsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({costLimit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no rate needed</span></span></code></pre>
<p><a href="/luma-contributors/fn/network-accessibility">View Network accessibility (result)</a></p>
<p>{/* parameters: GPUNetworkAccessibility generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpunetworkaccessibility-parameters"><code>GPUNetworkAccessibility</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkAccessibility</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkAccessibilityParameterValues(settings)</code>, writes <code>GPU_NETWORK_ACCESSIBILITY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
<li>Packer: <code>getGPUNetworkAccessibilityParameterValues(settings)</code>, writes <code>GPU_NETWORK_ACCESSIBILITY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkAccessibilityParameterValues(settings)</code> for <code>{ threshold: number; minimumCost?: number | undefined; } &#x26; { decay?: "none" | undefined; beta?: number | undefined; }</code>:</p>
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
<td><code>threshold</code></td>
<td><code>number</code></td>
<td>Cost cutoff: only matrix entries with a finite cost <code>&#x3C;= threshold</code> contribute. <code>Infinity</code> keeps every reached entry. Must not exceed the <code>costLimit</code> the matrix was built with.</td>
</tr>
<tr>
<td><code>minimumCost</code> (optional)</td>
<td><code>number</code></td>
<td>Floor of the <code>'power'</code> decay. Must encode as a positive finite float32. Defaults to 1.</td>
</tr>
<tr>
<td><code>decay</code> (optional)</td>
<td><code>'none'</code></td>
<td>-</td>
</tr>
<tr>
<td><code>beta</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUNetworkAccessibilityParameterValues(settings)</code> for <code>{ threshold: number; minimumCost?: number | undefined; } &#x26; { decay: GPUNetworkAccessibilityDecay; beta: number; }</code>:</p>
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
<td><code>threshold</code></td>
<td><code>number</code></td>
<td>Cost cutoff: only matrix entries with a finite cost <code>&#x3C;= threshold</code> contribute. <code>Infinity</code> keeps every reached entry. Must not exceed the <code>costLimit</code> the matrix was built with.</td>
</tr>
<tr>
<td><code>minimumCost</code> (optional)</td>
<td><code>number</code></td>
<td>Floor of the <code>'power'</code> decay. Must encode as a positive finite float32. Defaults to 1.</td>
</tr>
<tr>
<td><code>decay</code></td>
<td><code>GPUNetworkAccessibilityDecay</code></td>
<td>Decay applied to gravity and catchment scoring. Exponential and power require beta.</td>
</tr>
<tr>
<td><code>beta</code></td>
<td><code>number</code></td>
<td>Finite nonnegative rate, also finite after float32 conversion, in inverse cost units (exponential) or exponent (power). Zero explicitly selects constant weights.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUNetworkAccessibility */}</p>
<p><a href="/luma-contributors/fn/network-accessibility">View Network accessibility (datum)</a></p>
<p><a href="/luma-contributors/fn/network-accessibility">View Network accessibility (formula)</a></p>
<p><a href="/luma-contributors/fn/network-accessibility">View Network accessibility (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-accessibility">View Network accessibility (graph)</a></p>
<h3 id="gpunetworkstoptour"><code>GPUNetworkStopTour</code></h3>
<p>Order the stops of a directed, compact cost matrix with a fixed start and end. Add the
matrix and then the tour to the same command graph and pass <code>matrix.result</code>. The matrix
must have one start per row, no <code>startRows</code> and matching <code>startNodes</code> and <code>targetNodes</code> in
stop-row order. Row zero is the start and the final row is the end. Separate application
stops can share a CSR node. A reverse-CSR matrix marked <code>'target-to-start'</code> is read in
transposed order to preserve the physical direction of each leg.</p>
<p>Negative or nonfinite values mark impassable arcs. A producer cutoff restricts the
available legs in the supplied matrix. The tour checks the axes and optional seed
on each submission. Each supplied <code>matrix.sourceComplete</code> and <code>matrix.converged</code> word
must be one. A supplied <code>matrix.iterationLimitReached</code> must be zero even when it is the
only certificate view. Unusable input suppresses scoring and clears validity, completeness
and convergence. Omitted certificates leave the corresponding upstream evidence unspecified.</p>
<h4 id="gpunetworkstoptour-parameters"><code>GPUNetworkStopTour</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td>Optional command prefix. Defaults to <code>network-stop-tour</code>.</td>
</tr>
<tr>
<td><code>matrix</code></td>
<td>Square <code>GPUNetworkCostMatrixResult</code> with aligned stop axes. GPU exact mode accepts 2–12 stops. Explicit 2-opt accepts 2–128. Both modes are subject to device storage limits.</td>
</tr>
<tr>
<td><code>stopIds</code></td>
<td>Optional packed <code>uint32</code> application IDs, one per matrix row. If omitted, the published IDs use the CSR node rows.</td>
</tr>
<tr>
<td><code>method</code></td>
<td>Defaults to <code>'exact'</code>. Select <code>'two-opt'</code> for bounded interior reversal search.</td>
</tr>
<tr>
<td><code>initialOrder</code></td>
<td>2-opt only. Packed <code>uint32</code> permutation of matrix rows with the endpoints held fixed. Defaults to matrix-row order.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>2-opt only. Zero to 16 evaluated passes, with a default of eight. Zero scores only the seed.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Three packed <code>uint32</code> order views with one row per stop, scalar <code>float32</code> cost, scalar <code>uint32</code> validity, and five scalar <code>uint32</code> status destinations.</td>
</tr>
</tbody>
</table>
<p><code>stopRows</code> indexes the matrix, <code>stopNodes</code> indexes the CSR and <code>sourceStopIds</code> carries caller
identity. With no feasible result, validity is zero, cost is positive infinity and every
order word is <code>0xffffffff</code>. Both solvers compare exact sums of the float32 arcs and round
the published cost once, ties to even. A feasible cost can overflow float32 while validity
remains one. Keep all output allocations separate from the matrix, cutoff, stop IDs and seed.
Writable ranges used in the same dispatch must be aligned and disjoint. The contributor,
named operations and leg recipe reject unsupported writable status destinations at construction.
The matrix shape, direction, method, pass budget and bound ports are set at construction.
Their live values can change between submissions.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>Exact optimum or proven infeasibility of the supplied usable matrix.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Exact search completed, or a 2-opt pass found no strict improvement.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Evaluated 2-opt passes, including a final unsuccessful pass if run. Zero in exact mode.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>Usable 2-opt input exhausted the tour's own budget before certifying a local stopping point.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>The selected method is 2-opt.</td>
</tr>
</tbody>
</table>
<p>Exact mode stores the best suffix by current stop and remaining subset. Equal-cost results
use the lexicographically first order by matrix row. For N stops it uses O(N × 2^(N − 2))
records and O(N² × 2^(N − 2)) work. 2-opt rescans every full directed route after an interior
reversal. It accepts strict improvements and breaks move ties by first then last reversed
position. A single feasible reversal can repair an infeasible seed. A local search can return
no route, or return its best feasible incumbent on budget exhaustion. It uses O(N²) records
and up to O(N³) scoring work per pass. The largest GPU record binding is 699,080 bytes.</p>
<p>The five-stop integer fixture has optimum 12. Summing the cheapest outgoing leg from each
non-ending row gives the lower bound 2 + 4 + 3 + 3. The order 0 → 2 → 1 → 3 → 4 attains it.</p>
<p>For named graph values, use <code>GPUNetworkStopTourOperation</code> or its CPU twin,
<code>CPUNetworkStopTourOperation</code>. Both accept <code>matrixConverged</code>,
<code>matrixIterationLimitReached</code> and <code>sourceComplete</code> as optional inputs. Their required output
limit flag refers to the tour budget. Prefer <code>computeNetworkStopTourOnCPU</code> when the packed
matrix is already on the host. Its exact mode caps the memoization at 16 stops. CPU 2-opt
allows 65,535 stops within square array indexing and 4,294,967,295 passes within its uint32
counter. Choose a practical CPU pass and matrix budget for the workload.</p>
<p>{/* lens:GPUNetworkStopTour */}</p>
<h3 id="addnetworkstoptourlegpathrecipe"><code>addNetworkStopTourLegPathRecipe</code></h3>
<p>Declare the tour before this recipe and call it once per desired zero-based <code>legIndex</code>.
It borrows the two resident stop node rows and forwards validity into bounded reachability
and path extraction. Pass the matrix producer's search CSR and live weights, computed
with zero seed costs. Supply <code>matrix: matrix.result</code> to preserve search direction and cutoff.
Forward search is the default when matrix metadata is omitted. Reverse search starts at
the leg's end, then publishes node IDs and rows in physical travel order before clipping
to the caller's path capacity. Offsets and required count describe the full extracted path.
An invalid tour produces no extracted legs. If a topology certificate is supplied, both it
and a converged search are required before extraction. Keep path destinations physically
separate from the tour, CSR, cutoff and optional node IDs. The recipe inherits the search
budgets and the <code>maximumPathLength</code> extraction bound (default 1,024, cap 65,536 nodes).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkStopTour,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  addNetworkStopTourLegPathRecipe,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkCostMatrix,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkStopTourOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> NetworkStopTourLegPathRecipeProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// matrix is a declared GPUNetworkCostMatrix using searchTopology and zero seed costs.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> searchTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NetworkStopTourLegPathRecipeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// tourOutput and pathOutput contain caller-owned destinations.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tourOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkStopTourOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pathOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NetworkStopTourLegPathRecipeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkStopTour</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({matrix: matrix.result, output: tourOutput}));</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addNetworkStopTourLegPathRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  tour: tourOutput,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  legIndex: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology: searchTopology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  matrix: matrix.result,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: pathOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>{/* lens:addNetworkStopTourLegPathRecipe */}</p>
<h3 id="gputerrainedgecosts"><code>GPUTerrainEdgeCosts</code></h3>
<p><code>GPUTerrainEdgeCosts</code> densifies packed XY lines, polygon rings or directed network-edge polylines,
samples a raster elevation band and publishes profiles and directional walking seconds. Input
positions and the axis-aligned grid share a planar native metre frame. Calibrate the band to
elevation metres. A splat-derived height band can use the same input when it meets this contract.
A declared grid CRS must establish metre units on both horizontal axes. Omitting CRS metadata
declares the grid is already in the input metre frame. Give positions relative to the sampler's
<code>localOrigin</code> to preserve float32 resolution at large projected coordinates.</p>
<p>Use <code>lineOffsets</code> that increase or stay equal from zero through <code>positions.length</code>. In open mode,
each part can be a directed edge. Set <code>closedLines: true</code> to measure rings, which close implicitly
and drop a bit-exact duplicate terminal vertex. Supply <code>sourceFeatureRows</code> to associate shells and
holes with a polygon row. Each ring has a separate summary. Output <code>sourcePartRows</code> identifies
the input part and <code>sourceFeatureRows</code> defaults to that row if no map was supplied. Per-vertex
<code>sourceEdgeRows</code> names the original starting vertex of the source segment, or the original final
vertex at an open part's terminal sample. Edgewise subdivision preserves bends. Opposite
traversals interpolate in the same endpoint order, so they query the same locations in reverse.</p>
<p>Write the metre spacing into <code>segmentizeParameters</code> and the matching affine and interpolation
settings into <code>samplingParameters</code>. The subdivision cap defaults to 1024 and cannot exceed the
smaller of 2^24 and <code>floor(0xffffffff / positions.length)</code>. Each output column and status word
uses a separate caller-owned buffer, subject to device storage limits. <code>output.positions.length</code>
sets the vertex capacity. Profile columns cover that capacity, <code>output.lineOffsets</code> covers the
part count plus one, summaries cover the part count, and status words each have one <code>uint32</code> row.</p>
<p>Each finite adjacent sample pair yields a signed grade for the outgoing leg. Horizontal length
sums planar leg lengths, and <code>length3D</code> sums 3D chords. <code>ascent</code> and <code>descent</code> sum positive and
absolute negative elevation changes. Net <code>grade</code> is endpoint rise divided by horizontal length,
with zero for resolved rings and zero runs. Both walking times divide each horizontal leg length
by the Tobler speed in metres per second and sum the times. The speed is
<code>6 * exp(-3.5 * abs(grade + 0.05))</code> km/h, using the opposite grade for reverse travel. A ring
includes its closing leg. A valid singleton has zero length and cost.</p>
<p>Read profile vertices below <code>status.vertexCount</code>. <code>status.requiredVertexCount</code> reports demand
after the piece limit and before storage clamping. <code>status.count</code> and <code>status.requiredCount</code>
both count input parts. On vertex overflow the readable prefix survives, but the part ending at
the capacity boundary and all later parts lose their summaries. A truncated ring has no artificial
closing leg. A cap hit or an emitted leg exceeding positive requested spacing by more than
2^-20 relative sets <code>status.approximation</code>. This check uses emitted float32 positions even when
DEM samples are missing. Approximate parts retain available measures and costs.</p>
<p>The default policy propagates no-data cells that contribute to interpolation. <code>renormalize</code> uses
the sampler's partial-support policy. Missing or nonfinite heights have NaN elevation and zero
validity. A part with a gap or no vertices has NaN measures and impassable costs. Measured legs
on either side of a gap remain visible. Extreme walking times use a guarded float32 log-space
fallback that requires a normal horizontal leg length. In a multi-leg part, each directed leg
time must fit under <code>2^127 / nextPowerOfTwo(legCount)</code> seconds to protect the sum. An unavailable
direction returns <code>+Infinity</code> while the geometry and any representable opposite cost remain
available. <code>status.unresolvedCount</code> counts affected parts once. <code>status.complete</code> certifies that
all parts resolve at the requested spacing, including both walking directions.</p>
<p>For a directed CSR in a different order from the polylines, bind the packed
<code>uint32x2</code> <code>edgeParts</code> map and a packed <code>float32</code> <code>output.weights</code> view, one row
per directed CSR slot. Each map row contains the source part and direction word
(0 for forward and 1 for reverse). Invalid map rows receive +Infinity, which closes
the slot for routing. The existing completeness status covers the source profiles.
Bind <code>output.weights</code> directly as <code>GPUNetworkTopology.weights</code>.</p>
<p>For a directed CSR, put edge polylines in slot and traversal order and use <code>output.forwardCosts</code>
as <code>GPUNetworkTopology.weights</code>. For an inbound search, permute the original <code>forwardCosts</code>
with the transposed edges. Use <code>reverseCosts</code> when materializing a physically traversable
opposite-direction edge. Pass <code>GPUNetworkCostMatrix.output.costs</code> to <code>GPUNetworkCostWeights</code>
and combine matrix convergence, any topology certificate and
<code>GPUTerrainEdgeCosts.output.status.complete</code> into the GPU <code>costsComplete</code> word.</p>
<h4 id="how-it-computes-15">How it computes</h4>
<p><code>GPULineSegmentize</code> determines the subdivision and packed offsets. <code>GPURasterSampling</code> queries
the emitted positions. Public luma.gl segmented and scalar reductions aggregate the per-leg
measures and status. For regular cumulative stations, see
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterprofile"><code>GPURasterProfile</code></a>.</p>
<p>{/* lens:GPUTerrainEdgeCosts */}</p>
<p>{/* parameters: GPUTerrainEdgeCosts generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerrainedgecosts-parameters"><code>GPUTerrainEdgeCosts</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUTerrainEdgeCosts</code>.</p>
<ul>
<li>Packer: <code>getGPULineSegmentizeParameterValues(settings)</code>, writes <code>GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Import <code>getGPULineSegmentizeParameterValues</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</li>
<li>Input port: <code>segmentizeParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPURasterSamplingParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_SAMPLING_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li>Import <code>getGPURasterSamplingParameterValues</code> from <code>@luma-contributors/analysis/raster-analysis</code>.</li>
<li>Input port: <code>samplingParameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULineSegmentizeParameterValues</code>:</p>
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
<td>Context of the lengths; a lon/lat context warns when the length is below float32 resolution.</td>
</tr>
<tr>
<td><code>maximumSegmentLength</code></td>
<td><code>number</code></td>
<td>Largest output segment length, in position units (<code>'planar'</code>) or sphere-radius units (<code>'spherical'</code>, meters by default). <code>0</code> or <code>Infinity</code> disables densification.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterSamplingParameterValues</code>:</p>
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
<td><code>method</code> (optional)</td>
<td><code>GPURasterSamplingMethod</code></td>
<td>Interpolation method. Defaults to <code>'bilinear'</code>.</td>
</tr>
<tr>
<td><code>noDataPolicy</code> (optional)</td>
<td><code>GPURasterSamplingNoDataPolicy</code></td>
<td>Nodata handling for bilinear and bicubic. Defaults to <code>'propagate'</code>.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to <code>[0, 0]</code> (absolute positions). Pass the raster or tile corner <code>[minX, minY]</code> for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworkcostweights"><code>GPUNetworkCostWeights</code></h3>
<p>Convert a facility-by-node travel-cost matrix into sparse catchment weights with a cost cutoff and distance decay.</p>
<p>Optional <code>costsComplete</code> (the matrix <code>status.converged</code>) and <code>costLimit</code> (the matrix limit view) drive <code>output.status.complete</code>. It is 1 only when the matrix is complete, no in-range entry was dropped for capacity, and the weights <code>costLimit</code> does not exceed the matrix limit. A converged matrix with a smaller horizon is not complete for a larger cutoff. <code>output.status.complete</code> requires <code>costsComplete</code>. Withhold dependent weights/scores when that
word is zero, even if final <code>overflow</code> is zero. <code>outputWeights.status.complete</code> retains that
positive certificate; supplied <code>costsComplete</code> or <code>costLimit</code> requires a <code>complete</code> destination. NaN producer horizons cannot certify the consumer
cutoff. <code>Infinity</code> is unbounded for binary, exponential and power decay. Gaussian decay requires a
cutoff that encodes as a positive finite float32.</p>
<p><a href="/luma-contributors/fn/network-cost-weights">View Network cost weights (result)</a></p>
<p>Turns a network cost matrix (the <code>output.costs</code> of <code>GPUNetworkCostMatrix</code>, one row per start row)
or a reachability result (one row per lane) into <code>GPUSpatialWeights</code> with a distance decay, so every
weights consumer runs on network costs. The main use is <code>GPUCatchmentAccessibility</code> (2SFCA and 3SFCA)
on travel times: with facilities on the matrix rows, <code>orientation: 'rows'</code> gives the facility weights
and <code>orientation: 'columns'</code> their exact transpose, the demand weights.</p>
<ul>
<li>An entry becomes a slot when its cost is finite, non-negative and <code>&#x3C;= costLimit</code>. Its weight is the
decay <code>f(c)</code> and its distance is the cost. Slots are laid out row by row with ascending neighbor
IDs, so the weights are deterministic; a zero cost (a facility at its own demand location) is kept.</li>
<li>Decays (per frame, <code>getGPUNetworkCostWeightsParameterValues</code>): <code>'none'</code> (1, the binary catchment),
<code>'exponential'</code> <code>exp(-beta c)</code>, <code>'power'</code> <code>max(c, minimumCost)^-beta</code>, and <code>'gaussian'</code>, the Dai
(2010) kernel <code>(exp(-c^2 / 2L^2) - exp(-1/2)) / (1 - exp(-1/2))</code> with <code>L = costLimit</code>, which is 1 at
0 and 0 at the limit (weights consumers skip zero-weight slots).</li>
<li>Supply explicit finite nonnegative <code>beta</code> for <code>'exponential'</code> and <code>'power'</code>; zero is valid.
Binary <code>{costLimit}</code> and <code>'gaussian'</code> do not need a rate. The power floor must encode as a positive
finite float32 and defaults to 1 cost unit.</li>
<li><code>columns</code> maps locations to matrix columns, for example the node each demand location is snapped
to, so neighbor IDs index locations rather than nodes. Out-of-range columns are unreached.</li>
<li>The count pass supports up to 16,777,214 weights rows. Construction checks <code>rowCount</code> in
<code>'rows'</code> orientation and the number of locations in <code>'columns'</code> orientation. The count dispatch
reserves a 256-invocation workgroup for each weights row and one for the trailing scan word.</li>
<li>Capacity is <code>output.neighbors.length</code>. Slots past capacity are dropped, and the offsets describe
the retained CSR prefix. <code>output.status.overflow</code> flags truncation, and
<code>output.status.requiredCount</code> counts in-range entries before truncation, saturated at
<code>0xffffffff</code>. A saturated count is a lower bound on the true count.</li>
<li><code>output.status</code> accepts <code>overflow</code>, <code>requiredCount</code> and <code>complete</code>. Each requested view receives
one uint32 word. Construction rejects unsupported fields, including inherited ones.</li>
<li>Passes: a per-row count, an exclusive scan into <code>offsets</code>, an ordered per-row fill and a finalize
pass. The scan saturates offsets when the product of matrix rows and locations exceeds <code>0xffffffff</code>.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkCostWeights, getGPUNetworkCostWeightsParameterValues}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCatchmentAccessibility} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ALL views below belong to this one scoring graph. Import the retained matrix and evidence here.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrixCosts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrixComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// whole source + search certificate</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fixedMatrixHorizon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// fixed horizon associated with those costs</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nodeCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> supply</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one row per facility</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> demand</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one row per node</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> accessibility</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one row per node</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'catchment-decay'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNetworkCostWeightsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({costLimit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, decay: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gaussian'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decayView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> capacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> nodeCount;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> allocateWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-offsets\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: rowCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-neighbors\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: capacity});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-values\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: capacity});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-overflow\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-complete\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {complete, output: {offsets: offsets.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), neighbors: neighbors.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: weights.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), status: {overflow: overflow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      complete: complete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}}};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> allocateWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, facilityCount);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> demandOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> allocateWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'demand'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodeCount);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityConverter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facility-weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, costs: matrixCosts,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: facilityCount, orientation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: decayView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costsComplete: matrixComplete, costLimit: fixedMatrixHorizon, output: facilityOutput.output});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> demandConverter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'demand-weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, costs: matrixCosts,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: facilityCount, orientation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'columns'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: decayView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costsComplete: matrixComplete, costLimit: fixedMatrixHorizon, output: demandOutput.output});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(facilityConverter);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(demandConverter);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> facilityConverter.outputWeights;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> demandWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> demandConverter.outputWeights;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Each handle includes positive status.complete, independently of final overflow.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The consumer checks BOTH inherited words; no candidateOverflow companion is needed.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">facilityWeights.status?.complete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">demandWeights.status?.complete) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Both weights handles must retain their certificate'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCatchmentAccessibility</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'2sfca'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, supply, demand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  facilityWeights, demandWeights, output: {accessibility}}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireBothWeightsComplete</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // After this graph submits, successfully read BOTH positive certificates before publishing scores.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> certificate</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [facilityOutput.complete, demandOutput.complete]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> certificate.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Missing weights certificate'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> DataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, bytes.byteLength).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (complete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Withhold dependent weights and scores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The outputWeights handles stay in this graph. A second graph must import the retained CSR and</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// BOTH status allocations itself, then recheck their certificates; it cannot reuse these graph views.</span></span></code></pre>
<p>Both <code>outputWeights</code> handles retain their own positive certificate. The consumer independently
checks each: either inherited <code>complete = 0</code> suppresses every accessibility row to NaN, even
when both final overflow words are zero. An optional explicit <code>costsComplete</code> is an additional
AND gate; a nonzero explicit word cannot override either inherited zero. A caller need not
manufacture a <code>candidateOverflow</code> word to carry positive completeness.</p>
<p>For a hand-worked two-node control, use one facility of supply 2, demand <code>[1, 1]</code>, matrix
costs <code>[0, 2]</code>, binary decay and cutoff 1. Only demand row 0 is in the catchment, so the complete
result is <code>[2, 0]</code>. Setting either inherited certificate to zero gives <code>[NaN, NaN]</code>; restoring
both to one recovers <code>[2, 0]</code>. With both inherited words one, an additional explicit
<code>costsComplete = 0</code> also gives <code>[NaN, NaN]</code>. These are distinct gates, so keep the successful
readbacks of <strong>both</strong> converter certificates above before publishing scores; if an explicit
gate is supplied, verify it too.</p>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPUNetworkCostWeights */}</p>
<p><a href="/luma-contributors/fn/network-cost-weights">View Network cost weights (datum)</a></p>
<p><a href="/luma-contributors/fn/network-cost-weights">View Network cost weights (formula)</a></p>
<p><a href="/luma-contributors/fn/network-cost-weights">View Network cost weights (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-cost-weights">View Network cost weights (graph)</a></p>
<p>{/* parameters: GPUNetworkCostWeights generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworkcostweights-parameters"><code>GPUNetworkCostWeights</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkCostWeights</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkCostWeightsParameterValues(settings)</code>, writes <code>GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
<li>Packer: <code>getGPUNetworkCostWeightsParameterValues(settings)</code>, writes <code>GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkCostWeightsParameterValues(settings)</code> for <code>{ costLimit: number; minimumCost?: number | undefined; } &#x26; { decay?: "none" | "gaussian" | undefined; beta?: number | undefined; }</code>:</p>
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
<td><code>costLimit</code></td>
<td><code>number</code></td>
<td>Catchment cost: an entry becomes a neighbor when its cost is finite, non-negative and <code>&#x3C;= costLimit</code>. <code>Infinity</code> keeps every reached entry. Gaussian decay requires a positive finite float32 cutoff.</td>
</tr>
<tr>
<td><code>minimumCost</code> (optional)</td>
<td><code>number</code></td>
<td>Floor of the <code>'power'</code> decay. Must encode as a positive finite float32. Defaults to 1.</td>
</tr>
<tr>
<td><code>decay</code> (optional)</td>
<td><code>'none' | 'gaussian'</code></td>
<td>-</td>
</tr>
<tr>
<td><code>beta</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUNetworkCostWeightsParameterValues(settings)</code> for <code>{ costLimit: number; minimumCost?: number | undefined; } &#x26; { decay: GPUNetworkCostWeightsDecay; beta: number; }</code>:</p>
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
<td><code>costLimit</code></td>
<td><code>number</code></td>
<td>Catchment cost: an entry becomes a neighbor when its cost is finite, non-negative and <code>&#x3C;= costLimit</code>. <code>Infinity</code> keeps every reached entry. Gaussian decay requires a positive finite float32 cutoff.</td>
</tr>
<tr>
<td><code>minimumCost</code> (optional)</td>
<td><code>number</code></td>
<td>Floor of the <code>'power'</code> decay. Must encode as a positive finite float32. Defaults to 1.</td>
</tr>
<tr>
<td><code>decay</code></td>
<td><code>GPUNetworkCostWeightsDecay</code></td>
<td>Exponential and power decay require beta; binary and Gaussian accept its omission.</td>
</tr>
<tr>
<td><code>beta</code></td>
<td><code>number</code></td>
<td>Finite nonnegative rate, also finite after float32 conversion, in inverse cost units (exponential) or exponent (power). Zero explicitly selects constant weights.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworkisochrones"><code>GPUNetworkIsochrones</code></h3>
<p>Turn road-network travel times into cost-band triangles or cell outlines around the reachable streets.</p>
<p><a href="/luma-contributors/fn/network-isochrones">View Network isochrones (result)</a></p>
<p>Isochrone polygons from a network <code>topology</code> with <code>nodePositions</code> (pgRouting <code>pgr_drivingDistance</code>
with a buffer, QGIS service area polygons). Costs come from the caller (<code>costs</code>, for example
<code>GPUNetworkServiceAreas</code> <code>output.costs</code>) or from <code>startNodes</code>, which runs <code>GPUNetworkReachability</code>
and writes <code>costs</code>; <code>costs</code> and <code>assignments</code> therefore stay top-level props, inputs or
outputs depending on <code>startNodes</code>. With <code>startNodes</code>, <code>output.status.converged</code>
(one row) reports whether that search reached a fixpoint within <code>maximumIterations</code>, and
<code>localIterations</code> sets its hops per round. A 0 means the costs, and so every polygon, are truncated
too small. As on <code>GPUNetworkReachability</code> and <code>GPUNetworkServiceAreas</code> the flag is optional, and
omitting it accepts that truncation unchecked. The optional one-row <code>uint32</code>
<code>output.status.iterationLimitReached</code> is the complement of <code>converged</code> and can be requested alone.
Both the plain reachability search and the facility-label search forward it; with assignments,
label-round exhaustion also sets it. Both ports require <code>startNodes</code> and separate buffers from
inputs, geometry outputs and each other. Budget exits still publish incumbent costs and geometry.</p>
<p>Every published output must occupy a distinct logical byte range, including <code>costs</code> and
<code>assignments</code> when <code>startNodes</code> is supplied. Construction rejects aliases and names the two output
ports. Outputs written in separate passes may use disjoint ranges of one allocation; bindings
used together must also satisfy their alignment and read/write separation requirements.
The contributor snapshots declared option and port fields at construction, including inherited
and non-enumerable getters on class-backed output maps; later caller mutations do not change
validated bindings. GPU view identities are retained,
so their contents remain per-frame inputs. The labelled decode, triangle-label and cell-label
passes validate their co-bound ports at construction as well.</p>
<ul>
<li><strong>Raster path.</strong> Every edge is sampled at up to <code>raster.maximumSamplesPerEdge</code> points. The cost is
interpolated linearly from the source node along the edge weight, and the minimum (default) or
maximum cost is written to the pixels within the walking buffer (<code>bufferRadius</code>, with cost
<code>cost + walkCostPerUnit * distance</code>) using integer atomics on order-preserving float bits, so the
result is independent of thread order. In <code>'max'</code> mode the cost of a sample is first reduced to
the cheaper of the two directions of its road (<code>min(cost[u] + t w, cost[v] + (1 - t) wReverse)</code>
when a slot <code>v -> u</code> exists), so the maximum runs over the samples and roads within the buffer of
a pixel and never over a road and its own reverse direction. The raster feeds <code>GPUIsobands</code>: band
<code>k</code> is cost in <code>(costBreaks[k - 1], costBreaks[k]]</code> (a cost exactly on a break is within it, as in
<code>GPUNetworkReachability</code> bands), and the last band is beyond the last break, which includes unreached
space. The default <code>lastBand</code> is <code>breakCount - 1</code>, so unreached space gets no triangles.</li>
<li><strong>Cell path.</strong> Nodes with cost at most <code>cellCostLimit</code> are keyed to H3 or Quadbin cells
(<code>GPUCellAggregation</code>, or <code>GPUPointToCell</code> then <code>GPUCellAggregation</code>) and outlined with
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellsetoutline"><code>GPUCellSetOutline</code></a>.
Positions must be longitude and latitude. <code>cellOutline.rings</code> (same options as
<code>GPUCellSetOutline</code> <code>rings</code>: <code>vertexTolerance</code>, <code>normalizeWinding</code>, <code>output</code>) chains the outline into
closed isochrone rings with shells, holes, shell assignment and an optional polygon layout
(<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpusegmentringassembly"><code>GPUSegmentRingAssembly</code></a>).
One run is one cost limit, so bands need one run each. The <code>polygons</code> output plugs into
<code>GPUPointInPolygonJoin</code> for "is this demand point inside the isochrone", which
<code>addDriveTimeCatchmentRecipe</code> wires as <code>isochrones.joinDemand</code>. The recipe is exported from this
entry (<code>@luma-contributors/analysis/gpu-network</code>) and documented with the other recipes in
<a href="/luma-contributors/docs/api/gpu-spatial-analysis">spatial analysis</a>.
For the recipe's <code>maximumSnapDistance</code>, no warning is possible because the distance is a GPU view; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</li>
<li><strong>Parameters.</strong> Per-frame values are packed with
<code>getGPUNetworkIsochronesParameterValues({breakCount, extent, bufferRadius, walkCostPerUnit, firstBand, lastBand, cellCostLimit})</code> into a 12-element float32 view. <code>costBreaks</code> is a float32 view
whose length is the maximum break count. The raster size, <code>maximumBufferPixels</code> (default 6, at most
16), <code>maximumSamplesPerEdge</code> (default 64, at most 1024), <code>unreachedCost</code> (default 1e30) and the
mode are compile-time. The packed float32 <code>extent</code> endpoints must be finite with a positive width
and height; an extent that rounds to zero width (for example width 0.25 at 1e7) is rejected.</li>
<li><strong>Accuracy.</strong> Pixel accurate. Edges are straight node-to-node segments, the outer contour is inset
by up to one pixel (interpolation toward <code>unreachedCost</code>), and the effective buffer is at least half
a pixel diagonal, truncated at <code>maximumBufferPixels</code>. The raster is planar in the units of
<code>topology.nodePositions</code>, so use projected meters for an isotropic buffer. An edge longer than
<code>maximumSamplesPerEdge * bufferRadius / 2</code> leaves gaps.</li>
<li><strong>Facilities.</strong> <code>assignments</code> (a <code>uint32</code> view of the facility per node) is an input, or, when <code>startNodes</code>
is given, an output: the nearest-facility allocation of <code>GPUNetworkServiceAreas</code> (ties to the lowest
row; <code>maximumLabelIterations</code> bounds its rounds). Raster and outline capacity status is in
<code>raster.output.status</code> and <code>cellOutline.output.status</code>. <code>raster.output.pixelFacilities</code> (minimum mode, at most 255
sources; the pixel word keeps the top 24 cost bits, relative precision 2^-15) and
<code>raster.output.triangleFacilities</code> label the raster path, and <code>raster.rings</code> writes band rings
(<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuisolines-and-gpuisobands"><code>GPUIsobandRings</code></a>).
A triangle takes the labelled sample nearest its centroid across the full raster in world
units; equal distances choose the smaller facility row. A parallel min-label spatial hierarchy
skips empty regions, and distance lower bounds prune regions beyond the current nearest sample.
Candidate distances use local vertex displacements without rounding a world-space centroid.
Rectangular pixel widths and heights both enter that distance. Unlabelled rasters and slots past
triangle count write <code>0xffffffff</code>. Negative or non-finite node
costs are ignored by both geometry paths; <code>-0</code> is valid zero. Raster splatting also ignores
negative or non-finite edge weights. Values whose magnitude reaches the internal <code>3e38</code>
ceiling are ignored so arithmetic stays finite.
On the cell path <code>cellOutline.byFacility</code> with <code>cellFacilities</code> gives each cell the facility of its
cheapest node and outlines with groups, so rings never mix facilities (Quadbin is keyed through
<code>GPUPointToCell</code>). A supplied <code>cellOutline.table</code> determines the row capacity from
<code>table.cells.length</code>; <code>tableCapacity</code> applies only when the table is omitted (default: node
count). Caller-owned <code>cellFacilities</code> must have exactly that many rows; omitted facility and
minimum-cost buffers use the same capacity. With a supplied table, <code>tableCapacity</code> is ignored,
including zero. The table receives sorted distinct cell keys and reached-node counts in <code>rowCount</code>, with
optional <code>status.requiredCount</code> and <code>status.candidateOverflow</code> diagnostics. This composition
supplies no per-node aggregation values: requesting <code>table.fixedPointSum</code>, <code>sum</code>, <code>minimum</code> or
<code>maximum</code> is refused at construction. The same refusal applies through
<code>addDriveTimeCatchmentRecipe</code>'s <code>isochrones.cellOutline.table</code> option. For value reductions,
run <code>GPUCellAggregation</code> separately with its
<code>values</code> input. Without a supplied table, <code>tableCapacity</code> must be at least the node count: the
internal cell-loss flag is not published, so potentially lossy transient tables are refused.
With a smaller caller-owned table, check <code>table.status.overflow</code> before treating any derived
outline or rings as complete; <code>cellOutline.output.status.overflow</code> reports segment-capacity
loss only. The drive-time catchment recipe exposes the supplied table's status as the
<code>isochrone-cells</code> stage and enforces the same transient-capacity rule through this contributor.
Each optional <code>requiredCount</code> reports demand before its own capacity limit. For rings, a closed
four-edge square needs five position rows; four rows yield count 0, requiredCount 1 and overflow 1.
Raster-ring <code>status.edgeOverflow</code> separately reports intermediate boundary-edge loss, even when
ring <code>status.overflow</code> is 0 because the truncated edges form no closed ring. Check both flags.
The drive-time recipe forwards that edge-loss view as <code>candidateOverflow</code> on the
<code>isochrone-band-rings</code> stage; its <code>overflow</code> still reports ring/vertex capacity loss.
The same stage retains a supplied ring <code>status.complete</code> as its separate positive <code>complete</code>
certificate; neither a zero edge-loss word nor a zero final-overflow word replaces that evidence.</li>
<li><strong>Coordinates.</strong> The public <code>spatialContext</code> always holds a resolved context. Omitted means
native planar for <code>raster</code>, or <code>{coordinateSpace: 'longitude-latitude', metric: 'none'}</code> for
<code>cellOutline</code> alone. With both outputs and no context, the raster's planar default applies and
cell-outline positions remain unchecked for compatibility. An explicit context checks both
paths: longitude/latitude with <code>raster</code> throws (project into an AEQD frame first), and planar
with <code>cellOutline</code> throws. Lambert equal-area frames are rejected because buffers measure distance.</li>
<li><strong>Limits.</strong> The cell path samples reached nodes only, so long edges on sparse networks drop cells. The
rings follow the cell outline, so they have cell resolution. Three mid-latitude H3 pentagons (resolutions
2, 3 and 5; alone, in disks, as holes and open rings) match h3-js <code>cellsToMultiPolygon</code>; the two polar
pentagons enclose a pole and have no planar lng/lat orientation.
Before declaring search nodes or allocating scratch, the contributor checks caller STORAGE
bindings, its direct raster/cell scratch bindings, and raster-ring edge/ring capacity limits.
Child contributors also validate their own intermediate allocations. In particular,
a raster needs <code>4 * width * height</code> bytes for its encoded pixels, and the same amount for values
when no values output is supplied. An 8,192 by 8,192 raster needs 256 MiB per such binding and is
rejected on a device with a 128 MiB storage binding limit. A transient cell table needs
<code>8 * tableCapacity</code> bytes for its cell keys; facility scratch uses four bytes per table row.
Raster rings use <code>getGPUIsobandRingsMaximumEdgeCapacity</code> and
<code>getGPUIsobandRingsMaximumRingCapacity</code> for the outer preflight, so on a 128 MiB binding device
<code>raster.rings.edgeCapacity</code> is at most 8,388,608.</li>
</ul>
<h4 id="how-it-computes-17">How it computes</h4>
<p>{/* lens:GPUNetworkIsochrones */}</p>
<p><a href="/luma-contributors/fn/network-isochrones">View Network isochrones (datum)</a></p>
<p><a href="/luma-contributors/fn/network-isochrones">View Network isochrones (formula)</a></p>
<p><a href="/luma-contributors/fn/network-isochrones">View Network isochrones (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-isochrones">View Network isochrones (graph)</a></p>
<h4 id="adddrivetimecatchmentrecipe"><code>addDriveTimeCatchmentRecipe</code></h4>
<p>Snap facilities and demand points to roads, compute <strong>facility to demand</strong> drive-time catchments
and count demand per cost band. <code>bands.rowCount</code> counts the demand rows assigned to each
band. When <code>demandValues</code> is supplied, <code>bands.sum</code> and <code>bands.mean</code> summarize those values.</p>
<p>Bind caller-owned GPU status destinations to the documented fields for their stage. An unsupported
field declared with GPU storage fails during preparation, before the caller graph is changed.
This includes inherited and non-enumerable data properties. The recipe leaves unsupported status
getters, CPU attachment getters, and lazy metadata array elements unread.</p>
<p>The two snapping stages have independent point-row domains:</p>
<table>
<thead>
<tr>
<th>Recipe input</th>
<th>Snapping stage input</th>
<th>Fixed point count</th>
<th>Row domain</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>facilities</code></td>
<td><code>snap-facilities.positions</code></td>
<td><code>facilities.length</code></td>
<td>Facility rows</td>
</tr>
<tr>
<td><code>demand</code></td>
<td><code>snap-demand.positions</code></td>
<td><code>demand.length</code></td>
<td>Demand rows, independent of facility rows</td>
</tr>
</tbody>
</table>
<p>These lengths count points, not road nodes or caller IDs. Both position views and
<code>topology.nodePositions</code> must use the same context/frame. Omitting <code>spatialContext</code> means
native planar coordinates: both snappers measure Euclidean distance in the input coordinate
units. In a feet-based frame a road five feet from a point has snap distance 5; a three-meter
<code>maximumSnapDistance</code> must be converted to <code>3 / 0.3048</code> feet before upload. An explicit planar
context uses that frame's declared length unit. With an explicit longitude/latitude context,
positions are degrees while snap distances and <code>maximumSnapDistance</code> use the context's length
unit (meters by default, or kilometers when selected), never degrees. Travel times and
<code>costBreaks</code> instead use the cost unit of <code>topology.weights</code>.</p>
<p>Raster output requires planar coordinates: project geographic inputs first. Cell outlines
accept longitude/latitude; explicitly planar contexts are rejected on the cell-outline route
(the older omitted-context route remains supported). Leading CSR slots before <code>offsets[0]</code>
are unowned and ignored. Long-road raster sampling is bounded: samples use fractions
<code>i / (sampleCount - 1)</code>, so an exact midpoint is sampled only when the sample count is odd.
The default cap is 64; at that cap the central fractions are <code>31/63</code> and <code>32/63</code>, about
0.4920635 and 0.5079365. A midpoint pixel can remain empty on a long edge. The earlier
three-sample regression includes the midpoint because three is odd. Increase
<code>raster.maximumSamplesPerEdge</code> or the buffer radius when the sample spacing leaves gaps.</p>
<p>On the cell-outline route, source cell aggregation loss propagates through outline/ring evidence
into <code>isochrone-demand.status.candidateOverflow</code>, separate from the demand join's final
<code>overflow</code> and <code>uncertainCount</code>. A ring <code>candidateOverflow != 0</code> or <code>complete = 0</code> sets this
inherited-loss word and suppresses demand feature IDs to <code>0xffffffff</code>. Inspect all applicable
source/search, ring and join certificates before interpreting a demand point as outside: an
unmatched ID alone is inconclusive. Recheck evidence on each submission; a clean replay can
restore geometry and demand matches.</p>
<p>Coincident facility and demand endpoints remain accessible at zero cost even when a road is
one-way. Interior movement still obeys its permitted directions. The recipe's min-mode raster
includes the direct paths from each snapped facility to its road endpoints, so early bands can
appear around facilities inside streets even when neither endpoint lies in that band. The recipe
requires min raster mode; the standalone isochrone contributor still supports max mode.
<code>GPUNetworkIsochronesRaster.sourcePaths</code> supplies these additional directed paths through the
same splatter, with optional assignments in the main network's start-row identity space.</p>
<p><a href="/luma-contributors/fn/drive-time-catchment">View Drive-time catchment (result)</a></p>
<p>A snapped point lies at fraction <code>f</code> of the straight road between the two end nodes of its edge. The road is
driven in a direction only when the topology has a passable edge that way, at the weight of the cheapest
one, so a one-way edge is driven one way. An interior facility gets one start row (the other row of
<code>startNodes</code> is <code>0xffffffff</code>); a facility coincident with an endpoint also seeds that node at zero cost. The demand time is the smallest of <code>cost[source] + f * w(source -> target)</code>,
<code>cost[target] + (1 - f) * w(target -> source)</code> and, for each facility snapped to the same road, the way
straight along it (<code>abs(f - f_facility) * w</code> on a two-way road of one cost). Demand beside its facility
therefore gets the short way along the road, not the way out to an end node and back. The facilities are
sorted by road and each demand point binary-searches its own, so it is compared only with the facilities
snapped to that road. Band <code>k</code> holds the times in
<code>(costBreaks[k - 1], costBreaks[k]]</code>: a time exactly on a break is within it, as in the bands of
<code>GPUNetworkReachability</code> and <code>GPUNetworkIsochrones</code>. An unsnapped or unreached demand point has the time
<code>+Infinity</code> and no band.</p>
<h4 id="how-it-computes-18">How it computes</h4>
<p>{/* lens:addDriveTimeCatchmentRecipe */}</p>
<p><a href="/luma-contributors/fn/drive-time-catchment">View Drive-time catchment (datum)</a></p>
<p><a href="/luma-contributors/fn/drive-time-catchment">View Drive-time catchment (formula)</a></p>
<p><a href="/luma-contributors/fn/drive-time-catchment">View Drive-time catchment (kernel)</a></p>
<p><a href="/luma-contributors/fn/drive-time-catchment">View Drive-time catchment (graph)</a></p>
<p>{/* parameters: GPUNetworkIsochrones generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworkisochrones-parameters"><code>GPUNetworkIsochrones</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkIsochrones</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkIsochronesParameterValues(settings)</code>, writes <code>GPU_NETWORK_ISOCHRONES_PARAMETER_LENGTH</code> (12) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkIsochronesParameterValues</code>:</p>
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
<td><code>breakCount</code></td>
<td><code>number</code></td>
<td>Number of active ascending cost breaks, at most <code>costBreaks.length</code>. <code>breakCount + 1</code> bands exist: band <code>k</code> holds cost in <code>(costBreaks[k - 1], costBreaks[k]]</code>, band 0 everything at or below the first break and the last band everything above the last active break (including unreached pixels). A cost exactly on a break is within it, the rule of <code>GPUNetworkReachability</code> bands.</td>
</tr>
<tr>
<td><code>extent</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Raster extent <code>[minX, minY, maxX, maxY]</code> in the context's length unit. Row 0 is at <code>minY</code>. The packed float32 endpoints must be finite with a positive width and height (an extent of width 0.25 at 1e7 rounds to zero width and is rejected).</td>
</tr>
<tr>
<td><code>bufferRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Walking buffer radius in the context's length unit. Pixels within it of an edge sample get that sample's cost plus <code>walkCostPerUnit</code> times the distance. The effective radius is at least half a pixel diagonal so every sample marks its own pixel. Defaults to 0.</td>
</tr>
<tr>
<td><code>walkCostPerUnit</code> (optional)</td>
<td><code>number</code></td>
<td>Cost per context length unit walked off the network inside the buffer. Defaults to 0.</td>
</tr>
<tr>
<td><code>firstBand</code> (optional)</td>
<td><code>number</code></td>
<td>First band emitted as geometry. Defaults to 0.</td>
</tr>
<tr>
<td><code>lastBand</code> (optional)</td>
<td><code>number</code></td>
<td>Last band (inclusive) emitted as geometry. Defaults to <code>breakCount - 1</code>, so unreached space has no triangles.</td>
</tr>
<tr>
<td><code>cellCostLimit</code> (optional)</td>
<td><code>number</code></td>
<td>Cost limit of the cell-outline path: nodes with cost <code>&#x3C;=</code> it contribute their cell. Defaults to <code>Infinity</code>, every reached node.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworknoding"><code>GPUNetworkNoding</code></h3>
<p>Split raw centrelines at their intersections, merge end points within a tolerance, and return nodes, edge pieces and a network.</p>
<p><a href="/luma-contributors/fn/network-noding">View Network noding (result)</a></p>
<p>Maximum: <code>intersectionCapacity</code> is at most <code>getGPUNetworkNodingMaximumIntersectionCapacity(device)</code> (1048576 on a default device), a quarter of <code>getGPULineSplitMaximumPieceBound(device)</code>.</p>
<p>Builds a routable network from raw linestrings. <code>GPULineSplit</code> pieces
(see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesplit-and-gpulinemerge">GPU Spatial Analysis</a>)
are the edges. Their end points are snapped by a per-frame <code>tolerance</code> (a one-row <code>float32</code> view; integer
grid cells <code>floor((x - origin) / tolerance)</code> counted from the minimum corner of the live end points, so UTM
northings keep exact cells; 0 means exact), deduplicated by a stable two-pass <code>GPUSort</code>, and the node ID
is the group rank. Cells are exact up to 2^24 per axis; a wider extent sets <code>output.status.overflow</code>. Props: <code>lines</code>, <code>intersectionCapacity</code>, <code>tolerance</code>, and <code>output</code> with <code>pieces</code>, <code>nodes</code>
(<code>positions</code> and <code>status.count</code>, optional <code>status.requiredCount</code>), <code>edges</code> (<code>fromNodes</code>, <code>toNodes</code>, <code>lengths</code>) and <code>topology</code>
(<code>offsets</code>, <code>neighbors</code>, <code>weights</code>, optional <code>edgeIds</code>), with optional <code>output.status.overflow</code> and <code>output.status.uncertainCount</code>.
Piece status supports <code>count</code>, <code>requiredCount</code>, <code>overflow</code>, <code>candidateOverflow</code>, <code>vertexCount</code> and
<code>requiredVertexCount</code>. Ring, iteration, approximation and input-validation diagnostics have no
line-split output semantics and defined views are refused at construction; omitted or explicitly
<code>undefined</code> optional fields are accepted. Uncertified pair counts belong in
<code>output.status.uncertainCount</code>. Required <code>pieces.sourceFeatureRows</code> holds input logical feature rows.
Optional <code>pieces.sourceFeatureIds</code> holds caller identities, using the feature row when the input
has no IDs. Optional <code>pieces.sourcePartRows</code> holds input part rows. For crossing single-part lines
with caller IDs <code>[91,17]</code>, the output feature rows are <code>[0,0,1,1]</code> and caller identities are
<code>[91,91,17,17]</code>. <code>pieces.geometry.sourceIds</code> is input metadata and a defined view is refused as an output. In optional
<code>pieces.vertexSourceEdges</code>, the low 31 bits identify the input edge under the segment starting at
each written vertex: use <code>word &#x26; 0x7fffffff</code> as the edge index. Bit 31
(<code>GPU_LINE_SPLIT_SELF_CONTACT</code>, <code>0x80000000</code>) marks self-contact or intersection-pair loss; the
whole word must not be used as an index. End-of-piece rows are unspecified.
<code>output.status.uncertainCount</code> counts uncertified intersection pairs; it must also be zero
when certifying a complete source network. Whole-network <code>output.status.overflow</code> includes intersection-pair loss even when
<code>pieces.status.candidateOverflow</code> is omitted, so a retained partial topology cannot appear complete.</p>
<p>A restricted <code>leafCapacity &#x3C; lines.positions.length</code> can truncate the segment-pair search.
It requires observable candidate loss: supply <code>output.pieces.status.candidateOverflow</code> or
whole-network <code>output.status.overflow</code>. With only the aggregate destination, noding allocates
an internal candidate word and folds it into that aggregate; with neither, construction refuses
the restricted layout. Final piece-storage overflow keeps its separate meaning and cannot
certify that every intersection was examined. Omit <code>leafCapacity</code> for the default full layout.</p>
<p>Declared inputs and nested output maps are captured once at construction; later caller changes to
port maps do not change the graph, while contents of the original views remain live.
When node storage has spare capacity, construct <code>GPUNetworkCostMatrix</code> with
<code>nodedTopology: noding.outputTopology</code>. This borrowed input carries the CSR, live node count and
build loss. Supply <code>output.status.sourceComplete</code> to read the source build certificate separately
from search convergence.
Starts and targets outside the live prefix are unavailable, including spare rows that could
otherwise reach themselves at zero cost. <code>sourceComplete</code> certifies the source build separately
from search <code>converged</code>; require both before treating a noded-network matrix as complete. Ordinary
explicit CSR still treats every row as a real vertex, including genuine isolated vertices.</p>
<p>The topology is undirected and feeds <code>GPUNetworkReachability</code>, <code>GPUNetworkServiceAreas</code> and the other
contributors directly. Every edge has two entries, one in the row of each end node; a loop (a closed ring,
or a piece whose two ends merge within the tolerance) has one entry in the row of its node, the rule of
<code>GPUNetworkCoarsening</code>, <code>GPUNetworkSubgraphFilter</code>, <code>GPUNetworkStatistics</code> and luma.gl's
<code>GPUGraphAlgorithmsTopology</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkNoding} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkNoding>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflowStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'noding-overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uncertainStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'noding-uncertain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> buildOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> overflowStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> buildUncertainCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> uncertainStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> noding</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkNoding</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, intersectionCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x3C;&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs.output, status: {overflow: buildOverflow, uncertainCount: buildUncertainCount}}});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(noding);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Successfully read BOTH words after submission and require both to be zero before certifying CSR.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// noding.outputTopology carries these words and live node count to a nodedTopology matrix input.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Require that matrix's sourceComplete != 0 AND converged != 0 before publishing derived scores.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireCompleteNoding</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> diagnostic</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [overflowStorage, uncertainStorage]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> diagnostic.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Missing noding diagnostic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> value</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> DataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, bytes.byteLength).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Noding overflow and uncertainCount must both be zero'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Planar only: the snapping cells, <code>tolerance</code> and edge lengths are Euclidean, so a longitude/latitude
<code>spatialContext</code> throws. Project the lines to a planar frame first (for example <code>createGPULocalFrame</code>).</p>
<p>Limits: the tolerance merges end points only (end points that straddle a grid cell boundary stay separate),
and a line that stops near another line's interior is not connected to it. Crossings that should not
connect (bridges) cannot be excluded. Capacities are fixed, and <code>output.status.overflow</code> reports a truncated result.</p>
<h4 id="how-it-computes-19">How it computes</h4>
<p>{/* lens:GPUNetworkNoding */}</p>
<p><a href="/luma-contributors/fn/network-noding">View Network noding (datum)</a></p>
<p><a href="/luma-contributors/fn/network-noding">View Network noding (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-noding">View Network noding (graph)</a></p>
<h3 id="gpunetworkaudit"><code>GPUNetworkAudit</code></h3>
<p>For a decoded Overture extract, upload the
<a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract#audit-the-directed-extract"><code>auditInput</code></a>
physical-edge columns and direction masks before calling the audit. The extract
retains the directed CSR slots associated with each audit row.</p>
<p>Audit directed topology and return a GPU-resident issue table keyed to source node or
physical edge rows. Repair candidates are hints for source review. The audit leaves the
network intact. Geometric overshoot and undershoot searches require a separate geometry pass.</p>
<h4 id="gpunetworkaudit-parameters"><code>GPUNetworkAudit</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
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
<td>Contributor ID. Defaults to <code>network-audit</code>.</td>
</tr>
<tr>
<td><code>network</code></td>
<td><code>GPUNetworkAuditNetwork</code></td>
<td>Supply <code>{nodeCount, edges: {fromNodes, toNodes, lengths}}</code> or the full <code>GPUNetworkNodingOutput</code>.</td>
</tr>
<tr>
<td><code>edgeDirections</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Bit 0 permits from-to travel and bit 1 permits to-from travel. Defaults to 3. A mask of 0 closes the road.</td>
</tr>
<tr>
<td><code>edgeGroups</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Caller-established geometry and routing-attribute equivalence key per edge. Use <code>0xffffffff</code> for unknown equivalence.</td>
</tr>
<tr>
<td><code>preservedNodes</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Nonzero for nodes that should remain, including intentional termini and boundaries where attributes change.</td>
</tr>
<tr>
<td><code>maximumIterations</code> (optional)</td>
<td><code>number</code></td>
<td>Weak-component budget, 0–256. Defaults to 32. Zero skips nontrivial component solving.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUNetworkAuditOutput</code></td>
<td>Caller-owned issue columns and scalar status views.</td>
</tr>
</tbody>
</table>
<p>The audit uses physical piece rows, while the bidirectional CSR from noding has two route
slots per piece. Join edge IDs through <code>pieces.sourceFeatureRows</code> or <code>sourceFeatureIds</code> to
recover original features. A noding handoff retains live node and piece counts, build loss
diagnostics, and any supplied completeness certificates. Each packed nonempty count or loss
view contributes its first word. Completeness certificates and audit status destinations
each occupy a single packed <code>uint32</code> row.</p>
<p>Duplicate candidates share unordered endpoints, normalized directions, and a known
equivalence key. Use an unknown key for a self-loop unless the equivalence evidence accounts
for its oriented shape. Matches with insufficient evidence remain unresolved and can coexist
with parallel or duplicate evidence from other peers. Unresolved representatives contribute
to the reported degrees.</p>
<p>Each entity gets at most one issue row. <code>ids</code> contains the row number in its source table.
The domain of <code>issueFlags</code> identifies that table. Node issues precede edge issues, with each
group ordered by ascending source row. <code>relatedRows</code> holds the lowest equivalent source edge
for a duplicate, the lowest node in an island component when certified (or the node itself
when it has no open arcs), or <code>GPU_NETWORK_AUDIT_NONE</code> (<code>0xffffffff</code>). <code>degrees</code> is packed
<code>uint32x3</code> with physical, incoming, and outgoing degree for node rows and zero for edge rows.</p>
<table>
<thead>
<tr>
<th><code>GPU_NETWORK_AUDIT_ISSUE</code> bit</th>
<th>Domain</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>zeroLengthEdge</code></td>
<td>Edge</td>
<td>The supplied geometric length is exactly zero. Inspect the source geometry. This can accompany <code>invalidEdge</code>.</td>
</tr>
<tr>
<td><code>duplicateEdge</code></td>
<td>Edge</td>
<td>Review the redundant row against its lowest equivalent source edge.</td>
</tr>
<tr>
<td><code>parallelEdge</code></td>
<td>Edge</td>
<td>Matching endpoints with distinct comparable directions or distinct known equivalence keys. Informational.</td>
</tr>
<tr>
<td><code>invalidEdge</code></td>
<td>Edge</td>
<td>An endpoint is out of range, the direction mask is invalid, or the length is negative or nonfinite.</td>
</tr>
<tr>
<td><code>unresolvedEdgeMatch</code></td>
<td>Edge</td>
<td>Endpoint matches lack equivalence or self-loop orientation evidence. Review geometry and routing attributes.</td>
</tr>
<tr>
<td><code>dangle</code></td>
<td>Node</td>
<td>Exactly one physical link. Review the termination in context.</td>
</tr>
<tr>
<td><code>pseudoNode</code></td>
<td>Node</td>
<td>Two distinct neighbors and compatible through directions. Review carried attributes and restrictions before contraction.</td>
</tr>
<tr>
<td><code>oneWayDeadEnd</code></td>
<td>Node</td>
<td>Open arrivals from other nodes with no open departure to another node.</td>
</tr>
<tr>
<td><code>oneWaySource</code></td>
<td>Node</td>
<td>Open departures to other nodes with no open arrival from another node.</td>
</tr>
<tr>
<td><code>island</code></td>
<td>Node</td>
<td>Outside the largest weak routing component or without open incident arcs.</td>
</tr>
<tr>
<td><code>legalTerminus</code></td>
<td>Node</td>
<td>A caller-preserved degree-one node. Informational and suppresses dangle and one-way endpoint hints.</td>
</tr>
</tbody>
</table>
<p>Physical degree uses valid edges, including closed roads, with one representative per
confirmed duplicate group. A loop contributes two physical incidences and its permitted arcs
contribute to directed degree. Arrivals and departures from other nodes exclude loops.
Weak connectivity uses open representatives, including otherwise valid zero-length links,
and ignores direction. Ties for the largest component go to the smallest component root.
When the budget prevents convergence, the audit still includes local diagnostics and islands
independently established by the absence of open incident arcs.</p>
<p>Read only the first <code>status.count</code> rows. <code>status.requiredCount</code> counts classified rows before
truncation and <code>status.overflow</code> signals a truncated prefix. <code>status.converged</code>,
<code>status.iterationCount</code>, and <code>status.iterationLimitReached</code> describe the weak-component stage.
<code>status.invalidCount</code> counts invalid live edges and optional <code>status.unresolvedCount</code> counts
unresolved representative edges before output truncation. <code>status.inputIncomplete</code> signals
inherited loss, a supplied certificate other than one, or the absence of both an outer
certificate and sufficient outer loss diagnostics. Treat the report as exhaustive only when
<code>status.complete</code> is one. Inherited loss, invalid records, budget exhaustion, unresolved
matches, and output overflow all clear that certificate.</p>
<p>Capacities are at most 1,048,576 node slots, 1,048,576 physical edge slots, and 2,097,152 output
rows. Positive edge capacity requires at least one node slot. Device storage-binding limits
also apply. Capacities, the selected views, and the iteration budget are fixed at construction.
View contents may change between frames. Provide geometric lengths measured in the caller's
coordinate system. The audit consumes no positions and applies no geometric tolerances or
coordinate transformations. Source geometry, provenance, and route views in a full noding
handoff must use storage separate from the output.</p>
<h4 id="how-it-computes-20">How it computes</h4>
<p>Stable edge grouping, reductions, and issue compaction use <code>GPUSort</code>, <code>GPUReduction</code>, and
<code>GPUScan</code>. The weak-component stage uses the shared gated forest helper with
<code>addGPUGraphAlgorithmsConnectedComponents</code>. For the diagnostic concepts, see
<a href="https://grass.osgeo.org/grass85/manuals/v.clean.html">GRASS <code>v.clean</code></a> and
<a href="https://grass.osgeo.org/grass85/manuals/v.net.components.html">GRASS <code>v.net.components</code></a>.</p>
<p>{/* lens:GPUNetworkAudit */}</p>
<h3 id="gpunetworklinegraph"><code>GPUNetworkLineGraph</code></h3>
<p>Convert directed road edges into line-graph nodes and legal turns into arcs costed by travel and turn time.</p>
<p><a href="/luma-contributors/fn/network-line-graph">View Turn-aware line graph (result)</a></p>
<p>Maximum: <code>topology</code> has at most <code>getGPUNetworkLineGraphMaximumEdgeCount(device)</code> (16777216 on a default device) edges, or <code>getGPUNetworkLineGraphMaximumGeodesicEdgeCount(device)</code> (8388608) with a great-circle <code>spatialContext</code>, because the edge direction vectors take 8 or 16 bytes per edge.</p>
<p>Turn-restricted routing as a line graph in CSR form: one node per directed edge of the road network and
one arc per allowed turn. The arc cost is <code>weights[next]</code> plus a turn cost from the turn angle: a base
<code>turnCostPerRadian</code>, extra left and right costs, a U-turn cost or ban, and optional <code>bannedTurns</code> pairs. Props:
<code>topology</code> (with <code>nodePositions</code>), per-frame <code>parameters</code>
(<code>getGPUNetworkLineGraphParameterValues</code>), and <code>output</code>: a line-graph <code>topology</code> (<code>offsets</code>,
<code>neighbors</code>, <code>weights</code>, sized to the compile-time arc capacity, rows past the arc total hold
<code>0xffffffff</code> and -1), <code>arcCount</code> and the required <code>status.overflow</code>. Edge rows past <code>offsets[nodeCount]</code> get no arcs. <code>output.topology</code> is the <code>topology</code> of
<code>GPUNetworkReachability</code> and <code>GPUNetworkCostMatrix</code> unchanged; to route from an origin, start at the
out-edges of the origin node at their own weight. With a great-circle <code>spatialContext</code> positions are degrees and the turn
angle is measured between the great-circle arrival bearing of the incoming edge and the departure
bearing of the outgoing edge at the turn node, so turns are not skewed by the east-west stretch of
degrees. The active <code>bannedTurns</code> pairs are sorted by <code>fromEdge</code> on the GPU every frame and each turn
binary-searches them, so city-scale restriction sets cost <code>O(log bans)</code> per arc. The turn angle special-cases a
zero dot product because Metal returns the wrong sign for <code>atan2(y, -0.0)</code>. Start helpers and node
costs are not provided.</p>
<p>Pack the turn cost and angle thresholds with
<code>getGPUNetworkLineGraphParameterValues({turnCostPerRadian: 2, straightAngleRadians: 0.5, uTurnAngleRadians: 2.9})</code>.</p>
<p>The line-graph packer requires costs and angles finite after float32 conversion; ordinary costs
(<code>turnCostPerRadian</code>, <code>leftTurnCost</code>, <code>rightTurnCost</code>) and angle thresholds are nonnegative. Angles are
radians; costs use the same unit as <code>topology.weights</code> (<code>turnCostPerRadian</code> is cost per radian).
<code>bannedTurnCount</code> must be a uint32 integer exactly representable in float32, also no greater than
half the <code>bannedTurns</code> view length. Finite negative <code>uTurnCost</code> bans U-turns; accepted negative
float32 subnormal bans encode as the normal <code>-1</code> sentinel to survive devices that flush subnormals.
A negative value that rounds to zero is rejected.</p>
<p>Optional <code>output.turnPenalties</code> has one float32 row per arc-capacity slot, aligned with
<code>output.topology.neighbors</code>; padding is -1. It publishes the turn cost before adding the following
edge's base cost, preserving small penalties alongside large costs. Pass its read-back column to
<code>prepareGPUNetworkPointRoutingTurns</code> for fractional-edge routing. All requested penalty rows are
rewritten on each encoding, and the extra output requires its own disjoint buffer.</p>
<h4 id="how-it-computes-21">How it computes</h4>
<p>{/* lens:GPUNetworkLineGraph */}</p>
<p><a href="/luma-contributors/fn/network-line-graph">View Turn-aware line graph (datum)</a></p>
<p><a href="/luma-contributors/fn/network-line-graph">View Turn-aware line graph (formula)</a></p>
<p><a href="/luma-contributors/fn/network-line-graph">View Turn-aware line graph (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-line-graph">View Turn-aware line graph (graph)</a></p>
<p>{/* parameters: GPUNetworkLineGraph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworklinegraph-parameters"><code>GPUNetworkLineGraph</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkLineGraph</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkLineGraphParameterValues(settings?)</code>, writes <code>GPU_NETWORK_LINE_GRAPH_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkLineGraphParameterValues</code>:</p>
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
<td><code>turnCostPerRadian</code> (optional)</td>
<td><code>number</code></td>
<td>Cost per radian of absolute turn angle, so a right angle costs <code>turnCostPerRadian * pi / 2</code>. Defaults to 0.</td>
</tr>
<tr>
<td><code>leftTurnCost</code> (optional)</td>
<td><code>number</code></td>
<td>Extra cost of a left turn (counter-clockwise, <code>angle > straightAngleRadians</code>). Defaults to 0.</td>
</tr>
<tr>
<td><code>rightTurnCost</code> (optional)</td>
<td><code>number</code></td>
<td>Extra cost of a right turn (clockwise, <code>angle &#x3C; -straightAngleRadians</code>). Defaults to 0.</td>
</tr>
<tr>
<td><code>uTurnCost</code> (optional)</td>
<td><code>number</code></td>
<td>Cost of a U-turn (absolute angle at or above <code>uTurnAngleRadians</code>), replacing the angle cost. A negative value bans U-turns. Defaults to -1 (banned).</td>
</tr>
<tr>
<td><code>straightAngleRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute angle in radians below which a turn counts as straight for left and right extras. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>uTurnAngleRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute angle in radians at or above which a turn is a U-turn. Defaults to 2.9 (about 166 degrees).</td>
</tr>
<tr>
<td><code>bannedTurnCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of active banned turns, exactly representable in float32 and below 2^32; at most half the length of <code>bannedTurns</code>. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworktimerouting"><code>GPUNetworkTimeRouting</code></h3>
<p>Compute earliest arrivals over directed transitions between expanded routing states. The
GPU route accepts 1–256 states, 0–4,096 transitions and 0–65,536 transition sweeps per solve.
The default sweep budget equals the state count. Use affine durations or 2–256 piecewise arrival
samples per transition for FIFO costs. Use <code>schedule</code> for departure windows or transit timetables.
Departure times, costs and arrivals use a consistent caller-chosen time unit.</p>
<p>For forbidden edge sequences, call <code>prepareGPUNetworkRestrictionStates({nodeCount, edges, restrictions})</code>
with directed <code>[source, target]</code> tuples and restrictions expressed as sequences of original edge
indices. Use <code>formats.stateVertices</code> (<code>uint32</code>) with <code>stateCount</code> rows and <code>formats.transitions</code>
(<code>uint32x2</code>) with <code>transitionCount</code> rows to upload the packed state and transition arrays as graph
views. Gather transition costs using <code>originalEdges</code> and choose the source state using
<code>initialStates[sourceVertex]</code>. See the <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#restriction-state-preparation">restriction-state column layouts</a>.</p>
<p>For decoded Overture road geometry and static turn rules, see
<a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract">Overture transportation extracts</a>.</p>
<h4 id="routes-with-departure-windows-or-timetables">Routes with departure windows or timetables</h4>
<p>Set <code>schedule</code> on <code>GPUNetworkTimeRouting</code>, <code>GPUNetworkTimeRoutingOperation</code>,
<code>CPUNetworkTimeRoutingOperation</code> or <code>computeNetworkTimeRoutingOnCPU</code>. Supply a
<code>schedule.temporalContext</code> with <code>encoding: 'float32-relative'</code>, a bigint <code>epoch</code>, a caller-chosen
<code>unit</code> and <code>axis: {kind: 'irregular'}</code>. Use the same clock for the query departure, both columns
of <code>costs</code> and the reported arrivals. Choose a local origin to keep adjacent event times
distinguishable in float32. Set <code>schedule.maximumIterations</code> to override the sweep budget.
Omit the FIFO options <code>costModel</code>, <code>samplesPerTransition</code>, <code>waitingPolicy</code> and <code>maximumRelaxations</code>
when supplying <code>schedule</code>.</p>
<table>
<thead>
<tr>
<th><code>schedule.kind</code></th>
<th>Packed <code>float32x2</code> costs in transition order</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'time-windows'</code></td>
<td>Two rows per transition, <code>[opening, arrivalIfOpening]</code> and <code>[closing, arrivalIfClosing]</code>. Boarding includes both endpoints. Arrival varies linearly within the window and can decrease with departure time. The solver compares the earliest boardable time with the closing time. A zero-width window is an exact departure and both arrivals must agree.</td>
</tr>
<tr>
<td><code>'transit-timetable'</code></td>
<td>One <code>[departure, arrival]</code> row per directed leg. Each row is an independent boarding option, in any order. A later service can arrive earlier. A rider can board if they reach its source state by departure, including a same-time transfer.</td>
</tr>
</tbody>
</table>
<p>Use parallel transitions for disjoint windows or multiple services. Zero-width windows let
discrete legs share a graph with continuous walking or road windows. Add caller-prepared states
and transitions to model transfer constraints. Times must be finite and nonnegative. Each
arrival must be at or after its departure, and each closing time must be at or after opening.</p>
<p>The solver permits waiting at every state and evaluates wait and travel arcs on demand.
An earlier arrival can wait for every departure available to a later arrival, so the solver
keeps one label per state. Equal-duration window endpoints at the backend's working precision
use boarding time plus duration directly. The GPU uses one cooperative 64-lane workgroup and
eight storage bindings for the solve. Transition scan order selects predecessors on strict
arrival improvements. Equal arrivals at the requested physical destination select the lowest
state index.</p>
<p><code>output.arrivals</code> uses the original schedule clock. Optional <code>output.elapsedTimes</code> reports
duration from the query departure. Both use <code>+Infinity</code> for unreached states. Boarding compares
stored absolute labels with departures, using float32 on GPU and float64 on CPU. Interpolation
can round a mathematically late arrival to the departure time and admit that transfer on either
backend. Convergence certifies results at the backend's working precision. CPU output time
columns are published as float32.</p>
<p>Check the first two <code>summary</code> words, valid and converged, before treating an infinite arrival
as conclusive. The remaining words hold the best destination state and arrival bits. Invalid
schedule rows invalidate the query even when their departures were missed. Invalid input writes
missing outputs, <code>invalidCount = 1</code> and zero stopping flags. A valid budget exit publishes the
incumbents and sets <code>iterationLimitReached = 1</code>. The optional <code>iterationCount</code> includes the
final unchanged sweep. Buffer contents can change on each submission. Schedule settings,
view shapes and optional destinations are fixed at construction.</p>
<p>Supply prepared service legs and any walking or transfer rules. Pass the same schedule clock
and cost rows to <a href="/luma-contributors/docs/api/gpu-network/network-time-geography#prepared-schedules"><code>GPUNetworkTravelTimePercentiles</code></a>
to rank travel times over a regular window of departures.</p>
<p>For directed walking connections to scheduled rides, see
<a href="#walk-access-and-egress-for-timetable-routes">walk access and egress for timetable routes</a>.</p>
<h4 id="prepare-a-transit-timetable">Prepare a transit timetable</h4>
<p>Import <code>prepareGPUNetworkTransitFeed</code> and the <code>NetworkTransitFeedProps</code> and
<code>NetworkTransitFeedResult</code> types from <code>@luma-contributors/analysis/gpu-network</code>. Pass parsed
GTFS-style <code>stopIds</code>, <code>trips</code> and <code>stopTimes</code>, with optional <code>serviceCalendars</code>,
<code>calendarExceptions</code> and <code>frequencies</code>. Select at least one service date in <code>serviceDays</code>.
Include an earlier service date if its after-midnight trips should appear. For each unique
<code>YYYYMMDD</code> date, provide <code>epoch</code> as signed 64-bit bigint UTC seconds at local noon minus 12
elapsed hours, using the agency time zone and its daylight-saving rules. Epochs must increase
in service date order. Weekly calendars use inclusive date ranges. A dated exception overrides
the weekly flag and can define service on its own. Each trip must name a service defined in
the calendar or exceptions.</p>
<p>Use whole seconds or time strings such as <code>25:05:10</code> for stop times. Each trip needs at least
two events with distinct <code>stopSequence</code> values and nondecreasing times in sequence order.
The helper emits one transition from each permitted boarding to every later permitted
alighting on the same trip instance. It uses departure time to board and arrival time to
alight. <code>pickupType</code> and <code>dropOffType</code> accept <code>0</code> (ordinary service, the default) and <code>1</code>
(prohibited). A rider can stay aboard through restricted stops.</p>
<p>Frequency windows require <code>exactTimes: 1</code> and a positive whole-second <code>headwaySeconds</code>.
Windows for a trip cannot overlap. Departures start at <code>startTime</code> and repeat strictly before
<code>endTime</code>, including when the end falls on the headway grid. Other stop events retain their
offsets from the template trip's first departure. Frequency windows replace the template's
standalone departure.</p>
<p>The result contains fresh <code>stateVertices</code> (<code>uint32</code>), <code>transitions</code> (<code>uint32x2</code>) and <code>costs</code>
(<code>float32x2</code>) arrays. Use <code>formats</code>, <code>stateCount</code> and <code>transitionCount</code> to upload the arrays,
and pass the returned <code>schedule</code> to the router. Each index in the lexicographically sorted
<code>stopIds</code> gives both a state and its physical vertex. The returned <code>schedule.temporalContext</code>
uses irregular <code>float32-relative</code> seconds with the earliest supplied service-day origin as its
epoch. Express query departures on that same clock. The helper accepts 1–256 stops and at most
4,096 transitions across all selected dates. The origin span and timetable labels are bounded
by <code>2^24</code> seconds, so every whole second in <code>[0, 2^24]</code> is representable. Invalid inputs or
capacity violations throw. A selection with no active trips still returns the declared stop
states and zero transitions.</p>
<p>The helper retains parallel rides and sorts rows by source state, destination state, departure
and arrival. An explicit timetable with the same ordered rows uses the same predecessor
indices. One state per stop allows zero-time same-stop transfers. Supply a separate routing
graph for walking connections, minimum transfer times or prohibited transfers. Feed acquisition,
CSV parsing, missing-time interpolation, request-based service, inexact headways and larger
routing graphs are outside this helper's scope.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/transit-feed.node.spec.ts">Node spec</a>
and <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/transit-feed.spec.ts">WebGPU spec</a>
compare the packed input and routing outputs with a hand-expanded timetable and synthetic
cases for exceptions, overnight trips, overtaking and exact boarding boundaries.</p>
<h4 id="prepare-a-timetable-from-local-gtfs-text">Prepare a timetable from local GTFS text</h4>
<p>Import <code>prepareGPUNetworkTransitFeedFromText</code> and the <code>NetworkTransitFeedTextProps</code> type from
<code>@luma-contributors/analysis/gpu-network</code>. Await <code>prepareGPUNetworkTransitFeedFromText({serviceDays, tables})</code>
with table filenames as keys and decoded CSV text as values.</p>
<table>
<thead>
<tr>
<th>File</th>
<th>Columns used</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>stops.txt</code></td>
<td><code>stop_id</code></td>
</tr>
<tr>
<td><code>trips.txt</code></td>
<td><code>trip_id</code>, <code>service_id</code></td>
</tr>
<tr>
<td><code>stop_times.txt</code></td>
<td><code>trip_id</code>, <code>stop_id</code>, <code>stop_sequence</code>, <code>arrival_time</code>, <code>departure_time</code>, optional <code>pickup_type</code> and <code>drop_off_type</code></td>
</tr>
<tr>
<td><code>calendar.txt</code> (optional)</td>
<td><code>service_id</code>, <code>start_date</code>, <code>end_date</code>, <code>monday</code> through <code>sunday</code></td>
</tr>
<tr>
<td><code>calendar_dates.txt</code> (optional)</td>
<td><code>service_id</code>, <code>date</code>, <code>exception_type</code></td>
</tr>
<tr>
<td><code>frequencies.txt</code> (optional)</td>
<td><code>trip_id</code>, <code>start_time</code>, <code>end_time</code>, <code>headway_secs</code>, <code>exact_times</code> set to <code>1</code> on every row</td>
</tr>
</tbody>
</table>
<p>Headers are case-sensitive and can appear in any column order. Extra columns are ignored.
The loaders.gl reader handles comma-delimited records with quoted fields and supports LF and
CRLF record endings within the same table. IDs retain their text, including leading zeros.
An empty stop ID is invalid, including a quoted empty ID. A terminal line ending closes the
preceding record. Supply well-formed CSV because the synchronous reader exposes only some
syntax diagnostics.</p>
<p>Supply both arrival and departure times at every stop. Overnight labels such as <code>25:05:10</code>
stay on the service-day clock. Each trip needs at least two stop events and a service defined
by the weekly calendar or dated exceptions. Header-only optional tables supply zero rows.
Pickup and drop-off codes accept <code>0</code> or <code>1</code>, with blank or omitted fields defaulting to <code>0</code>.
Frequency headways must be positive whole seconds. The frequency end is exclusive, including
when the end falls on the headway grid.</p>
<p>Supply <code>serviceDays</code> with the signed 64-bit bigint UTC-second origins required by the structured
helper. The adapter uses the same packer and returns the same <code>NetworkTransitFeedResult</code> for
equivalent rows, including the stop order, packed transition and cost rows, and schedule clock.
The packer allows 1–256 stops, at most 4,096 transitions and whole-second labels through
<code>2^24</code>. The caller handles feed acquisition and timezone resolution. Missing-time interpolation,
request-based service, inexact headways and larger routing graphs are outside the adapter's scope.</p>
<h4 id="walk-access-and-egress-for-timetable-routes">Walk access and egress for timetable routes</h4>
<p>Import <code>prepareGPUNetworkMultimodalTransfer</code>, <code>uploadGPUNetworkMultimodalTransfer</code> and
<code>readGPUNetworkMultimodalJourney</code> from <code>@luma-contributors/analysis/gpu-network</code>. Pass the
result of <code>prepareGPUNetworkTransitFeed</code> as <code>timetable</code> to the preparer. Supply <code>access</code>
links from the walking origin to boarding stops and <code>egress</code> links from alighting stops to
the walking destination. Optional <code>transfers</code> link <code>fromStopId</code> on the alighting side to
<code>toStopId</code> on the boarding side. All links are directed. Each link supplies <code>walkSeconds</code>
and can add <code>modeChangeSeconds</code>, which defaults to zero. A same-stop change of vehicle
requires an explicit link even when it takes zero seconds. A through ride retains one leg
across intermediate stops. Set <code>directWalkSeconds</code> to include a walk-only alternative,
which wins equal destination arrivals. Other ties keep the first improving predecessor.</p>
<p>The helper accepts one origin, one destination and 1–127 stops, with separate boarding and
alighting states for each stop. Include at most 4,096 transitions across rides and walking
links. Times and durations are whole seconds in <code>[0, 2^24]</code> on the timetable's irregular
relative clock. The sum of walking and mode-change seconds on each link must fit that range.
<code>maximumIterations</code> allows 0–65,536 sweeps and defaults to <code>stateCount</code>, including the final
unchanged sweep. The caller supplies static walking costs and permitted transfers.</p>
<p>The returned <code>stateVertices</code> and <code>endpoints</code> are <code>uint32</code>, <code>transitions</code> is <code>uint32x2</code>, and
<code>costs</code> has two <code>float32x2</code> rows per transition. The returned <code>schedule</code> uses <code>'time-windows'</code>.
Transit rows use exact departure windows and walking rows have constant duration through
the last feasible departure on the clock. Keep the packed arrays and <code>transitionDetails</code>
together through routing and readback.</p>
<p>Call <code>uploadGPUNetworkMultimodalTransfer(device, prepared)</code> to bind the four caller-owned GPU
vectors by name in <code>GPUNetworkTimeRoutingOperation</code>, or import their chunks as graph views
for <code>GPUNetworkTimeRouting</code>. Empty transition and cost columns retain zero logical rows over
one eight-byte backing row each. Supply <code>prepared.schedule</code> and a one-row <code>float32</code> departure
in seconds on the same clock. Call <code>destroy()</code> on the upload after its consumers finish.
For CPU-resident data, pass the packed arrays and departure directly to
<code>computeNetworkTimeRoutingOnCPU</code>.</p>
<p>Decode <code>arrivals</code>, <code>predecessorTransitions</code> and <code>summary</code> with
<code>readGPUNetworkMultimodalJourney(prepared, readback)</code>. A settled journey returns its legs
in traversal order with departure, arrival and pre-boarding wait. Transit legs retain their
input timetable row. The decoder checks the destination summary against its arrival label
and checks each settled predecessor against transition direction, boarding deadline,
scheduled arrival or walking duration. A complete unreachable result returns <code>Infinity</code>
and no legs. A valid budget exit reports <code>iterationLimitReached = 1</code> and leaves the legs
empty. A finite arrival in that case is an incumbent. Invalid routing input reports
<code>invalidCount = 1</code>.</p>
<p>Use the same graph to <a href="/luma-contributors/docs/api/gpu-network/network-time-geography#prepared-schedules">rank travel times across a regular departure window</a>.</p>
<h3 id="gpunetworkcosttable"><code>GPUNetworkCostTable</code></h3>
<p>Search every node within a cost limit and store each reachable target and its cost in one sparse CSR table.</p>
<p><a href="/luma-contributors/fn/network-cost-table">View Network cost table (result)</a></p>
<p>Precomputes a bounded all-pairs cost table of a static directed network, in the spirit of the UBODT
of fast map matching (Yang and Gidofalvi 2018). Row <code>u</code> lists every node <code>v</code> whose shortest-path cost
from <code>u</code> is finite and at most <code>costLimit</code>, <code>u</code> itself included at cost 0, as a CSR (<code>offsets</code>,
<code>targets</code>, <code>costs</code>) with ascending <code>targets</code>, so a consumer finds a cost by binary search of the row.
When <code>status.complete</code> is nonzero, the table is exact up to its limit: a target missing from a row
is farther than <code>costLimit</code> or unreachable.</p>
<p>To build and match in one graph, supply <code>output.builtCostLimit</code> and <code>output.status.complete</code> when
constructing <code>GPUNetworkCostTable</code>. Its <code>outputTable</code> getter provides the CSR, captured cutoff and
completion word as borrowed graph views when both destinations are supplied. Add the table producer
to the graph and pass <code>routeTable: table.outputTable</code> to <code>GPUMapMatching</code>.</p>
<p>Import the descriptor type <code>GPUNetworkCostTableResult</code> from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<p>The contributor and both operation forms capture named budgets and port fields at construction.
Later changes to the caller's props do not change the validated command graph; buffer contents
remain per-frame inputs. Status words must occupy distinct storage even on class-instance bags.</p>
<ul>
<li>
<p>Props: <code>topology</code> (with <code>weights</code> as the travel cost), <code>costLimit</code> (one row, per frame), <code>laneCount</code>,
<code>maximumIterations</code>, <code>localIterations</code> (default 16) and <code>output</code>: <code>offsets</code> (<code>nodeCount + 1</code> rows),
<code>targets</code> (its length is the entry capacity), <code>costs</code> (same length) and optional
<code>status.overflow</code>, <code>status.requiredCount</code>, <code>status.converged</code> and <code>status.complete</code>.
The one-word <code>status.complete</code> is 1 only when every batch converged without capacity overflow;
it can be requested alone and is the word to forward to map matching.
Optional <code>status.iterationLimitReached</code> is <code>1 - converged</code> and can be requested alone. It reports
round-budget exhaustion independently of capacity overflow. On a budget exit, retained CSR rows
remain consistent, and <code>requiredCount</code> counts entries found so far; it is not a certificate of
the full table size. The CPU twin searches to completion when <code>maximumIterations</code> is omitted;
an explicit round budget binds the CPU search too. Local hops default to 16. On a budget exit it
publishes its incumbents and sets <code>iterationLimitReached</code> when its frontier remains nonempty.
CPU scheduling is deterministic per source; GPU lane packing and scheduling can change partial
incumbents near the budget boundary. Both forms report convergence independently of capacity.
Completeness also requires no capacity overflow: on the nine-node unit chain, capacity 3 after
convergence gives <code>converged=1, overflow=1, complete=0</code>, while capacity 81 gives
<code>converged=1, overflow=0, complete=1</code>.
All scalar ports reset
on each encoding and need separate physical buffers from inputs and other outputs.</p>
</li>
<li>
<p>Method: source nodes are searched <code>laneCount</code> at a time with one lane-expanded
<code>GPUNetworkReachability</code> per batch into one scratch block, then a per-lane count, a single-workgroup
scan of the batch's lane counts on top of a GPU running entry cursor (which writes the batch's
<code>offsets</code> rows), and a per-lane ordered fill. The batch index never reaches the shader, so every
batch shares pipelines. Converged costs are the f32 fixpoint of reachability and are identical for
every <code>laneCount</code>. Partial incumbents can vary before convergence. The CPU table rounds every
path addition to float32 by default before the inclusive cutoff test, preserving membership when a CPU
table feeds GPU matching; for example, float32 <code>0.1 + 0.4</code> is admitted at cutoff <code>0.5</code>.</p>
</li>
<li>
<p>Capacity: entries past <code>output.targets.length</code> are dropped and <code>offsets</code> are clamped, so a reader
always sees a consistent, possibly truncated CSR. <code>status.overflow</code> is 1 and <code>status.requiredCount</code>
is the exact entry count (saturating at <code>0xffffffff</code>) for the grow loop. <code>GPUMapMatching</code> uses bounded A* whenever
<code>routeTable.status.complete</code> is zero or absent. Bounded A* reports its own route-budget limits.</p>
</li>
<li>
<p>Scaling: each batch sweeps its <code>laneCount x nodeCount</code> scratch block, so work and memory traffic are
<code>O(laneCount * nodeCount)</code> words per batch and
<code>O(ceil(nodeCount / laneCount) * laneCount * nodeCount)</code> words per build including padding,
plus the searches (quadratic overall because <code>laneCount &#x3C;= nodeCount</code>).
Build once and reuse while topology and distance weights are static; the table holds only
entries within the horizon recorded by optional <code>output.builtCostLimit</code> (one float32 word).
For a replay graph, import the retained word as <code>routeTable.builtCostLimit</code> alongside the CSR
and completion word.
Rebuild after changing topology, edge lengths, or increasing the certified horizon. The CPU
result also returns <code>builtCostLimit</code>, captured for that build. In pure CPU matching,
<code>routeTable.builtCostLimit</code> takes precedence over legacy <code>routeTable.costLimit</code> when both
are supplied, including when a table result is spread into the input. If a table was built
at limit 1 and the live search request is later raised to 10, its captured coverage remains 1:
a hop allowance above 1 uses fallback A*, until a new table is built and certified. Editing
the request cannot create the entries omitted by the earlier build.
The largest scratch binding is the two frontier queues: <code>8 * laneCount * nodeCount</code> bytes.
Every topology and output view must also fit its storage binding.</p>
</li>
<li>
<p>Compile cost: every round of every batch is an unrolled command node, <code>2 + batchCount * (6 + maximumIterations)</code>
nodes, plus one per batch when <code>status.converged</code>, <code>status.iterationLimitReached</code> or <code>status.complete</code>
is requested, plus one fixed command when <code>output.builtCostLimit</code> is requested. Thus the
retained-horizon example with two nodes, two lanes, three rounds and complete tracking needs
13 commands (12 without horizon capture). The command budget is 32,768 nodes. Include this
capture command when checking the budget; reserve one additional command if an older
<code>estimatedCommandNodeCount</code> omits it. For example, 50,000 nodes with 128 lanes and 64 rounds
use 27,764 commands with completeness tracking and built-horizon capture and 51,200,000 frontier bytes, below a 128 MiB binding.
Lane count must be supplied explicitly for this example. At 100,000 nodes and 64 rounds, no lane count
fits both limits: at most 167 lanes fit the frontier, but at least 217 are needed for commands with
completeness tracking. Lowering the rounds may produce an incomplete table; check <code>status.complete</code>.</p>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkCostTable, GPUMapMatching} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Build and replay are separate graphs. Import the SAME retained table allocations once per graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tableGraph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matchingGraph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tableInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkCostTable>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// tableGraph views</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matchingInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMapMatching>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// matchingGraph views</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> retainedTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> matchingInputs.routeTable>, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'offsets'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'targets'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> builtLimit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tableGraph.device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'table-built-limit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tableComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tableGraph.device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'table-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">tableGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostTable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">tableInputs, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'street-table'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">tableInputs.output, builtCostLimit: builtLimit.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tableGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">tableInputs.output.status, complete: tableComplete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tableGraph)}}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">matchingGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMapMatching</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">matchingInputs, routeTable: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">retainedTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  builtCostLimit: builtLimit.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matchingGraph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: {complete: tableComplete.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matchingGraph)}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Submit/await tableGraph first; retain its buffers while replaying matchingGraph.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// tableInputs.topology.weights must equal the lengths matchingInputs measures, in the same units.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Rebuild for changed topology/lengths or an increased certified horizon; changing the request</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// alone cannot enlarge a retained table's guarantee. Missing entries are definitive only at complete=1.</span></span></code></pre>
<h4 id="how-it-computes-22">How it computes</h4>
<p>{/* lens:GPUNetworkCostTable */}</p>
<p><a href="/luma-contributors/fn/network-cost-table">View Network cost table (datum)</a></p>
<p><a href="/luma-contributors/fn/network-cost-table">View Network cost table (formula)</a></p>
<p><a href="/luma-contributors/fn/network-cost-table">View Network cost table (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-cost-table">View Network cost table (graph)</a></p>
<h3 id="gpumapmatching"><code>GPUMapMatching</code></h3>
<p>Rows are bounded by min(floor(bindingBytes / 12), 16,777,215). Optional
output.status.candidateOverflow mirrors intermediate-table overflow; routeOverflow counts dropped
route nodes. Fixed matched-row output <code>overflow</code> is always zero. Check intermediate loss before
treating a route as complete.</p>
<p>Match noisy GPS tracks to directed road edges with candidate edges, bounded route searches and a Viterbi decode.</p>
<p>In a great-circle context, both CPU and GPU matching project onto the same wrapped start-to-end
longitude arc and compare the projected candidate with both endpoints. A rounded distance tie
preserves an interior projection; ties between endpoint candidates select the start. The selected
fraction and snap distance therefore describe the same point, including for remote antimeridian
queries. Long edges still use the documented local projection approximation.</p>
<p><a href="/luma-contributors/fn/map-matching">View Map matching (result)</a></p>
<p>Pass optional <code>spatialContext</code> in the settings of <code>getGPUMapMatchingParameterValues</code> to warn when finite positive <code>sigma</code> or <code>searchRadius</code> is below <code>10·Q</code> (16.97 m with the default sphere); see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<p>The matching packer validates the <strong>packed float32</strong> values: all five settings must remain
finite, <code>sigma</code> and <code>beta</code> must be strictly positive after float32 packing, and <code>searchRadius</code>,
<code>routeFactor</code> and <code>routeSlack</code> must be nonnegative after packing. A finite JavaScript number
that packs to infinity, or a positive scale that underflows to zero, is rejected. The eight-word
record and its padding remain unchanged. Distances (<code>sigma</code>, <code>beta</code>, <code>searchRadius</code>, <code>routeSlack</code>)
use the context's length unit; <code>routeFactor</code> is dimensionless.</p>
<p>Maximums: <code>topology</code> has at most <code>getGPUMapMatchingMaximumEdgeCount(device)</code> (11184810 on a default device) edges and <code>entryCapacity</code> is at most <code>getGPUMapMatchingMaximumEntryCapacity(device)</code> (33554432); the default <code>entryCapacity</code> is capped there and <code>status.candidateOverflow</code> reports lost entries. The per-point scratch (candidates 12 bytes per candidate, the route table <code>candidateCount * (candidateCount + 1) * 4</code> bytes) must fit one storage binding: <code>positions</code> has at most <code>getGPUMapMatchingMaximumPointCount(device, candidateCount, hasTraversedEdges)</code> rows (466033 at 8 candidates on a default device, with <code>output.traversedEdges</code> the 20-byte hop table per point binds only at one candidate), and <code>getCommandNodes</code> throws a <code>positions rows must be at most ...</code> error past it. Lower <code>candidateCount</code> or split the tracks into several <code>GPUMapMatching</code> instances.</p>
<p>Hidden Markov model map matching of GPS tracks to a directed network (Newson and Krumm 2009). Per point,
up to <code>candidateCount</code> (at most 8, default 8: a directed edge row is one candidate, so the default keeps the
4 nearest two-way roads) distinct directed edges within <code>searchRadius</code> come from an edge grid
rebuilt every encoding (<code>cellSize</code> and <code>bounds</code> are compile-time). The emission is Gaussian on the
perpendicular distance (<code>sigma</code>) and the transition exponential on <code>|straight - route|</code> (<code>beta</code>). The route
is the rest of the current edge, a bounded A* search (it stops at <code>routeFactor * straight + routeSlack</code>,
exits early once every target is settled, and uses a <code>routeNodeBudget</code> node table) and the start of the
next edge; a route longer than <code>routeFactor * straight + routeSlack</code>, partial end edges included, is
infeasible. Viterbi runs one thread per track.</p>
<ul>
<li>Props: <code>positions</code>, <code>trackOffsets</code>, the network <code>topology</code> (<code>offsets</code>, <code>neighbors</code>, <code>nodePositions</code>;
weights unused), <code>parameters</code> (<code>getGPUMapMatchingParameterValues</code>: <code>sigma</code>, <code>beta</code>, <code>searchRadius</code>, <code>routeFactor</code>, <code>routeSlack</code>, per
frame), <code>candidateCount</code>, <code>cellSize</code>, <code>bounds</code>, <code>entryCapacity</code>, <code>routeNodeBudget</code>,
<code>minimumFixSpacingSigmas</code>, <code>traversedEdgeCapacity</code> and <code>spatialContext</code>.
The contributor, both operation forms and the track-quality recipe capture named model fields,
bounds and port/status maps once, including inherited getters. Later props mutation does not
alter compiled budgets; input buffer contents remain per-frame values.</li>
<li>Local geographic snaps retain an interior projection when its haversine term ties the endpoint terms
in float32. Local candidates are compared before converting those terms to distances, so inverse
trigonometric rounding does not move a midpoint snap onto an endpoint. Distant queries retain
central-angle comparisons to preserve resolution near antipodes.</li>
<li>Fix spacing (<code>minimumFixSpacingSigmas</code>, compile-time, off by default): Newson and Krumm drop a fix
within 2 <code>sigma</code> of the previous retained fix, so stationary or backward jitter does not look like a
move. Pass 2 to do the same, measured with the frame's <code>sigma</code> and the context's distance. Without it
a fix that jitters backward along a one-way edge has no feasible transition (the route would have to
leave the edge and return within <code>routeFactor * straight + routeSlack</code>) and breaks the track. The
first fix of a track is always kept and each later fix is measured from the last retained one. A
dropped fix is never a candidate source or target and is unmatched in every output
(<code>matchedEdges</code> is <code>GPU_MAP_MATCHING_NONE</code>, <code>breaks</code> is 0, it is not in <code>matchedCount</code>). Dropped fixes
are not matched to the edge of their neighbors, so resample or interpolate them yourself if you need a
value per fix.</li>
<li>Score renormalization: the forward pass subtracts the best score of each step from every score of that
step. This moves all candidates of a step equally, so the chosen path is unchanged, and it keeps the
<code>float32</code> scores small over a track of any length (unnormalized, a 100000-fix track reaches 1e5 to 1e6,
where one <code>float32</code> step is 0.008 to 0.06 and close candidates tie). <code>trackLogLikelihoods</code> adds the
subtracted amounts back, as a whole part and a fraction, so it stays accurate to one <code>float32</code> rounding of
its own magnitude; there is no option to set.</li>
<li>Geodesic: with <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> positions
and nodes are degrees and every distance (emission, straight line, edge and route lengths, and the
distance parameters) is in the context's length unit (meters or kilometers); the A* heuristic stays consistent. <code>cellSize</code> and <code>bounds</code> stay in
degrees, the candidate window widens in longitude by <code>1 / cos</code> of its highest latitude, and longitudes
are unwrapped around the grid center, so give bounds across the antimeridian (for example 179.9 to
180.1) for a network that crosses it.</li>
<li>Outputs (<code>output</code>): <code>matchedEdges</code> (a directed CSR edge slot per point; <code>GPU_MAP_MATCHING_NONE</code> when unmatched),
<code>matchedFractions</code> (unitless 0–1), <code>matchedOffsets</code> (physical distance from the start of each
matched directed edge, in the context's length unit: planar coordinate units, or meters/kilometers
for great-circle contexts; these are not compact row boundaries), <code>snapDistances</code>, <code>snappedPositions</code>, <code>breaks</code>,
<code>trackLogLikelihoods</code>, <code>matchedCount</code>, <code>breakCount</code>, <code>traversedEdges</code>, <code>status.candidateOverflow</code>, <code>status.overflow</code> and <code>status.routeOverflow</code>. A break restarts
the model where no transition is feasible or a point has no candidate (<code>breaks</code> value 1). A break
where a route search into the point dropped nodes is a budget break (value 2): the route may exist
but did not fit the table. <code>status.candidateOverflow</code> is 1 when the edge grid, route search or traversal recovery lost candidates; fixed matched rows fit, so <code>status.overflow</code> is zero, and
<code>status.routeOverflow</code> counts the dropped route nodes (saturating at <code>0xffffffff</code>).</li>
<li>Traversed route (<code>output.traversedEdges</code>, needs <code>traversedEdgeCapacity</code>): <code>matchedEdges</code> is the edge each
fix snaps to; the route is the edges passed between fixes, including edges that no fix lands on. The
caller owns <code>{edges, counts, status?: {overflow?, candidateOverflow?}}</code>: <code>edges</code> has <code>trackCount * traversedEdgeCapacity</code> rows and track
<code>t</code> writes its list, in travel order, from row <code>t * traversedEdgeCapacity</code>; <code>counts[t]</code> is the number of
entries the track needs, so a value above <code>traversedEdgeCapacity</code> tells how much capacity to allocate and
rows past the capacity are not stored; traversal <code>status.overflow</code> is 1 only when a track's list
exceeds capacity. Traversal <code>status.candidateOverflow</code> inherits grid/scoring loss and is also 1
when recovery drops nodes or cannot reconstruct a hop; an unrecovered hop writes a
<code>GPU_MAP_MATCHING_NONE</code> separator before its end
edge. The list holds the first matched edge, then for each recovered hop the shortest-route edges followed by the
next fix's edge, and nothing for a fix that stays on its edge ahead of the previous fix. One
<code>GPU_MAP_MATCHING_NONE</code> entry separates sub-tracks after a break or an unmatched fix, so counting
traversals skips it and invents no adjacency across the break. Each hop repeats the bounded search of the
route kernel for the chosen candidates only, one thread per track in sequence, so it costs about one more
route pass over the matched hops; it needs 20 bytes per point of scratch.
<a href="/luma-contributors/docs/api/gpu-network/map-matched-edge-volumes"><code>GPUMapMatchedEdgeVolumes</code></a> counts edge volumes over
these lists. Forward both traversal status words; its required <code>output.status.candidateOverflow</code>
marks retained volumes/movements as incomplete, and a requested nested transition candidate flag
includes that loss. Missing matching completeness is refused; only fixed external sequences may
assert <code>completeness: 'known-complete'</code>. With grid/scoring loss the counts are conditional on the
retained match, not lower bounds on an exact match's per-edge counts. Without <code>traversedEdges</code>
nothing changes.</li>
<li><code>routeTable</code> (optional): a <code>GPUNetworkCostTable</code> of the same network, built with <code>weights</code> equal to the
edge lengths this contributor measures from the node positions (in the context's length unit), passed as <code>{offsets, targets, costs, builtCostLimit, status?: {complete}}</code>. A route search whose
allowance (<code>routeFactor * straight + routeSlack</code> minus the tail of the source edge) is within the table's
<code>builtCostLimit</code> reads its network costs by binary search of the source node's row, with no search and no node
budget, so it is exact and never counted in <code>status.routeOverflow</code>. Searches above the limit, or all of
them while the table's <code>complete</code> flag is zero or omitted, run the bounded A* search as before, so there is no cliff and
no extra flag. Matched edges equal the A*-only results where A* is exact; route lengths differ only by f32
rounding of the summed costs (about <code>2^-24</code> relative per hop). The table is built once and reused, which
pays off for large track batches. Without <code>routeTable</code> nothing changes.
In the build graph use <code>table.outputTable</code>. In a replay graph, import the retained horizon
allocation as <code>routeTable.builtCostLimit</code> alongside the CSR views and <code>complete</code>. For the
standalone CPU matcher, a supplied <code>routeTable.builtCostLimit</code> takes precedence over
<code>routeTable.costLimit</code>.</li>
<li>Route budget: a full node table keeps the open nodes with the best A* keys and drops the rest. A
search needs about as many nodes as the street blocks between two samples. On a 100 m street grid the
default 64 covers samples up to about 800 m apart and 128 up to about 1.1 km. At 1 km and 64 it still
misses routes (80 of 227 in a mimic, 171 under the old drop-in-discovery-order policy, which reported
nothing). Each miss is reported, so sample more densely or raise <code>routeNodeBudget</code> when <code>status.candidateOverflow</code> is
set. CSR rows past <code>offsets[nodeCount]</code> are not part of the network.</li>
<li>CPU twin: an explicitly supplied <code>routeNodeBudget</code> binds fallback and traversal-recovery searches,
including dropped-node counts, budget breaks and traversal separators. Certified-table lookups
binary-search only the source CSR row, independent of spare capacity. Without a budget CPU searches
remain uncapped. A complete cost table within the hop allowance bypasses fallback search in
both backends; traversal reconstruction still needs its own bounded search. CPU arithmetic is
float64 outside the precomputed table, so boundary and tie differences remain documented.</li>
<li>The route passes run per <code>(point, previous candidate)</code> work item, so Viterbi is a cheap recursion: on a
New York scene the matching graph went from 923 to 30 ms at a budget of 64 (20 ms at 40), with identical
results.</li>
<li>Limits: distances are planar unless a great-circle <code>spatialContext</code> is given, and edges are straight
segments in the coordinates, so on longitude/latitude they should be road-length. The bounded search is
an approximation that can overestimate or miss routes when samples are far apart for the budget
(always reported, see above), and the route table is <code>pointCount * k * (k + 1)</code> floats (checked against the storage binding limit, see Maximums). A two-way road needs both directions, and each takes a candidate slot.
Exact routes and time-aware transitions are not provided.</li>
</ul>
<h4 id="how-it-computes-23">How it computes</h4>
<p>{/* lens:GPUMapMatching */}</p>
<p><a href="/luma-contributors/fn/map-matching">View Map matching (datum)</a></p>
<p><a href="/luma-contributors/fn/map-matching">View Map matching (kernel)</a></p>
<p><a href="/luma-contributors/fn/map-matching">View Map matching (graph)</a></p>
<p>{/* parameters: GPUMapMatching generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumapmatching-parameters"><code>GPUMapMatching</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUMapMatching</code>.</p>
<ul>
<li>Packer: <code>getGPUMapMatchingParameterValues(settings)</code>, writes <code>GPU_MAP_MATCHING_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMapMatchingParameterValues</code>:</p>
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
<td><code>sigma</code></td>
<td><code>number</code></td>
<td>GPS noise standard deviation in the context's length unit. Must be positive.</td>
</tr>
<tr>
<td><code>beta</code></td>
<td><code>number</code></td>
<td>Scale in the context's length unit of <code>exp(-|straight - route| / beta)</code>. Must be positive.</td>
</tr>
<tr>
<td><code>searchRadius</code></td>
<td><code>number</code></td>
<td>Candidate search radius in the context's length unit. Edges farther away are not candidates. Values above <code>2 * cellSize</code> are clamped to <code>2 * cellSize</code> (on longitude/latitude, to the context's length unit equivalent of <code>2 * cellSize</code> degrees of latitude).</td>
</tr>
<tr>
<td><code>routeFactor</code> (optional)</td>
<td><code>number</code></td>
<td>A route, including the partial edges at both ends, may be at most <code>routeFactor * straightDistance + routeSlack</code> long; longer routes are infeasible. Defaults to 3.</td>
</tr>
<tr>
<td><code>routeSlack</code> (optional)</td>
<td><code>number</code></td>
<td>Additive route allowance in the context's length unit, see <code>routeFactor</code>. Defaults to 50 (50 m in meters; pass for example 0.05 with a kilometer context).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpunetworkkfunction"><code>GPUNetworkKFunction</code></h3>
<p>At most 92,682 events (<code>GPU_NETWORK_K_FUNCTION_MAXIMUM_EVENT_COUNT</code>), so that the uint32 unordered-pair counts cannot wrap.</p>
<p>Optional output.status.converged is one only when every shortest-path batch reaches a fixpoint;
iterationLimitReached is one if any batch exhausts its round budget. Snapping overflow remains a
separate status.</p>
<p>Count crash pairs by network distance band and return the network K value at each distance threshold.</p>
<p><a href="/luma-contributors/fn/network-k-function">View Network K function (result)</a></p>
<p>For <code>maximumSnapDistance</code> and <code>maximumDistance</code>, no warning is possible because the distance is a GPU view; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<p>Maximum: <code>rowsPerBlock * events</code> is at most 4294967295 (one 1-D dispatch), checked under the contributor's own ID. Each row block unrolls <code>maximumIterations + 6</code> command nodes; the read-only <code>estimatedCommandNodeCount</code> (an upper bound within 192 of the true count, which covers the snapping, reduction and scan primitives) must be at most 32,768, so raise <code>rowsPerBlock</code> or lower <code>simulationCount</code> or <code>maximumIterations</code> for large pattern counts.</p>
<p>Network-constrained Ripley K function (Okabe and Yamada; spaghetti <code>GlobalAutoK</code>). Events are snapped with
<code>GPUNetworkSnapping</code>, then multi-source reachability searches limited to <code>maximumDistance</code> run in blocks of
<code>rowsPerBlock</code> rows (which bounds scratch memory). The lane-expanded CSR is built once for all rows and
shared by every block, so <code>rowsPerBlock</code> trades only the node count of the relax and initialize passes
against scratch memory. Unordered pairs below each of <code>bandCount</code>
thresholds are counted with integer atomics and <code>K = 2 * pairs * L / n^2</code> (spaghetti's normalization;
multiply by <code>n / (n - 1)</code> for the Okabe-Yamada ratio form), with <code>L</code> the per-frame <code>networkLength</code>.
Optional envelope: <code>simulationCount</code> random patterns (Philox, an edge drawn proportional to its length
in two integer levels: edge lengths are quantized to 2^24 units of the longest live edge, a GPU
maximum, and summed inside chunks of 128 slots; the chunk totals, scaled against the largest chunk
total, get a second prefix sum; a draw picks a chunk and then an edge of it. Short edges keep their
share on large networks, and a wrong <code>networkLength</code> changes K but never the draw). Only the live CSR rows <code>0..offsets[nodeCount]</code> are snapped
to or drawn; <code>networkLength</code> is half the sum of their weights. Blocks and batches run at a fixed shape on
64-element-aligned sub-views and read their first row from a per-block info word, so every block
shares one set of pipelines.</p>
<ul>
<li>Props: <code>positions</code>, the network <code>topology</code> (with <code>nodePositions</code>), <code>maximumDistance</code>,
<code>networkLength</code>, <code>maximumSnapDistance</code>, <code>parameters</code> (<code>getGPUNetworkKFunctionParameterValues</code>: seed and
active simulations), <code>bandCount</code> (at most <code>GPU_NETWORK_K_FUNCTION_MAXIMUM_BAND_COUNT</code>), <code>simulationCount</code>,
<code>rowsPerBlock</code>, <code>candidateCapacity</code>. For many events pass <code>candidateCapacity</code> (with <code>maximumSnapDistance</code>) so
snapping uses the BVH join instead of scanning every edge per event; <code>output.status.overflow</code> is then required and
is set when the snap candidates overflow (K is then inexact). <code>spatialContext</code> is passed to
<code>GPUNetworkSnapping</code>: a great-circle context snaps longitude/latitude events in the context's length unit (give
<code>weights</code>, <code>maximumDistance</code>, <code>maximumSnapDistance</code> and <code>networkLength</code> in that unit too).
<code>kValues</code> and <code>envelope</code> are also in the context's length unit.</li>
<li>Outputs (<code>output</code>): <code>kValues</code>, optional <code>pairCounts</code>, <code>envelope</code> (min, mean and max per band), <code>snappedEventCount</code>,
<code>status.overflow</code> and <code>status.converged</code>.</li>
<li>Counts and K are pinned to spaghetti 1.7.6. Parallel edges between the same two nodes count as one road,
and the envelope is the plain min, mean and max (spaghetti scales the extremes by the threshold).
192 events with 20 patterns on 97,000 edges took about 61 ms (181 ms before the shared CSR expansion
and BVH snapping), of which about 41 ms is relaxation. Cross-K between two patterns is not provided.
Open: a block of 192 rows produced no result in one explorer capture (not investigated, so keep
<code>rowsPerBlock</code> near the 128 MB lane budget of <code>recommendLaneCount</code>), and snap-candidate overflow is
reported only through <code>status.overflow</code>.</li>
</ul>
<p>Prefer the instance-bound packer when updating an existing contributor: it enforces that
instance's actual compiled <code>simulationCount</code> before writing the destination. The standalone
form takes an optional third <code>simulationCount</code> bound (and fourth diagnostic <code>id</code>); without it,
it checks only the uint32 range, not the capacity of a particular compiled instance.
<code>activeSimulations</code> must be an integer in <code>[0, 4294967295]</code> and no greater than the supplied
compiled bound. Zero disables simulations, including for a zero-simulation instance; unused
simulation counts and K values are zero. It does not disable the observed-pattern result.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUNetworkKFunctionParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNetworkKFunction} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contributor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkKFunction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// constructed with simulationCount >= 4</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> **</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 32</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> +</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, activeSimulations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> instanceValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> contributor.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings, target);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standaloneValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkKFunctionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both packets are exactly [1, 1, 4, 0]: seedLow, seedHigh, activeSimulations, padding.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> disabled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUNetworkKFunctionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> **</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 32</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> +</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, activeSimulations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [1, 1, 0, 0]</span></span></code></pre>
<p>Seeds are safe nonnegative integers below <code>2^53</code>; the low word is <code>seed % 2^32</code> and the high
word is <code>floor(seed / 2^32)</code>. Splitting before uint32 conversion preserves both words exactly.
A count above the compiled bound or uint32 range is rejected before modifying <code>target</code>.</p>
<h4 id="how-it-computes-24">How it computes</h4>
<p>{/* lens:GPUNetworkKFunction */}</p>
<p><a href="/luma-contributors/fn/network-k-function">View Network K function (datum)</a></p>
<p><a href="/luma-contributors/fn/network-k-function">View Network K function (formula)</a></p>
<p><a href="/luma-contributors/fn/network-k-function">View Network K function (kernel)</a></p>
<p><a href="/luma-contributors/fn/network-k-function">View Network K function (graph)</a></p>
<p>{/* parameters: GPUNetworkKFunction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpunetworkkfunction-parameters"><code>GPUNetworkKFunction</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkKFunction</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkKFunctionParameterValues(settings, target?, simulationCount?, id?)</code>, writes <code>GPU_NETWORK_K_FUNCTION_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li><code>target</code> (<code>Uint32Array</code>): Optional destination of at least 4 elements.</li>
<li><code>simulationCount</code> (<code>number</code>): Optional compiled maximum, checked before writing.</li>
<li><code>id</code> (<code>string</code>): Instance ID for validation diagnostics.</li>
</ul>
</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNetworkKFunctionParameterValues</code>:</p>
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
<td><code>seed</code></td>
<td><code>number</code></td>
<td>Random seed of the simulated patterns, an integer in <code>[0, 2^53)</code>.</td>
</tr>
<tr>
<td><code>activeSimulations</code></td>
<td><code>number</code></td>
<td>Number of simulated patterns evaluated, at most the compile-time <code>simulationCount</code>. The remaining patterns are skipped (their K values and counts are 0).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="rendering-network-contributor-outputs">Rendering network contributor outputs</h3>
<p>Node-aligned and edge-aligned outputs are plain <code>GraphDataView</code>s, so any renderer that binds
storage buffers can draw them without readback. Typical pairings are <code>GPUNetworkAnalyticsColumns</code>
normalized degree or component labels for color and size, <code>GPUNetworkReachability</code> <code>output.bands</code>
for isochrone color, <code>GPUNetworkNeighborhood</code> <code>output.nodeMask</code> for highlighting, and
<code>GPUNetworkPathExtraction</code> compact <code>ids</code> for path ranks. Rendering layers are not part of this
library; see the deck.gl and luma.gl documentation for GPU-buffer-backed layers.</p>
<h3 id="gpuedgebundling"><code>GPUEdgeBundling</code></h3>
<p>Bend origin-destination lines toward shared corridors by iterating a density field, keeping both endpoints fixed.</p>
<p><a href="/luma-contributors/fn/edge-bundling">View Edge bundling (result)</a></p>
<p>Kernel-density edge bundling (KDEEB) as WebGPU compute, producing renderable polylines. Each edge
starts as a straight subdivision. Every iteration does four things:</p>
<ol>
<li>Splats Epanechnikov weights of all control points into a fixed-point <code>atomic&#x3C;u32></code> density
buffer.</li>
<li>Advects interior points one kernel radius along the bilinearly sampled normalized gradient.</li>
<li>Resamples each edge to uniform arc length and applies one Laplacian smoothing pass.</li>
<li>Anneals the radius by <code>lambda</code>.</li>
</ol>
<p>Endpoints are pinned. Density is a storage buffer, so there is no float-renderable texture
requirement and no texture size cap.</p>
<p>Lengths are relative to a square work box computed on the GPU every encoding from live-edge
endpoints, so results are scale invariant. Dead edges (masked, out-of-range or non-finite) do not
bundle, and their path collapses onto the source position. Outputs (<code>output</code>):</p>
<ul>
<li><code>paths</code>: <code>edgeCount * pointsPerEdge</code> <code>float32x2</code> rows, edge-major, in caller coordinates.</li>
<li><code>lineOffsets</code> (optional): for PathLayer binary attributes.</li>
<li><code>drawRecord</code> (optional): a four-word <code>drawIndirect</code> record <code>[pointsPerEdge, edgeCount, 0, 0]</code>
for instanced line strips.</li>
</ul>
<p><code>pointsPerEdge</code> (2 to 64), <code>maximumIterations</code> (1 to 64) and <code>densityResolution</code> are
compile-time. When <code>parameters</code> is given, one gate node writes the indirect dispatches of every
iteration, so iterations beyond <code>activeIterations</code> dispatch nothing (the graph has <code>5 + 3 * maximumIterations</code>
nodes, plus one gate with <code>parameters</code> and one for <code>indices</code>). Each iteration reads its index from a
256-byte aligned iteration-info slot, so all iterations share one splat and one update pipeline. With a longitude/latitude <code>spatialContext</code>
<code>nodePositions</code> are longitude and latitude in degrees and longitude is
scaled by the cosine of the mid-latitude of the live endpoints (computed on the GPU, clamped at 0.01); the
output stays in degrees and endpoints are exact. Bundling measures nothing in physical units, so the
context's metric is not used, and data spanning the antimeridian is not supported. The per-frame
<code>parameters</code> view holds <code>[activeIterations, kernelRadius, lambda, smoothing, stepScale]</code>; pack it with <code>getGPUEdgeBundlingParameterValues</code>. The edge list is
<code>sourceNodes</code> and <code>targetNodes</code> into <code>nodePositions</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUEdgeBundling, getGPUEdgeBundlingParameterValues}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// inputs binds nodePositions, sourceNodes, targetNodes and caller-owned paths/lineOffsets/drawRecord.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUEdgeBundling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bundling'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUEdgeBundlingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({kernelRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.03</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUEdgeBundling</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, pointsPerEdge: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">15</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  densityResolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUEdgeBundlingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({activeIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, kernelRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span></code></pre>
<p>The packer's required <code>format</code> accepts exactly <code>'uint32' | 'float32'</code> and must match the
parameter buffer's format. <code>'uint32'</code> returns <code>Uint32Array</code>: word 0 is an integer iteration
count and words 1–4 hold float bit patterns. <code>'float32'</code> returns <code>Float32Array</code>, with all five
entries represented as floats. Literal arguments retain those precise return types; a
union-typed format returns <code>Uint32Array | Float32Array</code>:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUEdgeBundlingParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> packBundling</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">format</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'uint32'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUEdgeBundlingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({activeIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, kernelRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, format);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> integerPacket</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUEdgeBundlingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({kernelRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.03</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> floatPacket</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUEdgeBundlingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({kernelRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.03</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Unknown runtime format values are rejected during host packing, before contributor construction;
the error lists both accepted formats. Do not use an unknown string to select a default branch.</p>
<p>The normalized-gradient schedule is chaotic in f32. The f32 CPU oracle matches below 1e-5 of the
box after one iteration, and only statistically after that. Gradients below four fixed-point
quanta are treated as zero so a lone edge does not drift.</p>
<h4 id="how-it-computes-25">How it computes</h4>
<p>{/* lens:GPUEdgeBundling */}</p>
<p><a href="/luma-contributors/fn/edge-bundling">View Edge bundling (datum)</a></p>
<p><a href="/luma-contributors/fn/edge-bundling">View Edge bundling (iterations)</a></p>
<p><a href="/luma-contributors/fn/edge-bundling">View Edge bundling (kernel)</a></p>
<p><a href="/luma-contributors/fn/edge-bundling">View Edge bundling (graph)</a></p>
<p>{/* parameters: GPUEdgeBundling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuedgebundling-parameters"><code>GPUEdgeBundling</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUEdgeBundling</code>.</p>
<ul>
<li>Packer: <code>getGPUEdgeBundlingParameterValues(settings, format)</code>, writes <code>GPU_EDGE_BUNDLING_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.
<ul>
<li><code>format</code> (<code>'uint32'</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUEdgeBundlingParameterValues(settings, format)</code>, writes <code>GPU_EDGE_BUNDLING_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li><code>format</code> (<code>'float32'</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUEdgeBundlingParameterValues(settings, format)</code>, writes <code>GPU_EDGE_BUNDLING_PARAMETER_LENGTH</code> (5) <code>uint32 | float32</code> values.
<ul>
<li><code>format</code> (<code>'uint32' | 'float32'</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEdgeBundlingParameterValues(settings, format)</code> for <code>GPUEdgeBundlingSettings</code>:</p>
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
<td><code>activeIterations</code> (optional)</td>
<td><code>number</code></td>
<td>Iterations to run, clamped to the compiled <code>maximumIterations</code>. Default: the compiled maximum.</td>
</tr>
<tr>
<td><code>kernelRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Initial kernel radius as a fraction of the work box side. Default 0.03.</td>
</tr>
<tr>
<td><code>lambda</code> (optional)</td>
<td><code>number</code></td>
<td>Radius decay per iteration, clamped to <code>[0.5, 0.9]</code>. Default 0.85.</td>
</tr>
<tr>
<td><code>smoothing</code> (optional)</td>
<td><code>number</code></td>
<td>Laplacian smoothing strength, clamped to <code>[0, 1]</code>. Default 0.5.</td>
</tr>
<tr>
<td><code>stepScale</code> (optional)</td>
<td><code>number</code></td>
<td>Advection step multiplier. Default 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuflowaggregation"><code>GPUFlowAggregation</code></h3>
<p>Group origin-destination records by zone pair and rank the pairs by summed trips, with record counts per pair.</p>
<p>Construction captures only the active zone variant's literals, including lattice bounds and grid
dimensions for grid/hexagon zones, plus time-window, output and nested status maps. Later object
mutation cannot replace these settings or bindings. Writes to originally bound views remain live
across submissions, including view-backed bounds and active grid dimensions.</p>
<p>Use <code>getCommandNodes(graph)</code> to build the contributor. Binding and scratch preflight runs before
it declares resources. The former internal <code>validateBindings</code> class method is no longer exposed;
map-matched transition composition uses a private module helper with the same allocation-free
checks. Output layouts and command nodes are unchanged.</p>
<p><a href="/luma-contributors/fn/flow-aggregation">View Flow aggregation (result)</a></p>
<p>Maximum: <code>rows * maximumProbeCount</code> is at most 4294967295, so inputs above 2^24 rows need a <code>maximumProbeCount</code> below the default.</p>
<p>Origin–destination aggregation for flow maps. Each row's origin and destination are assigned to
square-grid cells, hexagons, or caller zone IDs. Rows are then grouped by zone pair through a
compile-time-capacity <code>GPUHashIndex</code>, counted and weighted with <code>GPUGroupAggregation</code>, and ranked by
two stable <code>GPUSort</code> passes. The result is a deterministic top-K list (weight descending, ties by
origin then destination zone) with zone columns, counts, and weights for an <code>ArcLayer</code>, plus
per-zone outgoing and incoming totals. An optional caller mask and per-frame time window
(<code>getGPUTimeWindowFilterParameterValues</code>) gate rows without recompiling. All results are in
<code>output</code> (a <code>GPUCompactOutput</code> plus the flow and zone columns). <code>output.status.pairOverflow</code> reports a full
pair table, also published as optional <code>status.candidateOverflow</code>. <code>status.overflow</code> reports only
top-K truncation (<code>requiredCount > ids.length</code>). <code>requiredCount</code> counts pairs retained in the table,
so it is a lower bound on the full requirement after pair-table loss.
For at most 65,535 zones, <code>output.ids</code> packs the origin/destination pair; above 65,535 zones it is
the lowest accepted source row for that pair, not a packed endpoint key. Always obtain endpoint
zone identities from <code>flowOriginZoneIds</code> and <code>flowDestinationZoneIds</code>, aligned to the compact prefix.</p>
<p>Filter source rows with <code>mask</code>; a zero weight still contributes an accepted row and can create a
zero-weight pair. The commute-flow website applies its minimum-workers threshold through this
mask. Its hover count describes retained pairs as “displayed flows” when the 160-pair display
capacity truncates the top list; the outgoing jobs total still covers all accepted rows. Pair-table
loss is reported separately as incomplete aggregation, and no rejected input creates a displayed
arrow. The hover shows “pending aggregation” until its count, both loss flags and displayed columns
have arrived; an unread status is never interpreted as loss or a zero flow count.</p>
<p>For grid and hexagon zones, <code>zones.activeGridSize</code> is a per-frame packed <code>uint32</code> <code>[columns, rows]</code>
clamped to <code>1..gridSize</code>, so <code>gridSize</code> becomes the compile-time capacity: zone IDs are row-major in the
active size, zone outputs keep capacity length with zeros past <code>columns * rows</code>, and pair keys use the
capacity zone count (<code>GPUFlowAggregationActiveGridSize</code>). Pair it with the per-frame hexagon <code>radius</code>.
<code>zoneOutCountExtent</code> and <code>zoneInCountExtent</code> (two <code>float32</code> rows <code>[min, max]</code>) hold the extent of the
nonzero per-zone counts (both 0 when none), usable directly as a layer extent buffer.</p>
<p>The time gate accepts the same three timestamp forms as <code>GPUTimeWindowFilter</code>, including exact
<code>Int64</code> words with a <code>uint32</code> word window. <code>sumOrder</code> defaults to <code>'sorted'</code>: rows are sorted by pair and by zone and each group is summed in a
fixed tree, so <code>output.flowWeights</code>, <code>output.zoneOutWeights</code> and <code>output.zoneInWeights</code> are bitwise reproducible, at the
cost of three sorts and scans per encoding (38 instead of 22 nodes). <code>'atomic'</code> uses float
compare-exchange addition and serializes when rows share a pair (1M rows on one pair: 12-17 s against
22 ms sorted); it is faster only when nearly every row has its own pair. The sorted pair sum runs one
256-lane workgroup per stored pair, dispatched indirectly from the stored-pair count, so with weights and
<code>'sorted'</code> <code>pairCapacity</code> is at most 2^23.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUFlowAggregation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// inputs binds origins/destinations, optional weights/timeWindow and all compact/zone outputs.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUFlowAggregation>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFlowAggregation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zones: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'hexagon'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bounds, gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">48</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pairCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8192</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, excludeSelfFlows: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Require successfully read count/overflow/pairOverflow before exposing the count-prefix columns.</span></span></code></pre>
<h4 id="how-it-computes-26">How it computes</h4>
<p>{/* lens:GPUFlowAggregation */}</p>
<p><a href="/luma-contributors/fn/flow-aggregation">View Flow aggregation (datum)</a></p>
<p><a href="/luma-contributors/fn/flow-aggregation">View Flow aggregation (formula)</a></p>
<p><a href="/luma-contributors/fn/flow-aggregation">View Flow aggregation (kernel)</a></p>
<p><a href="/luma-contributors/fn/flow-aggregation">View Flow aggregation (graph)</a></p>
<p>{/* parameters: GPUFlowAggregation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuflowaggregation-parameters"><code>GPUFlowAggregation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUFlowAggregation</code>.</p>
<ul>
<li>Packer: <code>getGPUTimeWindowFilterParameterValues(settings)</code>, writes <code>GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Import <code>getGPUTimeWindowFilterParameterValues</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</li>
<li>Input port: <code>timeWindow.window</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUTimeWindowFilterWordParameterValues(settings)</code>, writes <code>GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH</code> (8) <code>uint32</code> values.
<ul>
<li>Import <code>getGPUTimeWindowFilterWordParameterValues</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</li>
<li>Input port: <code>timeWindow.window</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTimeWindowFilterParameterValues</code>:</p>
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
<td><code>start</code></td>
<td><code>number</code></td>
<td>Inclusive window start.</td>
</tr>
<tr>
<td><code>end</code></td>
<td><code>number</code></td>
<td>Inclusive window end. A window with <code>end &#x3C; start</code> accepts nothing.</td>
</tr>
<tr>
<td><code>startFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 0 to 1 after <code>start</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
<tr>
<td><code>endFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 1 to 0 before <code>end</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUTimeWindowFilterWordParameterValues</code>:</p>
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
<td><code>start</code></td>
<td><code>number | bigint</code></td>
<td>Inclusive window start.</td>
</tr>
<tr>
<td><code>end</code></td>
<td><code>number | bigint</code></td>
<td>Inclusive window end. A window with <code>end &#x3C; start</code> accepts nothing.</td>
</tr>
<tr>
<td><code>startFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 0 to 1 after <code>start</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
<tr>
<td><code>endFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 1 to 0 before <code>end</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};