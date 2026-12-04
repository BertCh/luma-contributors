var e={slug:`api/gpu-network`,title:`GPU Network`,html:`<h1 id="gpu-network">GPU Network</h1>
<p>:::caution Experimental
<code>@luma-contributors/analysis/gpu-network</code> is an initial, experimental entry point. APIs may change between
releases without a deprecation period.
:::</p>
<h2 id="overview">Overview</h2>
<p><code>@luma-contributors/analysis/gpu-network</code> provides analysis contributors for networks stored as CSR
adjacency, passed as one <code>topology: GPUNetworkTopology</code> (<code>offsets</code>, <code>neighbors</code>, <code>weights</code>, optional
<code>nodePositions</code>): weighted reachability and isochrones (isoband or cell-outline polygons), path
extraction, service areas, neighborhoods, snapping, cost matrices, accessibility scores, subgraph
filters, coarsening, network statistics, node-aligned analytics columns, origin-destination flow
aggregation, edge bundling, adjacency-matrix images, and network construction and analysis from line
data (noding, turn-restricted line graphs, map matching, network K function). Each contributor declares resources and
command nodes into a caller-owned <a href="https://luma.gl/docs/api-reference/experimental/gpu-core/gpu-command-graph"><code>GPUCommandGraph</code></a> through
<code>getCommandNodes(graph)</code> (<code>GPUCommandNodeProducer</code>). It never compiles, submits, encodes, or reads
back.</p>
<p>See <a href="/luma-contributors/docs/api/gpu-network/expansion">network structure, routes and network topology</a>
for the bounded expansion APIs, their result contracts and reference checks.</p>
<h2 id="choose-a-network-task">Choose a network task</h2>
<h3 id="start-and-choose">Start and choose</h3>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/concepts">GPU Network concepts</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators">GPU Network operators</a></li>
</ul>
<h3 id="route-and-measure-access">Route and measure access</h3>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Alternative routes</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract">Overture transportation extracts</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths">K-shortest simple paths</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/network-time-geography">Network time geography</a></li>
</ul>
<h3 id="analyze-topology-and-spatial-patterns">Analyze topology and spatial patterns</h3>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/louvain">GPUNetworkLouvain</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphsignalfilter">Graph signal filtering</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphfourier">Explicit graph Fourier coefficients</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphneuraloperator">Graph neural operator</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/visibility-graph">Visibility graph and network centrality</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/expansion">Network structure, routes and spatial topology extensions</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/point-process">Network point processes</a></li>
</ul>
<h3 id="analyze-movement-and-flows">Analyze movement and flows</h3>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage">Bounded network optimization and trajectory analysis</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpusyntheticroadscene">Seeded road networks and walked trajectories</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/network-movement-benchmarks">Network and movement measurements</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/origin-destination-flow-models">Flow models on origin-destination aggregation</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/map-matched-edge-volumes">Edge volumes of map-matched tracks</a></li>
</ul>
<h3 id="inspect-recorded-outputs-and-status">Inspect recorded outputs and status</h3>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/status-oracles">Network status and count checks</a></li>
</ul>
<p>See also the <a href="/luma-contributors/docs/api/analysis-catalog#network-chooser">sidebar-backed network chooser</a>.</p>
<h2 id="when-to-use-it">When to use it</h2>
<p>Use GPU Network for map and road-network tasks that need bounded, renderable results: isochrone
bands that recolor as a cost limit moves, a path that follows a dragged endpoint, a statistics panel
or analytics columns for deck.gl styling, or aggregated flows and bundled edges for drawing.</p>
<p>The generic graph algorithms live in <a href="https://luma.gl/docs/api-reference/experimental/gpu-graph">GPU Graph</a>, and the network contributors build
on them rather than replace them:</p>
<ul>
<li><code>GPUNetworkAnalyticsColumns</code> publishes degree, in-degree and weak component columns on the caller's
CSR views with analysis-owned kernels, then normalizes the columns for styling. Published
luma.gl graph algorithms (<code>GPUGraphAlgorithmsPageRank</code>, <code>GPUGraphAlgorithmsCoreNumber</code>,
<code>GPUGraphAlgorithmsLabelPropagation</code>, <code>GPUGraphAlgorithmsModularityOptimization</code>) accept only
physical <code>GPUGraphAlgorithmsTopology</code>, so call them yourself when you need ranking, core numbers
or communities, or their raw outputs and convergence status.</li>
<li><code>GPUNetworkStatistics</code> reduces a CSR to one summary row (counts, components, degree histograms,
optional modularity) for a stats panel.</li>
<li><code>GPUNetworkReachability</code> is a multi-source, cost-limited shortest-path search with isochrone
bands and cycle-safe predecessors, all written to caller-owned views. Use
<code>GPUGraphAlgorithmsSingleSourceShortestPath</code> when you need plain bounded shortest paths from one source and
the GPU Graph topology and status contracts.</li>
<li><code>GPUGraphAlgorithmsForceLayout</code> and <code>GPUGraphAlgorithmsSpatialForceLayout</code> position nodes; <code>GPUEdgeBundling</code> then
turns the straight edges into renderable polylines.</li>
</ul>
<h2 id="quick-start">Quick start</h2>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#point-density-from-device-to-readback">complete GPU walkthrough</a>
for device creation, buffer imports, submission, typed readback and cleanup. For reachability,
replace its point-density inputs with this complete three-node directed CSR fixture.
The only edge is 1 → 2 with cost 2; node 0 is isolated.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reachabilityInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    offsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costLimit: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  costBreaks: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span></code></pre>
<p>Import every array once, then create scalar <code>uint32</code> views for offsets, neighbors and start nodes,
and scalar <code>float32</code> views for weights, cost limit and cost breaks, with lengths equal to their
array lengths. Pass the three topology views together as <code>topology</code> to <code>GPUNetworkReachability</code>,
and the remaining views as <code>startNodes</code>, <code>costLimit</code> and <code>costBreaks</code>. Set
<code>maximumIterations: 4</code> for this fixture.</p>
<p>Allocate the following outputs in separate buffers and pass their views as <code>output</code>:</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format and rows</th>
<th>Expected readback</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>costs</code></td>
<td><code>float32</code>, 3</td>
<td><code>[Infinity, 0, 2]</code></td>
</tr>
<tr>
<td><code>bands</code></td>
<td><code>uint32</code>, 3</td>
<td><code>[0xffffffff, 0, 1]</code></td>
</tr>
<tr>
<td><code>bandCounts</code></td>
<td><code>uint32</code>, 4</td>
<td><code>[1, 1, 0, 0]</code></td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td><code>uint32</code>, 1</td>
<td><code>[1]</code></td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td><code>uint32</code>, 1</td>
<td><code>[0]</code></td>
</tr>
</tbody>
</table>
<p>There is exactly <strong>one start slot</strong>. Every slot is active when <code>startCount</code> is omitted; if reserving
spare slots, supply a one-row <code>uint32</code> <code>startCount</code> view containing 1. Spare zero-filled slots
would seed node 0 too. Cost breaks must be initialized in ascending order in the edge-weight units;
a node belongs to the first break greater than or equal to its cost, or <code>0xffffffff</code> beyond
the final break. Node 0 stays unreachable and contributes to no band.</p>
<p>Compile, encode, submit and read these buffers with the walkthrough's lifecycle. Check
<code>iterationLimitReached</code> with the costs: when it is 1, propagate incompleteness, suppress dependent
results, or continue/fall back rather than treating unreached nodes as proof of no route.</p>
<h2 id="cpu-first-run">CPU first run</h2>
<p>These array functions need no GPU device. Edge weights are travel costs in the caller's chosen
unit (seconds in this example); rows are zero-based vertex indices.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeNetworkReachabilityOnCPU,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeNetworkCostMatrixOnCPU</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  offsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> reachable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology, startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(reachable.costs)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0, 2, 5]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkCostMatrixOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matrix.costs)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [2, 5, Infinity, 0]</span></span></code></pre>
<p>The OD matrix has two origin rows (vertices 0 and 2) and two target columns (vertices 1 and 2).
Origin 2 cannot reach target 1, so that entry is positive infinity. Without an explicit iteration
budget these CPU searches run to completion; supplying a budget retains its bounded-search contract.</p>
<table>
<thead>
<tr>
<th>Task</th>
<th>Entry and reading contract</th>
</tr>
</thead>
<tbody>
<tr>
<td>Weak component labels</td>
<td><code>GPUNetworkAnalyticsColumns</code> components output, one row per vertex</td>
</tr>
<tr>
<td>Strong component labels</td>
<td><code>GPUNetworkStructure</code> or <code>GPUNetworkStronglyConnectedComponents</code>; inspect SCC status</td>
</tr>
<tr>
<td>Component summaries</td>
<td><code>GPUNetworkStatistics</code> packed summary and its decoder</td>
</tr>
<tr>
<td>Route geometry</td>
<td><code>GPUNetworkPathExtraction</code>; forward predecessor completeness when composing</td>
</tr>
<tr>
<td>OD costs</td>
<td><code>GPUNetworkCostMatrix</code> / <code>computeNetworkCostMatrixOnCPU</code>; <code>targetNodes</code> sets column order</td>
</tr>
<tr>
<td>Fixed-end stop order</td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkstoptour"><code>GPUNetworkStopTour</code></a> / <code>computeNetworkStopTourOnCPU</code>; order a directed compact stop matrix and reconstruct selected legs</td>
</tr>
<tr>
<td>Lexicographic simple alternatives</td>
<td><code>GPUAlternativeRoutes</code>: CSR edge-slot tie order, <code>nodeCount</code> path stride, per-query completion</td>
</tr>
<tr>
<td>Bounded Yen alternatives</td>
<td><code>GPUKShortestPaths</code>: <code>maximumPathLength</code> path stride, batch interruption status</td>
</tr>
</tbody>
</table>
<p><code>computeNetworkStructureOnCPU</code> accepts either flat <code>{offsets, neighbors, reverseEdgeSlots?}</code>
or named <code>{topology: {offsets, neighbors}, reverseEdgeSlots?}</code> input. Reverse slots are needed
for undirected resilience outputs; SCC-only use does not require them.</p>
<h2 id="concepts-and-operators">Concepts and operators</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/concepts">GPU Network concepts</a>: conventions, units and the GPU execution model.</li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators">GPU Network operators</a>: every contributor, its inputs, outputs, parameters and how it
computes.</li>
</ul>
<h2 id="catalog">Catalog</h2>
<p><a href="/luma-contributors/explore/?data=network">Browse network operations in the catalog</a> to inspect contracts and
available recordings. A recording's own provenance identifies its dataset, device and execution;
listing an operation does not establish a GPU qualification run.</p>
<h2 id="limits-and-compatibility">Limits and compatibility</h2>
<ul>
<li>GPU Network is experimental and WebGPU-only.</li>
<li>CSR graphs use packed views only. Edge weights must be non-negative where a contributor takes costs.</li>
<li>Each contributor's TSDoc lists its non-goals. The GPU Core maintainer roadmap
(<code>dev-docs/roadmap.md</code>) tracks what is still open.</li>
</ul>
<h2 id="related-modules">Related modules</h2>
<ul>
<li>
<p><a href="https://luma.gl/docs/api-reference/experimental/gpu-graph">GPU Graph</a> supplies the generic algorithms, topology views, and layouts.</p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster">GPU Raster</a> has the raster counterpart of cost distance and isolines.</p>
</li>
<li>
<p><a href="https://luma.gl/docs/api-reference/experimental/gpu-core/concepts">GPU Core</a> defines contributors, composition levels, and graph ownership.</p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Bounded alternative routes</a></p>
</li>
</ul>`};export{e as default};