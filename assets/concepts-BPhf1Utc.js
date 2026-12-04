var e={slug:`api/gpu-network/concepts`,title:`GPU Network concepts`,html:`<h1 id="gpu-network-concepts">GPU Network concepts</h1>
<h2 id="spatial-contexts-and-length-units">Spatial contexts and length units</h2>
<p>Distance operators (<code>GPUNetworkSnapping</code>, <code>GPUMapMatching</code>, <code>GPUNetworkKFunction</code>,
<code>GPUNetworkLineGraph</code>, <code>GPUNetworkNoding</code>, <code>GPUNetworkIsochrones</code> and
<code>addDriveTimeCatchmentRecipe</code>) accept planar azimuthal-equidistant (AEQD) frames from
<code>createGPULocalFrame(...).spatialContext</code>, including <code>units: 'meters'</code>, and reject Lambert
equal-area frames. Project positions into the declared frame before passing them to an operator.
Where supported, longitude/latitude degrees with <code>metric: 'great-circle'</code> are an alternative.
<code>GPUEdgeBundling</code> declares no measure: lengths are fractions of its work box, so either local
frame is accepted.</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Longitude/latitude and kilometers</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUNetworkSnapping</code></td>
<td>Great-circle distances in the context's length unit; <code>units: 'kilometers'</code> selects kilometers.</td>
</tr>
<tr>
<td><code>GPUMapMatching</code></td>
<td>Great-circle distances and distance parameters in the context's length unit, including kilometers.</td>
</tr>
<tr>
<td><code>GPUNetworkKFunction</code></td>
<td>Great-circle snapping; weights, distance thresholds, network length, K values and envelope in the context's length unit, including kilometers.</td>
</tr>
<tr>
<td><code>GPUNetworkLineGraph</code></td>
<td>Great-circle turn bearings accept meters or kilometers; angles and caller-owned travel costs are unchanged.</td>
</tr>
<tr>
<td><code>GPUNetworkNoding</code></td>
<td>Planar only; snap tolerance and output lengths are in the context's length unit. Longitude/latitude is rejected.</td>
</tr>
<tr>
<td><code>GPUNetworkIsochrones</code></td>
<td>Raster is planar; buffer radius and extent are in the context's length unit. Cell outlines accept longitude/latitude, including kilometer contexts, but only index positions in degrees.</td>
</tr>
<tr>
<td><code>addDriveTimeCatchmentRecipe</code></td>
<td>Longitude/latitude with metric <code>'none'</code> or <code>'great-circle'</code> uses great-circle snapping in the context's length unit, including kilometers. Travel costs keep the units of <code>topology.weights</code>.</td>
</tr>
<tr>
<td><code>GPUEdgeBundling</code></td>
<td>Longitude/latitude selects a degree-aware work box; kilometer contexts are accepted without physical distance measurements.</td>
</tr>
</tbody>
</table>
<p>Geographic distance units default to meters. <code>sphereRadius</code>, when supplied, is in the context's
length unit. Kilometer inputs must use kilometer-valued radii, thresholds and distance weights;
positions remain longitude/latitude degrees. Map matching's default <code>routeSlack</code> is 50 in the
context's length unit; supply <code>0.05</code> for a 50-meter allowance in a kilometer context.</p>
<p>Great-circle snapping searches all edges regardless of <code>candidateCapacity</code>, in meters or
kilometers alike.</p>
<h2 id="conventions">Conventions</h2>
<ul>
<li>
<p><strong>Graph views in, graph views out.</strong> Inputs and outputs are <code>GraphDataView</code>, <code>GraphVectorView</code>, or
<code>GraphTextureView</code> objects created on the target graph. Outputs are always caller-owned; scratch
storage is graph transients that die with <code>compiled.destroy()</code>. Contributors never compile, encode,
submit, or read back.</p>
</li>
<li>
<p><strong>Per-frame values never recompile.</strong> Viewports, thresholds, radii, observer positions, budgets,
and region shapes are read from storage views, usually a <code>GPUParameterBuffer</code> that the
application rewrites with <code>write()</code>. Lengths, capacities, grid sizes, and which optional views
exist are compile-time topology; each prop's TSDoc says which category it belongs to.</p>
</li>
<li>
<p><strong>Construction captures configuration.</strong> <code>GPUFlowAggregation</code> captures the active zone
variant's literals, including lattice bounds and grid dimensions for grid/hexagon zones,
and its time-window, output and status maps. <code>GPUNetworkCoarsening</code> captures topology
descriptors and nested compact-output, output and status maps. Mutating those configuration
objects later does not replace the captured settings or bindings. Writes to the originally
bound graph views remain visible on later submissions, including view-backed bounds and
active grid dimensions.</p>
</li>
<li>
<p><strong>Bounded results report overflow on the GPU.</strong> Compact ID lists use <code>GPUCompactOutput</code>
(<code>ids</code> and <code>status</code>: <code>count</code>, <code>overflow</code>, optional <code>requiredCount</code>). <code>status.count</code> is clamped to
<code>ids.length</code> and can be an indirect draw instance count; <code>status.overflow</code> is rewritten every encoding.</p>
</li>
<li>
<p><strong>Stable IDs.</strong> Result IDs are the caller's <code>sourceIds[row]</code> (or tile IDs) when given and zero-based
rows otherwise. Node and transient IDs are <code>\${id}-&#x3C;step></code>, so two instances in one graph need
different <code>id</code> props.</p>
</li>
<li>
<p><strong>One import per buffer.</strong> Import a buffer once (for example with <code>graph.importGPUData()</code> or
<code>GPUParameterBuffer.importToGraph()</code>) and pass the returned view to every contributor that reads
it, so the graph tracks hazards on one logical handle.</p>
</li>
<li>
<p><strong>CSR convention.</strong> Vertex <code>v</code> owns the half-open slot interval
<code>[offsets[v], offsets[v+1])</code>. The first offset may be nonzero: slots before <code>offsets[0]</code>
are unowned and must not be walked. Undirected graphs list both directions in the CSR.
A reverse CSR gives "cost to reach" semantics. <code>GPUCOOToCSR</code> requires row-sorted COO; sort
whole edge records stably by source, including costs and edge IDs, and sort the reversed records
independently for the transpose. Preserve isolated vertices with an explicit vertex list and map
application vertex IDs to dense rows before uint32 upload. The
<a href="/luma-contributors/docs/api/gpu-network/operators#prepare-directed-edges-before-routing">host preparation and literal shortest-path fixture</a>
returns both layouts and both slot-to-edge-ID maps.</p>
</li>
<li>
<p><strong>Network input depends on the operation.</strong> Routing and connectivity contributors generally take
<code>topology: GPUNetworkTopology</code> (<code>offsets</code>, <code>neighbors</code>, <code>weights</code>, optional <code>nodePositions</code>).
Connectivity-only contributors accept <code>GPUNetworkAdjacency</code>, with optional weights. Rational access
and facility optimization instead take travel-cost matrices and demand/supply or capacity arrays.
Read each operation's input contract. A network CSR is not automatically valid spatial weights:
spatial weights impose their own diagonal, neighbor-order and duplicate rules.
Contributors that use the shared topology validator throw an <code>AnalysisValidationError</code> from
<code>@luma-contributors/analysis/analysis-core</code> for a missing required topology field, an incorrect
packed format or a row-count mismatch. Use <code>path</code> to identify the field, for example
<code>topology.weights</code>. For a length mismatch, <code>received</code> is the actual row count. Read the required
row count for weights and node positions from <code>expected.rows</code> and the minimum offset length
from <code>expected.minimum</code>.
Contributors that write a network (line graph, noding, induced subgraph) emit the same shape, so
their output can feed the next contributor's <code>topology</code>. Before binding an induced subgraph's
offsets and neighbors to an unchecked row walker, require
<code>inducedTopology.status.overflow === 0</code> for that submission. On overflow, its offsets retain
the required slot counts and can exceed the stored neighbor capacity. Check the flag again
on each submission; a previous successful submission does not certify changed inputs.</p>
</li>
<li>
<p><strong>Matrix axes and direction.</strong> <code>GPUNetworkCostMatrix.result</code> borrows values, start-group rows,
target columns and the physical trip direction together with convergence and horizon. Reversing
traversal and transposing storage are different operations; retain the direction when adapting
a matrix for catchment scoring. Use the public <code>addNetworkCatchmentAdapter</code> with an explicit
facility axis and physical trips; the <a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkcostmatrix">directed composition example</a>
preserves those labels while transposing demand-major storage. For a noded network, pass
<code>nodedTopology: noding.outputTopology</code> as the matrix's network input. It retains the live node
count and source build evidence. Read both the source build and search convergence certificates
before treating the matrix as complete.</p>
</li>
<li>
<p><strong>Matrix score completeness.</strong> Routing convergence certifies the search within its matrix
horizon; it does not certify scores at a larger cutoff or repair input snapping/build loss.
After certifying those inputs, pass the matrix's convergence word
as <code>costsComplete</code> and its horizon as <code>costLimit</code> to downstream accessibility scoring, and
require <code>status.complete</code> before treating the scores as complete. The scoring cutoff must
fit within that horizon. <code>addNetworkDisruptionRecipe</code> retains its <code>baseline-routing</code> and
<code>scenario-routing</code> status stages, adds <code>baseline-accessibility</code> and <code>scenario-accessibility</code>
stages with their own <code>complete</code> words, adds the joint <code>accessibility</code> stage with their
conjunction in <code>status.complete</code>, and exposes <code>status.baselineAccessibilityComplete</code> and
<code>status.scenarioAccessibilityComplete</code>. Its accessibility delta is NaN unless both score
certificates are nonzero; individual accessibility outputs retain their incumbent values.
On retained baseline reuse, <code>baseline.costLimit</code> belongs to that baseline: a supplied view gives
its effective build horizon, <code>null</code> means unbounded, and omission reuses <code>search.costLimit</code> and
explicitly promises the same search configuration. Changing the scenario's live horizon cannot
retroactively extend the retained baseline's guarantee.
All four CPU routing families capture <code>costPrecision</code> at construction in named forms.
Reachability, matrices and service areas default to <code>'float64'</code>; tables default to
<code>'float32-per-edge'</code>. The selection applies before cutoffs, label tightness and predecessor
witnesses. GPU named forms support only <code>'float32-per-edge'</code>.
Noded routing combines search convergence with source build completeness. A retained noded
baseline must keep its <strong>own</strong> <code>baseline.status.sourceComplete</code>; the current scenario's noding
evidence cannot certify an older build. Routing-stage <code>complete</code> includes both words.
Newly-unreachable comparisons use the common smaller baseline/scenario horizon: a baseline
trip is comparable only if its finite cost lies within that common horizon. An unchanged trip
costing 7 with horizons 9 and 4 is not newly unreachable; losing a trip costing 3 within both
horizons is. Finite cost differences retain their independent meaning.</p>
<p>Look up the joint <code>accessibility.status.complete</code> alongside both individual score words when
consuming the joint-stage protocol. The joint word certifies their conjunction; a missing stage
is missing evidence and must not be read as success. This checked lookup also refuses an older
producer that only exposes the two individual stages:</p>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addNetworkDisruptionRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addNetworkDisruptionRecipe>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> comparison</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addNetworkDisruptionRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, props);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> comparison.status.stages;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> baselineComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stages.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">find</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">stage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stage.stage </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'baseline-accessibility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)?.status[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scenarioComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stages.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">find</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">stage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stage.stage </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'scenario-accessibility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)?.status[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> jointComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stages.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">find</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">stage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stage.stage </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'accessibility'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)?.status[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">baselineComplete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">scenarioComplete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">jointComplete) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Require individual and joint accessibility certificates from the producer'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission, read these words successfully and require all three to be nonzero.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Merely finding a graph view does not certify its GPU-written value.</span></span></code></pre>
<ul>
<li><strong>Cost-table completeness.</strong> Supply <code>output.builtCostLimit</code> and <code>output.status.complete</code> when
building the table. Pass <code>table.outputTable</code> as <code>routeTable</code> to <code>GPUMapMatching</code>. This one word is nonzero only after all
searches converge without capacity overflow. The matcher uses A* when it is zero or omitted;
an absent entry in an unfinished table never establishes that a route is impossible. Size lanes
and rounds together: both the command count and the frontier storage binding must fit (see the
<a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkcosttable">cost-table limits</a>).</li>
<li><strong>Output and status bags.</strong> Most GPU-written views are fields of <code>output</code>, and their status words
(<code>converged</code>, <code>iterationCount</code>, <code>overflow</code>, <code>count</code>, <code>requiredCount</code>, and prefixed forms such as
<code>pairOverflow</code>) live in the bag's <code>status</code> member (<code>output.status.overflow</code>).
<code>GPUNetworkAccessibility</code> is an exception: it uses top-level <code>status.complete</code>, beside its
top-level <code>cumulative</code>, <code>gravity</code> and <code>catchment</code> result props. Graph start
nodes are <code>startNodes</code>/<code>startCosts</code>/<code>startCount</code>, cost bands are <code>costBreaks</code>, iteration caps are
<code>maximum*Iterations</code>, and an active count is <code>number | GraphDataView&#x3C;'uint32'></code> (a number is
compiled in, a view is read every frame).</li>
<li><strong>Shared contracts.</strong> Four shapes mean the same on every analysis page:
<ul>
<li><strong>Status.</strong> Every GPU-written status word sits in the <code>status</code> member of the bag that owns it:
<code>output.status.overflow</code>, <code>output.status.converged</code>, and <code>output.status.code</code> for model fits;
accessibility's owning bag is its top-level <code>status.complete</code>.</li>
<li><strong>Grid.</strong> Raster and terrain contributors take <code>grid: GPURasterMetadata</code>, and their packers read
the cell size from it (see <a href="/luma-contributors/docs/api/gpu-terrain/concepts#conventions">GPU Terrain conventions</a>).</li>
<li><strong>Network.</strong> Routing usually takes weighted <code>GPUNetworkTopology</code> (<code>offsets</code>, <code>neighbors</code>,
<code>weights</code>, optional <code>nodePositions</code>); connectivity-only operations accept <code>GPUNetworkAdjacency</code>
with optional weights. Matrix-based facility and rational-access operations take cost matrices
plus demand/supply or capacity arrays instead. Reusing a network CSR as <code>GPUSpatialWeights</code>
requires checking its invariants and choosing statistical influence separately from road
travel cost (see below).</li>
<li><strong>Polygons.</strong> Polygons use the four-level <code>GPUPolygonGeometryPort</code>: <code>kind: 'polygons'</code>,
<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>. Contributors with a single
geometry take the same fields flat, without <code>kind</code> (<code>GPUPolygonGeometryFields</code>). See
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Shared ports</a>.</li>
</ul>
</li>
</ul>
<h2 id="routing-costs-versus-statistical-influence">Routing costs versus statistical influence</h2>
<p>Parallel roads are valid routing input. Spatial weights require their own strictly ascending,
unique-neighbor rows and diagonal policy. The two arrays can share a type without sharing meaning:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeNetworkReachabilityOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeSpatialWeightsValidationOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// parallel directed roads</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// seconds, not statistical influence</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> routed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNetworkReachabilityOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({topology: {offsets, neighbors, weights},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startNodes: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">routed.costs]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0, 2]: cheaper parallel road costs 2 seconds</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeSpatialWeightsValidationOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(offsets, neighbors, weights);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">validation.flags], [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">validation.invalidCount]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [4, 0], [1]: duplicate neighbor</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Explicit policy: collapse parallel directed roads by MINIMUM travel cost, remove self edges,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// and sort unique neighbors ascending. Separately choose binary statistical influence here.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statisticalOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statisticalNeighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minimumTravelCostsSeconds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// retain as distances/metadata if desired</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> influence</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// binary adjacency, NOT a cost weight</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">computeSpatialWeightsValidationOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  statisticalOffsets, statisticalNeighbors, influence)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// flags [0,0], invalidCount [0]</span></span></code></pre>
<p>Other justified influence rules include inverse minimum travel cost or row-standardized binary
adjacency; select and document that rule before binding weights to a statistical consumer. Retain
producer loss status when transforming a possibly incomplete CSR. Aggregating roads cannot restore
missing edges or certify an unfinished search.</p>
<h2 id="gpu-execution-model">GPU execution model</h2>
<p>How network contributors run on the device: the command graph they declare, the kernels it
compiles to, and the resources each pass reads and writes, drawn from a recorded real run.</p>
<p>{/* lens:execution-model */}</p>
<p>Inspect the recorded single-hop search, then contrast its rounds with workgroup-local chaining.</p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (graph)</a></p>
<p><a href="/luma-contributors/fn/network-reachability">View Network reachability (kernel)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.network-reachability.chained">View network reachability chained (iterations)</a></p>
<h2 id="traversal-phases-limits-and-usable-results">Traversal phases, limits and usable results</h2>
<p>A search round is a frontier dispatch, not a hop radius or an edge examination. Workgroups may
chain local hops, and their scheduling affects partial progress. The numbers below are enforced
GPU bounds; smaller storage-binding or command-node limits can reject a configuration earlier.
<code>maximumRounds</code> in internal flow helpers is not a public network-wide budget.</p>
<table>
<thead>
<tr>
<th>Route and phase</th>
<th>Unit and enforced limit</th>
<th>Flag scope and usable output after a stop</th>
</tr>
</thead>
<tbody>
<tr>
<td>Reachability: cost search</td>
<td>Per encoding, <code>maximumIterations</code> 1–1,024 rounds (default 64); <code>activeIterations</code> clamps this phase to 0..that bound. <code>localIterations</code> 1–64 local hops per workgroup (default 32).</td>
<td>Optional scalar <code>converged</code>/<code>iterationLimitReached</code> cover every lane and requested phase. Finite costs can be overestimates; infinity need not mean unreachable. Cost bands describe incumbents.</td>
</tr>
<tr>
<td>Reachability: optional predecessors</td>
<td>Independent <code>maximumTieIterations</code> 1–1,024 equal-cost level rounds (default 4), with the same local-hop setting. <code>activeIterations</code> does not clamp this phase.</td>
<td>Adds tie-phase completion to those scalar flags; <code>iterationCount</code> still counts only cost-search rounds. Unresolved plateau parents are <code>0xffffffff</code>; consult completion before treating them as roots. Duplicate accepted seeds publish tie level zero atomically; a strict tight predecessor from a lower-cost node still takes precedence, including for nonzero start costs.</td>
</tr>
<tr>
<td>Service areas: costs, then labels</td>
<td>Per encoding, <code>maximumIterations</code> 1–1,024 cost rounds (default 64), then <code>maximumLabelIterations</code> 1–1,024 label rounds (default min(maximumIterations, 32)). <code>activeIterations</code> clamps each independently; <code>localIterations</code> 1–64 (default 16).</td>
<td>Scalar flags cover all facilities and both phases. Costs, facility rows, counts and sums are incumbents until both phases finish. Labels use float32 tight-edge equality and lowest facility row.</td>
</tr>
<tr>
<td>Service areas: optional predecessors</td>
<td>After labels, independent <code>maximumTieIterations</code> 1–1,024 equal-cost level rounds (default 4); unaffected by <code>activeIterations</code>.</td>
<td>Extends the same flags to parent completion. Parents follow the winning facility row; an unresolved parent is not a certificate of a facility root.</td>
</tr>
<tr>
<td>Isochrones: optional search/allocation</td>
<td>With <code>startNodes</code>, uses Reachability's cost rounds (default 64) or ServiceAreas' cost and label rounds when <code>assignments</code> is supplied, each 1–1,024. With external costs there is no internal search.</td>
<td>Optional search flags describe only the internal search/allocation, not raster/compact capacity. Incumbent costs can draw too-small geometry. Forward external-cost completion separately.</td>
</tr>
<tr>
<td>Cost matrix / sparse cost table</td>
<td>Per lane batch, <code>maximumIterations</code> 1–1,024 cost rounds (default 64); local hops 1–64 (default 16). No predecessor phase.</td>
<td>Scalar convergence aggregates batches. Table <code>complete</code> additionally requires no entry overflow; <code>requiredCount</code> counts discovered entries after a search stop. A missing entry in an incomplete table is unresolved.</td>
</tr>
<tr>
<td>Neighborhood</td>
<td>Intended hop radius, <code>maximumHops</code> 1–1,024 (default 8); runtime <code>hops</code> is clamped to it. Final masks compare hop costs with the requested radius.</td>
<td>A bounded radius is the query definition, not failure to finish an unbounded search. Compact result capacity has independent count/overflow status.</td>
</tr>
<tr>
<td>Path extraction</td>
<td>Per target, <code>maximumPathLength</code> 1–65,536 vertex slots (default 1,024), plus caller-owned compact output capacity.</td>
<td>An overlong walk publishes zero rows for that target, <code>pathFound=0</code> and <code>pathCosts=Infinity</code>; optional <code>candidateOverflow</code> reports the bounded-walk loss. <code>predecessorsComplete=0</code> suppresses all targets with those same empty/not-found outcomes. Final compact capacity can independently clip stored rows of a found path: <code>overflow</code> reports that capacity loss and <code>count</code> is clamped to stored capacity. Read only <code>count</code> rows.</td>
</tr>
<tr>
<td>Yen K-shortest paths</td>
<td>Per query: <code>routeCount</code> 1–32; full-route pending pool <code>candidateCapacity</code> 1–4,096 (default 256); <code>maximumPathLength</code> 1–1,024 vertices (default 64). Every Yen round has independent shortest-search and equal-cost phases, each <code>maximumIterations</code> 1–1,024 rounds (default 64), at up to 64 local hops per workgroup.</td>
<td>Scalar batch flags aggregate queries. A shortest/tie interruption stops all still-active queries; candidate overflow stops its own query. Overlong spurs interrupt certification. Only <code>counts[query]</code> previously certified routes are usable, in cost order; global lexicographic tie order is not promised. <code>iterationCount</code> counts Yen rounds (at most routeCount). See <a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths">K-shortest paths</a>.</td>
</tr>
<tr>
<td>Alternative routes</td>
<td>Reference route, at most 256 vertices and 32 routes/query. Per query per encoding: <code>maximumExpansions</code> 1–10,000,000 examined outgoing CSR slots (default 100,000, including rejected slots); <code>maximumFrontierSize</code> 1–65,536 simultaneously pending prefixes (default 1,024).</td>
<td><code>complete[query]</code> certifies k routes or exhaustive search, independently per query. On either stop it is 0; the first <code>counts[query]</code> routes remain a certified prefix in cost then lexicographic edge-slot order. Neither budget is a hop count.</td>
</tr>
<tr>
<td>Point routing: scalable</td>
<td>Per query, <code>maximumRelaxations</code> 0–1,024 frontier rounds per distance phase and independently per equal-cost predecessor phase (default 64), with up to 64 local hops per workgroup per round.</td>
<td>Per-query status: 0 complete (including unreachable), 1 invalid, 2 exhausted. Incumbent finite routes have reconstructable parents but need not be optimal after a stop. A zero budget publishes direct same-edge costs only.</td>
</tr>
<tr>
<td>Point routing: reference</td>
<td>Per query, <code>maximumRelaxations</code> 0–65,536 serial turn scans (each scan visits the whole allowed-turn list; default edge count). Reference mode admits at most 128 base edges and 4,096 turns.</td>
<td>Same per-query status vocabulary; reference turn order controls relaxation progress and ties. A scan is not one scalable frontier round or one examined turn. A zero budget publishes direct same-edge costs only.</td>
</tr>
<tr>
<td>CSR visibility sampling</td>
<td>Network metrics use centrality phases: <code>maximumIterations</code> 1–1,024 per phase (default max(64, min(nodeCount, 256))), with actual rounds min(maximumIterations, nodeCount); search localIterations 1–64 (default 16), sigma/delta one hop per round. Auto mode selects all viewpoints only when a whole-lane layout is feasible, every adjacency/metric binding and allocation fits the device, and the composed recipe fits 32,768 command nodes. Otherwise auto searches for the largest feasible whole-batch sample up to <code>min(nodeCount, max(32, laneCount ?? 1))</code>, using systematically spaced pivots; an explicit laneCount must divide the selected pivot count. Explicit pivots/counts never silently fall back, and exact mode refuses unless every viewpoint fits all these constraints. Use <a href="/luma-contributors/docs/api/gpu-network/visibility-graph">the public execution planner</a> to check the same plan before construction.</td>
<td><code>status.approximation=1</code> for sampling independently of convergence; <code>converged</code>/<code>iterationLimitReached</code> aggregate pivot batches. Sampled betweenness scales by nodeCount/pivotCount (plus the undirected half factor); integration estimates reachable counts/depth sums from sampled pivots. Closeness/reachedCounts remain per pivot, observed maximum depth is a lower bound, and sampling has no distribution-free error guarantee. Disconnected graphs and vertex order can bias estimates. Incumbent metrics after exhaustion remain incomplete even with all sources.</td>
</tr>
<tr>
<td>K-function</td>
<td>Per shortest-path batch, <code>maximumIterations</code> 1–1,024 frontier rounds (default 64), <code>localIterations</code> 1–64 hops/workgroup/round (default 16). This applies across observed and simulation blocks; command and storage budgets also constrain batch dimensions.</td>
<td><code>converged=1</code> only if every shortest-path batch converged; <code>iterationLimitReached</code> is its complement. Separate snapping candidate <code>overflow</code> reports snapping loss when candidateCapacity is supplied (the flag is then required). Search convergence alone does not certify the K estimate when snapping overflow is 1.</td>
</tr>
<tr>
<td>AnalyticsColumns: components</td>
<td>Optional <code>components.maximumIterations</code> 1–1,024 weak-component label-propagation iterations per encoding (default 32). Degree/in-degree metrics do not use this iterative phase.</td>
<td>Optional <code>components.status.converged</code> reports that the final propagation round made no label change. Labels are incumbent minimum labels until convergence; the iteration bound is not a requested hop radius.</td>
</tr>
<tr>
<td>Edge bundling</td>
<td><code>maximumIterations</code> 1–64 compiled iterations per encoding (default 15); runtime parameter activeIterations is clamped to that bound (0 disables updates). Each enabled iteration clears, splats and updates the paths.</td>
<td>Executes the requested number of iterations; there is no convergence certificate. GPU gating skips compiled slots beyond activeIterations. Paths describe the requested smoothing work, not an optimizer that proved a fixpoint.</td>
</tr>
<tr>
<td>Centrality: direct / ScheduleStep</td>
<td>Per pivot batch: search, optional sigma and delta phases each use min(<code>maximumIterations</code>, nodeCount) rounds; maximumIterations 1–1,024 (default 64), localIterations 1–64 (default 16) for search; sigma/delta use one hop per round. Betweenness adds sigma/delta; closeness alone omits them. Direct graphs reject more than 32,768 command nodes. ScheduleStep contains one fixed-capacity lane batch.</td>
<td>Scalar flags aggregate pivot batches; incomplete phases publish incumbent contributions. <code>zeroWeightCycle</code> differs from round exhaustion. ScheduleStep sums betweenness and merges failure flags until reset; per-pivot closeness/reached fields are overwritten.</td>
</tr>
<tr>
<td>Centrality: continuation</td>
<td>Per pivot batch and separately per phase, <code>maximumIterations</code> 1–4,294,967,294 total rounds (default nodeCount), across windows. <code>roundsPerStep</code> 1–1,023 rounds/submission (default 64), independent of that total.</td>
<td>Persistent frontiers continue within a batch. <code>reset: false</code> accumulates totals and keeps iterationLimitReached sticky through a later successful batch; reset clears it. Per-pivot outputs are overwritten each batch.</td>
</tr>
<tr>
<td>Directed SCC</td>
<td><code>maximumIterations</code> 1–4,096 state-machine steps/encoding (default 256), spanning trim, colour and backward-mark phases.</td>
<td>Exhaustion invalidates all labels, including previously resolved singletons. Scalar <code>iterationCount</code> counts executed state-machine steps; convergence covers all components.</td>
</tr>
<tr>
<td>Louvain, reference and sparse routes</td>
<td><code>maximumLevels</code> 1–32 (default 8), with <code>maximumIterations</code> 1–64 move rounds per level (default 16). A sparse round may accept several disjoint moves.</td>
<td>Returned partition/modularity is an incumbent until stopping status certifies convergence. Level and round limits are distinct from shortest-path rounds.</td>
</tr>
<tr>
<td>Matching: candidate and route search</td>
<td><code>candidateCount</code> 1–8 (default 8); A* keeps <code>routeNodeBudget</code> 8–128 distinct nodes per source-candidate search (default 64), also subject to the runtime route-distance horizon.</td>
<td><code>candidateOverflow</code> is a boolean aggregate flag for grid, route-search or traversal-recovery loss. <code>routeOverflow</code> is the saturating count (maximum <code>0xffffffff</code>) of discovered nodes dropped from scoring-search tables; three dropped nodes set the flag to 1 and add 3 to this count. Grid/recovery loss can set the flag with routeOverflow 0. Traversal output capacity is separate: <code>traversedEdges.status.overflow</code> reports capacity loss, <code>traversedEdges.counts[t]</code> includes required unstored slots, and <code>traversedEdges.status.candidateOverflow</code> reports incomplete recovery. A full search table can overestimate or miss a transition.</td>
</tr>
<tr>
<td>Flow: reference / parallel successive shortest path</td>
<td><code>maximumAugmentations</code> 0–65,536 augmentations per solve (defaults 1,024 reference, 8 parallel). Parallel searches each use <code>maximumRelaxationRounds</code> 1–8,192 sweeps including the final unchanged sweep (default min(nodeCount, 1,024)).</td>
<td>A finite request is fulfilled only when <code>unserved</code> is zero. <code>complete=1</code> also permits residual exhaustion below demand: capacity 1 and request 5 can publish value 1, unserved 4 and complete 1. Use the cut only when <code>cutCertified=1</code>; a fulfilled finite request may finish without a cut search. An unfinished search retains previously feasible flow with stopping status.</td>
</tr>
<tr>
<td>Flow: parallel uncosted / primal-dual</td>
<td><code>maximumRelabels</code> (uncosted) or <code>maximumCostPhases</code> (costed primal-dual) 0–4,096 phases per solve (default 3); each search, forward discharge and excess return is bounded by <code>maximumRelaxationRounds</code> 1–8,192. The shared command budget further limits products.</td>
<td>Failed phases restore earlier feasible flow before publication. Phase exhaustion differs from residual-search exhaustion; inspect complete/converged and stopping status before claiming a maximum or minimum-cost solve.</td>
</tr>
<tr>
<td>Flow: optional path decomposition</td>
<td>Reference path writer supports 2–128 expanded vertices, at most 1,024 expanded edge slots, and <code>pathCapacity</code> 1–1,024 source-to-sink paths.</td>
<td>Decomposition storage overflow is independent of flow convergence. Only count paths are stored; cyclic circulation is omitted.</td>
</tr>
<tr>
<td>FIFO time routing / travel-time percentiles</td>
<td>Per departure, <code>maximumRelaxations</code> 0–65,536 transition sweeps (default expanded state count), at most 256 states and 4,096 transitions; piecewise arrival uses 2–256 samples/transition. Percentiles support at most 60 departures and 16 percentile levels.</td>
<td>Routing summary/status distinguishes invalid input from unfinished search; iterationCount counts sweeps including the final unchanged sweep. Percentile status is per departure [valid, converged]. Requesting status retains incumbent percentiles and reached counts, which require every departure to be valid and converged. Without status, any failed certificate suppresses all percentile travel times with NaN and clears reached counts.</td>
</tr>
<tr>
<td>Facility enumeration</td>
<td>At most 16 facilities and 64 demand rows. Total candidate space is at most 1,048,576 (facilityCount ** demandCount for capacitated p-median, otherwise 2 ** facilityCount). <code>maximumCandidates</code> 0–1,048,576 bounds the examined prefix per solve, default all candidates.</td>
<td>Prefix winners are incumbents unless all candidates were examined. The explicit prefix budget never increases the accepted total-space bound.</td>
</tr>
<tr>
<td>Rational access</td>
<td>At most 64 origin rows and 32 facility rows. <code>maximumCycles</code> 0–4,096 equalization cycles per solve (default 150); <code>initialLimitCycles</code> 0–4,096 controls initial restricted cycles (default 20).</td>
<td>Zero cycles still evaluate the initial assignment. Gap/stopping status determines equilibrium; completing a cycle need not move an integral assignment.</td>
</tr>
</tbody>
</table>
<p>FIFO routing and travel-time percentile GPU operation forms validate declared dimensions at
construction and require resolved state/transition row counts to match those declarations before
creating a contributor. Both graph forms capture declarations, model options and output names at
construction. Travel-time percentile operations also copy the percentile array. Unknown <code>output</code>
keys produce a construction error that names the operation and key. Each CPU twin retains its own
size and sweep limits. <code>output.unrepresentable</code> is available only on the CPU graph forms. Pure CPU
functions and operation forms reject unknown <code>costModel</code> and <code>waitingPolicy</code> values. Omitting
<code>costModel</code> selects <code>'affine-duration'</code>; <code>'piecewise-arrival'</code> requires <code>samplesPerTransition</code>
and supports the optional <code>'wait-until-first-sample'</code> waiting policy. Piecewise-only controls
cannot be supplied with the affine model.</p>
<p>Other bounded optimizers have their own certificates: <a href="/luma-contributors/docs/api/gpu-network/operators">flow and decomposition</a>
may return feasible partial flow without a cut certificate, and path capacity is independent of
solver completion. FIFO/time routing and percentile aggregation distinguish invalid departures
from unfinished searches and may aggregate valid incumbents. Facility enumeration certifies
only the examined candidate prefix unless exhaustive; rational access can stop without an
integral shift and still evaluate its initial assignment. Matching distinguishes candidate loss,
route-search exhaustion and truncated output. Supply only certified sparse-table costs to a
consumer that interprets absence as unreachable; otherwise use its documented fallback.</p>`};export{e as default};