var e={slug:`api/gpu-network/expansion`,title:`Network structure, routes and spatial topology extensions`,html:`<h1 id="network-structure-routes-and-spatial-topology-extensions">Network structure, routes and spatial topology extensions</h1>
<p>These contributors declare work in a <code>GPUCommandGraph</code>. They do not submit GPU work or read
results back. Outputs are caller-owned packed <code>GraphDataView</code>s, and inputs remain GPU-resident.</p>
<p>Choose by task; <a href="/luma-contributors/docs/api/gpu-network#choose-a-network-task">the network landing page</a> also covers movement,
flows, point processes and time geography.</p>
<h2 id="network-structure-and-resilience">Network structure and resilience</h2>
<ul>
<li><a href="#directed-components-and-undirected-resilience">Directed components and undirected resilience</a></li>
<li><a href="#large-graph-strongly-connected-components">Large-graph strongly connected components</a></li>
<li><a href="#edge-betweenness">Edge betweenness</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/louvain">Community detection with Louvain</a></li>
</ul>
<h2 id="routes">Routes</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Alternative routes</a> and <a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths">K-shortest simple paths</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/network-time-geography">Network time geography</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/concepts#traversal-phases-limits-and-usable-results">Traversal phases, limits and usable results</a></li>
</ul>
<h2 id="network-topology">Network topology</h2>
<ul>
<li><a href="#h3-identities-and-cell-flows">H3 identities and cell flows</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/visibility-graph">Visibility graphs</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators">Construction, noding and turn-restricted line graphs</a></li>
</ul>
<h2 id="edge-betweenness">Edge betweenness</h2>
<p><code>GPUNetworkCentrality.output.edgeBetweenness</code> accepts a <code>float32</code> column with one row per
forward CSR edge slot. It can be requested independently of node betweenness. It uses the same
pivots, lane batching, f32 tight-edge test, iteration bounds and <code>betweennessScale</code> as node
betweenness. The existing convergence output covers both dependency phases. A value is the
sum of shortest-path dependencies through that directed edge. Parallel CSR edges are distinct
paths. For an undirected graph listing both directions, each directed slot equals the conventional unnormalized
undirected edge centrality when all nodes are pivots; if combining paired slots, divide their
sum by two. Zero-cost edges are tight only between distinct, reached vertices for the current pivot,
with equal finite shortest-path costs. A zero-cost self-loop and an unreachable cycle do not
set the cycle diagnostic. A reachable cycle of zero-weight tight edges makes path counts undefined:
nodes on and after the cycle receive no path count, <code>status.zeroWeightCycle = 1</code> and
<code>status.converged = 0</code>. A budget stop separately sets <code>status.iterationLimitReached</code>; inspect both
before consuming betweenness. Preserve a slot-to-source-edge mapping if CSR sorting changes edge order.</p>
<p>For continuation, <code>roundsPerStep</code> allows 1–1,023 rounds per submitted window (default 64), while
<code>maximumIterations</code> allows 1–4,294,967,294 total rounds per phase per pivot batch across all
windows (default vertex count). A new window carries phase state; it does not reset the total
allowance. With <code>reset: false</code>, the aggregate batch <code>iterationLimitReached</code> flag is sticky across
later successful batches until reset. See
<a href="/luma-contributors/docs/api/gpu-network/status-oracles#traversal-and-continuation-budgets">Traversal and continuation budgets</a>.</p>
<h2 id="directed-components-and-undirected-resilience">Directed components and undirected resilience</h2>
<p>{/* lens:GPUNetworkStructure */}</p>
<p><a href="/luma-contributors/fn/network-structure">View Network structure (graph)</a></p>
<p><code>GPUNetworkStructure</code> accepts <code>topology</code> with <code>offsets</code> and <code>neighbors</code>; weights are ignored.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>strongComponents</code></td>
<td><code>uint32</code>, one per node, minimum node ID in the strongly connected component</td>
</tr>
<tr>
<td><code>bridges</code></td>
<td><code>uint32</code>, one flag per CSR slot</td>
</tr>
<tr>
<td><code>articulationPoints</code></td>
<td><code>uint32</code>, one flag per node</td>
</tr>
<tr>
<td><code>biconnectedComponents</code></td>
<td><code>uint32</code>, one per slot, minimum slot in the edge block</td>
</tr>
</tbody>
</table>
<p>For resilience outputs, <code>reverseEdgeSlots</code> pairs each CSR slot with its exact reverse slot.
The caller must supply an involution with reversed endpoints. Pair parallel edges separately:
two parallel edges form a block and neither is a bridge. A self-loop pairs with itself and is
a singleton block. Invalid neighbor IDs are ignored; CSR offsets must remain monotone and
within capacity. Isolated nodes are separate SCCs and are not articulation points.</p>
<p>With <code>mode: 'exact'</code>, construction supports at most 1,024 nodes and 65,536 CSR slots.
The SCC reference uses mutual reachability with O(V²) scratch and O(V(V+E)) work;
resilience uses an iterative Tarjan traversal in one GPU invocation.</p>
<p>In <code>mode: 'auto'</code>, <code>strongComponents</code> uses exact SCC within 1,024 nodes and 65,536 slots,
and switches to parallel SCC when either bound is exceeded. Select <code>mode: 'parallel'</code> to
use budgeted SCCs even for a small graph; inspect the SCC status before consuming labels.</p>
<p>Auto mode uses parallel resilience even for small graphs. Explicit <code>mode: 'parallel'</code> also uses
parallel resilience. Both parallel routes obey their own uint32 indexing, scratch-storage,
command and device binding limits; the exact SCC bounds
do not impose a universal resilience limit. See the constructor's resource checks and
<code>GPUNetworkStronglyConnectedComponents</code> below for the large-graph SCC contract.</p>
<h2 id="large-graph-strongly-connected-components">Large-graph strongly connected components</h2>
<p><code>GPUNetworkStronglyConnectedComponents</code> takes forward CSR <code>topology</code> and caller-owned
<code>output.strongComponents</code> (<code>uint32</code>, one minimum vertex ID per SCC member). It uses O(V)
scratch: GPU trimming, minimum-colour propagation and backward marking within each colour class.
It does not require reverse adjacency. Weights are ignored, invalid neighbour IDs are skipped,
self-loops leave singleton SCCs intact, and isolated vertices label themselves. Offsets must be
monotone and within slot capacity; unused slots beyond the final offset are ignored.</p>
<p><code>maximumIterations</code> is a compile-time state-machine step budget, default 256, range 1–4096.
<code>output.status</code> requires three distinct caller-owned single-row <code>uint32</code> views: <code>converged</code>,
<code>iterationCount</code> (executed steps), and <code>iterationLimitReached</code>. Inspect convergence before using
labels: an exhausted budget publishes <code>0xffffffff</code> for <strong>every</strong> vertex, including resolved ones,
with <code>converged = 0</code> and <code>iterationLimitReached = 1</code>. Deep cycles, long DAGs and chains of SCCs
may need a larger budget. Finished vertex phases are GPU dispatch-gated; there is no readback.
All buffer shapes and the step budget are compile-time; there are no numeric per-frame props.</p>
<p>Node and CSR slot counts must fit uint32 indexing (maximum 4294967294) and each packed binding
must fit the device's storage binding limit. Two vertex-sized scratch columns replace the exact
reference's quadratic reachability table. <code>computeNetworkStructureOnCPU({offsets, neighbors})</code>
is the independent iterative Tarjan reference for the same minimum-ID label layout; it has no
GPU step budget by default. Its optional second argument <code>{maximumIterations}</code> selects budgeted
SCC phases and returns <code>strongComponentsStatus</code> beside the labels. <code>CPUNetworkStructureOperation</code>
also accepts <code>strongComponentsStatus</code> and returns every requested scalar. Exact SCCs report
<code>converged=1</code>, <code>iterationCount=1</code> (one Tarjan traversal), and <code>iterationLimitReached=0</code>. When the
caller explicitly selects parallel SCCs (or supplies auto/budget controls selecting the large-graph
route), the CPU operation uses the trim/colour/backward/finalize state machine with that step budget.
With no mode or budget supplied, CPU SCCs remain exact Tarjan at every accepted size; a 1025-vertex
chain does not acquire the GPU default budget just by crossing the GPU exact-route limit.
The new class keeps this iterative SCC contract separate from
<code>GPUNetworkStructure</code>'s exact Tarjan resilience route; its auto/parallel resilience route has
separate indexing, scratch and device limits. The algorithm is adapted from the user's
luma.gl fork at <code>e0ed33791</code>, independently implemented for WebGPU and inspired by cuGraph.</p>
<h2 id="large-graph-directed-components">Large-graph directed components</h2>
<p>{/* lens:GPUNetworkStronglyConnectedComponents */}</p>
<p><a href="/luma-contributors/lens/gpu-network.network-strongly-connected-components">View network strongly connected components (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.network-strongly-connected-components">View network strongly connected components (graph)</a></p>
<p>The result selects the four <code>strongComponents</code> labels as its primary output. The full-size
table retains <code>converged</code>, <code>iterationCount</code> and <code>iterationLimitReached</code> in their separate
one-row status domain; the thumbnail summarizes the labels. The graph rung shows the command
graph separately. CSR inputs and all status readbacks remain in the record.</p>
<p><code>GPUNetworkStronglyConnectedComponents</code> takes forward CSR <code>topology</code>; weights are ignored.
It uses O(V) scratch and vertex-parallel outgoing-neighbour visits, with GPU gates selecting
trim, minimum-colour propagation, backward marking and component finalization. Each exact
component label is its minimum vertex ID. Invalid neighbors and unused CSR slots are ignored;
isolated vertices and self-loops are supported. CSR offsets must be monotone and within capacity.</p>
<p>Caller-owned <code>output.strongComponents</code> holds one <code>uint32</code> per vertex. All three scalar <code>uint32</code>
views in <code>output.status</code> are required: <code>converged</code>, <code>iterationCount</code>, <code>iterationLimitReached</code>.
<code>maximumIterations</code> is a compiled state-machine step budget (default 256, range 1–4096), not
an edge-traversal count. Deep cycles, long chains and chains of components can exhaust it.
On exhaustion every label is <code>0xffffffff</code>, including labels resolved earlier; <code>converged</code> is 0
and <code>iterationLimitReached</code> is 1. Inspect status before using labels. <code>iterationCount</code> counts
executed state-machine steps, and finished vertex passes are gated off. The graph contains
<code>2 + 6 * maximumIterations</code> command nodes; storage bindings must fit the device. The old
1024-vertex bound of <code>GPUNetworkStructure</code> does not apply to this contributor.</p>
<p>The synthetic lens includes a two-node cycle, an outgoing singleton with a self-loop, an
isolated vertex and an unused CSR slot. Its hand-derived labels are <code>[0, 0, 2, 3]</code>. This is a
correctness illustration, not a large-graph throughput measurement. Its recorded result is
pending the GPU capture run (<code>VITE_CAPTURE_LENS_RECORDS=1</code>); no result is fabricated here.</p>
<h2 id="alternative-routes">Alternative routes</h2>
<p>{/* lens:GPUAlternativeRoutes */}</p>
<p><a href="/luma-contributors/fn/alternative-routes">View Alternative routes (graph)</a></p>
<p><code>GPUAlternativeRoutes</code> accepts weighted <code>topology</code>, equally sized <code>sources</code> and <code>targets</code>,
<code>routeCount</code> (1–32), and <code>maximumExpansions</code> (default 100000). It returns sorted simple edge
paths: <code>vertices</code> and <code>edges</code> are query × routeCount × nodeCount; <code>lengths</code> counts vertices;
<code>costs</code> is infinity for missing routes; <code>counts</code> and mandatory <code>complete</code> have one row per query.
Padding is <code>0xffffffff</code>. Distinct parallel edges define distinct routes. Ties follow
lexicographic CSR edge order. Source equal to destination has one zero-edge path.</p>
<p>Queries execute independently. A bounded min-heap frontier enumerates simple paths by
nonnegative accumulated cost. <code>maximumFrontierSize</code> accepts 1–65,536 simultaneous pending prefixes
per query (default 1,024). <code>maximumExpansions</code> accepts 1–10,000,000 examined CSR slots per query per
encoding (default 100,000), including rejected invalid/cyclic slots. A search stops incomplete when
it would exceed either the examination allowance or the pending-prefix capacity while work remains;
<code>complete</code> is then zero on GPU and explicitly budgeted CPU calls. Merely using the final allowed
examination does not imply interruption: popping a destination costs no examination. For offsets
<code>[0,3,3,3]</code>, neighbors <code>[0,1,2]</code>, weights <code>[0,1,2]</code> and query 0→1, the rejected self-loop still consumes an examination: budget 3 returns one route with <code>complete=1</code>; budget 2
stops before the target can be popped and returns no route with <code>complete=0</code>.</p>
<p><code>counts[query]</code> bounds the usable prefix. GPU orders by accumulated float32 cost, then lexicographic
CSR edge sequence; CPU orders by float64 cost and rounds to float32 only at publication. Retained
routes are certified under their backend's arithmetic. The CPU can therefore order routes with
different internal costs even when their published costs tie. For example, a direct cost 2^24
precedes a detour costing 2^24+1 even when both payloads are 2^24. A retained CPU path with two
2.5e38 edges has published cost Infinity; use <code>counts</code> and lengths to distinguish it from padding.
An interrupted requested top-k result is incomplete; empty incomplete output does not establish
unreachability. See
<a href="/luma-contributors/docs/api/gpu-network/concepts#traversal-phases-limits-and-usable-results">traversal phases, limits and usable results</a>. See <a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Alternative routes</a>
for tie ordering, capacities and scratch-memory limits. Negative, NaN and infinite edge costs
are impassable on both backends; overflowed accumulated float32 costs are also impassable on GPU.</p>
<h2 id="h3-identities-and-cell-flows">H3 identities and cell flows</h2>
<p><code>GPUH3CellIdentities</code> (spatial-analysis entry point) takes little-endian <code>uint32x2</code> cells and
<code>operation: 'directed-edges' | 'vertices'</code>. The output has six rows per input cell. Directed
edge slot <code>direction - 1</code> stores the H3 edge ID; the deleted pentagon direction is zero.
Vertex slots match H3 <code>cellToVertexes</code>, with pentagon slot five zero. Invalid cells produce
zeros. Vertex ownership is the numerically smallest incident cell. Edge and vertex IDs are
not cell IDs and cannot be passed to cell-only APIs. All key arithmetic is integer-based.</p>
<p><code>addCellFlowTopologyRecipe</code> accepts distinct same-resolution cells, origin/destination row
indices, and nonnegative finite values. It retains the original pair table, sums all valid
incoming/outgoing flows, and separately sums immediate-neighbor directed-edge flows. Repeated
pairs are accumulated in input order. Nonneighbor and self flows remain in the pair table and
cell totals; no route is inferred. It also returns two- or three-vertex shared boundaries in
longitude/latitude, including H3 face distortion. Longitude wraps at the antimeridian and
coordinates have the existing f32 H3 precision limit, especially at resolutions 14–15.</p>
<p><code>validity</code> and <code>status.invalidCount</code> expose rejected rows. Sum(outgoing) and sum(incoming) equal the
valid pair sum up to f32 accumulation error; the neighboring-edge sum may be smaller. The
direct-scan recipe processes at most 4,096 OD pairs per cell or directed-edge slot <strong>per pass</strong>.
Larger inputs continue in input order with the previous float32 accumulator, rather than reducing
independent pass totals. Work is O(cellCount × pairCount), including six edge-slot scans per cell;
preaggregate large pair tables.</p>
<p>For <code>16777216 + 1 + 1</code>, input-order float32 accumulation gives 16,777,216 because each addition
of one rounds back to 16,777,216. Grouping the two ones first gives 16,777,218. Carrying the
accumulator across pass boundaries preserves input order; regrouping pairs or independently summing
chunks can change totals. Conservation comparisons therefore allow float32 accumulation error.</p>
<h2 id="lcss-trajectory-similarity">LCSS trajectory similarity</h2>
<p><code>GPUTrackSimilarity.output.longestCommonSubsequence</code> is matched length divided by the shorter
densified track length. It lies in [0,1], with NaN for skipped/empty/invalid/too-long pairs and
the existing pair status flags. <code>lcssTolerance</code> is a nonnegative finite compile-time point
distance threshold (default 1), in spatial-context units. <code>lcssBandRadius</code> optionally restricts
eligible matches with the existing length-adjusted Sakoe–Chiba convention; unmatched vertices
remain allowed. Densification and <code>maximumFrechetVertexCount</code> apply as for DTW. Matching uses
an anti-diagonal GPU dynamic program, including carried boundary rows for long tracks.</p>
<h2 id="facility-allocation">Facility allocation</h2>
<p><code>GPUBoundedFacilityAllocation</code> is exported by spatial analysis. <code>operation: 'p-center'</code>
enumerates all facility subsets and exactly minimizes the maximum nearest-facility cost in the
supplied f32 matrix. <code>operation: 'capacitated-p-median'</code> evaluates the same subsets using
indivisible, demand-order nearest-feasible assignment, then prefers fewer unassigned rows and
lower weighted cost. <strong>The capacitated mode is a heuristic, and failure is not an infeasibility
certificate.</strong> Change demand order explicitly to investigate sensitivity.</p>
<p>For example, two unit demands with costs <code>[1, 2]</code> and <code>[1, 100]</code>, and two facilities with
unit capacities, produce greedy cost 101 in that demand order. Exhaustive assignment gives
cost 3. The test suite checks this gap and the zero optimality certificate explicitly.</p>
<p>Inputs are demand-major dense <code>costs</code>, <code>demand</code>, <code>capacities</code>, <code>facilityCount</code>, and <code>selectCount</code>.
Bounds are 32 candidate facilities, 8 selected facilities and 65536 subsets. Capacitated mode
accepts 4096 demand rows. P-center accepts a dense cost matrix up to the device's storage binding
limit: <code>floor(maxStorageBufferBindingSize / (4 * facilityCount))</code> demand rows, also subject to
uint32 indexing. For 32 facilities and a 128 MiB binding this is 1,048,576 rows; this is a storage
limit, not a throughput guarantee.</p>
<p>P-center scores demand rows cooperatively within each subset and publishes assignments in
parallel. Both operations use hierarchical winner reductions with the original subset order as
the final tie-breaker. Capacity assignment remains sequential within each subset to preserve its
fixed demand-order behavior. Work still grows with <code>choose(facilityCount, selectCount)</code>; the
parallel implementation does not remove the cost of exhaustive subset search.
Costs must be nonnegative finite to be reachable. Demand and capacity must be nonnegative
finite. The p-center operation ignores capacities and uses unweighted maximum cost.</p>
<p>Outputs are selected flags, demand assignments (<code>0xffffffff</code> if unassigned), scalar objective,
and three status words: unassigned-row count, valid-input flag, global-optimum certificate.
The certificate is always zero for capacitated mode. Objective is infinity if any row is
unassigned or an input is invalid. Inspect both feasibility and status before consuming results.</p>
<h2 id="verification-and-reference-contracts">Verification and reference contracts</h2>
<p>The focused suite <code>modules/analysis/test/geospatial-expansion/network-expansion.spec.ts</code> contains
real WebGPU correctness cases; their presence alone does not certify a GPU run.
It compares H3 keys with h3-js 4.4 across all base cells and their first-level children plus
resolutions 0–15; checks directed SCCs and undirected parallel-edge blocks; verifies route order
and truncated-search flags; exercises edge-only centrality; checks p-center and capacities; and
crosses the 256-row LCSS workgroup strip boundary. Additional cases compare eight seeded
undirected graphs with NetworkX, check feasible and infeasible capacity outcomes, and compare
cell-flow boundaries at pentagons and the antimeridian against H3 while checking flow conservation.
LCSS also uses a NetworkX longest-chain oracle over the DAG of eligible match pairs, independent
of the GPU dynamic-program recurrence. The node companion parses generated WGSL
and verifies the eight-storage-binding limit.</p>
<p><code>modules/analysis/test/oracles/network-expansion.py</code> generates independent fixtures using NetworkX 3.7 and
Python <code>itertools</code> exhaustive facility subsets and capacitated assignments. Reference conventions are unnormalized directed
edge betweenness, minimum-ID SCC labels, simple paths by total edge cost, and unweighted
p-center. These bounded correctness fixtures are not throughput benchmarks or proof of broad
numerical parity on arbitrary data. The capacitated heuristic has no approximation guarantee.</p>
<h2 id="network-disruption-recipe"><code>network-disruption-recipe</code></h2>
<p>{/* lens:addNetworkDisruptionRecipe */}</p>
<p><a href="/luma-contributors/fn/network-disruption">View Network disruption (graph)</a></p>
<p>The executable synthetic directed-diamond scenario captures the workflow outputs. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes">recipe contracts</a> for matrix orientation, convergence and cutoff semantics.</p>
<h2 id="facility-scenario-recipe"><code>facility-scenario-recipe</code></h2>
<p>{/* lens:addFacilityScenarioRecipe */}</p>
<p><a href="/luma-contributors/fn/facility-scenario">View Facility scenario (graph)</a></p>
<p><code>addFacilityScenarioRecipe</code> accepts a <code>GPUNetworkCostMatrix.result</code> with facilities in rows, demand
locations in columns, and <code>direction: 'target-to-start'</code> for reverse searches. Request the matrix's
<code>converged</code> output and retain any <code>sourceComplete</code> and <code>costLimit</code> views. The recipe checks the
matrix dimensions and uses the evidence from the current submission. Passing the raw <code>costs</code> view
is an explicit caller guarantee that the facility-major demand-to-facility costs are complete.</p>
<p>With <code>matrix</code> input, <code>outputs.complete</code> is one when routing converged, supplied source evidence
certifies completeness, and the scoring threshold is within the matrix horizon. The accessibility
values remain provisional when this word is zero. The same certificate appears on the
<code>accessibility</code> and <code>demand-summary</code> stages. The <code>routing</code> stage reports search convergence and
combined source and search completeness.</p>
<p>An empty active set publishes <code>+Infinity</code> and facility ID <code>0xffffffff</code>, and all valid demand is
confirmed uncovered even when the routing certificate is zero. When any facility is open,
incomplete routing leaves nearest cost as NaN and facility ID as <code>0xffffffff</code>. After complete
routing, a reached facility gives its exact nearest cost within the matrix horizon. If a finite
horizon leaves all open facilities unreached, the nearest cost is NaN and the ID remains the
sentinel. An unbounded search that reaches no facility publishes <code>+Infinity</code> and the sentinel.</p>
<p><code>coveredDemand</code> and <code>uncoveredDemand</code> sum valid demand with confirmed coverage at the requested
threshold. <code>unknownDemand</code> sums the remaining valid demand. For example, a route missing beyond
a horizon of 2 is confirmed uncovered at threshold 2 and has unknown coverage at threshold 6.
Supply one-row <code>outputs.complete</code> and <code>outputs.unknownDemand</code> views for readback.
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#facility-scenario-evaluation">Facility scenario evaluation</a></p>
<h2 id="track-quality-and-route-conformity">Track quality and route conformity</h2>
<p>{/* lens:addTrackQualityRecipe */}</p>
<p><a href="/luma-contributors/fn/track-quality">View Track quality (result)</a></p>
<p><a href="/luma-contributors/fn/track-quality">View Track quality (graph)</a></p>
<p><code>addTrackQualityRecipe</code> retains raw observation order and timestamps. The executable projected
four-observation example includes a repeated timestamp and a long time gap, and captures the
actual GPU quality flags, step speeds and track summaries. The two threshold rows are maximum
speed and maximum elapsed time. Optional reference-route similarity and map matching retain
separate failure evidence. The recipe similarity output requests Hausdorff, Fréchet, DTW and LCSS,
plus <code>frechetWithin</code> when <code>frechetEpsilon</code> is supplied. Its <code>status.stages</code> includes a <code>similarity</code>
entry even without map matching. The entry's <code>layout.kind</code> is <code>'per-pair-bits'</code>; <code>layout.view</code>
is the same view as <code>outputs.similarity.pairStatus</code>. Read only <code>activePairCount</code> rows, or
<code>pairCapacity</code> when that optional live count view is absent. Stage <code>status</code> is not a scalar
certificate for these pair bits.</p>
<p>Cap flag 2 invalidates Fréchet, DTW, LCSS and the optional <code>frechetWithin</code> decision while leaving
Hausdorff usable. Flag 16 invalidates only that decision: all four distance/similarity measures
remain usable when no other failure is present. Flags 1, 4 and 8 (empty track, invalid pair,
invalid geometry) invalidate every measure. Decode the active prefix explicitly after the caller's
submission/readback:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTrackQualityRecipeStageStatusPort} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {decodeGPUTrackSimilarityPairStatus} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readTrackQualitySimilarity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  stages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTrackQualityRecipeStageStatusPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[],</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  readUint32</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">view</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> similarityStage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stages.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">find</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">stage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> stage.stage </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'similarity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> layout</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> similarityStage?.layout;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (layout?.kind </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'per-pair-bits'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Similarity stage is absent'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> activePairCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> layout.activePairCount</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(layout.activePairCount))[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    :</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> layout.pairCapacity;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (activePairCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Active pair count is missing'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pairStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readUint32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(layout.view);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUTrackSimilarityPairStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(pairStatus, activePairCount);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>For <code>[2,16]</code>, the first pair has <code>uncappedMeasuresValid: true</code>,
<code>dynamicProgramMeasuresValid: false</code>, <code>decisionValid: false</code>; the second has both measure flags
true and <code>decisionValid: false</code>. These per-pair diagnostics remain independent of map-matching
stage flags. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#track-quality-and-route-conformity">the recipe contract</a>
for timestamp encodings and bounded route-search semantics.</p>
<h2 id="isochrone-cell-outlines-and-rings">Isochrone cell outlines and rings</h2>
<p>For <code>GPUNetworkIsochrones.cellOutline</code>, a caller-supplied reached-cell table exposes
<code>table.status.count</code>, <code>overflow</code> and optional <code>candidateOverflow</code>. The full <code>table.status</code> is
forwarded to the nested outline as its counted-cell source, so either source loss flag reaches
<code>cellOutline.output.status.candidateOverflow</code> when that optional view is requested. Without
that outline candidate-loss view, its segment count is suppressed to zero instead of publishing
an apparently complete boundary. Local outline <code>overflow</code> and <code>requiredCount</code> still describe the
retained cell prefix; zero local overflow does not clear source loss.</p>
<p>Nested rings are suppressed on either cell-table loss or local outline segment overflow. Inspect
the rings' candidate-loss and complete evidence as well as final-capacity overflow; these are
separate conditions. A next complete submission clears source loss and lets outlines and rings
recover. Counts bound only the usable prefixes for the current submission. See the
<a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkisochrones">isochrone operator contract</a> for routing, units and capacities.</p>`};export{e as default};