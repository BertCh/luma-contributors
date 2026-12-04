var e={slug:`api/gpu-network/network-movement-coverage`,title:`Bounded network optimization and trajectory analysis`,html:`<h1 id="bounded-network-optimization-and-trajectory-analysis">Bounded network optimization and trajectory analysis</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>These graph contributors implement the supported modes below. They accept explicit packed views;
the application owns preparation, uploads, graph compilation, submission and optional readback.
No contributor creates a CPU numerical fallback or combines source batches implicitly. Build one
contributor per independently prepared batch when source partition boundaries must remain distinct.
All outputs are caller-owned. Graph scratch is transient and graph-owned.</p>
<table>
<thead>
<tr>
<th>Backlog</th>
<th>Contributor</th>
<th>Implemented contract</th>
<th>Limits and exclusions</th>
</tr>
</thead>
<tbody>
<tr>
<td>NW01</td>
<td><code>GPUNetworkPointRouting</code></td>
<td>Batched static paths between fractional positions on identified directed edges; legal incoming/outgoing turn states, per-turn penalties, same-edge forward travel, parallel-edge identity, edge predecessor provenance</td>
<td>Reference mode: 128 edges, 4096 explicit turns. Scalable mode: device binding and command-budget limits. Fractions retain the selected directed-edge state even at endpoints. Reverse direction requires a separate directed edge. Snapping, reverse-edge discovery, and arbitrary restriction history are caller preparation.</td>
</tr>
<tr>
<td>NW02</td>
<td><code>GPUNetworkFlow</code></td>
<td>Integral maximum flow, residual source cut, edge-aligned feasible flow, flow/cut equality certificate and optional path decomposition. Unit capacities provide edge-disjoint paths.</td>
<td>The reference solver accepts 128 nodes, 1024 original directed edges and total capacity at most 16,777,215. The parallel solver accepts up to 30 million nodes/edges and total capacity at most 4,294,967,295, subject to device binding and command-budget limits. Opt into <a href="#parallel-flow-path-decomposition">parallel path decomposition</a> separately. Explicit reverse residuals preserve antiparallel edges.</td>
</tr>
<tr>
<td>NW03</td>
<td><code>GPUNetworkFlow</code> with <code>costs</code>, <code>prepareGPUNetworkFlowDemands</code>, <a href="#gpunetworkcirculation"><code>GPUNetworkCirculation</code></a></td>
<td>Minimum-cost requested/maximum flow and balanced-demand preparation. The circulation contributor accepts signed costs and edge lower bounds and returns an exact signed 64-bit objective.</td>
<td><code>GPUNetworkFlow</code> accepts nonnegative original costs ≤32767. Circulation is a reference solver for ≤128 nodes, ≤1024 original edges, total upper capacity ≤16,777,215 and ≤256 committed iterations.</td>
</tr>
<tr>
<td>NW04</td>
<td><code>GPUNetworkLouvain</code></td>
<td>Sparse parallel weighted directed/undirected modularity, quotient coarsening, objective trace and convergence; legacy dense reference</td>
<td>See <a href="/luma-contributors/docs/api/gpu-network/louvain#parameters-and-limits">Louvain limits</a> for sparse addressing, per-binding storage, dense-reference and command-budget bounds. This is a modularity heuristic, never a global optimum certificate.</td>
</tr>
<tr>
<td>NW05</td>
<td><code>GPUNetworkFacilityOptimization</code>, <code>GPUCapacitatedPMedian</code></td>
<td>Exhaustive unsplit assignment, backup coverage and p-dispersion in <code>GPUNetworkFacilityOptimization</code>. Fractional transportation with a certified lower bound and opt-in whole-demand search with separate proof status in <code>GPUCapacitatedPMedian</code>.</td>
<td>Both accept at most 16 facilities and 64 demand rows. <code>GPUNetworkFacilityOptimization</code> has a 2^20 candidate cap. <code>GPUCapacitatedPMedian</code> has a 1,024 transportation arc cap and allows up to 16,384 whole-demand search steps.</td>
</tr>
<tr>
<td>NW06</td>
<td><code>GPUNetworkTimeRouting</code>, <code>prepareGPUNetworkRestrictionStates</code>, <a href="/luma-contributors/docs/api/gpu-network/operators#prepare-a-transit-timetable"><code>prepareGPUNetworkTransitFeed</code></a></td>
<td>FIFO costs, first-sample waiting, forbidden-sequence states and original-edge provenance, plus <a href="/luma-contributors/docs/api/gpu-network/operators#routes-with-departure-windows-or-timetables">departure windows and transit timetables</a>. The host helper packs caller-supplied trip and stop-time rows, dated service calendars and exceptions, overnight times, and exact frequencies.</td>
<td>GPU: ≤256 states, 4,096 transitions and 65,536 sweeps. FIFO piecewise mode allows 2–256 samples per transition. The feed helper uses whole seconds through 2^24 and permits zero-time same-stop transfers.</td>
</tr>
<tr>
<td>NW07</td>
<td><code>GPUNetworkRationalAccess</code></td>
<td>Congestion equalization with integral/fractional demand, fractional/absolute shift caps, unserved demand and explicit equilibrium gap</td>
<td>≤64 origins,32 facilities,4096 cycles; f32 demand total ≤2^24. Integral rounding stalls remain unconverged. Fractional conservation has f32 rounding tolerance.</td>
</tr>
<tr>
<td>RO-NW-08</td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#walk-access-and-egress-for-timetable-routes"><code>prepareGPUNetworkMultimodalTransfer</code>, <code>uploadGPUNetworkMultimodalTransfer</code>, <code>readGPUNetworkMultimodalJourney</code></a> with <code>GPUNetworkTimeRouting</code></td>
<td>Directed walking access and egress, explicit alight-to-board transfers with mode-change duration, timetable rides and an optional direct walk. Settled readback returns leg provenance, boarding waits and unreachable status.</td>
<td>One origin and one destination, 1–127 stops, up to 4,096 combined transitions and 65,536 sweeps. Whole seconds through <code>2^24</code>. Static walk costs and allowed transfers are caller-supplied.</td>
</tr>
<tr>
<td>MV01</td>
<td><code>GPUTrajectoryKalman</code>, <code>prepareGPUTrajectoryObservations</code></td>
<td>Isotropic or full correlated 4x4 Kalman/Joseph covariance and RTS smoothing; explicit WGS84 local-plane/bigint epoch preparation</td>
<td>Linear planar constant velocity; sequential per track, parallel across tracks. Local tangent projection is explicit and drops height/curvature, not an automatic CRS choice.</td>
</tr>
<tr>
<td>MV02</td>
<td><code>GPUTrajectoryRestriction</code></td>
<td>Rectangle/polygon-ring restriction, holes, open/closed/half-open endpoints, compact/merged intervals and analytic pairwise within-distance intervals</td>
<td>Planar linear interpolation; ≤128 polygon vertices, ≤256 slots/segment. Pairwise static query topology, ≤65536 slots/pair. Gaps/invalidity/capacity are explicit; no geodesic interpolation or general temporal SQL algebra.</td>
</tr>
<tr>
<td>MV03</td>
<td><code>GPUTrackSimilaritySearch</code></td>
<td>Admissible DTW/Fréchet/LCSS bounds, stable GPU survivor compaction, bounded DP scratch and exact threshold top-k with pair provenance</td>
<td>Explicit candidate index/pair batches; no implicit all-pairs/spatial-index construction. Top-k is among supplied threshold-matching pairs, not unseen trajectories. No densification or geographic metric.</td>
</tr>
</tbody>
</table>
<h2 id="completion-validity-and-provenance">Completion, validity and provenance</h2>
<p><code>GPUNetworkFlow.output.summary</code> has eight uint32 words: valid input, complete search, flow value,
unserved requested flow, augmentation count, cost as float32 bits, residual cut capacity, and cut
certificate. <code>complete=0</code> means the feasible flow is an incumbent. An incomplete positive unserved
amount does not prove infeasibility. <code>complete=1</code> means either the requested value was attained or
no residual source/sink path remains. Only <code>cutCertified=1</code> proves the reported maximum-flow value.
Minimum-cost optimality is conditional on valid/complete input and the supported nonnegative
original-cost model. Original-edge output order preserves capacities and provenance without
merging parallel or antiparallel edges.</p>
<p>The explicit/reference route uses one serial invocation and is construction-limited to 128 nodes,
1024 original edges and 65536 augmentations (default 1024). Its reviewed contract allowance names
all three serial axes at that kernel's invocation count; it does not apply to parallel kernels or
relax any constructor limit. Reaching the augmentation budget still publishes the feasible flow
and its existing incomplete/iteration-limit status.</p>
<p>The contributor captures compile-time counts, solver choices and nested input/output/status port
maps before validation. The GPU operation and CPU twin likewise capture counts and graph value
names before deferred execution. Later mutation of the caller's props cannot enlarge the reference
kernel or redirect its writes. Graph views and buffers keep their identities: callers still change
per-frame values by updating their contents, rather than replacing entries in a props object.</p>
<p>Point routing reports 0 for a complete query, 1 for invalid data and 2 for an iteration-limited
query. The query's <code>predecessorEdges</code> row preserves the winning route, including a legal cycle
when the source and destination are the same edge and the destination fraction is behind the
source fraction. For that returning route, the source entry records the final incoming edge.
To reconstruct it, begin at the destination, follow at least one predecessor, and stop on reaching
the source. Direct same-edge travel and unreachable labels retain <code>0xffffffff</code>; use the cost
and status to distinguish them. All other source entries retain the sentinel.
Time routing reports <code>[valid, converged, chosenTargetState, arrivalTimeBits]</code>. Only a valid
converged search can establish that an infinite distance is unreachable. Use the prepared
<code>originalEdges</code> array to map predecessor transitions back to the original directed edges.</p>
<p>The <a href="/luma-contributors/docs/api/gpu-network/louvain">Louvain guide</a> defines summary/trace layouts, completion status and the
differences between sparse parallel, dense reference and CPU execution. Compare objective and
partition invariants rather than label IDs. A budget-limited partition remains a heuristic incumbent.</p>
<p>Facility optimization reports <code>[valid, feasibleIncumbent, enumerationComplete, examinedCandidates]</code>.
When enumeration is complete, a feasible incumbent is the exhaustive optimum for the supplied f32
objective comparisons; no incumbent then certifies infeasibility for this bounded model. When
incomplete, neither conclusion follows. Objective is NaN without a feasible incumbent. Backup
coverage without <code>selectCount</code> first minimizes the facilities needed to cover every demand row,
then maximizes the demand with at least two covering facilities at that count. Supplying a count
instead fixes that count. P-dispersion maximizes the minimum selected pair distance and requires
symmetric costs and at least two facilities. Capacitated p-median assigns whole demand rows,
minimizing demand-weighted distance with individual capacity constraints. A facility's exact sum
of nonnegative float32 demand must be at most its float32 capacity. Assignments are published only
for capacitated p-median; other modes leave the assignment sentinel intact.</p>
<p>All modes enforce at most 16 facilities, 64 total demand rows and 1,048,576 total candidates
at construction. The candidate space is <code>2^facilityCount</code> for backup coverage and p-dispersion,
or <code>facilityCount^demandRows</code> for capacitated p-median. These bounds apply together: with one
facility, p-median accepts 64 demand rows and rejects 65 even though the candidate count is one.
<code>maximumCandidates</code> only shortens the examined prefix after these checks. It does not admit
a larger candidate space or more demand rows.</p>
<p>Candidates are scored independently in batches that reuse one score buffer. Each candidate
retains input row order for float32 objective sums. Capacity comparisons use a bounded integer
comparison near capacity or at extreme demand magnitudes. Hierarchical reductions select
the lowest original candidate index on objective ties, including ties across batches. A partial
<code>maximumCandidates</code> still examines exactly the original enumeration prefix; batch padding does
not count as examined work. Every encoding resets the cursor, incumbent and validation status.
The number of assignments remains exponential in demand count for capacitated p-median; batching
bounds scratch storage rather than changing the search complexity.</p>
<p>RAAM parameters are <code>[tau, rho, initialStep, minimumStep, halfLife, gapTolerance]</code>. Travel costs are
divided by tau, and supplies are multiplied by rho. To use global mean demand/supply normalization,
compute and supply rho explicitly. Inputs require positive finite supplies; unreachable costs are
positive infinity. Missing/negative costs are invalid. Nonintegral demand requires <code>demandMode: 'fractional'</code>. Demand conservation
is <code>sum(assignments[origin,*]) + unservedDemand[origin] = demand[origin]</code>. Scores are NaN for
unserved and zero-demand origins. Final scores use final loads rather than the preceding cycle's
loads; this deliberately avoids the stale final cost in the reference <code>iterate_raam</code> implementation.
The reported gap is maximum used-facility cost minus minimum reachable cost. Equilibrium status
does not hide unserved rows; inspect both outputs. <code>stepMode: 'fraction'</code> caps a fraction of each origin's demand; <code>'absolute'</code> caps a demand amount.
Integral mode floors equalizing shifts and uses round-to-even early inflow scaling. Fractional mode
retains continuous shifts and does not round early inflow scaling.</p>
<h2 id="trajectory-conventions">Trajectory conventions</h2>
<p>Kalman parameters are acceleration spectral density, positive measurement variance, nonnegative
initial velocity variance and maximum gap, where 0 means no limit. Process covariance is
<code>q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]</code>. A new segment starts with the first measured position and zero
velocity. Missing positions produce prediction-only steps after initialization; no state is
invented before the first measurement. Nonfinite timestamps or backward time produce invalid
estimates and reset initialization. Equal timestamps are supported as repeated measurements.
The raw observations, filtered outputs and optional smoothed outputs remain separate. For both
estimation and restriction, <code>trackOffsets</code> must form a complete nondecreasing partition: first offset zero,
last offset observation count, and every intermediate offset inside that range. Overlapping or
incomplete partitions are outside the input contract; outputs outside supplied track spans are not
implicitly initialized.</p>
<p>For host arrays, pass <code>storage: 'compact'</code> in the input to <code>computeTrajectoryKalmanOnCPU</code> to
enforce that partition. A single <code>[0]</code> offset represents zero tracks over zero observations. The
host function defaults to <code>storage: 'resident-capacity'</code>, which clamps offsets to the observation
count and leaves unowned rows zero.</p>
<p>State rows are <code>[x,y,vx,vy]</code>. Covariance rows are <code>[positionVariance,covariance,covariance,velocityVariance]</code>,
shared by the independent x and y axes. Status bits are reset=1, prediction-only=2, invalid=4,
RTS fallback=8. A singular or nonfinite backward solve, or a nonfinite backward correction,
retains both the filtered state and filtered covariance for that row and marks bit 8. The next
backward step consumes that retained row. Noise units must match coordinates and
relative seconds. Subtract a nearby epoch before converting timestamps to f32. Far from one epoch,
pass <code>timestamps</code> as <code>uint32x2</code> Int64 <code>(low, high)</code> words instead: each step is differenced exactly and
only then converted to f32, so 10 Hz samples stay 0.1 s apart however far they are from the epoch.
Set <code>timeUnitsPerSecond</code> (default 1, for example 1000 for epoch milliseconds) so the model keeps
running in seconds. Restriction word <code>timestamps</code> need a per-frame <code>timeOrigin</code> (<code>[low, high]</code> uint32):
<code>minimumTime</code>, <code>maximumTime</code> and the output intervals are f32 relative to it, so keep the origin
near the window. <code>maximumGap</code> is always in the timestamps' unit: relative seconds for f32 Kalman
<code>timestamps</code>, the word unit (for example milliseconds) for word times. 0 means no limit in both contributors.
Kalman and restriction also read the trajectory port (<code>timestamps</code>, <code>trackOffsets</code>) with an optional
<code>temporalContext</code>; Kalman then takes <code>timeUnitsPerSecond</code> from <code>context.unit</code>, for float32 <code>timestamps</code> too.
Both also take an optional <code>spatialContext</code> that resolves to planar coordinates (the default); a
longitude-latitude, grid or topology context throws at construction. Kalman and a restriction with
a distance predicate additionally need the native metric and reject <code>local-lambert-equal-area</code> frames.
The per-observation <code>status</code> words document every bit in <code>GPU_TRAJECTORY_KALMAN_STATUS</code> and
<code>GPU_TRAJECTORY_RESTRICTION_STATUS</code>.</p>
<p>Restriction parameters are <code>[minTime,maxTime,minX,minY,maxX,maxY,maxGap]</code> (<code>maxGap</code> 0 means no limit). Nonstationary segments
need strictly increasing timestamps; equal-time equal-position rows are singletons. Crossing
intervals preserve their original segment row, so adjacent endpoints can appear in both rows.
Status bits are interval=1, singleton=2, invalid=4, unsupported gap=8, full temporal support inside=16,
temporal support=32. Per-track relationships are <code>[ever,always,supportRows,unknownRows]</code> with
<code>0xffffffff</code> for unknown. Zero common temporal support gives unknown for both predicates.
A known inside witness establishes ever=true despite other unknown rows; a known outside witness
establishes always=false. Unknown gaps are never treated as straight-line observations.</p>
<p>Similarity search returns evaluated distance, endpoint lower bound, threshold match and status.
Status 0 means the existing dynamic program ran, 1 means safely pruned, 2 means invalid input and
4 means dynamic-program capacity exhaustion and 8 means survivor-capacity exhaustion. Pruned distances are NaN. The lower bound is the
maximum of first/last endpoint distances: every admissible DTW or Fréchet coupling includes both
endpoints, including with a band. A conservative f32 margin retains threshold-neighbor cases.
Band-disconnected DTW results can be infinity with evaluated status and match=false. LCSS instead accepts a minimum normalized similarity threshold and reports <code>similarity</code> and
<code>upperBound</code>. Every matched element must have at least one eligible counterpart, so the minimum
of eligible-element counts divided by the shorter track length bounds normalized LCSS from above.
The bound considers tolerance and ignores the band conservatively, and costs O(n*m); it saves dynamic-program work and
scratch for rejected pairs. An exclusive GPU prefix scan compacts surviving pairs in original order;
<code>survivorCapacity</code> bounds the dynamic-program dispatch/scratch. Overflow pairs have status 8 and NaN,
never a false nonmatch. Optional <code>survivorSummary</code> is <code>[required,evaluated,overflow]</code>.
<code>topK</code> returns original pair row IDs ordered by distance (or descending LCSS), then row ID for ties.
<code>topKSummary</code> is <code>[written,complete]</code> per query; invalid/overflow pairs make that query incomplete.
The supplied pair arrays are the candidate index and stable provenance; batching is explicit.</p>
<h2 id="evidence-and-remaining-gates">Evidence and remaining gates</h2>
<p>The independent generator is
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-coverage.py"><code>network-movement-coverage.py</code></a>,
with committed
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-coverage.json"><code>network-movement-coverage.json</code></a>.
It pins NetworkX 3.5 and NumPy 2.2.6. Network flow and modularity fixtures call NetworkX directly;
Kalman fixtures are independent dense matrix compositions, not MovingPandas calls. Tests also
check conservation, reverse residual cancellation, self-loops, a greedy-allocation counterexample,
iteration exhaustion, missing measurements, covariance symmetry, gaps, zero support, threshold
ties, and mutable input updates. Node tests audit shader parsing, reserved identifiers and the
portable eight-storage-binding limit.</p>
<p>The selected RAAM source is
<a href="https://github.com/pysal/access/blob/v1.1.9/access/raam.py"><code>access</code> v1.1.9 <code>raam.py</code></a>;
the implementation here is independent and exposes final-load and convergence semantics explicitly.
The additional <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-advanced.py">advanced generator</a>
calls MovingPandas 0.22.4/StoneSoup 1.8 smoothing and polygon clipping, tslearn 0.6.4 Euclidean-cost
DTW/LCSS, similaritymeasures 1.3.0 Fréchet, access 1.1.9 RAAM, and spopt 0.7.0/PuLP 3.3.0 CBC facility models directly. It also includes an
independent full-covariance NumPy solve, pyproj ECEF projection, and NetworkX virtual-split/time-expanded
routing equivalents. A separate <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-postgres.py">server generator</a>
executes PostgreSQL 16.6, PostGIS 3.5.3, pgRouting 3.8.0 and MobilityDB 1.2.1 directly.
Its <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-postgres.json">saved results</a>
cover directed fractional same-edge, parallel-edge and unreachable routes; polygon holes;
all four time endpoint policies; continuous encounter intervals; and absent common support.
SQL NULL unreachable costs map to infinity, and NULL temporal relationships map to <code>0xffffffff</code>.
The crossing fixture exposes a MobilityDB 1.2.1 difference: <code>aDwithin</code> returns true while
<code>always_eq(tDwithin(first, second, 1), true)</code> returns false. The GPU's full-common-support
always semantics match the latter. Both raw server results are preserved; blanket compatibility
with <code>aDwithin</code> is not claimed. Valhalla parity and broad-device coverage remain untested.</p>
<p>The isolated native reference stack used the official PostgreSQL 16.6 and PostGIS 3.5.3 source
archives, pgRouting tag <code>v3.8.0</code>, and MobilityDB tag <code>v1.2.1</code>. PostgreSQL configured with
<code>--without-readline --without-icu --without-zlib</code>; PostGIS omitted raster, topology, protobuf
and address standardizer. GEOS 3.14.1, PROJ 9.9.0, JSON-C 0.18 and GSL 2.7 came from an
existing isolated environment, with Boost 1.87 headers for pgRouting. Core PostGIS library,
control and new-install SQL targets avoided an unrelated raster upgrade-script generation
failure. On macOS, pgRouting's installed <code>.so</code> bundle needed a <code>.dylib</code> symlink for PostgreSQL's
loader. No reference algorithm source was changed. The local socket-only stack peaked at
505 MB and was removed after fixture capture. Reproduction needs these extensions installed;
the generator accepts <code>--psql</code> and standard <code>PGHOST</code>, <code>PGPORT</code>, <code>PGDATABASE</code>, <code>PGUSER</code> settings.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-benchmark.json">benchmark fixture</a>
records 30 workloads on Apple Metal3 WebGPU, including all nine contributors and 4096 trajectory
pairs. Upload/preparation, compilation, first execution, three warm executions and readback are
separate. Full-survivor 4096-pair Fréchet took median 5.2 ms; 205 survivors took 1.1 ms with bounded
scratch. This selectivity comparison is not a CPU speedup claim. Dense Louvain at 32 vertices took
28.9 ms and remains a correctness-oriented bounded solver. See the
<a href="/luma-contributors/docs/api/gpu-network/network-movement-benchmarks">measurement notes</a> for workload-specific limits.</p>
<h2 id="advanced-input-and-output-layouts">Advanced input and output layouts</h2>
<p>For piecewise routing set <code>costModel: 'piecewise-arrival'</code> and <code>samplesPerTransition >= 2</code>.
Each transition has a fixed-width sequence of <code>[departure,arrival]</code> pairs. Departure samples must
strictly increase, arrival samples must not decrease, and arrival must be at least departure.
The earliest label before the first sample waits until that sample; inside the sampled domain,
arrival is linearly interpolated; after the last sample, the final travel duration remains constant.
<code>waitingPolicy: 'wait-until-first-sample'</code> makes that behavior explicit. The entire cost curve is FIFO,
so later labels cannot improve a state and the earliest-label relaxation is sound.</p>
<p><code>prepareGPUNetworkFlowDemands</code> takes balanced integer net demands (positive=inflow, negative=supply),
adds zero-cost super-source/sink arcs and returns explicit upload arrays. The first <code>originalEdgeCount</code>
flow outputs retain original-edge provenance. Optional <code>exactCost</code> contains <code>[low32,high32]</code> with no
integer rounding inside the documented capacity/cost envelope.
The adapter returns <code>solver: 'reference' | 'parallel'</code>; forward it with the expanded arrays to the
contributor. The default <code>solver: 'auto'</code> chooses reference only when the expanded problem has at
most 128 vertices, 1024 edges and total capacity 16,777,215, including both super arcs. Thus 126
input vertices can use reference; 127 require parallel. Explicit <code>solver: 'reference'</code> enforces
those expanded limits, and <code>'parallel'</code> opts in even for small inputs. Parallel expanded shape is
bounded at 30 million vertices/edges and total capacity 4,294,967,295; device bindings and command
budgets still apply at contributor construction. Original costs must be nonnegative integers no
larger than 32767 for reference or <code>min(32767, floor(2147483646 / expandedNodeCount))</code> for parallel.</p>
<p>Optional <code>GPUNetworkFlow.output.paths</code> decomposes the <strong>final feasible flow</strong>, including after
reverse cancellation, into simple source-to-sink paths with integral volumes. The path capacity
is <code>paths.volumes.length</code>. By default, the reference decomposer accepts at most 128 expanded
vertices and 1024 expanded edges, including super arcs, and a capacity from 1 to 1024 with either
flow solver. Set <a href="#parallel-flow-path-decomposition"><code>pathDecomposition</code></a> to opt into the
parallel decomposer.
Allocate <code>lengths</code> with that capacity, <code>edgeRows</code> with <code>capacity * (nodeCount - 1)</code> words, and
each <code>status</code> field (including <code>status.count</code>) with one word, all in distinct uint32 buffers. Each path occupies
<code>nodeCount - 1</code> edge slots; only its first <code>lengths[row]</code> slots are used. Unused edge slots are
<code>0xffffffff</code>; unused lengths and volumes are zero. Edge rows refer to the expanded input edge
list, so retain rows below <code>originalEdgeCount</code> to recover the original demand paths. Paths
retain their supply/demand endpoints via the adjacent super arcs. Circulating flow is omitted.</p>
<p>The reference tie rule applies to a fixed final flow. Repeatedly run breadth-first search over
positive remaining flow, visiting queued vertices in FIFO order and each vertex's outgoing edges
in ascending input row order. Keep the first predecessor, emit the discovered path with
its bottleneck volume, subtract that volume and repeat. Thus the unit diamond emits both paths
with volume 1; where two branches merge and split again, the earliest source branch is paired
with the earliest sink branch. Equal-cost solvers can allocate different final edge flows; the
tie rule does not promise the same decomposition when their final edge flows differ.
Breadth-first order matters when capacity drops paths: with unit edges <code>0→1</code>, <code>1→2</code>, <code>0→2</code>
in that input order and a request of two units, capacity 1 retains edge row <code>[2]</code> (length 1,
volume 1), with <code>requiredCount = 2</code> and <code>overflow = 1</code>. An edge-ordered depth-first walk would
retain <code>[0,1]</code> instead and does not implement this tie rule.</p>
<p><code>paths.status.requiredCount</code> counts extracted paths before capacity truncation.
<code>paths.status.count = min(requiredCount, capacity)</code>, and <code>overflow = 1</code> when paths were dropped.
Counting continues after the output fills. The count is exact when decomposition finishes and a
lower bound when its own budget runs out. The optional one-word <code>status.iterationCount</code> in the GPU
contributor and both graph operations equals <code>requiredCount</code>. The required
<code>invalidCount</code>, <code>converged</code> and <code>iterationLimitReached</code> fields propagate the solver's status:
an exhausted augmentation/phase/search budget publishes the partial feasible paths with
<code>converged = 0</code>, <code>iterationLimitReached = 1</code>. Path capacity loss sets <code>overflow</code> independently
of convergence. A solved infeasible request can converge with fewer paths than requested;
check <code>summary.unserved</code> as well. Zero demand produces a complete empty decomposition even
with a zero augmentation budget. Invalid problems publish no paths and <code>invalidCount = 1</code>.
Every encoding clears all path slots and status words before publishing the current result.</p>
<p>Both graph operations use <code>pathCapacity</code> together with the same <code>output.paths</code> port map.
The pure <code>computeNetworkFlowOnCPU</code> enables the matching <code>result.paths</code> with <code>pathCapacity</code>.
Both operations accept <code>edgeCount = 0</code>, matching the contributor and pure CPU solver; <code>flow</code>
then has zero rows. For two distinct vertices, no edges and a request of one unit, the solve
converges with value 0 and unserved demand 1. Optional paths have <code>status.count = 0</code>, zero
lengths and volumes, <code>0xffffffff</code> edge padding, <code>requiredCount = 0</code> and <code>overflow = 0</code>.
An unmet request after residual exhaustion is complete, so <code>iterationLimitReached = 0</code>.
All explicit solver budgets retain their solver-specific meaning: <code>maximumAugmentations</code> binds
reference and costed successive-shortest-path; <code>maximumRelabels</code> binds uncosted parallel flow;
<code>maximumCostPhases</code> binds primal-dual. <code>maximumRelaxationRounds</code> binds parallel searches.
Reference decomposition exhausts the incumbent in at most one path per expanded edge. Parallel
decomposition has its own extraction and search budgets. Path capacity truncates published rows
independently of the solve and the decomposition budgets.
On both backends, each uncosted/primal-dual phase recomputes sink-rooted labels, performs
bounded forward discharges, and returns stranded excess before committing the feasible flow.
Returned source excess is available to the next phase. For the demand-2 diamond with
capacities <code>[2,2,1,1]</code>, one phase sends one unit and reports an incomplete incumbent; two phases
send both units and converge. Either branch can carry the first unit under GPU atomic ordering.
<code>maximumRelaxationRounds</code> separately bounds the sink-rooted search, forward discharge, excess
return and final source-rooted cut search, including an unchanged sweep to certify each search.
Serving a finite request still converges when the final cut search exhausts its budget;
<code>summary.cutCertified</code> stays zero in that case.</p>
<p><code>solver: 'reference'</code> rejects <code>maximumRelabels</code>, <code>maximumRelaxationRounds</code>, <code>maximumCostPhases</code>
and <code>mode</code> in the contributor, both operation constructors and the pure CPU entry point.
Errors identify the contributor/function ID and incompatible prop. When paths are enabled, supply
all <code>output.paths</code> columns and its <code>status</code> object with every required field listed above. Missing
fields produce ID-prefixed errors naming the full path (for example, <code>output.paths.status</code> or
<code>output.paths.volumes</code>).</p>
<p>Point routing accepts optional <code>turnPenalties: float32[turnCount]</code>, aligned with its allowed
<code>turns: uint32x2[turnCount]</code>. Keep <code>costs</code> as the separate base-edge costs. Omitting penalties
retains zero-penalty routing. Every penalty must be finite and nonnegative; invalid contents set
per-query status 1. Traversing a turn pays its penalty plus the following edge cost. Entering a
partial destination pays the full penalty plus only <code>targetFraction * destinationBaseCost</code>.
For two incoming edges with base cost 2, source fraction 0.5, and penalties 7 and 1 into a base-cost
10 destination at fraction 0.25, the query costs are 10.5 and 4.5. This applies to both GPU modes,
the graph operation and the CPU twin.
Negative or non-finite base costs close individual edges. Turns touching closed edges are skipped;
a query with a closed source or destination has status 1, while queries between open edges remain
usable. Both forms publish the cost-attaining parent of the partial destination, including when
large full-edge costs round competing parents to a tie. An explicit CPU <code>maximumRelaxations</code>
binds the solve: reference counts turn scans, scalable counts rounds of up to 64 synchronous hops.
Status 2 reports exhaustion; a zero budget retains direct same-edge travel and leaves every parent
unset. Without an explicit budget the CPU solve continues to a fixpoint.</p>
<p><code>prepareGPUNetworkPointRoutingTurns({offsets, neighbors, weights, costs, overflow})</code> adapts explicit
read-back arrays from <code>GPUNetworkLineGraph</code> to <code>{turns, turnPenalties}</code> for upload. Pass the line
graph's overflow word: incomplete graphs throw. The adapter reads only active CSR slots, omits
closed arcs (<code>weights=-1</code>), and separates each full arc weight into its following base cost and
penalty. Prefer requesting the producer's optional <code>output.turnPenalties: float32[arcCapacity]</code>
and passing that read-back column as the adapter's optional <code>turnPenalties</code> input: it preserves
small turn costs before adding a large base-edge cost. Without it, subtraction is a fallback and
the recovered penalty retains only the precision of the supplied float32 arc weight. This
host helper performs no implicit submission or readback; applications can also prepare pair and
penalty arrays directly.</p>
<p>For full Kalman covariance set <code>covarianceMode: 'full'</code>; parameters are
<code>[qxx,qxy,qyy,rxx,rxy,ryy,vxx,vxy,vyy,maxGap]</code>. Process/velocity covariance must be positive semidefinite;
measurement covariance must be positive definite. Covariance outputs contain <strong>four float32x4 rows
per observation</strong>, the column-major 4x4 covariance in <code>[x,y,vx,vy]</code> state order. Full RTS uses a pivoted
4x4 inverse. A singular or nonfinite backward solve, or a nonfinite correction, sets RTS
fallback bit 8 and retains both the filtered state and filtered covariance for that row. The
next backward step consumes that retained row.
<code>prepareGPUTrajectoryObservations</code> transforms WGS84 longitude/latitude through ellipsoidal ECEF
into an explicit local east/north plane and subtracts a bigint epoch before float32 conversion.
Its <code>spatialContext</code> describes planar meters; <code>projection.origin</code> is a captured longitude/latitude
degree tuple. It performs no filtering or GPU readback.</p>
<p>The two time columns have different metadata and are alternative Kalman <code>timestamps</code> bindings:</p>
<table>
<thead>
<tr>
<th>Prepared column</th>
<th>Graph format and binding</th>
<th>Unit and absolute origin</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>times</code></td>
<td>scalar <code>float32</code>, bind as Kalman <code>timestamps</code></td>
<td>Elapsed <strong>seconds</strong>; <code>timesMetadata</code> retains exact <code>epochTicks</code> and <code>epochUnitsPerSecond</code></td>
</tr>
<tr>
<td><code>timeWords</code></td>
<td><code>uint32x2</code>, bind as Kalman <code>timestamps</code></td>
<td>Absolute source ticks in signed Int64 <code>(low, high)</code> words; <code>timeWordsTemporalContext</code> describes the source tick unit</td>
</tr>
</tbody>
</table>
<p>For source timestamps <code>[1000500n, 1001500n]</code>, choose <code>epoch: 1000500n</code> and
<code>unitsPerSecond: 1000n</code>. Preparation gives <code>times = [0, 1]</code> and
<code>timeWords = [1000500, 0, 1001500, 0]</code>. The exact origin is 1,000.5 seconds.
Rounding it to integer second 1,000 loses half a second: adding elapsed <code>[0,1]</code> would recover
<code>[1000,1001]</code> rather than <code>[1000.5,1001.5]</code> seconds. Therefore <code>timesTemporalContext</code> is undefined
for this epoch; preserve <code>timesMetadata</code> rather than inventing an integer-second epoch.</p>
<p>After explicitly importing the arrays, use either binding (with the other required Kalman props):</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareGPUTrajectoryObservations} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGPUTrajectoryObservations</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  longitudeLatitude: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], timestamps: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000500</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1001500</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  epoch: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000500</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, unitsPerSecond: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Pass views of the explicitly uploaded prepared.times and prepared.timeWords arrays.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getPreparedKalmanTimeBindings</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  elapsedTimesView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  absoluteTimeWordsView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elapsedTimeBinding</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {timestamps: elapsedTimesView}; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// seconds; default tick rate 1</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> absoluteTimeBinding</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps: absoluteTimeWordsView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    temporalContext: prepared.timeWordsTemporalContext, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// int64-words, millisecond, Unix epoch</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timeUnitsPerSecond: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {elapsedTimeBinding, absoluteTimeBinding, elapsedMetadata: prepared.timesMetadata};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Word context is available for 1, 1,000, 1,000,000 or 1,000,000,000 ticks/second; for other rates
bind words with the explicit <code>timeUnitsPerSecond</code>. Do not apply the source millisecond rate to
the elapsed-seconds column. Process noise and velocity retain per-second units; <code>maximumGap</code>
uses the selected timestamp column's unit.</p>
<p>For polygons, append flattened ring coordinates after the seven restriction parameters and set
<code>polygonRingVertexCounts</code>. Rings close implicitly; even-odd parity supports holes regardless of ring
orientation. Valid simple rings are caller-owned topology. A point is on the polygon boundary only
when its exact orientation against an edge is zero inside the edge's bounding box, the same exact
predicate <code>GPUZoneEvents</code> uses; there is no tolerance band, so a fix 5 cm from a 100 km edge is
strictly inside or outside. A point where the segment crosses an edge, and a piece of the segment
that runs along an edge, are on the boundary by construction and follow <code>geometryBoundary</code>. Whether
a segment meets an edge is decided from the exact sides of the two fixes against the edge and of the
edge's two ends against the segment, so a segment that passes a vertex without touching it reports
nothing and one that runs through a vertex reports one touch. Only the position of a crossing that
exists is f32, so interval end times carry f32 rounding. The two
contributors still differ for a fix exactly on the boundary: here <code>geometryBoundary</code> decides,
while <code>GPUZoneEvents</code> breaks the tie by its perturbation rule. <code>timeBoundary</code> selects closed, open, left-closed or right-closed;
<code>geometryBoundary</code> selects closed/open. Status adds start-open=64,end-open=128,capacity-exceeded=256.
<code>intervalsPerSegment</code> controls fixed output slots. Absent slots contain NaN/zero status. Relationships
are computed from all classified support even if interval slots overflow.</p>
<p>Optional compact outputs retain interval positions and <code>[firstSourceRow,lastSourceRow]</code> provenance.
<code>mergeIntervals</code> unions connected intervals across segments of the same track, preserving open joints
and track boundaries. <code>compactSummary</code> reports <code>[required,written,overflow]</code>; when source slots already
overflowed, required is a lower bound and overflow includes the number of truncated source segments.
Compaction/union is a bounded sequential GPU stream, not an implicit CPU filter.</p>
<p>For temporal within-distance predicates set <code>pairwiseTracks</code> to explicit track-ID pairs and
<code>intervalsPerPair</code> to output capacity; parameters[2] becomes maximum distance. Output rows are
pair-major compact interval slots and relationships are per pair. The kernel analytically solves
squared relative distance on each overlapping linear segment; output positions belong to the first
track. Repeated segment endpoints may appear in adjacent intervals. Zero common support is unknown;
unsupported gap interiors are unknown, never bridged. This is planar within-distance (distance zero
also supports equality), not the full set of MobilityDB temporal predicates.</p>
<p><code>addTrackQualityRecipe</code> defaults to <code>speedOutlierMode: 'point-centred'</code> for bit 4 (<code>excessiveSpeed</code>).
An interior fix is flagged when both adjacent steps fail the speed test. An endpoint is flagged when
its only step fails and the next step inward is absent or passes. Both endpoints of a fast two-fix
track are flagged because that one step cannot distinguish between them. A one-fix track has no
speed flag. Two consecutive interior fixes displaced together can both escape detection in a single
pass if the step between them passes.</p>
<p>Set <code>speedOutlierMode: 'step'</code> to audit arriving segments. Each failing step flags its destination,
including the recovery fix after an isolated outlier. The first row has no arriving step. The
recipe accepts <code>'point-centred'</code> and <code>'step'</code> and rejects other mode values at construction.
Omitting the mode can change speed flags and per-track counts for callers that relied on the
previous step default.</p>
<h3 id="decoded-arrow-tracks">Decoded Arrow tracks</h3>
<p><code>prepareTrajectoryObservationsFromArrow</code> packs named columns from a decoded Apache Arrow
<code>Table</code> on the host. Request Arrow output from loaders.gl with <code>csv.shape: 'arrow'</code> or
<code>parquet.shape: 'arrow'</code>. If the loader wraps the table, pass its <code>data</code> field. For decimal
nanosecond ticks in CSV, keep the column as text with <code>csv.dynamicTyping: false</code> and set
<code>timestampUnit: 'nanosecond'</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Table} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareTrajectoryObservationsFromArrow} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> packTracks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">decodedTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareTrajectoryObservationsFromArrow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    table: decodedTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    trackIdColumn: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vehicle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    longitudeColumn: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lon'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    latitudeColumn: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lat'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestampColumn: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fix_time'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestampUnit: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nanosecond'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">120</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Arrow Timestamp columns supply their own unit, and Arrow Date columns normalize to milliseconds.
If you supply <code>timestampUnit</code> for either, it must agree with that unit. Localize timezone-free
Arrow timestamps upstream, or set <code>assumeNaiveTimestampsAreUTC: true</code> when they already represent
UTC wall-clock time. Integer columns, safe integer numbers and decimal integer text require an
explicit <code>timestampUnit</code>. Ticks and any explicit <code>epoch</code> must fit signed Int64, in seconds,
milliseconds, microseconds or nanoseconds. A physical Arrow Null timestamp column defaults to
milliseconds when the unit is omitted. Decode calendar text and file formats upstream.</p>
<p>Track IDs retain their decoded string, number or bigint values, including dictionary labels.
Numeric IDs stored as numbers must be safe integers. Tracks sort by ascending ID, with Unicode
code point order for text. Within each track, rows sort by exact signed timestamp, with ties in
source order. Singletons are retained. Rows with a null or blank required cell are omitted and
counted in <code>status.invalidCount</code>. Malformed dictionary indices and invalid values in otherwise
retained rows are rejected with their source row and column role.
<code>trackOffsets</code> has one terminal offset equal to the packed row count. An empty output has offsets
<code>[0]</code>. <code>sourceRows[packedRow]</code> gives the zero-based source row across all record batches.</p>
<p>Supply finite WGS84 degree coordinates and a local <code>[longitude, latitude]</code> origin. Arrow Decimal
coordinates convert to binary64 before projection. <code>positions</code> contains float32 east/north metres
on the origin's tangent plane at height zero. The table can have at most 2,147,483,647 source rows,
and each used validity bitmap's exclusive end (chunk offset plus row count) has the same limit.
The caller owns the upload and must meet the selected consumer's capacity and device limits.</p>
<p>Upload <code>positions</code>, <code>trackOffsets</code> and <code>timeWords</code> as <code>float32x2</code>, <code>uint32</code> and <code>uint32x2</code> views.
<code>timeWords</code> contains absolute Unix ticks as signed Int64 <code>(low, high)</code> words. For word-time
cleaning, bind it as <code>timestamps</code> and pass <code>timeWordsTemporalContext</code> as <code>temporalContext</code>.
<code>GPUTrajectorySplit</code> and its CPU and GPU operation forms compare the integer gap exactly against
the packed float32 <code>maximumGap</code> in source ticks. A positive threshold splits only when the gap
is strictly greater. Zero disables gap splitting. Use <code>sourceRows</code> to translate the cleaning
result's packed row indices back to the table.</p>
<p>For <code>GPUMapMatching</code>, pass <code>positions</code>, <code>trackOffsets</code> and <code>spatialContext</code>, with road nodes in
the same east/north metre frame and origin. Skip map matching when no observations are retained.
<code>times</code> is approximate float32 elapsed seconds relative to <code>epoch</code>, which defaults to the
earliest retained tick or zero for an empty result. Keep <code>timesMetadata</code> to preserve the exact
origin when it falls within a second.</p>
<h2 id="directed-edge-position-routing-example">Directed edge-position routing example</h2>
<p>{/* lens:GPUNetworkPointRouting */}</p>
<p><a href="/luma-contributors/fn/network-point-routing">View Point routing with turns (graph)</a></p>
<p>The three queries show same-edge partial travel, a route through two legal turns, and an
unreachable reverse journey. Inspect the costs alongside completion status and edge predecessors.</p>
<h2 id="gpuvehiclerelocation"><code>GPUVehicleRelocation</code></h2>
<p>Apply at most one capacity-feasible customer relocation between supplied vehicle tours. This
reference pass considers every inter-vehicle insertion gap, applies the greatest strict decrease
in directed fleet cost and breaks exact ties by the smallest candidate key. It starts from a
feasible fleet and preserves all customers and total load. Fleet initialization, larger move
neighborhoods and fleet-wide optimality are outside this contract.</p>
<h3 id="gpuvehiclerelocation-parameters"><code>GPUVehicleRelocation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>. Add a compact <code>GPUNetworkCostMatrix</code> and
feed its <code>result</code> to <code>GPUVehicleRelocation</code> in the same graph. Pass identical, identically ordered
start and target axes with <code>startsPerRow: 1</code> and no <code>startRows</code>. Use zero seed costs for travel-only
distances. The pass transposes the physical lookup for <code>target-to-start</code>. It reads the matrix values
after any upstream cutoff and treats negative and nonfinite values as impassable. When supplied,
<code>matrix.converged</code> and <code>matrix.sourceComplete</code> must each contain one. Supply <code>converged</code> when a
bounded search produces the matrix. If the producer only publishes <code>iterationLimitReached</code>,
check that it contains zero before using the result.</p>
<p><code>matrix.rowCount</code> is 2–64, including the shared depot at row zero. Write each customer row from 1
through <code>matrix.rowCount - 1</code> exactly once into <code>customerRows</code>, concatenated in vehicle order.
<code>routeOffsets</code> has <code>vehicleCapacities.length + 1</code> rows, begins at zero and ends at the customer
count. <code>vehicleCapacities</code> has 1–16 rows. Each <code>customerDemands</code> row is indexed by the matrix row
minus one. Both quantities are <code>uint32</code> in the same units. Each nonempty route includes an
implicit departure from and return to the depot. Equal adjacent offsets describe an empty tour
with zero cost.</p>
<p>Use packed caller-owned output views with these lengths. Output byte ranges must be disjoint
from inputs and other outputs. Outputs written in the same dispatch require disjoint aligned
binding ranges.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Type and length</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>customerRows</code></td>
<td><code>uint32</code>, customer count</td>
<td>Updated customer permutation.</td>
</tr>
<tr>
<td><code>routeOffsets</code></td>
<td><code>uint32</code>, vehicle count + 1</td>
<td>Updated vehicle intervals in <code>customerRows</code>.</td>
</tr>
<tr>
<td><code>routeLoads</code></td>
<td><code>uint32</code>, vehicle count</td>
<td>Exact loads after the pass.</td>
</tr>
<tr>
<td><code>cost</code></td>
<td><code>float32</code>, 1</td>
<td>Directed fleet cost rounded once.</td>
</tr>
<tr>
<td><code>selectedMove</code></td>
<td><code>uint32</code>, 1</td>
<td>Winning key or <code>0xffffffff</code> if no move was applied.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code>, 1</td>
<td>One for a valid output fleet, including a retained seed.</td>
</tr>
<tr>
<td><code>candidateDelta</code></td>
<td><code>float32</code>, customer count × (customer count + vehicle count)</td>
<td>Cost change rounded once. Infeasible slots contain <code>+Infinity</code>.</td>
</tr>
<tr>
<td><code>candidateValidity</code></td>
<td><code>uint32</code>, same shape as <code>candidateDelta</code></td>
<td>One for a move to a different vehicle with capacity and passable new arcs.</td>
</tr>
<tr>
<td><code>status.complete</code>, <code>status.code</code></td>
<td><code>uint32</code>, 1 each</td>
<td>Completion certificate and named code.</td>
</tr>
</tbody>
</table>
<p>For each source position in the original concatenation, enumerate gaps in vehicle order, from
before the first customer through after the last. An empty tour has one gap. Compute the key as
<code>sourcePosition * (customerCount + vehicleCount) + routeOffsets[destinationVehicle] + destinationVehicle + gap</code>,
where <code>gap</code> is local to the destination vehicle and <code>routeOffsets</code> holds the input offsets.
The pass adds the arc reconnecting the source and the two arcs inserting into the destination,
then subtracts the two broken source arcs and the broken destination arc. An empty tour has no
depot-to-depot charge.</p>
<p>Nine little-endian words encode exact signed sums of supplied binary32 arcs in units of
2^-149. A fixed-fan-in reduction chooses the most negative exact delta. Cost and delta publication
uses the same magnitude-rounding fragment for ties to even and can overflow to infinity while
validity remains one. The rounded fleet cost can stay the same after a strict improvement. Use
<code>selectedMove</code>, <code>candidateValidity</code> and <code>candidateDelta</code> to interpret the result. A successful
pass with <code>selectedMove = 0xffffffff</code> and <code>status.complete = 1</code> assessed the entire neighborhood
and retained the seed.</p>
<p>A rejected seed sets <code>validity</code> and <code>status.complete</code> to zero. It publishes <code>+Infinity</code> in
<code>cost</code> and every <code>candidateDelta</code>, zero in <code>candidateValidity</code>, and <code>0xffffffff</code> in <code>customerRows</code>,
<code>routeOffsets</code>, <code>routeLoads</code> and <code>selectedMove</code>. <code>status.code</code> gives the first diagnosed failure.</p>
<table>
<thead>
<tr>
<th><code>GPUVehicleRelocationCode</code></th>
<th>Value</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>Success</code></td>
<td>0</td>
<td>Completed the pass.</td>
</tr>
<tr>
<td><code>MatrixIncomplete</code></td>
<td>1</td>
<td>A supplied matrix certificate differed from one.</td>
</tr>
<tr>
<td><code>InvalidMatrixAxes</code></td>
<td>2</td>
<td>The axes disagreed or contained the missing-node sentinel.</td>
</tr>
<tr>
<td><code>InvalidTours</code></td>
<td>3</td>
<td>Malformed offsets or a missing, duplicate, depot or out-of-range customer.</td>
</tr>
<tr>
<td><code>CapacityExceeded</code></td>
<td>4</td>
<td>A supplied tour exceeded its capacity.</td>
</tr>
<tr>
<td><code>UnreachableTour</code></td>
<td>5</td>
<td>A supplied tour used an impassable leg, including its departure or return.</td>
</tr>
</tbody>
</table>
<p>Construction fixes both counts, the physical matrix orientation and which optional matrix views
are present. Buffer contents may change between submissions. The maximum shape has 4,977 candidate
slots, a 212,480-byte record binding, a 924-byte seed binding and ten command nodes. Scoring
requires eight storage bindings. A second pass can consume the new tours through a second
contributor with separate destinations.</p>
<h3 id="exact-small-comparison">Exact small comparison</h3>
<p>The binary64 test oracle rebuilds each candidate's full directed tours and independently
enumerates every customer permutation and labelled partition of the four-customer fixture.
For capacities <code>[3, 2]</code>, the expected cost changes from 30 to 21, equal to the enumerated optimum
of 21. A seed with both vehicles full at capacities <code>[2, 2]</code> has no capacity-feasible inter-vehicle
relocation. Its expected cost remains 35 against the same optimum of 21, a 66.7% gap.
Whole-fleet subtraction in binary64 is used only for fixtures whose arithmetic preserves the
ranking. A separate hand-derived extreme fixture expects a delta of −1 and key 2, although both
totals round to 2^55 even in binary64.</p>
<p>{/* lens:GPUVehicleRelocation */}</p>
<h2 id="gpunetworkdeltasteppingrouting"><code>GPUNetworkDeltaSteppingRouting</code></h2>
<p>Runs an independent bounded one-to-all search per source over explicitly sized directed CSR.
The weighted <code>GPUNetworkTraversalAdapter</code> can borrow caller views by identity. Keep the views
and buffers alive for the graph, and update their contents between submissions to change the
CSR, source IDs or delta without changing the view shapes. Duplicate sources are allowed. If
starting with a status-bearing noding result, use a status-aware handoff to establish a
complete, explicitly sized topology before passing it to this contributor.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkDeltaSteppingRouting,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkTraversalAdapter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUNetworkDeltaSteppingRoutingParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkDeltaSteppingRoutingProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> RoutingProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkDeltaSteppingRoutingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> csr</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> RoutingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'topology'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sources</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> RoutingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sources'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> RoutingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkTraversalAdapter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'csr'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, topology: csr});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(topology);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> delta</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'routing-delta'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNetworkDeltaSteppingRoutingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkDeltaSteppingRouting</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sources,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: delta.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  bucketCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Use <code>N = topology.offsets.length - 1</code>. Offsets start at zero, are nondecreasing and end at or
below the slot capacity. Slots beyond the terminal offset, out-of-range destinations, and
negative or nonfinite edge weights are skipped. Invalid offsets or delta invalidate every
source row. An out-of-range source invalidates its own row. A graph with no traversable edges
completes valid rows with zero iterations, including graphs with spare slots.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Shape</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>costs</code></td>
<td>One <code>float32</code> at <code>sourceRow * N + node</code></td>
<td>Shortest or tentative cost. Positive infinity means no finite label.</td>
</tr>
<tr>
<td><code>predecessorEdges</code></td>
<td>One <code>uint32</code> at <code>sourceRow * N + node</code></td>
<td>Original incoming CSR slot. <code>0xffffffff</code> marks the source or a node without a certified tight path.</td>
</tr>
<tr>
<td><code>routingStatus</code></td>
<td>One <code>uint32</code> per source</td>
<td><code>0</code> complete, including unreachable nodes. <code>1</code> invalid input or arithmetic overflow. <code>2</code> iteration exhaustion. <code>3</code> bucket overflow. Code <code>1</code> takes precedence over <code>3</code>, which takes precedence over <code>2</code>.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One-row <code>uint32</code> views</td>
<td>Required <code>complete</code> certifies every row. Required <code>iterationLimitReached</code> and <code>candidateOverflow</code> distinguish the two limits and can both be set across a batch. Optional <code>converged</code> matches <code>complete</code>, <code>iterationCount</code> counts dispatched distance phases plus path waves across the batch, and <code>invalidCount</code> counts rows with code <code>1</code>.</td>
</tr>
</tbody>
</table>
<p>Outputs published by separate dispatches may share an allocation at disjoint byte ranges.
Co-bound outputs require disjoint aligned binding ranges. An empty batch binds only the
aggregate status views and accepts unused zero-length source and result views at the ends of
their buffers. Shapes and graph ownership still apply.</p>
<p>Delta is a positive normal <code>float32</code> in the network's cost unit. Light edges have weight at most
delta. A pending label enters the exact integer bucket <code>floor(distance / delta)</code> of the two
encoded values. The GPU repeatedly relaxes light edges at the lowest pending bucket, then
relaxes heavy edges from its drained set using the vertices' final labels. Distance extension
rounds to binary32 with ties to even, including subnormals. A temporary finite label outside
<code>[0, bucketCount)</code> can be replaced by a smaller label. Bucket overflow stops a row once its lowest
pending label is outside that range after a heavy phase. Extension from a drained label that
rounds to infinity reports code <code>1</code> independently of bucket capacity.</p>
<p>An edge is tight when extending its parent's published cost reproduces the destination's cost.
The predecessor order is fewest edges on a tight path, then smallest parent node, then lowest
original CSR slot. Follow each slot's owner back to the source. The hop count decreases even
through zero-weight edges. Incomplete rows retain tentative finite labels and the tight paths
certified so far. A finite label can lack a certified predecessor.</p>
<p><code>bucketCount</code> accepts 1 through 16,777,216. <code>maximumIterations</code> accepts 0 through 1,024, defaults
to 64, and bounds the distance and path sequences separately. At most 65,536 sources are allowed.
The packed layout allows up to 1,073,741,823 nodes or source-by-node rows, 1,431,655,765 CSR slots,
and 2,147,483,647 source-by-slot rows. The device's per-binding byte limit can impose much smaller
capacities. A nonempty batch needs at least five storage bindings per stage, or seven with all six
aggregate status views. Binding and scratch limits are checked before scratch allocation.</p>
<p>Scratch is <code>O(edgeSlots + sources × nodes)</code>. Each distance phase or path wave can visit
<code>O(sources × (nodes + edgeSlots))</code> entries. With nonzero edge capacity and iteration budget,
a nonempty batch declares up to <code>9 + 8 × maximumIterations</code> command nodes. Frontier work and
the final path-budget check use GPU indirect dispatch. The contributor uses the published
luma.gl <code>GPUSegmentedReduction</code> to select each source's lowest pending label.</p>
<p><a href="https://www.sciencedirect.com/science/article/pii/S0196677403000762">Meyer and Sanders, Δ-stepping</a></p>
<p>{/* lens:GPUNetworkDeltaSteppingRouting */}</p>
<p>{/* parameters: GPUNetworkDeltaSteppingRouting generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpunetworkdeltasteppingrouting-parameters"><code>GPUNetworkDeltaSteppingRouting</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkDeltaSteppingRouting</code>.</p>
<ul>
<li>Packer: <code>getGPUNetworkDeltaSteppingRoutingParameterValues(delta)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>delta</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="parallel-flow-path-decomposition">Parallel flow path decomposition</h2>
<p>With <code>output.paths</code> supplied, set <code>pathDecomposition</code> on <code>GPUNetworkFlow</code> to extract paths with
GPU frontier breadth-first search. For example, on a graph with at least 33 vertices, use
<code>pathDecomposition: {maximumIterations: 16, maximumSearchDepth: 32}</code> to allow up to 16
extractions with up to 32 hops each. Both graph operations accept the same option alongside
<code>pathCapacity</code> and <code>output.paths</code>. <code>computeNetworkFlowOnCPU</code> uses it with <code>pathCapacity</code> and
returns the paths in <code>result.paths</code>. An empty options object uses the defaults below.</p>
<table>
<thead>
<tr>
<th>Option</th>
<th>Default</th>
<th>Limit</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>maximumIterations</code></td>
<td>8</td>
<td>GPU accepts 0 through 32,768. CPU accepts a nonnegative safe integer. Both clamp actual extractions to the edge count.</td>
</tr>
<tr>
<td><code>maximumSearchDepth</code></td>
<td><code>min(nodeCount - 1, 128)</code></td>
<td>GPU accepts 1 through <code>min(nodeCount - 1, 8192)</code>. CPU accepts 1 through <code>nodeCount - 1</code>.</td>
</tr>
</tbody>
</table>
<p>Parallel decomposition uses the selected solver's graph limits and at most 33,554,432 dense
<code>uint32</code> edge slots across all path rows (128 MiB before binding alignment). The GPU also checks
device binding limits and permits at most 32,768 command nodes across the solver and decomposer.
Each active hop scans edges and vertices in parallel. Pointer doubling computes the path
bottleneck and identifies its member edges. Extractions are sequential, so the command budget
constrains the combination of hop depth and extraction count.</p>
<p>At the shortest hop depth, choose the lowest incoming edge row at each vertex. For the same
final edge flow, CPU and GPU use the same tie rule. The parallel rule can produce a different
valid path order and pairing from FIFO reference processing. Each path removes the smaller of
its edge bottleneck and the remaining net source-to-sink flow. Paths appear in extraction order
and retain the expanded edge rows. Circulating flow is omitted.</p>
<p>An exhausted extraction or hop budget leaves a completed prefix with <code>converged = 0</code> and
<code>iterationLimitReached = 1</code>. If the search frontier empties before reaching the sink while net
flow remains, <code>invalidCount = 1</code> and both iteration flags are zero. An incomplete solve propagates
its status after decomposition of the feasible incumbent. For a complete published path list,
require <code>converged = 1</code> and <code>overflow = 0</code>. Inspect the solver summary for unserved flow and cut
certification.</p>
<h2 id="residual-flow-example">Residual flow example</h2>
<p><code>GPUNetworkFlow</code>: Legacy solver selection and successive-shortest-path defaults remain. Opt-in mode
primal-dual uses three phases by default, with bounded relaxation/phase budgets; incomplete feasible
flows require completion and cut-certification status checks. Device bindings and command budgets
constrain all routes.</p>
<p>{/* lens:GPUNetworkFlow */}</p>
<p><a href="/luma-contributors/fn/network-flow">View Network flow (graph)</a></p>
<p>The four-vertex directed network includes antiparallel arcs. The final edge flows conserve mass,
and the source-side cut certifies total flow five. The summary retains the certificate separately
from the value.</p>
<p><code>output.status</code> optionally exposes one-row <code>uint32</code> ports <code>invalidCount</code>, <code>converged</code>,
<code>iterationCount</code> and <code>iterationLimitReached</code>. <code>iterationCount</code> counts committed batches:
augmentations for reference/successive-shortest-path and phases for uncosted/primal-dual,
including when the solver publishes an incumbent at its budget. A fully solved finite request with unserved
flow still converged; inspect <code>summary[3]</code> for that shortfall. Invalid problems report
<code>invalidCount = 1</code> and neither stopping flag. Every encoding clears and rewrites the ports.
The graph operation and CPU twin accept the same named ports and honor explicit solver budgets.
Omitted CPU budgets are uncapped. Outputs, including named ports and path columns, need distinct buffers.
When optional <code>topology</code> is supplied, the CPU twin reads both CSR ports and checks zero-based,
monotonic offsets ending at the edge count, source-row membership, and destination identity against
the aligned edge list. Inconsistent connectivity produces zero flow, cut, summary and exact cost,
with <code>invalidCount=1</code>, <code>converged=0</code>, and <code>iterationLimitReached=0</code> on reference GPU, parallel GPU and CPU forms.</p>
<h2 id="gpunetworkcirculation"><code>GPUNetworkCirculation</code></h2>
<p>Import <code>GPUNetworkCirculation</code> from <code>@luma-contributors/analysis/gpu-network</code>. Supply one
directed edge per row and number vertices from zero to <code>nodeCount - 1</code>. A feasible circulation
obeys each edge's bounds and conserves flow at every vertex. Parallel, antiparallel and self-loop
edges keep their original row identities. To prescribe net flow from a source to a sink, add a
zero-cost edge from sink to source and set both bounds to the prescribed amount.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>edges</code></td>
<td><code>uint32x2</code></td>
<td>Ordered source and destination indices.</td>
</tr>
<tr>
<td><code>capacities</code></td>
<td><code>uint32</code></td>
<td>Inclusive upper bound per edge.</td>
</tr>
<tr>
<td><code>costs</code></td>
<td><code>sint32</code></td>
<td>Signed integer unit cost per edge.</td>
</tr>
<tr>
<td><code>lowerBounds</code></td>
<td><code>uint32</code></td>
<td>Inclusive lower bound per edge. Omit for all-zero lower bounds.</td>
</tr>
<tr>
<td><code>output.flow</code></td>
<td><code>uint32</code></td>
<td>One amount per original edge, including its lower bound.</td>
</tr>
<tr>
<td><code>output.exactCost</code></td>
<td><code>uint32x2</code></td>
<td>One signed two's-complement objective row, low word first.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>uint32</code></td>
<td>One scalar. A value of one certifies that the published flow is feasible.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td><code>uint32</code></td>
<td>One scalar. A value of one certifies optimality or infeasibility.</td>
</tr>
</tbody>
</table>
<p>Decode the objective with <code>BigInt.asIntN(64, (BigInt(high) &#x3C;&#x3C; 32n) | BigInt(low))</code>. Use
distinct output buffers disjoint from the inputs. Replay can change the input values in place.
View identities and shapes, optional ports, <code>nodeCount</code> and <code>maximumIterations</code> are fixed at
construction.</p>
<p>The solver starts at the edge lower bounds. Residual augmentations between a virtual source
and sink balance the flow or prove infeasibility. Once feasible, Bellman–Ford finds negative-cost
residual cycles across all connected components. Forward residual capacity is upper bound minus
flow, at the original signed cost. Reverse residual capacity is flow minus lower bound, at the
negated cost. Cancelling a cycle at its bottleneck preserves conservation and strictly lowers
the exact objective.</p>
<p>Optional <code>converged</code>, <code>invalidCount</code>, <code>iterationCount</code> and <code>iterationLimitReached</code> fields under
<code>output.status</code> each take a one-row <code>uint32</code> destination.</p>
<table>
<thead>
<tr>
<th>Situation</th>
<th><code>validity</code></th>
<th><code>complete</code></th>
<th><code>converged</code></th>
<th><code>invalidCount</code></th>
<th><code>iterationLimitReached</code></th>
</tr>
</thead>
<tbody>
<tr>
<td>Proven optimum, including an empty edge list</td>
<td>1</td>
<td>1</td>
<td>1</td>
<td>0</td>
<td>0</td>
</tr>
<tr>
<td>Proven infeasible</td>
<td>0</td>
<td>1</td>
<td>1</td>
<td>0</td>
<td>0</td>
</tr>
<tr>
<td>Budget exhausted with a feasible incumbent</td>
<td>1</td>
<td>0</td>
<td>0</td>
<td>0</td>
<td>1</td>
</tr>
<tr>
<td>Budget exhausted before feasibility</td>
<td>0</td>
<td>0</td>
<td>0</td>
<td>0</td>
<td>1</td>
</tr>
<tr>
<td>Rejected input</td>
<td>0</td>
<td>0</td>
<td>0</td>
<td>1</td>
<td>0</td>
</tr>
</tbody>
</table>
<p>For accepted inputs, the published flow obeys all edge bounds, including when it is imbalanced,
and the objective describes that flow. Rejected inputs publish zero flow and objective.
<code>iterationCount</code> counts committed balancing paths and cycle cancellations. A final read-only
probe can certify the result at zero budget or immediately after the last update.</p>
<p>The GPU accepts 1–128 vertices, 0–1,024 original edges, unit costs from −32,767 to 32,767, total
upper capacity at most 16,777,215 and <code>maximumIterations</code> from 0 to 256 (default 64). A nonempty
graph declares <code>2 * maximumIterations + 4</code> command nodes, while an edgeless graph declares one.
Each GPU search is serial and takes at most <code>O(nodeCount + incidentVertexCount * edgeCount)</code> work
per round, counting only vertices in the edge rows in <code>incidentVertexCount</code>. Some inputs need
more cycles than the available budget.</p>
<p><code>GPUNetworkCirculationOperation</code> and <code>CPUNetworkCirculationOperation</code> accept
<code>NetworkCirculationOperationProps</code> with named graph values in the same formats and an explicit
<code>edgeCount</code>. Use the CPU operation or <code>computeNetworkCirculationOnCPU</code> for rows already on the
CPU. The CPU forms share the integer bounds and default budget. They omit GPU-specific shape
and iteration caps and compact incident vertices while preserving edge row order. The local
oracle independently enumerates small integer flow vectors to check conservation, edge bounds
and exact cost.</p>
<p>{/* lens:GPUNetworkCirculation */}</p>
<h2 id="gputrafficassignment"><code>GPUTrafficAssignment</code></h2>
<p>Import <code>GPUTrafficAssignment</code> from <code>@luma-contributors/analysis/gpu-network</code>. Load fitted or
observed origin–destination demand along one shortest path per row at fixed directed travel costs.
The caller defines the cost units. The solver uses graph topology and edge costs.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>topology.offsets</code></td>
<td><code>uint32</code></td>
<td>Monotone CSR offsets from zero through the edge count.</td>
</tr>
<tr>
<td><code>topology.neighbors</code>, <code>topology.weights</code></td>
<td><code>uint32</code>, <code>float32</code></td>
<td>One head and cost per arc. Negative and nonfinite costs close an arc. Out-of-range heads are skipped.</td>
</tr>
<tr>
<td><code>originNodes</code></td>
<td><code>uint32</code></td>
<td>One network node per origin slot.</td>
</tr>
<tr>
<td><code>origins</code>, <code>destinations</code>, <code>flows</code></td>
<td><code>uint32</code>, <code>uint32</code>, <code>float32</code></td>
<td>Origin slot, destination node and finite nonnegative demand per OD row.</td>
</tr>
<tr>
<td><code>output.edgeVolumes</code></td>
<td><code>float32</code></td>
<td>Demand summed per directed CSR arc, including separate slots for parallel arcs.</td>
</tr>
<tr>
<td><code>output.totalLoadedDemand</code>, <code>output.unreachableDemand</code>, <code>output.unresolvedDemand</code></td>
<td><code>float32</code></td>
<td>Three one-row demand totals.</td>
</tr>
</tbody>
</table>
<p>All views are packed and belong to the target graph. Co-written destinations need disjoint
aligned storage ranges. Written destinations must use separate physical buffers from all
nonempty inputs, including unused routing weights on an empty OD table. Binding-range
checks apply to bound views. An empty OD input or zero-slot edge output can be an empty
end-of-buffer view. CSR and OD contents may change between submissions. View shapes,
bindings and budgets are captured at construction. Retain an aligned ID column to map
CSR volumes to application edge IDs.</p>
<p>Reachability uses float32 costs. A node first prefers the smallest strictly cheaper tight parent.
On an equal-cost plateau it chooses the smallest tight parent one level closer to a strict-parent
node or the origin. Among the chosen parent's passable parallel arcs, the lowest cost wins,
followed by the lowest CSR slot. The contributor certifies the whole predecessor walk before
adding any volume. Per-edge and per-total 96-bit fixed-point sums have independently scaled
units and order-independent addition. Very small terms can round at the selected unit, and
subnormal results may flush.</p>
<p>Demand totals count each trip once. A valid self trip loads demand without touching an edge.
A zero-demand row with valid endpoints contributes zero. Invalid endpoints or demand increment
<code>invalidCount</code>, including invalid endpoints on zero-demand rows. A converged search with no
finite float32 path contributes to <code>unreachableDemand</code>. An unfinished search or a path beyond
<code>maximumPathLength</code> contributes to <code>unresolvedDemand</code>. Other certified trips still load.</p>
<p>Supply all six one-row <code>uint32</code> destinations in <code>output.status</code>.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when the outputs account for all input demand, including proven unreachable demand, with zero invalid or unresolved rows and no numerical overflow.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when every valid positive-demand row was routed or proved unreachable.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a needed search or walk exhausts its budget.</td>
</tr>
<tr>
<td><code>invalidCount</code>, <code>unresolvedCount</code></td>
<td>OD row counts.</td>
</tr>
<tr>
<td><code>numericalOverflow</code></td>
<td>One when any edge volume or demand total rounds to float32 infinity.</td>
</tr>
</tbody>
</table>
<p><code>GPUSpatialInteraction</code> fitted predictions and the active <code>GPUFlowAggregation</code> rows can supply
demand. Check each producer's fit or truncation evidence first, then map its zone IDs to
origin slots and destination network nodes. Assignment composes <code>GPUNetworkReachability</code>
and walks its predecessor edge slots directly. <code>GPUNetworkPathExtraction</code> materializes compact
ordered paths for consumers that need them. <code>GPUNetworkCirculation</code> solves aggregate
constrained flow. User equilibrium and volume-dependent costs are separate analyses.</p>
<h3 id="gputrafficassignment-parameters"><code>GPUTrafficAssignment</code> parameters</h3>
<table>
<thead>
<tr>
<th>Option</th>
<th>Default</th>
<th>GPU range</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>maximumIterations</code></td>
<td>64</td>
<td>1–1,024 distance relaxation rounds per origin.</td>
</tr>
<tr>
<td><code>maximumTieIterations</code></td>
<td>4</td>
<td>1–1,024 equal-cost predecessor rounds per origin.</td>
</tr>
<tr>
<td><code>localIterations</code></td>
<td>32</td>
<td>1–64 hops chained in a reachability round.</td>
</tr>
<tr>
<td><code>maximumPathLength</code></td>
<td>256</td>
<td>0–1,024 edges in a certified walk, further bounded by the node count minus one.</td>
</tr>
</tbody>
</table>
<p>When edges and OD rows are present, each origin slot declares
<code>10 + maximumIterations + maximumTieIterations</code> search nodes. Assignment adds at most
11 nodes. The total must fit 32,768 command nodes. Each packed search column needs
<code>4 * originSlots * ceil(nodeCount / 64) * 64</code> bytes. Path metadata uses 16 bytes per OD
row and the fixed-point sum buffer uses 12 bytes per edge or demand total.
These and the reachability scratch buffers must fit device storage bindings. Packed uint32
indices also cap the layout at 1,073,741,823 OD rows, 1,431,655,762 edge slots and
4,294,967,295 aligned search rows across origin slots. Device limits can be much smaller.</p>
<h3 id="named-graph-and-cpu-forms">Named graph and CPU forms</h3>
<p><code>GPUTrafficAssignmentOperation</code> and <code>CPUTrafficAssignmentOperation</code> use
<code>TrafficAssignmentOperationProps</code> with explicit <code>nodeCount</code>, <code>edgeCount</code> and named ports.
<code>computeTrafficAssignmentOnCPU</code> takes the same CSR and OD columns as typed arrays. The CPU
forms use float64 for costs and sums and follow the same exact-tie rule. Omitted CPU round and
path budgets permit the full search and simple walk. Explicit round budgets can exhaust at
different points because GPU frontier scheduling differs. The CPU keeps one search live at a
time. Demand totals retain OD input order. Edge totals accumulate source groups in first-search
order and preserve row order within a group, which can affect sums close to float32 rounding
boundaries. The included original diamond fixture has parallel arcs, an equal-cost plateau and
an isolated node. Its independent oracle enumerates simple paths.</p>
<p>{/* lens:GPUTrafficAssignment */}</p>
<h2 id="gpunetworklouvain"><code>GPUNetworkLouvain</code></h2>
<p>Supply exactly one of weighted CSR <code>topology</code> or row-major dense <code>weights</code>. Sparse sorting,
segmented reduction and quotient aggregation use published graph primitives. The <a href="/luma-contributors/docs/api/gpu-network/louvain">Louvain
guide</a> is the canonical input/output and numerical contract, including shared
<code>GPUNetworkLouvainOperation</code>/<code>CPUNetworkLouvainOperation</code> properties, per-frame parameters,
device-dependent limits, and the upstream single-level optimizer comparison.</p>
<p>{/* lens:GPUNetworkLouvain */}</p>
<p><a href="/luma-contributors/lens/gpu-network.network-louvain.sparse">View network louvain sparse (graph)</a></p>
<p>The sparse CSR lens uses two disconnected weighted pairs, which contract to two communities.
The docs-sized sparse example budgets two levels with four rounds per level: one contraction
and a second level that confirms convergence. Its nine-slot objective trace starts at the
singleton partition, reaches modularity 0.5, and retains unused slots as NaN. The graph includes
quotient coarsening and all declared rounds; no shown graph nodes or readbacks are discarded.
The dense reference remains available for comparison:</p>
<p><a href="/luma-contributors/fn/network-louvain">View Louvain communities (graph)</a></p>
<h2 id="exact-facility-assignment-example">Exact facility assignment example</h2>
<p>{/* lens:GPUNetworkFacilityOptimization */}</p>
<p><a href="/luma-contributors/fn/network-facility-optimization">View Network facility optimization (graph)</a></p>
<p>One origin can reach either facility, while the other can reach only the first. Exhaustive unsplit
assignment allocates the flexible origin to the second facility, certifying a feasible objective
of three where demand-order nearest allocation fails.</p>
<p>The packed four-word result is <code>output.summary</code> (formerly <code>output.status</code>):
<code>[valid, feasibleIncumbent, enumerationComplete, examinedCandidates]</code>. Optional <code>output.status</code>
ports are <code>invalidCount</code>, <code>converged</code>, <code>iterationCount</code> and <code>iterationLimitReached</code>, each one
<code>uint32</code> row. <code>iterationCount</code> counts nonempty candidate-scoring batches (at most 16); it is
zero for a zero-candidate budget or inputs rejected before scoring. An overflowing objective
invalidates the result but retains the number of batches already scored. This executed-work
counter is independent of <code>summary[3]</code>, which retains the examined candidate count (including
infeasible candidates) for accepted results and is zero for rejected results. <code>converged</code> certifies exhaustive
enumeration independently of whether any feasible assignment exists. A valid budget exit sets
<code>iterationLimitReached</code> and publishes any incumbent. Invalid input or an overflowing feasible
objective sets <code>invalidCount = 1</code> and clears both stopping flags. No claim of infeasibility is
made before complete enumeration.</p>
<p>Compile-time controls are the operation, view lengths, <code>facilityCount</code>, <code>selectCount</code>,
<code>maximumCandidates</code> and which status ports exist. Costs, demand, capacities and threshold are
per-frame buffer contents. Construction captures these controls and nested output/status maps before
validation; later caller-object mutations cannot redirect writes or change the declared search.
Graph views retain their identities and their buffer contents remain live across submissions.
Every encoding rewrites all outputs, including empty-demand results.
All four optimization contributors reject unsupported own fields in <code>output.status</code> at
construction, even when an extended object is structurally assignable in TypeScript. Only
<code>invalidCount</code>, <code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code> are supported.
The flow, time-routing and rational-access GPU and CPU operation forms apply the same field
validation before declaring outputs, so an extra status key cannot replace a primary port.
Each output and named port needs a distinct buffer. <code>estimatedCommandNodeCount</code> includes the
candidate batches, hierarchical reductions and optional status pass. The full <code>2^20</code>-candidate
search declares 130 commands without named status ports and 131 with named status ports:
two fixed commands plus 16 batches of eight commands (candidate upload/scoring and three
reduction levels, each with a parameter upload and a dispatch), plus the optional status pass.
Construction enforces the shared command budget; encoding checks storage binding sizes before
creating scratch or kernels.</p>
<h2 id="gpucapacitatedpmedian"><code>GPUCapacitatedPMedian</code></h2>
<p>Construct <code>GPUCapacitatedPMedian</code> with caller-owned views, then use <code>graph.add(contributor)</code>. Encode
costs in demand-major order. <code>GPU_CAPACITATED_P_MEDIAN_MISSING</code> marks an unreachable input arc. Choose
common quantity units for demand, capacity, and allocation. For example, at a quarter-unit quantum,
a demand of 0.75 is encoded as 3 and can be served as 0.5 plus 0.25 by allocations of 2 and 1.
If the chosen unit-cost quantum is <code>costQuantum</code>, multiply the objective, bound, and gap by
<code>quantityQuantum * costQuantum</code> to express them in original units. The certificate is for the
encoded model with its supplied capacities, costs, and reachability. Any rounding is upstream.</p>
<p>With <code>fixedFacilities</code>, mark exactly <code>selectCount</code> facilities using 0/1 flags. Selecting every
facility also defines a fixed problem. The bipartite transportation LP sends supply through
demand-to-facility arcs and applies capacity on facility-to-sink arcs. Its node-edge incidence
matrix is totally unimodular, so for integer supplies and capacities an optimal continuous
transportation solution exists with integer volumes in quantum units. <code>GPUNetworkFlow</code> solves it
using the bounded successive-shortest-path route, including reverse residual arcs.</p>
<p>With joint selection, the solver prices the demand equality with a multiplier per row. For prices
<code>lambda</code>, each open facility independently minimizes the sum of <code>(cost - lambda) * volume</code>
subject to its capacity, reachability and per-arc demand bounds. It fills the most negative
reduced costs first. The <code>selectCount</code> lowest facility subproblem values, plus
<code>sum(lambda * demand)</code>, form a lower bound. Diminishing signed subgradient steps use demand
minus the relaxed allocation. When the relaxed allocation meets every demand exactly, its
objective equals that round's lower bound and the allocation proves optimality without a
transportation solve. The highest bound and best feasible allocation across all executed rounds
are retained independently. A budget exit can return a positive fractional gap, or a bound
without a feasible incumbent. The fractional joint stage leaves infeasibility unresolved.</p>
<p><code>output.status.complete</code> and <code>converged</code> certify fractional optimality or solved fixed-set
infeasibility. On valid but unfinished search, <code>iterationLimitReached</code> is set. <code>approximation</code>
marks a feasible fractional incumbent with an open gap. An unavailable objective or gap is
<code>GPU_CAPACITATED_P_MEDIAN_MISSING</code>. With no incumbent, the allocation and facility flags are
cleared. A supplied zero <code>costsComplete</code> or <code>costLimit</code> other than positive infinity sets
<code>inputIncomplete</code> and clears all result evidence.</p>
<p>To score an unsplit incumbent, pass one facility row index per demand row through
<code>unsplitAssignments</code>, together with <code>output.unsplit</code>. Positive-demand rows must have reachable
assigned facilities, respect all loads, and use at most <code>selectCount</code> facilities chosen from the
fixed set when applicable. Zero-demand rows are ignored. A verified assignment seeds the
fractional incumbent before the first dual round. Sites are padded to <code>selectCount</code> in ascending
facility order for a joint problem, and a fixed problem retains its supplied site flags. A
strictly cheaper allocation can replace the seed. An unavailable or infeasible unsplit
incumbent leaves its own objective and gap at the missing value. Its gap is measured against
the fractional lower bound. A zero unsplit gap certifies its optimality even if the two solves
used different allocations. Fractional completion alone provides no unsplit certificate.</p>
<p>The reference implementation accepts 1–16 facilities and 1–64 demand rows. The total number of
transportation arcs, <code>demandCount + facilityCount + demandCount * facilityCount</code>, is capped at
1,024. Total demand and finite unit costs are capped at 32,767. Use <code>maximumIterations</code> to set
1–32 joint rounds (default 12) and <code>transport.maximumIterations</code> to set 0–256 augmentations
per solve (default 64).</p>
<h3 id="whole-demand-search">Whole-demand search</h3>
<p>Pass <code>unsplitSearch: {}</code> and supply <code>output.unsplit</code> with <code>objective</code>, <code>optimalityGap</code> and
<code>search</code>. If supplied, <code>unsplitSearch</code> must be a non-null options object. Set
<code>unsplitSearch.maximumIterations</code> to an integer from 0 through 16,384. It defaults to 4,096
search steps. The encoded demand and cost limits and the transportation arc limit above
also apply to this mode. All destinations are packed <code>uint32</code> views on distinct caller-owned
buffers.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.unsplit.objective</code></td>
<td>One encoded cost. <code>0xffffffff</code> means no feasible incumbent.</td>
</tr>
<tr>
<td><code>output.unsplit.optimalityGap</code></td>
<td>One difference between the unsplit objective and <code>output.lowerBound</code>. <code>0xffffffff</code> means no incumbent.</td>
</tr>
<tr>
<td><code>output.unsplit.search.assignments</code></td>
<td>One facility row index per demand row. <code>0xffffffff</code> marks zero demand or a missing incumbent.</td>
</tr>
<tr>
<td><code>output.unsplit.search.selectedFacilities</code></td>
<td>One 0/1 flag per facility. Exactly <code>selectCount</code> flags are set with a witness. All flags are zero without one.</td>
</tr>
<tr>
<td><code>output.unsplit.search.status</code></td>
<td>One scalar view each for <code>complete</code>, <code>converged</code>, <code>iterationCount</code>, <code>iterationLimitReached</code> and <code>approximation</code>.</td>
</tr>
</tbody>
</table>
<p>Joint search starts with the fractional incumbent's facility set if available and uses the last
fractional trial set otherwise. It visits the remaining sets in ascending bit-mask order. A
fixed problem searches its fixed set only. Within a set, search visits positive-demand rows in
input order and tries open facilities in ascending row order. Each step tries a facility,
backtracks one level, advances to another set or records exhaustion. Each assignment checks
reachability and residual capacity. Nonnegative costs allow the search to prune a partial
objective that equals or exceeds the best whole-demand objective. With at least one search step,
an all-zero demand vector can produce an empty assignment in one step.</p>
<p>A verified <code>unsplitAssignments</code> input still seeds the fractional result and also starts the
whole-demand search with an incumbent that retains precedence on ties. A seed whose objective
equals the fractional lower bound can certify optimality on a zero-step budget. Generated
assignments update the unsplit outputs only.</p>
<p>When both unsplit <code>complete</code> and <code>converged</code> are 1, an available unsplit objective certifies
optimality and a missing objective certifies infeasibility. Optimality follows from matching the
fractional lower bound or exhausting all branches that could improve the incumbent. Infeasibility
requires exhausting the search across all allowed facility sets and assignments. A proved
whole-demand optimum can have a positive gap against the fractional lower bound.
<code>iterationLimitReached = 1</code> reports a budget exit on valid input. In that case, <code>approximation = 1</code>
means an incumbent is available. Invalid input and incomplete costs clear the unsplit witness
and all five unsplit status words. Check the top-level <code>invalidCount</code> and <code>inputIncomplete</code> to
distinguish those cases. The fractional allocation can remain feasible when the unsplit search
certifies infeasibility for the same inputs.</p>
<p>{/* lens:GPUCapacitatedPMedian */}</p>
<h2 id="restriction-state-preparation">Restriction-state preparation</h2>
<p><code>prepareGPUNetworkRestrictionStates({nodeCount, edges, restrictions})</code> builds the expanded
topology on the CPU. <code>edges</code> uses the same <code>GPUNetworkEdgeEndpoints</code> tuples as
<code>prepareGPUNetworkFlowDemands</code>. Each <code>[source, target]</code> holds physical vertex indices in
<code>[0, nodeCount)</code>. Each restriction is a nonempty traversal sequence of indices into <code>edges</code>.
Parallel edges have separate indices. The expanded graph can contain up to 256 states and
4,096 transitions.</p>
<p>The result contains four packed <code>Uint32Array</code> columns. The <code>formats</code> object gives the GPU
format for each column, and the counts give logical rows.</p>
<table>
<thead>
<tr>
<th>Column</th>
<th>GPU format</th>
<th>Rows</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>stateVertices</code></td>
<td><code>uint32</code></td>
<td><code>stateCount</code></td>
<td>Physical vertex index for each expanded state.</td>
</tr>
<tr>
<td><code>transitions</code></td>
<td><code>uint32x2</code></td>
<td><code>transitionCount</code></td>
<td>Interleaved source and target state indices for each allowed transition, two array elements per row.</td>
</tr>
<tr>
<td><code>originalEdges</code></td>
<td><code>uint32</code></td>
<td><code>transitionCount</code></td>
<td>Original edge index for each transition. Use this index to gather costs and interpret predecessors.</td>
</tr>
<tr>
<td><code>initialStates</code></td>
<td><code>uint32</code></td>
<td><code>nodeCount</code></td>
<td>Empty-history state index for each physical vertex.</td>
</tr>
</tbody>
</table>
<p>Upload <code>stateVertices</code> and <code>transitions</code> into graph views using their formats and row counts.
The routing <code>endpoints</code> view holds <code>[initialStates[sourceVertex], destinationVertex]</code>.
Supply costs in expanded transition order by gathering each transition's cost from its original
edge. Keep <code>originalEdges</code> and <code>initialStates</code> on the CPU when their lookups happen there.</p>
<h2 id="departure-time-routing-example">Departure-time routing example</h2>
<p>{/* lens:GPUNetworkTimeRouting */}</p>
<p><a href="/luma-contributors/fn/network-time-routing">View Time-dependent routing (graph)</a></p>
<p>The middle edge becomes more expensive as time increases. Departing at three reaches the
intermediate state at four and the destination at nine; the example captures the full arrival
and predecessor tables so the time-dependent evaluation remains inspectable.</p>
<p>Optional <code>output.status</code> has one-row <code>uint32</code> ports <code>invalidCount</code>, <code>converged</code>, <code>iterationCount</code>
and <code>iterationLimitReached</code>. The iteration count includes the final no-change sweep. A valid
budget exit publishes the current arrival labels and predecessors and sets
<code>iterationLimitReached = 1</code>; unreachable labels are conclusive only after convergence. Invalid
inputs or nonfinite arrival arithmetic set <code>invalidCount = 1</code> and clear both stopping flags.
The existing four-word <code>summary</code> layout is unchanged. Outputs and ports need distinct buffers.
The GPU and CPU operation forms accept the same named graph values and honor the same
<code>maximumRelaxations</code> sweep budget (default: state count). Zero sweeps retain only the initial
label and report a budget exit. CPU labels use float64 internally, so rounding can affect ties
and the sweep in which convergence is certified.</p>
<p>For clock rebasing use <code>t′ = t - origin</code>. An affine arrival <code>t + base + slope * t</code> becomes
<code>t′ + base′ + slope * t′</code>, with <code>base′ = base + slope * origin</code> and unchanged slope. For
piecewise samples subtract the origin from both departure and arrival columns; shift the first
window departure and preserve its step. Keep rebased times nonnegative and FIFO. The cooperative
64-lane GPU reference uses elapsed labels for route choice and publishes absolute arrivals
separately. Its large-clock GPU regression is queued; absolute float32 payloads can still round.
The pure CPU result and CPU operation's optional <code>output.unrepresentable</code> distinguish finite
float64 arrivals that overflow float32 from disconnected Infinity. See
<a href="/luma-contributors/docs/api/gpu-network/network-time-geography#clock-units-and-rebasing">clock units and rebasing</a>.</p>
<p>For <a href="/luma-contributors/docs/api/gpu-network/operators#routes-with-departure-windows-or-timetables">departure windows and timetables</a>,
the sweep budget is <code>schedule.maximumIterations</code> and routing labels use the declared relative clock.</p>
<p>For NW06 transit timetables, the host preparer accepts either <a href="/luma-contributors/docs/api/gpu-network/operators#prepare-a-transit-timetable">structured trip and stop-time rows</a>
or <a href="/luma-contributors/docs/api/gpu-network/operators#prepare-a-timetable-from-local-gtfs-text">local GTFS text via <code>prepareGPUNetworkTransitFeedFromText</code></a>.
Both input forms use caller-resolved service-day clocks and the same bounded packing path.</p>
<h3 id="overtaking-timetable-example">Overtaking timetable example</h3>
<p><a href="/luma-contributors/lens/gpu-network.network-time-routing.timetable">View network time routing timetable (graph)</a></p>
<p>The local leaves at three and reaches the transfer at twelve. A rider ready at three can wait
for the express at five, reach the transfer at seven and catch the connection at that same
time. The recorded arrival labels are <code>[3, 7, 9]</code> and the destination predecessor is row zero,
the connecting leg.</p>
<h2 id="congestion-allocation-example">Congestion allocation example</h2>
<p>{/* lens:GPUNetworkRationalAccess */}</p>
<p><a href="/luma-contributors/fn/network-rational-access">View Rational access (graph)</a></p>
<p>A demand of ten initially chooses the first of two tied facilities, then balances to five each.
A second unreachable origin retains three units of explicitly unserved demand and a NaN score.</p>
<p>The packed gap/cycle result is <code>output.summary</code> (formerly <code>output.status</code>):
<code>[valid, equilibriumGapWithinTolerance, completedCycles, maximumGapBits]</code>. Optional named
<code>output.status</code> ports expose <code>invalidCount</code>, <code>converged</code>, <code>iterationCount</code> and
<code>iterationLimitReached</code>, each one <code>uint32</code> row. The iteration count is completed simultaneous
allocation shifts; the initial gap evaluation is cycle zero. Convergence requires the final gap
within tolerance, so an integer rounding stall still exhausts the cycle budget. A valid budget
exit publishes the allocation, final scores and unserved demand. Invalid inputs or nonfinite
arithmetic set <code>invalidCount = 1</code> and clear both stopping flags. Completed shifts remain counted
when the next gap evaluation fails. Ports reset on every encoding
and require separate output buffers. Graph and CPU operations expose the same port names; the
pure CPU result now has <code>summary</code> and named <code>status</code> arrays, and retains the cycle budget.</p>
<p>Rational-access cycles use one 64-lane workgroup within the existing 64-origin and 32-facility
limits. Each origin scores and shifts independently; facility lanes sum loads and simultaneous
inflow in ascending origin order, preserving float32 addition order and earliest-facility ties.
Uniform workgroup exits stop at equilibrium or invalid arithmetic without unrolling command nodes
per cycle. Ordered initialization and score publication preserve partial outputs on rejection.
The graph uses two kernels plus optional named-status publication. This remains a bounded reference
solver; it does not extend to larger allocations.</p>
<h2 id="preflight-and-upstream-travel-cost-completion">Preflight and upstream travel-cost completion</h2>
<p>Before allocating exhaustive facility inputs, call
<code>getNetworkFacilitySearchLimits({operation, facilityCount, demandCount})</code>. It returns <code>candidateCount</code>,
<code>minimumFacilityCount</code>, the applicable maxima, <code>supported</code> and <code>limitingDimension</code>.
All modes allow at most 16 facilities, 64 total demand rows and 1,048,576 total candidates together.
P-dispersion needs at least two facilities; the other modes need at least one. Candidates number
<code>2 ** facilityCount</code> for backup coverage and p-dispersion, or <code>facilityCount ** demandCount</code> for
capacitated p-median. One-facility p-median accepts 64 demand rows and refuses 65 despite both
candidate spaces having size one. The maxima are exported as
<code>GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_FACILITY_COUNT</code>,
<code>GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_DEMAND_COUNT</code> and
<code>GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_CANDIDATE_COUNT</code>.</p>
<p>Partitioning demands changes joint capacity allocation and shared facility selection: combining
partition winners cannot recover an exhaustive joint optimum. With preselected facilities, use
<code>GPUNetworkServiceAreas</code>; for larger joint selection, <code>GPULocationAllocation</code> has a separate
heuristic solver contract. <code>mode: 'auto'</code> on network structure chooses the SCC route automatically;
the exact SCC maxima are also exported from the network entry.</p>
<p>Both <code>GPUNetworkFacilityOptimization</code> and all rational-access forms accept one-row <code>costsComplete</code>
(uint32, nonzero for complete upstream costs) and <code>costLimit</code> (float32, in the same travel-cost
unit as the matrix). When supplying either graph input, request <code>output.status.complete</code> and check
it before using an unserved-demand, infeasibility or optimality decision. Existing summary and
iteration/enumeration words remain local diagnostics. <code>status.complete</code> is one only for valid,
locally completed work on complete costs within the required horizon. Backup coverage additionally
requires the matrix horizon to cover its threshold. Unbounded rational-access, p-median and
p-dispersion objectives require an infinite supplied horizon. Omitted provenance is the caller's
promise of complete costs. Pure CPU rational access always returns the one-row <code>status.complete</code>.</p>
<p>For example, one origin with unit demand, one facility and provisional cost Infinity must have
<code>costsComplete=[0]</code>; the decision is incomplete even if equilibrium reports success. After the
matrix recovers cost 2 and <code>costsComplete=[1]</code>, the full unit is served and completion can be one.
A finite horizon still prevents an unbounded-objective certificate. These checks preserve local
iteration/enumeration diagnostics. Requesting facility <code>status.complete</code> adds one command beyond
the documented 130/131 counts for the original iteration status ports.</p>
<h2 id="gputensorfieldstreettracing"><code>GPUTensorFieldStreetTracing</code></h2>
<p>Import <code>GPUTensorFieldStreetTracing</code> from <code>@luma-contributors/analysis/gpu-network</code> and add it
with <code>graph.add(new GPUTensorFieldStreetTracing(props))</code>. Supply a planar <code>grid</code> and at least one
of <code>basis</code> and <code>elevation</code>. The signed affine defines raster placement, including rotation,
reflection and shear. Use the same planar length unit for heights and horizontal coordinates.
Basis centers and output positions use the same local frame. Add <code>localOrigin</code> in float64 when
converting returned positions to world coordinates.</p>
<p>Use <code>getGPUTensorStreetBasisValues</code> to pack eight <code>float32</code> words per element. A grid basis
contributes a preferred orientation, with a doubled-angle direction of unit squared norm within
<code>1e-6</code>. A radial basis gives tangents for the major family and spokes for the minor family. Both
support Gaussian decay. The optional terrain contribution
aligns the major family with contours and scales with the affine-corrected gradient magnitude and
<code>terrainWeight</code>. The slope threshold, missing height stencil samples, nonzero or invalid water,
and the half-open raster boundary restrict traversal. Raw elevation magnitudes above <code>1.5e38</code>
are treated as missing before calibration.</p>
<p>Each seed tile offers a major and a minor candidate. A one-word <code>uint32</code> <code>seed</code> controls Philox
jitter and arbitration priorities. Bidirectional midpoint RK2 interpolates usable tensors and
aligns the eigenvector sign across each step. Every cell in a step's pixel-space bounding box must
be traversable. A conservative check stops a proposed segment at singular or ambiguous intervals
between samples. Approaching arms can close a loop at tracing
resolution. Separation uses independent occupancy planes for each family and expanded segment
bounding boxes. This can trim a candidate that would fit by exact distance, including a loop.</p>
<p>Allocate a separate physical buffer for each output field. Read line rows below
<code>output.lines.status.count</code> through <code>output.lineOffsets</code> and <code>output.positions</code>. Line IDs are
<code>2 * rowMajorSeed + family</code>, with <code>0</code> for major and <code>1</code> for minor. Unused offsets repeat
<code>positionCount</code>. Unwritten vertex and ID tails are unspecified. Optional <code>eigenvectors</code> stores
one <code>[majorX, majorY, minorX, minorY]</code> row per cell center. Blocked cells and singular tensors
write NaN in all four lanes.</p>
<p><code>output.network</code> contains noded line pieces, endpoints, edge lengths and undirected weighted CSR.
Each CSR weight is the length of the original noded piece. Pass <code>contributor.outputTopology</code> as
<code>nodedTopology</code> to <code>GPUNetworkCostMatrix</code> or another compatible consumer. The one-word <code>float32</code>
<code>snapTolerance</code> must be finite and nonnegative. Zero merges exactly coincident endpoints.
Positive tolerance merges endpoints in the same snap cell. Near misses along another line's
interior stay disconnected. The spacing guarantee applies to the traced polylines before snapping.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>status.validity</code></td>
<td>Packed per-frame settings and basis pass validation.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Number of live GPU pruning rounds.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>All candidates were decided on a valid submission.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>Candidate decisions remain after the budget. Also appears as <code>lines.status.candidateOverflow</code>.</td>
</tr>
<tr>
<td><code>lines.status.requiredCount</code></td>
<td>Number of accepted lines before capacity truncation. A lower bound when candidate work remains.</td>
</tr>
<tr>
<td><code>lines.status.overflow</code></td>
<td>Line or vertex capacity dropped one or more lines.</td>
</tr>
<tr>
<td><code>network.pieces.status.candidateOverflow</code></td>
<td>Inherited tracing loss or noding candidate loss.</td>
</tr>
<tr>
<td><code>network.status.uncertainCount</code></td>
<td>Number of uncertified pairs the noding delegate left unsplit.</td>
</tr>
<tr>
<td><code>network.status.overflow</code></td>
<td>Tracing or noding left the network incomplete.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>Valid output uses the conservative raster method.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>Valid discrete result with no stage loss.</td>
</tr>
</tbody>
</table>
<p><strong>Limits and replay.</strong> Each axis supports up to 4,096 cells, with up to 1,048,576 cells total.
Use at most 64 basis rows, 4,096 seed tiles, 128 steps per direction, 128 pruning rounds and
262,144 noding candidate intersections. <code>maximumIterations</code> defaults to 32 and allows zero.
Line capacity is 1 through twice the seed-tile count. Vertex capacity is at least 2 and at most
<code>2 * seedColumns * seedRows * (2 * stepsPerDirection + 1)</code>. The noding delegate and device impose
additional output and resource limits. A positive <code>stepLength</code> may project to at most half a cell
in either pixel axis. Use a local origin that keeps the packed-coordinate error bound at or below
one eighth of <code>separationDistance</code>. The packer checks a minimum absolute float32 determinant of
<code>1e-20</code>, a maximum axis norm times inverse row norm of 1,024, and a local extent bound of <code>1e12</code>.
Repack the affine and tracing settings on replay while
preserving dimensions and pixel interpretation. Buffer contents can change on replay. View shapes,
optional bindings, seed lattice, step and pruning budgets, and output capacities are fixed at
construction. All status views are rewritten on replay.</p>
<p>The tensor-field design follows <a href="https://www2.cs.uh.edu/~chengu/Publications/streetModeling/street_sig08.pdf">Chen et al., <em>Interactive Procedural Street Modeling</em> (2008)</a>.</p>
<p>{/* lens:GPUTensorFieldStreetTracing */}</p>
<p>{/* parameters: GPUTensorFieldStreetTracing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputensorfieldstreettracing-parameters"><code>GPUTensorFieldStreetTracing</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUTensorFieldStreetTracing</code>.</p>
<ul>
<li>Packer: <code>getGPUTensorFieldStreetTracingParameterValues(settings, grid)</code>, writes <code>GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTensorFieldStreetTracingParameterValues</code>:</p>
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
<td><code>stepLength</code></td>
<td><code>number</code></td>
<td>Planar length of an RK2 step. Each inverse-affine row norm times this length must be at most 0.5.</td>
</tr>
<tr>
<td><code>separationDistance</code></td>
<td><code>number</code></td>
<td>Positive minimum separation between the retained polylines of each eigenvector family.</td>
</tr>
<tr>
<td><code>maximumSlope</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum magnitude of the terrain gradient, as rise/run. Defaults to 1.</td>
</tr>
<tr>
<td><code>terrainWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of the contour-aligned terrain tensor. Defaults to 0.</td>
</tr>
<tr>
<td><code>seedJitter</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction of each seed tile used for jitter, from 0 (tile center) to 1 (whole tile). Defaults to 1.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Origin subtracted before rounding. Use a nearby origin when affine roundoff exceeds a spacing budget.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpustreetparcelextraction"><code>GPUStreetParcelExtraction</code></h2>
<p>Import <code>GPUStreetParcelExtraction</code> from <code>@luma-contributors/analysis/gpu-network</code>. Add the
tracer and pass its noded street network to the parcel contributor by view identity.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUStreetParcelExtraction,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreetParcelExtractionOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTensorFieldStreetTracing</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tracer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTensorFieldStreetTracing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parcels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUStreetParcelExtractionOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tracer);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUStreetParcelExtraction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  network: tracer.props.output.network,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spatialContext: tracer.spatialContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: parcels</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The face walk substitutes snapped node positions for piece endpoints and retains the stored
interior vertices. The street geometry, edge rows and routing CSR are read-only. Bridges and dead
ends contribute no boundary. Repeated junctions split walks into simple rings. Disconnected
components can form separate parcels and contribute holes to enclosing parcels. A clockwise
walk belongs to the innermost shell on its left side. The walk is exterior when no such shell
contains it.</p>
<p>Each parcel is one polygon with an implicitly closed counterclockwise shell followed by any
clockwise holes. <code>geometry.featureOffsets</code> is an identity table through the live parcel count.
<code>geometry.polygonOffsets</code> maps parcels to rings and <code>geometry.ringOffsets</code> maps rings to
vertices. Each offset table repeats its terminal value after the live range.</p>
<p><code>boundaryHalfEdges</code> stores one word per live vertex for the segment from that vertex to the next
cyclic vertex. The word is twice the noded edge row plus one for reverse traversal. Several
segments of a curved street can share an edge row. Exactly coincident segments use the lowest
source row. <code>sourceFeatureRows</code> gives the edge row of each shell's first segment. The noded piece
tables <code>network.pieces.sourceFeatureRows</code> and optional <code>sourceFeatureIds</code> map those rows to the
original traced lines.</p>
<h3 id="gpustreetparcelextraction-parameters"><code>GPUStreetParcelExtraction</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>network</code></td>
<td>Tracer network with packed piece polylines, noded endpoints, live counts and source diagnostics.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Optional native or local planar context. Use the tracer's context when composing the two contributors.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Disjoint packed polygon, provenance and scalar status destinations.</td>
</tr>
<tr>
<td><code>subdivision</code></td>
<td>Optional <code>{parameters, output}</code> for the <a href="#gpustreetparcelsubdivision">single-line child stage</a>. Provide separate child destinations.</td>
</tr>
<tr>
<td><code>id</code></td>
<td>Optional graph ID. Defaults to <code>street-parcel-extraction</code>.</td>
</tr>
</tbody>
</table>
<p>The embedding must be planar and noded after endpoint substitution, with crossings and partial
overlaps already split. The reference route supports 4,096 stored street edge rows and 4,096
stored street positions independently, and 8,192 stored node rows. The single-invocation leaf
peel is limited to 8,192 directed slots. Active coordinates must be finite, and each nonzero
magnitude must lie between 2⁻⁴⁰ and the float32 value of 10¹², inclusive. This bounds the
exponent range used by the shared exact orientation predicate. Vertex matching is exact in
that range.</p>
<p>Allocate one source row per parcel slot and one half-edge word per output position. The feature
and polygon offset tables each have <code>parcelCapacity + 1</code> entries, and the ring offset table has
<code>ringCapacity + 1</code>. Parcel, ring and output position capacities each range from one to twice
the stored input position count. Capacity and view shapes are fixed at construction. Counts,
source diagnostics, edge endpoints and geometry can change on replay.</p>
<p>A certified face list publishes the largest prefix of whole parcels that fits all three output
capacities. Read only the live ranges indicated by <code>status.count</code> and the offset tables.</p>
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
<td>Whole parcels written.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Whole parcels in the certified result before destination truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Parcel, ring or output position capacity truncated the result.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>Tracing or noding reported loss, a source required count exceeds its live count, or a supplied piece certificate differs from one.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Source piece candidate loss.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Malformed live positions, piece rows or count headers, including required counts below live counts.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Unresolved boundary segments or uncertified walks.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One for a full certified result, including a valid empty graph.</td>
</tr>
</tbody>
</table>
<p>Inherited loss, malformed input or unresolved walks suppress parcel publication. The contributor
keeps input and output on the GPU and rewrites the status words on every execution.</p>
<p>{/* lens:GPUStreetParcelExtraction */}</p>
<h2 id="gpusyntheticroadscene"><code>GPUSyntheticRoadScene</code></h2>
<p>Import <code>GPUSyntheticRoadScene</code> from <code>@luma-contributors/analysis/gpu-network</code>. Use
<code>getGPUSyntheticRoadSceneShape(columns, rows, trackCount, stepsPerTrack)</code> to size the output views.
Pass one packed <code>uint32</code> track ID per track. Write the words from
<code>getGPUSyntheticRoadSceneParameterValues</code> into a caller-owned <code>uint32</code> <code>GPUParameterBuffer</code> with
<code>GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH</code> rows and pass its view as <code>parameters</code>.
Add the contributor with <code>graph.add(new GPUSyntheticRoadScene(props))</code>. Graph
dimensions, steps per track and view layouts are fixed at construction. Write new parameters or
track IDs in place to replay the graph. Repeated IDs generate identical tracks and contribute
separately to the counts.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Format and exact rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>topology.offsets</code></td>
<td><code>uint32</code>, <code>nodeCount + 1</code></td>
</tr>
<tr>
<td><code>topology.neighbors</code>, <code>topology.weights</code></td>
<td><code>uint32</code> and <code>float32</code>, <code>edgeCount</code> each</td>
</tr>
<tr>
<td><code>topology.nodePositions</code></td>
<td><code>float32x2</code>, <code>nodeCount</code></td>
</tr>
<tr>
<td><code>positions</code>, <code>cleanPositions</code></td>
<td><code>float32x2</code>, <code>pointCount</code> each</td>
</tr>
<tr>
<td><code>timestamps</code></td>
<td><code>float32</code>, <code>pointCount</code></td>
</tr>
<tr>
<td><code>trackOffsets</code></td>
<td><code>uint32</code>, <code>trackCount + 1</code></td>
</tr>
<tr>
<td><code>odPairs</code></td>
<td><code>uint32x2</code>, <code>trackCount</code></td>
</tr>
<tr>
<td><code>demand</code> (optional)</td>
<td><code>originNodes</code>: identity <code>uint32</code> over the node domain. <code>origins</code>, <code>destinations</code>: <code>uint32</code> per track. <code>flows</code>: <code>float32</code> unit demand per track.</td>
</tr>
<tr>
<td><code>traversedEdges.edges</code>, <code>traversedEdges.counts</code></td>
<td><code>uint32</code>, <code>traversedEdgeCount</code> and <code>trackCount</code>, respectively</td>
</tr>
<tr>
<td><code>edgeVolumes</code></td>
<td><code>uint32</code>, <code>edgeCount</code></td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td><code>uint32</code>, one row</td>
</tr>
</tbody>
</table>
<p>The native planar grid starts at <code>(0, 0)</code> and connects every horizontal and vertical neighbor.
Each block has one seeded diagonal, and every road has an arc in both directions. Nodes are
numbered with column varying fastest, CSR neighbor rows are sorted, and weights are the planar
segment lengths. The seed and scenario select the diagonals, while the stable track IDs also
key the starts, turns and noise. Reordering track IDs reorders the corresponding track rows
and preserves the graph and total volumes. Each track walks exactly <code>stepsPerTrack</code> edges
and excludes the reverse arc after its first step. Start and turn selection use a uint32
remainder, with a per-choice probability error below 2⁻³².</p>
<p>The scene emits fixes at fractions 1/4 and 3/4 along each directed edge. Each track starts at
time zero, and consecutive fixes are <code>timeStepSeconds</code> apart, including across edges.
Segment lengths can vary, so this describes regular sampling at variable speeds. Independent
uniform noise draws on the two axes displace each observed fix by up to
<code>roadSpacing * observationNoiseFraction</code> per axis. Before float32 rounding, the lower
displacement bound is inclusive and the upper bound is exclusive for positive noise.</p>
<p>Observation row <code>point</code> refers to the directed CSR edge row at
<code>traversedEdges.edges[Math.floor(point / 2)]</code>. Each track's first traversal is at
<code>trackOffsets[track] / 2</code>. The OD pair contains the start and end node rows and can repeat
the same node for a closed walk. The edge volumes count every traversal and sum to
<code>traversedEdgeCount</code>.</p>
<p>For map matching, use the topology, observed positions and track offsets with search bounds
that cover the declared noise. Opposing arcs can be observationally ambiguous. Compare
results with the ground truth using the matcher's direction and sub-track conventions.
For traffic assignment, the OD pairs support a separate shortest-path oracle. The headless
fixture uses a closed walk and a detour on a 2 × 2 grid. Its two unit demands have an
expected assignment of one edge traversal, while the generated routes have six walked
traversals.</p>
<p><code>columns</code> and <code>rows</code> each range from 2 through 256. At least one track is required.
<code>stepsPerTrack</code> ranges from 1 through 128, and the combined traversal count is at most
1,048,576. Each port uses its own physical buffer, and all views are packed and exactly sized.
Imported buffer identity uses the native handle when available, then the wrapper for native-less
imports or the graph handle for transients. Status accessors must preserve the destination
fields while they are read. The contributor declares up to 15 command nodes, including two for
optional assignment demand, and requires at least eight storage buffers per shader stage, subject to device binding and
dispatch limits. Keep caller-owned buffers alive through GPU execution and readback.</p>
<p>The first two parameter words contain <code>seed</code> and <code>scenario</code> in the full uint32 range.
<code>scenario</code> defaults to zero.
The last three contain float32 bit patterns. <code>roadSpacing</code> and <code>timeStepSeconds</code> each range
from 2⁻¹⁰ through 2¹⁶, inclusive. <code>observationNoiseFraction</code> ranges from 0 through 0.25.
<code>status.complete</code> is 1 for a usable scene. Invalid raw float settings clear it and fill every
float destination with NaN. The integer columns still regenerate from the current seed,
scenario and track IDs. The raw noise guard accepts either signed zero and rejects negative
subnormal encodings. Each submission overwrites every output.</p>
<p>{/* lens:GPUSyntheticRoadScene */}</p>
<p>{/* parameters: GPUSyntheticRoadScene generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusyntheticroadscene-parameters"><code>GPUSyntheticRoadScene</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUSyntheticRoadScene</code>.</p>
<ul>
<li>Packer: <code>getGPUSyntheticRoadSceneParameterValues(settings)</code>, writes <code>GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSyntheticRoadSceneParameterValues</code>:</p>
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
<td>-</td>
</tr>
<tr>
<td><code>scenario</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>roadSpacing</code> (optional)</td>
<td><code>number</code></td>
<td>Street block side length in scene coordinate units. Defaults to 100.</td>
</tr>
<tr>
<td><code>timeStepSeconds</code> (optional)</td>
<td><code>number</code></td>
<td>Seconds between consecutive fixes of a track. Defaults to 1.</td>
</tr>
<tr>
<td><code>observationNoiseFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Per-axis uniform noise amplitude as a fraction of roadSpacing. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpustreetparcelsubdivision"><code>GPUStreetParcelSubdivision</code></h2>
<p>Import <code>GPUStreetParcelSubdivision</code>, <code>getGPUStreetParcelSubdivisionParameterValues</code> and
<code>STREET_PARCEL_SUBDIVISION_CODES</code> from <code>@luma-contributors/analysis/gpu-network</code>. To enable the
stage during extraction, set <code>subdivision: {parameters: cutLine, output: children}</code> on
<code>GPUStreetParcelExtraction</code>. To use an existing result, add
<code>new GPUStreetParcelSubdivision({blocks, spatialContext, parameters: cutLine, output: children})</code>
after its producer. The optional <code>spatialContext</code> must use the same native or local planar frame
as the blocks. The standalone graph ID defaults to <code>street-parcel-subdivision</code>.</p>
<p>Pack <code>cutLine</code> as one <code>float32x4</code> row <code>[firstX, firstY, secondX, secondY]</code>. Its distinct endpoints
define an infinite directed line. Each endpoint has exactly two coordinates. After float32
rounding, coordinates must be finite and each nonzero magnitude must be between 2⁻⁴⁰ and
float32(10¹²), inclusive. Update the line buffer to move the cut on graph replay.</p>
<p>The pass assumes the extraction output's simple rings and coherent offsets. It supports simple
counterclockwise convex shells, including intermediate collinear vertices, with up to 8,192
stored parent slots, 8,192 ring slots and 8,192 stored positions independently. Each successful
cut produces two implicitly closed counterclockwise shells in parent-row order, with the
left-of-line child first. <code>sourceFeatureRows</code> stores the parent block row. Each live vertex's
<code>boundaryHalfEdges</code> word identifies the segment to its cyclic successor. A split street segment
keeps its directed half-edge word in both children. The new closing segment uses <code>0xffffffff</code>.</p>
<p>Axis-aligned cuts preserve the supplied constant coordinate. Both directions of a shared street
edge use the same endpoint order to compute the rounded hit. The sum of absolute area changes at
rounded street-edge hits is bounded by 2⁻²⁰ of the parent area. The stage uses a triangle inside
the convex parent to certify this bound. An oblique hit must also lie within perpendicular
distance 2⁻²⁰ times the larger axis extent of its source edge from the line. A cut is unresolved
if an interior hit rounds onto an endpoint or the stage cannot certify the area, distance or
side bounds. A line through a vertex and the block interior reuses that vertex in both children.</p>
<p>Allocate one <code>sourceFeatureRows</code> word per child slot, three offset tables of child capacity plus
one, one <code>boundaryHalfEdges</code> word per vertex slot and one <code>subdivisionCodes</code> word per stored
parent. Child capacity ranges from one to twice the stored parent capacity. Position capacity
ranges from one to the stored input position capacity plus four per stored parent. The pass
publishes the largest prefix of whole pairs that fits both budgets. Trailing offset entries repeat
the terminal offset. Read position and provenance values only within the live ranges.</p>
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
<td>Children written, in whole pairs.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Children required by all accepted cuts before capacity truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One or more accepted child pairs exceeded a destination budget.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>The source lacks a valid completeness certificate. This suppresses publication.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Candidate loss inherited from the source.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Malformed parent rows or an invalid line or count header.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Parents with a hole, an unsupported shell or an uncertifiable cut.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the input is complete, every parent is resolved and every required pair fits.</td>
</tr>
</tbody>
</table>
<p><code>STREET_PARCEL_SUBDIVISION_CODES</code> distinguishes <code>split</code>, <code>disjoint</code>, <code>tangent</code>, <code>unsupportedHole</code>,
<code>unsupportedShell</code>, <code>overflow</code>, <code>invalid</code> and <code>unresolved</code>. Supporting contact at a vertex or
along a boundary reports <code>tangent</code> and emits no children. <code>notProcessed</code> marks unused parent
slots or rows skipped for a failed input or line header. The attached stage checks graph
ownership, binding ranges and subdivision scratch before extraction registers scratch. Its
child destinations are disjoint from parent geometry and routing CSR.</p>
<p>{/* lens:GPUStreetParcelSubdivision */}</p>
<p>For a synthetic scene within the assignment origin-count and work budgets, bind
<code>GPUSyntheticRoadScene</code>'s optional <code>output.demand</code> views directly as <code>originNodes</code>,
<code>origins</code>, <code>destinations</code> and <code>flows</code>, together with the scene's <code>output.topology</code>.
Observed <code>edgeVolumes</code> count realized traversals and can be compared with the assignment
results.</p>
<p>{/* parameters: GPUStreetParcelSubdivision generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpustreetparcelsubdivision-parameters"><code>GPUStreetParcelSubdivision</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUStreetParcelSubdivision</code>.</p>
<ul>
<li>Packer: <code>getGPUStreetParcelSubdivisionParameterValues(first, second)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>first</code> (<code>readonly [number, number]</code>)</li>
<li><code>second</code> (<code>readonly [number, number]</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};