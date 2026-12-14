# Bounded network optimization and trajectory analysis

Import from `@luma-contributors/analysis/gpu-network`. Import from `@luma-contributors/analysis/gpu-spatial-analysis`.

These graph contributors implement the supported modes below. They accept explicit packed views;
the application owns preparation, uploads, graph compilation, submission and optional readback.
No contributor creates a CPU numerical fallback or combines source batches implicitly. Build one
contributor per independently prepared batch when source partition boundaries must remain distinct.
All outputs are caller-owned. Graph scratch is transient and graph-owned.

| Backlog | Contributor | Implemented contract | Limits and exclusions |
| --- | --- | --- | --- |
| NW01 | `GPUNetworkPointRouting` | Batched static paths between fractional positions on identified directed edges; legal incoming/outgoing turn states, per-turn penalties, same-edge forward travel, parallel-edge identity, edge predecessor provenance | Reference mode: 128 edges, 4096 explicit turns. Scalable mode: device binding and command-budget limits. Fractions retain the selected directed-edge state even at endpoints. Reverse direction requires a separate directed edge. Snapping, reverse-edge discovery, and arbitrary restriction history are caller preparation. |
| NW02 | `GPUNetworkFlow` | Integral maximum flow, residual source cut, edge-aligned feasible flow, flow/cut equality certificate and optional path decomposition. Unit capacities provide edge-disjoint paths. | The reference solver accepts 128 nodes, 1024 original directed edges and total capacity at most 16,777,215. The parallel solver accepts up to 30 million nodes/edges and total capacity at most 4,294,967,295, subject to device binding and command-budget limits. Opt into [parallel path decomposition](#parallel-flow-path-decomposition) separately. Explicit reverse residuals preserve antiparallel edges. |
| NW03 | `GPUNetworkFlow` with `costs`, `prepareGPUNetworkFlowDemands`, [`GPUNetworkCirculation`](#gpunetworkcirculation) | Minimum-cost requested/maximum flow and balanced-demand preparation. The circulation contributor accepts signed costs and edge lower bounds and returns an exact signed 64-bit objective. | `GPUNetworkFlow` accepts nonnegative original costs ≤32767. Circulation is a reference solver for ≤128 nodes, ≤1024 original edges, total upper capacity ≤16,777,215 and ≤256 committed iterations. |
| NW04 | `GPUNetworkLouvain` | Sparse parallel weighted directed/undirected modularity, quotient coarsening, objective trace and convergence; legacy dense reference | See [Louvain limits](louvain.md#parameters-and-limits) for sparse addressing, per-binding storage, dense-reference and command-budget bounds. This is a modularity heuristic, never a global optimum certificate. |
| NW05 | `GPUNetworkFacilityOptimization`, `GPUCapacitatedPMedian` | Exhaustive unsplit assignment, backup coverage and p-dispersion in `GPUNetworkFacilityOptimization`. Fractional transportation with a certified lower bound and opt-in whole-demand search with separate proof status in `GPUCapacitatedPMedian`. | Both accept at most 16 facilities and 64 demand rows. `GPUNetworkFacilityOptimization` has a 2^20 candidate cap. `GPUCapacitatedPMedian` has a 1,024 transportation arc cap and allows up to 16,384 whole-demand search steps. |
| NW06 | `GPUNetworkTimeRouting`, `prepareGPUNetworkRestrictionStates`, [`prepareGPUNetworkTransitFeed`](./operators.md#prepare-a-transit-timetable) | FIFO costs, first-sample waiting, forbidden-sequence states and original-edge provenance, plus [departure windows and transit timetables](./operators.md#routes-with-departure-windows-or-timetables). The host helper packs caller-supplied trip and stop-time rows, dated service calendars and exceptions, overnight times, and exact frequencies. | GPU: ≤256 states, 4,096 transitions and 65,536 sweeps. FIFO piecewise mode allows 2–256 samples per transition. The feed helper uses whole seconds through 2^24 and permits zero-time same-stop transfers. |
| NW07 | `GPUNetworkRationalAccess` | Congestion equalization with integral/fractional demand, fractional/absolute shift caps, unserved demand and explicit equilibrium gap | ≤64 origins,32 facilities,4096 cycles; f32 demand total ≤2^24. Integral rounding stalls remain unconverged. Fractional conservation has f32 rounding tolerance. |
| RO-NW-08 | [`prepareGPUNetworkMultimodalTransfer`, `uploadGPUNetworkMultimodalTransfer`, `readGPUNetworkMultimodalJourney`](./operators.md#walk-access-and-egress-for-timetable-routes) with `GPUNetworkTimeRouting` | Directed walking access and egress, explicit alight-to-board transfers with mode-change duration, timetable rides and an optional direct walk. Settled readback returns leg provenance, boarding waits and unreachable status. | One origin and one destination, 1–127 stops, up to 4,096 combined transitions and 65,536 sweeps. Whole seconds through `2^24`. Static walk costs and allowed transfers are caller-supplied. |
| MV01 | `GPUTrajectoryKalman`, `prepareGPUTrajectoryObservations` | Isotropic or full correlated 4x4 Kalman/Joseph covariance and RTS smoothing; explicit WGS84 local-plane/bigint epoch preparation | Linear planar constant velocity; sequential per track, parallel across tracks. Local tangent projection is explicit and drops height/curvature, not an automatic CRS choice. |
| MV02 | `GPUTrajectoryRestriction` | Rectangle/polygon-ring restriction, holes, open/closed/half-open endpoints, compact/merged intervals and analytic pairwise within-distance intervals | Planar linear interpolation; ≤128 polygon vertices, ≤256 slots/segment. Pairwise static query topology, ≤65536 slots/pair. Gaps/invalidity/capacity are explicit; no geodesic interpolation or general temporal SQL algebra. |
| MV03 | `GPUTrackSimilaritySearch` | Admissible DTW/Fréchet/LCSS bounds, stable GPU survivor compaction, bounded DP scratch and exact threshold top-k with pair provenance | Explicit candidate index/pair batches; no implicit all-pairs/spatial-index construction. Top-k is among supplied threshold-matching pairs, not unseen trajectories. No densification or geographic metric. |

## Completion, validity and provenance

`GPUNetworkFlow.output.summary` has eight uint32 words: valid input, complete search, flow value,
unserved requested flow, augmentation count, cost as float32 bits, residual cut capacity, and cut
certificate. `complete=0` means the feasible flow is an incumbent. An incomplete positive unserved
amount does not prove infeasibility. `complete=1` means either the requested value was attained or
no residual source/sink path remains. Only `cutCertified=1` proves the reported maximum-flow value.
Minimum-cost optimality is conditional on valid/complete input and the supported nonnegative
original-cost model. Original-edge output order preserves capacities and provenance without
merging parallel or antiparallel edges.

The explicit/reference route uses one serial invocation and is construction-limited to 128 nodes,
1024 original edges and 65536 augmentations (default 1024). Its reviewed contract allowance names
all three serial axes at that kernel's invocation count; it does not apply to parallel kernels or
relax any constructor limit. Reaching the augmentation budget still publishes the feasible flow
and its existing incomplete/iteration-limit status.

The contributor captures compile-time counts, solver choices and nested input/output/status port
maps before validation. The GPU operation and CPU twin likewise capture counts and graph value
names before deferred execution. Later mutation of the caller's props cannot enlarge the reference
kernel or redirect its writes. Graph views and buffers keep their identities: callers still change
per-frame values by updating their contents, rather than replacing entries in a props object.

Point routing reports 0 for a complete query, 1 for invalid data and 2 for an iteration-limited
query. The query's `predecessorEdges` row preserves the winning route, including a legal cycle
when the source and destination are the same edge and the destination fraction is behind the
source fraction. For that returning route, the source entry records the final incoming edge.
To reconstruct it, begin at the destination, follow at least one predecessor, and stop on reaching
the source. Direct same-edge travel and unreachable labels retain `0xffffffff`; use the cost
and status to distinguish them. All other source entries retain the sentinel.
Time routing reports `[valid, converged, chosenTargetState, arrivalTimeBits]`. Only a valid
converged search can establish that an infinite distance is unreachable. Use the prepared
`originalEdges` array to map predecessor transitions back to the original directed edges.

The [Louvain guide](louvain.md) defines summary/trace layouts, completion status and the
differences between sparse parallel, dense reference and CPU execution. Compare objective and
partition invariants rather than label IDs. A budget-limited partition remains a heuristic incumbent.

Facility optimization reports `[valid, feasibleIncumbent, enumerationComplete, examinedCandidates]`.
When enumeration is complete, a feasible incumbent is the exhaustive optimum for the supplied f32
objective comparisons; no incumbent then certifies infeasibility for this bounded model. When
incomplete, neither conclusion follows. Objective is NaN without a feasible incumbent. Backup
coverage without `selectCount` first minimizes the facilities needed to cover every demand row,
then maximizes the demand with at least two covering facilities at that count. Supplying a count
instead fixes that count. P-dispersion maximizes the minimum selected pair distance and requires
symmetric costs and at least two facilities. Capacitated p-median assigns whole demand rows,
minimizing demand-weighted distance with individual capacity constraints. A facility's exact sum
of nonnegative float32 demand must be at most its float32 capacity. Assignments are published only
for capacitated p-median; other modes leave the assignment sentinel intact.

All modes enforce at most 16 facilities, 64 total demand rows and 1,048,576 total candidates
at construction. The candidate space is `2^facilityCount` for backup coverage and p-dispersion,
or `facilityCount^demandRows` for capacitated p-median. These bounds apply together: with one
facility, p-median accepts 64 demand rows and rejects 65 even though the candidate count is one.
`maximumCandidates` only shortens the examined prefix after these checks. It does not admit
a larger candidate space or more demand rows.

Candidates are scored independently in batches that reuse one score buffer. Each candidate
retains input row order for float32 objective sums. Capacity comparisons use a bounded integer
comparison near capacity or at extreme demand magnitudes. Hierarchical reductions select
the lowest original candidate index on objective ties, including ties across batches. A partial
`maximumCandidates` still examines exactly the original enumeration prefix; batch padding does
not count as examined work. Every encoding resets the cursor, incumbent and validation status.
The number of assignments remains exponential in demand count for capacitated p-median; batching
bounds scratch storage rather than changing the search complexity.

RAAM parameters are `[tau, rho, initialStep, minimumStep, halfLife, gapTolerance]`. Travel costs are
divided by tau, and supplies are multiplied by rho. To use global mean demand/supply normalization,
compute and supply rho explicitly. Inputs require positive finite supplies; unreachable costs are
positive infinity. Missing/negative costs are invalid. Nonintegral demand requires `demandMode: 'fractional'`. Demand conservation
is `sum(assignments[origin,*]) + unservedDemand[origin] = demand[origin]`. Scores are NaN for
unserved and zero-demand origins. Final scores use final loads rather than the preceding cycle's
loads; this deliberately avoids the stale final cost in the reference `iterate_raam` implementation.
The reported gap is maximum used-facility cost minus minimum reachable cost. Equilibrium status
does not hide unserved rows; inspect both outputs. `stepMode: 'fraction'` caps a fraction of each origin's demand; `'absolute'` caps a demand amount.
Integral mode floors equalizing shifts and uses round-to-even early inflow scaling. Fractional mode
retains continuous shifts and does not round early inflow scaling.

## Trajectory conventions

Kalman parameters are acceleration spectral density, positive measurement variance, nonnegative
initial velocity variance and maximum gap, where 0 means no limit. Process covariance is
`q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]`. A new segment starts with the first measured position and zero
velocity. Missing positions produce prediction-only steps after initialization; no state is
invented before the first measurement. Nonfinite timestamps or backward time produce invalid
estimates and reset initialization. Equal timestamps are supported as repeated measurements.
The raw observations, filtered outputs and optional smoothed outputs remain separate. For both
estimation and restriction, `trackOffsets` must form a complete nondecreasing partition: first offset zero,
last offset observation count, and every intermediate offset inside that range. Overlapping or
incomplete partitions are outside the input contract; outputs outside supplied track spans are not
implicitly initialized.

For host arrays, pass `storage: 'compact'` in the input to `computeTrajectoryKalmanOnCPU` to
enforce that partition. A single `[0]` offset represents zero tracks over zero observations. The
host function defaults to `storage: 'resident-capacity'`, which clamps offsets to the observation
count and leaves unowned rows zero.

State rows are `[x,y,vx,vy]`. Covariance rows are `[positionVariance,covariance,covariance,velocityVariance]`,
shared by the independent x and y axes. Status bits are reset=1, prediction-only=2, invalid=4,
RTS fallback=8. A singular or nonfinite backward solve, or a nonfinite backward correction,
retains both the filtered state and filtered covariance for that row and marks bit 8. The next
backward step consumes that retained row. Noise units must match coordinates and
relative seconds. Subtract a nearby epoch before converting timestamps to f32. Far from one epoch,
pass `timestamps` as `uint32x2` Int64 `(low, high)` words instead: each step is differenced exactly and
only then converted to f32, so 10 Hz samples stay 0.1 s apart however far they are from the epoch.
Set `timeUnitsPerSecond` (default 1, for example 1000 for epoch milliseconds) so the model keeps
running in seconds. Restriction word `timestamps` need a per-frame `timeOrigin` (`[low, high]` uint32):
`minimumTime`, `maximumTime` and the output intervals are f32 relative to it, so keep the origin
near the window. `maximumGap` is always in the timestamps' unit: relative seconds for f32 Kalman
`timestamps`, the word unit (for example milliseconds) for word times. 0 means no limit in both contributors.
Kalman and restriction also read the trajectory port (`timestamps`, `trackOffsets`) with an optional
`temporalContext`; Kalman then takes `timeUnitsPerSecond` from `context.unit`, for float32 `timestamps` too.
Both also take an optional `spatialContext` that resolves to planar coordinates (the default); a
longitude-latitude, grid or topology context throws at construction. Kalman and a restriction with
a distance predicate additionally need the native metric and reject `local-lambert-equal-area` frames.
The per-observation `status` words document every bit in `GPU_TRAJECTORY_KALMAN_STATUS` and
`GPU_TRAJECTORY_RESTRICTION_STATUS`.

Restriction parameters are `[minTime,maxTime,minX,minY,maxX,maxY,maxGap]` (`maxGap` 0 means no limit). Nonstationary segments
need strictly increasing timestamps; equal-time equal-position rows are singletons. Crossing
intervals preserve their original segment row, so adjacent endpoints can appear in both rows.
Status bits are interval=1, singleton=2, invalid=4, unsupported gap=8, full temporal support inside=16,
temporal support=32. Per-track relationships are `[ever,always,supportRows,unknownRows]` with
`0xffffffff` for unknown. Zero common temporal support gives unknown for both predicates.
A known inside witness establishes ever=true despite other unknown rows; a known outside witness
establishes always=false. Unknown gaps are never treated as straight-line observations.

Similarity search returns evaluated distance, endpoint lower bound, threshold match and status.
Status 0 means the existing dynamic program ran, 1 means safely pruned, 2 means invalid input and
4 means dynamic-program capacity exhaustion and 8 means survivor-capacity exhaustion. Pruned distances are NaN. The lower bound is the
maximum of first/last endpoint distances: every admissible DTW or Fréchet coupling includes both
endpoints, including with a band. A conservative f32 margin retains threshold-neighbor cases.
Band-disconnected DTW results can be infinity with evaluated status and match=false. LCSS instead accepts a minimum normalized similarity threshold and reports `similarity` and
`upperBound`. Every matched element must have at least one eligible counterpart, so the minimum
of eligible-element counts divided by the shorter track length bounds normalized LCSS from above.
The bound considers tolerance and ignores the band conservatively, and costs O(n*m); it saves dynamic-program work and
scratch for rejected pairs. An exclusive GPU prefix scan compacts surviving pairs in original order;
`survivorCapacity` bounds the dynamic-program dispatch/scratch. Overflow pairs have status 8 and NaN,
never a false nonmatch. Optional `survivorSummary` is `[required,evaluated,overflow]`.
`topK` returns original pair row IDs ordered by distance (or descending LCSS), then row ID for ties.
`topKSummary` is `[written,complete]` per query; invalid/overflow pairs make that query incomplete.
The supplied pair arrays are the candidate index and stable provenance; batching is explicit.

## Evidence and remaining gates

The independent generator is
[`network-movement-coverage.py`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-coverage.py),
with committed
[`network-movement-coverage.json`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-coverage.json).
It pins NetworkX 3.5 and NumPy 2.2.6. Network flow and modularity fixtures call NetworkX directly;
Kalman fixtures are independent dense matrix compositions, not MovingPandas calls. Tests also
check conservation, reverse residual cancellation, self-loops, a greedy-allocation counterexample,
iteration exhaustion, missing measurements, covariance symmetry, gaps, zero support, threshold
ties, and mutable input updates. Node tests audit shader parsing, reserved identifiers and the
portable eight-storage-binding limit.

The selected RAAM source is
[`access` v1.1.9 `raam.py`](https://github.com/pysal/access/blob/v1.1.9/access/raam.py);
the implementation here is independent and exposes final-load and convergence semantics explicitly.
The additional [advanced generator](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-advanced.py)
calls MovingPandas 0.22.4/StoneSoup 1.8 smoothing and polygon clipping, tslearn 0.6.4 Euclidean-cost
DTW/LCSS, similaritymeasures 1.3.0 Fréchet, access 1.1.9 RAAM, and spopt 0.7.0/PuLP 3.3.0 CBC facility models directly. It also includes an
independent full-covariance NumPy solve, pyproj ECEF projection, and NetworkX virtual-split/time-expanded
routing equivalents. A separate [server generator](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/network-movement-postgres.py)
executes PostgreSQL 16.6, PostGIS 3.5.3, pgRouting 3.8.0 and MobilityDB 1.2.1 directly.
Its [saved results](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-postgres.json)
cover directed fractional same-edge, parallel-edge and unreachable routes; polygon holes;
all four time endpoint policies; continuous encounter intervals; and absent common support.
SQL NULL unreachable costs map to infinity, and NULL temporal relationships map to `0xffffffff`.
The crossing fixture exposes a MobilityDB 1.2.1 difference: `aDwithin` returns true while
`always_eq(tDwithin(first, second, 1), true)` returns false. The GPU's full-common-support
always semantics match the latter. Both raw server results are preserved; blanket compatibility
with `aDwithin` is not claimed. Valhalla parity and broad-device coverage remain untested.

The isolated native reference stack used the official PostgreSQL 16.6 and PostGIS 3.5.3 source
archives, pgRouting tag `v3.8.0`, and MobilityDB tag `v1.2.1`. PostgreSQL configured with
`--without-readline --without-icu --without-zlib`; PostGIS omitted raster, topology, protobuf
and address standardizer. GEOS 3.14.1, PROJ 9.9.0, JSON-C 0.18 and GSL 2.7 came from an
existing isolated environment, with Boost 1.87 headers for pgRouting. Core PostGIS library,
control and new-install SQL targets avoided an unrelated raster upgrade-script generation
failure. On macOS, pgRouting's installed `.so` bundle needed a `.dylib` symlink for PostgreSQL's
loader. No reference algorithm source was changed. The local socket-only stack peaked at
505 MB and was removed after fixture capture. Reproduction needs these extensions installed;
the generator accepts `--psql` and standard `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` settings.

The [benchmark fixture](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/fixtures/network-movement-benchmark.json)
records 30 workloads on Apple Metal3 WebGPU, including all nine contributors and 4096 trajectory
pairs. Upload/preparation, compilation, first execution, three warm executions and readback are
separate. Full-survivor 4096-pair Fréchet took median 5.2 ms; 205 survivors took 1.1 ms with bounded
scratch. This selectivity comparison is not a CPU speedup claim. Dense Louvain at 32 vertices took
28.9 ms and remains a correctness-oriented bounded solver. See the
[measurement notes](network-movement-benchmarks.md) for workload-specific limits.

## Advanced input and output layouts

For piecewise routing set `costModel: 'piecewise-arrival'` and `samplesPerTransition >= 2`.
Each transition has a fixed-width sequence of `[departure,arrival]` pairs. Departure samples must
strictly increase, arrival samples must not decrease, and arrival must be at least departure.
The earliest label before the first sample waits until that sample; inside the sampled domain,
arrival is linearly interpolated; after the last sample, the final travel duration remains constant.
`waitingPolicy: 'wait-until-first-sample'` makes that behavior explicit. The entire cost curve is FIFO,
so later labels cannot improve a state and the earliest-label relaxation is sound.

`prepareGPUNetworkFlowDemands` takes balanced integer net demands (positive=inflow, negative=supply),
adds zero-cost super-source/sink arcs and returns explicit upload arrays. The first `originalEdgeCount`
flow outputs retain original-edge provenance. Optional `exactCost` contains `[low32,high32]` with no
integer rounding inside the documented capacity/cost envelope.
The adapter returns `solver: 'reference' | 'parallel'`; forward it with the expanded arrays to the
contributor. The default `solver: 'auto'` chooses reference only when the expanded problem has at
most 128 vertices, 1024 edges and total capacity 16,777,215, including both super arcs. Thus 126
input vertices can use reference; 127 require parallel. Explicit `solver: 'reference'` enforces
those expanded limits, and `'parallel'` opts in even for small inputs. Parallel expanded shape is
bounded at 30 million vertices/edges and total capacity 4,294,967,295; device bindings and command
budgets still apply at contributor construction. Original costs must be nonnegative integers no
larger than 32767 for reference or `min(32767, floor(2147483646 / expandedNodeCount))` for parallel.

Optional `GPUNetworkFlow.output.paths` decomposes the **final feasible flow**, including after
reverse cancellation, into simple source-to-sink paths with integral volumes. The path capacity
is `paths.volumes.length`. By default, the reference decomposer accepts at most 128 expanded
vertices and 1024 expanded edges, including super arcs, and a capacity from 1 to 1024 with either
flow solver. Set [`pathDecomposition`](#parallel-flow-path-decomposition) to opt into the
parallel decomposer.
Allocate `lengths` with that capacity, `edgeRows` with `capacity * (nodeCount - 1)` words, and
each `status` field (including `status.count`) with one word, all in distinct uint32 buffers. Each path occupies
`nodeCount - 1` edge slots; only its first `lengths[row]` slots are used. Unused edge slots are
`0xffffffff`; unused lengths and volumes are zero. Edge rows refer to the expanded input edge
list, so retain rows below `originalEdgeCount` to recover the original demand paths. Paths
retain their supply/demand endpoints via the adjacent super arcs. Circulating flow is omitted.

The reference tie rule applies to a fixed final flow. Repeatedly run breadth-first search over
positive remaining flow, visiting queued vertices in FIFO order and each vertex's outgoing edges
in ascending input row order. Keep the first predecessor, emit the discovered path with
its bottleneck volume, subtract that volume and repeat. Thus the unit diamond emits both paths
with volume 1; where two branches merge and split again, the earliest source branch is paired
with the earliest sink branch. Equal-cost solvers can allocate different final edge flows; the
tie rule does not promise the same decomposition when their final edge flows differ.
Breadth-first order matters when capacity drops paths: with unit edges `0→1`, `1→2`, `0→2`
in that input order and a request of two units, capacity 1 retains edge row `[2]` (length 1,
volume 1), with `requiredCount = 2` and `overflow = 1`. An edge-ordered depth-first walk would
retain `[0,1]` instead and does not implement this tie rule.

`paths.status.requiredCount` counts extracted paths before capacity truncation.
`paths.status.count = min(requiredCount, capacity)`, and `overflow = 1` when paths were dropped.
Counting continues after the output fills. The count is exact when decomposition finishes and a
lower bound when its own budget runs out. The optional one-word `status.iterationCount` in the GPU
contributor and both graph operations equals `requiredCount`. The required
`invalidCount`, `converged` and `iterationLimitReached` fields propagate the solver's status:
an exhausted augmentation/phase/search budget publishes the partial feasible paths with
`converged = 0`, `iterationLimitReached = 1`. Path capacity loss sets `overflow` independently
of convergence. A solved infeasible request can converge with fewer paths than requested;
check `summary.unserved` as well. Zero demand produces a complete empty decomposition even
with a zero augmentation budget. Invalid problems publish no paths and `invalidCount = 1`.
Every encoding clears all path slots and status words before publishing the current result.

Both graph operations use `pathCapacity` together with the same `output.paths` port map.
The pure `computeNetworkFlowOnCPU` enables the matching `result.paths` with `pathCapacity`.
Both operations accept `edgeCount = 0`, matching the contributor and pure CPU solver; `flow`
then has zero rows. For two distinct vertices, no edges and a request of one unit, the solve
converges with value 0 and unserved demand 1. Optional paths have `status.count = 0`, zero
lengths and volumes, `0xffffffff` edge padding, `requiredCount = 0` and `overflow = 0`.
An unmet request after residual exhaustion is complete, so `iterationLimitReached = 0`.
All explicit solver budgets retain their solver-specific meaning: `maximumAugmentations` binds
reference and costed successive-shortest-path; `maximumRelabels` binds uncosted parallel flow;
`maximumCostPhases` binds primal-dual. `maximumRelaxationRounds` binds parallel searches.
Reference decomposition exhausts the incumbent in at most one path per expanded edge. Parallel
decomposition has its own extraction and search budgets. Path capacity truncates published rows
independently of the solve and the decomposition budgets.
On both backends, each uncosted/primal-dual phase recomputes sink-rooted labels, performs
bounded forward discharges, and returns stranded excess before committing the feasible flow.
Returned source excess is available to the next phase. For the demand-2 diamond with
capacities `[2,2,1,1]`, one phase sends one unit and reports an incomplete incumbent; two phases
send both units and converge. Either branch can carry the first unit under GPU atomic ordering.
`maximumRelaxationRounds` separately bounds the sink-rooted search, forward discharge, excess
return and final source-rooted cut search, including an unchanged sweep to certify each search.
Serving a finite request still converges when the final cut search exhausts its budget;
`summary.cutCertified` stays zero in that case.

`solver: 'reference'` rejects `maximumRelabels`, `maximumRelaxationRounds`, `maximumCostPhases`
and `mode` in the contributor, both operation constructors and the pure CPU entry point.
Errors identify the contributor/function ID and incompatible prop. When paths are enabled, supply
all `output.paths` columns and its `status` object with every required field listed above. Missing
fields produce ID-prefixed errors naming the full path (for example, `output.paths.status` or
`output.paths.volumes`).

Point routing accepts optional `turnPenalties: float32[turnCount]`, aligned with its allowed
`turns: uint32x2[turnCount]`. Keep `costs` as the separate base-edge costs. Omitting penalties
retains zero-penalty routing. Every penalty must be finite and nonnegative; invalid contents set
per-query status 1. Traversing a turn pays its penalty plus the following edge cost. Entering a
partial destination pays the full penalty plus only `targetFraction * destinationBaseCost`.
For two incoming edges with base cost 2, source fraction 0.5, and penalties 7 and 1 into a base-cost
10 destination at fraction 0.25, the query costs are 10.5 and 4.5. This applies to both GPU modes,
the graph operation and the CPU twin.
Negative or non-finite base costs close individual edges. Turns touching closed edges are skipped;
a query with a closed source or destination has status 1, while queries between open edges remain
usable. Both forms publish the cost-attaining parent of the partial destination, including when
large full-edge costs round competing parents to a tie. An explicit CPU `maximumRelaxations`
binds the solve: reference counts turn scans, scalable counts rounds of up to 64 synchronous hops.
Status 2 reports exhaustion; a zero budget retains direct same-edge travel and leaves every parent
unset. Without an explicit budget the CPU solve continues to a fixpoint.

`prepareGPUNetworkPointRoutingTurns({offsets, neighbors, weights, costs, overflow})` adapts explicit
read-back arrays from `GPUNetworkLineGraph` to `{turns, turnPenalties}` for upload. Pass the line
graph's overflow word: incomplete graphs throw. The adapter reads only active CSR slots, omits
closed arcs (`weights=-1`), and separates each full arc weight into its following base cost and
penalty. Prefer requesting the producer's optional `output.turnPenalties: float32[arcCapacity]`
and passing that read-back column as the adapter's optional `turnPenalties` input: it preserves
small turn costs before adding a large base-edge cost. Without it, subtraction is a fallback and
the recovered penalty retains only the precision of the supplied float32 arc weight. This
host helper performs no implicit submission or readback; applications can also prepare pair and
penalty arrays directly.

For full Kalman covariance set `covarianceMode: 'full'`; parameters are
`[qxx,qxy,qyy,rxx,rxy,ryy,vxx,vxy,vyy,maxGap]`. Process/velocity covariance must be positive semidefinite;
measurement covariance must be positive definite. Covariance outputs contain **four float32x4 rows
per observation**, the column-major 4x4 covariance in `[x,y,vx,vy]` state order. Full RTS uses a pivoted
4x4 inverse. A singular or nonfinite backward solve, or a nonfinite correction, sets RTS
fallback bit 8 and retains both the filtered state and filtered covariance for that row. The
next backward step consumes that retained row.
`prepareGPUTrajectoryObservations` transforms WGS84 longitude/latitude through ellipsoidal ECEF
into an explicit local east/north plane and subtracts a bigint epoch before float32 conversion.
Its `spatialContext` describes planar meters; `projection.origin` is a captured longitude/latitude
degree tuple. It performs no filtering or GPU readback.

The two time columns have different metadata and are alternative Kalman `timestamps` bindings:

| Prepared column | Graph format and binding | Unit and absolute origin |
| --- | --- | --- |
| `times` | scalar `float32`, bind as Kalman `timestamps` | Elapsed **seconds**; `timesMetadata` retains exact `epochTicks` and `epochUnitsPerSecond` |
| `timeWords` | `uint32x2`, bind as Kalman `timestamps` | Absolute source ticks in signed Int64 `(low, high)` words; `timeWordsTemporalContext` describes the source tick unit |

For source timestamps `[1000500n, 1001500n]`, choose `epoch: 1000500n` and
`unitsPerSecond: 1000n`. Preparation gives `times = [0, 1]` and
`timeWords = [1000500, 0, 1001500, 0]`. The exact origin is 1,000.5 seconds.
Rounding it to integer second 1,000 loses half a second: adding elapsed `[0,1]` would recover
`[1000,1001]` rather than `[1000.5,1001.5]` seconds. Therefore `timesTemporalContext` is undefined
for this epoch; preserve `timesMetadata` rather than inventing an integer-second epoch.

After explicitly importing the arrays, use either binding (with the other required Kalman props):

```ts
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {prepareGPUTrajectoryObservations} from '@luma-contributors/analysis/gpu-spatial-analysis';

const prepared = prepareGPUTrajectoryObservations({
  longitudeLatitude: [0, 0, 0, 0], timestamps: [1000500n, 1001500n],
  epoch: 1000500n, unitsPerSecond: 1000n, origin: [0, 0]
});

// Pass views of the explicitly uploaded prepared.times and prepared.timeWords arrays.
export function getPreparedKalmanTimeBindings(
  elapsedTimesView: GraphDataView<'float32'>,
  absoluteTimeWordsView: GraphDataView<'uint32x2'>
) {
  const elapsedTimeBinding = {timestamps: elapsedTimesView}; // seconds; default tick rate 1
  const absoluteTimeBinding = {
    timestamps: absoluteTimeWordsView,
    temporalContext: prepared.timeWordsTemporalContext, // int64-words, millisecond, Unix epoch
    timeUnitsPerSecond: 1000
  };
  return {elapsedTimeBinding, absoluteTimeBinding, elapsedMetadata: prepared.timesMetadata};
}
```

Word context is available for 1, 1,000, 1,000,000 or 1,000,000,000 ticks/second; for other rates
bind words with the explicit `timeUnitsPerSecond`. Do not apply the source millisecond rate to
the elapsed-seconds column. Process noise and velocity retain per-second units; `maximumGap`
uses the selected timestamp column's unit.

For polygons, append flattened ring coordinates after the seven restriction parameters and set
`polygonRingVertexCounts`. Rings close implicitly; even-odd parity supports holes regardless of ring
orientation. Valid simple rings are caller-owned topology. A point is on the polygon boundary only
when its exact orientation against an edge is zero inside the edge's bounding box, the same exact
predicate `GPUZoneEvents` uses; there is no tolerance band, so a fix 5 cm from a 100 km edge is
strictly inside or outside. A point where the segment crosses an edge, and a piece of the segment
that runs along an edge, are on the boundary by construction and follow `geometryBoundary`. Whether
a segment meets an edge is decided from the exact sides of the two fixes against the edge and of the
edge's two ends against the segment, so a segment that passes a vertex without touching it reports
nothing and one that runs through a vertex reports one touch. Only the position of a crossing that
exists is f32, so interval end times carry f32 rounding. The two
contributors still differ for a fix exactly on the boundary: here `geometryBoundary` decides,
while `GPUZoneEvents` breaks the tie by its perturbation rule. `timeBoundary` selects closed, open, left-closed or right-closed;
`geometryBoundary` selects closed/open. Status adds start-open=64,end-open=128,capacity-exceeded=256.
`intervalsPerSegment` controls fixed output slots. Absent slots contain NaN/zero status. Relationships
are computed from all classified support even if interval slots overflow.

Optional compact outputs retain interval positions and `[firstSourceRow,lastSourceRow]` provenance.
`mergeIntervals` unions connected intervals across segments of the same track, preserving open joints
and track boundaries. `compactSummary` reports `[required,written,overflow]`; when source slots already
overflowed, required is a lower bound and overflow includes the number of truncated source segments.
Compaction/union is a bounded sequential GPU stream, not an implicit CPU filter.

For temporal within-distance predicates set `pairwiseTracks` to explicit track-ID pairs and
`intervalsPerPair` to output capacity; parameters[2] becomes maximum distance. Output rows are
pair-major compact interval slots and relationships are per pair. The kernel analytically solves
squared relative distance on each overlapping linear segment; output positions belong to the first
track. Repeated segment endpoints may appear in adjacent intervals. Zero common support is unknown;
unsupported gap interiors are unknown, never bridged. This is planar within-distance (distance zero
also supports equality), not the full set of MobilityDB temporal predicates.

`addTrackQualityRecipe` defaults to `speedOutlierMode: 'point-centred'` for bit 4 (`excessiveSpeed`).
An interior fix is flagged when both adjacent steps fail the speed test. An endpoint is flagged when
its only step fails and the next step inward is absent or passes. Both endpoints of a fast two-fix
track are flagged because that one step cannot distinguish between them. A one-fix track has no
speed flag. Two consecutive interior fixes displaced together can both escape detection in a single
pass if the step between them passes.

Set `speedOutlierMode: 'step'` to audit arriving segments. Each failing step flags its destination,
including the recovery fix after an isolated outlier. The first row has no arriving step. The
recipe accepts `'point-centred'` and `'step'` and rejects other mode values at construction.
Omitting the mode can change speed flags and per-track counts for callers that relied on the
previous step default.

### Decoded Arrow tracks

`prepareTrajectoryObservationsFromArrow` packs named columns from a decoded Apache Arrow
`Table` on the host. Request Arrow output from loaders.gl with `csv.shape: 'arrow'` or
`parquet.shape: 'arrow'`. If the loader wraps the table, pass its `data` field. For decimal
nanosecond ticks in CSV, keep the column as text with `csv.dynamicTyping: false` and set
`timestampUnit: 'nanosecond'`.

```ts
import type {Table} from 'apache-arrow';
import {prepareTrajectoryObservationsFromArrow} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function packTracks(decodedTable: Table) {
  return prepareTrajectoryObservationsFromArrow({
    table: decodedTable,
    trackIdColumn: 'vehicle',
    longitudeColumn: 'lon',
    latitudeColumn: 'lat',
    timestampColumn: 'fix_time',
    timestampUnit: 'nanosecond',
    origin: [120, 0]
  });
}
```

Arrow Timestamp columns supply their own unit, and Arrow Date columns normalize to milliseconds.
If you supply `timestampUnit` for either, it must agree with that unit. Localize timezone-free
Arrow timestamps upstream, or set `assumeNaiveTimestampsAreUTC: true` when they already represent
UTC wall-clock time. Integer columns, safe integer numbers and decimal integer text require an
explicit `timestampUnit`. Ticks and any explicit `epoch` must fit signed Int64, in seconds,
milliseconds, microseconds or nanoseconds. A physical Arrow Null timestamp column defaults to
milliseconds when the unit is omitted. Decode calendar text and file formats upstream.

Track IDs retain their decoded string, number or bigint values, including dictionary labels.
Numeric IDs stored as numbers must be safe integers. Tracks sort by ascending ID, with Unicode
code point order for text. Within each track, rows sort by exact signed timestamp, with ties in
source order. Singletons are retained. Rows with a null or blank required cell are omitted and
counted in `status.invalidCount`. Malformed dictionary indices and invalid values in otherwise
retained rows are rejected with their source row and column role.
`trackOffsets` has one terminal offset equal to the packed row count. An empty output has offsets
`[0]`. `sourceRows[packedRow]` gives the zero-based source row across all record batches.

Supply finite WGS84 degree coordinates and a local `[longitude, latitude]` origin. Arrow Decimal
coordinates convert to binary64 before projection. `positions` contains float32 east/north metres
on the origin's tangent plane at height zero. The table can have at most 2,147,483,647 source rows,
and each used validity bitmap's exclusive end (chunk offset plus row count) has the same limit.
The caller owns the upload and must meet the selected consumer's capacity and device limits.

Upload `positions`, `trackOffsets` and `timeWords` as `float32x2`, `uint32` and `uint32x2` views.
`timeWords` contains absolute Unix ticks as signed Int64 `(low, high)` words. For word-time
cleaning, bind it as `timestamps` and pass `timeWordsTemporalContext` as `temporalContext`.
`GPUTrajectorySplit` and its CPU and GPU operation forms compare the integer gap exactly against
the packed float32 `maximumGap` in source ticks. A positive threshold splits only when the gap
is strictly greater. Zero disables gap splitting. Use `sourceRows` to translate the cleaning
result's packed row indices back to the table.

For `GPUMapMatching`, pass `positions`, `trackOffsets` and `spatialContext`, with road nodes in
the same east/north metre frame and origin. Skip map matching when no observations are retained.
`times` is approximate float32 elapsed seconds relative to `epoch`, which defaults to the
earliest retained tick or zero for an empty result. Keep `timesMetadata` to preserve the exact
origin when it falls within a second.

## Directed edge-position routing example

{/* lens:GPUNetworkPointRouting */}

::lens{scenario=gpu-network.network-point-routing rung=graph}

The three queries show same-edge partial travel, a route through two legal turns, and an
unreachable reverse journey. Inspect the costs alongside completion status and edge predecessors.

## `GPUVehicleRelocation`

Apply at most one capacity-feasible customer relocation between supplied vehicle tours. This
reference pass considers every inter-vehicle insertion gap, applies the greatest strict decrease
in directed fleet cost and breaks exact ties by the smallest candidate key. It starts from a
feasible fleet and preserves all customers and total load. Fleet initialization, larger move
neighborhoods and fleet-wide optimality are outside this contract.

### `GPUVehicleRelocation` parameters

Import from `@luma-contributors/analysis/gpu-network`. Add a compact `GPUNetworkCostMatrix` and
feed its `result` to `GPUVehicleRelocation` in the same graph. Pass identical, identically ordered
start and target axes with `startsPerRow: 1` and no `startRows`. Use zero seed costs for travel-only
distances. The pass transposes the physical lookup for `target-to-start`. It reads the matrix values
after any upstream cutoff and treats negative and nonfinite values as impassable. When supplied,
`matrix.converged` and `matrix.sourceComplete` must each contain one. Supply `converged` when a
bounded search produces the matrix. If the producer only publishes `iterationLimitReached`,
check that it contains zero before using the result.

`matrix.rowCount` is 2–64, including the shared depot at row zero. Write each customer row from 1
through `matrix.rowCount - 1` exactly once into `customerRows`, concatenated in vehicle order.
`routeOffsets` has `vehicleCapacities.length + 1` rows, begins at zero and ends at the customer
count. `vehicleCapacities` has 1–16 rows. Each `customerDemands` row is indexed by the matrix row
minus one. Both quantities are `uint32` in the same units. Each nonempty route includes an
implicit departure from and return to the depot. Equal adjacent offsets describe an empty tour
with zero cost.

Use packed caller-owned output views with these lengths. Output byte ranges must be disjoint
from inputs and other outputs. Outputs written in the same dispatch require disjoint aligned
binding ranges.

| Output | Type and length | Meaning |
| --- | --- | --- |
| `customerRows` | `uint32`, customer count | Updated customer permutation. |
| `routeOffsets` | `uint32`, vehicle count + 1 | Updated vehicle intervals in `customerRows`. |
| `routeLoads` | `uint32`, vehicle count | Exact loads after the pass. |
| `cost` | `float32`, 1 | Directed fleet cost rounded once. |
| `selectedMove` | `uint32`, 1 | Winning key or `0xffffffff` if no move was applied. |
| `validity` | `uint32`, 1 | One for a valid output fleet, including a retained seed. |
| `candidateDelta` | `float32`, customer count × (customer count + vehicle count) | Cost change rounded once. Infeasible slots contain `+Infinity`. |
| `candidateValidity` | `uint32`, same shape as `candidateDelta` | One for a move to a different vehicle with capacity and passable new arcs. |
| `status.complete`, `status.code` | `uint32`, 1 each | Completion certificate and named code. |

For each source position in the original concatenation, enumerate gaps in vehicle order, from
before the first customer through after the last. An empty tour has one gap. Compute the key as
`sourcePosition * (customerCount + vehicleCount) + routeOffsets[destinationVehicle] + destinationVehicle + gap`,
where `gap` is local to the destination vehicle and `routeOffsets` holds the input offsets.
The pass adds the arc reconnecting the source and the two arcs inserting into the destination,
then subtracts the two broken source arcs and the broken destination arc. An empty tour has no
depot-to-depot charge.

Nine little-endian words encode exact signed sums of supplied binary32 arcs in units of
2^-149. A fixed-fan-in reduction chooses the most negative exact delta. Cost and delta publication
uses the same magnitude-rounding fragment for ties to even and can overflow to infinity while
validity remains one. The rounded fleet cost can stay the same after a strict improvement. Use
`selectedMove`, `candidateValidity` and `candidateDelta` to interpret the result. A successful
pass with `selectedMove = 0xffffffff` and `status.complete = 1` assessed the entire neighborhood
and retained the seed.

A rejected seed sets `validity` and `status.complete` to zero. It publishes `+Infinity` in
`cost` and every `candidateDelta`, zero in `candidateValidity`, and `0xffffffff` in `customerRows`,
`routeOffsets`, `routeLoads` and `selectedMove`. `status.code` gives the first diagnosed failure.

| `GPUVehicleRelocationCode` | Value | Meaning |
| --- | --- | --- |
| `Success` | 0 | Completed the pass. |
| `MatrixIncomplete` | 1 | A supplied matrix certificate differed from one. |
| `InvalidMatrixAxes` | 2 | The axes disagreed or contained the missing-node sentinel. |
| `InvalidTours` | 3 | Malformed offsets or a missing, duplicate, depot or out-of-range customer. |
| `CapacityExceeded` | 4 | A supplied tour exceeded its capacity. |
| `UnreachableTour` | 5 | A supplied tour used an impassable leg, including its departure or return. |

Construction fixes both counts, the physical matrix orientation and which optional matrix views
are present. Buffer contents may change between submissions. The maximum shape has 4,977 candidate
slots, a 212,480-byte record binding, a 924-byte seed binding and ten command nodes. Scoring
requires eight storage bindings. A second pass can consume the new tours through a second
contributor with separate destinations.

### Exact small comparison

The binary64 test oracle rebuilds each candidate's full directed tours and independently
enumerates every customer permutation and labelled partition of the four-customer fixture.
For capacities `[3, 2]`, the expected cost changes from 30 to 21, equal to the enumerated optimum
of 21. A seed with both vehicles full at capacities `[2, 2]` has no capacity-feasible inter-vehicle
relocation. Its expected cost remains 35 against the same optimum of 21, a 66.7% gap.
Whole-fleet subtraction in binary64 is used only for fixtures whose arithmetic preserves the
ranking. A separate hand-derived extreme fixture expects a delta of −1 and key 2, although both
totals round to 2^55 even in binary64.

{/* lens:GPUVehicleRelocation */}

## `GPUNetworkDeltaSteppingRouting`

Runs an independent bounded one-to-all search per source over explicitly sized directed CSR.
The weighted `GPUNetworkTraversalAdapter` can borrow caller views by identity. Keep the views
and buffers alive for the graph, and update their contents between submissions to change the
CSR, source IDs or delta without changing the view shapes. Duplicate sources are allowed. If
starting with a status-bearing noding result, use a status-aware handoff to establish a
complete, explicitly sized topology before passing it to this contributor.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUNetworkDeltaSteppingRouting,
  GPUNetworkTraversalAdapter,
  getGPUNetworkDeltaSteppingRoutingParameterValues,
  type GPUNetworkDeltaSteppingRoutingProps
} from '@luma-contributors/analysis/gpu-network';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
type RoutingProps = GPUNetworkDeltaSteppingRoutingProps;
declare const csr: RoutingProps['topology'];
declare const sources: RoutingProps['sources'];
declare const output: RoutingProps['output'];

const topology = new GPUNetworkTraversalAdapter({kind: 'csr', topology: csr});
graph.add(topology);
const delta = new GPUParameterBuffer(graph.device, {
  id: 'routing-delta',
  format: 'float32',
  length: 1,
  values: getGPUNetworkDeltaSteppingRoutingParameterValues(2)
});
graph.add(new GPUNetworkDeltaSteppingRouting({
  topology,
  sources,
  parameters: delta.importToGraph(graph),
  bucketCount: 16,
  maximumIterations: 64,
  output
}));
```

Use `N = topology.offsets.length - 1`. Offsets start at zero, are nondecreasing and end at or
below the slot capacity. Slots beyond the terminal offset, out-of-range destinations, and
negative or nonfinite edge weights are skipped. Invalid offsets or delta invalidate every
source row. An out-of-range source invalidates its own row. A graph with no traversable edges
completes valid rows with zero iterations, including graphs with spare slots.

| Destination | Shape | Meaning |
| --- | --- | --- |
| `costs` | One `float32` at `sourceRow * N + node` | Shortest or tentative cost. Positive infinity means no finite label. |
| `predecessorEdges` | One `uint32` at `sourceRow * N + node` | Original incoming CSR slot. `0xffffffff` marks the source or a node without a certified tight path. |
| `routingStatus` | One `uint32` per source | `0` complete, including unreachable nodes. `1` invalid input or arithmetic overflow. `2` iteration exhaustion. `3` bucket overflow. Code `1` takes precedence over `3`, which takes precedence over `2`. |
| `status` | One-row `uint32` views | Required `complete` certifies every row. Required `iterationLimitReached` and `candidateOverflow` distinguish the two limits and can both be set across a batch. Optional `converged` matches `complete`, `iterationCount` counts dispatched distance phases plus path waves across the batch, and `invalidCount` counts rows with code `1`. |

Outputs published by separate dispatches may share an allocation at disjoint byte ranges.
Co-bound outputs require disjoint aligned binding ranges. An empty batch binds only the
aggregate status views and accepts unused zero-length source and result views at the ends of
their buffers. Shapes and graph ownership still apply.

Delta is a positive normal `float32` in the network's cost unit. Light edges have weight at most
delta. A pending label enters the exact integer bucket `floor(distance / delta)` of the two
encoded values. The GPU repeatedly relaxes light edges at the lowest pending bucket, then
relaxes heavy edges from its drained set using the vertices' final labels. Distance extension
rounds to binary32 with ties to even, including subnormals. A temporary finite label outside
`[0, bucketCount)` can be replaced by a smaller label. Bucket overflow stops a row once its lowest
pending label is outside that range after a heavy phase. Extension from a drained label that
rounds to infinity reports code `1` independently of bucket capacity.

An edge is tight when extending its parent's published cost reproduces the destination's cost.
The predecessor order is fewest edges on a tight path, then smallest parent node, then lowest
original CSR slot. Follow each slot's owner back to the source. The hop count decreases even
through zero-weight edges. Incomplete rows retain tentative finite labels and the tight paths
certified so far. A finite label can lack a certified predecessor.

`bucketCount` accepts 1 through 16,777,216. `maximumIterations` accepts 0 through 1,024, defaults
to 64, and bounds the distance and path sequences separately. At most 65,536 sources are allowed.
The packed layout allows up to 1,073,741,823 nodes or source-by-node rows, 1,431,655,765 CSR slots,
and 2,147,483,647 source-by-slot rows. The device's per-binding byte limit can impose much smaller
capacities. A nonempty batch needs at least five storage bindings per stage, or seven with all six
aggregate status views. Binding and scratch limits are checked before scratch allocation.

Scratch is `O(edgeSlots + sources × nodes)`. Each distance phase or path wave can visit
`O(sources × (nodes + edgeSlots))` entries. With nonzero edge capacity and iteration budget,
a nonempty batch declares up to `9 + 8 × maximumIterations` command nodes. Frontier work and
the final path-budget check use GPU indirect dispatch. The contributor uses the published
luma.gl `GPUSegmentedReduction` to select each source's lowest pending label.

[Meyer and Sanders, Δ-stepping](https://www.sciencedirect.com/science/article/pii/S0196677403000762)

{/* lens:GPUNetworkDeltaSteppingRouting */}

{/* parameters: GPUNetworkDeltaSteppingRouting generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUNetworkDeltaSteppingRouting` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkDeltaSteppingRouting`.

- Packer: `getGPUNetworkDeltaSteppingRoutingParameterValues(delta)`, writes the `float32` parameter view.
  - `delta` (`number`)

{/* /parameters */}

## Parallel flow path decomposition

With `output.paths` supplied, set `pathDecomposition` on `GPUNetworkFlow` to extract paths with
GPU frontier breadth-first search. For example, on a graph with at least 33 vertices, use
`pathDecomposition: {maximumIterations: 16, maximumSearchDepth: 32}` to allow up to 16
extractions with up to 32 hops each. Both graph operations accept the same option alongside
`pathCapacity` and `output.paths`. `computeNetworkFlowOnCPU` uses it with `pathCapacity` and
returns the paths in `result.paths`. An empty options object uses the defaults below.

| Option | Default | Limit |
| --- | --- | --- |
| `maximumIterations` | 8 | GPU accepts 0 through 32,768. CPU accepts a nonnegative safe integer. Both clamp actual extractions to the edge count. |
| `maximumSearchDepth` | `min(nodeCount - 1, 128)` | GPU accepts 1 through `min(nodeCount - 1, 8192)`. CPU accepts 1 through `nodeCount - 1`. |

Parallel decomposition uses the selected solver's graph limits and at most 33,554,432 dense
`uint32` edge slots across all path rows (128 MiB before binding alignment). The GPU also checks
device binding limits and permits at most 32,768 command nodes across the solver and decomposer.
Each active hop scans edges and vertices in parallel. Pointer doubling computes the path
bottleneck and identifies its member edges. Extractions are sequential, so the command budget
constrains the combination of hop depth and extraction count.

At the shortest hop depth, choose the lowest incoming edge row at each vertex. For the same
final edge flow, CPU and GPU use the same tie rule. The parallel rule can produce a different
valid path order and pairing from FIFO reference processing. Each path removes the smaller of
its edge bottleneck and the remaining net source-to-sink flow. Paths appear in extraction order
and retain the expanded edge rows. Circulating flow is omitted.

An exhausted extraction or hop budget leaves a completed prefix with `converged = 0` and
`iterationLimitReached = 1`. If the search frontier empties before reaching the sink while net
flow remains, `invalidCount = 1` and both iteration flags are zero. An incomplete solve propagates
its status after decomposition of the feasible incumbent. For a complete published path list,
require `converged = 1` and `overflow = 0`. Inspect the solver summary for unserved flow and cut
certification.

## Residual flow example

`GPUNetworkFlow`: Legacy solver selection and successive-shortest-path defaults remain. Opt-in mode
primal-dual uses three phases by default, with bounded relaxation/phase budgets; incomplete feasible
flows require completion and cut-certification status checks. Device bindings and command budgets
constrain all routes.

{/* lens:GPUNetworkFlow */}

::lens{scenario=gpu-network.network-flow rung=graph}

The four-vertex directed network includes antiparallel arcs. The final edge flows conserve mass,
and the source-side cut certifies total flow five. The summary retains the certificate separately
from the value.

`output.status` optionally exposes one-row `uint32` ports `invalidCount`, `converged`,
`iterationCount` and `iterationLimitReached`. `iterationCount` counts committed batches:
augmentations for reference/successive-shortest-path and phases for uncosted/primal-dual,
including when the solver publishes an incumbent at its budget. A fully solved finite request with unserved
flow still converged; inspect `summary[3]` for that shortfall. Invalid problems report
`invalidCount = 1` and neither stopping flag. Every encoding clears and rewrites the ports.
The graph operation and CPU twin accept the same named ports and honor explicit solver budgets.
Omitted CPU budgets are uncapped. Outputs, including named ports and path columns, need distinct buffers.
When optional `topology` is supplied, the CPU twin reads both CSR ports and checks zero-based,
monotonic offsets ending at the edge count, source-row membership, and destination identity against
the aligned edge list. Inconsistent connectivity produces zero flow, cut, summary and exact cost,
with `invalidCount=1`, `converged=0`, and `iterationLimitReached=0` on reference GPU, parallel GPU and CPU forms.


## `GPUNetworkCirculation`

Import `GPUNetworkCirculation` from `@luma-contributors/analysis/gpu-network`. Supply one
directed edge per row and number vertices from zero to `nodeCount - 1`. A feasible circulation
obeys each edge's bounds and conserves flow at every vertex. Parallel, antiparallel and self-loop
edges keep their original row identities. To prescribe net flow from a source to a sink, add a
zero-cost edge from sink to source and set both bounds to the prescribed amount.

| View | Format | Contents |
| --- | --- | --- |
| `edges` | `uint32x2` | Ordered source and destination indices. |
| `capacities` | `uint32` | Inclusive upper bound per edge. |
| `costs` | `sint32` | Signed integer unit cost per edge. |
| `lowerBounds` | `uint32` | Inclusive lower bound per edge. Omit for all-zero lower bounds. |
| `output.flow` | `uint32` | One amount per original edge, including its lower bound. |
| `output.exactCost` | `uint32x2` | One signed two's-complement objective row, low word first. |
| `output.validity` | `uint32` | One scalar. A value of one certifies that the published flow is feasible. |
| `output.status.complete` | `uint32` | One scalar. A value of one certifies optimality or infeasibility. |

Decode the objective with `BigInt.asIntN(64, (BigInt(high) << 32n) | BigInt(low))`. Use
distinct output buffers disjoint from the inputs. Replay can change the input values in place.
View identities and shapes, optional ports, `nodeCount` and `maximumIterations` are fixed at
construction.

The solver starts at the edge lower bounds. Residual augmentations between a virtual source
and sink balance the flow or prove infeasibility. Once feasible, Bellman–Ford finds negative-cost
residual cycles across all connected components. Forward residual capacity is upper bound minus
flow, at the original signed cost. Reverse residual capacity is flow minus lower bound, at the
negated cost. Cancelling a cycle at its bottleneck preserves conservation and strictly lowers
the exact objective.

Optional `converged`, `invalidCount`, `iterationCount` and `iterationLimitReached` fields under
`output.status` each take a one-row `uint32` destination.

| Situation | `validity` | `complete` | `converged` | `invalidCount` | `iterationLimitReached` |
| --- | --- | --- | --- | --- | --- |
| Proven optimum, including an empty edge list | 1 | 1 | 1 | 0 | 0 |
| Proven infeasible | 0 | 1 | 1 | 0 | 0 |
| Budget exhausted with a feasible incumbent | 1 | 0 | 0 | 0 | 1 |
| Budget exhausted before feasibility | 0 | 0 | 0 | 0 | 1 |
| Rejected input | 0 | 0 | 0 | 1 | 0 |

For accepted inputs, the published flow obeys all edge bounds, including when it is imbalanced,
and the objective describes that flow. Rejected inputs publish zero flow and objective.
`iterationCount` counts committed balancing paths and cycle cancellations. A final read-only
probe can certify the result at zero budget or immediately after the last update.

The GPU accepts 1–128 vertices, 0–1,024 original edges, unit costs from −32,767 to 32,767, total
upper capacity at most 16,777,215 and `maximumIterations` from 0 to 256 (default 64). A nonempty
graph declares `2 * maximumIterations + 4` command nodes, while an edgeless graph declares one.
Each GPU search is serial and takes at most `O(nodeCount + incidentVertexCount * edgeCount)` work
per round, counting only vertices in the edge rows in `incidentVertexCount`. Some inputs need
more cycles than the available budget.

`GPUNetworkCirculationOperation` and `CPUNetworkCirculationOperation` accept
`NetworkCirculationOperationProps` with named graph values in the same formats and an explicit
`edgeCount`. Use the CPU operation or `computeNetworkCirculationOnCPU` for rows already on the
CPU. The CPU forms share the integer bounds and default budget. They omit GPU-specific shape
and iteration caps and compact incident vertices while preserving edge row order. The local
oracle independently enumerates small integer flow vectors to check conservation, edge bounds
and exact cost.

{/* lens:GPUNetworkCirculation */}

## `GPUTrafficAssignment`

Import `GPUTrafficAssignment` from `@luma-contributors/analysis/gpu-network`. Load fitted or
observed origin–destination demand along one shortest path per row at fixed directed travel costs.
The caller defines the cost units. The solver uses graph topology and edge costs.

| View | Format | Contents |
| --- | --- | --- |
| `topology.offsets` | `uint32` | Monotone CSR offsets from zero through the edge count. |
| `topology.neighbors`, `topology.weights` | `uint32`, `float32` | One head and cost per arc. Negative and nonfinite costs close an arc. Out-of-range heads are skipped. |
| `originNodes` | `uint32` | One network node per origin slot. |
| `origins`, `destinations`, `flows` | `uint32`, `uint32`, `float32` | Origin slot, destination node and finite nonnegative demand per OD row. |
| `output.edgeVolumes` | `float32` | Demand summed per directed CSR arc, including separate slots for parallel arcs. |
| `output.totalLoadedDemand`, `output.unreachableDemand`, `output.unresolvedDemand` | `float32` | Three one-row demand totals. |

All views are packed and belong to the target graph. Co-written destinations need disjoint
aligned storage ranges. Written destinations must use separate physical buffers from all
nonempty inputs, including unused routing weights on an empty OD table. Binding-range
checks apply to bound views. An empty OD input or zero-slot edge output can be an empty
end-of-buffer view. CSR and OD contents may change between submissions. View shapes,
bindings and budgets are captured at construction. Retain an aligned ID column to map
CSR volumes to application edge IDs.

Reachability uses float32 costs. A node first prefers the smallest strictly cheaper tight parent.
On an equal-cost plateau it chooses the smallest tight parent one level closer to a strict-parent
node or the origin. Among the chosen parent's passable parallel arcs, the lowest cost wins,
followed by the lowest CSR slot. The contributor certifies the whole predecessor walk before
adding any volume. Per-edge and per-total 96-bit fixed-point sums have independently scaled
units and order-independent addition. Very small terms can round at the selected unit, and
subnormal results may flush.

Demand totals count each trip once. A valid self trip loads demand without touching an edge.
A zero-demand row with valid endpoints contributes zero. Invalid endpoints or demand increment
`invalidCount`, including invalid endpoints on zero-demand rows. A converged search with no
finite float32 path contributes to `unreachableDemand`. An unfinished search or a path beyond
`maximumPathLength` contributes to `unresolvedDemand`. Other certified trips still load.

Supply all six one-row `uint32` destinations in `output.status`.

| Field | Meaning |
| --- | --- |
| `complete` | One when the outputs account for all input demand, including proven unreachable demand, with zero invalid or unresolved rows and no numerical overflow. |
| `converged` | One when every valid positive-demand row was routed or proved unreachable. |
| `iterationLimitReached` | One when a needed search or walk exhausts its budget. |
| `invalidCount`, `unresolvedCount` | OD row counts. |
| `numericalOverflow` | One when any edge volume or demand total rounds to float32 infinity. |

`GPUSpatialInteraction` fitted predictions and the active `GPUFlowAggregation` rows can supply
demand. Check each producer's fit or truncation evidence first, then map its zone IDs to
origin slots and destination network nodes. Assignment composes `GPUNetworkReachability`
and walks its predecessor edge slots directly. `GPUNetworkPathExtraction` materializes compact
ordered paths for consumers that need them. `GPUNetworkCirculation` solves aggregate
constrained flow. User equilibrium and volume-dependent costs are separate analyses.

### `GPUTrafficAssignment` parameters

| Option | Default | GPU range |
| --- | --- | --- |
| `maximumIterations` | 64 | 1–1,024 distance relaxation rounds per origin. |
| `maximumTieIterations` | 4 | 1–1,024 equal-cost predecessor rounds per origin. |
| `localIterations` | 32 | 1–64 hops chained in a reachability round. |
| `maximumPathLength` | 256 | 0–1,024 edges in a certified walk, further bounded by the node count minus one. |

When edges and OD rows are present, each origin slot declares
`10 + maximumIterations + maximumTieIterations` search nodes. Assignment adds at most
11 nodes. The total must fit 32,768 command nodes. Each packed search column needs
`4 * originSlots * ceil(nodeCount / 64) * 64` bytes. Path metadata uses 16 bytes per OD
row and the fixed-point sum buffer uses 12 bytes per edge or demand total.
These and the reachability scratch buffers must fit device storage bindings. Packed uint32
indices also cap the layout at 1,073,741,823 OD rows, 1,431,655,762 edge slots and
4,294,967,295 aligned search rows across origin slots. Device limits can be much smaller.

### Named graph and CPU forms

`GPUTrafficAssignmentOperation` and `CPUTrafficAssignmentOperation` use
`TrafficAssignmentOperationProps` with explicit `nodeCount`, `edgeCount` and named ports.
`computeTrafficAssignmentOnCPU` takes the same CSR and OD columns as typed arrays. The CPU
forms use float64 for costs and sums and follow the same exact-tie rule. Omitted CPU round and
path budgets permit the full search and simple walk. Explicit round budgets can exhaust at
different points because GPU frontier scheduling differs. The CPU keeps one search live at a
time. Demand totals retain OD input order. Edge totals accumulate source groups in first-search
order and preserve row order within a group, which can affect sums close to float32 rounding
boundaries. The included original diamond fixture has parallel arcs, an equal-cost plateau and
an isolated node. Its independent oracle enumerates simple paths.

{/* lens:GPUTrafficAssignment */}

## `GPUNetworkLouvain`

Supply exactly one of weighted CSR `topology` or row-major dense `weights`. Sparse sorting,
segmented reduction and quotient aggregation use published graph primitives. The [Louvain
guide](louvain.md) is the canonical input/output and numerical contract, including shared
`GPUNetworkLouvainOperation`/`CPUNetworkLouvainOperation` properties, per-frame parameters,
device-dependent limits, and the upstream single-level optimizer comparison.

{/* lens:GPUNetworkLouvain */}

::lens{scenario=gpu-network.network-louvain.sparse rung=graph}

The sparse CSR lens uses two disconnected weighted pairs, which contract to two communities.
The docs-sized sparse example budgets two levels with four rounds per level: one contraction
and a second level that confirms convergence. Its nine-slot objective trace starts at the
singleton partition, reaches modularity 0.5, and retains unused slots as NaN. The graph includes
quotient coarsening and all declared rounds; no shown graph nodes or readbacks are discarded.
The dense reference remains available for comparison:

::lens{scenario=gpu-network.network-louvain rung=graph}

## Exact facility assignment example

{/* lens:GPUNetworkFacilityOptimization */}

::lens{scenario=gpu-network.network-facility-optimization rung=graph}

One origin can reach either facility, while the other can reach only the first. Exhaustive unsplit
assignment allocates the flexible origin to the second facility, certifying a feasible objective
of three where demand-order nearest allocation fails.

The packed four-word result is `output.summary` (formerly `output.status`):
`[valid, feasibleIncumbent, enumerationComplete, examinedCandidates]`. Optional `output.status`
ports are `invalidCount`, `converged`, `iterationCount` and `iterationLimitReached`, each one
`uint32` row. `iterationCount` counts nonempty candidate-scoring batches (at most 16); it is
zero for a zero-candidate budget or inputs rejected before scoring. An overflowing objective
invalidates the result but retains the number of batches already scored. This executed-work
counter is independent of `summary[3]`, which retains the examined candidate count (including
infeasible candidates) for accepted results and is zero for rejected results. `converged` certifies exhaustive
enumeration independently of whether any feasible assignment exists. A valid budget exit sets
`iterationLimitReached` and publishes any incumbent. Invalid input or an overflowing feasible
objective sets `invalidCount = 1` and clears both stopping flags. No claim of infeasibility is
made before complete enumeration.

Compile-time controls are the operation, view lengths, `facilityCount`, `selectCount`,
`maximumCandidates` and which status ports exist. Costs, demand, capacities and threshold are
per-frame buffer contents. Construction captures these controls and nested output/status maps before
validation; later caller-object mutations cannot redirect writes or change the declared search.
Graph views retain their identities and their buffer contents remain live across submissions.
Every encoding rewrites all outputs, including empty-demand results.
All four optimization contributors reject unsupported own fields in `output.status` at
construction, even when an extended object is structurally assignable in TypeScript. Only
`invalidCount`, `iterationCount`, `converged` and `iterationLimitReached` are supported.
The flow, time-routing and rational-access GPU and CPU operation forms apply the same field
validation before declaring outputs, so an extra status key cannot replace a primary port.
Each output and named port needs a distinct buffer. `estimatedCommandNodeCount` includes the
candidate batches, hierarchical reductions and optional status pass. The full `2^20`-candidate
search declares 130 commands without named status ports and 131 with named status ports:
two fixed commands plus 16 batches of eight commands (candidate upload/scoring and three
reduction levels, each with a parameter upload and a dispatch), plus the optional status pass.
Construction enforces the shared command budget; encoding checks storage binding sizes before
creating scratch or kernels.

## `GPUCapacitatedPMedian`

Construct `GPUCapacitatedPMedian` with caller-owned views, then use `graph.add(contributor)`. Encode
costs in demand-major order. `GPU_CAPACITATED_P_MEDIAN_MISSING` marks an unreachable input arc. Choose
common quantity units for demand, capacity, and allocation. For example, at a quarter-unit quantum,
a demand of 0.75 is encoded as 3 and can be served as 0.5 plus 0.25 by allocations of 2 and 1.
If the chosen unit-cost quantum is `costQuantum`, multiply the objective, bound, and gap by
`quantityQuantum * costQuantum` to express them in original units. The certificate is for the
encoded model with its supplied capacities, costs, and reachability. Any rounding is upstream.

With `fixedFacilities`, mark exactly `selectCount` facilities using 0/1 flags. Selecting every
facility also defines a fixed problem. The bipartite transportation LP sends supply through
demand-to-facility arcs and applies capacity on facility-to-sink arcs. Its node-edge incidence
matrix is totally unimodular, so for integer supplies and capacities an optimal continuous
transportation solution exists with integer volumes in quantum units. `GPUNetworkFlow` solves it
using the bounded successive-shortest-path route, including reverse residual arcs.

With joint selection, the solver prices the demand equality with a multiplier per row. For prices
`lambda`, each open facility independently minimizes the sum of `(cost - lambda) * volume`
subject to its capacity, reachability and per-arc demand bounds. It fills the most negative
reduced costs first. The `selectCount` lowest facility subproblem values, plus
`sum(lambda * demand)`, form a lower bound. Diminishing signed subgradient steps use demand
minus the relaxed allocation. When the relaxed allocation meets every demand exactly, its
objective equals that round's lower bound and the allocation proves optimality without a
transportation solve. The highest bound and best feasible allocation across all executed rounds
are retained independently. A budget exit can return a positive fractional gap, or a bound
without a feasible incumbent. The fractional joint stage leaves infeasibility unresolved.

`output.status.complete` and `converged` certify fractional optimality or solved fixed-set
infeasibility. On valid but unfinished search, `iterationLimitReached` is set. `approximation`
marks a feasible fractional incumbent with an open gap. An unavailable objective or gap is
`GPU_CAPACITATED_P_MEDIAN_MISSING`. With no incumbent, the allocation and facility flags are
cleared. A supplied zero `costsComplete` or `costLimit` other than positive infinity sets
`inputIncomplete` and clears all result evidence.

To score an unsplit incumbent, pass one facility row index per demand row through
`unsplitAssignments`, together with `output.unsplit`. Positive-demand rows must have reachable
assigned facilities, respect all loads, and use at most `selectCount` facilities chosen from the
fixed set when applicable. Zero-demand rows are ignored. A verified assignment seeds the
fractional incumbent before the first dual round. Sites are padded to `selectCount` in ascending
facility order for a joint problem, and a fixed problem retains its supplied site flags. A
strictly cheaper allocation can replace the seed. An unavailable or infeasible unsplit
incumbent leaves its own objective and gap at the missing value. Its gap is measured against
the fractional lower bound. A zero unsplit gap certifies its optimality even if the two solves
used different allocations. Fractional completion alone provides no unsplit certificate.

The reference implementation accepts 1–16 facilities and 1–64 demand rows. The total number of
transportation arcs, `demandCount + facilityCount + demandCount * facilityCount`, is capped at
1,024. Total demand and finite unit costs are capped at 32,767. Use `maximumIterations` to set
1–32 joint rounds (default 12) and `transport.maximumIterations` to set 0–256 augmentations
per solve (default 64).

### Whole-demand search

Pass `unsplitSearch: {}` and supply `output.unsplit` with `objective`, `optimalityGap` and
`search`. If supplied, `unsplitSearch` must be a non-null options object. Set
`unsplitSearch.maximumIterations` to an integer from 0 through 16,384. It defaults to 4,096
search steps. The encoded demand and cost limits and the transportation arc limit above
also apply to this mode. All destinations are packed `uint32` views on distinct caller-owned
buffers.

| Destination | Layout |
| --- | --- |
| `output.unsplit.objective` | One encoded cost. `0xffffffff` means no feasible incumbent. |
| `output.unsplit.optimalityGap` | One difference between the unsplit objective and `output.lowerBound`. `0xffffffff` means no incumbent. |
| `output.unsplit.search.assignments` | One facility row index per demand row. `0xffffffff` marks zero demand or a missing incumbent. |
| `output.unsplit.search.selectedFacilities` | One 0/1 flag per facility. Exactly `selectCount` flags are set with a witness. All flags are zero without one. |
| `output.unsplit.search.status` | One scalar view each for `complete`, `converged`, `iterationCount`, `iterationLimitReached` and `approximation`. |

Joint search starts with the fractional incumbent's facility set if available and uses the last
fractional trial set otherwise. It visits the remaining sets in ascending bit-mask order. A
fixed problem searches its fixed set only. Within a set, search visits positive-demand rows in
input order and tries open facilities in ascending row order. Each step tries a facility,
backtracks one level, advances to another set or records exhaustion. Each assignment checks
reachability and residual capacity. Nonnegative costs allow the search to prune a partial
objective that equals or exceeds the best whole-demand objective. With at least one search step,
an all-zero demand vector can produce an empty assignment in one step.

A verified `unsplitAssignments` input still seeds the fractional result and also starts the
whole-demand search with an incumbent that retains precedence on ties. A seed whose objective
equals the fractional lower bound can certify optimality on a zero-step budget. Generated
assignments update the unsplit outputs only.

When both unsplit `complete` and `converged` are 1, an available unsplit objective certifies
optimality and a missing objective certifies infeasibility. Optimality follows from matching the
fractional lower bound or exhausting all branches that could improve the incumbent. Infeasibility
requires exhausting the search across all allowed facility sets and assignments. A proved
whole-demand optimum can have a positive gap against the fractional lower bound.
`iterationLimitReached = 1` reports a budget exit on valid input. In that case, `approximation = 1`
means an incumbent is available. Invalid input and incomplete costs clear the unsplit witness
and all five unsplit status words. Check the top-level `invalidCount` and `inputIncomplete` to
distinguish those cases. The fractional allocation can remain feasible when the unsplit search
certifies infeasibility for the same inputs.

{/* lens:GPUCapacitatedPMedian */}

## Restriction-state preparation

`prepareGPUNetworkRestrictionStates({nodeCount, edges, restrictions})` builds the expanded
topology on the CPU. `edges` uses the same `GPUNetworkEdgeEndpoints` tuples as
`prepareGPUNetworkFlowDemands`. Each `[source, target]` holds physical vertex indices in
`[0, nodeCount)`. Each restriction is a nonempty traversal sequence of indices into `edges`.
Parallel edges have separate indices. The expanded graph can contain up to 256 states and
4,096 transitions.

The result contains four packed `Uint32Array` columns. The `formats` object gives the GPU
format for each column, and the counts give logical rows.

| Column | GPU format | Rows | Meaning |
| --- | --- | --- | --- |
| `stateVertices` | `uint32` | `stateCount` | Physical vertex index for each expanded state. |
| `transitions` | `uint32x2` | `transitionCount` | Interleaved source and target state indices for each allowed transition, two array elements per row. |
| `originalEdges` | `uint32` | `transitionCount` | Original edge index for each transition. Use this index to gather costs and interpret predecessors. |
| `initialStates` | `uint32` | `nodeCount` | Empty-history state index for each physical vertex. |

Upload `stateVertices` and `transitions` into graph views using their formats and row counts.
The routing `endpoints` view holds `[initialStates[sourceVertex], destinationVertex]`.
Supply costs in expanded transition order by gathering each transition's cost from its original
edge. Keep `originalEdges` and `initialStates` on the CPU when their lookups happen there.

## Departure-time routing example

{/* lens:GPUNetworkTimeRouting */}

::lens{scenario=gpu-network.network-time-routing rung=graph}

The middle edge becomes more expensive as time increases. Departing at three reaches the
intermediate state at four and the destination at nine; the example captures the full arrival
and predecessor tables so the time-dependent evaluation remains inspectable.

Optional `output.status` has one-row `uint32` ports `invalidCount`, `converged`, `iterationCount`
and `iterationLimitReached`. The iteration count includes the final no-change sweep. A valid
budget exit publishes the current arrival labels and predecessors and sets
`iterationLimitReached = 1`; unreachable labels are conclusive only after convergence. Invalid
inputs or nonfinite arrival arithmetic set `invalidCount = 1` and clear both stopping flags.
The existing four-word `summary` layout is unchanged. Outputs and ports need distinct buffers.
The GPU and CPU operation forms accept the same named graph values and honor the same
`maximumRelaxations` sweep budget (default: state count). Zero sweeps retain only the initial
label and report a budget exit. CPU labels use float64 internally, so rounding can affect ties
and the sweep in which convergence is certified.

For clock rebasing use `t′ = t - origin`. An affine arrival `t + base + slope * t` becomes
`t′ + base′ + slope * t′`, with `base′ = base + slope * origin` and unchanged slope. For
piecewise samples subtract the origin from both departure and arrival columns; shift the first
window departure and preserve its step. Keep rebased times nonnegative and FIFO. The cooperative
64-lane GPU reference uses elapsed labels for route choice and publishes absolute arrivals
separately. Its large-clock GPU regression is queued; absolute float32 payloads can still round.
The pure CPU result and CPU operation's optional `output.unrepresentable` distinguish finite
float64 arrivals that overflow float32 from disconnected Infinity. See
[clock units and rebasing](./network-time-geography.md#clock-units-and-rebasing).

For [departure windows and timetables](./operators.md#routes-with-departure-windows-or-timetables),
the sweep budget is `schedule.maximumIterations` and routing labels use the declared relative clock.

For NW06 transit timetables, the host preparer accepts either [structured trip and stop-time rows](./operators.md#prepare-a-transit-timetable)
or [local GTFS text via `prepareGPUNetworkTransitFeedFromText`](./operators.md#prepare-a-timetable-from-local-gtfs-text).
Both input forms use caller-resolved service-day clocks and the same bounded packing path.

### Overtaking timetable example

::lens{scenario=gpu-network.network-time-routing.timetable rung=graph}

The local leaves at three and reaches the transfer at twelve. A rider ready at three can wait
for the express at five, reach the transfer at seven and catch the connection at that same
time. The recorded arrival labels are `[3, 7, 9]` and the destination predecessor is row zero,
the connecting leg.

## Congestion allocation example

{/* lens:GPUNetworkRationalAccess */}

::lens{scenario=gpu-network.network-rational-access rung=graph}

A demand of ten initially chooses the first of two tied facilities, then balances to five each.
A second unreachable origin retains three units of explicitly unserved demand and a NaN score.


The packed gap/cycle result is `output.summary` (formerly `output.status`):
`[valid, equilibriumGapWithinTolerance, completedCycles, maximumGapBits]`. Optional named
`output.status` ports expose `invalidCount`, `converged`, `iterationCount` and
`iterationLimitReached`, each one `uint32` row. The iteration count is completed simultaneous
allocation shifts; the initial gap evaluation is cycle zero. Convergence requires the final gap
within tolerance, so an integer rounding stall still exhausts the cycle budget. A valid budget
exit publishes the allocation, final scores and unserved demand. Invalid inputs or nonfinite
arithmetic set `invalidCount = 1` and clear both stopping flags. Completed shifts remain counted
when the next gap evaluation fails. Ports reset on every encoding
and require separate output buffers. Graph and CPU operations expose the same port names; the
pure CPU result now has `summary` and named `status` arrays, and retains the cycle budget.

Rational-access cycles use one 64-lane workgroup within the existing 64-origin and 32-facility
limits. Each origin scores and shifts independently; facility lanes sum loads and simultaneous
inflow in ascending origin order, preserving float32 addition order and earliest-facility ties.
Uniform workgroup exits stop at equilibrium or invalid arithmetic without unrolling command nodes
per cycle. Ordered initialization and score publication preserve partial outputs on rejection.
The graph uses two kernels plus optional named-status publication. This remains a bounded reference
solver; it does not extend to larger allocations.

## Preflight and upstream travel-cost completion

Before allocating exhaustive facility inputs, call
`getNetworkFacilitySearchLimits({operation, facilityCount, demandCount})`. It returns `candidateCount`,
`minimumFacilityCount`, the applicable maxima, `supported` and `limitingDimension`.
All modes allow at most 16 facilities, 64 total demand rows and 1,048,576 total candidates together.
P-dispersion needs at least two facilities; the other modes need at least one. Candidates number
`2 ** facilityCount` for backup coverage and p-dispersion, or `facilityCount ** demandCount` for
capacitated p-median. One-facility p-median accepts 64 demand rows and refuses 65 despite both
candidate spaces having size one. The maxima are exported as
`GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_FACILITY_COUNT`,
`GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_DEMAND_COUNT` and
`GPU_NETWORK_FACILITY_OPTIMIZATION_MAXIMUM_CANDIDATE_COUNT`.

Partitioning demands changes joint capacity allocation and shared facility selection: combining
partition winners cannot recover an exhaustive joint optimum. With preselected facilities, use
`GPUNetworkServiceAreas`; for larger joint selection, `GPULocationAllocation` has a separate
heuristic solver contract. `mode: 'auto'` on network structure chooses the SCC route automatically;
the exact SCC maxima are also exported from the network entry.

Both `GPUNetworkFacilityOptimization` and all rational-access forms accept one-row `costsComplete`
(uint32, nonzero for complete upstream costs) and `costLimit` (float32, in the same travel-cost
unit as the matrix). When supplying either graph input, request `output.status.complete` and check
it before using an unserved-demand, infeasibility or optimality decision. Existing summary and
iteration/enumeration words remain local diagnostics. `status.complete` is one only for valid,
locally completed work on complete costs within the required horizon. Backup coverage additionally
requires the matrix horizon to cover its threshold. Unbounded rational-access, p-median and
p-dispersion objectives require an infinite supplied horizon. Omitted provenance is the caller's
promise of complete costs. Pure CPU rational access always returns the one-row `status.complete`.

For example, one origin with unit demand, one facility and provisional cost Infinity must have
`costsComplete=[0]`; the decision is incomplete even if equilibrium reports success. After the
matrix recovers cost 2 and `costsComplete=[1]`, the full unit is served and completion can be one.
A finite horizon still prevents an unbounded-objective certificate. These checks preserve local
iteration/enumeration diagnostics. Requesting facility `status.complete` adds one command beyond
the documented 130/131 counts for the original iteration status ports.

## `GPUTensorFieldStreetTracing`

Import `GPUTensorFieldStreetTracing` from `@luma-contributors/analysis/gpu-network` and add it
with `graph.add(new GPUTensorFieldStreetTracing(props))`. Supply a planar `grid` and at least one
of `basis` and `elevation`. The signed affine defines raster placement, including rotation,
reflection and shear. Use the same planar length unit for heights and horizontal coordinates.
Basis centers and output positions use the same local frame. Add `localOrigin` in float64 when
converting returned positions to world coordinates.

Use `getGPUTensorStreetBasisValues` to pack eight `float32` words per element. A grid basis
contributes a preferred orientation, with a doubled-angle direction of unit squared norm within
`1e-6`. A radial basis gives tangents for the major family and spokes for the minor family. Both
support Gaussian decay. The optional terrain contribution
aligns the major family with contours and scales with the affine-corrected gradient magnitude and
`terrainWeight`. The slope threshold, missing height stencil samples, nonzero or invalid water,
and the half-open raster boundary restrict traversal. Raw elevation magnitudes above `1.5e38`
are treated as missing before calibration.

Each seed tile offers a major and a minor candidate. A one-word `uint32` `seed` controls Philox
jitter and arbitration priorities. Bidirectional midpoint RK2 interpolates usable tensors and
aligns the eigenvector sign across each step. Every cell in a step's pixel-space bounding box must
be traversable. A conservative check stops a proposed segment at singular or ambiguous intervals
between samples. Approaching arms can close a loop at tracing
resolution. Separation uses independent occupancy planes for each family and expanded segment
bounding boxes. This can trim a candidate that would fit by exact distance, including a loop.

Allocate a separate physical buffer for each output field. Read line rows below
`output.lines.status.count` through `output.lineOffsets` and `output.positions`. Line IDs are
`2 * rowMajorSeed + family`, with `0` for major and `1` for minor. Unused offsets repeat
`positionCount`. Unwritten vertex and ID tails are unspecified. Optional `eigenvectors` stores
one `[majorX, majorY, minorX, minorY]` row per cell center. Blocked cells and singular tensors
write NaN in all four lanes.

`output.network` contains noded line pieces, endpoints, edge lengths and undirected weighted CSR.
Each CSR weight is the length of the original noded piece. Pass `contributor.outputTopology` as
`nodedTopology` to `GPUNetworkCostMatrix` or another compatible consumer. The one-word `float32`
`snapTolerance` must be finite and nonnegative. Zero merges exactly coincident endpoints.
Positive tolerance merges endpoints in the same snap cell. Near misses along another line's
interior stay disconnected. The spacing guarantee applies to the traced polylines before snapping.

| Status view | Meaning |
| --- | --- |
| `status.validity` | Packed per-frame settings and basis pass validation. |
| `status.iterationCount` | Number of live GPU pruning rounds. |
| `status.converged` | All candidates were decided on a valid submission. |
| `status.iterationLimitReached` | Candidate decisions remain after the budget. Also appears as `lines.status.candidateOverflow`. |
| `lines.status.requiredCount` | Number of accepted lines before capacity truncation. A lower bound when candidate work remains. |
| `lines.status.overflow` | Line or vertex capacity dropped one or more lines. |
| `network.pieces.status.candidateOverflow` | Inherited tracing loss or noding candidate loss. |
| `network.status.uncertainCount` | Number of uncertified pairs the noding delegate left unsplit. |
| `network.status.overflow` | Tracing or noding left the network incomplete. |
| `status.approximation` | Valid output uses the conservative raster method. |
| `status.complete` | Valid discrete result with no stage loss. |

**Limits and replay.** Each axis supports up to 4,096 cells, with up to 1,048,576 cells total.
Use at most 64 basis rows, 4,096 seed tiles, 128 steps per direction, 128 pruning rounds and
262,144 noding candidate intersections. `maximumIterations` defaults to 32 and allows zero.
Line capacity is 1 through twice the seed-tile count. Vertex capacity is at least 2 and at most
`2 * seedColumns * seedRows * (2 * stepsPerDirection + 1)`. The noding delegate and device impose
additional output and resource limits. A positive `stepLength` may project to at most half a cell
in either pixel axis. Use a local origin that keeps the packed-coordinate error bound at or below
one eighth of `separationDistance`. The packer checks a minimum absolute float32 determinant of
`1e-20`, a maximum axis norm times inverse row norm of 1,024, and a local extent bound of `1e12`.
Repack the affine and tracing settings on replay while
preserving dimensions and pixel interpretation. Buffer contents can change on replay. View shapes,
optional bindings, seed lattice, step and pruning budgets, and output capacities are fixed at
construction. All status views are rewritten on replay.

The tensor-field design follows [Chen et al., *Interactive Procedural Street Modeling* (2008)](https://www2.cs.uh.edu/~chengu/Publications/streetModeling/street_sig08.pdf).

{/* lens:GPUTensorFieldStreetTracing */}

{/* parameters: GPUTensorFieldStreetTracing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTensorFieldStreetTracing` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUTensorFieldStreetTracing`.

- Packer: `getGPUTensorFieldStreetTracingParameterValues(settings, grid)`, writes `GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH` (12) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUTensorFieldStreetTracingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stepLength` | `number` | Planar length of an RK2 step. Each inverse-affine row norm times this length must be at most 0.5. |
| `separationDistance` | `number` | Positive minimum separation between the retained polylines of each eigenvector family. |
| `maximumSlope` (optional) | `number` | Maximum magnitude of the terrain gradient, as rise/run. Defaults to 1. |
| `terrainWeight` (optional) | `number` | Multiplier of the contour-aligned terrain tensor. Defaults to 0. |
| `seedJitter` (optional) | `number` | Fraction of each seed tile used for jitter, from 0 (tile center) to 1 (whole tile). Defaults to 1. |
| `localOrigin` (optional) | `readonly [number, number]` | Origin subtracted before rounding. Use a nearby origin when affine roundoff exceeds a spacing budget. |

{/* /parameters */}

## `GPUStreetParcelExtraction`

Import `GPUStreetParcelExtraction` from `@luma-contributors/analysis/gpu-network`. Add the
tracer and pass its noded street network to the parcel contributor by view identity.

```ts
import {
  GPUStreetParcelExtraction,
  type GPUStreetParcelExtractionOutput,
  type GPUTensorFieldStreetTracing
} from '@luma-contributors/analysis/gpu-network';

declare const tracer: GPUTensorFieldStreetTracing;
declare const parcels: GPUStreetParcelExtractionOutput;

graph.add(tracer);
graph.add(new GPUStreetParcelExtraction({
  network: tracer.props.output.network,
  spatialContext: tracer.spatialContext,
  output: parcels
}));
```

The face walk substitutes snapped node positions for piece endpoints and retains the stored
interior vertices. The street geometry, edge rows and routing CSR are read-only. Bridges and dead
ends contribute no boundary. Repeated junctions split walks into simple rings. Disconnected
components can form separate parcels and contribute holes to enclosing parcels. A clockwise
walk belongs to the innermost shell on its left side. The walk is exterior when no such shell
contains it.

Each parcel is one polygon with an implicitly closed counterclockwise shell followed by any
clockwise holes. `geometry.featureOffsets` is an identity table through the live parcel count.
`geometry.polygonOffsets` maps parcels to rings and `geometry.ringOffsets` maps rings to
vertices. Each offset table repeats its terminal value after the live range.

`boundaryHalfEdges` stores one word per live vertex for the segment from that vertex to the next
cyclic vertex. The word is twice the noded edge row plus one for reverse traversal. Several
segments of a curved street can share an edge row. Exactly coincident segments use the lowest
source row. `sourceFeatureRows` gives the edge row of each shell's first segment. The noded piece
tables `network.pieces.sourceFeatureRows` and optional `sourceFeatureIds` map those rows to the
original traced lines.

### `GPUStreetParcelExtraction` parameters

| Prop | Description |
| --- | --- |
| `network` | Tracer network with packed piece polylines, noded endpoints, live counts and source diagnostics. |
| `spatialContext` | Optional native or local planar context. Use the tracer's context when composing the two contributors. |
| `output` | Disjoint packed polygon, provenance and scalar status destinations. |
| `subdivision` | Optional `{parameters, output}` for the [single-line child stage](#gpustreetparcelsubdivision). Provide separate child destinations. |
| `id` | Optional graph ID. Defaults to `street-parcel-extraction`. |

The embedding must be planar and noded after endpoint substitution, with crossings and partial
overlaps already split. The reference route supports 4,096 stored street edge rows and 4,096
stored street positions independently, and 8,192 stored node rows. The single-invocation leaf
peel is limited to 8,192 directed slots. Active coordinates must be finite, and each nonzero
magnitude must lie between 2⁻⁴⁰ and the float32 value of 10¹², inclusive. This bounds the
exponent range used by the shared exact orientation predicate. Vertex matching is exact in
that range.

Allocate one source row per parcel slot and one half-edge word per output position. The feature
and polygon offset tables each have `parcelCapacity + 1` entries, and the ring offset table has
`ringCapacity + 1`. Parcel, ring and output position capacities each range from one to twice
the stored input position count. Capacity and view shapes are fixed at construction. Counts,
source diagnostics, edge endpoints and geometry can change on replay.

A certified face list publishes the largest prefix of whole parcels that fits all three output
capacities. Read only the live ranges indicated by `status.count` and the offset tables.

| Status view | Meaning |
| --- | --- |
| `count` | Whole parcels written. |
| `requiredCount` | Whole parcels in the certified result before destination truncation. |
| `overflow` | Parcel, ring or output position capacity truncated the result. |
| `inputIncomplete` | Tracing or noding reported loss, a source required count exceeds its live count, or a supplied piece certificate differs from one. |
| `candidateOverflow` | Source piece candidate loss. |
| `invalidCount` | Malformed live positions, piece rows or count headers, including required counts below live counts. |
| `unresolvedCount` | Unresolved boundary segments or uncertified walks. |
| `complete` | One for a full certified result, including a valid empty graph. |

Inherited loss, malformed input or unresolved walks suppress parcel publication. The contributor
keeps input and output on the GPU and rewrites the status words on every execution.

{/* lens:GPUStreetParcelExtraction */}

## `GPUSyntheticRoadScene`

Import `GPUSyntheticRoadScene` from `@luma-contributors/analysis/gpu-network`. Use
`getGPUSyntheticRoadSceneShape(columns, rows, trackCount, stepsPerTrack)` to size the output views.
Pass one packed `uint32` track ID per track. Write the words from
`getGPUSyntheticRoadSceneParameterValues` into a caller-owned `uint32` `GPUParameterBuffer` with
`GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH` rows and pass its view as `parameters`.
Add the contributor with `graph.add(new GPUSyntheticRoadScene(props))`. Graph
dimensions, steps per track and view layouts are fixed at construction. Write new parameters or
track IDs in place to replay the graph. Repeated IDs generate identical tracks and contribute
separately to the counts.

| Destination | Format and exact rows |
| --- | --- |
| `topology.offsets` | `uint32`, `nodeCount + 1` |
| `topology.neighbors`, `topology.weights` | `uint32` and `float32`, `edgeCount` each |
| `topology.nodePositions` | `float32x2`, `nodeCount` |
| `positions`, `cleanPositions` | `float32x2`, `pointCount` each |
| `timestamps` | `float32`, `pointCount` |
| `trackOffsets` | `uint32`, `trackCount + 1` |
| `odPairs` | `uint32x2`, `trackCount` |
| `demand` (optional) | `originNodes`: identity `uint32` over the node domain. `origins`, `destinations`: `uint32` per track. `flows`: `float32` unit demand per track. |
| `traversedEdges.edges`, `traversedEdges.counts` | `uint32`, `traversedEdgeCount` and `trackCount`, respectively |
| `edgeVolumes` | `uint32`, `edgeCount` |
| `status.complete` | `uint32`, one row |

The native planar grid starts at `(0, 0)` and connects every horizontal and vertical neighbor.
Each block has one seeded diagonal, and every road has an arc in both directions. Nodes are
numbered with column varying fastest, CSR neighbor rows are sorted, and weights are the planar
segment lengths. The seed and scenario select the diagonals, while the stable track IDs also
key the starts, turns and noise. Reordering track IDs reorders the corresponding track rows
and preserves the graph and total volumes. Each track walks exactly `stepsPerTrack` edges
and excludes the reverse arc after its first step. Start and turn selection use a uint32
remainder, with a per-choice probability error below 2⁻³².

The scene emits fixes at fractions 1/4 and 3/4 along each directed edge. Each track starts at
time zero, and consecutive fixes are `timeStepSeconds` apart, including across edges.
Segment lengths can vary, so this describes regular sampling at variable speeds. Independent
uniform noise draws on the two axes displace each observed fix by up to
`roadSpacing * observationNoiseFraction` per axis. Before float32 rounding, the lower
displacement bound is inclusive and the upper bound is exclusive for positive noise.

Observation row `point` refers to the directed CSR edge row at
`traversedEdges.edges[Math.floor(point / 2)]`. Each track's first traversal is at
`trackOffsets[track] / 2`. The OD pair contains the start and end node rows and can repeat
the same node for a closed walk. The edge volumes count every traversal and sum to
`traversedEdgeCount`.

For map matching, use the topology, observed positions and track offsets with search bounds
that cover the declared noise. Opposing arcs can be observationally ambiguous. Compare
results with the ground truth using the matcher's direction and sub-track conventions.
For traffic assignment, the OD pairs support a separate shortest-path oracle. The headless
fixture uses a closed walk and a detour on a 2 × 2 grid. Its two unit demands have an
expected assignment of one edge traversal, while the generated routes have six walked
traversals.

`columns` and `rows` each range from 2 through 256. At least one track is required.
`stepsPerTrack` ranges from 1 through 128, and the combined traversal count is at most
1,048,576. Each port uses its own physical buffer, and all views are packed and exactly sized.
Imported buffer identity uses the native handle when available, then the wrapper for native-less
imports or the graph handle for transients. Status accessors must preserve the destination
fields while they are read. The contributor declares up to 15 command nodes, including two for
optional assignment demand, and requires at least eight storage buffers per shader stage, subject to device binding and
dispatch limits. Keep caller-owned buffers alive through GPU execution and readback.

The first two parameter words contain `seed` and `scenario` in the full uint32 range.
`scenario` defaults to zero.
The last three contain float32 bit patterns. `roadSpacing` and `timeStepSeconds` each range
from 2⁻¹⁰ through 2¹⁶, inclusive. `observationNoiseFraction` ranges from 0 through 0.25.
`status.complete` is 1 for a usable scene. Invalid raw float settings clear it and fill every
float destination with NaN. The integer columns still regenerate from the current seed,
scenario and track IDs. The raw noise guard accepts either signed zero and rejects negative
subnormal encodings. Each submission overwrites every output.

{/* lens:GPUSyntheticRoadScene */}

{/* parameters: GPUSyntheticRoadScene generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSyntheticRoadScene` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUSyntheticRoadScene`.

- Packer: `getGPUSyntheticRoadSceneParameterValues(settings)`, writes `GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH` (5) `uint32` values.

Parameter-buffer settings packed by `getGPUSyntheticRoadSceneParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` | `number` | - |
| `scenario` (optional) | `number` | - |
| `roadSpacing` (optional) | `number` | Street block side length in scene coordinate units. Defaults to 100. |
| `timeStepSeconds` (optional) | `number` | Seconds between consecutive fixes of a track. Defaults to 1. |
| `observationNoiseFraction` (optional) | `number` | Per-axis uniform noise amplitude as a fraction of roadSpacing. Defaults to zero. |

{/* /parameters */}

## `GPUStreetParcelSubdivision`

Import `GPUStreetParcelSubdivision`, `getGPUStreetParcelSubdivisionParameterValues` and
`STREET_PARCEL_SUBDIVISION_CODES` from `@luma-contributors/analysis/gpu-network`. To enable the
stage during extraction, set `subdivision: {parameters: cutLine, output: children}` on
`GPUStreetParcelExtraction`. To use an existing result, add
`new GPUStreetParcelSubdivision({blocks, spatialContext, parameters: cutLine, output: children})`
after its producer. The optional `spatialContext` must use the same native or local planar frame
as the blocks. The standalone graph ID defaults to `street-parcel-subdivision`.

Pack `cutLine` as one `float32x4` row `[firstX, firstY, secondX, secondY]`. Its distinct endpoints
define an infinite directed line. Each endpoint has exactly two coordinates. After float32
rounding, coordinates must be finite and each nonzero magnitude must be between 2⁻⁴⁰ and
float32(10¹²), inclusive. Update the line buffer to move the cut on graph replay.

The pass assumes the extraction output's simple rings and coherent offsets. It supports simple
counterclockwise convex shells, including intermediate collinear vertices, with up to 8,192
stored parent slots, 8,192 ring slots and 8,192 stored positions independently. Each successful
cut produces two implicitly closed counterclockwise shells in parent-row order, with the
left-of-line child first. `sourceFeatureRows` stores the parent block row. Each live vertex's
`boundaryHalfEdges` word identifies the segment to its cyclic successor. A split street segment
keeps its directed half-edge word in both children. The new closing segment uses `0xffffffff`.

Axis-aligned cuts preserve the supplied constant coordinate. Both directions of a shared street
edge use the same endpoint order to compute the rounded hit. The sum of absolute area changes at
rounded street-edge hits is bounded by 2⁻²⁰ of the parent area. The stage uses a triangle inside
the convex parent to certify this bound. An oblique hit must also lie within perpendicular
distance 2⁻²⁰ times the larger axis extent of its source edge from the line. A cut is unresolved
if an interior hit rounds onto an endpoint or the stage cannot certify the area, distance or
side bounds. A line through a vertex and the block interior reuses that vertex in both children.

Allocate one `sourceFeatureRows` word per child slot, three offset tables of child capacity plus
one, one `boundaryHalfEdges` word per vertex slot and one `subdivisionCodes` word per stored
parent. Child capacity ranges from one to twice the stored parent capacity. Position capacity
ranges from one to the stored input position capacity plus four per stored parent. The pass
publishes the largest prefix of whole pairs that fits both budgets. Trailing offset entries repeat
the terminal offset. Read position and provenance values only within the live ranges.

| Status view | Meaning |
| --- | --- |
| `count` | Children written, in whole pairs. |
| `requiredCount` | Children required by all accepted cuts before capacity truncation. |
| `overflow` | One or more accepted child pairs exceeded a destination budget. |
| `inputIncomplete` | The source lacks a valid completeness certificate. This suppresses publication. |
| `candidateOverflow` | Candidate loss inherited from the source. |
| `invalidCount` | Malformed parent rows or an invalid line or count header. |
| `unresolvedCount` | Parents with a hole, an unsupported shell or an uncertifiable cut. |
| `complete` | One when the input is complete, every parent is resolved and every required pair fits. |

`STREET_PARCEL_SUBDIVISION_CODES` distinguishes `split`, `disjoint`, `tangent`, `unsupportedHole`,
`unsupportedShell`, `overflow`, `invalid` and `unresolved`. Supporting contact at a vertex or
along a boundary reports `tangent` and emits no children. `notProcessed` marks unused parent
slots or rows skipped for a failed input or line header. The attached stage checks graph
ownership, binding ranges and subdivision scratch before extraction registers scratch. Its
child destinations are disjoint from parent geometry and routing CSR.

{/* lens:GPUStreetParcelSubdivision */}

For a synthetic scene within the assignment origin-count and work budgets, bind
`GPUSyntheticRoadScene`'s optional `output.demand` views directly as `originNodes`,
`origins`, `destinations` and `flows`, together with the scene's `output.topology`.
Observed `edgeVolumes` count realized traversals and can be compared with the assignment
results.

{/* parameters: GPUStreetParcelSubdivision generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUStreetParcelSubdivision` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUStreetParcelSubdivision`.

- Packer: `getGPUStreetParcelSubdivisionParameterValues(first, second)`, writes the `float32` parameter view.
  - `first` (`readonly [number, number]`)
  - `second` (`readonly [number, number]`)

{/* /parameters */}
