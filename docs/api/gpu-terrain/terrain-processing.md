# Terrain processing

Import from `@luma-contributors/analysis/gpu-terrain`.

These contributors emit WebGPU command-graph nodes. All numeric inputs and outputs remain on the GPU; there is no host convergence read or CPU algorithm fallback. Callers own outputs. Every invocation rewrites output statuses. Inputs must be packed graph views, and outputs must not alias inputs or one another. The native GPU tests are in `modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts`.

## Breaching and explicit burning

`GPUTerrainBreach` consumes explicit pit cell IDs and a canonical float32 elevation surface. The cut is vertical, so every output is in elevation units and no horizontal unit or `cellSizeMode` applies. It minimizes **summed excavation depth** on a D8 graph layered by path step. A candidate at step `s` is lowered to at most `pitElevation - s * elevationDecrement`; paths may use at most `maximumSteps` and each proposed cut at most `maximumCutDepth`. Endpoints must already lie at or below that descending level. Equal costs select the earliest step, then cell order, then predecessor ID. This is a named bounded objective, not a claim of Whitebox bitwise equivalence or global minimum earthwork volume.

The decrement must survive float32 subtraction at each pit. Nodata is a barrier: NaN, or any cell whose optional `validity` word (uint32, nonzero valid) is zero, which is treated as NaN and leaves NaN in the output elevation. A pit with invalid elevation or an unrepresentable first decrement is invalid. Failure to find a bounded path remains unresolved. Each pit search uses the original surface; overlapping proposals merge by minimum elevation. A post-edit pass checks every proposed path for strict descent and marks conflicts unresolved. Edits remain visible even for an unresolved overlapping path; callers may use the returned path/provenance to choose a different batch. The operator does not implicitly fill sinks.

`burnDepth`, when supplied, explicitly burns after breaching. Negative/nonfinite burn depths produce NaN and modification-mask bit 4. Mask bits 1 and 2 record breach and burn respectively. Burn depth is separate from the breach depth constraint. The returned cut depth includes both operations.

A path of at most `S = maximumSteps` D8 steps cannot leave its Chebyshev radius-S window. Search scratch is therefore `8 * pitCount * (S + 1) * min(width, 2*S + 1) * min(height, 2*S + 1)` bytes, independent of the rest of a large DEM. It lives in one storage binding, so `getCommandNodes` rejects a request above the device's `maxStorageBufferBindingSize` (128 MiB by default, about 15 pits at `maximumSteps` 64) with `<id> search scratch needs N bytes in one binding (limit M); reduce pitCells.length or maximumSteps`. The constructor rejects a request whose scratch word count would overflow a 32-bit index. Deterministic ordered-float integer atomic minima combine path proposals in a separate pass; applying edits scans the DEM once, rather than scanning every pit path for every cell. An additional four bytes per domain cell holds proposed edits. Searches dispatch one lane per pit/window cell for each step; each lane examines only eight predecessors. GPU gates disable remaining steps once no reachable frontier remains. Two integer atomic reductions choose the minimum nonnegative float32 cost, then the earliest `(step, cell)`; predecessor ties still use the lowest cell ID. Only selected-path tracing and verification walk serially, bounded by `maximumSteps`. `estimatedCommandNodeCount` is an upper bound of `15 + 2 * maximumSteps` for nonempty pits (6 otherwise); construction enforces the shared 32,768-node budget. Scratch initialization, winner selection and path padding are parallel and reset on every run.

## Branching consumers

`GPUTerrainFlowFractions` materializes the existing D-infinity, Freeman MFD and Quinn MFD routing code from the same surface, parameters and D8 fallback directions as `GPUTerrainFlow`. A valid cell whose direction is unresolved keeps NaN fractions: its receiver is unknown, so everything downstream of it stays unresolved. A cell without data (NaN elevation) has a zero row: it donates nothing, as in the accumulation of `GPUTerrainFlow`, so a coastline or a mask does not block the cells around it. The zero row does not by itself make the no-data cell invalid in a consumer: give `GPUTerrainBranchingFlow` the same `validity` view (or NaN `values`), and give `GPUTerrainTiledFlow` the `flowDirections` of `GPUTerrainFlow`. It also supplies row-dependent ground edge lengths, in the units of the `parameters` cell size (ground meters under `cellSizeMode`). An optional `validity` view (uint32, nonzero valid) marks `elevation` NaN where zero.

`GPUTerrainBranchingFlow` consumes materialized eight-neighbor fractions, east first clockwise, matching D8 direction order. Its inputs can represent existing D-infinity/MFD routing. Fractions are not silently renormalized: each positive row must sum to one within `1e-5`; a zero row is a terminal. Positive fractions leaving the supplied domain are invalid.

Modes have different recurrences:

- `transport`: local nonnegative injection plus the sum of each donor's transported mass times its outgoing fraction.
- `expected-distance`: sum of each receiver's distance plus edge length, weighted by its fraction.
- `minimum-distance` / `maximum-distance`: extrema over positive-fraction receivers; zero fractions do not participate.
- `fractional-catchment`: terminal membership in `[0,1]` propagated upstream as outlet probability. Execute separate instances for independently selected outlets.

Distances use explicit `edgeLengths` (in whatever unit the caller chose) or lengths measured from the grid: affine units by default, or ground meters under `cellSizeMode`. `transport` and `fractional-catchment` carry no length unit. An optional `validity` view (uint32, nonzero valid) marks `values` NaN where zero. Values are finite/nonnegative, including the otherwise unused distance-mode source view. Each cell uses one atomic uint32 word that publishes the final float32 value and readiness together. Nodes finalize only after all required neighbors finalize; fixed neighbor-order pulls avoid floating-point atomic accumulation. A successful publisher follows ready successors for up to `maximumWalkLength` steps (default 32, maximum 1024). GPU-gated sweeps stop after no progress or the explicit sweep budget. The default `maximumIterations` clamps `width + height` to [128, 1024]; explicit budgets must be in [1, 1024]. A sweep can resolve multiple dependency levels, so a short-budget partial result can depend on GPU scheduling. Finalized values remain deterministic. Cycles, invalid dependencies (a donor or receiver with a positive fraction whose own input is invalid, or a donor whose fraction is NaN) and insufficient budgets remain unresolved with NaN values. A neighbour with a zero fraction toward the cell is not a dependency, whatever its own state. Dimensions alone do not guarantee convergence for an arbitrary winding DAG. Scratch readiness/value storage is four bytes per cell, plus small loop-control buffers. Float32 mass conservation is approximate.

## Depression hierarchy and stage curves

`GPUTerrainDepressionHierarchy` creates a sublevel-set merge tree over finite D8-connected cells. It activates cells by `(elevation, cellID)`, creates nodes at minima and merges, and preserves each cell's single activation owner. Parents connect child components at saddles; parent queries include descendants exactly once. Equal-height saddles produce a deterministic binary/multifurcating refinement with zero-persistence branches; topology-equivalent collapsed trees are the appropriate external comparison.

`nodes` stores parent, minimum cell, lowest-ID explicit outlet in the component, and validity. `levels` stores birth and parent-merge elevation; roots have infinite merge elevation. The outlet field distinguishes externally draining roots from real closed components. Root infinity is a topological sentinel, not an infinite physical storage claim. Nodata barriers are never converted to ocean. Curves count cells at or below each query stage and sum positive stage-minus-elevation depth times cell area: squared affine units by default, or square meters under `cellSizeMode` (per-cell ground area at its row). An optional `validity` view (uint32, nonzero valid) marks `elevation` NaN where zero, so the cell is a barrier. They are geometric stage-area-volume curves for a node's owned region; they do not simulate draining through outlets or dynamically fill/spill/merge.

Internal capacity is at most one node per cell. Supply three one-row uint32 views in `output.status`.

- `count` is the stored node count, capped at `nodeCapacity`. When `overflow` is zero, it bounds the readable prefix of `nodes`, `levels` and `curves`.
- `requiredCount` is the exact node count the merge tree needs.
- `overflow` is 1 when `requiredCount` exceeds `nodeCapacity`. This invalidates the entire hierarchy. All published nodes are invalid, and all levels and curves are NaN. Cell ownership still exposes internal node IDs for inspection.

Use separate buffers for the three views, or give each view a disjoint writable storage binding range in a shared buffer. Byte offsets 0, 256 and 512 work in a buffer of at least 516 bytes. Offsets 0, 4 and 8 in the old packed allocation overlap after storage binding alignment, so construction rejects them.

Both operation forms take graph value names in `output.status.{count, requiredCount, overflow}` and produce three separate one-row values. Their `stageCount` is a positive integer giving the number of query stages. `computeTerrainDepressionHierarchyOnCPU` returns the same one-row arrays as `count`, `requiredCount` and `overflow`.

Stable GPU sorting establishes activation order. A parallel ranked-edge reconstruction forest inserts D8 edges at their later endpoint's activation rank. Splicing resumes unfinished endpoint pairs in GPU-gated rounds. Each endpoint makes at most 2,048 atomic attempts per round (4,096 per edge lane); an unfinished attempt strictly increases the lower reconstruction-node ID, so `ceil(9 * cellCount / 2048)` rounds always suffice without publishing a partial tree. This bounds work per invocation; adversarial schedules can still require quadratic total work across rounds. Gated pointer doubling then contracts edges belonging to the same cell activation and skips single-child activations. An exclusive scan assigns the original compact node IDs in activation order; parallel minimum reductions preserve minimum-cell and outlet metadata. This preserves the serial tree, ownership and tie rules, including multifurcating merges at one activation. Stage queries first reduce exclusive cell contributions, then propagate each child once in creation order: `O(stageCount * (cellCount + nodeCount))` work rather than a scan for every ancestor query. Stage areas and volumes are fixed-point integer sums (three uint32 words per curve value, in a unit set by the largest term of the stage), so they are the float32 nearest the exact sum of the float32 terms whatever the number of cells, and shader fast-math has no float identity to fold. The curve sum scratch is two views of the output curve size (the middle and high words; the low words use the output itself until a value is decoded), so no scratch binding is larger than the caller's curves; sorting and tree scratch are linear in cell count. Native scale coverage includes 16,384 cells.

**Limits.** Activation scratch is linear in cell count. Its largest binding is the reconstruction forest's two-child table, `72 * cellCount` bytes; `getCommandNodes` checks it against the device storage binding limit before creating nodes (at most 1,864,135 cells with a 128 MiB binding). Construction also checks 32-bit scratch indices and the shared command-node budget. `estimatedCommandNodeCount` includes a 256-node allowance for the published sort and scan, two nodes per bounded splicing round, and all logarithmic gated jump rounds. The two resumed-endpoint scratch bindings each hold `64 * cellCount` bytes, below the child-table limit. Stage-curve reductions retain their fixed serial order per query stage; the parallel activation pass does not change curve arithmetic.

## Basin summaries and profiles

`GPUTerrainCatchmentSummary` computes valid area, mean/minimum/maximum elevation, stream length, drainage density, cumulative normalized-elevation bins and directed stream profiles. Finite elevation is the validity mask; out-of-range basin IDs are excluded. A stream cell is any nonzero `streams` word other than the unresolved sentinels (0xffffffff, 0xfffffffe), so a mask of resolved Strahler orders counts every stream edge. `flowDirections` are ESRI codes unless `directionEncoding` names `'whitebox'` or `'taudem'`. Each stream edge is counted once in its source basin, including an edge crossing a basin boundary. Nonstream receivers end a stream profile. Cycles and invalid directions remain unresolved. Empty basins have zero area/length and NaN mean/extrema/density.

Stream-mask words have the following existing meanings in both contributor and operation forms, for an otherwise eligible cell with a known valid direction. These are stream-port codes; direction-port codes are separate. Direction validity takes precedence over a stream stop or membership: StreamOrder gives 0 for direction `0xffffffff` even with stream `0xffffffff`; FlowDistance gives NaN, validity 0 and terminal `0xfffffffe` for direction `0xfffffffe` even with stream 1. A nonzero FlowDistance direction without a receiver is likewise unresolved.

| `streams` word | StreamOrder | CatchmentSummary | StreamNetwork | FlowDistance |
| --- | --- | --- | --- | --- |
| `0` | Nonstream | Nonstream (profile status 0) | Nonstream | Continue tracing |
| `1..0xfffffffd` | Membership | Membership | Membership | Stream stop |
| `0xfffffffe` | Membership | Unknown (profile status 2) | Unknown, counted unresolved | Unknown, invalid distance |
| `0xffffffff` | Unknown order | Unknown (profile status 2) | Unknown, counted unresolved | Unknown, invalid distance |

The normal unresolved word from `GPUTerrainFlow.streams` is `0xffffffff`, which every listed consumer recognizes. For an imported mask that uses `0xfffffffe` as unresolved, translate it to StreamOrder's existing unknown word before supplying that port. For host rows, for example:

```ts
declare const importedStreams: Uint32Array; // host rows before graph upload
const streamOrderMask = Uint32Array.from(importedStreams, word =>
  word === 0xfffffffe ? 0xffffffff : word
);
```

For an otherwise eligible one-cell terminal with `streams = [0xfffffffe]`, StreamOrder returns order 1 (one member without donors), while CatchmentSummary returns profile status 2. The translated `[0xffffffff]` gives StreamOrder's unknown order `0xffffffff`; no existing code meaning changes. StreamOrder's convergence flag describes computation progress: this unknown order can coexist with `converged = 1`. Receiver cycles instead clear convergence; the fixed-bound Euler-tour route always reports iteration limit 0, including odd cycles that keep changing during ranking.

In CatchmentSummary, basin exclusion (an out-of-range basin ID), nonfinite elevation or zero validity wins over unknown stream membership: an excluded row has `profileStatus = 0`, even with an unknown stream word. An entirely excluded domain reports `invalidCount = cellCount`, `converged = 1` and `iterationLimitReached = 0`. Profile state 2 for unknown membership applies only to an otherwise eligible row.

StreamNetwork cannot certify junctions from unknown donor membership or unknown donor directions. It suppresses reaches starting at or passing through such a junction, counts those stream paths as unresolved and retains separate definite reaches. An unresolved stream word with a known receiver makes that receiver's junction uncertain; an unresolved direction on a possible stream donor makes each adjacent junction uncertain.

All physical quantities use the supplied planar affine coordinate units by default: lengths in coordinate units and areas in squared units, so geographic degrees are not converted to meters. With `cellSizeMode: 'web-mercator'` or `'geographic'` (axis-aligned grids only) areas are square meters at each cell's row, and stream lengths, profile distances and gradients use the ground length of each D8 move at its midpoint row, the same rule as `getD8Distance`. Elevation statistics keep the elevation's units. An optional `validity` view (uint32, nonzero valid) marks `elevation` NaN where zero. A rotated affine is supported. The executed reference is explicitly composed pysheds catchment membership plus independent NumPy reductions, not a claim that one upstream toolbox exposes this exact API. Basin IDs are stably sorted once and converted to contiguous ranges. Statistics and each histogram bin reduce consecutive tiles of at most 256 sorted cells per invocation, so even a single dominant basin spreads over many GPU threads. Each tile emits one partial per basin run; exact fixed-point atomic additions combine the partials, preserving signed cancellation and the existing per-basin units. Histogram lanes run independently; no invocation walks a whole basin or all histogram bins. The per-basin sums (elevation for the mean, ground areas and hypsometry areas under `cellSizeMode`, stream length) are fixed-point integer sums in a unit set by the basin's largest term, so they do not lose accuracy with basin size: a serial float32 sum reported a mean of 2015.58 for a million cells at a constant 2000, and an area 0.6 % off. This removes basin-count times raster-size scanning. Directed profiles use pointer jumping in `ceil(log2(cellCount))` rounds; their edge-count sidecar preserves the exact `maximumSteps` contract, including the terminal inspection step. Cycles remain unresolved. Native scale coverage includes 65,536 cells, 256 basins and all per-cell profiles; each ping-pong profile state uses 16 bytes per cell. Reduction scratch uses 56 bytes per basin plus 12 bytes per basin/bin, in addition to the existing sort/range views. Construction checks uint32 index products, and graph declaration checks each reduction binding and profile state against the device storage-binding limit.

Optional scalar diagnostics live at `output.status`: `converged` is one when no profile has state 2. `iterationLimitReached` is one when a valid profile exhausts `maximumSteps` or remains cyclic after the pointer-jump round budget; a failed/invalid dependency alone does not set it. `invalidCount` counts state 0: cells excluded by basin/validity or without a stream profile. Excluded cells do not prevent convergence; an entirely excluded domain reports convergence and its excluded cell count. These diagnostics summarize profiles; the basin statistics still publish every valid basin member. The existing per-cell `profileStatus` remains available. Ports are caller-owned packed one-row uint32 views, checked for shape, aliasing and graph ownership.

`GPUTerrainCatchmentSummaryOperation` and `CPUTerrainCatchmentSummaryOperation` accept these three independently optional `output.status` names and publish one uint32 row for each requested name. Names must be nonempty, distinct and disjoint from input names and other outputs. The pure CPU result also exposes `converged`, `invalidCount` and `iterationLimitReached` as one-row arrays. Cycles and exhausted path budgets set the limit flag; unknown input alone does not. Both operations use the same output declaration and bind only requested status names.

## DEM comparison

`GPUTerrainDEMCoregistration` implements the median vertical-shift objective of xDEM `VerticalShift`.
It fits `median(moving - reference)` on stable finite cells and subtracts it. Even-sized medians
average the two middle order statistics. Equal middle values are returned directly. Unequal values
use the direct sum when it fits in float32 and a difference-based midpoint when it would overflow.
Ties are deterministic. NMAD uses `1.4826022 * median(abs(residual - median))`. There is no horizontal
resampling, Nuth–Kääb model, tilt or ICP. Construction captures the grid, options and output bindings
while retaining the identities of the GPU views. Fewer than two stable samples leave uncertainty
unresolved and output validity zero.

The caller supplies per-cell difference variance and an optional exponential spatial-correlation length in the grid's horizontal units: affine units by default, ground meters under `cellSizeMode`. The volume is in vertical units times the area units above; under `cellSizeMode` its uncertainty scales the correlated term by the mean valid cell area, an approximation of the per-cell weights. An optional `validity` view (uint32, nonzero valid) marks both DEMs NaN where zero. Zero length means independent measurement errors. `correlationLength` is the e-folding length `L` of the correlation `exp(-d / L)`: 0.37 at `L`, 0.05 at `3 L`. It is not the practical (effective) range of an exponential variogram, which is `3 L`; if your variogram tool reports that range, pass a third of it, otherwise the volume uncertainty is overstated. The bias standard error uses the large-sample Gaussian median approximation `sqrt(pi/2) * NMAD * sqrt(sum(correlation)) / stableCount`. This is an explicit model approximation; NMAD zero can underestimate uncertainty on quantized/flat data. Integrated volume variance includes pairwise measurement covariance and a common fitted-bias variance term. The model treats fitted-bias error as independent of measurement errors; it omits calibration/evaluation cross covariance, so the reported uncertainty is not an exact confidence interval for reused calibration samples. Inspect this assumption when integrating stable-ground pixels. Residual uncertainty is not automatically measurement uncertainty.

Median and NMAD use two stable GPU sorts followed by a constant-time selection; the stable count, covariance sums, valid count and volume sums are `GPUReduction` sums, so no kernel loops over cells in one invocation (float32 sums are tree-ordered, not sequential). Independent measurement covariance takes linear work. Nonzero exponential correlation retains the full dense covariance model. Each invocation sums at most 256 consecutive covariance terms; fixed-order segmented reductions join tiles into rows before the existing global reductions. This preserves the stated discrete covariance model within float32 tolerance (the covariance sum association changes), with quadratic arithmetic and two partial-sum planes of `cellCount * ceil(cellCount / 256)` float32 entries. Nonzero correlation accepts at most **92,672 grid cells** (`width * height`), enforced at construction with a contributor-ID-prefixed limit message even on devices with larger bindings. At that maximum, each plane holds 33,547,264 float32 values (134,189,056 bytes), within the core 128 MiB storage-binding limit and uint32 index range. The next cell requires 363 tiles per row and 134,561,196 bytes per plane, so it is rejected at construction. Graph declaration also checks each plane against the actual device binding limit before creating nodes. Independent errors retain linear work and scratch and are not subject to this correlated-grid cap. It does not silently truncate long-range covariance. Native scale coverage includes a 16,384-cell independent-error fit; correlated coverage checks a full independently constructed 1,024-cell covariance matrix with heterogeneous variances and a sheared affine.

## Cross-tile D8 and branching accumulation and reach IDs

Accumulation is in runoff units (a transport sum), so `GPUTerrainTiledFlow` has no length or area unit and no `cellSizeMode`. NaN runoff marks a cell invalid.

`GPUTerrainTiledFlow` consumes globally prepared D8 directions by default. With `routing: 'branching'`, each tile also supplies eight-neighbor `fractions`, such as materialized D-infinity/MFD output. In branching mode the routing comes from `fractions`; the only word read from `flowDirections` is `GPU_TERRAIN_FLOW_NONE` (0xffffffff, a cell without data), which makes the cell invalid (status 0, NaN accumulation) as in D8 mode, so the view may contain zeros when every cell has data. A stream cell is any nonzero `streams` word other than the unresolved sentinels (0xffffffff, 0xfffffffe), so a mask of Strahler orders is a valid stream mask. Positive fraction rows must sum to one within `1e-5`; zero rows are outlets. Negative/nonfinite fractions or positive edges leaving the global domain invalidate a row. Fractions are never rerouted or renormalized at seams. The required `grid` describes the complete domain. Tiles specify input-buffer origin, shape and an owned rectangle; rectangles must cover the domain exactly once without overlaps. Halo data never contributes runoff, and owner values are used at seams. In D8 mode only global zero directions represent outlets; a positive direction leaving the global domain is invalid.

On the resident route, owned-cell exchange dispatches copy routing, runoff and stream flags into one resident global DAG. Atomic dependency sweeps then resolve transport across all seams, including repeated exits/reentries and diagonal corners, without assuming the tile dependency graph itself is acyclic. Per-cell cycles remain unresolved. Once transport readiness is known, each stream cell identifies its chain predecessor; pointer jumping resolves global reach IDs in `ceil(log2(cellCount))` dispatches. Headwaters, confluences and receivers of a branching donor start new IDs. Branch degree counts every positive routing edge, including nonstream receivers; zero-weight edges do not participate. Halo outputs are invalid.

Tile ports are packed views. Use `float32` for `runoff`, branching `fractions` and `output.accumulation`. Use `uint32` for `flowDirections`, `streams`, `output.status` and `output.reachIds`. Construction checks each port's format before selecting a route.

`tile.output.status` holds one resolution code per tile cell. Code `0` marks a halo slot or invalid owned cell, `1` marks a resolved owned cell, and `2` marks an unresolved owned cell. Cycles, failed dependencies and exhaustion of the resident sweep budget can leave cells unresolved.

`output.status` holds optional aggregate diagnostics over owned cells. `invalidCount` counts owned cells with code `0`. `converged` is `1` when no owned cell has code `2`, including when every owned cell is invalid. On the resident route, `iterationLimitReached` is `1` only when cells remain unresolved and the solver stops at `maximumIterations` without reaching its no-progress condition. A stalled cycle can return both flags as `0`. For example, directions `[1, 16]` with a budget of 128 stop after the first logical sweep. The tiled D8 route always writes `0` to `iterationLimitReached`.

The three aggregate destinations are caller-owned packed one-row `uint32` views, checked for shape, aliasing and graph ownership. Supplying any other aggregate status destination, including `complete`, causes a construction error on either route.

With `execution: 'resident'` or branching routing, exchange and solver scratch use approximately 60 bytes per global cell plus small loop-control buffers, independent of halo size, in addition to caller-owned tile inputs and outputs. The largest mandatory single binding is the eight-fraction array at 32 bytes per cell, including resident D8 mode. Graph construction rejects bindings exceeding device limits. This is an explicit resident full-domain strategy; it is not out-of-core hydrology. The default/explicit sweep budget is the same as `GPUTerrainBranchingFlow`.

For preprocessing, compose `GPUTerrainFlow` once over the complete resident elevation domain with explicit `fillDepressions` and/or `resolveFlats`. Pass its directions and streams to tiled consumers; for branching, materialize `GPUTerrainFlowFractions` from its **filled** surface and matching parameters. Tile input views can borrow those whole-domain buffers with `column: 0`, `row: 0`, whole-domain width/height and disjoint owned rectangles. This performs no CPU readback, rerouting, or tile-edge filling. The integration test exercises a depression and flat spanning the ownership seam for D8 and Freeman MFD, and compares every owned accumulation with the existing whole-domain operator. Independently preprocessing each tile is not equivalent and is not the provided strategy.

## Hydrology path classes

`GPUTerrainFlowDistance` and `GPUTerrainStreamNetwork` (in `gpu-terrain/hydrology`) resolve every cell's downstream path by pointer jumping. They schedule up to `max(1, ceil(log2(min(maximumSteps, cellCount))))` rounds, each doubling the jump and alternating between two state buffers. The GPU gate stops the loop once a round changes nothing. Both expose `estimatedCommandNodeCount` and validate it against the command node budget. Lengths and distances use tree-ordered float32 sums in affine units by default or ground meters under `cellSizeMode`. Terminal cells, validity, reach cells and counts are exact. Both take `directionEncoding` for other D8 numbering conventions. A nonzero `streams` word denotes a stream cell except for the unresolved sentinels. The direction and stream sentinels supply the no-data information.

`GPUTerrainStreamNetwork` accumulates each reach's length up to its next junction or terminal cell. The reach ending at a junction includes the edge into that junction. A reach starting at the junction begins with its outgoing edge. Each pointer-state buffer uses 24 bytes per grid cell, checked against the device's single-binding and allocation limits. `GPUCompaction` orders the reaches by source cell, an inclusive `GPUScan` converts vertex counts to offsets, and `GPUReduction` counts unresolved cells. When `sourceCells` or `positions` are too small, the reaches that fit in order are kept (a prefix) and `status.overflow` is set. Use one-row `uint32` views for `reachCount`, `vertexCount`, `unresolvedCount` and `status.overflow`. The only writable field in `output.status` is `overflow`.

`positions` are cell centers in world coordinates minus the compile-time `localOrigin` of `GPUTerrainStreamNetwork` (default `[0, 0]`, so absolute). The float32 spacing is 0.5 m at a UTM northing of 4.5e6, so a vertex is up to 0.25 cell off for 1 m cells. The spacing is 7.6e-6 degree at longitude 122, about a third of a cell for 1e-5 degree cells. Pass the grid origin `[grid.affine[2], grid.affine[5]]` as `localOrigin` and add it back in float64 (or use it as the layer's coordinate origin) to get exact cell centers. The contributor's `localOrigin` field holds the value used.

Terrain flow-distance graph operations capture grid geometry, path settings and input and output names when constructed. Unknown `output` keys produce a construction error. The direct `GPUTerrainFlowDistance` and `GPUTerrainStreamNetwork` contributors capture grid geometry, path settings and bindings at construction. The stream network also captures `localOrigin`. Their command estimates and lowering share the construction-time pointer-jumping round count. Bound GPU views retain their identities and their contents remain per-frame inputs.

## Executed references and scale coverage

`modules/analysis/test/oracles/terrain-upstream.py` executes pinned pysheds 0.5, xDEM 0.1.6, WhiteboxTools 2.4.0 (Python wrapper 2.3.6), NumPy 2.2.6 and SciPy 1.15.3. The adjacent requirements file and checked-in JSON preserve the inputs, reference versions and outputs. It checks supplied D8/MFD accumulation, xDEM vertical shift and NMAD, and a forced Whitebox escape corridor. Catchment statistics are explicitly composed pysheds membership plus independent NumPy reductions. Hierarchy comparisons use independently labeled SciPy sublevel components and their area/volume, so equal-height zero-persistence tree refinements do not produce false topology mismatches.

Whitebox lowers the starting pit by its flat increment in the corridor fixture, while this contributor preserves the pit elevation and minimizes its explicitly stated cut objective. Tests retain and compare both outputs and the common drainage corridor; they do not claim general Whitebox elevation or path-cost identity.

`terrain-upstream-scale.spec.ts` compares D8 and branching accumulation over four owned tiles against the whole-domain operator at 65,536 cells, with deliberately poisoned halo samples. It also covers 16,384-cell forward/reverse chains, 16,384-cell hierarchy/DEM processing, selected-pit breaching and 256-basin/profile reductions on a 65,536-cell domain, and the resident preprocessing composition. Timing messages include compilation, submission, readback and test assertions and are smoke-test evidence, not isolated GPU throughput benchmarks. One headless Chromium run measured 625 ms for whole-domain plus tiled D8, 486 ms for the same branching case, 268 ms for combined 16,384-cell hierarchy/DEM processing, 98 ms for 64-pit breaching, and 361 ms for 256-basin/profile processing. Pipeline caches and CPU assertion costs affect these numbers. Inspect unresolved status on larger or deeper problems; none of these contributors falls back to a CPU algorithm.

## Separate phase measurements

The opt-in `terrain-processing-benchmark.spec.ts` covers all six terrain roadmap rows at 64 and
16,384 cells. Its raw phase record
includes source hashes, device limits, initial allocation/preparation/upload, graph declaration,
synchronous compilation, first submit/fence, three repeated in-place upload/submit samples, full
output readback, native GPU timestamps and actual compiled transient allocation. Run it with
`yarn test-benchmarks modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing-benchmark.spec.ts`.
The launcher enables benchmark flags, uses one worker and forwards the selected file.

The following measurements predate parallel depression activation and window-cell breach search; rerun the benchmark for their current timing and scratch usage. The Apple WebGPU/Metal device measured the following at 16,384 cells. Both timing columns are
medians of three repeated submissions, and scratch excludes caller inputs/outputs and driver
allocations. GPU timestamps separate compute passes and therefore describe the instrumented run.

| Workload | Submit/fence wall time (ms) | GPU node time (ms) | Resident scratch (bytes) |
| --- | ---: | ---: | ---: |
| Bounded breaching, 64 pits | 0.9 | 0.324 | 65,536 |
| Directed-chain transport | 4.4 | 2.959 | 66,844 |
| Nested depression hierarchy, one query stage | 52.2 | 50.610 | 655,872 |
| 128 basin summaries and stream profiles | 2.6 | 0.512 | 853,504 |
| Vertical DEM fit, independent errors | 8.7 | 6.580 | 525,312 |
| D8 accumulation across two owned regions | 2.6 | 0.815 | 786,460 |

At 64 cells, submit/fence medians range from 0.7 to 2.1 ms; the directed-chain CPU reference is
below the browser timer resolution. At 16,384 cells that CPU recurrence takes 0.3 ms, less than
the measured GPU transport submission: these cases establish no GPU speed advantage. The
nested hierarchy exposes the serial activation cost that a monotone single-basin surface can
hide. Repeated samples reupload identical input bytes and reuse the compiled graph; they measure
the update path without changing topology. Full output assertions pass, while upstream and
adversarial tests above establish numerical semantics. These observations supplement the larger
65,536-cell correctness workloads; they do not establish a general device or throughput limit.

## Executable computation lenses

These examples execute the public contributors on small synthetic grids and capture actual GPU results, kernels, and command graphs.

### GPUTerrainBreach

Scratch and caller bindings are validated before graph declarations. elevationDecrement must round
to a finite float32 value.

{/* lens:GPUTerrainBreach */}

::lens{scenario=gpu-terrain.terrain-breach rung=result}

::lens{scenario=gpu-terrain.terrain-breach rung=graph}

### GPUTerrainBranchingFlow

Branching flow remains resident and is bounded by 32,768 command nodes and actual device bindings.

The public contributor exposes `getCommandNodes(graph)`. Resident tiled composition obtains the
four-word iteration gate status through an internal module factory; the former internal
`getCommandNodesWithIterationStatus` class method is no longer exposed. Both paths use the same
validated contributor and kernel builder, including cached construction-time distance declarations.
This keeps private gate ports out of the public class without changing status words or graph nodes.

{/* lens:GPUTerrainBranchingFlow */}

::lens{scenario=gpu-terrain.terrain-branching-flow rung=result}

::lens{scenario=gpu-terrain.terrain-branching-flow rung=graph}

### GPUTerrainFlowFractions

Materializes eight fractions and eight edge lengths per cell from elevation, D8 fallback directions
and routing parameters; unresolved receivers retain NaN fractions. See [inputs, outputs and units](#branching-consumers).

{/* lens:GPUTerrainFlowFractions */}

::lens{scenario=gpu-terrain.terrain-flow-fractions rung=result}

::lens{scenario=gpu-terrain.terrain-flow-fractions rung=graph}

### GPUTerrainDepressionHierarchy

Builds a sublevel-set merge tree and stage curves from elevation and explicit outlets; inspect
capacity overflow before using the hierarchy. See [inputs, outputs and limits](#depression-hierarchy-and-stage-curves).

{/* lens:GPUTerrainDepressionHierarchy */}

::lens{scenario=gpu-terrain.terrain-depression-hierarchy rung=result}

::lens{scenario=gpu-terrain.terrain-depression-hierarchy rung=graph}

### GPUTerrainCatchmentSummary

Aggregates basin statistics and directed stream profiles, with separate per-cell profile status and
optional scalar resolution diagnostics. See [inputs, outputs and limits](#basin-summaries-and-profiles).

{/* lens:GPUTerrainCatchmentSummary */}

::lens{scenario=gpu-terrain.terrain-catchment-summary rung=result}

::lens{scenario=gpu-terrain.terrain-catchment-summary rung=graph}

### GPUTerrainDEMCoregistration

Fits a median vertical shift on stable cells and reports residual NMAD and volume uncertainty under
the supplied variance/correlation model. See [inputs, outputs and limits](#dem-comparison).

{/* lens:GPUTerrainDEMCoregistration */}

::lens{scenario=gpu-terrain.terrain-dem-coregistration rung=result}

::lens{scenario=gpu-terrain.terrain-dem-coregistration rung=graph}

### GPUTerrainTiledFlow

`execution: 'auto'` selects resident flow when the global eight-fraction plane fits the views'
graph device, otherwise bounded D8 tile/boundary reconciliation. `execution: 'resident'` and all
branching routing use the resident route; `execution: 'tiled'` requires D8.
`getExecutionPlan(device)` returns the requested and selected execution, fraction-plane bytes and
command-node estimate without declaring resources. `selectedExecution` and `estimatedCommandNodeCount`
describe the views' graph device; `worstCaseCommandNodeCount` retains the conservative cross-device
bound. Admission and declaration use the same selector. The selected estimate, including optional
status allowances, must be at most **32,768 command nodes**. Sequence nodes can expand into multiple
GPU commands, so this bound does not cap the number of dispatches or submitted commands.

Resident routing accepts at most **536,870,911 global cells** (`floor((2^32 - 1) / 8)`), because its
eight-fraction plane is uint32 indexed. Tiled D8 accepts at most **4,294,967,295 global cells**
(`2^32 - 1`); each grid axis is at most **2,147,483,646**. A **32768 × 16384** grid has 536,870,912
cells and belongs on the tiled side: 512 disjoint 1024 × 1024 owned cores have a conservative
3,072-command-node estimate. This is a host plan, subject to the actual device binding checks.

On tiled D8, each owned tile forest and the combined coarse boundary forest contain at most
**536,870,911 cells**. Tile index arrays have at most **4,294,967,295 scalar uint32 words**.
The dominant tile and boundary tour-sum planes each use **32 bytes per forest cell**; these and
each rectangle/row-band/column-band index binding must fit both `maxStorageBufferBindingSize`
and `maxBufferSize` on the actual device. Caller views must also satisfy their binding limits.
These constraints apply together; the global cell ceiling alone does not certify a request.
Tiled D8 keeps maximum-tile scratch plus a coarse boundary forest; caller inputs/outputs remain
resident. Host paging and branching reconciliation remain open.

{/* lens:GPUTerrainTiledFlow */}

::lens{scenario=gpu-terrain.terrain-tiled-flow rung=result}

::lens{scenario=gpu-terrain.terrain-tiled-flow rung=graph}
