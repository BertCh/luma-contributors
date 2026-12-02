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

## GPUTerrainSurfaceRunoff

Import `GPUTerrainSurfaceRunoff` from `@luma-contributors/analysis/gpu-terrain` and add it to a
`GPUCommandGraph`. The contributor advances shallow surface water over a DEM with a staggered
local-inertial scheme. The model omits advective momentum and targets subcritical floodplain flow.
Steep slopes, very low friction and supercritical fronts reduce accuracy. The open boundary and
infiltration rate are simplified model inputs. See the [Bates, Horritt and Fewtrell formulation](https://doi.org/10.1016/j.jhydrol.2010.03.027).

Supply an orthogonal grid and a DEM band with elevations in meters. `cellSizeMode: 'uniform'`
uses metric affine axes and permits rotation. The `'geographic'` and `'web-mercator'` modes
require axis alignment and use WGS84 ground distances and row-dependent areas. A common DEM
calibration offset cancels before conversion to float32. No-data cells are impermeable and are
excluded from storage and forcing totals. Accepted steps clear their depth, remainder and history,
and zero the discharge on faces adjoining them.

Initialize the four persistent, imported `float32` views before the first encoding. All writable
ports need distinct physical buffers disjoint from read-only inputs. For a grid of width `W` and
height `H`, the cell views are row-major with `W * H` values.

| State view | Layout and initialization |
| --- | --- |
| `depth` | Cell depths in meters. Use zero in dry cells. |
| `depthRemainder` | Signed sub-ulp depth correction in meters. Initialize to zero and retain it with depth across replays or checkpoints. |
| `faceDischarge` | `(W + 1) * H` column-normal faces, then `W * (H + 1)` row-normal faces, both row-major in m³/s. Positive values point toward increasing column or row. Initialize to zero for water at rest. |
| `maximumDepth` | Cell depth history in meters. Initialize to zero or known historical depths. |

`getGPUTerrainSurfaceRunoffFaceCount(W, H)` gives the face view length. Add the remainder to the
rounded depth to recover the represented depth at higher precision. Re-encode the same graph to
advance the same buffers. Keep the DEM, geometry and boundary consistent while continuing a run.

Pack `parameters` with `getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode)`.
The 10 `float32` values can be updated through a `GPUParameterBuffer` between encodings. Defaults
are `timeStep: 1` second, `courantFactor: 0.5`, `dryDepth: 1e-5` meters, `manningRoughness: 0.03`
s/m^(1/3), and zero `rainfallRate` and `infiltrationRate` (m/s). Aligned `rainfall`, `roughness`
and `infiltration` bands override the corresponding scalar at valid nonnegative calibrated
samples. Infiltration is capped by local water plus rain early in each step.

The default `'closed'` boundary keeps external discharge zero. `'open'` uses an outward-only
flux to a dry exterior at the local bed with a half-cell normal distance. Row-normal face widths
in geographic and Web Mercator modes use the face latitude and go to zero at a geographic pole.
Each step uses one flux per face and limits the outgoing volume to the donor's available water.

The CFL bound is `courantFactor / sqrt(g * hMax * (dxMin^-2 + dyMin^-2))`, where `hMax` is the
maximum active depth at the start of the step and `dxMin`, `dyMin` are the minimum ground spacings.
The default `'adaptive'` time stepping caps the requested duration at this bound. An entirely
dry grid uses the requested duration. `'fixed'` refuses a step above the bound. A refused step or
numerical failure preserves the last accepted state. A zero-step encoding publishes diagnostics
with the supplied state unchanged.

`output.velocityMagnitude` is a packed `float32` cell view in m/s and `output.validity` is a
`uint32` mask for usable cell depths and speeds. The scalar `uint32` status views are `complete`
(all requested steps accepted and results usable), `validity` (usable controls, active state, speeds
and ledger), `iterationCount` (accepted steps), `cflExceeded` (fixed-step refusal) and
`approximation` (always one). The scalar `float32` `simulatedTime` and `lastTimeStep` are in seconds.

`status.massBalance` reports `initialStorage`, `rainIn`, `infiltrationLoss`, `outflow`, `stored`
and `residual` in one-row `float32` views in m³. Each encoding starts a new ledger. The residual
is `stored − initialStorage − rainIn + infiltrationLoss + outflow`, evaluated as a sum of cell
imbalances before rounding the independent domain storage totals.

The contributor accepts up to 16,777,216 cells and 256 steps per encoding. Device dispatch and
storage limits can reduce the usable size. The largest solver binding that scales with cell count
uses 16 bytes per cell. Discharge storage uses four bytes per face.

{/* lens:GPUTerrainSurfaceRunoff */}

{/* parameters: GPUTerrainSurfaceRunoff generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainSurfaceRunoff` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainSurfaceRunoff`.

- Packer: `getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH` (10) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `cellSizeMode` (`GPURasterCellSizeMode`)

Parameter-buffer settings packed by `getGPUTerrainSurfaceRunoffParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` (optional) | `number` | Fixed step or upper bound on an adaptive step, in seconds. Defaults to 1. |
| `courantFactor` (optional) | `number` | Safety factor for the two-axis CFL bound, in (0, 1]. Defaults to 0.5. |
| `rainfallRate` (optional) | `number` | Scalar precipitation rate in m/s. Defaults to 0. |
| `manningRoughness` (optional) | `number` | Scalar Manning coefficient in s/m^(1/3). Defaults to 0.03. Zero disables drag. |
| `infiltrationRate` (optional) | `number` | Scalar infiltration capacity in m/s. Defaults to 0. |
| `dryDepth` (optional) | `number` | Depth at or below which a face does not carry flow, in meters. Defaults to 1e-5. |

{/* /parameters */}

## GPURasterTracerTransport

Import `GPURasterTracerTransport` from `@luma-contributors/analysis/gpu-terrain` and add the
producer with `graph.add(producer)`. Supply an orthogonal raster grid, a packed `float32`
water-depth band in meters, and packed `float32` tracer mass per unit ground area. Initialize
mass as depth × concentration. The depth band accepts a validity mask, calibration and a raw
no-data sentinel. Uniform cell sizes use metric affine axes. Geographic and Web Mercator modes
require an axis-aligned grid and use row-dependent ground areas and face widths. Cell and face
order follow the input affine.

Supply `(W + 1) * H` column-normal discharges as `faceDischargeX` and `W * (H + 1)` row-normal
discharges as `faceDischargeY`. Both are row-major `float32` views in m³/s. Positive flow points
toward increasing column or row. To borrow `GPUTerrainSurfaceRunoff.state.faceDischarge`, create
two read-only graph views on its buffer. Start the second view at the original byte offset plus
`4 * (W + 1) * H`.

Use `carrier: 'continuity'` with the depth snapshot from before one accepted runoff step, its
accepted face discharges, and its duration. The tracer advances water depth by face-volume
balance at every stage and computes concentration from that stage's depth. Flux-only
redistribution preserves constant concentration with compatible boundary data. Snapshot the
pre-step depth separately if runoff updates depth in place. A multi-step batch's final discharge
describes its last accepted step. Supply separate tracer forcing for rainfall and infiltration.
The default `carrier: 'fixed-depth'` uses the supplied depth throughout the interval. Divergent
discharge in this mode can change concentration as tracer mass moves.

Pack the settings and frame geometry with
`getGPURasterTracerTransportParameterValues(settings, grid, cellSizeMode)` into a 12-row `float32`
`GPUParameterBuffer`. Flux evaluation limits concentration to `[0, maximumConcentration]`.
`boundViolationCount` counts final wet-cell concentrations beyond either bound by more than
`boundTolerance`.

Upwind advection is the default. `scheme: 'muscl'` uses minmod face reconstruction and SSP RK2.
Diffusive face flux uses the smaller wet depth, diffusivity and the face-width-to-distance
ratio. The GPU computes a stable duration from local water volumes and outgoing advection and
diffusion coefficients, then takes the domain minimum with a combined Courant limit of `0.98`.
MUSCL weights outgoing advection by 1.5 to allow for face reconstruction.
For four wet neighbors with constant depth and square cells at rest, `D Δt / Δx² ≤ 0.245`.
Continuity uses the minimum eligible wet depth over the requested interval to bound the work and
rejects an interval that would produce a negative final depth beyond float32 rounding. Near-drying
cells can require a shorter interval or a larger iteration budget.

If the budget covers the interval, substeps divide it evenly. Otherwise the operation advances
by the stable duration per substep and publishes the elapsed prefix. `maximumIterations: 0`
publishes a checkpoint. `maximumIterations` permits up to 256 substeps with two graph nodes per
declared substep. A grid may hold up to 4,194,304 cells, subject to the device's storage limits.

Each accepted substep applies exponential reaction after transport at the updated wet depth,
using `decayRate + settlingVelocity / depth` as the reaction rate. The sequential splitting is
first order when transport and reaction interact. Dry cells can receive advected mass and retain
stored mass subject to decay. They have no concentration, outgoing tracer, diffusion or settling.
No-data cells preserve stored mass and close their faces. The default closed perimeter is
impermeable. An open perimeter allows advective inflow and outflow with zero diffusive flux.
Open inflow extrapolates the adjacent wet concentration unless `inflowConcentration` is supplied.
The gross boundary ledger uses concentrations from each substep's transport stages.

`output.mass`, `output.concentration` and `output.validity` are caller-owned views with `W * H`
rows. Wet-cell concentration is NaN where its validity word is zero. Keep outputs distinct from
inputs. Output fields must use disjoint logical ranges, and fields written in the same dispatch
also require disjoint aligned binding ranges. `status.complete` and `status.simulatedTime` can
occupy consecutive words of one buffer. Replay starts from the current input mass. To feed the
result forward, swap the input and output views for the next interval or schedule a separate copy.

`output.status` has one-row `uint32` views for `validity`, `approximation`, `complete`,
`iterationCount`, `converged`, `iterationLimitReached` and `boundViolationCount`. `converged`
means the requested time interval finished with usable arithmetic. `complete` also requires zero
out-of-tolerance concentration violations. `approximation` is one for this numerical scheme. The
one-row `float32` `simulatedTime` reports seconds advanced. Invalid controls, active discharges or
initial values prevent advancement and produce a diagnostic checkpoint. The checkpoint replaces
nonfinite input mass with zero, and missing depth is supported as no data. Check the scalar
`status.validity` before consuming the result.

`status.massBalance` contains one `float32` row each for `initialMass`, `totalMass`, `inflow`,
`outflow`, `reactionLoss` and `residual`, in tracer mass units. The residual is equivalent to
`totalMass + outflow + reactionLoss − inflow − initialMass`, evaluated as a sum of local
imbalances. A per-cell low word retains mass changes between substeps so repeated changes below
the stored mass's float32 precision contribute to the final mass and residual.

The GPU tests check transport against an analytic advection–diffusion Gaussian, a rotating cone
and exponential settling in still water. Computation lens coverage is pending.

{/* lens:GPURasterTracerTransport */}

{/* parameters: GPURasterTracerTransport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterTracerTransport` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPURasterTracerTransport`.

- Packer: `getGPURasterTracerTransportParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH` (12) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `cellSizeMode` (`GPURasterCellSizeMode`)

Parameter-buffer settings packed by `getGPURasterTracerTransportParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` (optional) | `number` | Requested duration in seconds. Defaults to 1. |
| `diffusivity` (optional) | `number` | Horizontal diffusivity in m²/s. Defaults to 0. |
| `decayRate` (optional) | `number` | First-order decay rate in s⁻¹. Defaults to 0. |
| `settlingVelocity` (optional) | `number` | Settling velocity in m/s. Defaults to 0. |
| `dryDepth` (optional) | `number` | A cell is wet only above this water depth in meters. Defaults to 1e-5. |
| `maximumConcentration` (optional) | `number` | Upper concentration for flux evaluation and bound diagnostics. Defaults to the float32 maximum. |
| `boundTolerance` (optional) | `number` | Absolute concentration tolerance for bound diagnostics. Defaults to 1e-5. |
| `inflowConcentration` (optional) | `number` | Optional prescribed concentration on open inflow. Defaults to using interior concentration. |

{/* /parameters */}

## GPURasterInundationRecord

Import `GPURasterInundationRecord` from `@luma-contributors/analysis/gpu-terrain`. Supply packed
float32 buffer bands for `depth` (m) and `velocityMagnitude` (m/s) on the same raster grid. Each
band can have its own uint32 validity mask, raw no-data sentinel, scale and offset. Every plane
follows the input affine's row order.

For a grid of N cells, supply three distinct persistent buffers.

| Destination | Layout |
| --- | --- |
| `output.statistics` | Six float32 planes of N cells each. In order, they hold maximum depth, duration in seconds, peak speed, peak momentum flux per unit density, peak hazard rating, and the duration rounding remainder. Preserve the remainder when checkpointing. |
| `output.steps` | Two uint32 planes of N cells each for first arrival step and duration steps, in that order. |
| `output.validity` | One uint32 word per cell. Its bits describe the latest sample. |

Initialize the buffers with `graph.add(GPURasterInundationRecord.getResetCommandNodes(graph, output))`.
If using a separate reset graph, import the same physical buffers there. Reset sets first arrival
to `GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED` (4,294,967,295) and clears the other planes.
Add the contributor with `graph.add(record)`. Call `record.getOutputViews(graph)` to borrow the eight
named result views without copying.

Pack the five uint32 parameter words with `getGPURasterInundationRecordParameterValues(settings)`.
Submit accepted post-step samples once each in increasing `stepIndex` order, from 0 through
4,294,967,294. Each `timeStepSeconds` must be positive normal float32. The first arrival is the
first sample strictly above `wetDepthThreshold`, which defaults to zero. Duration counts each
sample strictly above `durationDepthThreshold` and adds that sample's interval in seconds. Both
thresholds are nonnegative finite float32, and the duration threshold defaults to the wet threshold.
Keep both thresholds and the `debrisFactor` (0 to 1, default 0) fixed within a record.

Usable depth updates maximum depth, arrival and duration even when speed is unavailable. With
positive depth and usable speed, the contributor computes momentum flux per unit density as
depth × speed² and applies the [Environment Agency hazard equation](https://assets.publishing.service.gov.uk/media/602d040fd3bf7f721a23a993/Flood_risk_assessment_guidance_for_new_development_-_phase_2_technical_report_Full_Documentation_and_Tools.pdf#page=195),
depth × (speed + 0.5) + debris factor. A usable dry sample contributes zero to all three peaks.
Arrival and duration have the resolution of the supplied samples.

| `GPU_RASTER_INUNDATION_RECORD_VALIDITY` flag | Latest-step evidence |
| --- | --- |
| `depth` (1) | Depth was usable for maximum depth and arrival. |
| `duration` (2) | The duration update was accepted, including a valid sample at or below the threshold. |
| `peakSpeed` (4) | Depth and speed were usable for the speed peak. |
| `peakMomentumFlux` (8) | The sample was usable and its momentum flux fit the output range. |
| `peakHazardRating` (16) | The sample was usable and its hazard rating fit the output range. |

Invalid depth or controls clear all bits. An unrepresentable update preserves that field's history
and clears its bit. Duration accumulates with a separate float32 remainder to retain sub-ulp
intervals within the helper's subnormal limits. The reset and step each use one dispatch, without
scratch allocation or atomics. The step uses at most eight storage bindings. Capacity is at most
268,435,455 cells and is further bounded by the device's storage binding, buffer and dispatch limits.
The statistics buffer uses 24 bytes per cell.

To record each accepted `GPUTerrainSurfaceRunoff` step, encode runoff one step at a time. Use its
`state.depth` and `output.velocityMagnitude` as bands with `output.validity` on both. Check
`complete` and `iterationCount` on the caller side, then pack the reported `lastTimeStep` as the
interval. This uses the published depth plane. Multi-step runoff batches expose the final state.

{/* lens:GPURasterInundationRecord */}

{/* parameters: GPURasterInundationRecord generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterInundationRecord` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPURasterInundationRecord`.

- Packer: `getGPURasterInundationRecordParameterValues({
    stepIndex,
    timeStepSeconds,
    wetDepthThreshold = 0,
    durationDepthThreshold = wetDepthThreshold,
    debrisFactor = 0
  }, id?)`, writes `GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH` (5) `uint32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPURasterInundationRecordParameterValues({
    stepIndex,
    timeStepSeconds,
    wetDepthThreshold = 0,
    durationDepthThreshold = wetDepthThreshold,
    debrisFactor = 0
  }, id?)`:

| Field | Type | Description |
|---|---|---|
| `stepIndex` | `number` | Zero-based label in [0, 4294967294]. Submit steps once each in increasing order. |
| `timeStepSeconds` | `number` | Seconds represented by this sample, positive normal float32. |
| `wetDepthThreshold` (optional) | `number` | Arrival requires strictly greater depth in meters. Defaults to zero. |
| `durationDepthThreshold` (optional) | `number` | Duration requires strictly greater depth in meters. Defaults to wetDepthThreshold. |
| `debrisFactor` (optional) | `number` | Additive Environment Agency hazard score in [0, 1]. Defaults to zero. |

{/* /parameters */}

## GPUTerrainHydraulicErosion

Import `GPUTerrainHydraulicErosion` from `@luma-contributors/analysis/gpu-terrain`.
Initialize the packed row-major buffers and add the contributor to a
`GPUCommandGraph` with `graph.add(new GPUTerrainHydraulicErosion(props))`. Use a writable,
unscaled float32 `GPURasterBufferBand` for `output.elevation`. Supply a uint32 band validity
mask with one word per cell when the DEM uses finite no-data values. Masked or nonfinite
elevations are closed walls and the corresponding state cells are untouched.

| Destination | Layout |
| --- | --- |
| `elevation.storage.values` | One float32 per cell, height in meters |
| `waterDepth` | One float32 per cell, finite and nonnegative on active cells |
| `sediment` | One float32 per cell, finite nonnegative suspended material as equivalent bed depth in meters |
| `outflowFlux` | Four consecutive float32 discharges per cell in m³/s, in order of increasing column, increasing row, decreasing column, and decreasing row. The grid affine gives their world directions. |
| `velocity` | Two consecutive float32 values per cell along increasing columns and rows, in m/s |
| `status` | Distinct one-row uint32 status words and one-row float32 material volumes |

Use distinct physical buffers for the writable views, disjoint from parameters and validity.
Seed water and sediment with zero for a dry initial state. Set flux and velocity to zero at rest.
An accepted step updates the velocity from the two face fluxes per axis and mean water depth.
Keep the geometry and mask fixed when replaying the graph to continue the same physical
simulation. Pack the affine and settings with `getGPUTerrainHydraulicErosionParameterValues` and
upload them to a float32 `GPUParameterBuffer` to tune controls between runs. The grid shape,
`cellSizeMode`, `boundary`, `thermalErosion` and `stepCount` are fixed at construction.
The raster affine determines orientation and spacing. Use orthogonal axes in
`uniform` mode and axis-aligned axes for `geographic` or `web-mercator` ground
distances. The default closed boundary holds water and sediment inside the grid.
An open boundary allows outward-only drainage to dry exterior at the local bed.

The hydraulic stage adds uniform rain and limits accelerated outflow to each donor's water
volume. It stores retained water before adding incoming depths. Material then exchanges according
to local bed slope and speed. Separate dissolution and deposition rates interpolate suspended
depth toward capacity. The change in bed elevation is `(suspendedDepth - capacity) * relaxation`.
Suspension rounds independently during the update toward capacity. Full relaxation stores the
capacity directly. Evaporation multiplies water depth by `max(0, 1 - evaporationRate * timeStep)`.
Sediment follows the pre-evaporation velocity and is distributed bilinearly to reachable cells.
The remap retains bilinear shares blocked by walls. When more than half of a donor's available
water leaves, the model progressively routes sediment through the interior pipe faces. Each
interior face receives a fraction of suspended sediment equal to its share of available water
times a blend weight. The weight rises linearly from zero at half discharge to one at full
discharge. Any sediment left after interior face transport and exterior export is remapped
bilinearly. With open boundaries,
the fraction of a donor's available water that drains outward carries the same fraction of its
suspended sediment. Thermal relaxation transfers bed volume down reachable edges whose slope
exceeds the talus angle.

| Control | Default | Accepted range and units |
| --- | --- | --- |
| `timeStep` | 0.05 | 1e-6 to 60 seconds |
| `rainfallRate` | 0 | 0 to 10 m/s |
| `pipeArea` | 1 | 0 to 1e6 m² |
| `sedimentCapacity` (Kc) | 1 | 0 to 1000 seconds |
| `dissolutionRate` (Ks) | 1 | 0 to 1000 per second |
| `depositionRate` (Kd) | 1 | 0 to 1000 per second |
| `evaporationRate` (Ke) | 0.01 | 0 to 1000 per second |
| `dryDepth` | 1e-5 | 1e-8 to 1 m |
| `talusAngle` | 35 | 0 to 89 degrees |
| `thermalRate` | 1 | 0 to 1000 per second |
| `massTolerance` | 0.001 | Nonnegative finite float32 m³ |

`status.massBalance` reports `initialMaterial`, `storedMaterial`, `outflow` and `residual` in
one-row float32 views in m³. The ledger totals bed elevation relative to the vertical datum
and suspended equivalent depth. It multiplies the stored float32 depths by the float32 ground
cell area using integer significands and sums signed volumes in fixed-point bins. The residual
is stored minus initial material plus the suspended material exported by accepted steps, rounded
once. The tolerance compares against the ledger's exact absolute residual regardless of GPU
reduction order. Initial and stored totals can round to the same value even when the residual
shows a loss.

Trial arithmetic checks operand ranges before operations that could overflow. Its integer flags
stop further commits and preserve every state buffer and export from the last accepted step.
Near a float32 overflow boundary the product and division guards leave a small rounding margin.
The per-run `iterationCount` counts accepted steps. `validity` certifies usable controls and state
and representable ledger totals. `massBalanceExceeded` is one when valid and the exact absolute
residual exceeds `massTolerance`. `complete` is one when all requested steps run and the ledger is
valid and within tolerance. `approximation` is one for the fixed-step stencil model. Zero steps
refresh the ledger and status while leaving all persistent state contents intact.

The model accepts 1 to 4,194,304 cells and up to 128 steps per encoding.
Device limits can lower the usable size. The hydraulic trial and optional thermal
transfer buffers each need 32 bytes per cell. Ground spacing must be between
approximately 1e-6 and 1e10 m. Geographic row edges must lie within ±90 degrees,
and Web Mercator row edges within ±250 million projected meters. Latitude-dependent
modes limit the magnitude of affine coefficients to approximately 1e32. The sediment
remap clips displacement to one cell per axis. Steep slopes and fast fronts can
require shorter time steps.

The virtual-pipe and sediment exchange stages follow Mei, Decaudin and Hu's
[Fast Hydraulic Erosion Simulation and Visualization on GPU](https://doi.org/10.1109/PG.2007.15).
This contributor uses forward sediment remapping and accounts for material
exported through the perimeter.

{/* lens:GPUTerrainHydraulicErosion */}

{/* parameters: GPUTerrainHydraulicErosion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainHydraulicErosion` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainHydraulicErosion`.

- Packer: `getGPUTerrainHydraulicErosionParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH` (15) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `cellSizeMode` (`GPURasterCellSizeMode`)

Parameter-buffer settings packed by `getGPUTerrainHydraulicErosionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` (optional) | `number` | Seconds per step. Defaults to 0.05. |
| `rainfallRate` (optional) | `number` | Uniform added depth per second. Defaults to zero. |
| `pipeArea` (optional) | `number` | Virtual pipe cross-sectional area in m². Defaults to one. |
| `sedimentCapacity` (optional) | `number` | Sediment capacity coefficient Kc in seconds. Defaults to one. |
| `dissolutionRate` (optional) | `number` | Dissolution rate Ks in 1/s. Defaults to one. |
| `depositionRate` (optional) | `number` | Deposition rate Kd in 1/s. Defaults to one. |
| `evaporationRate` (optional) | `number` | Fractional evaporation rate Ke in 1/s. Defaults to 0.01. |
| `dryDepth` (optional) | `number` | Depth at or below which no velocity is inferred. Defaults to 1e-5 m. |
| `talusAngle` (optional) | `number` | Angle in degrees at which thermal transport begins. Defaults to 35. |
| `thermalRate` (optional) | `number` | Thermal relaxation rate in 1/s. Defaults to one. |
| `massTolerance` (optional) | `number` | Absolute allowable material closure residual in m³. Defaults to 0.001. |

{/* /parameters */}

## GPUTerrainStreamPowerErosion

`GPUTerrainStreamPowerErosion` advances one implicit detachment-limited stream-power timestep on a
fixed D8 drainage forest. It can follow incision with one thermal relaxation sweep. Supply an
orthogonal affine grid and a packed, uncalibrated `float32` elevation band in meters. A zero input
validity word or a nonfinite elevation marks a missing cell. Affine raster order determines the
D8 offsets. Ground spacing comes from a metric affine (`'uniform'`), geographic degrees
(`'geographic'`), or Web Mercator (`'web-mercator'`). The latitude-dependent modes require an
axis-aligned affine.

Use `GPUTerrainFlow` with `flowRouting: 'd8'` and `accumulationUnits: 'area'` to obtain
`flowDirections` and `drainageArea` from its `output.flowDirections` and `output.accumulation`.
Both operations can run in the same graph. Direction 0 marks a fixed fluvial outlet. Contributing
area includes the cell itself and must be finite and positive for every present cell, including
outlets. Use the same grid and spacing mode in both operations and in the parameter packer.

Pack the settings and grid with `getGPUTerrainStreamPowerErosionParameterValues(settings, grid,
cellSizeMode)` into a `float32` `GPUParameterBuffer` of length
`GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH` (11), then add the producer with
`graph.add(producer)`. Dimensions, spacing mode, bound views and `maximumIterations` are fixed
at construction. Replay reads the current elevations, validity, D8 directions, area and packed
parameters. Keep the routing, area and packed geometry consistent.

### Fluvial incision and thermal relaxation

For positive slope, the implicit update is
`z′ = z + dt * (U − K * A^m * ((z′ − zReceiver′) / distance)^n)`.
There is zero incision when the uplifted elevation is at or below the updated receiver. The GPU
discovers donor-to-outlet levels and solves them in reverse, so each donor uses its receiver's
updated height. For `slopeExponent = 1`, the closed form keeps the weighted uplift term separate
from the bed-height terms. Other exponents use 24 scale-aware bisection steps. The weak-incision
branch evaluates incision from the solved slope before applying it to the bed. Recompute routing
from the revised elevations in a later submission to let drainage evolve.

Thermal relaxation uses the fluvial result. Each valid directed edge exports a volume proportional
to its excess drop above the talus slope, scaled by the smaller ground cell area and
`thermalRelaxation / 16`. The gather uses the same volume at both ends and divides net change
by the receiving cell's area. The domain edge and missing cells are closed. Fluvial outlets
can participate in thermal relaxation.

### Outputs, status and limits

Allocate `output.elevation` (`float32`) and `output.validity` (`uint32`) with `grid.width * grid.height`
rows each. Missing elevations are NaN. Allocate each required `output.status` view with one row.
Give each output a distinct physical buffer separate from all inputs.

| Status | Format | Meaning |
| --- | --- | --- |
| `iterationCount` | `uint32` | Discovered drainage levels, including outlet levels. |
| `converged` | `uint32` | The fluvial timestep completed on the supplied routing. |
| `iterationLimitReached` | `uint32` | A frontier remained when the level budget ran out. |
| `validity` | `uint32` | Zero when active links, active data or model parameters are invalid, or the frontier stalls on a cycle. |
| `massResidual` | `float32` | Stored minus pre-thermal terrain volume in m³. Exact integer sums of float32 elevation–area products are rounded once on publication. |

When the level budget runs out, incision is applied only to fully discovered basins. Thermal
relaxation still covers the valid terrain. A cycle beyond the discovered frontier is reported
as exhaustion until the frontier stalls. Invalid input or a stalled cycle skips both stages,
returns the source elevations under the input validity, and writes a NaN mass residual. The
thermal updates themselves round to float32, so the stored terrain can have a nonzero residual.

The grid supports 1–1,048,576 cells, with ground spacing of 0.001–10⁷ m per axis. Present
elevation magnitudes are limited to 10⁸ m, and contributing areas to 10⁻⁶–10²⁰ m² using
float32 endpoints. `maximumIterations` accepts 0–512 and defaults to 64. Each discovered
level scans the raster in parallel. The thermal edge scratch binding uses 32 bytes per cell.

| Setting | Default | Allowed range |
| --- | --- | --- |
| `timeStep` | 1 | 0–10⁶ caller time units |
| `upliftRate` | 0 | −10⁴ to 10⁴ m per time unit |
| `erodibility` | 1 | 0–10⁶ in units consistent with the stream-power law |
| `areaExponent` | 0.5 | 0–1 |
| `slopeExponent` | 1 | 0.5–4 |
| `talusAngle` | 35 | 0–89° |
| `thermalRelaxation` | 0 | 0–1 |

The fluvial solve follows [Braun and Willett's implicit stream-power method](https://www.sciencedirect.com/science/article/pii/S0169555X12004618).

{/* lens:GPUTerrainStreamPowerErosion */}

{/* parameters: GPUTerrainStreamPowerErosion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainStreamPowerErosion` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainStreamPowerErosion`.

- Packer: `getGPUTerrainStreamPowerErosionParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH` (11) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `cellSizeMode` (`GPURasterCellSizeMode`)

Parameter-buffer settings packed by `getGPUTerrainStreamPowerErosionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` (optional) | `number` | Duration of one fluvial timestep in caller time units. Defaults to 1. |
| `upliftRate` (optional) | `number` | Uniform vertical rate in meters per time unit, signed. Defaults to zero. |
| `erodibility` (optional) | `number` | K, in units consistent with meters, square meters and the timestep. Defaults to 1. |
| `areaExponent` (optional) | `number` | Area exponent m. Defaults to 0.5. |
| `slopeExponent` (optional) | `number` | Slope exponent n. Defaults to 1. |
| `talusAngle` (optional) | `number` | Talus angle in degrees. Defaults to 35. |
| `thermalRelaxation` (optional) | `number` | Fraction in [0, 1] controlling one thermal relaxation sweep. Defaults to zero. |

{/* /parameters */}

## GPUTerrainAdaptiveMesh

Construct `GPUTerrainAdaptiveMesh({grid, elevation, parameters, output})` and schedule it with
`graph.add(mesh)`. The grid is a square with side `2^k + 1` from 2 to 1025. Supply a packed,
row-major `float32` elevation band with identity calibration. The grid affine determines x and y
in the declared CRS, including the pixel center shift for area rasters. Elevations retain the
band's units. The affine coefficients must fit within `1e30` in absolute value. Each axis must
have a normal float32 maximum component and the absolute normalized determinant must be at least
`2^-20`.

Use a `float32` `GPUParameterBuffer` with `GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH` (13) values.
Write `getGPUTerrainAdaptiveMeshParameterValues(grid, maxError)` to pack the affine and a
nonnegative vertical tolerance in elevation units. The first 12 words carry the six affine
coefficients as low-word-first binary64 bit pairs. The last word carries the float32 tolerance.
Upload the packer’s typed array directly to preserve its bit patterns. The packer rounds a nonrepresentable tolerance
downward. Update `maxError`, elevation or validity contents to replay a compiled graph. Rebuild
for a different grid, view binding or capacity. Each writable view needs its own physical buffer.

The two root triangles share the top-left to bottom-right raster diagonal. A split bisects the
hypotenuse. The error bound for that split adds the midpoint's deviation from the interpolated
edge elevation to the larger child bound. Incident triangles share the larger bound at their
common midpoint, which keeps the mesh conforming within the tile. The selected mesh differs
from the finest piecewise-linear DEM surface by at most `maxError` vertically in sample space.
The bound is conservative, so a direct error test can select fewer triangles. Adjacent tiles
choose their boundary subdivisions independently.

Allocate `vertices` (`float32x3`) and `vertexSourceRows` (`uint32`) with the same capacity and
`triangles` (`uint32x3`) with its own capacity. Full resolution needs `side²` vertices and
`2 × (side − 1)²` triangles. Vertices are compacted in raster row order, and triangles in
breadth-first order over both trees. Triangle indices refer to compact vertices. The GPU
evaluates the affine on the sample lattice with the original coefficients and rounds each
final horizontal coordinate to float32, ties to even. The GPU
certifies counterclockwise winding in the stored float32 coordinates. Use `vertexSourceRows` to
reconstruct x and y from the affine at higher precision. The vertical bound is defined before
x and y are rounded for storage.

| Status view | Meaning |
| --- | --- |
| `count`, `vertexCount` | Readable triangle prefix and readable vertex and source-row prefix. |
| `requiredCount`, `requiredVertexCount` | Exact selected counts before clipping, including for zero-capacity queries. |
| `overflow`, `complete` | Either capacity fell short, or all selected geometry was published on a valid submission, respectively. |
| `validity`, `invalidCount` | Whether the submission was usable and how many elevation samples were missing or nonfinite. |
| `approximation` | The selected mesh is coarser than the full-resolution triangulation. |
| `iterationCount` | Bottom-up error levels evaluated, up to 20. |

Each status view is one `uint32` row. Triangle capacity clips the triangle prefix. A shortage
of vertices retains the vertex prefix and suppresses all triangles. A zero validity sample,
matching nodata sentinel, nonfinite elevation, invalid tolerance, mismatched packed affine or
uncertified triangle winding refuses the tile. A refusal leaves geometry untouched, clears the
counts, overflow, completeness, validity and approximation, and reports `invalidCount` and
`iterationCount`. Input refusals evaluate zero error levels. A winding refusal follows the full
error pass.

{/* lens:GPUTerrainAdaptiveMesh */}

{/* parameters: GPUTerrainAdaptiveMesh generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainAdaptiveMesh` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainAdaptiveMesh`.

- Packer: `getGPUTerrainAdaptiveMeshParameterValues(grid, maxError)`, writes `GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH` (13) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `maxError` (`number`)

{/* /parameters */}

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
