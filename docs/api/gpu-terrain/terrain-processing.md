# Terrain processing

Import from `@luma-contributors/analysis/gpu-terrain`.

These contributors emit WebGPU command-graph nodes. All numeric inputs and outputs remain on the GPU; there is no host convergence read or CPU algorithm fallback. Callers own outputs. Every invocation rewrites output statuses. Inputs must be packed graph views, and outputs must not alias inputs or one another. The native GPU tests are in `modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts`.

## Breaching and explicit burning

`GPUTerrainBreach` consumes explicit pit cell IDs and a canonical float32 elevation surface. The cut is vertical, so every output is in elevation units and no horizontal unit or `cellSizeMode` applies. It minimizes **summed excavation depth** on a D8 graph layered by path step. A candidate at step `s` is lowered to at most `pitElevation - s * elevationDecrement`; paths may use at most `maximumSteps` and each proposed cut at most `maximumCutDepth`. Endpoints must already lie at or below that descending level. Equal costs select the earliest step, then cell order, then predecessor ID. This is a named bounded objective, not a claim of Whitebox bitwise equivalence or global minimum earthwork volume.

The decrement must survive float32 subtraction at each pit. Nodata is a barrier: NaN, or any cell whose optional `validity` word (uint32, nonzero valid) is zero, which is treated as NaN and leaves NaN in the output elevation. A pit with invalid elevation or an unrepresentable first decrement is invalid. Failure to find a bounded path remains unresolved. Each pit search uses the original surface; overlapping proposals merge by minimum elevation. A post-edit pass checks every proposed path for strict descent and marks conflicts unresolved. Edits remain visible even for an unresolved overlapping path; callers may use the returned path/provenance to choose a different batch. The operator does not implicitly fill sinks.

`burnDepth`, when supplied, explicitly burns after breaching. Negative/nonfinite burn depths produce NaN and modification-mask bit 4. Mask bits 1 and 2 record breach and burn respectively. Burn depth is separate from the breach depth constraint. The returned cut depth includes both operations.

A path of at most `S = maximumSteps` D8 steps cannot leave its Chebyshev radius-S window. Search scratch is therefore `8 * pitCount * (S + 1) * min(width, 2*S + 1) * min(height, 2*S + 1)` bytes, independent of the rest of a large DEM. It lives in one storage binding, so `getCommandNodes` rejects a request above the device's `maxStorageBufferBindingSize` (128 MiB by default, about 15 pits at `maximumSteps` 64) with `<id> search scratch needs N bytes in one binding (limit M); reduce pitCells.length or maximumSteps`. The constructor rejects a request whose scratch word count would overflow a 32-bit index. Deterministic ordered-float integer atomic minima combine path proposals in a separate pass; applying edits scans the DEM once, rather than scanning every pit path for every cell. An additional four bytes per domain cell holds proposed edits. Searches dispatch one lane per pit/window cell for each step; each lane examines only eight predecessors. GPU gates disable remaining steps once no reachable frontier remains. Two integer atomic reductions choose the minimum nonnegative float32 cost, then the earliest `(step, cell)`; predecessor ties still use the lowest cell ID. Only selected-path tracing and verification walk serially, bounded by `maximumSteps`. `estimatedCommandNodeCount` is an upper bound of `15 + 2 * maximumSteps` for nonempty pits (6 otherwise); construction enforces the shared 32,768-node budget. Scratch initialization, winner selection and path padding are parallel and reset on every run.

## Branching consumers

For pre-routed transport supplied as caller-owned pages, use [`TerrainPagedBranchingFlow`](#terrainpagedbranchingflow).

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

`GPUTerrainDEMCoregistration` defaults to the median vertical-shift objective of xDEM
`VerticalShift`. It fits `median(moving - reference)` on stable finite cells and subtracts it.
Even-sized medians average the two middle order statistics. Equal middle values are returned
directly. Unequal values use the direct sum when it fits in float32 and a difference-based
midpoint when it would overflow. Ties are deterministic. NMAD uses
`1.4826022 * median(abs(residual - median))`. Fewer than two stable samples leave default
vertical-shift uncertainty unresolved and output validity zero. Construction captures the grid,
options and output bindings while retaining the identities of the GPU views.

The caller supplies per-cell difference variance and an optional exponential spatial-correlation length in the grid's horizontal units: affine units by default, ground meters under `cellSizeMode`. The volume is in vertical units times the area units above; under `cellSizeMode` its uncertainty scales the correlated term by the mean valid cell area, an approximation of the per-cell weights. An optional `validity` view (uint32, nonzero valid) marks both DEMs NaN where zero. Zero length means independent measurement errors. `correlationLength` is the e-folding length `L` of the correlation `exp(-d / L)`: 0.37 at `L`, 0.05 at `3 L`. It is not the practical (effective) range of an exponential variogram, which is `3 L`; if your variogram tool reports that range, pass a third of it, otherwise the volume uncertainty is overstated. The bias standard error uses the large-sample Gaussian median approximation `sqrt(pi/2) * NMAD * sqrt(sum(correlation)) / stableCount`. This is an explicit model approximation; NMAD zero can underestimate uncertainty on quantized/flat data. Integrated volume variance includes pairwise measurement covariance and a common fitted-bias variance term. The model treats fitted-bias error as independent of measurement errors; it omits calibration/evaluation cross covariance, so the reported uncertainty is not an exact confidence interval for reused calibration samples. Inspect this assumption when integrating stable-ground pixels. Residual uncertainty is not automatically measurement uncertainty.

Median and NMAD use two stable GPU sorts followed by a constant-time selection; the stable count, covariance sums, valid count and volume sums are `GPUReduction` sums, so no kernel loops over cells in one invocation (float32 sums are tree-ordered, not sequential). Independent measurement covariance takes linear work. Nonzero exponential correlation retains the full dense covariance model. Each invocation sums at most 256 consecutive covariance terms; fixed-order segmented reductions join tiles into rows before the existing global reductions. This preserves the stated discrete covariance model within float32 tolerance (the covariance sum association changes), with quadratic arithmetic and two partial-sum planes of `cellCount * ceil(cellCount / 256)` float32 entries. Nonzero correlation accepts at most **92,672 grid cells** (`width * height`), enforced at construction with a contributor-ID-prefixed limit message even on devices with larger bindings. At that maximum, each plane holds 33,547,264 float32 values (134,189,056 bytes), within the core 128 MiB storage-binding limit and uint32 index range. The next cell requires 363 tiles per row and 134,561,196 bytes per plane, so it is rejected at construction. Graph declaration also checks each plane against the actual device binding limit before creating nodes. Independent errors retain linear work and scratch and are not subject to this correlated-grid cap. It does not silently truncate long-range covariance. Native scale coverage includes a 16,384-cell independent-error fit; correlated coverage checks a full independently constructed 1,024-cell covariance matrix with heterogeneous variances and a sheared affine.

### DEM registration models

Set `registration.model` to opt into horizontal translation, iterative Nuth–Kääb alignment or
a tilt correction. Supply congruent DEMs and use `stableMask` to select the fit cells. Change
outside stable terrain remains in the result. Each axis must have at least two cells, with at
most **65,536 cells** overall. The affine must have finite, nonsingular float32 registration
coefficients and a positive finite float32 cell area. The registration graph's conservative
estimate must fit the **32,768-command-node** limit. Device binding limits also apply.

| `registration.model` | Fit and application |
| --- | --- |
| `'horizontal'` | Scores 25 bilinear pull offsets on a fixed five-by-five lattice, up to two search spacings per pixel axis. It minimizes the median absolute deviation of elevation differences over stable cells supported by every candidate. At least three common cells and a unique finite minimum are required. The winning warp gets a median vertical fit over the aligned stable overlap. This is a finite search for the xDEM DhMinimize objective. |
| `'nuth-kaab'` | Uses reference gradients in pixel space. Each update centers the stable, nonflat differences by their median, divides by reference slope tangent, and fits sine, cosine and an intercept by ordinary least squares. The fit uses all eligible cells with no aspect binning or subsampling. Starting at the third update, convergence requires an update norm strictly below tolerance. |
| `'tilt'` | Fits `a + b*x + c*y` to stable moving-minus-reference differences by ordinary least squares. The fit centers predictors over stable observations and reports the intercept at the raster center. The plane supplies the full vertical correction. This is a planar restriction of xDEM's first-order tensor-product Deramp, which also supports an `x*y` term. |

Nuth–Kääb requires a projected or local planar grid. Recognized geographic or geocentric CRS
metadata and geographic cell sizing are rejected. For absent or opaque CRS metadata, the caller
is responsible for supplying a planar affine. The other models fit within the affine coordinate
domain. The existing cell-size mode governs ground area and covariance distance.

Horizontal search spacing defaults to **0.5 pixels** and accepts **0.03125 to 4**. Nuth–Kääb
tolerance defaults to **0.001 pixels** and accepts **0.000001 to 1** after float32 rounding.
Use `getGPUTerrainDEMRegistrationParameterValues({model: 'horizontal', searchSpacing})` or
`getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab', tolerance})` from
`@luma-contributors/analysis/gpu-terrain` to pack a one-row float32 `GPUParameterBuffer`.
Pass its graph view as `registration.parameters`. A buffer update takes effect at the next
encode. Tilt accepts no parameter view. The model, grid, view shapes, correlation length and
iteration budget are fixed when constructing the contributor.

Nuth–Kääb accepts `registration.maximumIterations` from **0 to 32**, with a default of **10**.
Zero updates leave the horizontal alignment at identity and use the median vertical fit. A usable
result at exhaustion retains the current alignment. With a positive budget, `fit[0]` is the
diagnostic median after the final horizontal warp. The vertical correction in `output.transform`
comes from the last update's pre-update median and can differ from the diagnostic median.

Outputs follow the input affine and row order. Horizontal and Nuth–Kääb use bilinear pull
resampling. Every positive-weight moving tap must be in bounds, finite and valid. The optional
input `validity` mask applies at destination cells in the reference DEM and at the respective
source taps in the moving DEM. `differenceVariance` is already defined at destination cells
and is used directly. Horizontal and Nuth–Kääb retain the shared median-bias error term. Tilt
reports the median after plane removal and writes NaN to `fit[3]`. Tilt cell and volume
uncertainty use the supplied measurement variance and correlation, conditional on the fitted
plane. These estimates omit uncertainty in horizontal and plane coefficients. Latitude-dependent
cell sizing uses the mean valid cell area for volume measurement variance and sets
`output.status.approximation` for usable results. If an eligible covariance row or the volume
uncertainty overflows float32, volume uncertainty is NaN and `output.status.complete` is zero.
The usable differences and transform remain available.

For any registration model, supply a five-row float32 `output.transform` view containing
`[shiftX, shiftY, verticalCorrection, tiltX, tiltY]`. The shifts are world translations
applied to the moving grid. Negate the shifts and apply the inverse linear part of the affine to
recover the source pixel offset for pull resampling. For tilt, add
`verticalCorrection + tiltX * (x - centerX) + tiltY * (y - centerY)` to moving elevations. The
center is the midpoint of the first and last pixel centers in affine coordinates. The tilt
coefficients are per affine horizontal unit. Unusable results write NaNs to all transform rows.

Each supplied `output.status` field is a single uint32 row.

| Field | Meaning when set, or the value returned |
| --- | --- |
| `validity` | The correction is usable and there is at least one valid destination difference. |
| `iterationCount` | Nuth–Kääb updates attempted, including a failed solve. The other models return zero. |
| `converged` | Nuth–Kääb met its update tolerance or the chosen noniterative fit succeeded. |
| `iterationLimitReached` | A usable Nuth–Kääb result exhausted its update budget before convergence. |
| `complete` | The fit finished with a usable result and a finite volume summary. |
| `approximation` | A usable result used the finite horizontal search lattice or mean-area volume uncertainty. |

Insufficient stable support, an ambiguous horizontal minimum, an ill-conditioned fit or an
invalid setting can make the correction unusable. The GPU passes use published `GPUSort`
and `GPUReduction` and the package's shared 3 × 3 Cholesky fit.

[xDEM DhMinimize](https://xdem.readthedocs.io/en/stable/gen_modules/xdem.coreg.DhMinimize.html),
[xDEM affine coregistration](https://xdem.readthedocs.io/en/stable/_modules/xdem/coreg/affine.html),
[xDEM Deramp](https://xdem.readthedocs.io/en/stable/_modules/xdem/coreg/biascorr.html),
[xDEM polynomial fitting](https://raw.githubusercontent.com/GlacioHack/xdem/main/xdem/fit.py),
and [Nuth and Kääb (2011)](https://tc.copernicus.org/articles/5/271/2011/).

## GPUTerrainDEMDifference

`GPUTerrainDEMDifference` integrates signed elevation change inside one footprint. Supply the
earlier DEM or reference surface as `before` and the aligned later DEM as `after`. The sign is
`after - before`. When the magnitude strictly exceeds `levelOfDetection`, the full difference
is multiplied by ground cell area and the cell's polygon coverage fraction. Threshold equality
contributes zero. Positive terms contribute to fill and negative terms contribute their magnitude
to cut. Signed net is accumulated separately from the original signed terms.

Supply one packed row-major float32 coverage plane in the common grid's affine order. A
fraction of zero places a cell outside the footprint. Each elevation band may be buffer- or
texture-backed. The contributor resolves scale, offset, nodata and validity into float32
elevations in the band's physical units. After calibration, both epochs must share a common
vertical unit and datum. Zero mask words, nodata and nonfinite elevations mark missing data. When both bands declare a `verticalDatum`,
construction trims the tags and compares them case-insensitively. The caller establishes
compatibility when either tag is absent.

- `uniform` uses the absolute determinant of a nonsingular affine, including rotated and sheared
  grids. Use the same length unit for the affine and elevation. The determinant must round to a
  positive normal float32.
- `geographic` and `web-mercator` use axis-aligned grids, metre elevations and a threshold in
  metres. They approximate ground area using the WGS84 scale at each row center and set
  `output.status.approximation = 1`. Geographic grids use degrees and their outer latitude
  edges, including the half-cell extent of point pixels, must stay in [-90°, 90°] before and
  after packing. Packed row centers must be strictly inside those bounds.
- Recognized CRS metadata must agree with the mode. Degree-based geographic metadata requires
  `geographic`. EPSG:3857 and equivalent normalized spherical Mercator authority, WKT and
  PROJJSON declarations require `web-mercator`. The caller establishes horizontal units and
  mode compatibility for opaque or missing metadata.

Allocate `output.volume` with three float32 rows in cubic length units in the order fill, cut
magnitude and signed net. Allocate `output.validity` and each status field as single uint32
rows. Use a distinct buffer for each output, separate from every input. An empty, well-formed
footprint returns three zeros with validity and completeness set. With partial overlap,
`validity = 1` and `status.complete = 0` indicate usable totals for the observed support. Bad
settings, unsupported arithmetic, or invalid data without any usable observations yield three
NaNs and clear validity and completeness. `status.invalidCount` counts malformed coverage,
covered cells missing either epoch and covered cells with arithmetic failures. Invalid replay
settings still allow independent coverage and missing-epoch checks.

The limit is **8,388,608 cells** in one grid. Each converted epoch adds one four-byte value
and one four-byte validity word per cell. Packed views are subject to
device storage binding and buffer allocation limits. The signed terms, two gross planes and
three count planes take 24 bytes per cell before padding and reduction scratch. The largest
binding at the cap is the 96 MiB count scratch. Gross volumes and counts use the published
`GPUReduction`. Each detected cell requires a normal float32 `cellArea * coverage` and a finite,
nonzero weighted contribution. The absolute term must be below
`2^(127 - ceil(log2(grid cell count)))` to keep both gross sums in float32 range for any reduction
order. Exceeding this aggregate bound withholds all volumes independently of `invalidCount`.
Signed net uses a shared 96-bit fixed-point accumulator and rounds once on publication. With
maximum term exponent `E` and grid cell count bit length `h`, per-term quantization contributes
at most half a fixed-point unit before final rounding. The unit is
`2^(max(E, -126) + 1 + h - 95)`.

Pack the settings with `getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection, cellSizeMode})`.
The threshold is zero or a positive normal float32 in the common vertical unit. Upload the four
words through `GPUParameterBuffer` or a caller-owned storage view and add the contributor with
`graph.add(new GPUTerrainDEMDifference(props))`. Settings, elevations, masks and coverage can be
rewritten for replay. Keep grid dimensions, pixel interpretation, area model and view layouts
fixed. If the affine changes, align both epochs and coverage to it before replay.

Coregistration diagnostics can inform the detection threshold. `GPUTerrainDEMCoregistration`
publishes a corrected difference and standard deviation per cell and a volume standard
deviation over its own support. Intervals for the fractional, thresholded totals require an
explicit covariance model for measurement and shared registration errors.

{/* lens:GPUTerrainDEMDifference */}

{/* parameters: GPUTerrainDEMDifference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainDEMDifference` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainDEMDifference`.

- Packer: `getGPUTerrainDEMDifferenceParameterValues(grid, options)`, writes `GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH` (4) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUTerrainDEMDifferenceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `levelOfDetection` | `number` | Absolute elevation-change threshold in the common vertical unit. |
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | Must match the contributor. Defaults to uniform affine units. |

{/* /parameters */}

## Cross-tile D8 and branching accumulation and reach IDs

Accumulation is in runoff units (a transport sum), so `GPUTerrainTiledFlow` has no length or area unit and no `cellSizeMode`. NaN runoff marks a cell invalid.

`GPUTerrainTiledFlow` consumes globally prepared D8 directions by default. With `routing: 'branching'`, each tile also supplies eight-neighbor `fractions`, such as materialized D-infinity/MFD output. In branching mode the routing comes from `fractions`; the only word read from `flowDirections` is `GPU_TERRAIN_FLOW_NONE` (0xffffffff, a cell without data), which makes the cell invalid (status 0, NaN accumulation) as in D8 mode, so the view may contain zeros when every cell has data. A stream cell is any nonzero `streams` word other than the unresolved sentinels (0xffffffff, 0xfffffffe), so a mask of Strahler orders is a valid stream mask. Positive fraction rows must sum to one within `1e-5`; zero rows are outlets. Negative/nonfinite fractions or positive edges leaving the global domain invalidate a row. Fractions are never rerouted or renormalized at seams. The required `grid` describes the complete domain. Tiles specify input-buffer origin, shape and an owned rectangle; rectangles must cover the domain exactly once without overlaps. Halo data never contributes runoff, and owner values are used at seams. In D8 mode only global zero directions represent outlets; a positive direction leaving the global domain is invalid.

On the resident route, owned-cell exchange dispatches copy routing, runoff and stream flags into one resident global DAG. Atomic dependency sweeps then resolve transport across all seams, including repeated exits/reentries and diagonal corners, without assuming the tile dependency graph itself is acyclic. Per-cell cycles remain unresolved. Once transport readiness is known, each stream cell identifies its chain predecessor; pointer jumping resolves global reach IDs in `ceil(log2(cellCount))` dispatches. Headwaters, confluences and receivers of a branching donor start new IDs. Branch degree counts every positive routing edge, including nonstream receivers; zero-weight edges do not participate. Halo outputs are invalid.

Tile ports are packed views. Use `float32` for `runoff`, branching `fractions` and `output.accumulation`. Use `uint32` for `flowDirections`, `streams`, `output.status` and `output.reachIds`. Construction checks each port's format before selecting a route.

`tile.output.status` holds one resolution code per tile cell. Code `0` marks a halo slot or invalid owned cell, `1` marks a resolved owned cell, and `2` marks an unresolved owned cell. Cycles, failed dependencies and exhaustion of the resident sweep budget can leave cells unresolved.

`output.status` holds optional aggregate diagnostics over owned cells. `invalidCount` counts owned cells with code `0`. `converged` is `1` when no owned cell has code `2`, including when every owned cell is invalid. On the resident route, `iterationLimitReached` is `1` only when cells remain unresolved and the solver stops at `maximumIterations` without reaching its no-progress condition. A stalled cycle can return both flags as `0`. For example, directions `[1, 16]` with a budget of 128 stop after the first logical sweep. The tiled D8 route always writes `0` to `iterationLimitReached`.

The three aggregate destinations are caller-owned packed one-row `uint32` views, checked for shape, aliasing and graph ownership. Supplying any other aggregate status destination, including `complete`, causes a construction error on either route.

With `execution: 'resident'` or branching routing, exchange and solver scratch use approximately 60 bytes per global cell plus small loop-control buffers, independent of halo size, in addition to caller-owned tile inputs and outputs. The largest mandatory single binding is the eight-fraction array at 32 bytes per cell, including resident D8 mode. Graph construction rejects bindings exceeding device limits. This is an explicit resident full-domain strategy; it is not out-of-core hydrology. The default/explicit sweep budget is the same as `GPUTerrainBranchingFlow`.

Use [`TerrainPagedBranchingFlow`](#terrainpagedbranchingflow) for bounded branching transport over host pages.

For preprocessing, compose `GPUTerrainFlow` once over the complete resident elevation domain with explicit `fillDepressions` and/or `resolveFlats`. Pass its directions and streams to tiled consumers; for branching, materialize `GPUTerrainFlowFractions` from its **filled** surface and matching parameters. Tile input views can borrow those whole-domain buffers with `column: 0`, `row: 0`, whole-domain width/height and disjoint owned rectangles. This performs no CPU readback, rerouting, or tile-edge filling. The integration test exercises a depression and flat spanning the ownership seam for D8 and Freeman MFD, and compares every owned accumulation with the existing whole-domain operator. Independently preprocessing each tile is not equivalent and is not the provided strategy.

## `TerrainPagedDepressionFill`

Import `TerrainPagedDepressionFill` from `@luma-contributors/analysis/gpu-terrain`. Call `await pager.run()`
to fill depressions in an eight-connected DEM with zero epsilon. The pager preserves the input raster
affine and row order, including a negative row scale or shear. Routing and accumulation are separate
operations.

Supply `grid`, `readTile` and `output.writeTile`. Both callbacks receive `{column, row, width, height}`
in global pixel coordinates. The right and bottom edges are clipped, so each packed page uses its
clipped `width` as the row stride. Supply only the owned cells in each page. The pager captures both
callbacks at construction and calls them on the original props and output objects. `readTile` supplies
calibrated `Float32Array` elevations and an optional `Uint32Array` validity mask. A zero validity
word or nonfinite elevation marks no-data.
A valid cell on the raster edge or touching no-data is an outlet, including diagonally across tile
corners. Each sink call receives a page with `filledElevation` and `validity`. Invalid cells have
NaN elevation and validity zero. Valid cells have validity one.

Each run reads pages twice in row-major order. The first pass fills tiles independently and records
spill saddles. A host priority queue solves a coarse spill graph that joins watersheds across tile
boundaries. The second pass rereads and fills each tile, raises cells to their watershed's global
spill level where needed, and sends each owned page to the sink. Serve the same source snapshot
on both passes. The pager processes one page at a time and keeps the coarse graph in host memory
during the merge. Input contents may change between runs. The spill graph follows the tiled
Priority-Flood approach in [Barnes (2016), sections 3.1–3.3](https://richard.science/sci/2016_barnes_ppf_published.pdf).

With `device`, one reusable WebGPU graph applies the final correction for each page and checks a
GPU-written completion word before the sink runs. Omit `device` to apply the correction on the host.
Both paths use ordered float32 bit keys with `-0` below `+0` and preserve exact valid-cell words.
`tileSize` ranges from 1 to 1,024 cells per side and defaults to 256. The grid is bounded by
4,294,967,295 cells, 1,048,576 tile perimeter positions and 2,097,152 unique spill edges. The WebGPU
route needs six storage bindings and its per-page buffers must fit the device's limits.

Each pager accepts one active run. A successful `run()` returns `{complete: 1, invalidCount}` after
the sink has accepted every page. The count includes each invalid input cell once. Source, sink or
GPU publication failures reject the run. A sink that needs atomic publication can stage pages and
commit them after `complete` is one.

{/* lens:TerrainPagedDepressionFill */}

## `TerrainPagedD8Accumulation`

Import `TerrainPagedD8Accumulation` from `@luma-contributors/analysis/gpu-terrain`. Call
`await new TerrainPagedD8Accumulation({grid, tileSize, readTile, output: {writeTile}}).run()`
to count contributing cells on a pre-routed D8 raster through host callbacks.

The pager visits clipped owned tiles in raster row order. Each callback receives a
`TerrainDepressionTile` with `{column, row, width, height}` in full-grid pixel coordinates.
Pack rows with the clipped tile `width` as the stride, in the row order of `grid.affine`.
Serve one source snapshot throughout the run. `readTile` supplies a `Uint32Array` of
ESRI D8 direction words, with `0` for a terminal and `0xffffffff` for no-data. A terminal can be
a physical outlet or an interior pit.
Use the resident flow cell classifications if you need to distinguish them. Every nonterminal
must point to a valid D8 neighbor within the grid, and the routes must be acyclic. Invalid codes,
invalid receivers and cycles reject the run.

The first pass tallies each tile's contributions and records how each incoming edge connects to
a later exit. The host resolves the resulting boundary dependencies in topological order. The
second pass applies the resolved incoming counts along local edges and sends each owned page to
the sink. This counts each valid cell once along its downstream path, even when the path returns
to a tile. The pager retains tile-local cell arrays and perimeter-sized host state. The grid
supports up to 4,294,967,295 cells and 1,048,576 summed tile perimeter positions. Each perimeter
cell has at most one transfer.

`writeTile` receives independently owned arrays. Each valid cell has `validity = 1` and an exact
`Uint32Array` `cellCount` that includes itself. The construction option `accumulationMode`
selects the `Float32Array` `accumulation` words. No-data cells have zero `cellCount`, zero
`validity`, and the float32 NaN word `0xffffffff` in both modes.

- `'euler-tour'` (default) rounds each exact count once to float32, as in the resident
  `GPUTerrainFlow` D8 Euler tour in unweighted `'cells'` mode. The resident tour requires
  `8 * grid.width * grid.height <= maxStorageBufferBindingSize` on the device.
- `'pull'` starts each valid cell at one and adds its finalized local and cross-tile donors
  in resident D8 order, clockwise from east. The host rounds each addition to nearest float32
  with ties to even. Between the two row-major passes, the pager may read a tile again in
  dependency order, once per cross-tile exit carrying more than 2²⁴ contributing cells.
  Each reread uses the same source snapshot and holds one page at a time.

For completed unit-weight resident WebGPU pull, word parity is portable through 2²⁴
(16,777,216) contributors per valid result cell. Every partial sum in that range is exact.
Above that count, WGSL permits different rounding and reassociation, and word agreement depends
on backend qualification. [WGSL floating-point accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy) and [reassociation](https://www.w3.org/TR/WGSL/#reassociation).

In the seam fixture, a 2²⁴-cell basin drains through three more single-donor cells. At the
16,777,218-count seam donor, the Euler-tour word is `0x4b800001` and the host pull word is
`0x4b800000`. At the next outlet, the exact count is 16,777,219, the Euler-tour word is
`0x4b800002`, and the host pull word is `0x4b800000`.

Each pager accepts one active run. `run()` returns `{complete: 1, invalidCount}` after every
sink write finishes, counting each no-data cell once. A source, routing or sink failure rejects
the run. Earlier pages may have reached the sink. For atomic publication, stage writes and
commit after a successful run.

{/* lens:TerrainPagedD8Accumulation */}

### `TerrainPagedD8Accumulation` parameters

| Field | Type | Description |
|---|---|---|
| `id` (optional) | `string` | Identifier for diagnostics. Defaults to `terrain-paged-d8-accumulation`. |
| `grid` | `GPURasterMetadata` | Full routed raster grid and affine. |
| `tileSize` (optional) | `number` | Tile side from 1 to 1,024 cells. Defaults to 256. Right and bottom edges are clipped. |
| `accumulationMode` (optional) | `'euler-tour' \| 'pull'` | Defaults to `'euler-tour'` for one rounding per exact count. `'pull'` rounds each donor addition to nearest-even float32 in resident D8 order. |
| `readTile` | `TerrainPagedD8AccumulationProps['readTile']` | Returns packed `flowDirections` synchronously or through a promise. |
| `output` | `TerrainPagedD8AccumulationOutput` | Supplies `writeTile` for packed `cellCount`, `accumulation` and `validity`. The sink may return a promise. |

## `TerrainPagedBranchingFlow`

Import `TerrainPagedBranchingFlow` from `@luma-contributors/analysis/gpu-terrain` and call
`await pager.run()` to accumulate pre-routed branching transport over caller-owned pages.
A donor can split its flow across several tiles. Its branches can rejoin or re-enter a tile.

Supply the full affine raster `grid`, a WebGPU `device`, `readTile` and `output.writeTile`.
Both callbacks receive a `TerrainDepressionTile` with `{column, row, width, height}` in global
pixel coordinates. Pages are visited in raster row order, clipped on the right and bottom edges,
and packed at the clipped width. Serve one stable source snapshot throughout each run. A page
contains eight `Float32Array` routing fractions per cell, east first clockwise, and one finite,
nonnegative local injection in `values`. An optional `Uint32Array` validity mask uses zero for invalid
cells. Each routing row must contain only `+0` or `-0` for an outlet or sum to one within
`1e-5` with finite, nonnegative entries. The empty-row check uses the stored fraction bits,
so a subnormal-only row is invalid. Positive fractions cannot leave the full raster. Values
retain the units of the supplied injections.

The pager checks device limits and compiles one reusable padded page graph before reading
the source. After a preparation read to capture seam routing, each sweep passes the previous
sweep's finalized donor values and original fractions to the resident pull solver. A sweep
stops the run when no new cross-tile donor resolves, no valid cell remains unresolved, or
the budget runs out. Early stops replay the final sweep to publish pages. The budgeted last
sweep can write directly. Each tile therefore has one preparation read, at most
`maximumIterations` solve reads, and at most one publication replay. The host retains one
page and 41 scratch bytes per tile perimeter position. GPU memory is bounded by one padded
page and the resident solver's command and storage limits.

`tileSize` is 1 to 32 cells per side and defaults to 32. `maximumIterations` is 1 to 1,024
seam sweeps and defaults to 128. The grid is limited to 4,294,967,295 cells and the sum of
the tile perimeter counts to 1,048,576 positions.

Each sink call receives `{values, status}` with one accumulated value and one status per owned
cell. Status 0 marks invalid local input, 1 marks resolved transport, and 2 marks unresolved
dependencies. Codes 0 and 2 carry NaN values. A positive or malformed facing fraction from
an invalid donor can leave a valid receiver unresolved.

The return value reports `invalidCount` for code 0 and `unresolvedCount` for code 2.
`converged` means no cell has code 2. `complete` requires every cell to resolve and every
write to be acknowledged. `iterationCount` excludes publication replay.
`iterationLimitReached` means the final budgeted sweep found new seam donors and still left
unresolved cells. A stalled cycle can leave both `converged` and `iterationLimitReached` at
zero.

`injectedMass` sums local injection for codes 1 and 2. `outletMass` sums resolved zero-row
outlets. `boundaryFlux` sums positive cross-page edges from resolved donors to resolved
receivers. `pendingBoundaryFlux` covers the corresponding edges into invalid or unresolved
receivers. The two flux totals use float64 products of the original float32 fractions and
finalized float32 donor values. Runoff contributes at every seam it crosses, so flux totals
can exceed injection. Float32 arithmetic, subnormal handling and the accepted fraction
tolerance can affect mass balance. `computeTerrainBranchingFlowOnCPU` with
`mode: 'transport'` is the monolithic reference.

Grid, device, size, budget and callbacks are captured at construction. The device stays
caller-owned. Each pager accepts one active run. Source errors, sink errors and missing GPU
publication evidence reject the run. Earlier writes may already have reached the sink.
For atomic publication, stage the pages and commit them after `complete` is one.

{/* lens:TerrainPagedBranchingFlow */}

## Hydrology path classes

`GPUTerrainFlowDistance` and `GPUTerrainStreamNetwork` (in `gpu-terrain/hydrology`) resolve every cell's downstream path by pointer jumping. They schedule up to `max(1, ceil(log2(min(maximumSteps, cellCount))))` rounds, each doubling the jump and alternating between two state buffers. The GPU gate stops the loop once a round changes nothing. Both expose `estimatedCommandNodeCount` and validate it against the command node budget. Lengths and distances use tree-ordered float32 sums in affine units by default or ground meters under `cellSizeMode`. Terminal cells, validity, reach cells and counts are exact. Both take `directionEncoding` for other D8 numbering conventions. A nonzero `streams` word denotes a stream cell except for the unresolved sentinels. The direction and stream sentinels supply the no-data information.

`GPUTerrainStreamNetwork` accumulates each reach's length up to its next junction or terminal cell. The reach ending at a junction includes the edge into that junction. A reach starting at the junction begins with its outgoing edge. Each pointer-state buffer uses 24 bytes per grid cell, checked against the device's single-binding and allocation limits. `GPUCompaction` orders the reaches by source cell, an inclusive `GPUScan` converts vertex counts to offsets, and `GPUReduction` counts unresolved cells. When `sourceCells` or `positions` are too small, the reaches that fit in order are kept (a prefix) and `status.overflow` is set. Use one-row `uint32` views for `reachCount`, `vertexCount`, `unresolvedCount` and `status.overflow`. The only writable field in `output.status` is `overflow`.

`positions` are cell centers in world coordinates minus the compile-time `localOrigin` of `GPUTerrainStreamNetwork` (default `[0, 0]`, so absolute). The float32 spacing is 0.5 m at a UTM northing of 4.5e6, so a vertex is up to 0.25 cell off for 1 m cells. The spacing is 7.6e-6 degree at longitude 122, about a third of a cell for 1e-5 degree cells. Pass the grid origin `[grid.affine[2], grid.affine[5]]` as `localOrigin` and add it back in float64 (or use it as the layer's coordinate origin) to get exact cell centers. The contributor's `localOrigin` field holds the value used.

Terrain flow-distance graph operations capture grid geometry, path settings and input and output names when constructed. Unknown `output` keys produce a construction error. The direct `GPUTerrainFlowDistance` and `GPUTerrainStreamNetwork` contributors capture grid geometry, path settings and bindings at construction. The stream network also captures `localOrigin`. Their command estimates and lowering share the construction-time pointer-jumping round count. Bound GPU views retain their identities and their contents remain per-frame inputs.

## GPUForcingSchedule

Import `GPUForcingSchedule` from `@luma-contributors/analysis/gpu-terrain` and add it before its
consumer in a `GPUCommandGraph`. The caller supplies the time to sample, in seconds since a
signed Int64 bigint epoch, using an irregular `float32-relative` temporal context with unit
`'second'`. Pack the one-row `parameters` view with
`getGPUForcingScheduleParameterValues({elapsedTime})` or write the same float32 layout in an
earlier graph stage.

Choose the grid, temporal context, layout, unit, interpolation and view bindings when
constructing the sampler. Update the contents of the bound inputs between submissions.

Supply strictly increasing packed float32 `timestamps`. Use one packed float32 `values` row
per knot for `layout: 'scalar'`, or one complete affine grid plane per knot for
`layout: 'gridded'`, in timestamp order. An optional packed uint32 `validity` view follows
the value layout. A value is usable when it is finite and its validity word, if supplied,
is nonzero. All planes share one invertible grid affine and CRS. The sampler preserves the
grid and the declared `unit` on the contributor.

Both policies select the stored value at an exact knot, including the final knot. Between
knots, `'hold'` uses the earlier value and `'linear'` requires both endpoints. Timestamps
and the query must be zero or positive, finite normal float32 values. Linear intervals
must have normal positive float32 widths throughout the axis. Interior linear samples
also require both endpoint distances and both normalized weights to be at least
`2 ** -126` in float32. Coverage is the inclusive knot span. An out-of-range query,
malformed time axis or unsupported linear query invalidates the entire field.

Supply caller-owned float32 `output.values` and uint32 `output.validity`, one word per
grid cell. An invalid cell writes NaN and a zero validity word. The one-row float32
`output.elapsedTime` preserves the encoded query even when no sample is usable, and
writes NaN for an invalid time encoding. One-row uint32 `output.status.invalidCount`
counts invalid cells and `output.status.complete` is one when every cell is usable.
`sampler.band` borrows the sampled values and validity, and `sampler.raster` retains
the grid metadata. Output slices must be logically disjoint. The aligned storage
ranges of values and validity must also be disjoint, as must those of `complete`
and `invalidCount`.

The limits are 65,536 knots, 33,554,432 packed input values and 33,554,432 output cells.
For gridded data, the input value count is the grid cell count multiplied by the knot
count. Device storage-binding and dispatch limits also apply.

Pass a nonnegative rate in `m/s` as `rainfall` to `GPUTerrainSurfaceRunoff` or
`GPURasterInfiltration`. For left-endpoint forcing, sample at the accepted start
time and use the sampled rate over one solver step. Advance the caller's clock by
the accepted elapsed duration from the solver. After a refusal, reuse the same start
time for the retry. Resubmitting the sampler replaces its outputs for the supplied
time. Resubmitting an accepted stateful solver step advances the solver again.
Surface runoff uses its configured scalar rate wherever the sampled band is invalid
or negative. If full coverage is required before mutation, gate the solver separately
on the sampler's `complete` status. The caller coordinates sampling and acceptance.

The sample is an instantaneous rate. For exact temporal integration of hold forcing,
split the step at each knot and use the left-endpoint rate on each interval. For linear
forcing, split at each knot and use the average of the two valid endpoint rates on
each interval. Multiply each rate by the accepted interval duration to obtain applied
rainfall depth. A linear ramp from 0 to 2 m/s over one second therefore supplies 1 m.
The closed-column runoff fixture uses left-endpoint forcing.

A sampled depth in meters can also supply `GPURasterTracerTransport.depth` with its
validity view. Match that depth to the carrier interval and its face discharges.
Tracer mass, sources and boundary conditions are supplied separately.

{/* lens:GPUForcingSchedule */}

{/* parameters: GPUForcingSchedule generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUForcingSchedule` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUForcingSchedule`.

- Packer: `getGPUForcingScheduleParameterValues({
  elapsedTime
})`, writes `GPU_FORCING_SCHEDULE_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUForcingScheduleParameterValues({
  elapsedTime
})`:

| Field | Type | Description |
|---|---|---|
| `elapsedTime` | `number` | Seconds since the declared simulation origin, normally the start of the tentative step. |

{/* /parameters */}

## `addTerrainStaticInundationRecipe`

Import `addTerrainStaticInundationRecipe` and `getGPUTerrainStaticInundationParameterValues`
from `@luma-contributors/analysis/gpu-terrain`. Pass a WebGPU command graph, one DEM tile and
distinct caller-owned output buffers. The recipe keeps the raster's row order and affine.
Stage, elevation values, masks and routing data can change between submissions. The grid,
elevation metadata, mode, connectivity, iteration budget, routing encoding and bindings are
fixed for the graph.

With `mode: 'connected-stage'`, supply a stage in the DEM's calibrated vertical units and
datum and an aligned `sourceMask`. A cell is wet when its elevation is strictly below stage
and it shares a below-stage component with an observed, unblocked source. Supply boundary
seeds to represent water entering from outside the tile. Nodata, invalid elevations and
nonzero `barrierMask` cells block paths. Four neighbors are the default. Eight neighbors
admit a diagonal even between two blocked orthogonal cells. The labeler accepts 1 to 64
gated rounds, with a default of `ceil(log2(cellCount)) + 2`. If the budget is exhausted,
eligible sources remain wet and known dry cells remain classified. Other eligible cells
have unknown connectivity.

With `mode: 'hand'`, supply a nonnegative stage in calibrated vertical units above the first
downstream stream, a `streams` view and exactly one routing input. `flowDirections` supplies
D8 codes, with ESRI numbering by default. `flowFractions` supplies eight fractions per cell,
east first and clockwise. Fractional HAND uses the branch-weighted drainage elevation and a
positive branch without a finite drainage reference makes the result unknown. Missing DEM
cells stop either route. The D8 invalid-cell code `0xffffffff` takes precedence over the
stream flag. An observed stream with unresolved outgoing code `0xfffffffe` can still provide
the drainage reference. Cell depth is positive where stage exceeds HAND. Routing budgets
range from 1 to 1,024 rounds, with defaults of 32 for D8 and 128 for fractional HAND.
An explicit D8 budget uses a separate pointer snapshot per round. HAND barriers exclude
cells from the screen. Supply barrier-conditioned directions or fractions when barriers
change which stream a cell drains to. The recipe exposes its graph-owned HAND view at
`intermediates.heightAboveDrainage`.

Use separate packed views for `output.wetExtent` and `output.validity` (uint32) and
`output.depth` (float32), with one row per cell. Known dry cells carry zero extent, zero
depth and validity one. An unknown cell has zero extent, NaN depth and validity zero.
A known wet cell whose depth overflows float32 retains extent one and can connect its
component. Its depth is NaN and validity is zero. A stage that packs to NaN or infinity,
or a negative HAND stage written directly to the buffer, clears validity.

Supply four one-row uint32 status views. `converged`, `iterationCount` and
`iterationLimitReached` describe the component labeler or the drainage trace.
`complete` is zero for invalid stage, an exhausted iteration budget, integer calibration
failure or depth overflow. Nodata and known missing drainage are documented exclusions
from a complete result. Integer samples are checked for native nodata before rebasing.
An observed sample must be within ±2²⁴ raw units of the representable integer origin closest
to the calibration zero. Centered calibration uses float32 coefficients. Device storage,
dispatch and graph command limits also apply.

For time-varying flow, see [surface runoff](#gputerrainsurfacerunoff) and
[inundation records](#gpurasterinundationrecord) for arrival, duration and speed.

{/* lens:addTerrainStaticInundationRecipe */}

### `addTerrainStaticInundationRecipe` parameters

- Packer: `getGPUTerrainStaticInundationParameterValues(settings, id?)`, writes
  `GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH` (1) `float32` value to use in `parameters`.
  Write the packed word to a `GPUParameterBuffer` and import its view into the graph.

| Field | Type | Description |
|---|---|---|
| `mode` | `GPUTerrainStaticInundationMode` | Use the same mode as the recipe. |
| `stage` | `number` | Finite absolute stage for connected-stage or finite nonnegative stage for HAND. The value must remain finite when packed to float32. |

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

## Runoff scenario workspace

Both adapters use a `GPUTerrainRunoffScenarioLevel` for each resolution. Supply an orthogonal
pixel-area DEM with at most 65,536 cells and a fixed float32 time step in seconds. Declared CRS
metadata must establish metre units on both Cartesian axes, with one metre per coordinate unit.
A grid without CRS metadata is treated as a caller-declared local metre grid. Supply one to four
observations with strictly increasing absolute step counts from 1 to 256. Device storage and
dispatch limits can reduce the usable grid size. The sum of all declared work must fit the
shared 32,768 command node budget.

Pack each `parameterTemplate` with `getGPUTerrainSurfaceRunoffParameterValues` for its grid and
provide a separate writable `parameters` view. The adapter sets the fixed step and scalar rain
and uses the native grid geometry, friction, infiltration and CFL controls. Pack the common
rainfall into two float32 words with `getGPUTerrainRunoffForcingParameterValues`. Each path uses a
single spatially and temporally constant rate in m/s, equal to `rainfallRate + rainfallRateRange × U`
for the path's counter-based uniform draw `U`. A zero range gives deterministic rainfall. The
caller supplies the DEM resampling, appropriate active footprints, masks and boundary.

Each observation restarts from dry at time zero. Supply separate caller-owned buffers for
depth, depth remainder, face discharge, maximum depth, velocity, validity and the native time,
status and mass balance views at each observation. The adapter resets the four state fields and
writes the solver result directly into those views. If a late step fails the CFL check, the
last accepted state and cumulative ledger stay in place. The native local-inertial solver
targets shallow, subcritical flow and omits advective momentum.

## `createGPUTerrainRunoffCMAESModel`

Import from `@luma-contributors/analysis/gpu-terrain`. Pass
`createGPUTerrainRunoffCMAESModel(bindScenario, forcingSeed, id)` as `addModelNodes` to
`GPUEnsembleCMAES` or `GPUEnsembleCMAESBatch`. The binder supplies the scenario level, packed forcing,
and one observed stored volume in m³ per observation on the graph it receives. The optional uint32
`forcingSeed` defaults to zero. The optional `id` names the model's nodes and scratch. Score buffer
IDs and slice byte offsets distinguish disjoint score slices, including batches that use the
default model namespace. Give batches on a shared graph distinct batch IDs and independent workspaces.

Each candidate's one parameter multiplies the same rainfall draw. Every candidate and generation
uses the same forcing key. Keep workspace inputs, forcing and observations fixed throughout
the search so incumbent and target scores use the same scenario. Scores are mean squared volume
errors in m⁶. A negative or nonfinite multiplier, an unusable observation or a failed forward run
publishes a nonfinite score. The workspace retains the native state and ledger of the final candidate
at each observation. Set `maximumModelCommandNodes` to cover one parameter pass per candidate plus
each observation's reset, forward solve and score update. The hosted optimizer uses one population
score readback per generation.

Computation lens coverage is pending (GN-DIFF-02).

## `GPUTerrainRunoffMultilevelMonteCarlo`

Import from `@luma-contributors/analysis/gpu-terrain` and add the producer with `graph.add`.
Supply two levels on a common CRS and outer footprint, with the same boundary and an integer
refinement factor of at least two in both axes. Affine origins must match exactly. Scaled affine
coefficients may differ by twice binary64 epsilon times their larger magnitude. At both levels
each observation's absolute step count times the float32 time step must give exactly the same
physical time. The adapter checks band ownership and device limits for both levels before
declaring runoff paths.

The scalar response is the native stored volume in m³ at the last observation. Both levels of a
pair share the Philox key `(seed, scenarioOffset + 2 × term + phase, path, 0, 0)`. The multilevel
route estimates the coarse mean plus the mean fine-minus-coarse correction. The two-fidelity
control variate needs the caller-supplied exact coarse mean. Set `pilotSampleCount` and
`maximumSampleCount` independently from 2 to 8 paths per term.

Supply a float32 `output.responses` table of `8 × stride` rows, where
`stride = max(pilotSampleCount, maximumSampleCount)`. A response is written at
`((scenario & 3) × 2 + level) × stride + path`, with coarse level 0, fine level 1,
pilot phase 0 and production phase 1. Unused rows are unspecified. Failed paths give nonfinite
responses and pass through the estimator's validity and invalid-count logic. Each level retains
the native state and ledger for its last path at every observation.

The estimator uses a prefix of the eager production responses and reports its consumed cost
in `estimatedCost`. The one-row float32 `eagerForwardCost` counts all attempted forward
evaluations, including failures and unused paths. With `N = pilotSampleCount + maximumSampleCount`,
the eager cost is `N × (2 × coarseCost + fineCost)` for multilevel or
`N × (coarseCost + fineCost)` for control variates. Both use caller-supplied costs per full level
evaluation, excluding submission overhead. Unusable cost words produce NaN in the eager cost.
Estimated MSE describes sampling error about the finest supplied model. Pilot noise, path caps
and float32 moments limit the usable precision and response range.

Use separate buffers for the response table, eager cost and runoff workspaces. Estimator
publications may share a buffer when the estimator accepts the disjoint aligned ranges.

Computation lens coverage is pending (GN-MF-01).

{/* lens:GPUTerrainRunoffMultilevelMonteCarlo */}

{/* parameters: GPUTerrainRunoffMultilevelMonteCarlo generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainRunoffMultilevelMonteCarlo` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainRunoffMultilevelMonteCarlo`.

- Packer: `getGPUMultilevelMonteCarloParameterValues(options)`, writes the `uint32` parameter view.
  - Import `getGPUMultilevelMonteCarloParameterValues` from `@luma-contributors/analysis/analysis-core`.
  - Input port: `parameters`.
- Packer: `getGPUTerrainRunoffForcingParameterValues(options)`, writes the `float32` parameter view.
  - Input port: `forcing`.

Parameter-buffer settings packed by `getGPUMultilevelMonteCarloParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` | `number` | - |
| `scenarioOffset` (optional) | `number` | First scenario address in the shared counter stream. Defaults to zero. |
| `targetMSE` | `number` | Requested sampling MSE relative to the expectation of the finest supplied model. |
| `costs` | `readonly number[]` | Positive costs of one forward evaluation, ordered from coarsest to finest. |
| `coarseMean` (optional) | `number` | Exact expectation of the coarse model. Required for the control-variate method. |

Parameter-buffer settings packed by `getGPUTerrainRunoffForcingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rainfallRate` | `number` | Lower endpoint of the spatially uniform rainfall draw, in m/s. |
| `rainfallRateRange` (optional) | `number` | Width of the uniform rainfall draw, in m/s. Zero makes rainfall deterministic. |

{/* /parameters */}

## `GPUTerrainRunoffEnsemble`

Import from `@luma-contributors/analysis/gpu-terrain` and add the producer with
`graph.add(new GPUTerrainRunoffEnsemble(props))`. All worlds share a read-only buffer DEM, an
orthogonal raster grid, a cell size mode, boundary and step budget. Choose `solver: 'surface'`
(the default) for local-inertial runoff or `solver: 'shallow-water'` for the native
MUSCL–Hancock/HLLC solver. See the native [surface](#gputerrainsurfacerunoff) and
[shallow-water](#gputerrainshallowwaterrunoff) sections for solver assumptions and state layouts.

Allocate distinct storage buffers for each world's `parameters`, persistent `state` and `output`
views. Bind the full native outputs, including cell validity, velocity, time, status and the mass
ledger. Use tight packed views at byte zero for the rebound elevation, optional elevation validity
and world ports. Each summary destination also requires a distinct, packed storage buffer.
Pack `worlds[].parameters` with `getGPUTerrainSurfaceRunoffParameterValues`. The adapter takes the
four geometry words from the declared grid and cell size mode, and reads each world's scalar
rainfall, roughness, infiltration and time controls from its native record without modifying it.

The native kernels resume from each world's accepted checkpoint and publish native status, time
and ledger words directly. Native terrain preparation runs on each world advance. The grid and
bindings are fixed when compiling. Update the contents of the terrain, forcing and threshold views
between encodings. Adaptive worlds can advance different amounts of simulated time. Use each
world's native time outputs and the requested step settings when comparing endpoints. Destroy
compiled graphs before calling the contributor's `destroy()`. Call `destroy()` after a failed
compilation to retry pending resource disposals.

The resident fold uses a one-row float32 `depthThreshold` in meters and two uint32 scratch words
per cell. A world votes at a cell only if its native `complete` word is 1 and the cell is valid
with finite, nonnegative depth. Dry valid cells count. The numerator counts strict exceedances
using the sign of the compensated depth-minus-threshold difference, including corrections that
would round to equality if added to the depth in float32.

| Output | Meaning |
|---|---|
| `validCount` | Per-cell uint32 denominator. Preserved even if the threshold is unusable. |
| `exceedanceProbability` | Per-cell float32 numerator divided by `validCount`. NaN for a zero denominator or a nonfinite or negative threshold. |
| `validity` | Per-cell uint32 flag set when the denominator is nonzero and the threshold is usable. |
| `status.complete` | One-row uint32 flag for a usable threshold and completion of every requested world. |
| `status.invalidCount` | One-row uint32 count of worlds with incomplete native status. |

Use 1–128 worlds, subject to the 32,768 expanded command budget and device storage binding and
dispatch limits. Native bounds include at most 16,777,216 cells and 0–256 requested steps per
encoding. For shallow water, `maximumIterations` allows 0–264 trials and `maximumRetries` allows
0–8 adaptive retries. Fixed stepping permits zero retries. The adapter accepts scalar forcing.
The reported fraction describes the supplied, accepted worlds at each cell.

Computation lens coverage is pending (GN-TWIN-01).

{/* lens:GPUTerrainRunoffEnsemble */}

{/* parameters: GPUTerrainRunoffEnsemble generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainRunoffEnsemble` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainRunoffEnsemble`.

- Packer: `getGPUTerrainRunoffEnsembleParameterValues(depthThreshold)`, writes the `float32` parameter view.
  - `depthThreshold` (`number`)
- Packer: `getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH` (10) `float32` values.
  - Input port: `worlds`.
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

## GPUTerrainShallowWaterRunoff

Import `GPUTerrainShallowWaterRunoff` from `@luma-contributors/analysis/gpu-terrain` and add it with
`graph.add(new GPUTerrainShallowWaterRunoff(props))`. Tier B advances the depth-averaged
shallow-water equations with a bounded MUSCL–Hancock predictor, hydrostatic reconstruction and an
HLLC flux with a tangential contact. Rainfall, infiltration and Manning drag are applied after
transport. Infiltration removes at most the locally available water.

Supply an orthogonal raster grid, aligned elevation and the shared runoff parameter buffer.
Optional aligned `rainfall`, `roughness` and `infiltration` bands use the same validity and scalar
fallback rules as [Tier A runoff](#gputerrainsurfacerunoff). Grid geometry, bands and graph view
bindings are fixed at construction. The contents of the parameter buffer and bands can change on
replay.

Initialize and retain the four persistent Tier A state views and the new packed `float32x2`
`state.momentum` view. Momentum stores depth times velocity in m²/s, along increasing columns and
rows. Initialize still water with zero momentum and zero face discharge. Preserve the depth
remainder and maximum depth across encodings. Supply distinct physical buffers for all writable
state and output views, disjoint from read-only inputs.

`state.faceDischarge` stores the last accepted volumetric flux in m³/s in the Tier A column-face
then row-face layout. Momentum is initialized from `state.momentum`. An accepted step overwrites
all face words. If no step is accepted, the incoming face words are retained and checked for
finiteness before the checkpoint is certified. A tracer handoff uses the last accepted discharge,
the matching pre-step depth and the accepted duration for one physical step. A multi-step
encoding exposes only the final accepted flux.

Closed walls are the default. Masked and nonfinite DEM cells are impermeable. An open outer face
solves against dry exterior at the local bed and allows only outward water flux. The solver uses
a piecewise constant float32 bed and omits a common DEM offset. Supply elevations relative to a
local datum when small relief matters. Geographic and Web Mercator modes use local ground measures
and omit curvature forces. A face conducts only when at least one hydrostatically cut depth
exceeds `dryDepth`. Positive cut depths on conducting faces retain their uncut wet-edge velocity.
A dry cell, active dry cardinal neighbor or inadmissible predictor triggers first-order states
on all four edges, including the transverse predictor.

Adaptive timing is the default. Each physical step starts from the lesser of the requested
duration and an accepted-state CFL estimate. The trial CFL check uses the maximum face signal
speeds on each axis weighted by face width over cell area. A trial also checks nonnegative finite
depth, usable momentum, finite elapsed time and a finite water ledger. A refused trial is discarded
before publication and can be retried at half the duration. Fixed timing uses the requested
duration and stops at the first refusal.

`stepCount` requests 0 to 256 accepted physical steps. `maximumIterations` caps total trials at
264 and defaults to `stepCount + maximumRetries` when the requested count is positive. A zero-step
encoding publishes diagnostics and preserves the persistent state. `maximumRetries` permits up to
eight halvings per physical step in adaptive mode and defaults to eight. Fixed mode allows zero
retries.

The cell outputs are packed `float32` velocity magnitude in m/s and `uint32` validity. Status
views are one-row outputs. Each encoding starts a new time and volume ledger and accumulates
only accepted steps.

| Status | Meaning |
| --- | --- |
| `complete`, `converged` | All requested steps were accepted and the checkpoint is usable. |
| `approximation` | Numerical shallow-water solution. |
| `iterationCount`, `rejectionCount` | Accepted steps and refused trials. Their sum counts attempts. |
| `iterationLimitReached`, `retryLimitReached` | Attempt budget reached with a usable state, or adaptive retries exhausted for the final attempted physical step, respectively. |
| `minimumDurationReached` | Adaptive time selection or an otherwise permitted retry needs a duration below the smallest positive normal float32. The accepted checkpoint is preserved. |
| `cflExceeded`, `validity` | Terminal CFL refusal and independent accepted-checkpoint validity, respectively. |
| `simulatedTime`, `lastTimeStep` | Accepted elapsed time and final accepted duration in seconds, both zero if no step was accepted. |
| `massBalance` | Initial storage, rain, infiltration loss, outflow, final storage and residual in m³. The residual sums cell imbalances before rounding independent domain totals. |

The nominal cell limit is 16,777,216. Device storage and dispatch limits can lower it. Predictor
scratch uses 64 bytes per cell, trial face scratch uses 20 bytes per face and retained-face
validation uses 4 bytes per face before reduction scratch.

References include [hydrostatic reconstruction](https://doi.org/10.1137/S1064827503431090),
[shallow-water HLLC fluxes and balancing](https://gmd.copernicus.org/articles/15/6085/2022/#appendix-a)
and [analytical shallow-water cases](https://arxiv.org/abs/1110.0288).

{/* lens:GPUTerrainShallowWaterRunoff */}

{/* parameters: GPUTerrainShallowWaterRunoff generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainShallowWaterRunoff` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainShallowWaterRunoff`.

- Packer: `getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH` (10) `float32` values.
  - Input port: `parameters`.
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

`boundary: 'periodic'` requires `cellSizeMode: 'uniform'`. Keep the same face view shapes.
Column zero and row zero supply the shared seam discharges. The far-edge copies do not
participate in the update. Advection and diffusion use neighboring cells across the seams,
and seam transfers contribute zero domain-exterior inflow and outflow. Use this mode with
the depth, validity and face discharges from
[`GPURasterTerrainWind`](../gpu-raster/terrain-wind.md#gpurasterterrainwind) on the same grid.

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


## GPUTerrainSedimentTransport

Import `GPUTerrainSedimentTransport` from `@luma-contributors/analysis/gpu-terrain` and
encode it with `graph.add(new GPUTerrainSedimentTransport(props))`. Supply an orthogonal
affine and an unscaled float32 bed band in meters. The initial suspended sediment is a
packed, nonnegative float32 thickness in meters of equivalent bed material. Uniform mode
supports rotated orthogonal affines, with both axes in meters. Geographic and Web Mercator
modes use WGS84 row-dependent ground distances and require axis alignment.

Each entry of `flowSteps` supplies the effective water depth in meters at the time of export
and one forcing field, either cell-centered `float32x2` velocity in m/s or signed staggered
`faceDischarge` in m³/s. Positive components follow increasing column and row of the affine.
The staggered buffer uses the `GPUTerrainSurfaceRunoff` face order and length. The optional
one-row `flowSteps[].timeStep` view overrides the packed default duration in seconds.

For a source-free direct runoff handoff, use one accepted, closed step with zero starting
`depthRemainder`. Set rain and infiltration to zero and omit their forcing bands. Preserve the
starting depth in a separate view because runoff updates its state in place. Pass the preserved
depth, the matching `state.faceDischarge` and `status.lastTimeStep` to sediment transport. The
caller can schedule a later runoff solve using the resulting bed.

For a handoff with rain or infiltration, use `faceDischarge` and the options below.

For cell area `A`, start depth `h`, suspended thickness `s`, timestep `Δt` and signed face
discharge `Q`, each face transfers the signed material volume `Δt Q (s/h)_donor`. The two
cells apply opposite signs and divide by their own areas to get advected thickness `s_adv`.
With cell velocities, the face-normal speed is the mean of the two normal components. Donor
depth and ground face width turn this speed into volumetric discharge. Every donor must
satisfy `Δt Σ|Q_out| ≤ Ah`. This is first-order finite-volume upwinding.
[LeVeque (2002), chapters 4 and 9](https://doi.org/10.1017/CBO9780511791253)

With the ground slope magnitude `g = |∇b|`, the equilibrium thickness is
`C = Kc |q| g / sqrt(1 + g²)`. Here `Kc` is `sedimentCapacity` and `q = h u` is unit water
discharge for velocity input. With staggered input, average the two opposing usable signed face
discharges per unit width along each axis. Closed faces contribute zero. The local exchange is
`E = (C - s_adv) min(1, k Δt)`, using the erosion rate for positive exchange and the deposition
rate otherwise. Clamp it to `[-min(s_adv, maximumBedChange), maximumBedChange]`. The bed becomes
`b - E`. Suspended sediment receives the change represented by the stored float32 bed, with
rounding accounted for when enforcing the cap and available-sediment limits. Small bed changes
can stall at large datums. The depth-weighted capacity and paired exchange adapt equations
10–12 of the published slope-speed model.
[Mei, Decaudin and Hu (2007)](https://nlpr.ia.ac.cn/2007papers/gjhy/116.pdf)

Supply separate caller-owned physical buffers for `output.elevation`, `output.sediment`,
`output.validity` and all one-row status destinations. Bed and sediment outputs have one
float32 row per cell in input affine order. Masked or missing bed cells act as closed walls
and publish NaN with zero validity. Missing depth closes its faces and suspends bed exchange
for that step. Dry cells have zero capacity and can receive sediment. Even a donor too shallow
to export sediment spends its water budget when prescribed discharge goes outward. Finite
no-data sentinels and band validity are supported on unscaled float32 bands.

| Status view | Meaning |
| --- | --- |
| `approximation` | One for this first-order, empirical model. |
| `stepCount` | Number of accepted physical steps. |
| `validity` | One when the initial state, attempted steps and material ledger are usable. |
| `complete` | One when all requested steps were accepted with a usable ledger within tolerance. |
| `cflExceeded` | One when a step exceeded a donor's available water column. |
| `massBalanceExceeded` | One when the usable material residual exceeds `massTolerance`. |
| `massBalance` | Initial and stored material, boundary outflow (zero), and the closure residual in m³. When any step supplies `waterSources`, also reports rain input, infiltration loss and net bed exchange. |

The float32 ledger outputs are derived from an integer ledger that forms the residual before
output rounding. A mass-balance excess still publishes the accepted state. Invalid active
values, invalid parameters, an excessive Courant number and positive face transfers below
`2^-126 m³` stop at the last accepted state. The transfer floor avoids float32 subnormal
flush-to-zero. An empty `flowSteps` sequence publishes the initial state and a fresh ledger.
To continue in another batch, wrap the output elevation and validity as the next input bed
band, use the output sediment as the next input thickness, and swap destinations.

Each encoding supports up to 2,097,152 cells and 128 physical steps. Bed magnitude, water
depth and suspended thickness are bounded to 10⁸ m, velocity components to 10⁵ m/s, positive
or negative face discharge magnitude to 10¹⁶ m³/s, and usable ground spacing and internal face
widths to 10⁻⁶–10⁸ m. The package supplies a single-material model with illustrative coefficients
and no quantitative field calibration.

### Runoff handoff with rainfall or infiltration

Set `flowSteps[].waterSources` on a staggered `faceDischarge` step. Use the same grid, ground
spacing mode and active cells for runoff and sediment transport. Keep the start `depth` and, if
supplied, `waterSources.depthRemainder` in views separate from the in-place runoff state. Use
`state.faceDischarge` and `status.lastTimeStep` from that same closed runoff step as the sediment
step's `faceDischarge` and `timeStep`. Pass its `status.complete` and `status.iterationCount`
views in `waterSources.status`. Both words must equal one.

Supply at least one of `waterSources.rainfall` and `waterSources.infiltration` as packed,
row-major `float32` rates in m/s. Resolve band scales, masks and scalar fallbacks to the
effective runoff rates before supplying the views. An omitted rate or depth correction means
zero. With `rainfall`, `rainfallConcentration` optionally supplies equivalent bed volume per
unit volume of rainwater. Omit the concentration for clean rain.

Use the default `sourceOrder: 'before-advection'` with `GPUTerrainSurfaceRunoff` (Tier A).
The step mixes in rain, removes a well-mixed share with infiltrated water, then advects the
remaining suspension using the accepted discharge. Use `sourceOrder: 'after-advection'` with
`GPUTerrainShallowWaterRunoff` (Tier B). The step advects at the starting donor concentration,
gathers water and sediment transfers, then applies rain and infiltration to the transported
mixture. In both orders, infiltration removes at most the available water and local bed
exchange follows both transport and sources.

For sourced advection, a positive donor depth can export sediment below `dryDepth`, where bed
exchange capacity is zero. The sum of outgoing face fluxes must fit the donor water column.
Within the runoff roundoff allowance, a small excess shares donor material proportionally
among outgoing faces. Near full export, retained suspension follows the remaining donor water,
including the depth correction. Nonzero discharge across an outer or masked face refuses the
step. A refused runoff status or sediment trial leaves the last accepted state published.

If any step supplies `waterSources`, provide three additional, distinct one-row `float32`
destinations under `output.status.massBalance`. All volumes are in m³ of equivalent bed material.

| View | Meaning |
| --- | --- |
| `rainIn` | Nonnegative material added by rain over accepted steps. |
| `infiltrationLoss` | Nonnegative material removed with infiltrated water over accepted steps. For complete drawdown the ledger sums suspension at the start of the source phase and rain material separately. |
| `bedExchange` | Net bed volume moved to suspension across the encoding. Positive values indicate net erosion and negative values indicate net deposition. |

The residual is `storedMaterial - initialMaterial - rainIn + infiltrationLoss`, formed in the
integer ledger before rounding to `float32`. It measures closure of the stored float32 bed and
suspension. Net bed exchange moves material between those stores. Boundary `outflow` is zero.

The sourced route uses up to eight storage bindings per shader stage and a six-word scratch
record per cell. Supplied depth and mixed suspension thickness are limited to 10⁸ m. With
positive rain depth and rain concentration, computed rain material thickness below `2^-126 m`
refuses the step. Positive sediment face transfers below `2^-126 m³` also refuse it. An evaluated
material-bearing water fraction below `2^-126` refuses the step with `validity = 0`.

{/* lens:GPUTerrainSedimentTransport */}

{/* parameters: GPUTerrainSedimentTransport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainSedimentTransport` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainSedimentTransport`.

- Packer: `getGPUTerrainSedimentTransportParameterValues(settings, grid, cellSizeMode?)`, writes `GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH` (11) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `cellSizeMode` (`GPURasterCellSizeMode`)

Parameter-buffer settings packed by `getGPUTerrainSedimentTransportParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` (optional) | `number` | Default step duration in seconds. Defaults to 1. |
| `sedimentCapacity` (optional) | `number` | Equilibrium suspended thickness per unit discharge, in s/m. Defaults to 0.01. |
| `erosionRate` (optional) | `number` | First-order erosion relaxation rate in s⁻¹. Defaults to 1. |
| `depositionRate` (optional) | `number` | First-order deposition relaxation rate in s⁻¹. Defaults to 1. |
| `maximumBedChange` (optional) | `number` | Absolute bed elevation change cap in meters per cell per step. Defaults to 0.01. |
| `dryDepth` (optional) | `number` | Depth in meters must exceed this threshold for nonzero capacity or source-free export. Sourced advection uses any positive donor depth with accepted discharge. Defaults to 1e-5. |
| `massTolerance` (optional) | `number` | Absolute tolerance in cubic meters for the material residual. Defaults to 1e-4. |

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


## GPUVegetationStandModel

Import `GPUVegetationStandModel` from `@luma-contributors/analysis/gpu-terrain` and schedule it
with `graph.add(new GPUVegetationStandModel(props))`. The operation starts from bare ground on
each submission. Supply aligned `elevation` in meters, `insolation` in Wh/m², and `moisture` in
the calibrated units of the species niches. The `insolation` view from `GPUSolarIrradiance` and
the dimensionless `wetnessIndex` view from `GPUTerrainHydrologicIndices` can be wrapped in raster
bands. Retain any supplied validity views. The predictors can use buffers or sampled textures.

The `parameters` view holds `GPU_VEGETATION_STAND_PARAMETER_LENGTH` (three) uint32 words packed
from `{yearCount, seed, scenario}`. Pack
the `speciesParameters` view with 15 float32 words per species in the same order as
`output.species`. Each row starts with three `(minimum, optimum, maximum)` triples in elevation,
insolation and moisture order, followed by `recruitmentCover`, `annualGrowthRate`,
`annualMortalityRate`, `shadeSensitivity`, `maximumBiomass` and `crowdingMortalityRate`. Adjacent
niche bounds must increase by at least the float32 representation of `1e-6` after encoding, with
bound magnitudes limited to the float32 representation of `1e12`. Fractional controls are in
`[0, 1]`. Crowding mortality defaults to `0.25`, and biomass density at full cover is in
`[1e-6, 1e9]` in caller-chosen mass per unit area. Rewrite predictor samples and both parameter
buffers between submissions to replay the graph.

Suitability is the product of three triangular niche responses. In each annual round, an absent
species can propose establishment when its effective recruitment cover reaches `2^-20`. The
species with the highest Philox priority represents the cell. Cells with the highest priority
among their proposing cardinal neighbors recruit in parallel. Lower species index breaks
within-cell ties and lower affine row-major pixel index breaks between-cell ties. The stream
uses `(seed, scenario)` as its key and indexes draws by cell, zero-based year and species index.

Annual mortality and local crowding reduce the previous cover. Shade from average cover across
valid cardinal neighbors suppresses logistic growth and recruitment. When provisional cover
sums to more than one, all species fractions are scaled by the reciprocal of the sum. Cover below
`2^-20` is cleared before the next round. Each species' biomass density is its final cover
fraction multiplied by `maximumBiomass`. The four-neighbor stencil uses pixel adjacency, and
separate tiles have independent closed boundaries.

Provide distinct float32 `biomass` and `cover` views per species and one uint32
`output.validity` view, each with `grid.width * grid.height` elements in affine row order. The
borrowed `raster` exposes `biomass-0`, `cover-0`, `biomass-1`, `cover-1` and subsequent pairs
on the same affine. Masked or nonfinite predictors and negative insolation make a cell invalid.
Invalid cells write NaN in every species band. Valid cells outside all niches have zero cover.

Use separate physical buffers for the writable views. The grid supports up to 1,048,576 cells
and one to eight species. The graph requires seven storage buffer bindings per shader stage.
The construction-time `maximumIterations` cap is 0 to 128 and defaults to 32. The four distinct
uint32 words in `output.status` report table `validity`, completed `iterationCount`,
`converged` for horizon completion, and `iterationLimitReached` for budget exhaustion. When the
budget runs out, the operation publishes the partial stand. A valid zero-year run publishes
bare ground and reaches its horizon.
An invalid species row invalidates the table and all cells, with zero completed years and zero
stopping flags.

{/* lens:GPUVegetationStandModel */}

{/* parameters: GPUVegetationStandModel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVegetationStandModel` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUVegetationStandModel`.

- Packer: `getGPUVegetationStandModelParameterValues({
  yearCount,
  seed,
  scenario = 0
})`, writes the `uint32` parameter view.
- Packer: `getGPUVegetationStandSpeciesParameterValues(species)`, writes `GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH` (15) `float32` values.
  - Input port: `speciesParameters`.
  - `species` (`readonly GPUVegetationStandSpeciesSettings[]`)

Parameter-buffer settings packed by `getGPUVegetationStandModelParameterValues({
  yearCount,
  seed,
  scenario = 0
})`:

| Field | Type | Description |
|---|---|---|
| `yearCount` | `number` | Requested years, before the contributor's maximumIterations cap. |
| `seed` | `number` | Full uint32 Philox seed. |
| `scenario` (optional) | `number` | Full uint32 second key word, for distinct reproducible scenarios. Defaults to zero. |

{/* /parameters */}


## `GPUTerrainRockfallEnsemble`

Import `GPUTerrainRockfallEnsemble` from `@luma-contributors/analysis/gpu-terrain`. Upload the
packed row-major float32 DEM and optional uint32 validity mask before calling
`await GPUTerrainRockfallEnsemble.create(graph, props)`. The input buffers need `COPY_SRC` for
the one-time preparation readback. Use identity calibration, a planar metric raster affine and
elevation in metres. The native height-field collider uses the 00–11 diagonal between sample
centres and omits triangles that touch a masked, nonfinite or `noDataValue` sample.

Provide disjoint row-major cell lists in `releaseZones` with a positive `realizationCount` per
zone. Philox samples a release cell uniformly with replacement and applies independent horizontal
perturbations up to `settings.velocityJitter` in m/s. Each realization uses one sphere and one
static body. The worlds share a single native terrain atlas page. Set `settings.radius` in
metres and `settings.mass` in kilograms. The radius must fit within the incident triangles.
`settings.releaseHeight` adds vertical clearance to the lowest nonpenetrating launch centre.
`settings.timeStep` sets the fixed timestep in seconds and defaults to 1/60. Optional launch
settings include `initialVelocity` (local X, Y and up in m/s) and the uint32 `seed`. Both
default to zero. Default gravity is 9.81 m/s², restitution is 0.2, friction is 0.6 and linear
and angular damping is 0.2 per second. `sleepAfter` defaults to 0.5 seconds and zero disables
rest detection.

Add the prepared ensemble with `graph.add(ensemble)`, then compile, encode and submit the graph.
The caller owns separate packed output views for each field. The raster views are source-sized and
follow the input affine and row order.

| Output | Format | Meaning |
| --- | --- | --- |
| `reachProbability` | `float32` | Distinct visitors divided by all launched realizations, including unresolved ones. |
| `maximumKineticEnergy` | `float32` | Peak linearly interpolated endpoint energy in joules, including rotation. |
| `passageCounts` | `uint32` | Launches and cell entries, including re-entries. Dwelling adds no further entries. |
| `stoppingCounts` | `uint32` | Spheres that stopped in a valid cell after the configured supported quiet interval. |
| `validity` | `uint32` | One for each usable DEM sample. Missing samples carry NaN floats and zero counts. |
| `status` | One-row `uint32` views | `complete` and `converged` require valid terminal states for every sphere. `iterationCount` counts analytical step attempts. `iterationLimitReached` flags spheres still active at the simulation budget or exhaustion of the optional sweep budget. `unresolvedCount` includes active and terminal unresolved spheres. `invalidCount` counts detected numeric failures. `approximation` is one. |

In the default discrete mode, centre segments visit crossed cell interiors in order. An outer
collider exit ends the in-domain runout. Losing an interior surface leaves the trajectory
unresolved. A detected centre crossing below terrain, walk exhaustion or a detected float32
stall discards the suspect step and retains previously accepted coverage. Grazing contacts,
between-step energy peaks and motion below the stall threshold can escape detection. A slow
airborne sphere stays awake. The generic sphere model uses discrete contact and supports
independent realizations with a shared terrain. Use calibrated site inputs and appropriate
mechanics when interpreting the resulting scenario frequencies.

The grid needs at least two samples per axis and supports up to 1,000,000 cells. The 65,535-body
upstream layout allows up to 32,767 realizations. `maximumIterations` is at most 512, subject to
the shared command-node budget. Zero steps publish the releases. Each segment is limited to 256
half-grid intervals with at most one split per interval at the collider diagonal. The exact
visitation bitset needs `4 * width * height * ceil(realizationCount / 32)` bytes and is capped at
32 MiB. The device binding limits and `maximumResidentBytes` apply. The residency budget defaults
to 256 MiB.

Call `readSolverStatus()` after submission to inspect native acceptance, rollback, shared faults
and local quarantine. The contributor puts terminal worlds to sleep. The native scheduler may
select a terminal world for one last bookkeeping step while propagating sleep, and its graph still
encodes the fixed budget. Call `reset()` between submissions for a whole-run replay, or await
`resetInstance(index)` to restore one seeded start and preserve peer state. Use the whole
checkpoint to recover a shared fault. Each encoding rasterizes from the current state. A new DEM
or physical configuration requires a new ensemble. Destroy the compiled graph before destroying
the ensemble.

### Optional swept terrain contact

Set `sweptContact: {}` to observe first sphere contact along straight segments between distinct
published poses. Set `sweptContact.maximumIterations` to an integer from 1 through 256 to bound
the number of half-grid intervals checked per segment. The default is 256. Omit `sweptContact`
and `output.contact` for the discrete observer.

With the sweep enabled, supply both packed `output.contact` views in distinct caller-owned
storage buffers. Each view has exactly `ensemble.realizationCount` rows in launch order.
Every encoding writes those rows and leaves buffer capacity outside the views untouched.

| Field | Format | Meaning |
| --- | --- | --- |
| `positionAndTime` | `float32x4` | Terrain witness `[x, y, z, attemptedSlotSeconds]`. Coordinates are local metres, with XY relative to the first DEM sample centre and Z relative to the first usable sample height. |
| `kineticEnergy` | `float32` | Total kinetic energy in joules, including rotation, linearly interpolated between the sampled endpoint energies. |

The time is `(completed attempt slots + contact fraction) × timeStep`, measured from the
first sample of each encoding. Rolled-back attempts occupy a slot. Use `readSolverStatus()`
after submission for the native accepted and rejected step counts. Both views contain NaNs
for each realization without a reported hit.

The float32 sweep checks faces, edges and vertices of valid 00–11 terrain triangles, including
grazing contact. Each half-grid interval has at most two pieces, with up to a 5 × 5 neighbourhood
of quads checked per piece. Coverage includes the boundary point where a centre exits the grid
or enters a terrain gap. A moving segment that starts in contact can report a hit at its start.
The initial sample and repeated poses use the stationary observer. The sweep adds four bytes
plus 24 bytes per realization to scratch and one publication command.

At first contact, reach, passages and peak energy retain the observed centre path through the
contact. The realization contributes to `unresolvedCount`, and `stoppingCounts` still counts
supported rest only. When the sweep budget runs out, the observer retains prior coverage and
publishes the checked prefix of the current segment. It increments `unresolvedCount` and sets
`iterationLimitReached`. The published upstream solver still advances discrete fixed steps.
Solver-side impact response at the swept hit and later runout remain unresolved. `approximation`
remains one. Call `reset()` for a seeded replay from the releases.

{/* lens:GPUTerrainRockfallEnsemble */}

## `GPUTerrainSlopeStability`

Import `GPUTerrainSlopeStability` from `@luma-contributors/analysis/gpu-terrain` and add it
with `graph.add(new GPUTerrainSlopeStability(props))`. Wrap the packed float32 slope and optional
uint32 validity views from `GPUTerrainDerivatives` with `makeGPURasterBand` on the same grid.
Match the derivative's `slopeUnits` to `'degrees'` (the default) or `'percent'` rise. The grid
defines the shape and row order. Each cell is screened independently in one compute node with
caller-owned views and no scratch allocations.

A validity word of zero, a non-finite raw slope or a match to the raw float32 nodata sentinel
invalidates the cell. Calibration multiplies by `scale` and adds `offset`, rounding each step
to nearest-even binary32 before testing the slope domain. The calibrated slope must be strictly
between 0° and 90°, or positive percent rise through
`GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE` (`100 * 2 ** 62`) inclusive. The limit
keeps the squared cosine in the normal float32 range.

Pack the soil settings into a float32 `GPUParameterBuffer` using
`getGPUTerrainSlopeStabilityParameterValues(settings)`. The record describes uniform soil for
the grid. The slide plane and water table are parallel to the slope. `waterTableFraction` is the
fraction of vertical soil depth below the water table, from dry (0) to saturated (1). The
remaining layer uses the unsaturated unit weight. Depth and all unit weights must be positive,
the saturated weight must be at least the unsaturated weight and greater than the water weight,
cohesion must be nonnegative, and the friction angle must be in [0°, 90°). The packer checks
these ranges at float32 precision. Update the packed settings between encodings to replay the
same graph.

The dimensionless factor of safety divides effective Mohr–Coulomb shear resistance by driving
shear stress. One is limit equilibrium under the assumed shallow slip plane and steady
slope-parallel seepage without suction. Rainfall-driven hydrology and calibrated failure
probabilities remain open. [FHWA NHI-06-088, §6.3, equations 6-5 and 6-9 through 6-11](https://www.fhwa.dot.gov/engineering/geotech/pubs/nhi06088.pdf#page=357)

| Field | Format | Meaning |
|---|---|---|
| `output.factorOfSafety` | `float32` | Dimensionless ratio. Missing or flat slopes, out-of-domain slopes, invalid soil records, and unusable float32 force balances yield NaN. |
| `output.validity` | `uint32` | One for a usable ratio. Zero otherwise. |
| `output.status.complete` (optional) | One `uint32` word | Standalone execution only. One when the soil record is usable. Inspect per-cell validity for usable ratios. |

For [`GPUScenarioEnsemble`](../analysis-core/fitting-kernels.md#gpuscenarioensemble), set the
ensemble's `parameterCount` to `GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH` and
`maximumModelCommandNodes` to one. Bind slope and optional slope validity as read-only shared
ports and provide the ensemble validity outputs. In `addModelNodes(context)`, pass
`context.parameters` as `parameters` and `context` as `scenarioBatch`. Map
`context.output.values` and `context.output.validity` to `factorOfSafety` and `validity`, then
return the contributor's `getCommandNodes(context.graph)`. The batch `cellCount` must equal
`grid.width * grid.height`. Each live lane writes `lane * cellCount + cell`, leaving inactive
lanes and spare output capacity untouched. The ensemble fold can summarize the caller-declared
soil scenarios.

Grid cells, output rows and parameter words must fit uint32. The configured scenario capacity
must fit both the output rows and the seven words per lane. The actual aligned bindings and
dispatch must fit the device limits. Writable bindings must be disjoint, and their buffers
must be distinct from the input buffers.

{/* lens:GPUTerrainSlopeStability */}

{/* parameters: GPUTerrainSlopeStability generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTerrainSlopeStability` parameters

Import from `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainSlopeStability`.

- Packer: `getGPUTerrainSlopeStabilityParameterValues(settings)`, writes `GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH` (7) `float32` values.

Parameter-buffer settings packed by `getGPUTerrainSlopeStabilityParameterValues`:

| Field | Type | Description |
|---|---|---|
| `soilDepth` | `number` | Vertical depth from ground to the assumed slip plane in meters. Must be positive. |
| `unsaturatedUnitWeight` | `number` | Bulk unit weight above the water table in kN/m³. Must be positive. |
| `saturatedUnitWeight` | `number` | Bulk unit weight below the water table in kN/m³. Must be at least the unsaturated weight. |
| `waterUnitWeight` | `number` | Water unit weight in kN/m³. Must be positive and smaller than the saturated weight. |
| `cohesion` | `number` | Effective cohesion in kPa (kN/m²). Must be nonnegative. |
| `frictionAngleDegrees` | `number` | Effective friction angle in degrees in [0, 90). |
| `waterTableFraction` | `number` | Fraction of the vertical depth below the water table. Zero is dry and one is saturated. |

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
Give each instance in a shared graph a distinct `id`. Analysis-owned scratch such as
`<id>-state` and `<id>-internal-status` uses the first free numbered suffix when its preferred
ID is occupied. With kernel recording enabled, contributor `terrain-branching-flow` in graph
`gpu-terrain-terrain-branching-flow` requests `terrain-branching-flow-status` for its four-word
gate status. On a collision, it tries `terrain-branching-flow-internal-status` and then its
numbered suffixes starting at `-1`.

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

Fits a median vertical shift on stable cells by default. Optional horizontal, Nuth–Kääb and tilt
models report a fitted transform and can publish scalar status. See [inputs, outputs and
limits](#dem-comparison) and [DEM registration models](#dem-registration-models).

{/* lens:GPUTerrainDEMCoregistration */}

::lens{scenario=gpu-terrain.terrain-dem-coregistration rung=result}

::lens{scenario=gpu-terrain.terrain-dem-coregistration rung=graph}

::lens{scenario=gpu-terrain.terrain-dem-coregistration.horizontal rung=result}

::lens{scenario=gpu-terrain.terrain-dem-coregistration.horizontal rung=graph}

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

## `addPointCloudTreeCrownsRecipe`

Import `addPointCloudTreeCrownsRecipe` from `@luma-contributors/analysis/gpu-terrain`
and call it with a command graph, packed classified returns, a fixed point-cloud grid and
caller-owned packed outputs. Positions are local planar `float32x3` XYZ in metres. A declared
frame unit must have `metersPerUnit = 1`. Supply metre coordinates when unit metadata is absent.
Each source row has one `uint32` classification. Supply a one-word `uint32` `groundClass` view,
for example from `Uint32Array.of(2)`. Ground classification for surface construction and point
gather follows the same code on every submission.

The raw canopy is the highest finite Z in each cell minus its lowest finite ground-class Z.
Cells without ground or with a nonfinite float32 difference are outside the eligible domain.
The finite raw canopy must reach the inclusive height cutoff. The published luma.gl raster
convolution averages each eligible centre with its eligible orthogonal neighbours and preserves
invalid centres. `GPUTerrainSummits` then finds metric-disc maxima, resolving equal candidates
in the disc by smaller row-major index. A connected flat top can supply multiple seeds. At a
radius of 1.25 m on 1 m cells, the 3 × 2 canopy `[8, nodata, 8; 8, 8, 8]` supplies IDs 1 and 3.

`GPURasterWatershedSegmentation` floods the inverted smoothed canopy using four-connected FIFO
priority order. A seeded component can be filled to its full eligible extent. Nodata and
unseeded components are unassigned. Each label is the row-major summit cell index plus one.
An unassigned cell or point has label `0xffffffff` and validity zero. Original source points
retain their row order and receive a label when they are finite, non-ground, in an assigned
cell and their own float32 height above its DTM reaches the same cutoff. Point gather uses the
same half-open world faces as surface construction, including interior Y boundaries for
southward rows.

{/* lens:addPointCloudTreeCrownsRecipe */}

Computation lens coverage is pending (RO-PC-04).

### `addPointCloudTreeCrownsRecipe` parameters

Upload the three float32 values from `getGPUPointCloudTreeCrownsParameterValues(settings)` to
the `parameters` view (`GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH`).

| Field | Type | Description |
|---|---|---|
| `minimumHeight` (optional) | `number` | Positive, inclusive raw canopy and point-height cutoff in metres. Defaults to 2. |
| `radius` | `number` | Positive summit search radius in metres. |
| `minimumDrop` (optional) | `number` | Nonnegative minimum drop on the summit disc's boundary ring in metres. Defaults to 0. |

Input contents, including `groundClass` and `parameters`, can change on replay. Grid origin,
shape, spacing and row direction follow `GPUPointCloudSurfaces` and are fixed at declaration,
along with view shapes, the spatial context, table capacity and work budgets. Square cell sizes
range from 2⁻⁶⁰ through 2⁵⁴ metres. The FIFO route accepts up to 16,384 cells and its
`maximumSteps` pop budget ranges from 1 through the cell count, which is also the default.
`maximumRadiusPixels` ranges from 1 to 64 and defaults to 16. The core 128 MiB packed-position
binding envelope and device binding limits also apply.

### Outputs and completeness

- `output.crowns` and `output.points` hold one `uint32` label and validity word per grid cell
  and original point, respectively.
- `output.trees` holds marker IDs, packed summit X/Y and smoothed summit height, assigned cell
  and point counts, and the maximum raw canopy height among the assigned cells. Read the
  ascending prefix of length `trees.status.count`, and use `requiredCount` and `overflow` to
  detect truncation. Capacities range from zero through the cell count. Zero-capacity table
  columns can be empty views at the ends of graph-owned buffers. Crown and point labels,
  `requiredCount` and the overflow flag still publish.
- `output.status` reports `code`, `radiusClamped`, `converged`, `iterationLimitReached` and
  `complete`. Malformed runtime parameters give an empty result and `code = 1`. Flood budget
  exhaustion leaves only marker assignments and their partial summaries. `complete = 1`
  requires valid runtime settings, an unclamped radius, flood convergence and full table
  capacity.
- The recipe result includes caller-owned outputs, named status stages, raster grid metadata,
  and intermediate views for raw canopy, smoothed canopy, validity and summit markers.

### Synthetic lidR comparison

The separate comparison uses an original synthetic 14 × 5 plot and its cross-smoothed 1 m
canopy grid for both methods. It uses lidR `locate_trees(lmf(ws = 2.5, hmin = 2, shape = "circular"))`
and `dalponte2016(th_tree = 2, th_seed = 0.60, th_cr = 0.55, max_cr = 10)`. The watershed
reference seeds are (23.5, 33.5) and (30.5, 33.5). Dalponte applies height tests relative to
the seed and evolving region mean, plus seed-relative constraints. The 3 m skirts fail its
seed-relative height tests and remain in the watershed masks. Expected pixel IoUs are 4/6
and 3/5 for the taller and shorter crowns. The comparison allows a one-cell displacement on
the tall plateau and requires coincidence at the single peak.

To measure the comparison, capture the headless `tree-crowns.spec.ts` console transcript with
`VITE_COMPARE_TREE_CROWNS_LIDR=1`. Run
`Rscript modules/analysis/test/gpu-pointcloud/tree-crowns/compare-lidr.R <transcript>`.
The script reads labels and summit coordinates from the `CROWNCHAIN_LIDR_V1` record, checks
the independent masks and the projected metre grid, and reports displacement and IoU.
