var e={slug:`api/gpu-terrain/terrain-processing`,title:`Terrain processing`,html:`<h1 id="terrain-processing">Terrain processing</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>.</p>
<p>These contributors emit WebGPU command-graph nodes. All numeric inputs and outputs remain on the GPU; there is no host convergence read or CPU algorithm fallback. Callers own outputs. Every invocation rewrites output statuses. Inputs must be packed graph views, and outputs must not alias inputs or one another. The native GPU tests are in <code>modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts</code>.</p>
<h2 id="breaching-and-explicit-burning">Breaching and explicit burning</h2>
<p><code>GPUTerrainBreach</code> consumes explicit pit cell IDs and a canonical float32 elevation surface. The cut is vertical, so every output is in elevation units and no horizontal unit or <code>cellSizeMode</code> applies. It minimizes <strong>summed excavation depth</strong> on a D8 graph layered by path step. A candidate at step <code>s</code> is lowered to at most <code>pitElevation - s * elevationDecrement</code>; paths may use at most <code>maximumSteps</code> and each proposed cut at most <code>maximumCutDepth</code>. Endpoints must already lie at or below that descending level. Equal costs select the earliest step, then cell order, then predecessor ID. This is a named bounded objective, not a claim of Whitebox bitwise equivalence or global minimum earthwork volume.</p>
<p>The decrement must survive float32 subtraction at each pit. Nodata is a barrier: NaN, or any cell whose optional <code>validity</code> word (uint32, nonzero valid) is zero, which is treated as NaN and leaves NaN in the output elevation. A pit with invalid elevation or an unrepresentable first decrement is invalid. Failure to find a bounded path remains unresolved. Each pit search uses the original surface; overlapping proposals merge by minimum elevation. A post-edit pass checks every proposed path for strict descent and marks conflicts unresolved. Edits remain visible even for an unresolved overlapping path; callers may use the returned path/provenance to choose a different batch. The operator does not implicitly fill sinks.</p>
<p><code>burnDepth</code>, when supplied, explicitly burns after breaching. Negative/nonfinite burn depths produce NaN and modification-mask bit 4. Mask bits 1 and 2 record breach and burn respectively. Burn depth is separate from the breach depth constraint. The returned cut depth includes both operations.</p>
<p>A path of at most <code>S = maximumSteps</code> D8 steps cannot leave its Chebyshev radius-S window. Search scratch is therefore <code>8 * pitCount * (S + 1) * min(width, 2*S + 1) * min(height, 2*S + 1)</code> bytes, independent of the rest of a large DEM. It lives in one storage binding, so <code>getCommandNodes</code> rejects a request above the device's <code>maxStorageBufferBindingSize</code> (128 MiB by default, about 15 pits at <code>maximumSteps</code> 64) with <code>&#x3C;id> search scratch needs N bytes in one binding (limit M); reduce pitCells.length or maximumSteps</code>. The constructor rejects a request whose scratch word count would overflow a 32-bit index. Deterministic ordered-float integer atomic minima combine path proposals in a separate pass; applying edits scans the DEM once, rather than scanning every pit path for every cell. An additional four bytes per domain cell holds proposed edits. Searches dispatch one lane per pit/window cell for each step; each lane examines only eight predecessors. GPU gates disable remaining steps once no reachable frontier remains. Two integer atomic reductions choose the minimum nonnegative float32 cost, then the earliest <code>(step, cell)</code>; predecessor ties still use the lowest cell ID. Only selected-path tracing and verification walk serially, bounded by <code>maximumSteps</code>. <code>estimatedCommandNodeCount</code> is an upper bound of <code>15 + 2 * maximumSteps</code> for nonempty pits (6 otherwise); construction enforces the shared 32,768-node budget. Scratch initialization, winner selection and path padding are parallel and reset on every run.</p>
<h2 id="branching-consumers">Branching consumers</h2>
<p>For pre-routed transport supplied as caller-owned pages, use <a href="#terrainpagedbranchingflow"><code>TerrainPagedBranchingFlow</code></a>.</p>
<p><code>GPUTerrainFlowFractions</code> materializes the existing D-infinity, Freeman MFD and Quinn MFD routing code from the same surface, parameters and D8 fallback directions as <code>GPUTerrainFlow</code>. A valid cell whose direction is unresolved keeps NaN fractions: its receiver is unknown, so everything downstream of it stays unresolved. A cell without data (NaN elevation) has a zero row: it donates nothing, as in the accumulation of <code>GPUTerrainFlow</code>, so a coastline or a mask does not block the cells around it. The zero row does not by itself make the no-data cell invalid in a consumer: give <code>GPUTerrainBranchingFlow</code> the same <code>validity</code> view (or NaN <code>values</code>), and give <code>GPUTerrainTiledFlow</code> the <code>flowDirections</code> of <code>GPUTerrainFlow</code>. It also supplies row-dependent ground edge lengths, in the units of the <code>parameters</code> cell size (ground meters under <code>cellSizeMode</code>). An optional <code>validity</code> view (uint32, nonzero valid) marks <code>elevation</code> NaN where zero.</p>
<p><code>GPUTerrainBranchingFlow</code> consumes materialized eight-neighbor fractions, east first clockwise, matching D8 direction order. Its inputs can represent existing D-infinity/MFD routing. Fractions are not silently renormalized: each positive row must sum to one within <code>1e-5</code>; a zero row is a terminal. Positive fractions leaving the supplied domain are invalid.</p>
<p>Modes have different recurrences:</p>
<ul>
<li><code>transport</code>: local nonnegative injection plus the sum of each donor's transported mass times its outgoing fraction.</li>
<li><code>expected-distance</code>: sum of each receiver's distance plus edge length, weighted by its fraction.</li>
<li><code>minimum-distance</code> / <code>maximum-distance</code>: extrema over positive-fraction receivers; zero fractions do not participate.</li>
<li><code>fractional-catchment</code>: terminal membership in <code>[0,1]</code> propagated upstream as outlet probability. Execute separate instances for independently selected outlets.</li>
</ul>
<p>Distances use explicit <code>edgeLengths</code> (in whatever unit the caller chose) or lengths measured from the grid: affine units by default, or ground meters under <code>cellSizeMode</code>. <code>transport</code> and <code>fractional-catchment</code> carry no length unit. An optional <code>validity</code> view (uint32, nonzero valid) marks <code>values</code> NaN where zero. Values are finite/nonnegative, including the otherwise unused distance-mode source view. Each cell uses one atomic uint32 word that publishes the final float32 value and readiness together. Nodes finalize only after all required neighbors finalize; fixed neighbor-order pulls avoid floating-point atomic accumulation. A successful publisher follows ready successors for up to <code>maximumWalkLength</code> steps (default 32, maximum 1024). GPU-gated sweeps stop after no progress or the explicit sweep budget. The default <code>maximumIterations</code> clamps <code>width + height</code> to [128, 1024]; explicit budgets must be in [1, 1024]. A sweep can resolve multiple dependency levels, so a short-budget partial result can depend on GPU scheduling. Finalized values remain deterministic. Cycles, invalid dependencies (a donor or receiver with a positive fraction whose own input is invalid, or a donor whose fraction is NaN) and insufficient budgets remain unresolved with NaN values. A neighbour with a zero fraction toward the cell is not a dependency, whatever its own state. Dimensions alone do not guarantee convergence for an arbitrary winding DAG. Scratch readiness/value storage is four bytes per cell, plus small loop-control buffers. Float32 mass conservation is approximate.</p>
<h2 id="depression-hierarchy-and-stage-curves">Depression hierarchy and stage curves</h2>
<p><code>GPUTerrainDepressionHierarchy</code> creates a sublevel-set merge tree over finite D8-connected cells. It activates cells by <code>(elevation, cellID)</code>, creates nodes at minima and merges, and preserves each cell's single activation owner. Parents connect child components at saddles; parent queries include descendants exactly once. Equal-height saddles produce a deterministic binary/multifurcating refinement with zero-persistence branches; topology-equivalent collapsed trees are the appropriate external comparison.</p>
<p><code>nodes</code> stores parent, minimum cell, lowest-ID explicit outlet in the component, and validity. <code>levels</code> stores birth and parent-merge elevation; roots have infinite merge elevation. The outlet field distinguishes externally draining roots from real closed components. Root infinity is a topological sentinel, not an infinite physical storage claim. Nodata barriers are never converted to ocean. Curves count cells at or below each query stage and sum positive stage-minus-elevation depth times cell area: squared affine units by default, or square meters under <code>cellSizeMode</code> (per-cell ground area at its row). An optional <code>validity</code> view (uint32, nonzero valid) marks <code>elevation</code> NaN where zero, so the cell is a barrier. They are geometric stage-area-volume curves for a node's owned region; they do not simulate draining through outlets or dynamically fill/spill/merge.</p>
<p>Internal capacity is at most one node per cell. Supply three one-row uint32 views in <code>output.status</code>.</p>
<ul>
<li><code>count</code> is the stored node count, capped at <code>nodeCapacity</code>. When <code>overflow</code> is zero, it bounds the readable prefix of <code>nodes</code>, <code>levels</code> and <code>curves</code>.</li>
<li><code>requiredCount</code> is the exact node count the merge tree needs.</li>
<li><code>overflow</code> is 1 when <code>requiredCount</code> exceeds <code>nodeCapacity</code>. This invalidates the entire hierarchy. All published nodes are invalid, and all levels and curves are NaN. Cell ownership still exposes internal node IDs for inspection.</li>
</ul>
<p>Use separate buffers for the three views, or give each view a disjoint writable storage binding range in a shared buffer. Byte offsets 0, 256 and 512 work in a buffer of at least 516 bytes. Offsets 0, 4 and 8 in the old packed allocation overlap after storage binding alignment, so construction rejects them.</p>
<p>Both operation forms take graph value names in <code>output.status.{count, requiredCount, overflow}</code> and produce three separate one-row values. Their <code>stageCount</code> is a positive integer giving the number of query stages. <code>computeTerrainDepressionHierarchyOnCPU</code> returns the same one-row arrays as <code>count</code>, <code>requiredCount</code> and <code>overflow</code>.</p>
<p>Stable GPU sorting establishes activation order. A parallel ranked-edge reconstruction forest inserts D8 edges at their later endpoint's activation rank. Splicing resumes unfinished endpoint pairs in GPU-gated rounds. Each endpoint makes at most 2,048 atomic attempts per round (4,096 per edge lane); an unfinished attempt strictly increases the lower reconstruction-node ID, so <code>ceil(9 * cellCount / 2048)</code> rounds always suffice without publishing a partial tree. This bounds work per invocation; adversarial schedules can still require quadratic total work across rounds. Gated pointer doubling then contracts edges belonging to the same cell activation and skips single-child activations. An exclusive scan assigns the original compact node IDs in activation order; parallel minimum reductions preserve minimum-cell and outlet metadata. This preserves the serial tree, ownership and tie rules, including multifurcating merges at one activation. Stage queries first reduce exclusive cell contributions, then propagate each child once in creation order: <code>O(stageCount * (cellCount + nodeCount))</code> work rather than a scan for every ancestor query. Stage areas and volumes are fixed-point integer sums (three uint32 words per curve value, in a unit set by the largest term of the stage), so they are the float32 nearest the exact sum of the float32 terms whatever the number of cells, and shader fast-math has no float identity to fold. The curve sum scratch is two views of the output curve size (the middle and high words; the low words use the output itself until a value is decoded), so no scratch binding is larger than the caller's curves; sorting and tree scratch are linear in cell count. Native scale coverage includes 16,384 cells.</p>
<p><strong>Limits.</strong> Activation scratch is linear in cell count. Its largest binding is the reconstruction forest's two-child table, <code>72 * cellCount</code> bytes; <code>getCommandNodes</code> checks it against the device storage binding limit before creating nodes (at most 1,864,135 cells with a 128 MiB binding). Construction also checks 32-bit scratch indices and the shared command-node budget. <code>estimatedCommandNodeCount</code> includes a 256-node allowance for the published sort and scan, two nodes per bounded splicing round, and all logarithmic gated jump rounds. The two resumed-endpoint scratch bindings each hold <code>64 * cellCount</code> bytes, below the child-table limit. Stage-curve reductions retain their fixed serial order per query stage; the parallel activation pass does not change curve arithmetic.</p>
<h2 id="basin-summaries-and-profiles">Basin summaries and profiles</h2>
<p><code>GPUTerrainCatchmentSummary</code> computes valid area, mean/minimum/maximum elevation, stream length, drainage density, cumulative normalized-elevation bins and directed stream profiles. Finite elevation is the validity mask; out-of-range basin IDs are excluded. A stream cell is any nonzero <code>streams</code> word other than the unresolved sentinels (0xffffffff, 0xfffffffe), so a mask of resolved Strahler orders counts every stream edge. <code>flowDirections</code> are ESRI codes unless <code>directionEncoding</code> names <code>'whitebox'</code> or <code>'taudem'</code>. Each stream edge is counted once in its source basin, including an edge crossing a basin boundary. Nonstream receivers end a stream profile. Cycles and invalid directions remain unresolved. Empty basins have zero area/length and NaN mean/extrema/density.</p>
<p>Stream-mask words have the following existing meanings in both contributor and operation forms, for an otherwise eligible cell with a known valid direction. These are stream-port codes; direction-port codes are separate. Direction validity takes precedence over a stream stop or membership: StreamOrder gives 0 for direction <code>0xffffffff</code> even with stream <code>0xffffffff</code>; FlowDistance gives NaN, validity 0 and terminal <code>0xfffffffe</code> for direction <code>0xfffffffe</code> even with stream 1. A nonzero FlowDistance direction without a receiver is likewise unresolved.</p>
<table>
<thead>
<tr>
<th><code>streams</code> word</th>
<th>StreamOrder</th>
<th>CatchmentSummary</th>
<th>StreamNetwork</th>
<th>FlowDistance</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>0</code></td>
<td>Nonstream</td>
<td>Nonstream (profile status 0)</td>
<td>Nonstream</td>
<td>Continue tracing</td>
</tr>
<tr>
<td><code>1..0xfffffffd</code></td>
<td>Membership</td>
<td>Membership</td>
<td>Membership</td>
<td>Stream stop</td>
</tr>
<tr>
<td><code>0xfffffffe</code></td>
<td>Membership</td>
<td>Unknown (profile status 2)</td>
<td>Unknown, counted unresolved</td>
<td>Unknown, invalid distance</td>
</tr>
<tr>
<td><code>0xffffffff</code></td>
<td>Unknown order</td>
<td>Unknown (profile status 2)</td>
<td>Unknown, counted unresolved</td>
<td>Unknown, invalid distance</td>
</tr>
</tbody>
</table>
<p>The normal unresolved word from <code>GPUTerrainFlow.streams</code> is <code>0xffffffff</code>, which every listed consumer recognizes. For an imported mask that uses <code>0xfffffffe</code> as unresolved, translate it to StreamOrder's existing unknown word before supplying that port. For host rows, for example:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> importedStreams</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// host rows before graph upload</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streamOrderMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(importedStreams, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">word</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  word </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xfffffffe</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ?</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xffffffff</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> :</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> word</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>For an otherwise eligible one-cell terminal with <code>streams = [0xfffffffe]</code>, StreamOrder returns order 1 (one member without donors), while CatchmentSummary returns profile status 2. The translated <code>[0xffffffff]</code> gives StreamOrder's unknown order <code>0xffffffff</code>; no existing code meaning changes. StreamOrder's convergence flag describes computation progress: this unknown order can coexist with <code>converged = 1</code>. Receiver cycles instead clear convergence; the fixed-bound Euler-tour route always reports iteration limit 0, including odd cycles that keep changing during ranking.</p>
<p>In CatchmentSummary, basin exclusion (an out-of-range basin ID), nonfinite elevation or zero validity wins over unknown stream membership: an excluded row has <code>profileStatus = 0</code>, even with an unknown stream word. An entirely excluded domain reports <code>invalidCount = cellCount</code>, <code>converged = 1</code> and <code>iterationLimitReached = 0</code>. Profile state 2 for unknown membership applies only to an otherwise eligible row.</p>
<p>StreamNetwork cannot certify junctions from unknown donor membership or unknown donor directions. It suppresses reaches starting at or passing through such a junction, counts those stream paths as unresolved and retains separate definite reaches. An unresolved stream word with a known receiver makes that receiver's junction uncertain; an unresolved direction on a possible stream donor makes each adjacent junction uncertain.</p>
<p>All physical quantities use the supplied planar affine coordinate units by default: lengths in coordinate units and areas in squared units, so geographic degrees are not converted to meters. With <code>cellSizeMode: 'web-mercator'</code> or <code>'geographic'</code> (axis-aligned grids only) areas are square meters at each cell's row, and stream lengths, profile distances and gradients use the ground length of each D8 move at its midpoint row, the same rule as <code>getD8Distance</code>. Elevation statistics keep the elevation's units. An optional <code>validity</code> view (uint32, nonzero valid) marks <code>elevation</code> NaN where zero. A rotated affine is supported. The executed reference is explicitly composed pysheds catchment membership plus independent NumPy reductions, not a claim that one upstream toolbox exposes this exact API. Basin IDs are stably sorted once and converted to contiguous ranges. Statistics and each histogram bin reduce consecutive tiles of at most 256 sorted cells per invocation, so even a single dominant basin spreads over many GPU threads. Each tile emits one partial per basin run; exact fixed-point atomic additions combine the partials, preserving signed cancellation and the existing per-basin units. Histogram lanes run independently; no invocation walks a whole basin or all histogram bins. The per-basin sums (elevation for the mean, ground areas and hypsometry areas under <code>cellSizeMode</code>, stream length) are fixed-point integer sums in a unit set by the basin's largest term, so they do not lose accuracy with basin size: a serial float32 sum reported a mean of 2015.58 for a million cells at a constant 2000, and an area 0.6 % off. This removes basin-count times raster-size scanning. Directed profiles use pointer jumping in <code>ceil(log2(cellCount))</code> rounds; their edge-count sidecar preserves the exact <code>maximumSteps</code> contract, including the terminal inspection step. Cycles remain unresolved. Native scale coverage includes 65,536 cells, 256 basins and all per-cell profiles; each ping-pong profile state uses 16 bytes per cell. Reduction scratch uses 56 bytes per basin plus 12 bytes per basin/bin, in addition to the existing sort/range views. Construction checks uint32 index products, and graph declaration checks each reduction binding and profile state against the device storage-binding limit.</p>
<p>Optional scalar diagnostics live at <code>output.status</code>: <code>converged</code> is one when no profile has state 2. <code>iterationLimitReached</code> is one when a valid profile exhausts <code>maximumSteps</code> or remains cyclic after the pointer-jump round budget; a failed/invalid dependency alone does not set it. <code>invalidCount</code> counts state 0: cells excluded by basin/validity or without a stream profile. Excluded cells do not prevent convergence; an entirely excluded domain reports convergence and its excluded cell count. These diagnostics summarize profiles; the basin statistics still publish every valid basin member. The existing per-cell <code>profileStatus</code> remains available. Ports are caller-owned packed one-row uint32 views, checked for shape, aliasing and graph ownership.</p>
<p><code>GPUTerrainCatchmentSummaryOperation</code> and <code>CPUTerrainCatchmentSummaryOperation</code> accept these three independently optional <code>output.status</code> names and publish one uint32 row for each requested name. Names must be nonempty, distinct and disjoint from input names and other outputs. The pure CPU result also exposes <code>converged</code>, <code>invalidCount</code> and <code>iterationLimitReached</code> as one-row arrays. Cycles and exhausted path budgets set the limit flag; unknown input alone does not. Both operations use the same output declaration and bind only requested status names.</p>
<h2 id="dem-comparison">DEM comparison</h2>
<p><code>GPUTerrainDEMCoregistration</code> defaults to the median vertical-shift objective of xDEM
<code>VerticalShift</code>. It fits <code>median(moving - reference)</code> on stable finite cells and subtracts it.
Even-sized medians average the two middle order statistics. Equal middle values are returned
directly. Unequal values use the direct sum when it fits in float32 and a difference-based
midpoint when it would overflow. Ties are deterministic. NMAD uses
<code>1.4826022 * median(abs(residual - median))</code>. Fewer than two stable samples leave default
vertical-shift uncertainty unresolved and output validity zero. Construction captures the grid,
options and output bindings while retaining the identities of the GPU views.</p>
<p>The caller supplies per-cell difference variance and an optional exponential spatial-correlation length in the grid's horizontal units: affine units by default, ground meters under <code>cellSizeMode</code>. The volume is in vertical units times the area units above; under <code>cellSizeMode</code> its uncertainty scales the correlated term by the mean valid cell area, an approximation of the per-cell weights. An optional <code>validity</code> view (uint32, nonzero valid) marks both DEMs NaN where zero. Zero length means independent measurement errors. <code>correlationLength</code> is the e-folding length <code>L</code> of the correlation <code>exp(-d / L)</code>: 0.37 at <code>L</code>, 0.05 at <code>3 L</code>. It is not the practical (effective) range of an exponential variogram, which is <code>3 L</code>; if your variogram tool reports that range, pass a third of it, otherwise the volume uncertainty is overstated. The bias standard error uses the large-sample Gaussian median approximation <code>sqrt(pi/2) * NMAD * sqrt(sum(correlation)) / stableCount</code>. This is an explicit model approximation; NMAD zero can underestimate uncertainty on quantized/flat data. Integrated volume variance includes pairwise measurement covariance and a common fitted-bias variance term. The model treats fitted-bias error as independent of measurement errors; it omits calibration/evaluation cross covariance, so the reported uncertainty is not an exact confidence interval for reused calibration samples. Inspect this assumption when integrating stable-ground pixels. Residual uncertainty is not automatically measurement uncertainty.</p>
<p>Median and NMAD use two stable GPU sorts followed by a constant-time selection; the stable count, covariance sums, valid count and volume sums are <code>GPUReduction</code> sums, so no kernel loops over cells in one invocation (float32 sums are tree-ordered, not sequential). Independent measurement covariance takes linear work. Nonzero exponential correlation retains the full dense covariance model. Each invocation sums at most 256 consecutive covariance terms; fixed-order segmented reductions join tiles into rows before the existing global reductions. This preserves the stated discrete covariance model within float32 tolerance (the covariance sum association changes), with quadratic arithmetic and two partial-sum planes of <code>cellCount * ceil(cellCount / 256)</code> float32 entries. Nonzero correlation accepts at most <strong>92,672 grid cells</strong> (<code>width * height</code>), enforced at construction with a contributor-ID-prefixed limit message even on devices with larger bindings. At that maximum, each plane holds 33,547,264 float32 values (134,189,056 bytes), within the core 128 MiB storage-binding limit and uint32 index range. The next cell requires 363 tiles per row and 134,561,196 bytes per plane, so it is rejected at construction. Graph declaration also checks each plane against the actual device binding limit before creating nodes. Independent errors retain linear work and scratch and are not subject to this correlated-grid cap. It does not silently truncate long-range covariance. Native scale coverage includes a 16,384-cell independent-error fit; correlated coverage checks a full independently constructed 1,024-cell covariance matrix with heterogeneous variances and a sheared affine.</p>
<h3 id="dem-registration-models">DEM registration models</h3>
<p>Set <code>registration.model</code> to opt into horizontal translation, iterative Nuth–Kääb alignment or
a tilt correction. Supply congruent DEMs and use <code>stableMask</code> to select the fit cells. Change
outside stable terrain remains in the result. Each axis must have at least two cells, with at
most <strong>65,536 cells</strong> overall. The affine must have finite, nonsingular float32 registration
coefficients and a positive finite float32 cell area. The registration graph's conservative
estimate must fit the <strong>32,768-command-node</strong> limit. Device binding limits also apply.</p>
<table>
<thead>
<tr>
<th><code>registration.model</code></th>
<th>Fit and application</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'horizontal'</code></td>
<td>Scores 25 bilinear pull offsets on a fixed five-by-five lattice, up to two search spacings per pixel axis. It minimizes the median absolute deviation of elevation differences over stable cells supported by every candidate. At least three common cells and a unique finite minimum are required. The winning warp gets a median vertical fit over the aligned stable overlap. This is a finite search for the xDEM DhMinimize objective.</td>
</tr>
<tr>
<td><code>'nuth-kaab'</code></td>
<td>Uses reference gradients in pixel space. Each update centers the stable, nonflat differences by their median, divides by reference slope tangent, and fits sine, cosine and an intercept by ordinary least squares. The fit uses all eligible cells with no aspect binning or subsampling. Starting at the third update, convergence requires an update norm strictly below tolerance.</td>
</tr>
<tr>
<td><code>'tilt'</code></td>
<td>Fits <code>a + b*x + c*y</code> to stable moving-minus-reference differences by ordinary least squares. The fit centers predictors over stable observations and reports the intercept at the raster center. The plane supplies the full vertical correction. This is a planar restriction of xDEM's first-order tensor-product Deramp, which also supports an <code>x*y</code> term.</td>
</tr>
</tbody>
</table>
<p>Nuth–Kääb requires a projected or local planar grid. Recognized geographic or geocentric CRS
metadata and geographic cell sizing are rejected. For absent or opaque CRS metadata, the caller
is responsible for supplying a planar affine. The other models fit within the affine coordinate
domain. The existing cell-size mode governs ground area and covariance distance.</p>
<p>Horizontal search spacing defaults to <strong>0.5 pixels</strong> and accepts <strong>0.03125 to 4</strong>. Nuth–Kääb
tolerance defaults to <strong>0.001 pixels</strong> and accepts <strong>0.000001 to 1</strong> after float32 rounding.
Use <code>getGPUTerrainDEMRegistrationParameterValues({model: 'horizontal', searchSpacing})</code> or
<code>getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab', tolerance})</code> from
<code>@luma-contributors/analysis/gpu-terrain</code> to pack a one-row float32 <code>GPUParameterBuffer</code>.
Pass its graph view as <code>registration.parameters</code>. A buffer update takes effect at the next
encode. Tilt accepts no parameter view. The model, grid, view shapes, correlation length and
iteration budget are fixed when constructing the contributor.</p>
<p>Nuth–Kääb accepts <code>registration.maximumIterations</code> from <strong>0 to 32</strong>, with a default of <strong>10</strong>.
Zero updates leave the horizontal alignment at identity and use the median vertical fit. A usable
result at exhaustion retains the current alignment. With a positive budget, <code>fit[0]</code> is the
diagnostic median after the final horizontal warp. The vertical correction in <code>output.transform</code>
comes from the last update's pre-update median and can differ from the diagnostic median.</p>
<p>Outputs follow the input affine and row order. Horizontal and Nuth–Kääb use bilinear pull
resampling. Every positive-weight moving tap must be in bounds, finite and valid. The optional
input <code>validity</code> mask applies at destination cells in the reference DEM and at the respective
source taps in the moving DEM. <code>differenceVariance</code> is already defined at destination cells
and is used directly. Horizontal and Nuth–Kääb retain the shared median-bias error term. Tilt
reports the median after plane removal and writes NaN to <code>fit[3]</code>. Tilt cell and volume
uncertainty use the supplied measurement variance and correlation, conditional on the fitted
plane. These estimates omit uncertainty in horizontal and plane coefficients. Latitude-dependent
cell sizing uses the mean valid cell area for volume measurement variance and sets
<code>output.status.approximation</code> for usable results. If an eligible covariance row or the volume
uncertainty overflows float32, volume uncertainty is NaN and <code>output.status.complete</code> is zero.
The usable differences and transform remain available.</p>
<p>For any registration model, supply a five-row float32 <code>output.transform</code> view containing
<code>[shiftX, shiftY, verticalCorrection, tiltX, tiltY]</code>. The shifts are world translations
applied to the moving grid. Negate the shifts and apply the inverse linear part of the affine to
recover the source pixel offset for pull resampling. For tilt, add
<code>verticalCorrection + tiltX * (x - centerX) + tiltY * (y - centerY)</code> to moving elevations. The
center is the midpoint of the first and last pixel centers in affine coordinates. The tilt
coefficients are per affine horizontal unit. Unusable results write NaNs to all transform rows.</p>
<p>Each supplied <code>output.status</code> field is a single uint32 row.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Meaning when set, or the value returned</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validity</code></td>
<td>The correction is usable and there is at least one valid destination difference.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Nuth–Kääb updates attempted, including a failed solve. The other models return zero.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Nuth–Kääb met its update tolerance or the chosen noniterative fit succeeded.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>A usable Nuth–Kääb result exhausted its update budget before convergence.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>The fit finished with a usable result and a finite volume summary.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>A usable result used the finite horizontal search lattice or mean-area volume uncertainty.</td>
</tr>
</tbody>
</table>
<p>Insufficient stable support, an ambiguous horizontal minimum, an ill-conditioned fit or an
invalid setting can make the correction unusable. The GPU passes use published <code>GPUSort</code>
and <code>GPUReduction</code> and the package's shared 3 × 3 Cholesky fit.</p>
<p><a href="https://xdem.readthedocs.io/en/stable/gen_modules/xdem.coreg.DhMinimize.html">xDEM DhMinimize</a>,
<a href="https://xdem.readthedocs.io/en/stable/_modules/xdem/coreg/affine.html">xDEM affine coregistration</a>,
<a href="https://xdem.readthedocs.io/en/stable/_modules/xdem/coreg/biascorr.html">xDEM Deramp</a>,
<a href="https://raw.githubusercontent.com/GlacioHack/xdem/main/xdem/fit.py">xDEM polynomial fitting</a>,
and <a href="https://tc.copernicus.org/articles/5/271/2011/">Nuth and Kääb (2011)</a>.</p>
<h2 id="gputerraindemdifference">GPUTerrainDEMDifference</h2>
<p><code>GPUTerrainDEMDifference</code> integrates signed elevation change inside one footprint. Supply the
earlier DEM or reference surface as <code>before</code> and the aligned later DEM as <code>after</code>. The sign is
<code>after - before</code>. When the magnitude strictly exceeds <code>levelOfDetection</code>, the full difference
is multiplied by ground cell area and the cell's polygon coverage fraction. Threshold equality
contributes zero. Positive terms contribute to fill and negative terms contribute their magnitude
to cut. Signed net is accumulated separately from the original signed terms.</p>
<p>Supply one packed row-major float32 coverage plane in the common grid's affine order. A
fraction of zero places a cell outside the footprint. Each elevation band may be buffer- or
texture-backed. The contributor resolves scale, offset, nodata and validity into float32
elevations in the band's physical units. After calibration, both epochs must share a common
vertical unit and datum. Zero mask words, nodata and nonfinite elevations mark missing data. When both bands declare a <code>verticalDatum</code>,
construction trims the tags and compares them case-insensitively. The caller establishes
compatibility when either tag is absent.</p>
<ul>
<li><code>uniform</code> uses the absolute determinant of a nonsingular affine, including rotated and sheared
grids. Use the same length unit for the affine and elevation. The determinant must round to a
positive normal float32.</li>
<li><code>geographic</code> and <code>web-mercator</code> use axis-aligned grids, metre elevations and a threshold in
metres. They approximate ground area using the WGS84 scale at each row center and set
<code>output.status.approximation = 1</code>. Geographic grids use degrees and their outer latitude
edges, including the half-cell extent of point pixels, must stay in [-90°, 90°] before and
after packing. Packed row centers must be strictly inside those bounds.</li>
<li>Recognized CRS metadata must agree with the mode. Degree-based geographic metadata requires
<code>geographic</code>. EPSG:3857 and equivalent normalized spherical Mercator authority, WKT and
PROJJSON declarations require <code>web-mercator</code>. The caller establishes horizontal units and
mode compatibility for opaque or missing metadata.</li>
</ul>
<p>Allocate <code>output.volume</code> with three float32 rows in cubic length units in the order fill, cut
magnitude and signed net. Allocate <code>output.validity</code> and each status field as single uint32
rows. Use a distinct buffer for each output, separate from every input. An empty, well-formed
footprint returns three zeros with validity and completeness set. With partial overlap,
<code>validity = 1</code> and <code>status.complete = 0</code> indicate usable totals for the observed support. Bad
settings, unsupported arithmetic, or invalid data without any usable observations yield three
NaNs and clear validity and completeness. <code>status.invalidCount</code> counts malformed coverage,
covered cells missing either epoch and covered cells with arithmetic failures. Invalid replay
settings still allow independent coverage and missing-epoch checks.</p>
<p>The limit is <strong>8,388,608 cells</strong> in one grid. Each converted epoch adds one four-byte value
and one four-byte validity word per cell. Packed views are subject to
device storage binding and buffer allocation limits. The signed terms, two gross planes and
three count planes take 24 bytes per cell before padding and reduction scratch. The largest
binding at the cap is the 96 MiB count scratch. Gross volumes and counts use the published
<code>GPUReduction</code>. Each detected cell requires a normal float32 <code>cellArea * coverage</code> and a finite,
nonzero weighted contribution. The absolute term must be below
<code>2^(127 - ceil(log2(grid cell count)))</code> to keep both gross sums in float32 range for any reduction
order. Exceeding this aggregate bound withholds all volumes independently of <code>invalidCount</code>.
Signed net uses a shared 96-bit fixed-point accumulator and rounds once on publication. With
maximum term exponent <code>E</code> and grid cell count bit length <code>h</code>, per-term quantization contributes
at most half a fixed-point unit before final rounding. The unit is
<code>2^(max(E, -126) + 1 + h - 95)</code>.</p>
<p>Pack the settings with <code>getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection, cellSizeMode})</code>.
The threshold is zero or a positive normal float32 in the common vertical unit. Upload the four
words through <code>GPUParameterBuffer</code> or a caller-owned storage view and add the contributor with
<code>graph.add(new GPUTerrainDEMDifference(props))</code>. Settings, elevations, masks and coverage can be
rewritten for replay. Keep grid dimensions, pixel interpretation, area model and view layouts
fixed. If the affine changes, align both epochs and coverage to it before replay.</p>
<p>Coregistration diagnostics can inform the detection threshold. <code>GPUTerrainDEMCoregistration</code>
publishes a corrected difference and standard deviation per cell and a volume standard
deviation over its own support. Intervals for the fractional, thresholded totals require an
explicit covariance model for measurement and shared registration errors.</p>
<p>{/* lens:GPUTerrainDEMDifference */}</p>
<p>{/* parameters: GPUTerrainDEMDifference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerraindemdifference-parameters"><code>GPUTerrainDEMDifference</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainDEMDifference</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainDEMDifferenceParameterValues(grid, options)</code>, writes <code>GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainDEMDifferenceParameterValues</code>:</p>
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
<td><code>levelOfDetection</code></td>
<td><code>number</code></td>
<td>Absolute elevation-change threshold in the common vertical unit.</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Must match the contributor. Defaults to uniform affine units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="cross-tile-d8-and-branching-accumulation-and-reach-ids">Cross-tile D8 and branching accumulation and reach IDs</h2>
<p>Accumulation is in runoff units (a transport sum), so <code>GPUTerrainTiledFlow</code> has no length or area unit and no <code>cellSizeMode</code>. NaN runoff marks a cell invalid.</p>
<p><code>GPUTerrainTiledFlow</code> consumes globally prepared D8 directions by default. With <code>routing: 'branching'</code>, each tile also supplies eight-neighbor <code>fractions</code>, such as materialized D-infinity/MFD output. In branching mode the routing comes from <code>fractions</code>; the only word read from <code>flowDirections</code> is <code>GPU_TERRAIN_FLOW_NONE</code> (0xffffffff, a cell without data), which makes the cell invalid (status 0, NaN accumulation) as in D8 mode, so the view may contain zeros when every cell has data. A stream cell is any nonzero <code>streams</code> word other than the unresolved sentinels (0xffffffff, 0xfffffffe), so a mask of Strahler orders is a valid stream mask. Positive fraction rows must sum to one within <code>1e-5</code>; zero rows are outlets. Negative/nonfinite fractions or positive edges leaving the global domain invalidate a row. Fractions are never rerouted or renormalized at seams. The required <code>grid</code> describes the complete domain. Tiles specify input-buffer origin, shape and an owned rectangle; rectangles must cover the domain exactly once without overlaps. Halo data never contributes runoff, and owner values are used at seams. In D8 mode only global zero directions represent outlets; a positive direction leaving the global domain is invalid.</p>
<p>On the resident route, owned-cell exchange dispatches copy routing, runoff and stream flags into one resident global DAG. Atomic dependency sweeps then resolve transport across all seams, including repeated exits/reentries and diagonal corners, without assuming the tile dependency graph itself is acyclic. Per-cell cycles remain unresolved. Once transport readiness is known, each stream cell identifies its chain predecessor; pointer jumping resolves global reach IDs in <code>ceil(log2(cellCount))</code> dispatches. Headwaters, confluences and receivers of a branching donor start new IDs. Branch degree counts every positive routing edge, including nonstream receivers; zero-weight edges do not participate. Halo outputs are invalid.</p>
<p>Tile ports are packed views. Use <code>float32</code> for <code>runoff</code>, branching <code>fractions</code> and <code>output.accumulation</code>. Use <code>uint32</code> for <code>flowDirections</code>, <code>streams</code>, <code>output.status</code> and <code>output.reachIds</code>. Construction checks each port's format before selecting a route.</p>
<p><code>tile.output.status</code> holds one resolution code per tile cell. Code <code>0</code> marks a halo slot or invalid owned cell, <code>1</code> marks a resolved owned cell, and <code>2</code> marks an unresolved owned cell. Cycles, failed dependencies and exhaustion of the resident sweep budget can leave cells unresolved.</p>
<p><code>output.status</code> holds optional aggregate diagnostics over owned cells. <code>invalidCount</code> counts owned cells with code <code>0</code>. <code>converged</code> is <code>1</code> when no owned cell has code <code>2</code>, including when every owned cell is invalid. On the resident route, <code>iterationLimitReached</code> is <code>1</code> only when cells remain unresolved and the solver stops at <code>maximumIterations</code> without reaching its no-progress condition. A stalled cycle can return both flags as <code>0</code>. For example, directions <code>[1, 16]</code> with a budget of 128 stop after the first logical sweep. The tiled D8 route always writes <code>0</code> to <code>iterationLimitReached</code>.</p>
<p>The three aggregate destinations are caller-owned packed one-row <code>uint32</code> views, checked for shape, aliasing and graph ownership. Supplying any other aggregate status destination, including <code>complete</code>, causes a construction error on either route.</p>
<p>With <code>execution: 'resident'</code> or branching routing, exchange and solver scratch use approximately 60 bytes per global cell plus small loop-control buffers, independent of halo size, in addition to caller-owned tile inputs and outputs. The largest mandatory single binding is the eight-fraction array at 32 bytes per cell, including resident D8 mode. Graph construction rejects bindings exceeding device limits. This is an explicit resident full-domain strategy; it is not out-of-core hydrology. The default/explicit sweep budget is the same as <code>GPUTerrainBranchingFlow</code>.</p>
<p>Use <a href="#terrainpagedbranchingflow"><code>TerrainPagedBranchingFlow</code></a> for bounded branching transport over host pages.</p>
<p>For preprocessing, compose <code>GPUTerrainFlow</code> once over the complete resident elevation domain with explicit <code>fillDepressions</code> and/or <code>resolveFlats</code>. Pass its directions and streams to tiled consumers; for branching, materialize <code>GPUTerrainFlowFractions</code> from its <strong>filled</strong> surface and matching parameters. Tile input views can borrow those whole-domain buffers with <code>column: 0</code>, <code>row: 0</code>, whole-domain width/height and disjoint owned rectangles. This performs no CPU readback, rerouting, or tile-edge filling. The integration test exercises a depression and flat spanning the ownership seam for D8 and Freeman MFD, and compares every owned accumulation with the existing whole-domain operator. Independently preprocessing each tile is not equivalent and is not the provided strategy.</p>
<h2 id="terrainpageddepressionfill"><code>TerrainPagedDepressionFill</code></h2>
<p>Import <code>TerrainPagedDepressionFill</code> from <code>@luma-contributors/analysis/gpu-terrain</code>. Call <code>await pager.run()</code>
to fill depressions in an eight-connected DEM with zero epsilon. The pager preserves the input raster
affine and row order, including a negative row scale or shear. Routing and accumulation are separate
operations.</p>
<p>Supply <code>grid</code>, <code>readTile</code> and <code>output.writeTile</code>. Both callbacks receive <code>{column, row, width, height}</code>
in global pixel coordinates. The right and bottom edges are clipped, so each packed page uses its
clipped <code>width</code> as the row stride. Supply only the owned cells in each page. The pager captures both
callbacks at construction and calls them on the original props and output objects. <code>readTile</code> supplies
calibrated <code>Float32Array</code> elevations and an optional <code>Uint32Array</code> validity mask. A zero validity
word or nonfinite elevation marks no-data.
A valid cell on the raster edge or touching no-data is an outlet, including diagonally across tile
corners. Each sink call receives a page with <code>filledElevation</code> and <code>validity</code>. Invalid cells have
NaN elevation and validity zero. Valid cells have validity one.</p>
<p>Each run reads pages twice in row-major order. The first pass fills tiles independently and records
spill saddles. A host priority queue solves a coarse spill graph that joins watersheds across tile
boundaries. The second pass rereads and fills each tile, raises cells to their watershed's global
spill level where needed, and sends each owned page to the sink. Serve the same source snapshot
on both passes. The pager processes one page at a time and keeps the coarse graph in host memory
during the merge. Input contents may change between runs. The spill graph follows the tiled
Priority-Flood approach in <a href="https://richard.science/sci/2016_barnes_ppf_published.pdf">Barnes (2016), sections 3.1–3.3</a>.</p>
<p>With <code>device</code>, one reusable WebGPU graph applies the final correction for each page and checks a
GPU-written completion word before the sink runs. Omit <code>device</code> to apply the correction on the host.
Both paths use ordered float32 bit keys with <code>-0</code> below <code>+0</code> and preserve exact valid-cell words.
<code>tileSize</code> ranges from 1 to 1,024 cells per side and defaults to 256. The grid is bounded by
4,294,967,295 cells, 1,048,576 tile perimeter positions and 2,097,152 unique spill edges. The WebGPU
route needs six storage bindings and its per-page buffers must fit the device's limits.</p>
<p>Each pager accepts one active run. A successful <code>run()</code> returns <code>{complete: 1, invalidCount}</code> after
the sink has accepted every page. The count includes each invalid input cell once. Source, sink or
GPU publication failures reject the run. A sink that needs atomic publication can stage pages and
commit them after <code>complete</code> is one.</p>
<p>{/* lens:TerrainPagedDepressionFill */}</p>
<h2 id="terrainpagedd8accumulation"><code>TerrainPagedD8Accumulation</code></h2>
<p>Import <code>TerrainPagedD8Accumulation</code> from <code>@luma-contributors/analysis/gpu-terrain</code>. Call
<code>await new TerrainPagedD8Accumulation({grid, tileSize, readTile, output: {writeTile}}).run()</code>
to count contributing cells on a pre-routed D8 raster through host callbacks.</p>
<p>The pager visits clipped owned tiles in raster row order. Each callback receives a
<code>TerrainDepressionTile</code> with <code>{column, row, width, height}</code> in full-grid pixel coordinates.
Pack rows with the clipped tile <code>width</code> as the stride, in the row order of <code>grid.affine</code>.
Serve one source snapshot throughout the run. <code>readTile</code> supplies a <code>Uint32Array</code> of
ESRI D8 direction words, with <code>0</code> for a terminal and <code>0xffffffff</code> for no-data. A terminal can be
a physical outlet or an interior pit.
Use the resident flow cell classifications if you need to distinguish them. Every nonterminal
must point to a valid D8 neighbor within the grid, and the routes must be acyclic. Invalid codes,
invalid receivers and cycles reject the run.</p>
<p>The first pass tallies each tile's contributions and records how each incoming edge connects to
a later exit. The host resolves the resulting boundary dependencies in topological order. The
second pass applies the resolved incoming counts along local edges and sends each owned page to
the sink. This counts each valid cell once along its downstream path, even when the path returns
to a tile. The pager retains tile-local cell arrays and perimeter-sized host state. The grid
supports up to 4,294,967,295 cells and 1,048,576 summed tile perimeter positions. Each perimeter
cell has at most one transfer.</p>
<p><code>writeTile</code> receives independently owned arrays. Each valid cell has <code>validity = 1</code> and an exact
<code>Uint32Array</code> <code>cellCount</code> that includes itself. The construction option <code>accumulationMode</code>
selects the <code>Float32Array</code> <code>accumulation</code> words. No-data cells have zero <code>cellCount</code>, zero
<code>validity</code>, and the float32 NaN word <code>0xffffffff</code> in both modes.</p>
<ul>
<li><code>'euler-tour'</code> (default) rounds each exact count once to float32, as in the resident
<code>GPUTerrainFlow</code> D8 Euler tour in unweighted <code>'cells'</code> mode. The resident tour requires
<code>8 * grid.width * grid.height &#x3C;= maxStorageBufferBindingSize</code> on the device.</li>
<li><code>'pull'</code> starts each valid cell at one and adds its finalized local and cross-tile donors
in resident D8 order, clockwise from east. The host rounds each addition to nearest float32
with ties to even. Between the two row-major passes, the pager may read a tile again in
dependency order, once per cross-tile exit carrying more than 2²⁴ contributing cells.
Each reread uses the same source snapshot and holds one page at a time.</li>
</ul>
<p>For completed unit-weight resident WebGPU pull, word parity is portable through 2²⁴
(16,777,216) contributors per valid result cell. Every partial sum in that range is exact.
Above that count, WGSL permits different rounding and reassociation, and word agreement depends
on backend qualification. <a href="https://www.w3.org/TR/WGSL/#floating-point-accuracy">WGSL floating-point accuracy</a> and <a href="https://www.w3.org/TR/WGSL/#reassociation">reassociation</a>.</p>
<p>In the seam fixture, a 2²⁴-cell basin drains through three more single-donor cells. At the
16,777,218-count seam donor, the Euler-tour word is <code>0x4b800001</code> and the host pull word is
<code>0x4b800000</code>. At the next outlet, the exact count is 16,777,219, the Euler-tour word is
<code>0x4b800002</code>, and the host pull word is <code>0x4b800000</code>.</p>
<p>Each pager accepts one active run. <code>run()</code> returns <code>{complete: 1, invalidCount}</code> after every
sink write finishes, counting each no-data cell once. A source, routing or sink failure rejects
the run. Earlier pages may have reached the sink. For atomic publication, stage writes and
commit after a successful run.</p>
<p>{/* lens:TerrainPagedD8Accumulation */}</p>
<h3 id="terrainpagedd8accumulation-parameters"><code>TerrainPagedD8Accumulation</code> parameters</h3>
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
<td>Identifier for diagnostics. Defaults to <code>terrain-paged-d8-accumulation</code>.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Full routed raster grid and affine.</td>
</tr>
<tr>
<td><code>tileSize</code> (optional)</td>
<td><code>number</code></td>
<td>Tile side from 1 to 1,024 cells. Defaults to 256. Right and bottom edges are clipped.</td>
</tr>
<tr>
<td><code>accumulationMode</code> (optional)</td>
<td><code>'euler-tour' | 'pull'</code></td>
<td>Defaults to <code>'euler-tour'</code> for one rounding per exact count. <code>'pull'</code> rounds each donor addition to nearest-even float32 in resident D8 order.</td>
</tr>
<tr>
<td><code>readTile</code></td>
<td><code>TerrainPagedD8AccumulationProps['readTile']</code></td>
<td>Returns packed <code>flowDirections</code> synchronously or through a promise.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>TerrainPagedD8AccumulationOutput</code></td>
<td>Supplies <code>writeTile</code> for packed <code>cellCount</code>, <code>accumulation</code> and <code>validity</code>. The sink may return a promise.</td>
</tr>
</tbody>
</table>
<h2 id="terrainpagedbranchingflow"><code>TerrainPagedBranchingFlow</code></h2>
<p>Import <code>TerrainPagedBranchingFlow</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and call
<code>await pager.run()</code> to accumulate pre-routed branching transport over caller-owned pages.
A donor can split its flow across several tiles. Its branches can rejoin or re-enter a tile.</p>
<p>Supply the full affine raster <code>grid</code>, a WebGPU <code>device</code>, <code>readTile</code> and <code>output.writeTile</code>.
Both callbacks receive a <code>TerrainDepressionTile</code> with <code>{column, row, width, height}</code> in global
pixel coordinates. Pages are visited in raster row order, clipped on the right and bottom edges,
and packed at the clipped width. Serve one stable source snapshot throughout each run. A page
contains eight <code>Float32Array</code> routing fractions per cell, east first clockwise, and one finite,
nonnegative local injection in <code>values</code>. An optional <code>Uint32Array</code> validity mask uses zero for invalid
cells. Each routing row must contain only <code>+0</code> or <code>-0</code> for an outlet or sum to one within
<code>1e-5</code> with finite, nonnegative entries. The empty-row check uses the stored fraction bits,
so a subnormal-only row is invalid. Positive fractions cannot leave the full raster. Values
retain the units of the supplied injections.</p>
<p>The pager checks device limits and compiles one reusable padded page graph before reading
the source. After a preparation read to capture seam routing, each sweep passes the previous
sweep's finalized donor values and original fractions to the resident pull solver. A sweep
stops the run when no new cross-tile donor resolves, no valid cell remains unresolved, or
the budget runs out. Early stops replay the final sweep to publish pages. The budgeted last
sweep can write directly. Each tile therefore has one preparation read, at most
<code>maximumIterations</code> solve reads, and at most one publication replay. The host retains one
page and 41 scratch bytes per tile perimeter position. GPU memory is bounded by one padded
page and the resident solver's command and storage limits.</p>
<p><code>tileSize</code> is 1 to 32 cells per side and defaults to 32. <code>maximumIterations</code> is 1 to 1,024
seam sweeps and defaults to 128. The grid is limited to 4,294,967,295 cells and the sum of
the tile perimeter counts to 1,048,576 positions.</p>
<p>Each sink call receives <code>{values, status}</code> with one accumulated value and one status per owned
cell. Status 0 marks invalid local input, 1 marks resolved transport, and 2 marks unresolved
dependencies. Codes 0 and 2 carry NaN values. A positive or malformed facing fraction from
an invalid donor can leave a valid receiver unresolved.</p>
<p>The return value reports <code>invalidCount</code> for code 0 and <code>unresolvedCount</code> for code 2.
<code>converged</code> means no cell has code 2. <code>complete</code> requires every cell to resolve and every
write to be acknowledged. <code>iterationCount</code> excludes publication replay.
<code>iterationLimitReached</code> means the final budgeted sweep found new seam donors and still left
unresolved cells. A stalled cycle can leave both <code>converged</code> and <code>iterationLimitReached</code> at
zero.</p>
<p><code>injectedMass</code> sums local injection for codes 1 and 2. <code>outletMass</code> sums resolved zero-row
outlets. <code>boundaryFlux</code> sums positive cross-page edges from resolved donors to resolved
receivers. <code>pendingBoundaryFlux</code> covers the corresponding edges into invalid or unresolved
receivers. The two flux totals use float64 products of the original float32 fractions and
finalized float32 donor values. Runoff contributes at every seam it crosses, so flux totals
can exceed injection. Float32 arithmetic, subnormal handling and the accepted fraction
tolerance can affect mass balance. <code>computeTerrainBranchingFlowOnCPU</code> with
<code>mode: 'transport'</code> is the monolithic reference.</p>
<p>Grid, device, size, budget and callbacks are captured at construction. The device stays
caller-owned. Each pager accepts one active run. Source errors, sink errors and missing GPU
publication evidence reject the run. Earlier writes may already have reached the sink.
For atomic publication, stage the pages and commit them after <code>complete</code> is one.</p>
<p>{/* lens:TerrainPagedBranchingFlow */}</p>
<h2 id="hydrology-path-classes">Hydrology path classes</h2>
<p><code>GPUTerrainFlowDistance</code> and <code>GPUTerrainStreamNetwork</code> (in <code>gpu-terrain/hydrology</code>) resolve every cell's downstream path by pointer jumping. They schedule up to <code>max(1, ceil(log2(min(maximumSteps, cellCount))))</code> rounds, each doubling the jump and alternating between two state buffers. The GPU gate stops the loop once a round changes nothing. Both expose <code>estimatedCommandNodeCount</code> and validate it against the command node budget. Lengths and distances use tree-ordered float32 sums in affine units by default or ground meters under <code>cellSizeMode</code>. Terminal cells, validity, reach cells and counts are exact. Both take <code>directionEncoding</code> for other D8 numbering conventions. A nonzero <code>streams</code> word denotes a stream cell except for the unresolved sentinels. The direction and stream sentinels supply the no-data information.</p>
<p><code>GPUTerrainStreamNetwork</code> accumulates each reach's length up to its next junction or terminal cell. The reach ending at a junction includes the edge into that junction. A reach starting at the junction begins with its outgoing edge. Each pointer-state buffer uses 24 bytes per grid cell, checked against the device's single-binding and allocation limits. <code>GPUCompaction</code> orders the reaches by source cell, an inclusive <code>GPUScan</code> converts vertex counts to offsets, and <code>GPUReduction</code> counts unresolved cells. When <code>sourceCells</code> or <code>positions</code> are too small, the reaches that fit in order are kept (a prefix) and <code>status.overflow</code> is set. Use one-row <code>uint32</code> views for <code>reachCount</code>, <code>vertexCount</code>, <code>unresolvedCount</code> and <code>status.overflow</code>. The only writable field in <code>output.status</code> is <code>overflow</code>.</p>
<p><code>positions</code> are cell centers in world coordinates minus the compile-time <code>localOrigin</code> of <code>GPUTerrainStreamNetwork</code> (default <code>[0, 0]</code>, so absolute). The float32 spacing is 0.5 m at a UTM northing of 4.5e6, so a vertex is up to 0.25 cell off for 1 m cells. The spacing is 7.6e-6 degree at longitude 122, about a third of a cell for 1e-5 degree cells. Pass the grid origin <code>[grid.affine[2], grid.affine[5]]</code> as <code>localOrigin</code> and add it back in float64 (or use it as the layer's coordinate origin) to get exact cell centers. The contributor's <code>localOrigin</code> field holds the value used.</p>
<p>Terrain flow-distance graph operations capture grid geometry, path settings and input and output names when constructed. Unknown <code>output</code> keys produce a construction error. The direct <code>GPUTerrainFlowDistance</code> and <code>GPUTerrainStreamNetwork</code> contributors capture grid geometry, path settings and bindings at construction. The stream network also captures <code>localOrigin</code>. Their command estimates and lowering share the construction-time pointer-jumping round count. Bound GPU views retain their identities and their contents remain per-frame inputs.</p>
<h2 id="gpuforcingschedule">GPUForcingSchedule</h2>
<p>Import <code>GPUForcingSchedule</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it before its
consumer in a <code>GPUCommandGraph</code>. The caller supplies the time to sample, in seconds since a
signed Int64 bigint epoch, using an irregular <code>float32-relative</code> temporal context with unit
<code>'second'</code>. Pack the one-row <code>parameters</code> view with
<code>getGPUForcingScheduleParameterValues({elapsedTime})</code> or write the same float32 layout in an
earlier graph stage.</p>
<p>Choose the grid, temporal context, layout, unit, interpolation and view bindings when
constructing the sampler. Update the contents of the bound inputs between submissions.</p>
<p>Supply strictly increasing packed float32 <code>timestamps</code>. Use one packed float32 <code>values</code> row
per knot for <code>layout: 'scalar'</code>, or one complete affine grid plane per knot for
<code>layout: 'gridded'</code>, in timestamp order. An optional packed uint32 <code>validity</code> view follows
the value layout. A value is usable when it is finite and its validity word, if supplied,
is nonzero. All planes share one invertible grid affine and CRS. The sampler preserves the
grid and the declared <code>unit</code> on the contributor.</p>
<p>Both policies select the stored value at an exact knot, including the final knot. Between
knots, <code>'hold'</code> uses the earlier value and <code>'linear'</code> requires both endpoints. Timestamps
and the query must be zero or positive, finite normal float32 values. Linear intervals
must have normal positive float32 widths throughout the axis. Interior linear samples
also require both endpoint distances and both normalized weights to be at least
<code>2 ** -126</code> in float32. Coverage is the inclusive knot span. An out-of-range query,
malformed time axis or unsupported linear query invalidates the entire field.</p>
<p>Supply caller-owned float32 <code>output.values</code> and uint32 <code>output.validity</code>, one word per
grid cell. An invalid cell writes NaN and a zero validity word. The one-row float32
<code>output.elapsedTime</code> preserves the encoded query even when no sample is usable, and
writes NaN for an invalid time encoding. One-row uint32 <code>output.status.invalidCount</code>
counts invalid cells and <code>output.status.complete</code> is one when every cell is usable.
<code>sampler.band</code> borrows the sampled values and validity, and <code>sampler.raster</code> retains
the grid metadata. Output slices must be logically disjoint. The aligned storage
ranges of values and validity must also be disjoint, as must those of <code>complete</code>
and <code>invalidCount</code>.</p>
<p>The limits are 65,536 knots, 33,554,432 packed input values and 33,554,432 output cells.
For gridded data, the input value count is the grid cell count multiplied by the knot
count. Device storage-binding and dispatch limits also apply.</p>
<p>Pass a nonnegative rate in <code>m/s</code> as <code>rainfall</code> to <code>GPUTerrainSurfaceRunoff</code> or
<code>GPURasterInfiltration</code>. For left-endpoint forcing, sample at the accepted start
time and use the sampled rate over one solver step. Advance the caller's clock by
the accepted elapsed duration from the solver. After a refusal, reuse the same start
time for the retry. Resubmitting the sampler replaces its outputs for the supplied
time. Resubmitting an accepted stateful solver step advances the solver again.
Surface runoff uses its configured scalar rate wherever the sampled band is invalid
or negative. If full coverage is required before mutation, gate the solver separately
on the sampler's <code>complete</code> status. The caller coordinates sampling and acceptance.</p>
<p>The sample is an instantaneous rate. For exact temporal integration of hold forcing,
split the step at each knot and use the left-endpoint rate on each interval. For linear
forcing, split at each knot and use the average of the two valid endpoint rates on
each interval. Multiply each rate by the accepted interval duration to obtain applied
rainfall depth. A linear ramp from 0 to 2 m/s over one second therefore supplies 1 m.
The closed-column runoff fixture uses left-endpoint forcing.</p>
<p>A sampled depth in meters can also supply <code>GPURasterTracerTransport.depth</code> with its
validity view. Match that depth to the carrier interval and its face discharges.
Tracer mass, sources and boundary conditions are supplied separately.</p>
<p>{/* lens:GPUForcingSchedule */}</p>
<p>{/* parameters: GPUForcingSchedule generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuforcingschedule-parameters"><code>GPUForcingSchedule</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUForcingSchedule</code>.</p>
<ul>
<li>Packer: <code>getGPUForcingScheduleParameterValues({ elapsedTime })</code>, writes <code>GPU_FORCING_SCHEDULE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUForcingScheduleParameterValues({   elapsedTime })</code>:</p>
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
<td><code>elapsedTime</code></td>
<td><code>number</code></td>
<td>Seconds since the declared simulation origin, normally the start of the tentative step.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="addterrainstaticinundationrecipe"><code>addTerrainStaticInundationRecipe</code></h2>
<p>Import <code>addTerrainStaticInundationRecipe</code> and <code>getGPUTerrainStaticInundationParameterValues</code>
from <code>@luma-contributors/analysis/gpu-terrain</code>. Pass a WebGPU command graph, one DEM tile and
distinct caller-owned output buffers. The recipe keeps the raster's row order and affine.
Stage, elevation values, masks and routing data can change between submissions. The grid,
elevation metadata, mode, connectivity, iteration budget, routing encoding and bindings are
fixed for the graph.</p>
<p>With <code>mode: 'connected-stage'</code>, supply a stage in the DEM's calibrated vertical units and
datum and an aligned <code>sourceMask</code>. A cell is wet when its elevation is strictly below stage
and it shares a below-stage component with an observed, unblocked source. Supply boundary
seeds to represent water entering from outside the tile. Nodata, invalid elevations and
nonzero <code>barrierMask</code> cells block paths. Four neighbors are the default. Eight neighbors
admit a diagonal even between two blocked orthogonal cells. The labeler accepts 1 to 64
gated rounds, with a default of <code>ceil(log2(cellCount)) + 2</code>. If the budget is exhausted,
eligible sources remain wet and known dry cells remain classified. Other eligible cells
have unknown connectivity.</p>
<p>With <code>mode: 'hand'</code>, supply a nonnegative stage in calibrated vertical units above the first
downstream stream, a <code>streams</code> view and exactly one routing input. <code>flowDirections</code> supplies
D8 codes, with ESRI numbering by default. <code>flowFractions</code> supplies eight fractions per cell,
east first and clockwise. Fractional HAND uses the branch-weighted drainage elevation and a
positive branch without a finite drainage reference makes the result unknown. Missing DEM
cells stop either route. The D8 invalid-cell code <code>0xffffffff</code> takes precedence over the
stream flag. An observed stream with unresolved outgoing code <code>0xfffffffe</code> can still provide
the drainage reference. Cell depth is positive where stage exceeds HAND. Routing budgets
range from 1 to 1,024 rounds, with defaults of 32 for D8 and 128 for fractional HAND.
An explicit D8 budget uses a separate pointer snapshot per round. HAND barriers exclude
cells from the screen. Supply barrier-conditioned directions or fractions when barriers
change which stream a cell drains to. The recipe exposes its graph-owned HAND view at
<code>intermediates.heightAboveDrainage</code>.</p>
<p>Use separate packed views for <code>output.wetExtent</code> and <code>output.validity</code> (uint32) and
<code>output.depth</code> (float32), with one row per cell. Known dry cells carry zero extent, zero
depth and validity one. An unknown cell has zero extent, NaN depth and validity zero.
A known wet cell whose depth overflows float32 retains extent one and can connect its
component. Its depth is NaN and validity is zero. A stage that packs to NaN or infinity,
or a negative HAND stage written directly to the buffer, clears validity.</p>
<p>Supply four one-row uint32 status views. <code>converged</code>, <code>iterationCount</code> and
<code>iterationLimitReached</code> describe the component labeler or the drainage trace.
<code>complete</code> is zero for invalid stage, an exhausted iteration budget, integer calibration
failure or depth overflow. Nodata and known missing drainage are documented exclusions
from a complete result. Integer samples are checked for native nodata before rebasing.
An observed sample must be within ±2²⁴ raw units of the representable integer origin closest
to the calibration zero. Centered calibration uses float32 coefficients. Device storage,
dispatch and graph command limits also apply.</p>
<p>For time-varying flow, see <a href="#gputerrainsurfacerunoff">surface runoff</a> and
<a href="#gpurasterinundationrecord">inundation records</a> for arrival, duration and speed.</p>
<p>{/* lens:addTerrainStaticInundationRecipe */}</p>
<h3 id="addterrainstaticinundationrecipe-parameters"><code>addTerrainStaticInundationRecipe</code> parameters</h3>
<ul>
<li>Packer: <code>getGPUTerrainStaticInundationParameterValues(settings, id?)</code>, writes
<code>GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH</code> (1) <code>float32</code> value to use in <code>parameters</code>.
Write the packed word to a <code>GPUParameterBuffer</code> and import its view into the graph.</li>
</ul>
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
<td><code>mode</code></td>
<td><code>GPUTerrainStaticInundationMode</code></td>
<td>Use the same mode as the recipe.</td>
</tr>
<tr>
<td><code>stage</code></td>
<td><code>number</code></td>
<td>Finite absolute stage for connected-stage or finite nonnegative stage for HAND. The value must remain finite when packed to float32.</td>
</tr>
</tbody>
</table>
<h2 id="gputerrainsurfacerunoff">GPUTerrainSurfaceRunoff</h2>
<p>Import <code>GPUTerrainSurfaceRunoff</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it to a
<code>GPUCommandGraph</code>. The contributor advances shallow surface water over a DEM with a staggered
local-inertial scheme. The model omits advective momentum and targets subcritical floodplain flow.
Steep slopes, very low friction and supercritical fronts reduce accuracy. The open boundary and
infiltration rate are simplified model inputs. See the <a href="https://doi.org/10.1016/j.jhydrol.2010.03.027">Bates, Horritt and Fewtrell formulation</a>.</p>
<p>Supply an orthogonal grid and a DEM band with elevations in meters. <code>cellSizeMode: 'uniform'</code>
uses metric affine axes and permits rotation. The <code>'geographic'</code> and <code>'web-mercator'</code> modes
require axis alignment and use WGS84 ground distances and row-dependent areas. A common DEM
calibration offset cancels before conversion to float32. No-data cells are impermeable and are
excluded from storage and forcing totals. Accepted steps clear their depth, remainder and history,
and zero the discharge on faces adjoining them.</p>
<p>Initialize the four persistent, imported <code>float32</code> views before the first encoding. All writable
ports need distinct physical buffers disjoint from read-only inputs. For a grid of width <code>W</code> and
height <code>H</code>, the cell views are row-major with <code>W * H</code> values.</p>
<table>
<thead>
<tr>
<th>State view</th>
<th>Layout and initialization</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>depth</code></td>
<td>Cell depths in meters. Use zero in dry cells.</td>
</tr>
<tr>
<td><code>depthRemainder</code></td>
<td>Signed sub-ulp depth correction in meters. Initialize to zero and retain it with depth across replays or checkpoints.</td>
</tr>
<tr>
<td><code>faceDischarge</code></td>
<td><code>(W + 1) * H</code> column-normal faces, then <code>W * (H + 1)</code> row-normal faces, both row-major in m³/s. Positive values point toward increasing column or row. Initialize to zero for water at rest.</td>
</tr>
<tr>
<td><code>maximumDepth</code></td>
<td>Cell depth history in meters. Initialize to zero or known historical depths.</td>
</tr>
</tbody>
</table>
<p><code>getGPUTerrainSurfaceRunoffFaceCount(W, H)</code> gives the face view length. Add the remainder to the
rounded depth to recover the represented depth at higher precision. Re-encode the same graph to
advance the same buffers. Keep the DEM, geometry and boundary consistent while continuing a run.</p>
<p>Pack <code>parameters</code> with <code>getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode)</code>.
The 10 <code>float32</code> values can be updated through a <code>GPUParameterBuffer</code> between encodings. Defaults
are <code>timeStep: 1</code> second, <code>courantFactor: 0.5</code>, <code>dryDepth: 1e-5</code> meters, <code>manningRoughness: 0.03</code>
s/m^(1/3), and zero <code>rainfallRate</code> and <code>infiltrationRate</code> (m/s). Aligned <code>rainfall</code>, <code>roughness</code>
and <code>infiltration</code> bands override the corresponding scalar at valid nonnegative calibrated
samples. Infiltration is capped by local water plus rain early in each step.</p>
<p>The default <code>'closed'</code> boundary keeps external discharge zero. <code>'open'</code> uses an outward-only
flux to a dry exterior at the local bed with a half-cell normal distance. Row-normal face widths
in geographic and Web Mercator modes use the face latitude and go to zero at a geographic pole.
Each step uses one flux per face and limits the outgoing volume to the donor's available water.</p>
<p>The CFL bound is <code>courantFactor / sqrt(g * hMax * (dxMin^-2 + dyMin^-2))</code>, where <code>hMax</code> is the
maximum active depth at the start of the step and <code>dxMin</code>, <code>dyMin</code> are the minimum ground spacings.
The default <code>'adaptive'</code> time stepping caps the requested duration at this bound. An entirely
dry grid uses the requested duration. <code>'fixed'</code> refuses a step above the bound. A refused step or
numerical failure preserves the last accepted state. A zero-step encoding publishes diagnostics
with the supplied state unchanged.</p>
<p><code>output.velocityMagnitude</code> is a packed <code>float32</code> cell view in m/s and <code>output.validity</code> is a
<code>uint32</code> mask for usable cell depths and speeds. The scalar <code>uint32</code> status views are <code>complete</code>
(all requested steps accepted and results usable), <code>validity</code> (usable controls, active state, speeds
and ledger), <code>iterationCount</code> (accepted steps), <code>cflExceeded</code> (fixed-step refusal) and
<code>approximation</code> (always one). The scalar <code>float32</code> <code>simulatedTime</code> and <code>lastTimeStep</code> are in seconds.</p>
<p><code>status.massBalance</code> reports <code>initialStorage</code>, <code>rainIn</code>, <code>infiltrationLoss</code>, <code>outflow</code>, <code>stored</code>
and <code>residual</code> in one-row <code>float32</code> views in m³. Each encoding starts a new ledger. The residual
is <code>stored − initialStorage − rainIn + infiltrationLoss + outflow</code>, evaluated as a sum of cell
imbalances before rounding the independent domain storage totals.</p>
<p>The contributor accepts up to 16,777,216 cells and 256 steps per encoding. Device dispatch and
storage limits can reduce the usable size. The largest solver binding that scales with cell count
uses 16 bytes per cell. Discharge storage uses four bytes per face.</p>
<p>{/* lens:GPUTerrainSurfaceRunoff */}</p>
<p>{/* parameters: GPUTerrainSurfaceRunoff generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainsurfacerunoff-parameters"><code>GPUTerrainSurfaceRunoff</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainSurfaceRunoff</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSurfaceRunoffParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed step or upper bound on an adaptive step, in seconds. Defaults to 1.</td>
</tr>
<tr>
<td><code>courantFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Safety factor for the two-axis CFL bound, in (0, 1]. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>rainfallRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar precipitation rate in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>manningRoughness</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar Manning coefficient in s/m^(1/3). Defaults to 0.03. Zero disables drag.</td>
</tr>
<tr>
<td><code>infiltrationRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar infiltration capacity in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth at or below which a face does not carry flow, in meters. Defaults to 1e-5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="runoff-scenario-workspace">Runoff scenario workspace</h2>
<p>Both adapters use a <code>GPUTerrainRunoffScenarioLevel</code> for each resolution. Supply an orthogonal
pixel-area DEM with at most 65,536 cells and a fixed float32 time step in seconds. Declared CRS
metadata must establish metre units on both Cartesian axes, with one metre per coordinate unit.
A grid without CRS metadata is treated as a caller-declared local metre grid. Supply one to four
observations with strictly increasing absolute step counts from 1 to 256. Device storage and
dispatch limits can reduce the usable grid size. The sum of all declared work must fit the
shared 32,768 command node budget.</p>
<p>Pack each <code>parameterTemplate</code> with <code>getGPUTerrainSurfaceRunoffParameterValues</code> for its grid and
provide a separate writable <code>parameters</code> view. The adapter sets the fixed step and scalar rain
and uses the native grid geometry, friction, infiltration and CFL controls. Pack the common
rainfall into two float32 words with <code>getGPUTerrainRunoffForcingParameterValues</code>. Each path uses a
single spatially and temporally constant rate in m/s, equal to <code>rainfallRate + rainfallRateRange × U</code>
for the path's counter-based uniform draw <code>U</code>. A zero range gives deterministic rainfall. The
caller supplies the DEM resampling, appropriate active footprints, masks and boundary.</p>
<p>Each observation restarts from dry at time zero. Supply separate caller-owned buffers for
depth, depth remainder, face discharge, maximum depth, velocity, validity and the native time,
status and mass balance views at each observation. The adapter resets the four state fields and
writes the solver result directly into those views. If a late step fails the CFL check, the
last accepted state and cumulative ledger stay in place. The native local-inertial solver
targets shallow, subcritical flow and omits advective momentum.</p>
<h2 id="creategputerrainrunoffcmaesmodel"><code>createGPUTerrainRunoffCMAESModel</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>. Pass
<code>createGPUTerrainRunoffCMAESModel(bindScenario, forcingSeed, id)</code> as <code>addModelNodes</code> to
<code>GPUEnsembleCMAES</code> or <code>GPUEnsembleCMAESBatch</code>. The binder supplies the scenario level, packed forcing,
and one observed stored volume in m³ per observation on the graph it receives. The optional uint32
<code>forcingSeed</code> defaults to zero. The optional <code>id</code> names the model's nodes and scratch. Score buffer
IDs and slice byte offsets distinguish disjoint score slices, including batches that use the
default model namespace. Give batches on a shared graph distinct batch IDs and independent workspaces.</p>
<p>Each candidate's one parameter multiplies the same rainfall draw. Every candidate and generation
uses the same forcing key. Keep workspace inputs, forcing and observations fixed throughout
the search so incumbent and target scores use the same scenario. Scores are mean squared volume
errors in m⁶. A negative or nonfinite multiplier, an unusable observation or a failed forward run
publishes a nonfinite score. The workspace retains the native state and ledger of the final candidate
at each observation. Set <code>maximumModelCommandNodes</code> to cover one parameter pass per candidate plus
each observation's reset, forward solve and score update. The hosted optimizer uses one population
score readback per generation.</p>
<p>Computation lens coverage is pending (GN-DIFF-02).</p>
<h2 id="gputerrainrunoffmultilevelmontecarlo"><code>GPUTerrainRunoffMultilevelMonteCarlo</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code> and add the producer with <code>graph.add</code>.
Supply two levels on a common CRS and outer footprint, with the same boundary and an integer
refinement factor of at least two in both axes. Affine origins must match exactly. Scaled affine
coefficients may differ by twice binary64 epsilon times their larger magnitude. At both levels
each observation's absolute step count times the float32 time step must give exactly the same
physical time. The adapter checks band ownership and device limits for both levels before
declaring runoff paths.</p>
<p>The scalar response is the native stored volume in m³ at the last observation. Both levels of a
pair share the Philox key <code>(seed, scenarioOffset + 2 × term + phase, path, 0, 0)</code>. The multilevel
route estimates the coarse mean plus the mean fine-minus-coarse correction. The two-fidelity
control variate needs the caller-supplied exact coarse mean. Set <code>pilotSampleCount</code> and
<code>maximumSampleCount</code> independently from 2 to 8 paths per term.</p>
<p>Supply a float32 <code>output.responses</code> table of <code>8 × stride</code> rows, where
<code>stride = max(pilotSampleCount, maximumSampleCount)</code>. A response is written at
<code>((scenario &#x26; 3) × 2 + level) × stride + path</code>, with coarse level 0, fine level 1,
pilot phase 0 and production phase 1. Unused rows are unspecified. Failed paths give nonfinite
responses and pass through the estimator's validity and invalid-count logic. Each level retains
the native state and ledger for its last path at every observation.</p>
<p>The estimator uses a prefix of the eager production responses and reports its consumed cost
in <code>estimatedCost</code>. The one-row float32 <code>eagerForwardCost</code> counts all attempted forward
evaluations, including failures and unused paths. With <code>N = pilotSampleCount + maximumSampleCount</code>,
the eager cost is <code>N × (2 × coarseCost + fineCost)</code> for multilevel or
<code>N × (coarseCost + fineCost)</code> for control variates. Both use caller-supplied costs per full level
evaluation, excluding submission overhead. Unusable cost words produce NaN in the eager cost.
Estimated MSE describes sampling error about the finest supplied model. Pilot noise, path caps
and float32 moments limit the usable precision and response range.</p>
<p>Use separate buffers for the response table, eager cost and runoff workspaces. Estimator
publications may share a buffer when the estimator accepts the disjoint aligned ranges.</p>
<p>Computation lens coverage is pending (GN-MF-01).</p>
<p>{/* lens:GPUTerrainRunoffMultilevelMonteCarlo */}</p>
<p>{/* parameters: GPUTerrainRunoffMultilevelMonteCarlo generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainrunoffmultilevelmontecarlo-parameters"><code>GPUTerrainRunoffMultilevelMonteCarlo</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainRunoffMultilevelMonteCarlo</code>.</p>
<ul>
<li>Packer: <code>getGPUMultilevelMonteCarloParameterValues(options)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li>Import <code>getGPUMultilevelMonteCarloParameterValues</code> from <code>@luma-contributors/analysis/analysis-core</code>.</li>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUTerrainRunoffForcingParameterValues(options)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>forcing</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMultilevelMonteCarloParameterValues</code>:</p>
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
<td><code>scenarioOffset</code> (optional)</td>
<td><code>number</code></td>
<td>First scenario address in the shared counter stream. Defaults to zero.</td>
</tr>
<tr>
<td><code>targetMSE</code></td>
<td><code>number</code></td>
<td>Requested sampling MSE relative to the expectation of the finest supplied model.</td>
</tr>
<tr>
<td><code>costs</code></td>
<td><code>readonly number[]</code></td>
<td>Positive costs of one forward evaluation, ordered from coarsest to finest.</td>
</tr>
<tr>
<td><code>coarseMean</code> (optional)</td>
<td><code>number</code></td>
<td>Exact expectation of the coarse model. Required for the control-variate method.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUTerrainRunoffForcingParameterValues</code>:</p>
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
<td><code>rainfallRate</code></td>
<td><code>number</code></td>
<td>Lower endpoint of the spatially uniform rainfall draw, in m/s.</td>
</tr>
<tr>
<td><code>rainfallRateRange</code> (optional)</td>
<td><code>number</code></td>
<td>Width of the uniform rainfall draw, in m/s. Zero makes rainfall deterministic.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainrunoffensemble"><code>GPUTerrainRunoffEnsemble</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code> and add the producer with
<code>graph.add(new GPUTerrainRunoffEnsemble(props))</code>. All worlds share a read-only buffer DEM, an
orthogonal raster grid, a cell size mode, boundary and step budget. Choose <code>solver: 'surface'</code>
(the default) for local-inertial runoff or <code>solver: 'shallow-water'</code> for the native
MUSCL–Hancock/HLLC solver. See the native <a href="#gputerrainsurfacerunoff">surface</a> and
<a href="#gputerrainshallowwaterrunoff">shallow-water</a> sections for solver assumptions and state layouts.</p>
<p>Allocate distinct storage buffers for each world's <code>parameters</code>, persistent <code>state</code> and <code>output</code>
views. Bind the full native outputs, including cell validity, velocity, time, status and the mass
ledger. Use tight packed views at byte zero for the rebound elevation, optional elevation validity
and world ports. Each summary destination also requires a distinct, packed storage buffer.
Pack <code>worlds[].parameters</code> with <code>getGPUTerrainSurfaceRunoffParameterValues</code>. The adapter takes the
four geometry words from the declared grid and cell size mode, and reads each world's scalar
rainfall, roughness, infiltration and time controls from its native record without modifying it.</p>
<p>The native kernels resume from each world's accepted checkpoint and publish native status, time
and ledger words directly. Native terrain preparation runs on each world advance. The grid and
bindings are fixed when compiling. Update the contents of the terrain, forcing and threshold views
between encodings. Adaptive worlds can advance different amounts of simulated time. Use each
world's native time outputs and the requested step settings when comparing endpoints. Destroy
compiled graphs before calling the contributor's <code>destroy()</code>. Call <code>destroy()</code> after a failed
compilation to retry pending resource disposals.</p>
<p>The resident fold uses a one-row float32 <code>depthThreshold</code> in meters and two uint32 scratch words
per cell. A world votes at a cell only if its native <code>complete</code> word is 1 and the cell is valid
with finite, nonnegative depth. Dry valid cells count. The numerator counts strict exceedances
using the sign of the compensated depth-minus-threshold difference, including corrections that
would round to equality if added to the depth in float32.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validCount</code></td>
<td>Per-cell uint32 denominator. Preserved even if the threshold is unusable.</td>
</tr>
<tr>
<td><code>exceedanceProbability</code></td>
<td>Per-cell float32 numerator divided by <code>validCount</code>. NaN for a zero denominator or a nonfinite or negative threshold.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Per-cell uint32 flag set when the denominator is nonzero and the threshold is usable.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One-row uint32 flag for a usable threshold and completion of every requested world.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>One-row uint32 count of worlds with incomplete native status.</td>
</tr>
</tbody>
</table>
<p>Use 1–128 worlds, subject to the 32,768 expanded command budget and device storage binding and
dispatch limits. Native bounds include at most 16,777,216 cells and 0–256 requested steps per
encoding. For shallow water, <code>maximumIterations</code> allows 0–264 trials and <code>maximumRetries</code> allows
0–8 adaptive retries. Fixed stepping permits zero retries. The adapter accepts scalar forcing.
The reported fraction describes the supplied, accepted worlds at each cell.</p>
<p>Computation lens coverage is pending (GN-TWIN-01).</p>
<p>{/* lens:GPUTerrainRunoffEnsemble */}</p>
<p>{/* parameters: GPUTerrainRunoffEnsemble generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainrunoffensemble-parameters"><code>GPUTerrainRunoffEnsemble</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainRunoffEnsemble</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainRunoffEnsembleParameterValues(depthThreshold)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>depthThreshold</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li>Input port: <code>worlds</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSurfaceRunoffParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed step or upper bound on an adaptive step, in seconds. Defaults to 1.</td>
</tr>
<tr>
<td><code>courantFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Safety factor for the two-axis CFL bound, in (0, 1]. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>rainfallRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar precipitation rate in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>manningRoughness</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar Manning coefficient in s/m^(1/3). Defaults to 0.03. Zero disables drag.</td>
</tr>
<tr>
<td><code>infiltrationRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar infiltration capacity in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth at or below which a face does not carry flow, in meters. Defaults to 1e-5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainshallowwaterrunoff">GPUTerrainShallowWaterRunoff</h2>
<p>Import <code>GPUTerrainShallowWaterRunoff</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it with
<code>graph.add(new GPUTerrainShallowWaterRunoff(props))</code>. Tier B advances the depth-averaged
shallow-water equations with a bounded MUSCL–Hancock predictor, hydrostatic reconstruction and an
HLLC flux with a tangential contact. Rainfall, infiltration and Manning drag are applied after
transport. Infiltration removes at most the locally available water.</p>
<p>Supply an orthogonal raster grid, aligned elevation and the shared runoff parameter buffer.
Optional aligned <code>rainfall</code>, <code>roughness</code> and <code>infiltration</code> bands use the same validity and scalar
fallback rules as <a href="#gputerrainsurfacerunoff">Tier A runoff</a>. Grid geometry, bands and graph view
bindings are fixed at construction. The contents of the parameter buffer and bands can change on
replay.</p>
<p>Initialize and retain the four persistent Tier A state views and the new packed <code>float32x2</code>
<code>state.momentum</code> view. Momentum stores depth times velocity in m²/s, along increasing columns and
rows. Initialize still water with zero momentum and zero face discharge. Preserve the depth
remainder and maximum depth across encodings. Supply distinct physical buffers for all writable
state and output views, disjoint from read-only inputs.</p>
<p><code>state.faceDischarge</code> stores the last accepted volumetric flux in m³/s in the Tier A column-face
then row-face layout. Momentum is initialized from <code>state.momentum</code>. An accepted step overwrites
all face words. If no step is accepted, the incoming face words are retained and checked for
finiteness before the checkpoint is certified. A tracer handoff uses the last accepted discharge,
the matching pre-step depth and the accepted duration for one physical step. A multi-step
encoding exposes only the final accepted flux.</p>
<p>Closed walls are the default. Masked and nonfinite DEM cells are impermeable. An open outer face
solves against dry exterior at the local bed and allows only outward water flux. The solver uses
a piecewise constant float32 bed and omits a common DEM offset. Supply elevations relative to a
local datum when small relief matters. Geographic and Web Mercator modes use local ground measures
and omit curvature forces. A face conducts only when at least one hydrostatically cut depth
exceeds <code>dryDepth</code>. Positive cut depths on conducting faces retain their uncut wet-edge velocity.
A dry cell, active dry cardinal neighbor or inadmissible predictor triggers first-order states
on all four edges, including the transverse predictor.</p>
<p>Adaptive timing is the default. Each physical step starts from the lesser of the requested
duration and an accepted-state CFL estimate. The trial CFL check uses the maximum face signal
speeds on each axis weighted by face width over cell area. A trial also checks nonnegative finite
depth, usable momentum, finite elapsed time and a finite water ledger. A refused trial is discarded
before publication and can be retried at half the duration. Fixed timing uses the requested
duration and stops at the first refusal.</p>
<p><code>stepCount</code> requests 0 to 256 accepted physical steps. <code>maximumIterations</code> caps total trials at
264 and defaults to <code>stepCount + maximumRetries</code> when the requested count is positive. A zero-step
encoding publishes diagnostics and preserves the persistent state. <code>maximumRetries</code> permits up to
eight halvings per physical step in adaptive mode and defaults to eight. Fixed mode allows zero
retries.</p>
<p>The cell outputs are packed <code>float32</code> velocity magnitude in m/s and <code>uint32</code> validity. Status
views are one-row outputs. Each encoding starts a new time and volume ledger and accumulates
only accepted steps.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code>, <code>converged</code></td>
<td>All requested steps were accepted and the checkpoint is usable.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>Numerical shallow-water solution.</td>
</tr>
<tr>
<td><code>iterationCount</code>, <code>rejectionCount</code></td>
<td>Accepted steps and refused trials. Their sum counts attempts.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code>, <code>retryLimitReached</code></td>
<td>Attempt budget reached with a usable state, or adaptive retries exhausted for the final attempted physical step, respectively.</td>
</tr>
<tr>
<td><code>minimumDurationReached</code></td>
<td>Adaptive time selection or an otherwise permitted retry needs a duration below the smallest positive normal float32. The accepted checkpoint is preserved.</td>
</tr>
<tr>
<td><code>cflExceeded</code>, <code>validity</code></td>
<td>Terminal CFL refusal and independent accepted-checkpoint validity, respectively.</td>
</tr>
<tr>
<td><code>simulatedTime</code>, <code>lastTimeStep</code></td>
<td>Accepted elapsed time and final accepted duration in seconds, both zero if no step was accepted.</td>
</tr>
<tr>
<td><code>massBalance</code></td>
<td>Initial storage, rain, infiltration loss, outflow, final storage and residual in m³. The residual sums cell imbalances before rounding independent domain totals.</td>
</tr>
</tbody>
</table>
<p>The nominal cell limit is 16,777,216. Device storage and dispatch limits can lower it. Predictor
scratch uses 64 bytes per cell, trial face scratch uses 20 bytes per face and retained-face
validation uses 4 bytes per face before reduction scratch.</p>
<p>References include <a href="https://doi.org/10.1137/S1064827503431090">hydrostatic reconstruction</a>,
<a href="https://gmd.copernicus.org/articles/15/6085/2022/#appendix-a">shallow-water HLLC fluxes and balancing</a>
and <a href="https://arxiv.org/abs/1110.0288">analytical shallow-water cases</a>.</p>
<p>{/* lens:GPUTerrainShallowWaterRunoff */}</p>
<p>{/* parameters: GPUTerrainShallowWaterRunoff generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainshallowwaterrunoff-parameters"><code>GPUTerrainShallowWaterRunoff</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainShallowWaterRunoff</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainSurfaceRunoffParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSurfaceRunoffParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed step or upper bound on an adaptive step, in seconds. Defaults to 1.</td>
</tr>
<tr>
<td><code>courantFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Safety factor for the two-axis CFL bound, in (0, 1]. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>rainfallRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar precipitation rate in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>manningRoughness</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar Manning coefficient in s/m^(1/3). Defaults to 0.03. Zero disables drag.</td>
</tr>
<tr>
<td><code>infiltrationRate</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar infiltration capacity in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth at or below which a face does not carry flow, in meters. Defaults to 1e-5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastertracertransport">GPURasterTracerTransport</h2>
<p>Import <code>GPURasterTracerTransport</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add the
producer with <code>graph.add(producer)</code>. Supply an orthogonal raster grid, a packed <code>float32</code>
water-depth band in meters, and packed <code>float32</code> tracer mass per unit ground area. Initialize
mass as depth × concentration. The depth band accepts a validity mask, calibration and a raw
no-data sentinel. Uniform cell sizes use metric affine axes. Geographic and Web Mercator modes
require an axis-aligned grid and use row-dependent ground areas and face widths. Cell and face
order follow the input affine.</p>
<p>Supply <code>(W + 1) * H</code> column-normal discharges as <code>faceDischargeX</code> and <code>W * (H + 1)</code> row-normal
discharges as <code>faceDischargeY</code>. Both are row-major <code>float32</code> views in m³/s. Positive flow points
toward increasing column or row. To borrow <code>GPUTerrainSurfaceRunoff.state.faceDischarge</code>, create
two read-only graph views on its buffer. Start the second view at the original byte offset plus
<code>4 * (W + 1) * H</code>.</p>
<p>Use <code>carrier: 'continuity'</code> with the depth snapshot from before one accepted runoff step, its
accepted face discharges, and its duration. The tracer advances water depth by face-volume
balance at every stage and computes concentration from that stage's depth. Flux-only
redistribution preserves constant concentration with compatible boundary data. Snapshot the
pre-step depth separately if runoff updates depth in place. A multi-step batch's final discharge
describes its last accepted step. Supply separate tracer forcing for rainfall and infiltration.
The default <code>carrier: 'fixed-depth'</code> uses the supplied depth throughout the interval. Divergent
discharge in this mode can change concentration as tracer mass moves.</p>
<p>Pack the settings and frame geometry with
<code>getGPURasterTracerTransportParameterValues(settings, grid, cellSizeMode)</code> into a 12-row <code>float32</code>
<code>GPUParameterBuffer</code>. Flux evaluation limits concentration to <code>[0, maximumConcentration]</code>.
<code>boundViolationCount</code> counts final wet-cell concentrations beyond either bound by more than
<code>boundTolerance</code>.</p>
<p>Upwind advection is the default. <code>scheme: 'muscl'</code> uses minmod face reconstruction and SSP RK2.
Diffusive face flux uses the smaller wet depth, diffusivity and the face-width-to-distance
ratio. The GPU computes a stable duration from local water volumes and outgoing advection and
diffusion coefficients, then takes the domain minimum with a combined Courant limit of <code>0.98</code>.
MUSCL weights outgoing advection by 1.5 to allow for face reconstruction.
For four wet neighbors with constant depth and square cells at rest, <code>D Δt / Δx² ≤ 0.245</code>.
Continuity uses the minimum eligible wet depth over the requested interval to bound the work and
rejects an interval that would produce a negative final depth beyond float32 rounding. Near-drying
cells can require a shorter interval or a larger iteration budget.</p>
<p>If the budget covers the interval, substeps divide it evenly. Otherwise the operation advances
by the stable duration per substep and publishes the elapsed prefix. <code>maximumIterations: 0</code>
publishes a checkpoint. <code>maximumIterations</code> permits up to 256 substeps with two graph nodes per
declared substep. A grid may hold up to 4,194,304 cells, subject to the device's storage limits.</p>
<p>Each accepted substep applies exponential reaction after transport at the updated wet depth,
using <code>decayRate + settlingVelocity / depth</code> as the reaction rate. The sequential splitting is
first order when transport and reaction interact. Dry cells can receive advected mass and retain
stored mass subject to decay. They have no concentration, outgoing tracer, diffusion or settling.
No-data cells preserve stored mass and close their faces. The default closed perimeter is
impermeable. An open perimeter allows advective inflow and outflow with zero diffusive flux.
Open inflow extrapolates the adjacent wet concentration unless <code>inflowConcentration</code> is supplied.
The gross boundary ledger uses concentrations from each substep's transport stages.</p>
<p><code>boundary: 'periodic'</code> requires <code>cellSizeMode: 'uniform'</code>. Keep the same face view shapes.
Column zero and row zero supply the shared seam discharges. The far-edge copies do not
participate in the update. Advection and diffusion use neighboring cells across the seams,
and seam transfers contribute zero domain-exterior inflow and outflow. Use this mode with
the depth, validity and face discharges from
<a href="/luma-contributors/docs/api/gpu-raster/terrain-wind#gpurasterterrainwind"><code>GPURasterTerrainWind</code></a> on the same grid.</p>
<p><code>output.mass</code>, <code>output.concentration</code> and <code>output.validity</code> are caller-owned views with <code>W * H</code>
rows. Wet-cell concentration is NaN where its validity word is zero. Keep outputs distinct from
inputs. Output fields must use disjoint logical ranges, and fields written in the same dispatch
also require disjoint aligned binding ranges. <code>status.complete</code> and <code>status.simulatedTime</code> can
occupy consecutive words of one buffer. Replay starts from the current input mass. To feed the
result forward, swap the input and output views for the next interval or schedule a separate copy.</p>
<p><code>output.status</code> has one-row <code>uint32</code> views for <code>validity</code>, <code>approximation</code>, <code>complete</code>,
<code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>boundViolationCount</code>. <code>converged</code>
means the requested time interval finished with usable arithmetic. <code>complete</code> also requires zero
out-of-tolerance concentration violations. <code>approximation</code> is one for this numerical scheme. The
one-row <code>float32</code> <code>simulatedTime</code> reports seconds advanced. Invalid controls, active discharges or
initial values prevent advancement and produce a diagnostic checkpoint. The checkpoint replaces
nonfinite input mass with zero, and missing depth is supported as no data. Check the scalar
<code>status.validity</code> before consuming the result.</p>
<p><code>status.massBalance</code> contains one <code>float32</code> row each for <code>initialMass</code>, <code>totalMass</code>, <code>inflow</code>,
<code>outflow</code>, <code>reactionLoss</code> and <code>residual</code>, in tracer mass units. The residual is equivalent to
<code>totalMass + outflow + reactionLoss − inflow − initialMass</code>, evaluated as a sum of local
imbalances. A per-cell low word retains mass changes between substeps so repeated changes below
the stored mass's float32 precision contribute to the final mass and residual.</p>
<p>The GPU tests check transport against an analytic advection–diffusion Gaussian, a rotating cone
and exponential settling in still water. Computation lens coverage is pending.</p>
<p>{/* lens:GPURasterTracerTransport */}</p>
<p>{/* parameters: GPURasterTracerTransport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastertracertransport-parameters"><code>GPURasterTracerTransport</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPURasterTracerTransport</code>.</p>
<ul>
<li>Packer: <code>getGPURasterTracerTransportParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterTracerTransportParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Requested duration in seconds. Defaults to 1.</td>
</tr>
<tr>
<td><code>diffusivity</code> (optional)</td>
<td><code>number</code></td>
<td>Horizontal diffusivity in m²/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>decayRate</code> (optional)</td>
<td><code>number</code></td>
<td>First-order decay rate in s⁻¹. Defaults to 0.</td>
</tr>
<tr>
<td><code>settlingVelocity</code> (optional)</td>
<td><code>number</code></td>
<td>Settling velocity in m/s. Defaults to 0.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>A cell is wet only above this water depth in meters. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>maximumConcentration</code> (optional)</td>
<td><code>number</code></td>
<td>Upper concentration for flux evaluation and bound diagnostics. Defaults to the float32 maximum.</td>
</tr>
<tr>
<td><code>boundTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute concentration tolerance for bound diagnostics. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>inflowConcentration</code> (optional)</td>
<td><code>number</code></td>
<td>Optional prescribed concentration on open inflow. Defaults to using interior concentration.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterinundationrecord">GPURasterInundationRecord</h2>
<p>Import <code>GPURasterInundationRecord</code> from <code>@luma-contributors/analysis/gpu-terrain</code>. Supply packed
float32 buffer bands for <code>depth</code> (m) and <code>velocityMagnitude</code> (m/s) on the same raster grid. Each
band can have its own uint32 validity mask, raw no-data sentinel, scale and offset. Every plane
follows the input affine's row order.</p>
<p>For a grid of N cells, supply three distinct persistent buffers.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.statistics</code></td>
<td>Six float32 planes of N cells each. In order, they hold maximum depth, duration in seconds, peak speed, peak momentum flux per unit density, peak hazard rating, and the duration rounding remainder. Preserve the remainder when checkpointing.</td>
</tr>
<tr>
<td><code>output.steps</code></td>
<td>Two uint32 planes of N cells each for first arrival step and duration steps, in that order.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One uint32 word per cell. Its bits describe the latest sample.</td>
</tr>
</tbody>
</table>
<p>Initialize the buffers with <code>graph.add(GPURasterInundationRecord.getResetCommandNodes(graph, output))</code>.
If using a separate reset graph, import the same physical buffers there. Reset sets first arrival
to <code>GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED</code> (4,294,967,295) and clears the other planes.
Add the contributor with <code>graph.add(record)</code>. Call <code>record.getOutputViews(graph)</code> to borrow the eight
named result views without copying.</p>
<p>Pack the five uint32 parameter words with <code>getGPURasterInundationRecordParameterValues(settings)</code>.
Submit accepted post-step samples once each in increasing <code>stepIndex</code> order, from 0 through
4,294,967,294. Each <code>timeStepSeconds</code> must be positive normal float32. The first arrival is the
first sample strictly above <code>wetDepthThreshold</code>, which defaults to zero. Duration counts each
sample strictly above <code>durationDepthThreshold</code> and adds that sample's interval in seconds. Both
thresholds are nonnegative finite float32, and the duration threshold defaults to the wet threshold.
Keep both thresholds and the <code>debrisFactor</code> (0 to 1, default 0) fixed within a record.</p>
<p>Usable depth updates maximum depth, arrival and duration even when speed is unavailable. With
positive depth and usable speed, the contributor computes momentum flux per unit density as
depth × speed² and applies the <a href="https://assets.publishing.service.gov.uk/media/602d040fd3bf7f721a23a993/Flood_risk_assessment_guidance_for_new_development_-_phase_2_technical_report_Full_Documentation_and_Tools.pdf#page=195">Environment Agency hazard equation</a>,
depth × (speed + 0.5) + debris factor. A usable dry sample contributes zero to all three peaks.
Arrival and duration have the resolution of the supplied samples.</p>
<table>
<thead>
<tr>
<th><code>GPU_RASTER_INUNDATION_RECORD_VALIDITY</code> flag</th>
<th>Latest-step evidence</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>depth</code> (1)</td>
<td>Depth was usable for maximum depth and arrival.</td>
</tr>
<tr>
<td><code>duration</code> (2)</td>
<td>The duration update was accepted, including a valid sample at or below the threshold.</td>
</tr>
<tr>
<td><code>peakSpeed</code> (4)</td>
<td>Depth and speed were usable for the speed peak.</td>
</tr>
<tr>
<td><code>peakMomentumFlux</code> (8)</td>
<td>The sample was usable and its momentum flux fit the output range.</td>
</tr>
<tr>
<td><code>peakHazardRating</code> (16)</td>
<td>The sample was usable and its hazard rating fit the output range.</td>
</tr>
</tbody>
</table>
<p>Invalid depth or controls clear all bits. An unrepresentable update preserves that field's history
and clears its bit. Duration accumulates with a separate float32 remainder to retain sub-ulp
intervals within the helper's subnormal limits. The reset and step each use one dispatch, without
scratch allocation or atomics. The step uses at most eight storage bindings. Capacity is at most
268,435,455 cells and is further bounded by the device's storage binding, buffer and dispatch limits.
The statistics buffer uses 24 bytes per cell.</p>
<p>To record each accepted <code>GPUTerrainSurfaceRunoff</code> step, encode runoff one step at a time. Use its
<code>state.depth</code> and <code>output.velocityMagnitude</code> as bands with <code>output.validity</code> on both. Check
<code>complete</code> and <code>iterationCount</code> on the caller side, then pack the reported <code>lastTimeStep</code> as the
interval. This uses the published depth plane. Multi-step runoff batches expose the final state.</p>
<p>{/* lens:GPURasterInundationRecord */}</p>
<p>{/* parameters: GPURasterInundationRecord generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterinundationrecord-parameters"><code>GPURasterInundationRecord</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPURasterInundationRecord</code>.</p>
<ul>
<li>Packer: <code>getGPURasterInundationRecordParameterValues({   stepIndex,   timeStepSeconds,   wetDepthThreshold = 0,   durationDepthThreshold = wetDepthThreshold,   debrisFactor = 0 }, id?)</code>, writes <code>GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.
<ul>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterInundationRecordParameterValues({     stepIndex,     timeStepSeconds,     wetDepthThreshold = 0,     durationDepthThreshold = wetDepthThreshold,     debrisFactor = 0   }, id?)</code>:</p>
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
<td><code>stepIndex</code></td>
<td><code>number</code></td>
<td>Zero-based label in [0, 4294967294]. Submit steps once each in increasing order.</td>
</tr>
<tr>
<td><code>timeStepSeconds</code></td>
<td><code>number</code></td>
<td>Seconds represented by this sample, positive normal float32.</td>
</tr>
<tr>
<td><code>wetDepthThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Arrival requires strictly greater depth in meters. Defaults to zero.</td>
</tr>
<tr>
<td><code>durationDepthThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Duration requires strictly greater depth in meters. Defaults to wetDepthThreshold.</td>
</tr>
<tr>
<td><code>debrisFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Additive Environment Agency hazard score in [0, 1]. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainhydraulicerosion">GPUTerrainHydraulicErosion</h2>
<p>Import <code>GPUTerrainHydraulicErosion</code> from <code>@luma-contributors/analysis/gpu-terrain</code>.
Initialize the packed row-major buffers and add the contributor to a
<code>GPUCommandGraph</code> with <code>graph.add(new GPUTerrainHydraulicErosion(props))</code>. Use a writable,
unscaled float32 <code>GPURasterBufferBand</code> for <code>output.elevation</code>. Supply a uint32 band validity
mask with one word per cell when the DEM uses finite no-data values. Masked or nonfinite
elevations are closed walls and the corresponding state cells are untouched.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>elevation.storage.values</code></td>
<td>One float32 per cell, height in meters</td>
</tr>
<tr>
<td><code>waterDepth</code></td>
<td>One float32 per cell, finite and nonnegative on active cells</td>
</tr>
<tr>
<td><code>sediment</code></td>
<td>One float32 per cell, finite nonnegative suspended material as equivalent bed depth in meters</td>
</tr>
<tr>
<td><code>outflowFlux</code></td>
<td>Four consecutive float32 discharges per cell in m³/s, in order of increasing column, increasing row, decreasing column, and decreasing row. The grid affine gives their world directions.</td>
</tr>
<tr>
<td><code>velocity</code></td>
<td>Two consecutive float32 values per cell along increasing columns and rows, in m/s</td>
</tr>
<tr>
<td><code>status</code></td>
<td>Distinct one-row uint32 status words and one-row float32 material volumes</td>
</tr>
</tbody>
</table>
<p>Use distinct physical buffers for the writable views, disjoint from parameters and validity.
Seed water and sediment with zero for a dry initial state. Set flux and velocity to zero at rest.
An accepted step updates the velocity from the two face fluxes per axis and mean water depth.
Keep the geometry and mask fixed when replaying the graph to continue the same physical
simulation. Pack the affine and settings with <code>getGPUTerrainHydraulicErosionParameterValues</code> and
upload them to a float32 <code>GPUParameterBuffer</code> to tune controls between runs. The grid shape,
<code>cellSizeMode</code>, <code>boundary</code>, <code>thermalErosion</code> and <code>stepCount</code> are fixed at construction.
The raster affine determines orientation and spacing. Use orthogonal axes in
<code>uniform</code> mode and axis-aligned axes for <code>geographic</code> or <code>web-mercator</code> ground
distances. The default closed boundary holds water and sediment inside the grid.
An open boundary allows outward-only drainage to dry exterior at the local bed.</p>
<p>The hydraulic stage adds uniform rain and limits accelerated outflow to each donor's water
volume. It stores retained water before adding incoming depths. Material then exchanges according
to local bed slope and speed. Separate dissolution and deposition rates interpolate suspended
depth toward capacity. The change in bed elevation is <code>(suspendedDepth - capacity) * relaxation</code>.
Suspension rounds independently during the update toward capacity. Full relaxation stores the
capacity directly. Evaporation multiplies water depth by <code>max(0, 1 - evaporationRate * timeStep)</code>.
Sediment follows the pre-evaporation velocity and is distributed bilinearly to reachable cells.
The remap retains bilinear shares blocked by walls. When more than half of a donor's available
water leaves, the model progressively routes sediment through the interior pipe faces. Each
interior face receives a fraction of suspended sediment equal to its share of available water
times a blend weight. The weight rises linearly from zero at half discharge to one at full
discharge. Any sediment left after interior face transport and exterior export is remapped
bilinearly. With open boundaries,
the fraction of a donor's available water that drains outward carries the same fraction of its
suspended sediment. Thermal relaxation transfers bed volume down reachable edges whose slope
exceeds the talus angle.</p>
<table>
<thead>
<tr>
<th>Control</th>
<th>Default</th>
<th>Accepted range and units</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>timeStep</code></td>
<td>0.05</td>
<td>1e-6 to 60 seconds</td>
</tr>
<tr>
<td><code>rainfallRate</code></td>
<td>0</td>
<td>0 to 10 m/s</td>
</tr>
<tr>
<td><code>pipeArea</code></td>
<td>1</td>
<td>0 to 1e6 m²</td>
</tr>
<tr>
<td><code>sedimentCapacity</code> (Kc)</td>
<td>1</td>
<td>0 to 1000 seconds</td>
</tr>
<tr>
<td><code>dissolutionRate</code> (Ks)</td>
<td>1</td>
<td>0 to 1000 per second</td>
</tr>
<tr>
<td><code>depositionRate</code> (Kd)</td>
<td>1</td>
<td>0 to 1000 per second</td>
</tr>
<tr>
<td><code>evaporationRate</code> (Ke)</td>
<td>0.01</td>
<td>0 to 1000 per second</td>
</tr>
<tr>
<td><code>dryDepth</code></td>
<td>1e-5</td>
<td>1e-8 to 1 m</td>
</tr>
<tr>
<td><code>talusAngle</code></td>
<td>35</td>
<td>0 to 89 degrees</td>
</tr>
<tr>
<td><code>thermalRate</code></td>
<td>1</td>
<td>0 to 1000 per second</td>
</tr>
<tr>
<td><code>massTolerance</code></td>
<td>0.001</td>
<td>Nonnegative finite float32 m³</td>
</tr>
</tbody>
</table>
<p><code>status.massBalance</code> reports <code>initialMaterial</code>, <code>storedMaterial</code>, <code>outflow</code> and <code>residual</code> in
one-row float32 views in m³. The ledger totals bed elevation relative to the vertical datum
and suspended equivalent depth. It multiplies the stored float32 depths by the float32 ground
cell area using integer significands and sums signed volumes in fixed-point bins. The residual
is stored minus initial material plus the suspended material exported by accepted steps, rounded
once. The tolerance compares against the ledger's exact absolute residual regardless of GPU
reduction order. Initial and stored totals can round to the same value even when the residual
shows a loss.</p>
<p>Trial arithmetic checks operand ranges before operations that could overflow. Its integer flags
stop further commits and preserve every state buffer and export from the last accepted step.
Near a float32 overflow boundary the product and division guards leave a small rounding margin.
The per-run <code>iterationCount</code> counts accepted steps. <code>validity</code> certifies usable controls and state
and representable ledger totals. <code>massBalanceExceeded</code> is one when valid and the exact absolute
residual exceeds <code>massTolerance</code>. <code>complete</code> is one when all requested steps run and the ledger is
valid and within tolerance. <code>approximation</code> is one for the fixed-step stencil model. Zero steps
refresh the ledger and status while leaving all persistent state contents intact.</p>
<p>The model accepts 1 to 4,194,304 cells and up to 128 steps per encoding.
Device limits can lower the usable size. The hydraulic trial and optional thermal
transfer buffers each need 32 bytes per cell. Ground spacing must be between
approximately 1e-6 and 1e10 m. Geographic row edges must lie within ±90 degrees,
and Web Mercator row edges within ±250 million projected meters. Latitude-dependent
modes limit the magnitude of affine coefficients to approximately 1e32. The sediment
remap clips displacement to one cell per axis. Steep slopes and fast fronts can
require shorter time steps.</p>
<p>The virtual-pipe and sediment exchange stages follow Mei, Decaudin and Hu's
<a href="https://doi.org/10.1109/PG.2007.15">Fast Hydraulic Erosion Simulation and Visualization on GPU</a>.
This contributor uses forward sediment remapping and accounts for material
exported through the perimeter.</p>
<p>{/* lens:GPUTerrainHydraulicErosion */}</p>
<p>{/* parameters: GPUTerrainHydraulicErosion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainhydraulicerosion-parameters"><code>GPUTerrainHydraulicErosion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainHydraulicErosion</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainHydraulicErosionParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH</code> (15) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainHydraulicErosionParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Seconds per step. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>rainfallRate</code> (optional)</td>
<td><code>number</code></td>
<td>Uniform added depth per second. Defaults to zero.</td>
</tr>
<tr>
<td><code>pipeArea</code> (optional)</td>
<td><code>number</code></td>
<td>Virtual pipe cross-sectional area in m². Defaults to one.</td>
</tr>
<tr>
<td><code>sedimentCapacity</code> (optional)</td>
<td><code>number</code></td>
<td>Sediment capacity coefficient Kc in seconds. Defaults to one.</td>
</tr>
<tr>
<td><code>dissolutionRate</code> (optional)</td>
<td><code>number</code></td>
<td>Dissolution rate Ks in 1/s. Defaults to one.</td>
</tr>
<tr>
<td><code>depositionRate</code> (optional)</td>
<td><code>number</code></td>
<td>Deposition rate Kd in 1/s. Defaults to one.</td>
</tr>
<tr>
<td><code>evaporationRate</code> (optional)</td>
<td><code>number</code></td>
<td>Fractional evaporation rate Ke in 1/s. Defaults to 0.01.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth at or below which no velocity is inferred. Defaults to 1e-5 m.</td>
</tr>
<tr>
<td><code>talusAngle</code> (optional)</td>
<td><code>number</code></td>
<td>Angle in degrees at which thermal transport begins. Defaults to 35.</td>
</tr>
<tr>
<td><code>thermalRate</code> (optional)</td>
<td><code>number</code></td>
<td>Thermal relaxation rate in 1/s. Defaults to one.</td>
</tr>
<tr>
<td><code>massTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute allowable material closure residual in m³. Defaults to 0.001.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainsedimenttransport">GPUTerrainSedimentTransport</h2>
<p>Import <code>GPUTerrainSedimentTransport</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and
encode it with <code>graph.add(new GPUTerrainSedimentTransport(props))</code>. Supply an orthogonal
affine and an unscaled float32 bed band in meters. The initial suspended sediment is a
packed, nonnegative float32 thickness in meters of equivalent bed material. Uniform mode
supports rotated orthogonal affines, with both axes in meters. Geographic and Web Mercator
modes use WGS84 row-dependent ground distances and require axis alignment.</p>
<p>Each entry of <code>flowSteps</code> supplies the effective water depth in meters at the time of export
and one forcing field, either cell-centered <code>float32x2</code> velocity in m/s or signed staggered
<code>faceDischarge</code> in m³/s. Positive components follow increasing column and row of the affine.
The staggered buffer uses the <code>GPUTerrainSurfaceRunoff</code> face order and length. The optional
one-row <code>flowSteps[].timeStep</code> view overrides the packed default duration in seconds.</p>
<p>For a source-free direct runoff handoff, use one accepted, closed step with zero starting
<code>depthRemainder</code>. Set rain and infiltration to zero and omit their forcing bands. Preserve the
starting depth in a separate view because runoff updates its state in place. Pass the preserved
depth, the matching <code>state.faceDischarge</code> and <code>status.lastTimeStep</code> to sediment transport. The
caller can schedule a later runoff solve using the resulting bed.</p>
<p>For a handoff with rain or infiltration, use <code>faceDischarge</code> and the options below.</p>
<p>For cell area <code>A</code>, start depth <code>h</code>, suspended thickness <code>s</code>, timestep <code>Δt</code> and signed face
discharge <code>Q</code>, each face transfers the signed material volume <code>Δt Q (s/h)_donor</code>. The two
cells apply opposite signs and divide by their own areas to get advected thickness <code>s_adv</code>.
With cell velocities, the face-normal speed is the mean of the two normal components. Donor
depth and ground face width turn this speed into volumetric discharge. Every donor must
satisfy <code>Δt Σ|Q_out| ≤ Ah</code>. This is first-order finite-volume upwinding.
<a href="https://doi.org/10.1017/CBO9780511791253">LeVeque (2002), chapters 4 and 9</a></p>
<p>With the ground slope magnitude <code>g = |∇b|</code>, the equilibrium thickness is
<code>C = Kc |q| g / sqrt(1 + g²)</code>. Here <code>Kc</code> is <code>sedimentCapacity</code> and <code>q = h u</code> is unit water
discharge for velocity input. With staggered input, average the two opposing usable signed face
discharges per unit width along each axis. Closed faces contribute zero. The local exchange is
<code>E = (C - s_adv) min(1, k Δt)</code>, using the erosion rate for positive exchange and the deposition
rate otherwise. Clamp it to <code>[-min(s_adv, maximumBedChange), maximumBedChange]</code>. The bed becomes
<code>b - E</code>. Suspended sediment receives the change represented by the stored float32 bed, with
rounding accounted for when enforcing the cap and available-sediment limits. Small bed changes
can stall at large datums. The depth-weighted capacity and paired exchange adapt equations
10–12 of the published slope-speed model.
<a href="https://nlpr.ia.ac.cn/2007papers/gjhy/116.pdf">Mei, Decaudin and Hu (2007)</a></p>
<p>Supply separate caller-owned physical buffers for <code>output.elevation</code>, <code>output.sediment</code>,
<code>output.validity</code> and all one-row status destinations. Bed and sediment outputs have one
float32 row per cell in input affine order. Masked or missing bed cells act as closed walls
and publish NaN with zero validity. Missing depth closes its faces and suspends bed exchange
for that step. Dry cells have zero capacity and can receive sediment. Even a donor too shallow
to export sediment spends its water budget when prescribed discharge goes outward. Finite
no-data sentinels and band validity are supported on unscaled float32 bands.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>approximation</code></td>
<td>One for this first-order, empirical model.</td>
</tr>
<tr>
<td><code>stepCount</code></td>
<td>Number of accepted physical steps.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One when the initial state, attempted steps and material ledger are usable.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when all requested steps were accepted with a usable ledger within tolerance.</td>
</tr>
<tr>
<td><code>cflExceeded</code></td>
<td>One when a step exceeded a donor's available water column.</td>
</tr>
<tr>
<td><code>massBalanceExceeded</code></td>
<td>One when the usable material residual exceeds <code>massTolerance</code>.</td>
</tr>
<tr>
<td><code>massBalance</code></td>
<td>Initial and stored material, boundary outflow (zero), and the closure residual in m³. When any step supplies <code>waterSources</code>, also reports rain input, infiltration loss and net bed exchange.</td>
</tr>
</tbody>
</table>
<p>The float32 ledger outputs are derived from an integer ledger that forms the residual before
output rounding. A mass-balance excess still publishes the accepted state. Invalid active
values, invalid parameters, an excessive Courant number and positive face transfers below
<code>2^-126 m³</code> stop at the last accepted state. The transfer floor avoids float32 subnormal
flush-to-zero. An empty <code>flowSteps</code> sequence publishes the initial state and a fresh ledger.
To continue in another batch, wrap the output elevation and validity as the next input bed
band, use the output sediment as the next input thickness, and swap destinations.</p>
<p>Each encoding supports up to 2,097,152 cells and 128 physical steps. Bed magnitude, water
depth and suspended thickness are bounded to 10⁸ m, velocity components to 10⁵ m/s, positive
or negative face discharge magnitude to 10¹⁶ m³/s, and usable ground spacing and internal face
widths to 10⁻⁶–10⁸ m. The package supplies a single-material model with illustrative coefficients
and no quantitative field calibration.</p>
<h3 id="runoff-handoff-with-rainfall-or-infiltration">Runoff handoff with rainfall or infiltration</h3>
<p>Set <code>flowSteps[].waterSources</code> on a staggered <code>faceDischarge</code> step. Use the same grid, ground
spacing mode and active cells for runoff and sediment transport. Keep the start <code>depth</code> and, if
supplied, <code>waterSources.depthRemainder</code> in views separate from the in-place runoff state. Use
<code>state.faceDischarge</code> and <code>status.lastTimeStep</code> from that same closed runoff step as the sediment
step's <code>faceDischarge</code> and <code>timeStep</code>. Pass its <code>status.complete</code> and <code>status.iterationCount</code>
views in <code>waterSources.status</code>. Both words must equal one.</p>
<p>Supply at least one of <code>waterSources.rainfall</code> and <code>waterSources.infiltration</code> as packed,
row-major <code>float32</code> rates in m/s. Resolve band scales, masks and scalar fallbacks to the
effective runoff rates before supplying the views. An omitted rate or depth correction means
zero. With <code>rainfall</code>, <code>rainfallConcentration</code> optionally supplies equivalent bed volume per
unit volume of rainwater. Omit the concentration for clean rain.</p>
<p>Use the default <code>sourceOrder: 'before-advection'</code> with <code>GPUTerrainSurfaceRunoff</code> (Tier A).
The step mixes in rain, removes a well-mixed share with infiltrated water, then advects the
remaining suspension using the accepted discharge. Use <code>sourceOrder: 'after-advection'</code> with
<code>GPUTerrainShallowWaterRunoff</code> (Tier B). The step advects at the starting donor concentration,
gathers water and sediment transfers, then applies rain and infiltration to the transported
mixture. In both orders, infiltration removes at most the available water and local bed
exchange follows both transport and sources.</p>
<p>For sourced advection, a positive donor depth can export sediment below <code>dryDepth</code>, where bed
exchange capacity is zero. The sum of outgoing face fluxes must fit the donor water column.
Within the runoff roundoff allowance, a small excess shares donor material proportionally
among outgoing faces. Near full export, retained suspension follows the remaining donor water,
including the depth correction. Nonzero discharge across an outer or masked face refuses the
step. A refused runoff status or sediment trial leaves the last accepted state published.</p>
<p>If any step supplies <code>waterSources</code>, provide three additional, distinct one-row <code>float32</code>
destinations under <code>output.status.massBalance</code>. All volumes are in m³ of equivalent bed material.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>rainIn</code></td>
<td>Nonnegative material added by rain over accepted steps.</td>
</tr>
<tr>
<td><code>infiltrationLoss</code></td>
<td>Nonnegative material removed with infiltrated water over accepted steps. For complete drawdown the ledger sums suspension at the start of the source phase and rain material separately.</td>
</tr>
<tr>
<td><code>bedExchange</code></td>
<td>Net bed volume moved to suspension across the encoding. Positive values indicate net erosion and negative values indicate net deposition.</td>
</tr>
</tbody>
</table>
<p>The residual is <code>storedMaterial - initialMaterial - rainIn + infiltrationLoss</code>, formed in the
integer ledger before rounding to <code>float32</code>. It measures closure of the stored float32 bed and
suspension. Net bed exchange moves material between those stores. Boundary <code>outflow</code> is zero.</p>
<p>The sourced route uses up to eight storage bindings per shader stage and a six-word scratch
record per cell. Supplied depth and mixed suspension thickness are limited to 10⁸ m. With
positive rain depth and rain concentration, computed rain material thickness below <code>2^-126 m</code>
refuses the step. Positive sediment face transfers below <code>2^-126 m³</code> also refuse it. An evaluated
material-bearing water fraction below <code>2^-126</code> refuses the step with <code>validity = 0</code>.</p>
<p>{/* lens:GPUTerrainSedimentTransport */}</p>
<p>{/* parameters: GPUTerrainSedimentTransport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainsedimenttransport-parameters"><code>GPUTerrainSedimentTransport</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainSedimentTransport</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainSedimentTransportParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH</code> (11) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSedimentTransportParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Default step duration in seconds. Defaults to 1.</td>
</tr>
<tr>
<td><code>sedimentCapacity</code> (optional)</td>
<td><code>number</code></td>
<td>Equilibrium suspended thickness per unit discharge, in s/m. Defaults to 0.01.</td>
</tr>
<tr>
<td><code>erosionRate</code> (optional)</td>
<td><code>number</code></td>
<td>First-order erosion relaxation rate in s⁻¹. Defaults to 1.</td>
</tr>
<tr>
<td><code>depositionRate</code> (optional)</td>
<td><code>number</code></td>
<td>First-order deposition relaxation rate in s⁻¹. Defaults to 1.</td>
</tr>
<tr>
<td><code>maximumBedChange</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute bed elevation change cap in meters per cell per step. Defaults to 0.01.</td>
</tr>
<tr>
<td><code>dryDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth in meters must exceed this threshold for nonzero capacity or source-free export. Sourced advection uses any positive donor depth with accepted discharge. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>massTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance in cubic meters for the material residual. Defaults to 1e-4.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainstreampowererosion">GPUTerrainStreamPowerErosion</h2>
<p><code>GPUTerrainStreamPowerErosion</code> advances one implicit detachment-limited stream-power timestep on a
fixed D8 drainage forest. It can follow incision with one thermal relaxation sweep. Supply an
orthogonal affine grid and a packed, uncalibrated <code>float32</code> elevation band in meters. A zero input
validity word or a nonfinite elevation marks a missing cell. Affine raster order determines the
D8 offsets. Ground spacing comes from a metric affine (<code>'uniform'</code>), geographic degrees
(<code>'geographic'</code>), or Web Mercator (<code>'web-mercator'</code>). The latitude-dependent modes require an
axis-aligned affine.</p>
<p>Use <code>GPUTerrainFlow</code> with <code>flowRouting: 'd8'</code> and <code>accumulationUnits: 'area'</code> to obtain
<code>flowDirections</code> and <code>drainageArea</code> from its <code>output.flowDirections</code> and <code>output.accumulation</code>.
Both operations can run in the same graph. Direction 0 marks a fixed fluvial outlet. Contributing
area includes the cell itself and must be finite and positive for every present cell, including
outlets. Use the same grid and spacing mode in both operations and in the parameter packer.</p>
<p>Pack the settings and grid with <code>getGPUTerrainStreamPowerErosionParameterValues(settings, grid, cellSizeMode)</code> into a <code>float32</code> <code>GPUParameterBuffer</code> of length
<code>GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH</code> (11), then add the producer with
<code>graph.add(producer)</code>. Dimensions, spacing mode, bound views and <code>maximumIterations</code> are fixed
at construction. Replay reads the current elevations, validity, D8 directions, area and packed
parameters. Keep the routing, area and packed geometry consistent.</p>
<h3 id="fluvial-incision-and-thermal-relaxation">Fluvial incision and thermal relaxation</h3>
<p>For positive slope, the implicit update is
<code>z′ = z + dt * (U − K * A^m * ((z′ − zReceiver′) / distance)^n)</code>.
There is zero incision when the uplifted elevation is at or below the updated receiver. The GPU
discovers donor-to-outlet levels and solves them in reverse, so each donor uses its receiver's
updated height. For <code>slopeExponent = 1</code>, the closed form keeps the weighted uplift term separate
from the bed-height terms. Other exponents use 24 scale-aware bisection steps. The weak-incision
branch evaluates incision from the solved slope before applying it to the bed. Recompute routing
from the revised elevations in a later submission to let drainage evolve.</p>
<p>Thermal relaxation uses the fluvial result. Each valid directed edge exports a volume proportional
to its excess drop above the talus slope, scaled by the smaller ground cell area and
<code>thermalRelaxation / 16</code>. The gather uses the same volume at both ends and divides net change
by the receiving cell's area. The domain edge and missing cells are closed. Fluvial outlets
can participate in thermal relaxation.</p>
<h3 id="outputs-status-and-limits">Outputs, status and limits</h3>
<p>Allocate <code>output.elevation</code> (<code>float32</code>) and <code>output.validity</code> (<code>uint32</code>) with <code>grid.width * grid.height</code>
rows each. Missing elevations are NaN. Allocate each required <code>output.status</code> view with one row.
Give each output a distinct physical buffer separate from all inputs.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td><code>uint32</code></td>
<td>Discovered drainage levels, including outlet levels.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td><code>uint32</code></td>
<td>The fluvial timestep completed on the supplied routing.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td><code>uint32</code></td>
<td>A frontier remained when the level budget ran out.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>Zero when active links, active data or model parameters are invalid, or the frontier stalls on a cycle.</td>
</tr>
<tr>
<td><code>massResidual</code></td>
<td><code>float32</code></td>
<td>Stored minus pre-thermal terrain volume in m³. Exact integer sums of float32 elevation–area products are rounded once on publication.</td>
</tr>
</tbody>
</table>
<p>When the level budget runs out, incision is applied only to fully discovered basins. Thermal
relaxation still covers the valid terrain. A cycle beyond the discovered frontier is reported
as exhaustion until the frontier stalls. Invalid input or a stalled cycle skips both stages,
returns the source elevations under the input validity, and writes a NaN mass residual. The
thermal updates themselves round to float32, so the stored terrain can have a nonzero residual.</p>
<p>The grid supports 1–1,048,576 cells, with ground spacing of 0.001–10⁷ m per axis. Present
elevation magnitudes are limited to 10⁸ m, and contributing areas to 10⁻⁶–10²⁰ m² using
float32 endpoints. <code>maximumIterations</code> accepts 0–512 and defaults to 64. Each discovered
level scans the raster in parallel. The thermal edge scratch binding uses 32 bytes per cell.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Default</th>
<th>Allowed range</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>timeStep</code></td>
<td>1</td>
<td>0–10⁶ caller time units</td>
</tr>
<tr>
<td><code>upliftRate</code></td>
<td>0</td>
<td>−10⁴ to 10⁴ m per time unit</td>
</tr>
<tr>
<td><code>erodibility</code></td>
<td>1</td>
<td>0–10⁶ in units consistent with the stream-power law</td>
</tr>
<tr>
<td><code>areaExponent</code></td>
<td>0.5</td>
<td>0–1</td>
</tr>
<tr>
<td><code>slopeExponent</code></td>
<td>1</td>
<td>0.5–4</td>
</tr>
<tr>
<td><code>talusAngle</code></td>
<td>35</td>
<td>0–89°</td>
</tr>
<tr>
<td><code>thermalRelaxation</code></td>
<td>0</td>
<td>0–1</td>
</tr>
</tbody>
</table>
<p>The fluvial solve follows <a href="https://www.sciencedirect.com/science/article/pii/S0169555X12004618">Braun and Willett's implicit stream-power method</a>.</p>
<p>{/* lens:GPUTerrainStreamPowerErosion */}</p>
<p>{/* parameters: GPUTerrainStreamPowerErosion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainstreampowererosion-parameters"><code>GPUTerrainStreamPowerErosion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainStreamPowerErosion</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainStreamPowerErosionParameterValues(settings, grid, cellSizeMode?)</code>, writes <code>GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH</code> (11) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>cellSizeMode</code> (<code>GPURasterCellSizeMode</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainStreamPowerErosionParameterValues</code>:</p>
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
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Duration of one fluvial timestep in caller time units. Defaults to 1.</td>
</tr>
<tr>
<td><code>upliftRate</code> (optional)</td>
<td><code>number</code></td>
<td>Uniform vertical rate in meters per time unit, signed. Defaults to zero.</td>
</tr>
<tr>
<td><code>erodibility</code> (optional)</td>
<td><code>number</code></td>
<td>K, in units consistent with meters, square meters and the timestep. Defaults to 1.</td>
</tr>
<tr>
<td><code>areaExponent</code> (optional)</td>
<td><code>number</code></td>
<td>Area exponent m. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>slopeExponent</code> (optional)</td>
<td><code>number</code></td>
<td>Slope exponent n. Defaults to 1.</td>
</tr>
<tr>
<td><code>talusAngle</code> (optional)</td>
<td><code>number</code></td>
<td>Talus angle in degrees. Defaults to 35.</td>
</tr>
<tr>
<td><code>thermalRelaxation</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction in [0, 1] controlling one thermal relaxation sweep. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvegetationstandmodel">GPUVegetationStandModel</h2>
<p>Import <code>GPUVegetationStandModel</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and schedule it
with <code>graph.add(new GPUVegetationStandModel(props))</code>. The operation starts from bare ground on
each submission. Supply aligned <code>elevation</code> in meters, <code>insolation</code> in Wh/m², and <code>moisture</code> in
the calibrated units of the species niches. The <code>insolation</code> view from <code>GPUSolarIrradiance</code> and
the dimensionless <code>wetnessIndex</code> view from <code>GPUTerrainHydrologicIndices</code> can be wrapped in raster
bands. Retain any supplied validity views. The predictors can use buffers or sampled textures.</p>
<p>The <code>parameters</code> view holds <code>GPU_VEGETATION_STAND_PARAMETER_LENGTH</code> (three) uint32 words packed
from <code>{yearCount, seed, scenario}</code>. Pack
the <code>speciesParameters</code> view with 15 float32 words per species in the same order as
<code>output.species</code>. Each row starts with three <code>(minimum, optimum, maximum)</code> triples in elevation,
insolation and moisture order, followed by <code>recruitmentCover</code>, <code>annualGrowthRate</code>,
<code>annualMortalityRate</code>, <code>shadeSensitivity</code>, <code>maximumBiomass</code> and <code>crowdingMortalityRate</code>. Adjacent
niche bounds must increase by at least the float32 representation of <code>1e-6</code> after encoding, with
bound magnitudes limited to the float32 representation of <code>1e12</code>. Fractional controls are in
<code>[0, 1]</code>. Crowding mortality defaults to <code>0.25</code>, and biomass density at full cover is in
<code>[1e-6, 1e9]</code> in caller-chosen mass per unit area. Rewrite predictor samples and both parameter
buffers between submissions to replay the graph.</p>
<p>Suitability is the product of three triangular niche responses. In each annual round, an absent
species can propose establishment when its effective recruitment cover reaches <code>2^-20</code>. The
species with the highest Philox priority represents the cell. Cells with the highest priority
among their proposing cardinal neighbors recruit in parallel. Lower species index breaks
within-cell ties and lower affine row-major pixel index breaks between-cell ties. The stream
uses <code>(seed, scenario)</code> as its key and indexes draws by cell, zero-based year and species index.</p>
<p>Annual mortality and local crowding reduce the previous cover. Shade from average cover across
valid cardinal neighbors suppresses logistic growth and recruitment. When provisional cover
sums to more than one, all species fractions are scaled by the reciprocal of the sum. Cover below
<code>2^-20</code> is cleared before the next round. Each species' biomass density is its final cover
fraction multiplied by <code>maximumBiomass</code>. The four-neighbor stencil uses pixel adjacency, and
separate tiles have independent closed boundaries.</p>
<p>Provide distinct float32 <code>biomass</code> and <code>cover</code> views per species and one uint32
<code>output.validity</code> view, each with <code>grid.width * grid.height</code> elements in affine row order. The
borrowed <code>raster</code> exposes <code>biomass-0</code>, <code>cover-0</code>, <code>biomass-1</code>, <code>cover-1</code> and subsequent pairs
on the same affine. Masked or nonfinite predictors and negative insolation make a cell invalid.
Invalid cells write NaN in every species band. Valid cells outside all niches have zero cover.</p>
<p>Use separate physical buffers for the writable views. The grid supports up to 1,048,576 cells
and one to eight species. The graph requires seven storage buffer bindings per shader stage.
The construction-time <code>maximumIterations</code> cap is 0 to 128 and defaults to 32. The four distinct
uint32 words in <code>output.status</code> report table <code>validity</code>, completed <code>iterationCount</code>,
<code>converged</code> for horizon completion, and <code>iterationLimitReached</code> for budget exhaustion. When the
budget runs out, the operation publishes the partial stand. A valid zero-year run publishes
bare ground and reaches its horizon.
An invalid species row invalidates the table and all cells, with zero completed years and zero
stopping flags.</p>
<p>{/* lens:GPUVegetationStandModel */}</p>
<p>{/* parameters: GPUVegetationStandModel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvegetationstandmodel-parameters"><code>GPUVegetationStandModel</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUVegetationStandModel</code>.</p>
<ul>
<li>Packer: <code>getGPUVegetationStandModelParameterValues({ yearCount, seed, scenario = 0 })</code>, writes the <code>uint32</code> parameter view.</li>
<li>Packer: <code>getGPUVegetationStandSpeciesParameterValues(species)</code>, writes <code>GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH</code> (15) <code>float32</code> values.
<ul>
<li>Input port: <code>speciesParameters</code>.</li>
<li><code>species</code> (<code>readonly GPUVegetationStandSpeciesSettings[]</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVegetationStandModelParameterValues({   yearCount,   seed,   scenario = 0 })</code>:</p>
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
<td><code>yearCount</code></td>
<td><code>number</code></td>
<td>Requested years, before the contributor's maximumIterations cap.</td>
</tr>
<tr>
<td><code>seed</code></td>
<td><code>number</code></td>
<td>Full uint32 Philox seed.</td>
</tr>
<tr>
<td><code>scenario</code> (optional)</td>
<td><code>number</code></td>
<td>Full uint32 second key word, for distinct reproducible scenarios. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainrockfallensemble"><code>GPUTerrainRockfallEnsemble</code></h2>
<p>Import <code>GPUTerrainRockfallEnsemble</code> from <code>@luma-contributors/analysis/gpu-terrain</code>. Upload the
packed row-major float32 DEM and optional uint32 validity mask before calling
<code>await GPUTerrainRockfallEnsemble.create(graph, props)</code>. The input buffers need <code>COPY_SRC</code> for
the one-time preparation readback. Use identity calibration, a planar metric raster affine and
elevation in metres. The native height-field collider uses the 00–11 diagonal between sample
centres and omits triangles that touch a masked, nonfinite or <code>noDataValue</code> sample.</p>
<p>Provide disjoint row-major cell lists in <code>releaseZones</code> with a positive <code>realizationCount</code> per
zone. Philox samples a release cell uniformly with replacement and applies independent horizontal
perturbations up to <code>settings.velocityJitter</code> in m/s. Each realization uses one sphere and one
static body. The worlds share a single native terrain atlas page. Set <code>settings.radius</code> in
metres and <code>settings.mass</code> in kilograms. The radius must fit within the incident triangles.
<code>settings.releaseHeight</code> adds vertical clearance to the lowest nonpenetrating launch centre.
<code>settings.timeStep</code> sets the fixed timestep in seconds and defaults to 1/60. Optional launch
settings include <code>initialVelocity</code> (local X, Y and up in m/s) and the uint32 <code>seed</code>. Both
default to zero. Default gravity is 9.81 m/s², restitution is 0.2, friction is 0.6 and linear
and angular damping is 0.2 per second. <code>sleepAfter</code> defaults to 0.5 seconds and zero disables
rest detection.</p>
<p>Add the prepared ensemble with <code>graph.add(ensemble)</code>, then compile, encode and submit the graph.
The caller owns separate packed output views for each field. The raster views are source-sized and
follow the input affine and row order.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>reachProbability</code></td>
<td><code>float32</code></td>
<td>Distinct visitors divided by all launched realizations, including unresolved ones.</td>
</tr>
<tr>
<td><code>maximumKineticEnergy</code></td>
<td><code>float32</code></td>
<td>Peak linearly interpolated endpoint energy in joules, including rotation.</td>
</tr>
<tr>
<td><code>passageCounts</code></td>
<td><code>uint32</code></td>
<td>Launches and cell entries, including re-entries. Dwelling adds no further entries.</td>
</tr>
<tr>
<td><code>stoppingCounts</code></td>
<td><code>uint32</code></td>
<td>Spheres that stopped in a valid cell after the configured supported quiet interval.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One for each usable DEM sample. Missing samples carry NaN floats and zero counts.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One-row <code>uint32</code> views</td>
<td><code>complete</code> and <code>converged</code> require valid terminal states for every sphere. <code>iterationCount</code> counts analytical step attempts. <code>iterationLimitReached</code> flags spheres still active at the simulation budget or exhaustion of the optional sweep budget. <code>unresolvedCount</code> includes active and terminal unresolved spheres. <code>invalidCount</code> counts detected numeric failures. <code>approximation</code> is one.</td>
</tr>
</tbody>
</table>
<p>In the default discrete mode, centre segments visit crossed cell interiors in order. An outer
collider exit ends the in-domain runout. Losing an interior surface leaves the trajectory
unresolved. A detected centre crossing below terrain, walk exhaustion or a detected float32
stall discards the suspect step and retains previously accepted coverage. Grazing contacts,
between-step energy peaks and motion below the stall threshold can escape detection. A slow
airborne sphere stays awake. The generic sphere model uses discrete contact and supports
independent realizations with a shared terrain. Use calibrated site inputs and appropriate
mechanics when interpreting the resulting scenario frequencies.</p>
<p>The grid needs at least two samples per axis and supports up to 1,000,000 cells. The 65,535-body
upstream layout allows up to 32,767 realizations. <code>maximumIterations</code> is at most 512, subject to
the shared command-node budget. Zero steps publish the releases. Each segment is limited to 256
half-grid intervals with at most one split per interval at the collider diagonal. The exact
visitation bitset needs <code>4 * width * height * ceil(realizationCount / 32)</code> bytes and is capped at
32 MiB. The device binding limits and <code>maximumResidentBytes</code> apply. The residency budget defaults
to 256 MiB.</p>
<p>Call <code>readSolverStatus()</code> after submission to inspect native acceptance, rollback, shared faults
and local quarantine. The contributor puts terminal worlds to sleep. The native scheduler may
select a terminal world for one last bookkeeping step while propagating sleep, and its graph still
encodes the fixed budget. Call <code>reset()</code> between submissions for a whole-run replay, or await
<code>resetInstance(index)</code> to restore one seeded start and preserve peer state. Use the whole
checkpoint to recover a shared fault. Each encoding rasterizes from the current state. A new DEM
or physical configuration requires a new ensemble. Destroy the compiled graph before destroying
the ensemble.</p>
<h3 id="optional-swept-terrain-contact">Optional swept terrain contact</h3>
<p>Set <code>sweptContact: {}</code> to observe first sphere contact along straight segments between distinct
published poses. Set <code>sweptContact.maximumIterations</code> to an integer from 1 through 256 to bound
the number of half-grid intervals checked per segment. The default is 256. Omit <code>sweptContact</code>
and <code>output.contact</code> for the discrete observer.</p>
<p>With the sweep enabled, supply both packed <code>output.contact</code> views in distinct caller-owned
storage buffers. Each view has exactly <code>ensemble.realizationCount</code> rows in launch order.
Every encoding writes those rows and leaves buffer capacity outside the views untouched.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positionAndTime</code></td>
<td><code>float32x4</code></td>
<td>Terrain witness <code>[x, y, z, attemptedSlotSeconds]</code>. Coordinates are local metres, with XY relative to the first DEM sample centre and Z relative to the first usable sample height.</td>
</tr>
<tr>
<td><code>kineticEnergy</code></td>
<td><code>float32</code></td>
<td>Total kinetic energy in joules, including rotation, linearly interpolated between the sampled endpoint energies.</td>
</tr>
</tbody>
</table>
<p>The time is <code>(completed attempt slots + contact fraction) × timeStep</code>, measured from the
first sample of each encoding. Rolled-back attempts occupy a slot. Use <code>readSolverStatus()</code>
after submission for the native accepted and rejected step counts. Both views contain NaNs
for each realization without a reported hit.</p>
<p>The float32 sweep checks faces, edges and vertices of valid 00–11 terrain triangles, including
grazing contact. Each half-grid interval has at most two pieces, with up to a 5 × 5 neighbourhood
of quads checked per piece. Coverage includes the boundary point where a centre exits the grid
or enters a terrain gap. A moving segment that starts in contact can report a hit at its start.
The initial sample and repeated poses use the stationary observer. The sweep adds four bytes
plus 24 bytes per realization to scratch and one publication command.</p>
<p>At first contact, reach, passages and peak energy retain the observed centre path through the
contact. The realization contributes to <code>unresolvedCount</code>, and <code>stoppingCounts</code> still counts
supported rest only. When the sweep budget runs out, the observer retains prior coverage and
publishes the checked prefix of the current segment. It increments <code>unresolvedCount</code> and sets
<code>iterationLimitReached</code>. The published upstream solver still advances discrete fixed steps.
Solver-side impact response at the swept hit and later runout remain unresolved. <code>approximation</code>
remains one. Call <code>reset()</code> for a seeded replay from the releases.</p>
<p>{/* lens:GPUTerrainRockfallEnsemble */}</p>
<h2 id="gputerrainslopestability"><code>GPUTerrainSlopeStability</code></h2>
<p>Import <code>GPUTerrainSlopeStability</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it
with <code>graph.add(new GPUTerrainSlopeStability(props))</code>. Wrap the packed float32 slope and optional
uint32 validity views from <code>GPUTerrainDerivatives</code> with <code>makeGPURasterBand</code> on the same grid.
Match the derivative's <code>slopeUnits</code> to <code>'degrees'</code> (the default) or <code>'percent'</code> rise. The grid
defines the shape and row order. Each cell is screened independently in one compute node with
caller-owned views and no scratch allocations.</p>
<p>A validity word of zero, a non-finite raw slope or a match to the raw float32 nodata sentinel
invalidates the cell. Calibration multiplies by <code>scale</code> and adds <code>offset</code>, rounding each step
to nearest-even binary32 before testing the slope domain. The calibrated slope must be strictly
between 0° and 90°, or positive percent rise through
<code>GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE</code> (<code>100 * 2 ** 62</code>) inclusive. The limit
keeps the squared cosine in the normal float32 range.</p>
<p>Pack the soil settings into a float32 <code>GPUParameterBuffer</code> using
<code>getGPUTerrainSlopeStabilityParameterValues(settings)</code>. The record describes uniform soil for
the grid. The slide plane and water table are parallel to the slope. <code>waterTableFraction</code> is the
fraction of vertical soil depth below the water table, from dry (0) to saturated (1). The
remaining layer uses the unsaturated unit weight. Depth and all unit weights must be positive,
the saturated weight must be at least the unsaturated weight and greater than the water weight,
cohesion must be nonnegative, and the friction angle must be in [0°, 90°). The packer checks
these ranges at float32 precision. Update the packed settings between encodings to replay the
same graph.</p>
<p>The dimensionless factor of safety divides effective Mohr–Coulomb shear resistance by driving
shear stress. One is limit equilibrium under the assumed shallow slip plane and steady
slope-parallel seepage without suction. Rainfall-driven hydrology and calibrated failure
probabilities remain open. <a href="https://www.fhwa.dot.gov/engineering/geotech/pubs/nhi06088.pdf#page=357">FHWA NHI-06-088, §6.3, equations 6-5 and 6-9 through 6-11</a></p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.factorOfSafety</code></td>
<td><code>float32</code></td>
<td>Dimensionless ratio. Missing or flat slopes, out-of-domain slopes, invalid soil records, and unusable float32 force balances yield NaN.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>uint32</code></td>
<td>One for a usable ratio. Zero otherwise.</td>
</tr>
<tr>
<td><code>output.status.complete</code> (optional)</td>
<td>One <code>uint32</code> word</td>
<td>Standalone execution only. One when the soil record is usable. Inspect per-cell validity for usable ratios.</td>
</tr>
</tbody>
</table>
<p>For <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuscenarioensemble"><code>GPUScenarioEnsemble</code></a>, set the
ensemble's <code>parameterCount</code> to <code>GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH</code> and
<code>maximumModelCommandNodes</code> to one. Bind slope and optional slope validity as read-only shared
ports and provide the ensemble validity outputs. In <code>addModelNodes(context)</code>, pass
<code>context.parameters</code> as <code>parameters</code> and <code>context</code> as <code>scenarioBatch</code>. Map
<code>context.output.values</code> and <code>context.output.validity</code> to <code>factorOfSafety</code> and <code>validity</code>, then
return the contributor's <code>getCommandNodes(context.graph)</code>. The batch <code>cellCount</code> must equal
<code>grid.width * grid.height</code>. Each live lane writes <code>lane * cellCount + cell</code>, leaving inactive
lanes and spare output capacity untouched. The ensemble fold can summarize the caller-declared
soil scenarios.</p>
<p>Grid cells, output rows and parameter words must fit uint32. The configured scenario capacity
must fit both the output rows and the seven words per lane. The actual aligned bindings and
dispatch must fit the device limits. Writable bindings must be disjoint, and their buffers
must be distinct from the input buffers.</p>
<p>{/* lens:GPUTerrainSlopeStability */}</p>
<p>{/* parameters: GPUTerrainSlopeStability generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainslopestability-parameters"><code>GPUTerrainSlopeStability</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainSlopeStability</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainSlopeStabilityParameterValues(settings)</code>, writes <code>GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSlopeStabilityParameterValues</code>:</p>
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
<td><code>soilDepth</code></td>
<td><code>number</code></td>
<td>Vertical depth from ground to the assumed slip plane in meters. Must be positive.</td>
</tr>
<tr>
<td><code>unsaturatedUnitWeight</code></td>
<td><code>number</code></td>
<td>Bulk unit weight above the water table in kN/m³. Must be positive.</td>
</tr>
<tr>
<td><code>saturatedUnitWeight</code></td>
<td><code>number</code></td>
<td>Bulk unit weight below the water table in kN/m³. Must be at least the unsaturated weight.</td>
</tr>
<tr>
<td><code>waterUnitWeight</code></td>
<td><code>number</code></td>
<td>Water unit weight in kN/m³. Must be positive and smaller than the saturated weight.</td>
</tr>
<tr>
<td><code>cohesion</code></td>
<td><code>number</code></td>
<td>Effective cohesion in kPa (kN/m²). Must be nonnegative.</td>
</tr>
<tr>
<td><code>frictionAngleDegrees</code></td>
<td><code>number</code></td>
<td>Effective friction angle in degrees in [0, 90).</td>
</tr>
<tr>
<td><code>waterTableFraction</code></td>
<td><code>number</code></td>
<td>Fraction of the vertical depth below the water table. Zero is dry and one is saturated.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputerrainadaptivemesh">GPUTerrainAdaptiveMesh</h2>
<p>Construct <code>GPUTerrainAdaptiveMesh({grid, elevation, parameters, output})</code> and schedule it with
<code>graph.add(mesh)</code>. The grid is a square with side <code>2^k + 1</code> from 2 to 1025. Supply a packed,
row-major <code>float32</code> elevation band with identity calibration. The grid affine determines x and y
in the declared CRS, including the pixel center shift for area rasters. Elevations retain the
band's units. The affine coefficients must fit within <code>1e30</code> in absolute value. Each axis must
have a normal float32 maximum component and the absolute normalized determinant must be at least
<code>2^-20</code>.</p>
<p>Use a <code>float32</code> <code>GPUParameterBuffer</code> with <code>GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH</code> (13) values.
Write <code>getGPUTerrainAdaptiveMeshParameterValues(grid, maxError)</code> to pack the affine and a
nonnegative vertical tolerance in elevation units. The first 12 words carry the six affine
coefficients as low-word-first binary64 bit pairs. The last word carries the float32 tolerance.
Upload the packer’s typed array directly to preserve its bit patterns. The packer rounds a nonrepresentable tolerance
downward. Update <code>maxError</code>, elevation or validity contents to replay a compiled graph. Rebuild
for a different grid, view binding or capacity. Each writable view needs its own physical buffer.</p>
<p>The two root triangles share the top-left to bottom-right raster diagonal. A split bisects the
hypotenuse. The error bound for that split adds the midpoint's deviation from the interpolated
edge elevation to the larger child bound. Incident triangles share the larger bound at their
common midpoint, which keeps the mesh conforming within the tile. The selected mesh differs
from the finest piecewise-linear DEM surface by at most <code>maxError</code> vertically in sample space.
The bound is conservative, so a direct error test can select fewer triangles. Adjacent tiles
choose their boundary subdivisions independently.</p>
<p>Allocate <code>vertices</code> (<code>float32x3</code>) and <code>vertexSourceRows</code> (<code>uint32</code>) with the same capacity and
<code>triangles</code> (<code>uint32x3</code>) with its own capacity. Full resolution needs <code>side²</code> vertices and
<code>2 × (side − 1)²</code> triangles. Vertices are compacted in raster row order, and triangles in
breadth-first order over both trees. Triangle indices refer to compact vertices. The GPU
evaluates the affine on the sample lattice with the original coefficients and rounds each
final horizontal coordinate to float32, ties to even. The GPU
certifies counterclockwise winding in the stored float32 coordinates. Use <code>vertexSourceRows</code> to
reconstruct x and y from the affine at higher precision. The vertical bound is defined before
x and y are rounded for storage.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>vertexCount</code></td>
<td>Readable triangle prefix and readable vertex and source-row prefix.</td>
</tr>
<tr>
<td><code>requiredCount</code>, <code>requiredVertexCount</code></td>
<td>Exact selected counts before clipping, including for zero-capacity queries.</td>
</tr>
<tr>
<td><code>overflow</code>, <code>complete</code></td>
<td>Either capacity fell short, or all selected geometry was published on a valid submission, respectively.</td>
</tr>
<tr>
<td><code>validity</code>, <code>invalidCount</code></td>
<td>Whether the submission was usable and how many elevation samples were missing or nonfinite.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>The selected mesh is coarser than the full-resolution triangulation.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Bottom-up error levels evaluated, up to 20.</td>
</tr>
</tbody>
</table>
<p>Each status view is one <code>uint32</code> row. Triangle capacity clips the triangle prefix. A shortage
of vertices retains the vertex prefix and suppresses all triangles. A zero validity sample,
matching nodata sentinel, nonfinite elevation, invalid tolerance, mismatched packed affine or
uncertified triangle winding refuses the tile. A refusal leaves geometry untouched, clears the
counts, overflow, completeness, validity and approximation, and reports <code>invalidCount</code> and
<code>iterationCount</code>. Input refusals evaluate zero error levels. A winding refusal follows the full
error pass.</p>
<p>{/* lens:GPUTerrainAdaptiveMesh */}</p>
<p>{/* parameters: GPUTerrainAdaptiveMesh generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputerrainadaptivemesh-parameters"><code>GPUTerrainAdaptiveMesh</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainAdaptiveMesh</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainAdaptiveMeshParameterValues(grid, maxError)</code>, writes <code>GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH</code> (13) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>maxError</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="executed-references-and-scale-coverage">Executed references and scale coverage</h2>
<p><code>modules/analysis/test/oracles/terrain-upstream.py</code> executes pinned pysheds 0.5, xDEM 0.1.6, WhiteboxTools 2.4.0 (Python wrapper 2.3.6), NumPy 2.2.6 and SciPy 1.15.3. The adjacent requirements file and checked-in JSON preserve the inputs, reference versions and outputs. It checks supplied D8/MFD accumulation, xDEM vertical shift and NMAD, and a forced Whitebox escape corridor. Catchment statistics are explicitly composed pysheds membership plus independent NumPy reductions. Hierarchy comparisons use independently labeled SciPy sublevel components and their area/volume, so equal-height zero-persistence tree refinements do not produce false topology mismatches.</p>
<p>Whitebox lowers the starting pit by its flat increment in the corridor fixture, while this contributor preserves the pit elevation and minimizes its explicitly stated cut objective. Tests retain and compare both outputs and the common drainage corridor; they do not claim general Whitebox elevation or path-cost identity.</p>
<p><code>terrain-upstream-scale.spec.ts</code> compares D8 and branching accumulation over four owned tiles against the whole-domain operator at 65,536 cells, with deliberately poisoned halo samples. It also covers 16,384-cell forward/reverse chains, 16,384-cell hierarchy/DEM processing, selected-pit breaching and 256-basin/profile reductions on a 65,536-cell domain, and the resident preprocessing composition. Timing messages include compilation, submission, readback and test assertions and are smoke-test evidence, not isolated GPU throughput benchmarks. One headless Chromium run measured 625 ms for whole-domain plus tiled D8, 486 ms for the same branching case, 268 ms for combined 16,384-cell hierarchy/DEM processing, 98 ms for 64-pit breaching, and 361 ms for 256-basin/profile processing. Pipeline caches and CPU assertion costs affect these numbers. Inspect unresolved status on larger or deeper problems; none of these contributors falls back to a CPU algorithm.</p>
<h2 id="separate-phase-measurements">Separate phase measurements</h2>
<p>The opt-in <code>terrain-processing-benchmark.spec.ts</code> covers all six terrain roadmap rows at 64 and
16,384 cells. Its raw phase record
includes source hashes, device limits, initial allocation/preparation/upload, graph declaration,
synchronous compilation, first submit/fence, three repeated in-place upload/submit samples, full
output readback, native GPU timestamps and actual compiled transient allocation. Run it with
<code>yarn test-benchmarks modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing-benchmark.spec.ts</code>.
The launcher enables benchmark flags, uses one worker and forwards the selected file.</p>
<p>The following measurements predate parallel depression activation and window-cell breach search; rerun the benchmark for their current timing and scratch usage. The Apple WebGPU/Metal device measured the following at 16,384 cells. Both timing columns are
medians of three repeated submissions, and scratch excludes caller inputs/outputs and driver
allocations. GPU timestamps separate compute passes and therefore describe the instrumented run.</p>
<table>
<thead>
<tr>
<th>Workload</th>
<th align="right">Submit/fence wall time (ms)</th>
<th align="right">GPU node time (ms)</th>
<th align="right">Resident scratch (bytes)</th>
</tr>
</thead>
<tbody>
<tr>
<td>Bounded breaching, 64 pits</td>
<td align="right">0.9</td>
<td align="right">0.324</td>
<td align="right">65,536</td>
</tr>
<tr>
<td>Directed-chain transport</td>
<td align="right">4.4</td>
<td align="right">2.959</td>
<td align="right">66,844</td>
</tr>
<tr>
<td>Nested depression hierarchy, one query stage</td>
<td align="right">52.2</td>
<td align="right">50.610</td>
<td align="right">655,872</td>
</tr>
<tr>
<td>128 basin summaries and stream profiles</td>
<td align="right">2.6</td>
<td align="right">0.512</td>
<td align="right">853,504</td>
</tr>
<tr>
<td>Vertical DEM fit, independent errors</td>
<td align="right">8.7</td>
<td align="right">6.580</td>
<td align="right">525,312</td>
</tr>
<tr>
<td>D8 accumulation across two owned regions</td>
<td align="right">2.6</td>
<td align="right">0.815</td>
<td align="right">786,460</td>
</tr>
</tbody>
</table>
<p>At 64 cells, submit/fence medians range from 0.7 to 2.1 ms; the directed-chain CPU reference is
below the browser timer resolution. At 16,384 cells that CPU recurrence takes 0.3 ms, less than
the measured GPU transport submission: these cases establish no GPU speed advantage. The
nested hierarchy exposes the serial activation cost that a monotone single-basin surface can
hide. Repeated samples reupload identical input bytes and reuse the compiled graph; they measure
the update path without changing topology. Full output assertions pass, while upstream and
adversarial tests above establish numerical semantics. These observations supplement the larger
65,536-cell correctness workloads; they do not establish a general device or throughput limit.</p>
<h2 id="executable-computation-lenses">Executable computation lenses</h2>
<p>These examples execute the public contributors on small synthetic grids and capture actual GPU results, kernels, and command graphs.</p>
<h3 id="gputerrainbreach">GPUTerrainBreach</h3>
<p>Scratch and caller bindings are validated before graph declarations. elevationDecrement must round
to a finite float32 value.</p>
<p>{/* lens:GPUTerrainBreach */}</p>
<p><a href="/luma-contributors/fn/terrain-breach">View Depression breaching (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-breach">View Depression breaching (graph)</a></p>
<h3 id="gputerrainbranchingflow">GPUTerrainBranchingFlow</h3>
<p>Branching flow remains resident and is bounded by 32,768 command nodes and actual device bindings.
Give each instance in a shared graph a distinct <code>id</code>. Analysis-owned scratch such as
<code>&#x3C;id>-state</code> and <code>&#x3C;id>-internal-status</code> uses the first free numbered suffix when its preferred
ID is occupied. With kernel recording enabled, contributor <code>terrain-branching-flow</code> in graph
<code>gpu-terrain-terrain-branching-flow</code> requests <code>terrain-branching-flow-status</code> for its four-word
gate status. On a collision, it tries <code>terrain-branching-flow-internal-status</code> and then its
numbered suffixes starting at <code>-1</code>.</p>
<p>The public contributor exposes <code>getCommandNodes(graph)</code>. Resident tiled composition obtains the
four-word iteration gate status through an internal module factory; the former internal
<code>getCommandNodesWithIterationStatus</code> class method is no longer exposed. Both paths use the same
validated contributor and kernel builder, including cached construction-time distance declarations.
This keeps private gate ports out of the public class without changing status words or graph nodes.</p>
<p>{/* lens:GPUTerrainBranchingFlow */}</p>
<p><a href="/luma-contributors/fn/terrain-branching-flow">View Branching flow transport (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-branching-flow">View Branching flow transport (graph)</a></p>
<h3 id="gputerrainflowfractions">GPUTerrainFlowFractions</h3>
<p>Materializes eight fractions and eight edge lengths per cell from elevation, D8 fallback directions
and routing parameters; unresolved receivers retain NaN fractions. See <a href="#branching-consumers">inputs, outputs and units</a>.</p>
<p>{/* lens:GPUTerrainFlowFractions */}</p>
<p><a href="/luma-contributors/fn/terrain-flow-fractions">View Branching flow fractions (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow-fractions">View Branching flow fractions (graph)</a></p>
<h3 id="gputerraindepressionhierarchy">GPUTerrainDepressionHierarchy</h3>
<p>Builds a sublevel-set merge tree and stage curves from elevation and explicit outlets; inspect
capacity overflow before using the hierarchy. See <a href="#depression-hierarchy-and-stage-curves">inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUTerrainDepressionHierarchy */}</p>
<p><a href="/luma-contributors/fn/terrain-depression-hierarchy">View Depression hierarchy (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-depression-hierarchy">View Depression hierarchy (graph)</a></p>
<h3 id="gputerraincatchmentsummary">GPUTerrainCatchmentSummary</h3>
<p>Aggregates basin statistics and directed stream profiles, with separate per-cell profile status and
optional scalar resolution diagnostics. See <a href="#basin-summaries-and-profiles">inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUTerrainCatchmentSummary */}</p>
<p><a href="/luma-contributors/fn/terrain-catchment-summary">View Catchment summary (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-catchment-summary">View Catchment summary (graph)</a></p>
<h3 id="gputerraindemcoregistration">GPUTerrainDEMCoregistration</h3>
<p>Fits a median vertical shift on stable cells by default. Optional horizontal, Nuth–Kääb and tilt
models report a fitted transform and can publish scalar status. See <a href="#dem-comparison">inputs, outputs and
limits</a> and <a href="#dem-registration-models">DEM registration models</a>.</p>
<p>{/* lens:GPUTerrainDEMCoregistration */}</p>
<p><a href="/luma-contributors/fn/terrain-dem-coregistration">View DEM coregistration (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-dem-coregistration">View DEM coregistration (graph)</a></p>
<p><a href="/luma-contributors/lens/gpu-terrain.terrain-dem-coregistration.horizontal">View terrain dem coregistration horizontal (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-terrain.terrain-dem-coregistration.horizontal">View terrain dem coregistration horizontal (graph)</a></p>
<h3 id="gputerraintiledflow">GPUTerrainTiledFlow</h3>
<p><code>execution: 'auto'</code> selects resident flow when the global eight-fraction plane fits the views'
graph device, otherwise bounded D8 tile/boundary reconciliation. <code>execution: 'resident'</code> and all
branching routing use the resident route; <code>execution: 'tiled'</code> requires D8.
<code>getExecutionPlan(device)</code> returns the requested and selected execution, fraction-plane bytes and
command-node estimate without declaring resources. <code>selectedExecution</code> and <code>estimatedCommandNodeCount</code>
describe the views' graph device; <code>worstCaseCommandNodeCount</code> retains the conservative cross-device
bound. Admission and declaration use the same selector. The selected estimate, including optional
status allowances, must be at most <strong>32,768 command nodes</strong>. Sequence nodes can expand into multiple
GPU commands, so this bound does not cap the number of dispatches or submitted commands.</p>
<p>Resident routing accepts at most <strong>536,870,911 global cells</strong> (<code>floor((2^32 - 1) / 8)</code>), because its
eight-fraction plane is uint32 indexed. Tiled D8 accepts at most <strong>4,294,967,295 global cells</strong>
(<code>2^32 - 1</code>); each grid axis is at most <strong>2,147,483,646</strong>. A <strong>32768 × 16384</strong> grid has 536,870,912
cells and belongs on the tiled side: 512 disjoint 1024 × 1024 owned cores have a conservative
3,072-command-node estimate. This is a host plan, subject to the actual device binding checks.</p>
<p>On tiled D8, each owned tile forest and the combined coarse boundary forest contain at most
<strong>536,870,911 cells</strong>. Tile index arrays have at most <strong>4,294,967,295 scalar uint32 words</strong>.
The dominant tile and boundary tour-sum planes each use <strong>32 bytes per forest cell</strong>; these and
each rectangle/row-band/column-band index binding must fit both <code>maxStorageBufferBindingSize</code>
and <code>maxBufferSize</code> on the actual device. Caller views must also satisfy their binding limits.
These constraints apply together; the global cell ceiling alone does not certify a request.
Tiled D8 keeps maximum-tile scratch plus a coarse boundary forest; caller inputs/outputs remain
resident. Host paging and branching reconciliation remain open.</p>
<p>{/* lens:GPUTerrainTiledFlow */}</p>
<p><a href="/luma-contributors/fn/terrain-tiled-flow">View Tiled flow accumulation (result)</a></p>
<p><a href="/luma-contributors/fn/terrain-tiled-flow">View Tiled flow accumulation (graph)</a></p>
<h2 id="addpointcloudtreecrownsrecipe"><code>addPointCloudTreeCrownsRecipe</code></h2>
<p>Import <code>addPointCloudTreeCrownsRecipe</code> from <code>@luma-contributors/analysis/gpu-terrain</code>
and call it with a command graph, packed classified returns, a fixed point-cloud grid and
caller-owned packed outputs. Positions are local planar <code>float32x3</code> XYZ in metres. A declared
frame unit must have <code>metersPerUnit = 1</code>. Supply metre coordinates when unit metadata is absent.
Each source row has one <code>uint32</code> classification. Supply a one-word <code>uint32</code> <code>groundClass</code> view,
for example from <code>Uint32Array.of(2)</code>. Ground classification for surface construction and point
gather follows the same code on every submission.</p>
<p>The raw canopy is the highest finite Z in each cell minus its lowest finite ground-class Z.
Cells without ground or with a nonfinite float32 difference are outside the eligible domain.
The finite raw canopy must reach the inclusive height cutoff. The published luma.gl raster
convolution averages each eligible centre with its eligible orthogonal neighbours and preserves
invalid centres. <code>GPUTerrainSummits</code> then finds metric-disc maxima, resolving equal candidates
in the disc by smaller row-major index. A connected flat top can supply multiple seeds. At a
radius of 1.25 m on 1 m cells, the 3 × 2 canopy <code>[8, nodata, 8; 8, 8, 8]</code> supplies IDs 1 and 3.</p>
<p><code>GPURasterWatershedSegmentation</code> floods the inverted smoothed canopy using four-connected FIFO
priority order. A seeded component can be filled to its full eligible extent. Nodata and
unseeded components are unassigned. Each label is the row-major summit cell index plus one.
An unassigned cell or point has label <code>0xffffffff</code> and validity zero. Original source points
retain their row order and receive a label when they are finite, non-ground, in an assigned
cell and their own float32 height above its DTM reaches the same cutoff. Point gather uses the
same half-open world faces as surface construction, including interior Y boundaries for
southward rows.</p>
<p>{/* lens:addPointCloudTreeCrownsRecipe */}</p>
<p>Computation lens coverage is pending (RO-PC-04).</p>
<h3 id="addpointcloudtreecrownsrecipe-parameters"><code>addPointCloudTreeCrownsRecipe</code> parameters</h3>
<p>Upload the three float32 values from <code>getGPUPointCloudTreeCrownsParameterValues(settings)</code> to
the <code>parameters</code> view (<code>GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH</code>).</p>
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
<td><code>minimumHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Positive, inclusive raw canopy and point-height cutoff in metres. Defaults to 2.</td>
</tr>
<tr>
<td><code>radius</code></td>
<td><code>number</code></td>
<td>Positive summit search radius in metres.</td>
</tr>
<tr>
<td><code>minimumDrop</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative minimum drop on the summit disc's boundary ring in metres. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>Input contents, including <code>groundClass</code> and <code>parameters</code>, can change on replay. Grid origin,
shape, spacing and row direction follow <code>GPUPointCloudSurfaces</code> and are fixed at declaration,
along with view shapes, the spatial context, table capacity and work budgets. Square cell sizes
range from 2⁻⁶⁰ through 2⁵⁴ metres. The FIFO route accepts up to 16,384 cells and its
<code>maximumSteps</code> pop budget ranges from 1 through the cell count, which is also the default.
<code>maximumRadiusPixels</code> ranges from 1 to 64 and defaults to 16. The core 128 MiB packed-position
binding envelope and device binding limits also apply.</p>
<h3 id="outputs-and-completeness">Outputs and completeness</h3>
<ul>
<li><code>output.crowns</code> and <code>output.points</code> hold one <code>uint32</code> label and validity word per grid cell
and original point, respectively.</li>
<li><code>output.trees</code> holds marker IDs, packed summit X/Y and smoothed summit height, assigned cell
and point counts, and the maximum raw canopy height among the assigned cells. Read the
ascending prefix of length <code>trees.status.count</code>, and use <code>requiredCount</code> and <code>overflow</code> to
detect truncation. Capacities range from zero through the cell count. Zero-capacity table
columns can be empty views at the ends of graph-owned buffers. Crown and point labels,
<code>requiredCount</code> and the overflow flag still publish.</li>
<li><code>output.status</code> reports <code>code</code>, <code>radiusClamped</code>, <code>converged</code>, <code>iterationLimitReached</code> and
<code>complete</code>. Malformed runtime parameters give an empty result and <code>code = 1</code>. Flood budget
exhaustion leaves only marker assignments and their partial summaries. <code>complete = 1</code>
requires valid runtime settings, an unclamped radius, flood convergence and full table
capacity.</li>
<li>The recipe result includes caller-owned outputs, named status stages, raster grid metadata,
and intermediate views for raw canopy, smoothed canopy, validity and summit markers.</li>
</ul>
<h3 id="synthetic-lidr-comparison">Synthetic lidR comparison</h3>
<p>The separate comparison uses an original synthetic 14 × 5 plot and its cross-smoothed 1 m
canopy grid for both methods. It uses lidR <code>locate_trees(lmf(ws = 2.5, hmin = 2, shape = "circular"))</code>
and <code>dalponte2016(th_tree = 2, th_seed = 0.60, th_cr = 0.55, max_cr = 10)</code>. The watershed
reference seeds are (23.5, 33.5) and (30.5, 33.5). Dalponte applies height tests relative to
the seed and evolving region mean, plus seed-relative constraints. The 3 m skirts fail its
seed-relative height tests and remain in the watershed masks. Expected pixel IoUs are 4/6
and 3/5 for the taller and shorter crowns. The comparison allows a one-cell displacement on
the tall plateau and requires coincidence at the single peak.</p>
<p>To measure the comparison, capture the headless <code>tree-crowns.spec.ts</code> console transcript with
<code>VITE_COMPARE_TREE_CROWNS_LIDR=1</code>. Run
<code>Rscript modules/analysis/test/gpu-pointcloud/tree-crowns/compare-lidr.R &#x3C;transcript></code>.
The script reads labels and summit coordinates from the <code>CROWNCHAIN_LIDR_V1</code> record, checks
the independent masks and the projected metre grid, and reports displacement and IoU.</p>`};export{e as default};