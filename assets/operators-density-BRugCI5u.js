var e={slug:`api/gpu-spatial-analysis/operators-density`,title:`GPU Spatial Analysis: Density & interpolation`,html:`<h1 id="density--interpolation">Density &#x26; interpolation</h1>
<h3 id="gpupointdensity"><code>GPUPointDensity</code></h3>
<p>Chunked positions and weights use fixed tile scratch for packed hexagon/masked routes, controlled by
scratchTileSize. Shared grid outputs remain packed; fixed-point scale and counts span all chunks.</p>
<p>Bins points into grid or hexagon cells and writes a per-cell count, sum or mean raster.</p>
<p><a href="/luma-contributors/fn/point-density">View Point density (result)</a></p>
<p>Bins points into a square grid (<code>GPUGridBinning</code>, <code>GPUGridAggregation</code>) or pointy-top hexagons
(keys kernel plus <code>GPUGroupAggregation</code>) and writes per-cell counts, sums, means, a heatmap field,
its <code>[min, max]</code> extent, a histogram, and an optional <code>r32float</code> texture. Bounds and hexagon radius
may be GPU views; the field can be smoothed with a per-frame <code>GPUConvolution</code> kernel. Instead of a full
<code>kernel</code>, pass a separable <code>separableKernel: {horizontal, vertical}</code> (one of the two is required), which smooths
in two 1D passes.</p>
<p>Rectangular grid bounds accept ordered endpoints that are finite in float32, including
<code>[-3e38, 0, 3e38, 1]</code>. When any encoded endpoint has magnitude at least <code>2^125</code>, counts and
weight sums use the same row-major cell keys. On each axis that reaches the threshold, the
key uses exact edge comparisons on the encoded coordinates. An interior boundary belongs to
the cell on its upper side and the inclusive maximum belongs to the last cell of a nondegenerate
axis. Ordinary rectangular frames use the published float32 grid route for counts and atomic sums.</p>
<p>Bounds are captured once at construction. Literal tuples are copied, so later caller mutation
does not change validation, node estimation or the emitted domain. A GPU bounds view retains
its identity and selects the ordinary or wide result from the encoded bounds on each replay.</p>
<p><strong>This is binned counting, not a kernel density estimate.</strong> <code>output.values</code> is the count (or weight
sum or mean) per cell, so it changes with <code>gridSize</code> and is not an intensity per unit area or a
probability density. Optional <code>smoothing</code> convolves that field with a kernel whose radius and sigma
are in <strong>cells</strong>, not ground units, using a zero boundary: kernel mass leaks out of the domain, so the
field is underestimated within about two sigma of the border, and a grid whose cells are not square on
the ground smooths anisotropically. For intensity per unit area, a bandwidth in ground units, a
choice of kernels, and edge correction use <a href="#gpukerneldensity"><code>GPUKernelDensity</code></a>. <code>spatialContext</code>
is planar/native only (omitted means planar/native); longitude/latitude throws, so project first.
It measures area, so <code>local-azimuthal-equidistant</code> frames throw.</p>
<p>Weighted sums default to <code>sumAccumulation: 'auto'</code>, which always selects the deterministic
Weighted sums default to <code>sumAccumulation: 'auto'</code>, which selects the deterministic <code>'workgroup'</code>
path. Each weight is quantized to one power-of-two unit derived from the largest weight and the
row count, then added as an exact 96-bit integer. These sums are bitwise identical across row
orders and chunkings and are the nearest float32 values to the exact sums of the quantized weights.
Weights smaller than about <code>2^(h - 71)</code> times the largest (<code>h</code> is the bit length of the row count)
may round to zero. The fixed-point table uses 12 bytes per cell and is limited to 11,184,810 cells.
The table and all other scratch and output bindings must fit the device.</p>
<p>On ordinary rectangular frames, <code>'atomic'</code> uses the published float atomic reducer, which can
differ between runs in the last bits. Wide rectangular frames use the published fixed-order
grouped reducer over the cell keys. Its command estimate counts spans between distinct position
and weight chunk boundaries, counting each shared boundary once. The contributor admits at most
4,294,967,295 input rows and a 32,768-command estimate across chunks, tiles and grouped-sum
partitions.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointDensity} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointDensity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">extent</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">histogram</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">texture</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> viewport</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> kernel</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointDensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, weights, bounds: viewport.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  statistic: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  smoothing: {kernel: kernel.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), kernelWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, kernelHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values, extent, histogram, texture}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p><code>mask</code> is an optional per-row <code>uint32</code> view with the same length as <code>positions</code>. Rows whose mask
is <code>0</code> are excluded from count, sum, mean, smoothing input, extent and histogram; any nonzero value
includes the row, like the mask inputs of <code>GPURegionStatistics</code> and <code>GPUFlowAggregation</code>. Contents
are per-frame and rewriting them never recompiles. Hexagon binning reads the mask in its keys
kernel; grid binning adds one pass that writes masked positions as NaN into a transient copy.
Without <code>mask</code> the graph is unchanged. Pass a residency arena <code>liveMask</code>, or
<code>GPUTimeWindowFilter.outputMask</code>, to get time- or tile-gated density without poisoning position
columns.</p>
<p><code>getGPUPointDensityHexagonGridSize</code> sizes a hexagon lattice that covers given bounds, and
<code>GPU_POINT_DENSITY_HEXAGON_WGSL</code> lets render shaders place hexagon bins. The default cube
assignment uses column zero if rounding picks a negative column for a point at or to the right
of the lattice origin.</p>
<p><code>createGPUPointDensityGaussianKernel</code> and <code>createGPUPointDensityGaussianKernel1D</code> return
normalized smoothing weights. If the Gaussian denominator <code>2 * sigma * sigma</code> underflows to zero,
the center weight is one and all other weights are zero.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUPointDensity */}</p>
<p><a href="/luma-contributors/fn/point-density">View Point density (datum)</a></p>
<p><a href="/luma-contributors/fn/point-density">View Point density (formula)</a></p>
<p><a href="/luma-contributors/fn/point-density">View Point density (kernel)</a></p>
<p><a href="/luma-contributors/fn/point-density">View Point density (graph)</a></p>
<h3 id="gpuprogressivedensity"><code>GPUProgressiveDensity</code></h3>
<p><code>GPUProgressiveDensity</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> updates an
unsmoothed rectangular grid as batches arrive. For each cell, <code>output.values</code> is the observed
count or sum and <code>output.upperBound</code> adds <code>remainingRowCount * maximumContribution</code>. Both
endpoints are inclusive. The bounds hold in any caller-defined population order. Each cell's
upper bound allows the entire unseen contribution to land in that cell.</p>
<p>Zero <code>state.progress</code> and <code>state.sum</code> before the first batch. Put them in separate caller-owned,
non-transient buffers, disjoint from inputs and outputs. Keep all writable ranges disjoint and
aligned. Submit consecutive offsets on one queue, with each row appearing once. Reuse the graph
for batches of its input shape. For a different shape, import the same retained buffers into a
graph for that shape. Keep the grid, bounds, population size, weighting mode and contribution cap
fixed across the population. <code>rowOffset</code> is the first row in the batch and <code>remainingRowCount</code>
counts rows still unseen after the batch.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Packed format and layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td>One <code>float32x2</code> planar XY per batch row.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Optional <code>float32</code> integer in <code>[0, maximumContribution]</code> per batch row. For unweighted counts omit it and declare a cap of 1.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Three <code>uint32</code> words in the order emitted by <code>getGPUProgressiveDensityBatchParameterValues</code>.</td>
</tr>
<tr>
<td><code>state.progress</code></td>
<td>Three <code>uint32</code> words for consumed rows, rejected weights and the cap encoded as cap plus one.</td>
</tr>
<tr>
<td><code>state.sum</code></td>
<td>One running <code>uint32</code> total per row-major cell.</td>
</tr>
<tr>
<td><code>output.values</code>, <code>output.upperBound</code></td>
<td>One <code>float32</code> per row-major cell in each field.</td>
</tr>
<tr>
<td><code>output.rowCount</code>, <code>output.coverage</code></td>
<td>One <code>uint32</code> count of admitted rows with valid contributions and one <code>float32</code> fraction of the population. Coverage is 1 for an empty population.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>Required one-row <code>uint32</code> views for <code>complete</code>, <code>approximation</code> and <code>invalidCount</code>.</td>
</tr>
</tbody>
</table>
<p>Off-grid and nonfinite positions add zero mass and still advance coverage if their weights are
valid. An empty batch at the next offset publishes the current prefix and can initialize the
cap. Empty position and weight views may start at the end of their buffers. A replay, gap,
inconsistent remaining count or changed cap leaves the accepted prefix in place. Before a valid
initial declaration both grid fields are NaN. An invalid weight in an admitted batch increments
<code>invalidCount</code>, clears both flags and leaves both fields NaN until the caller resets the state.</p>
<p><code>approximation</code> marks a usable partial interval. <code>complete</code> certifies that all rows have been
counted and the endpoints have collapsed to the same density. At completion the field matches
the words of ordinary unsmoothed rectangular <code>GPUPointDensity</code> for finite positions using count
or atomic sums. Both contributors use the upstream float32 cell assignment, which can move a
point across an exact geometric cell edge. For example, with two columns spanning −1 to 1, the
point −2⁻²⁶ can map to the right cell if subtraction rounds to nearest.</p>
<p>The grid and population each allow up to 16,777,216 cells or rows. The population size times the
contribution cap must be at most 16,777,216 (2²⁴). Use ordered finite literal bounds whose
float32-rounded endpoint magnitudes are strictly less than 2¹²⁵. Within the supported range,
<code>GPUPointDensity</code> chooses how to represent those bounds for both batch and census binning. Each
batch uses up to seven storage bindings per shader stage and eleven command nodes. Position
scratch uses eight bytes per batch row, and weighted validation adds four bytes per row. All
packed views and scratch bindings must fit device binding and allocation limits.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUProgressiveDensity */}</p>
<p>{/* parameters: GPUProgressiveDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuprogressivedensity-parameters"><code>GPUProgressiveDensity</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUProgressiveDensity</code>.</p>
<ul>
<li>Packer: <code>getGPUProgressiveDensityBatchParameterValues({ rowOffset, remainingRowCount, maximumContribution })</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUProgressiveDensityBatchParameterValues({   rowOffset,   remainingRowCount,   maximumContribution })</code>:</p>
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
<td><code>rowOffset</code></td>
<td><code>number</code></td>
<td>First row of the batch in the caller's population ordering.</td>
</tr>
<tr>
<td><code>remainingRowCount</code></td>
<td><code>number</code></td>
<td>Number of rows still unseen after this batch.</td>
</tr>
<tr>
<td><code>maximumContribution</code></td>
<td><code>number</code></td>
<td>Maximum contribution of any row to a cell, in density units. Use 1 for unweighted counts.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpustudywindowpreparation"><code>GPUStudyWindowPreparation</code></h3>
<p>Prepares a reusable polygon study window: oriented edges, bounds, area, perimeter and sampling cells for window-aware statistics, replayed each encoding.</p>
<p><a href="/luma-contributors/fn/study-window-preparation">View Study window preparation (result)</a></p>
<p>Prepares one valid polygon or multipolygon, including holes and disconnected islands, as a reusable
<code>studyWindow</code> handle for point-pattern statistics and kernel-density edge correction. Add the
preparation to the graph before adding its consumers. One handle belongs to one graph; declaring
it a second time throws, including in the same graph. <code>isDeclaredIn(graph)</code> reports its declaration.</p>
<p>The first submitted encoding captures a persistent geometry snapshot. <code>invalidate()</code> or a true
CPU <code>rebuildWhen(parameters)</code> requests a new generation. Its applied generation is committed only
after the complete preparation executes, so discarded encodings and abandoned prefixes retry
automatically. Published preparation stages replay against that snapshot every encoding; geometry
refresh alone is GPU-gated. This repeats preparation work and adds one copy of each geometry view
plus 1,072 fixed generation bytes per handle (1,024-byte immutable byte lookup,
32-byte request and 16-byte state), excluding geometry copies and dispatch-gate storage.
Each recorded encoding captures its own generation request without a queue write or a new allocation.
Ring summaries initially process at most two rings per invocation, followed by compensated pairwise
reductions. Scratch holds 11 float32 words per rounded-up ring pair:
<code>11 * ceil(ringCount / 2) * 4</code> bytes. Each geometry copy and scratch plane must fit
<code>min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)</code>; exceeding the
binding limit is rejected before allocation. These costs retain the same geometry view lengths.
Changed geometry needs invalidation, otherwise consumers deliberately reuse the previous geometry.
Consumers evaluate their
current inputs on every encoding. Changing view lengths requires a new handle and graph.
<code>destroy()</code> frees the handle's buffers and allows re-adding it; destroy compiled graphs using it
first. <code>getViews(graph)</code> throws until this handle has been declared in that graph.</p>
<p>If preparation node construction/allocation fails, owned allocations are cleaned up and
<code>isDeclaredIn(graph)</code> stays false. A later failure while <code>graph.add(studyWindow)</code> registers the
returned nodes cannot be observed by that callback: call
<code>studyWindow.recoverFailedDeclaration()</code>, discard the partially registered graph, and retry on a
fresh graph. Do not recover a successfully submitted graph. Failed graphs may retain imported
IDs even after construction cleanup. Reuse persistent caller buffers through the fresh graph's
public canonical <code>importGPUData</code> imports with <code>GPUData</code> wrappers covering the same original
format/range, and pass equivalent fresh views to consumers. Recreate transient producers, views
and preparation handles in the fresh graph. Caller-owned storage is retained; only owned
allocations are freed. This failure/retry path is distinct from discarded encodings, whose
unapplied generations retry automatically.</p>
<p>The first encoding and first encoding after explicit invalidation bypass <code>rebuildWhen</code>; other
encodings call it once. <code>encodedBuildCount</code> counts CPU refresh-request encodings, including
discarded requests; automatic GPU retries and replayed builds do not increment it.</p>
<p>The props and handle accept a frame type parameter, for example
<code>GPUStudyWindowPreparation&#x3C;{geometryChanged: boolean}></code>; use that type on <code>GPUCommandGraph</code> too.
The default is <code>unknown</code>; <code>invalidate()</code> alone also works with a void graph. See the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts">execution guide</a> for a typed <code>rebuildWhen</code> example. No additional invalidation is
needed after discarding an encoding. Use one active resumable execution per handle/graph.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUStudyWindowPreparation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStudyWindowPreparation>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">windowPositions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">featureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">windowFeatureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">polygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">windowPolygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">ringOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">windowRingOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">spatialContext</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> windowSummary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> studyWindow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUStudyWindowPreparation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: windowPositions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  featureOffsets: windowFeatureOffsets, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// exactly two entries: one feature</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygonOffsets: windowPolygonOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ringOffsets: windowRingOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spatialContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  samplingGrid: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {summary: windowSummary} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional caller-owned float32[8] readback copy</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(studyWindow);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Pass studyWindow to consumers added after this preparation.</span></span></code></pre>
<p>The geometry uses the GeoArrow polygon layout: the first ring of each polygon is its shell,
regardless of winding. Only planar frames are supported. Project longitude/latitude positions first
with <code>GPULocalFrame.projectArray</code>, using the same frame as the observations. The polygon must be
valid; consider <code>GPUGeometryValidity</code>. Self-intersections or overlapping polygons invalidate the
fan identity used by consumers.</p>
<p><code>GPURectangleClip</code> polygon output can feed the preparation directly, including empty polygon and
ring slots. A ring with fewer than three vertices, or exactly zero orientation for every triangle
<code>(first, vertex, next)</code> in its fan, is degenerate. Such rings contribute no area, perimeter, edge
count, bounding box or uncertainty flag; their oriented edges are NaN. The constructor still needs
at least three vertex rows and one ring slot. An all-degenerate window is legal and produces EMPTY
at encode time. The raster sampler reads raw positions, so degenerate rings can only add boundary
flags (extra exact inclusion tests), never change coverage.</p>
<p>The GPU copies oriented edges with the interior on their left and computes the eight-float
<code>GPU_STUDY_WINDOW_SUMMARY</code> row: <code>[minX, minY, maxX, maxY, area, perimeter, edgeCount, flags]</code>.
Area subtracts holes; perimeter includes them. Flag 1
(<code>GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN</code>) indicates a ring area within a conservative f32
rounding bound of zero, or non-finite orientation; flag 2 (<code>GPU_STUDY_WINDOW_FLAG_EMPTY</code>) indicates
non-finite or non-positive total area. Ring areas use a fixed pairwise reduction of determinants
relative to the first vertex. The orientation bound is
<code>8 * epsilon_f32 * (1 + ceil(log2(vertexCount))) * sum(abs(products))</code> on doubled area.</p>
<p><code>samplingGrid</code> is compile-time, defaults to <code>[256, 256]</code>, and must contain positive integers with a
product no larger than 1048576. The sampler compacts inside or boundary cells in row-major order;
bit 31 marks a boundary cell that needs an inclusion test. <code>crossingCapacity</code> is forwarded to
<code>GPUPolygonRasterization</code> and defaults to <code>4 * samplingGrid[1] * ringCount</code>; size it for polygons
with many crossings per row. On crossing overflow, a slower exact GPU center test preserves
sampler coverage. <code>slabEntryCapacity</code> controls the optional edge index, whose overflow
falls back to walking edges. <code>getViews(graph)</code> exposes the edge, summary, slab and sampler views;
its packed view is internal to consumers.</p>
<p>All preparation runs on the GPU. Each rebuild's fixed ring tree costs O(V log V); sampler cost
also depends on the grid and crossing capacity.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUStudyWindowPreparation */}</p>
<p><a href="/luma-contributors/fn/study-window-preparation">View Study window preparation (datum)</a></p>
<p><a href="/luma-contributors/fn/study-window-preparation">View Study window preparation (kernel)</a></p>
<p><a href="/luma-contributors/fn/study-window-preparation">View Study window preparation (graph)</a></p>
<h3 id="gpulinedensity"><code>GPULineDensity</code></h3>
<p>Sums line length per grid cell, optionally dividing by cell area. Grid placement and cell sizes
come from <code>getGPULineDensityParameterValues</code>; lengths use the spatial context's length unit.
In longitude/latitude, segments follow straight lines in degree coordinates and each cell piece
is measured by its great-circle endpoint distance. A segment from <code>(179, 0)</code> to <code>(-179, 0)</code>
therefore follows the literal 358-degree route. Optional one-row uint32
<code>output.status.antimeridianUncertainCount</code> counts segments with an absolute longitude jump
larger than 180 degrees, including segments outside the grid, and resets on every encoding.
The lengths retain that literal route; split or unwrap seam crossings before use when a short
seam-crossing path is intended. Densify long segments along their intended path because total
piece length can depend on the grid. <code>output.status.overflow</code> still reports dropped cell pieces.</p>
<h3 id="gpukerneldensity"><code>GPUKernelDensity</code></h3>
<p>Exact KDE and explicit Gaussian <code>method: 'binned'</code> accept packed inputs or chunked
<code>positions</code>. Supply optional <code>weights</code> and <code>mask</code> as packed views for packed positions, or as
explicit vectors with the same ordered chunk lengths as the position vector, including empty
chunks. An explicit single-chunk vector follows the vector rule. In <code>getExecutionPlan</code>, provide
<code>positionChunkLengths</code> and matching <code>weightChunkLengths</code> or <code>maskChunkLengths</code> for the vectors
you supply. Gaussian <code>method: 'auto'</code> requires packed inputs. Non-Gaussian <code>auto</code> resolves to
the exact route.</p>
<p>Estimates event intensity on a raster from points with a planar kernel, a ground-unit bandwidth and edge correction.</p>
<p><a href="/luma-contributors/fn/kernel-density">View Kernel density (result)</a></p>
<p>Maximum: <code>indexGridSize</code> has at most <code>getGPUGridIndexMaximumCellCount(device)</code> (<code>2^25 - 1</code> on a default device: <code>cells + 1</code> uint32 cell offsets in one 128 MiB binding) cells.</p>
<p>A true planar kernel density estimate on a raster, with the bandwidth in ground units. For each output
cell center <code>u</code> it evaluates <code>lambda(u) = sum_i w_i K_h(|u - x_i|)</code> over the points inside the kernel
support, where <code>K_h(d) = K(d / h) / h^2</code> is radially symmetric and integrates to one over the plane
(Silverman 1986, Density Estimation, Table 3.1):</p>
<table>
<thead>
<tr>
<th><code>kernel</code></th>
<th><code>K_h(d)</code> for <code>t = d^2 / h^2</code></th>
<th>Support</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'gaussian'</code> (default)</td>
<td><code>exp(-t / 2) / (2 pi h^2)</code></td>
<td>truncated at <code>5h</code>; lost mass <code>exp(-12.5)</code>, 3.7e-6</td>
</tr>
<tr>
<td><code>'quartic'</code> (biweight), alias <code>'bisquare'</code></td>
<td><code>3 / pi (1 - t)^2 / h^2</code></td>
<td><code>t &#x3C; 1</code></td>
</tr>
<tr>
<td><code>'epanechnikov'</code></td>
<td><code>2 / pi (1 - t) / h^2</code></td>
<td><code>t &#x3C; 1</code></td>
</tr>
</tbody>
</table>
<p><code>'bisquare'</code> is the name <code>GPUNeighborSearch</code> and <code>GPUSpatialWeightsTransform</code> use for the same shape (their weights are
normalised in one dimension, <code>15/16 (1 - z^2)^2</code>, where the density kernel is normalised over the plane). KDE accepts
either name for <code>kernel</code>; both run the same kernel and <code>kernel</code> reads back as <code>'quartic'</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKernelDensity, getGPUKernelDensityParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUKernelDensity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">grid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weightSum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">minY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">invalidCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">??</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {};</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> kdeParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kde'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKernelDensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32x2, planar frame with equal units on both axes</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional float32 (populations, counts); NaN or negative excludes the point</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: kdeParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// axis-aligned GPURasterMetadata; its width and height size the raster</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indexGridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// internal GPUGridIndex over the points</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indexBounds: [minX, minY, maxX, maxY], </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// must cover the points that should count</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    kernel: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quartic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    edgeCorrection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uniform'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// default</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    normalization: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'intensity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// default</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // bandwidthRule: 'scott', // optional automatic rule</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // bandwidthPopulation: 'included', // opt in; omitted defaults to 'all-finite'</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // Optional output.bandwidth: float32[1], output.bandwidthPopulationCount: uint32[1].</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {values, weightSum, status: {invalidCount}} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// weightSum and status are optional</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">kdeParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUKernelDensityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({bandwidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"> /* meters */</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid) </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKernelDensity} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUClassBreaks,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUColorScale,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUClassBreaksProps,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUColorScaleProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> kde</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKernelDensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// add this producer before the classification stages</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> breaksInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUClassBreaksProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> colorInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUColorScaleProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> kde.outputBand.storage.values;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUClassBreaks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">breaksInputs, values}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUColorScale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">colorInputs,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// exactly the same bounded view used by GPUClassBreaks</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  domain: breaksInputs.output.breaks,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  classCount: breaksInputs.output.classCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The readable pixel count is <code>grid.width * grid.height</code>. <code>kde.outputBand.storage.values</code> borrows that exact prefix, preserving its byte offset and buffer identity. Pass the same bounded view to both classification stages; size row-aligned color outputs to that pixel count. Spare allocation tails in <code>output.values</code> are unspecified and must not enter classification. For example, two equal-interval classes over <code>[2,4,6,8]</code> have edges <code>[2,5,8]</code>; reading an extra allocation sentinel of 1000 changes the legend to <code>[2,501,1000]</code>. Fixed/adaptive KDE capture ordinary options, tuples and nested output/status routing at construction while preserving GPU resource identities; input buffer contents remain live between submissions.</p>
<ul>
<li><strong>Grid.</strong> <code>grid</code> is a <code>GPURasterMetadata</code>: its <code>width</code> and <code>height</code> size the kernels (compile-time)
and the packer reads the placement from the same object, so pass the frame's grid to
<code>getGPUKernelDensityParameterValues(settings, grid)</code>. It must be axis-aligned (a rotated or sheared grid
throws). Output rows follow the grid's row order: row 0 is the grid's first row, the top row of a
north-up grid (<code>makeGPURasterMetadata</code> default, <code>affine[4] &#x3C; 0</code>) and <code>minY</code> when rows advance north
(<code>rowDirection: 'north'</code>). Cell <code>(x, y)</code> is evaluated at its center, from the outer corner of
cell (0, 0), half a cell in with <code>pixelInterpretation: 'point'</code>.</li>
<li><strong>Units and normalization.</strong> <code>normalization: 'intensity'</code> (default) sums event weights per unit area: points per square meter in a meter frame. <code>'probability'</code> divides by total included event weight (<code>output.weightSum</code>); this normalization alone does not guarantee a window integral of one. Values sample density at cell centers. Multiplying by cell area is midpoint quadrature, not an exact cell integral: one centered unit event with quartic bandwidth <code>.1</code> in a unit-area cell gives midpoint mass <code>3 / (pi * .1^2) ≈ 95.493</code>, although the continuous cell integral is 1. Refine cells relative to bandwidth to approximate integrals.</li>
<li><strong>Edge correction</strong> repairs the downward bias within one bandwidth of the study window, where kernel
mass falls outside the data region. <code>'uniform'</code> (default) divides each cell by <code>e(u)</code>, the kernel
mass inside the window (Diggle 1985; spatstat <code>density.ppp(edge = TRUE)</code>). <code>'diggle'</code> instead weights each point by <code>1 / e(x_i)</code> (Jones 1993; spatstat <code>diggle = TRUE</code>): event-wise correction conserves continuous window mass for the untruncated kernel. Uniform correction does not conserve mass for arbitrary event locations. For a single corner Gaussian event with <code>h = 1</code> in <code>[0,10]^2</code>, its untruncated integral is about <code>(ln 2)^2 ≈ .480453</code>; the infinite-quadrant limit is exactly <code>(ln 2)^2</code>. A 400 × 400 midpoint raster with radial truncation at <code>5h</code> gives about <code>.480429</code> for uniform and <code>.999996</code> for Diggle. Gaussian radial truncation and midpoint quadrature introduce separate errors; allowing for both, prefer fixed KDE's event-wise <code>'diggle'</code> when conserving window mass matters. <code>'none'</code> is the plain sum. The window is
<code>window</code> in <code>getGPUKernelDensityParameterValues</code> and defaults to the rectangle of the grid; with correction, points
outside the window are excluded and cells whose centers are outside are NaN. <code>e(u)</code> is closed form,
with no quadrature: normal-CDF differences for the gaussian, and an exact inclusion-exclusion of
four disk-clipped quadrant integrals for quartic and epanechnikov. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#encoded-coordinates-time-slices-and-overlap"><code>getGPUKernelDensityWindowOverlap</code></a> gives float64 rectangle overlap. For temporal overlap use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#encoded-coordinates-time-slices-and-overlap"><code>getGPUSpaceTimeTemporalWindowOverlap</code></a>. For a polygon, pass a <code>GPUStudyWindowPreparation</code> as the
compile-time <code>studyWindow</code> prop (default <code>'rectangle'</code>) and add it to the graph before the KDE.
Set <code>window: 'study-window'</code> in the parameter packer; slots 5–8 become NaN and polygon kernels
read the prepared window instead. A rectangle-mode operator given this sentinel with edge
correction produces NaN cells. Polygon windows work with <code>'exact'</code>, <code>'binned'</code> and <code>'auto'</code>.
Outside points are excluded and cells with centers outside W are NaN. Polygon <code>e(u)</code> uses
oriented fan decomposition, with analytic compact-kernel integrals and Gaussian quadrature
(2e-5 relative accuracy); only edges within the kernel support contribute corrections.
Uniform correction divides by <code>e(u)</code>; Diggle correction uses <code>w_i / e(x_i)</code>. Both retain the
rectangle small-mass guard (<code>mass > 1e-6</code>). The window must be valid (consider
<code>GPUGeometryValidity</code>) and in the same planar frame as the KDE. Window queries use absolute
frame coordinates, without subtracting <code>gridStart</code>. Polygon plus <code>edgeCorrection: 'none'</code>
throws <code>\${id} studyWindow is ignored without edge correction; set edgeCorrection to 'uniform' or 'diggle'</code>.</li>
<li><strong>Bandwidth.</strong> Per-frame <code>h</code> is in position units: Gaussian standard deviation for <code>'gaussian'</code>, support radius for <code>'epanechnikov'</code> and <code>'quartic'</code> / <code>'bisquare'</code>. With <code>bandwidthRule: 'scott'</code> or <code>'silverman'</code>, each encoding computes <code>h = kernelFactor * n_eff^(-1/6) * sqrt((varianceX + varianceY) / 2)</code>, with unbiased weighted covariance and <code>n_eff = (sum w)^2 / sum(w^2)</code>. The two rules coincide in two dimensions; the IQR-based one-dimensional Silverman rule is not used. <code>kernelFactor</code> is 1 for Gaussian, <code>2.40187391</code> for Epanechnikov and <code>2.77919324</code> for quartic/bisquare.
<code>bandwidthPopulation: 'all-finite'</code> is the default: moments use finite positions and finite nonnegative weights even outside <code>indexBounds</code> or the active edge window. Set <code>bandwidthPopulation: 'included'</code> to use the density's inclusion population instead, applying index bounds and the active rectangular/polygon edge window. Two centered reduction passes use a shared per-axis minimum among eligible positive-weight rows as their numerical origin, independent of grid placement. Zero-weight rows are eligible for the population count but do not choose the origin or add moment weight.
<code>parameters</code> slot 4 is ignored with an automatic rule. Optional <code>output.bandwidth</code> is one float32 row containing the resolved h; optional <code>output.bandwidthPopulationCount</code> is one uint32 row counting selected eligible rows, including zero weights, and requires <code>bandwidthRule</code>. These differ from <code>output.weightSum</code> (density's total included weight, in original weight units) and <code>output.status.invalidCount</code> (excluded density rows). The Gaussian unit triangle <code>(0,0),(1,0),(0,1)</code> gives h≈<code>.4807498568</code>. Adding <code>(1000,1000)</code> outside the index leaves included h unchanged, but default all-finite h becomes <code>396.718156</code>; density weightSum and included population count remain 3, while invalidCount is 1. With an automatic rule, insufficient effective sample size or zero spread yields NaN h and an all-NaN raster. Normal-reference rules can oversmooth clustered data; likelihood cross-validation and Diggle's selector are not provided.</li>
<li><strong>Exclusions.</strong> A zero <code>uint32</code> mask, non-finite position or weight, negative weight, or position
outside <code>indexBounds</code> excludes the row from density. Active edge correction also excludes
points outside its rectangular or polygon study window. <code>output.status.invalidCount</code> counts
each excluded row once. A nonzero mask makes a row eligible for density and automatic
bandwidth subject to the other inclusion rules. Eligible zero-weight rows still count toward
the population. The default all-finite bandwidth population can include a finite out-of-window
event. Choose <code>bandwidthPopulation: 'included'</code> to apply the density inclusion rules to it.</li>
<li><strong>Determinism and precision.</strong> The index is rebuilt every encoding, IDs are put back in ascending
row order inside each index cell by a stable sort of the rows by cell (linear in the row count, however many rows share a cell), and each cell sums in a fixed order (index row, column, ascending row), with no float
atomics. Distances use offsets from the grid's start corner to limit f32 cancellation; the f32 inputs
themselves are not recentered, so use local coordinates for fine resolution far from the origin.</li>
<li><strong>Chunked exact execution.</strong> Use one planar frame for positions, grid, index bounds and the
study window, with bandwidth in the same units. Both exact gathers round their search
endpoints outward. Chunked exact KDE schedules one nonempty chunk's index, stable sort and
gather at a time so index and sort scratch can be reused. Each gather adds a float32 subtotal
to a raster-sized accumulator. Probability normalization uses the total included weight across
all chunks, uniform correction applies after gathering, and Diggle correction applies to each
point before gathering. The different summation order can change the last float32 bits relative
to packed exact. When global scalar scratch exceeds a binding, scalar scratch is split across
chunks and split totals use fixed-point accumulation. Weighted Scott and Silverman bandwidths
can use a separate positive cross-term reduction to preserve the unbiased denominator when
one weight dominates.</li>
<li><strong>Chunked limits.</strong> Input and scratch bindings, including alignment prefixes, must fit the
device, as must the packed raster outputs and common index grid. Logical rows are limited to
4,294,967,295. The published sort limits an exact chunk to <code>2^31</code> rows before device limits
are applied. Binned and chunked exact declarations have a 32,768-command estimate limit.
The exact estimate is <code>512 + 128 * nonemptyChunkCount</code>, allowing at most 252 nonempty chunks.
Both packed and chunked exact frames write NaN density when the encoded support radius is
at least <code>2^64</code> position units, because its square overflows float32.</li>
<li><strong>Large bandwidths (<code>method</code>).</strong> The default <code>'exact'</code> gather costs <code>(5h / cell)^2</code> cells per point and
explodes when the bandwidth spans many cells. <code>method: 'binned'</code> (gaussian only; other kernels throw)
splits each included weight over the four nearest cell centers (linear, cloud-in-cell binning, Wand
1994) with the shared deterministic fixed-point accumulator, then blurs the bins along x and y with
three running-sum box blurs and one two-sided exponential pass per axis, variance-matched to
<code>(h / cell)^2</code> (Wells 1986; Kovesi 2010; the exponential cancels the boxes' fourth cumulant). The
cost is a few passes over the grid whatever the bandwidth; every bandwidth-dependent filter parameter
is computed on the GPU, so changing <code>h</code> never recompiles. Edge correction, normalization and NaN
rules are the same as <code>'exact'</code>. <code>method: 'auto'</code> builds both and the GPU picks one every encoding:
exact while <code>5h</code> is at most 32 cells on the larger axis, binned above when padding suffices.
The binned error bound requires the frame's effective bandwidth <code>h</code> to span at least <strong>3 cells
on both axes</strong>, including unequal cell dimensions. Optional one-row uint32
<code>output.status.bandwidthBelowThreeCells</code> is 1 when a binned frame violates that condition and
0 otherwise (including an exact frame selected by <code>'auto'</code>). It is recomputed every encoding
from the GPU-selected bandwidth when <code>bandwidthRule</code> is supplied. Error versus <code>'exact'</code>, in
units of <code>W / (2 pi h^2)</code> (<code>W</code> the included weight, the height of one point's kernel): at most
<code>r^2 / 4 + 0.016 + 1.4e-5 + 6e-8 (13 / r + 210)</code> with <code>r = cell / h</code> (<code>getGPUKernelDensityBinnedErrorBound</code>):
<code>r^2 / 4</code> from the linear binning, 0.016 from the filter shape, the rest from truncation and float32.
For example 1.9% at <code>h = 10</code> cells and 1.6% at <code>h = 64</code>; smooth fields err far less than one point. The
blur drops the mass that leaves its array, so it needs a margin of <code>2.5h</code> around the cells you read:
<code>binnedPadding</code> (default: the larger grid side, so <code>h</code> up to 40% of it) adds that margin and also
extends the region whose points are counted. <code>output.status.insufficientPadding</code> flags a <code>'binned'</code>
run that lacked it; <code>'auto'</code> falls back to the exact gather instead. The array costs
<code>(width + 2 binnedPadding + 2) * (height + 2 binnedPadding + 2)</code> cells of 20 bytes.</li>
<li>Pinned to <code>sklearn.neighbors.KernelDensity</code> (gaussian, epanechnikov), numpy (quartic), and
<code>scipy.integrate.dblquad</code> (window mass, edge-corrected fields); bandwidth rules to <code>scipy.stats.gaussian_kde</code>.</li>
<li><code>spatialContext</code> is planar/native only (omitted means planar/native). It measures area, so <code>local-azimuthal-equidistant</code> frames throw.</li>
</ul>
<p>Not provided: adaptive or space-time bandwidths, network KDE (see the network contributors), reflection
boundaries.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKernelDensity} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> deviceLimits</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maxBufferSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1024</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maxStorageBufferBindingSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1024</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1024</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shape</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pointCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  indexGridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'auto'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  binnedPadding: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exactPlan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUKernelDensity.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">shape, bandwidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6.4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, deviceLimits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> binnedPlan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUKernelDensity.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">shape, bandwidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6.40001</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, deviceLimits);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// exactPlan.route === 'exact'; binnedPlan.route === 'binned'.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Inspect .feasible and .constraints; physical view layouts are checked on construction/declaration.</span></span></code></pre>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUKernelDensity */}</p>
<p><a href="/luma-contributors/fn/kernel-density">View Kernel density (datum)</a></p>
<p><a href="/luma-contributors/fn/kernel-density">View Kernel density (formula)</a></p>
<p><a href="/luma-contributors/fn/kernel-density">View Kernel density (kernel)</a></p>
<p><a href="/luma-contributors/fn/kernel-density">View Kernel density (graph)</a></p>
<p>{/* parameters: GPUKernelDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpukerneldensity-parameters"><code>GPUKernelDensity</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUKernelDensity</code>.</p>
<ul>
<li>Packer: <code>getGPUKernelDensityParameterValues(settings, grid)</code>, writes <code>GPU_KERNEL_DENSITY_PARAMETER_LENGTH</code> (9) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The output grid: axis-aligned, with a nonzero finite cell size; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKernelDensityParameterValues</code>:</p>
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
<td><code>bandwidth</code></td>
<td><code>number</code></td>
<td>Kernel bandwidth <code>h</code> in position units (ground units). Positive and finite. Ignored (the GPU computes it) when <code>GPUKernelDensityProps.bandwidthRule</code> is set; pass any positive value.</td>
</tr>
<tr>
<td><code>window</code> (optional)</td>
<td><code>GPUKernelDensityWindow | 'study-window'</code></td>
<td>Study window <code>[minX, minY, maxX, maxY]</code> of the edge correction. Defaults to the ordered rectangle of the output grid. Ignored without edge correction. Use <code>'study-window'</code> with a polygon <code>studyWindow</code>; it writes NaN rectangle slots, so a rectangle-mode operator with edge correction yields NaN cells.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuinversedistanceweighting"><code>GPUInverseDistanceWeighting</code></h3>
<p>Interpolates sample values onto a raster as inverse-distance-weighted means of the nearest samples.</p>
<p><a href="/luma-contributors/fn/inverse-distance-weighting">View Inverse distance weighting (result)</a></p>
<p>Maximum: <code>indexGridSize</code> has at most <code>getGPUGridIndexMaximumCellCount(device)</code> (<code>2^25 - 1</code> on a default device: <code>cells + 1</code> uint32 cell offsets in one 128 MiB binding) cells.</p>
<p>Interpolates scattered samples onto a raster with inverse distance weighting (<code>w = 1 / d^p</code>),
the GPU counterpart of turf <code>interpolate</code>, GDAL <code>invdist</code>, and GRASS <code>v.surf.idw</code>. The output
placement (the <code>grid</code> passed to the packer), search radius, power, nearest-neighbor limit, and
minimum neighbor count are per-frame; the grid's size is compile-time.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUInverseDistanceWeighting} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUInverseDistanceWeighting>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">mask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">grid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">surface</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">counts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">minY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> idwParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'idw'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> idw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUInverseDistanceWeighting</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32x2 per sample</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 per sample, NaN skips</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32, 0 skips</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: idwParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 9 float32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// axis-aligned GPURasterMetadata; its width and height size the raster</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indexGridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// internal GPUGridIndex over the samples</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indexBounds: [minX, minY, maxX, maxY], </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// samples outside are ignored</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumNeighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// compile-time capacity for k; 0 compiles radius-only</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {values: surface, counts} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 (NaN = nodata), optional uint32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(idw);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">idwParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  idw.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      searchRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      power: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      taper: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'none'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// or 'modified-shepard' (Franke-Nielson, needs a finite radius)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      neighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 0 = every sample within the radius</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      minimumNeighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the frame's placement: pan or zoom by passing a different grid of the same size</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<ul>
<li>Gather form: one invocation per output cell samples the cell center
<code>gridStart + (x + 0.5, y + 0.5) * cellSize</code> and visits the grid-index rows that overlap the
search square. No atomics touch values. <code>grid</code> must be axis-aligned (the packer and constructor
throw otherwise); <code>gridStart</code> is the outer corner of cell (0, 0) and <code>cellSize</code> is signed, so
output rows follow the grid's row order: row 0 is the top row of a north-up grid
(<code>affine[4] &#x3C; 0</code>) and <code>minY</code> when rows advance north.</li>
<li>Samples with <code>d^2 &#x3C;= radius^2</code> contribute. With <code>neighborCount = k > 0</code> the <code>k</code> nearest are kept
by <code>(d^2, row)</code>, so equal distances keep the smallest row. <code>idw.getParameterValues(settings, grid)</code> rejects <code>neighborCount</code> above the instance's
<code>maximumNeighborCount</code> and grid dimensions differing from construction. The construction ceiling
is <code>2^24</code> neighbors, subject to device limits. Capacities above 64 use storage-backed scratch.
<code>maximumNeighborCount: 0</code> compiles radius-only gathering and accepts only <code>neighborCount: 0</code>.
The free <code>getGPUInverseDistanceWeightingParameterValues(settings, grid)</code> cannot check instance
capacity; direct raw GPU words retain their clamp to the compiled capacity.</li>
<li>An exact hit (<code>d == 0</code>) returns that sample's value, the smallest row among several, regardless
of <code>minimumNeighborCount</code>. Otherwise a cell with fewer than <code>max(minimumNeighborCount, 1)</code>
contributors is nodata (NaN). <code>counts</code> holds the contributors after the <code>k</code> limit.</li>
<li>Negative or NaN radius, or a negative or non-finite power, produces an all-NaN raster.
<code>searchRadius: Infinity</code> searches the whole index domain.</li>
<li>Units and coordinates: by default positions, grid and radius share one planar unit and
distances are differences of offsets from the grid's start corner, but float32 input quantization is already present at large absolute coordinates. Subtract the
same local origin from positions, grid placement and index bounds before upload when fine
resolution requires it; also recenter the window for KDE. Corner-based raster packers reject
collapsed float32 endpoints/spans/steps; apply a common origin to every spatial input. With <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> positions are absolute lon/lat degrees, the index and output grid stay
in degrees, and distances and <code>searchRadius</code> use the context's length unit (meters by default;
kilometers with <code>units: 'kilometers'</code>), on a sphere of <code>sphereRadius</code> or the mean Earth radius in that unit. Neighbors and radius
tests order by the haversine term. The conservative query box widens longitude coverage with latitude. <code>longitudeSearch: 'clipped'</code> is the default and clips at the antimeridian. Opt into <code>longitudeSearch: 'wrapped'</code> to search both seam sides and polar caps; use <code>indexBounds: [-180, -90, 180, 90]</code> to include the full canonical longitude/latitude domain. Domain edges and radius tests are inclusive: candidates exactly on the seam, pole or radius are included when covered by the bounds. Wrapped mode requires index longitudes within <code>[-180,180]</code>; bounds still determine which observations are indexed. Nearest-k scans the whole query box without early stopping.
Pass optional <code>spatialContext</code> to <code>getGPUInverseDistanceWeightingParameterValues(settings, grid)</code> to warn on short <code>searchRadius</code> values; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.
Other longitude/latitude metrics
(rhumb, ellipsoidal, none) throw; project to a planar frame (for example <code>createGPULocalFrame</code>)
for them. It measures distance, so <code>local-lambert-equal-area</code> frames throw.</li>
<li><code>taper: 'none'</code> (default) is <code>w = 1 / d^p</code> inside the radius, a hard cutoff: a sample entering
or leaving the radius changes the surface discontinuously. <code>taper: 'modified-shepard'</code> is the
Franke and Nielson (1980) weight <code>w = ((R - d)+ / (R d))^p</code> with <code>R = searchRadius</code>, which falls
to zero at the radius (a sample exactly at <code>R</code> has weight zero). It needs a finite radius
(<code>getGPUInverseDistanceWeightingParameterValues</code> throws otherwise). <code>counts</code> still counts every
sample inside the radius. Default stays <code>'none'</code> for backward compatibility; prefer the taper
when a finite radius is a modelling choice rather than just a speed limit.</li>
<li>Parameter guidance: <code>power</code> 2 is conventional, not optimal; higher powers flatten the surface
around samples. <code>minimumNeighborCount</code> defaults to 1, so a lone distant sample inside the radius
paints a constant plateau of its value; use 3 or more to leave sparse cells as nodata. IDW
has no direction or sector search and no leave-one-out output; use <code>GPUKriging</code>'s
cross-validation to compare models on the same samples.</li>
<li>Determinism: the grid index's in-cell order depends on atomics, so the contributor re-sorts IDs inside
each index cell every encoding; sums then run in a fixed order (index row, column, ascending
row; or <code>(d^2, row)</code> with <code>k</code>). Weights are accumulated in log space against a running maximum.
When the modified Shepard denominator <code>R * d</code> risks overflow, its logarithm is computed as
<code>log2(R) + log2(d)</code>. The weighted numerator uses scaled units only when a finite update
would overflow. Accumulation returns to the input units when reweighting or cancellation brings
the numerator back into range. Finite samples whose relative weight rounds to zero keep their place
in the neighbor count and have no effect on the prediction.</li>
<li>The index is rebuilt every encoding, so positions and values may change per frame. Keep a few
samples per index cell: the in-cell sort is quadratic in cell population.</li>
<li><code>output.values</code> is a row-major float32 raster that <code>GPUTerrainContours</code> accepts directly as
<code>elevation: {id, format: 'float32', storage: {kind: 'buffer', values: surface}}</code>; NaN cells
clear their marching-squares cells.</li>
</ul>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUInverseDistanceWeighting */}</p>
<p><a href="/luma-contributors/fn/inverse-distance-weighting">View Inverse distance weighting (datum)</a></p>
<p><a href="/luma-contributors/fn/inverse-distance-weighting">View Inverse distance weighting (formula)</a></p>
<p><a href="/luma-contributors/fn/inverse-distance-weighting">View Inverse distance weighting (kernel)</a></p>
<p><a href="/luma-contributors/fn/inverse-distance-weighting">View Inverse distance weighting (graph)</a></p>
<p>{/* parameters: GPUInverseDistanceWeighting generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuinversedistanceweighting-parameters"><code>GPUInverseDistanceWeighting</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUInverseDistanceWeighting</code>.</p>
<ul>
<li>Packer: <code>getGPUInverseDistanceWeightingParameterValues(settings, grid)</code>, writes <code>GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH</code> (9) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The output grid: axis-aligned; its width and height must match the contributor's.</li>
</ul>
</li>
<li>Packer: <code>instance.getParameterValues(settings, grid?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUInverseDistanceWeightingParameterValues</code>:</p>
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
<td><code>searchRadius</code></td>
<td><code>number</code></td>
<td>Search radius in position units. <code>Infinity</code> searches the whole index domain, except with the <code>'modified-shepard'</code> taper, which needs a finite radius.</td>
</tr>
<tr>
<td><code>power</code> (optional)</td>
<td><code>number</code></td>
<td>Distance power <code>p</code> in <code>w = 1 / d^p</code>. Zero gives an unweighted mean. Defaults to 2.</td>
</tr>
<tr>
<td><code>taper</code> (optional)</td>
<td><code>GPUInverseDistanceWeightingTaper</code></td>
<td>Weight taper at the search radius. Defaults to <code>'none'</code> (hard cutoff).</td>
</tr>
<tr>
<td><code>neighborCount</code> (optional)</td>
<td><code>number</code></td>
<td>Nearest-neighbor limit <code>k</code>; zero (default) uses every sample within the radius. Values above the contributor's compile-time <code>maximumNeighborCount</code> are clamped by raw GPU parameters; use the instance's <code>getParameterValues</code> method to reject requests beyond its capacity.</td>
</tr>
<tr>
<td><code>minimumNeighborCount</code> (optional)</td>
<td><code>number</code></td>
<td>Cells with fewer contributing samples (and no exact hit) are nodata. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpukriging"><code>GPUKriging</code></h3>
<p>Predicts values and kriging variance on a raster by solving an ordinary kriging system per cell from nearby samples.</p>
<p><a href="/luma-contributors/fn/kriging">View Kriging (result)</a></p>
<p>Maximum: <code>indexGridSize</code> has at most <code>getGPUGridIndexMaximumCellCount(device)</code> (<code>2^25 - 1</code> on a default device: <code>cells + 1</code> uint32 cell offsets in one 128 MiB binding) cells.</p>
<p>Local ordinary kriging on a raster (PyKrige <code>OrdinaryKriging</code> with <code>n_closest_points</code>, GSTAT, ArcGIS Kriging).
For every output cell the <code>k &#x3C;= 16</code> nearest samples within the radius form a <code>(k + 1) x (k + 1)</code> system
under a fitted variogram, solved per invocation by pivoted Gaussian elimination in f32 (the variogram is
normalized by its total sill and the prediction is relative to the nearest value). The samples come from
the same internal <code>GPUGridIndex</code> as <code>GPUInverseDistanceWeighting</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKriging, getGPUKrigingParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUKriging>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">grid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">indexGridSize</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">indexBounds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">surface</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">variance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">crossValidationPrediction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">crossValidationVariance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">invalidCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">unresolvedCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">??</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> krigingParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kriging'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUKrigingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({searchRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumNeighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    variogram: {model: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spherical'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nugget: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sill: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, range: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}}, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKriging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, values, parameters: krigingParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// axis-aligned GPURasterMetadata; its width and height size the raster</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indexGridSize, indexBounds, maximumNeighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      values: surface, variance, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 rasters</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      crossValidationPrediction, crossValidationVariance, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional float32 per SAMPLE row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {invalidCount, unresolvedCount} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32 scalars</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>Props: <code>positions</code>, <code>values</code> (NaN skips), optional <code>mask</code>, <code>parameters</code> (<code>getGPUKrigingParameterValues</code>,
at least 12 float32), <code>grid</code>, <code>indexGridSize</code>, <code>indexBounds</code>, <code>maximumNeighborCount</code> (1 to 16,
compile-time) and <code>output: {values, variance?}</code>.</li>
<li>Per frame: radius, <code>k</code>, minimum neighbors, the placement (the <code>grid</code> passed to
<code>getGPUKrigingParameterValues(settings, grid)</code>, axis-aligned, same width and height as the props; output
rows follow its row order, row 0 at the top of a north-up grid and at <code>minY</code> when rows advance north), model (<code>'spherical'</code>, <code>'exponential'</code>, <code>'gaussian'</code>, <code>'matern-3/2'</code> or <code>'matern-5/2'</code>,
the <code>fitVariogramModel</code> convention) and nugget, sill and range. <code>range</code> is the effective range: the
exponential model is <code>1 - exp(-3 h / range)</code> and the Gaussian model <code>1 - exp(-3 (h / range)^2)</code>, both
at 95 percent of the sill at <code>range</code>. Converting to another library:
<ul>
<li>PyKrige: pass <code>sill + nugget</code> as its "sill" (PyKrige's value is the total sill). Its exponential and
spherical models take the same <code>range</code>. Its built-in Gaussian model is
<code>1 - exp(-(h / (range * 4 / 7))^2)</code>, exponent 3.0625 instead of 3, so pass
<code>range * 7 / (4 * sqrt(3))</code> (about <code>1.0104 * range</code>) to get the same surface.</li>
<li>gstat <code>vgm</code>: the range parameter is <code>range / 3</code> for <code>"Exp"</code>, <code>range / sqrt(3)</code> for <code>"Gau"</code> and
<code>range</code> for <code>"Sph"</code>.</li>
</ul>
</li>
<li><code>values</code> is a row-major raster and nodata is NaN: too few distinct neighbors, an ill-conditioned
system, or an unreliable variance. <code>variance</code> is the kriging variance in squared value units, 0 at exact
hits, NaN at nodata.</li>
<li>Units and coordinates: by default positions, grid, radius and variogram range share one planar
unit; distances are differences of offsets from the grid's start corner (cross-validation: from the
index domain minimum), but uploaded float32 absolute coordinates may already have lost local detail. Subtract a common
local origin from positions, grid placement and index bounds before upload for fine
neighborhoods. Corner-based raster packers reject collapsed float32 endpoints/spans/steps;
apply a common origin to every spatial input. With <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> positions are absolute lon/lat degrees, the index and grid stay in degrees,
and the search radius, variogram range and all sample-sample and sample-cell distances are
haversine meters (<code>sphereRadius</code>, else 6371008.8 m; kilometers with <code>units: 'kilometers'</code>).
Neighbors are ordered by <code>(haversine term, row)</code>; exact hits and duplicate coalescing compare
degree positions exactly; leave-one-out uses the same metric. The conservative search defaults to <code>longitudeSearch: 'clipped'</code>, clipping at the antimeridian. Set <code>longitudeSearch: 'wrapped'</code> with <code>indexBounds: [-180, -90, 180, 90]</code> for both seam sides and polar caps, including covered domain/radius boundaries. Wrapped mode requires index-bound longitudes within <code>[-180,180]</code>; narrower latitude bounds still exclude observations outside them. The whole query box is scanned without the planar early stop, so unbounded radius is <code>O(samples)</code> per cell.
Pass optional <code>spatialContext</code> to <code>getGPUKrigingParameterValues(settings, grid)</code> to warn on short <code>searchRadius</code> and <code>range</code> values; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.
Other longitude/latitude metrics throw. It measures distance, so <code>local-lambert-equal-area</code> frames throw.</li>
<li>Status: <code>invalidCount</code> counts cells that are NaN for lack of data or invalid settings (fewer than
<code>minimumNeighborCount</code> distinct positions, no sample in the radius, outside the index domain).
<code>unresolvedCount</code> counts cells rejected by the numerical checks below. Both are computed over the
raster of the last encoding, so a nonzero <code>unresolvedCount</code> means the surface has holes that are
not "no data" but "do not trust the solve here".</li>
<li>Singularity is a relative test, not an absolute one: a pivot at or below
<code>KRIGING_RELATIVE_PIVOT_TOLERANCE</code> (1e-6) of the system scale is zero, and a system whose smallest
pivot is below <code>KRIGING_PIVOT_RATIO_TOLERANCE</code> (1e-4) of its largest is rejected as ill conditioned
(the same limit <code>GPULocalKriging</code> and <code>GPULocalRBF</code> apply),
since an f32 solve loses about <code>cond * 6e-8</code> of the weights' accuracy and the ratio tracks <code>1 / cond</code>.
The usual cause is a Gaussian model with a near-zero nugget and closely spaced samples: add a nugget
(0.001 of the sill moves the ratio from 1e-6 to 5e-5 for 12 clustered samples) or thin the samples. The
constants were calibrated against emulated f32 solves compared with float64.</li>
<li>Variance is <code>mu + sum(w * gamma)</code> in units of the total sill and is never negative for a valid
model. A negative value above <code>-KRIGING_NEGATIVE_VARIANCE_TOLERANCE</code> (1e-4) is f32 rounding and is
clamped to zero; a larger negative variance makes the cell NaN (value and variance) and counts it in
<code>unresolvedCount</code>. It is never silently clamped.</li>
<li>Duplicate sample positions inside a neighborhood are coalesced into one kriging point whose value is
the mean of their values (summed in <code>(d^2, row)</code> order, so the result is deterministic), instead of
making the system singular. Duplicates still occupy neighbor slots, so a neighborhood of <code>k</code> rows can
hold fewer than <code>k</code> points, and <code>minimumNeighborCount</code> counts distinct positions. An exact hit returns the
mean of the samples at that position with variance 0.</li>
<li>The nugget is treated as micro-scale variation: the predictor is exact at the data even with a
positive nugget (zero variance at exact hits). Filtered kriging with a measurement-error nugget is not
provided.</li>
<li>Leave-one-out cross-validation (<code>crossValidationPrediction</code>, optional <code>crossValidationVariance</code>, one
float32 row per sample) krigs each sample from its <code>k</code> nearest OTHER samples with the same variogram,
radius, <code>k</code> and minimum-neighbor settings and the same solver code. Rows that are NaN, masked or
unestimable are NaN. Another sample at exactly the same position is an exact hit (its mean, variance 0).
Compare models with the standardized error <code>(value - prediction) / sqrt(variance)</code>, which should have
mean near 0 and variance near 1, and the root mean squared error of <code>value - prediction</code>.</li>
<li>A sample <code>mask</code> is folded into a transient value copy first (a one-pass kernel), and the per-cell status
goes to a transient before the counters are accumulated, so every kernel stays within 8 storage buffers.</li>
<li>Pinned to PyKrige 1.7.3 with 8 closest points: exponential, spherical and Gaussian within 2e-5 of
the data scale on values (about 1.4e-3 on values near 70) and 1e-4 on variance relative to
<code>max(1, variance)</code>. The Gaussian fixture uses a custom PyKrige variogram with exponent 3, because
PyKrige's built-in Gaussian has the other range convention (see above); the pivot-ratio, duplicate-coalescing, mask, leave-one-out and
translation fixtures are float64 numpy ordinary kriging (Cressie 1993, eq. 3.2.12 to 3.2.16) that
reproduces the PyKrige numbers to 5e-7. Global and universal kriging, anisotropy, octant search and
filtered (measurement-error) kriging are not provided.</li>
</ul>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUKriging */}</p>
<p><a href="/luma-contributors/fn/kriging">View Kriging (datum)</a></p>
<p><a href="/luma-contributors/fn/kriging">View Kriging (formula)</a></p>
<p><a href="/luma-contributors/fn/kriging">View Kriging (kernel)</a></p>
<p><a href="/luma-contributors/fn/kriging">View Kriging (graph)</a></p>
<p>{/* parameters: GPUKriging generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpukriging-parameters"><code>GPUKriging</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUKriging</code>.</p>
<ul>
<li>Packer: <code>getGPUKrigingParameterValues(settings, grid)</code>, writes <code>GPU_KRIGING_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The output grid: axis-aligned; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKrigingParameterValues</code>:</p>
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
<td><code>searchRadius</code></td>
<td><code>number</code></td>
<td>Search radius in position units. <code>Infinity</code> searches the whole index domain.</td>
</tr>
<tr>
<td><code>neighborCount</code> (optional)</td>
<td><code>number</code></td>
<td>Neighborhood size <code>k</code>. Clamped to the contributor's compile-time <code>maximumNeighborCount</code>. Defaults to that capacity.</td>
</tr>
<tr>
<td><code>minimumNeighborCount</code> (optional)</td>
<td><code>number</code></td>
<td>Cells with fewer contributing samples (and no exact hit) are nodata. Defaults to 3.</td>
</tr>
<tr>
<td><code>variogram</code></td>
<td><code>{ model: VariogramModelType; nugget: number; sill: number; range: number; }</code></td>
<td>Fitted variogram, for example the result of <code>fitVariogramModel</code>: <code>gamma(h) = nugget + sill * shape(h / range)</code> for <code>h > 0</code>, with the same effective-range convention. The nugget plus the partial sill must be positive.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocalkriging"><code>GPULocalKriging</code></h3>
<p>Predicts values and latent variance at query points or quadrature supports by solving a local covariance system per query.</p>
<p>Local kriging in simple, ordinary, universal, external-drift, block and co-kriging forms, with spherical, exponential, Gaussian or Matérn (smoothness 1/2, 3/2, 5/2) covariances. Unlike <code>GPUKriging</code>, which fills a raster from an indexed grid, it takes explicit query rows and scans the samples or a supplied neighborhood. Full reference: <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion">Interpolation and simulation</a>.</p>
<ul>
<li><code>observations.w</code> includes a sample only when it is greater than zero; zero, negative and NaN
validity values skip the sample.</li>
<li>With convenience <code>covariance</code>, <code>coregionalization</code> or <code>coregionalizationModels</code> props, call <code>kriging.setCovariance(settings)</code> between submitted frames to change values without recompiling; preserve <code>covarianceStructureCount</code> and <code>variableCount</code>. With caller-owned <code>parameters</code>, write its owning <code>GPUParameterBuffer</code> using <code>getGPULocalKrigingParameterValues(settings)</code> instead. The parameter view consumes one storage binding. Submit preceding encodings before updating either route.</li>
<li>In co-kriging mode, <code>layout: 'extended'</code> supports 2–8 variables and 1–8 structures. A
resident fit can supply covariance through <code>coregionalizationFit</code>. See the layout and fit
requirements in <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#extended-co-kriging-and-resident-fits">Extended co-kriging and resident fits</a>.</li>
</ul>
<p>Conditional Gaussian simulations capture covariance at construction. By default, preparation is rebuilt every encoding. With <code>reusePreparation: true</code>, write changed geometry/input buffers and call <code>simulation.invalidatePreparation()</code> before the next encoding; retained preparation otherwise replays. Both routes require a new simulation and graph for new covariance. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion">Interpolation and simulation</a> for prediction and conditional realization examples.</p>
<ul>
<li>Without a supplied neighborhood, <code>sampleIndex: 'brute-force'</code> scans every sample for every query.
Construction checks the total sample count times the total query count against
<code>GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK</code> (2³², inclusive), before query chunking.
The default <code>'auto'</code> scans when there are at most 4,096 samples and the work fits that limit.
Otherwise it selects the grid if it fits the device’s binding limits, with a scan fallback
subject to the same work cap. Use <code>'grid'</code> to require indexing.</li>
<li>Set <code>solver: 'tiled'</code> for up to 48 neighbors, with up to eight effective storage bindings.
The default <code>solver: 'private'</code> supports up to 32 neighbors. Both routes use the same
scaling and pivot policy.</li>
<li>Matérn <code>range</code> is the effective range (correlation <code>exp(-3)</code> at <code>range</code>, like the exponential and Gaussian models); a Matérn 1/2 model equals the exponential model. Pinned to GSTools 1.7.0 correlation values and simple and ordinary kriging, predictions and variances, with <code>len_scale = sqrt(nu) * range / factor</code>.</li>
<li>A system whose pivot ratio is below <code>KRIGING_PIVOT_RATIO_TOLERANCE</code> (1e-4) reports status 2 and writes its pivot ratio to <code>values.z</code>. No nugget floor is applied; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#conditioning-of-smooth-covariances">Conditioning of smooth covariances</a>.</li>
</ul>
<p>{/* parameters: GPULocalKriging generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulocalkriging-parameters"><code>GPULocalKriging</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalKriging</code>.</p>
<ul>
<li>Packer: <code>getGPULocalKrigingParameterValues(settings)</code>, writes <code>GPU_LOCAL_KRIGING_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
<li>Packer: <code>getGPULocalKrigingParameterValues(settings)</code>, writes <code>GPU_LOCAL_KRIGING_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULocalKrigingParameterValues(settings)</code> for <code>LocalKrigingSettingsOptions &#x26; { covariance: GPUPredictionCovariance; }</code>:</p>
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
<td><code>layout</code> (optional)</td>
<td><code>'standard' | 'extended'</code></td>
<td>Opt into up to eight co-kriging variables and structures.</td>
</tr>
<tr>
<td><code>covariance</code></td>
<td><code>GPUPredictionCovariance</code></td>
<td>Covariance of the univariate modes and of the two-by-two <code>coregionalization</code> shortcut.</td>
</tr>
<tr>
<td><code>coregionalization</code> (optional)</td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Two-by-two row-major loading matrix <code>L</code>, with <code>B = L L^T</code>, as in the contributor props.</td>
</tr>
<tr>
<td><code>coregionalizationModels</code> (optional)</td>
<td><code>readonly { covariance: GPUPredictionCovariance; loadings: readonly number[]; }[]</code></td>
<td>Covariance structures with row-major square loading factors.</td>
</tr>
<tr>
<td><code>variableCount</code> (optional)</td>
<td><code>number</code></td>
<td>Co-kriging variables. Defaults to 2 when loadings are supplied.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPULocalKrigingParameterValues(settings)</code> for <code>LocalKrigingSettingsOptions &#x26; { coregionalizationModels: readonly { covariance: GPUPredictionCovariance; loadings: readonly number[]; }[]; }</code>:</p>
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
<td><code>layout</code> (optional)</td>
<td><code>'standard' | 'extended'</code></td>
<td>Opt into up to eight co-kriging variables and structures.</td>
</tr>
<tr>
<td><code>covariance</code> (optional)</td>
<td><code>GPUPredictionCovariance</code></td>
<td>Covariance of the univariate modes and of the two-by-two <code>coregionalization</code> shortcut.</td>
</tr>
<tr>
<td><code>coregionalization</code> (optional)</td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Two-by-two row-major loading matrix <code>L</code>, with <code>B = L L^T</code>, as in the contributor props.</td>
</tr>
<tr>
<td><code>coregionalizationModels</code></td>
<td><code>readonly { covariance: GPUPredictionCovariance; loadings: readonly number[]; }[]</code></td>
<td>Covariance structures with row-major square loading factors.</td>
</tr>
<tr>
<td><code>variableCount</code> (optional)</td>
<td><code>number</code></td>
<td>Co-kriging variables. Defaults to 2 when loadings are supplied.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuindicatorkriging"><code>GPUIndicatorKriging</code></h3>
<p>{/* lens:GPUIndicatorKriging */}</p>
<p>Estimates <code>P(Z ≤ threshold)</code> at planar query points. For each declared threshold the contributor
forms <code>1[value &#x3C;= threshold]</code> at the original sample positions and uses ordinary <code>GPULocalKriging</code>
with the supplied variogram. Enter planar coordinates in a common distance context. The local
route selects a bounded scan or spatial grid and uses the private solver.</p>
<p>The corrected CDF is the unweighted least-squares projection of the valid raw lanes onto
nondecreasing values in <code>[0, 1]</code>. Valid lanes whose thresholds round to the same float32 value
share one fitted value, with unit weight for each valid lane. Failed lanes keep zero validity and
NaN in both probability views and are excluded from the projection. Empty or wholly unusable
samples invalidate every lane. Strict exceedance <code>P(Z > threshold)</code> is
<code>1 - output.values</code> on a valid lane.</p>
<p>The repository includes a synthetic spherical and pure-nugget fixture, a standalone gstat
ordinary-kriging reproduction and an independent binary64 reference for the solve and order
correction. Supply one covariance model per threshold explicitly. Automatic variogram fitting and probability kriging
with covariates remain open.</p>
<h4 id="gpuindicatorkriging-parameters"><code>GPUIndicatorKriging</code> parameters</h4>
<p>Import <code>GPUIndicatorKriging</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add
<code>new GPUIndicatorKriging(props)</code> to a GPU command graph.</p>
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
<td>Defaults to <code>indicator-kriging</code>.</td>
</tr>
<tr>
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Native planar Euclidean distance context for both position views.</td>
</tr>
<tr>
<td><code>positions</code></td>
<td><code>GraphDataView&#x3C;'float32x2'></code></td>
<td>One packed coordinate pair per original sample. Nonfinite coordinates exclude the row.</td>
</tr>
<tr>
<td><code>observations</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>One observation per sample. Nonfinite and subnormal float32 values are excluded. Zero and normal float32 values are eligible.</td>
</tr>
<tr>
<td><code>mask</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>One word per sample. A nonzero word keeps an otherwise eligible row.</td>
</tr>
<tr>
<td><code>queries</code></td>
<td><code>GraphDataView&#x3C;'float32x2'></code></td>
<td>Packed query coordinates in the same planar context.</td>
</tr>
<tr>
<td><code>thresholds</code></td>
<td><code>readonly number[]</code> or <code>Float32Array</code></td>
<td>1–15 finite nondecreasing thresholds. Each encodes as zero or has float32 magnitude of at least <code>2^-126</code>.</td>
</tr>
<tr>
<td><code>covariance</code></td>
<td><code>readonly GPUPredictionCovariance[]</code></td>
<td>One model per threshold, using the local solver's covariance families and effective ranges. Partial sill and process nugget are nonnegative and their total must be positive and finite in float32.</td>
</tr>
<tr>
<td><code>neighborCount</code> (optional)</td>
<td><code>number</code></td>
<td>At most this many nearest eligible samples enter each solve. Accepts 1–32 and defaults to 16.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUIndicatorKrigingOutput</code></td>
<td>Three caller-owned packed destination views.</td>
</tr>
</tbody>
</table>
<p>Each view in <code>output</code> contains exactly <code>queries.length * thresholds.length</code> words,
indexed by <code>queryRow * thresholds.length + thresholdIndex</code>.</p>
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
<td><code>rawProbabilities</code></td>
<td><code>float32</code></td>
<td>Unconstrained cumulative estimates, which can cross or extend outside <code>[0, 1]</code>.</td>
</tr>
<tr>
<td><code>values</code></td>
<td><code>float32</code></td>
<td>Bounded nondecreasing cumulative estimates over the valid lanes.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One for a successful finite prediction and zero for a failed lane.</td>
</tr>
</tbody>
</table>
<p>Use separate buffers for inputs and outputs, keep the writable views disjoint and give
<code>values</code> its own buffer. Packed bindings must fit the device limits.
Call <code>setThresholdModels(thresholds, covariance)</code> after submitting any earlier encodings to
update both arrays at the same lane count. The compiled graph owns the parameter upload buffer
and releases it on destruction.</p>
<h4 id="gpuindicatorkrigingoperation"><code>GPUIndicatorKrigingOperation</code></h4>
<p>Import <code>GPUIndicatorKrigingOperation</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Pass <code>IndicatorKrigingOperationProps</code> with the same initial model settings and graph value names
for <code>positions</code>, <code>observations</code>, optional <code>mask</code>, <code>queries</code> and the three <code>output</code> fields.
Declare <code>queryCount</code> to match the named query view. Each output has
<code>queryCount * thresholds.length</code> words in the same query-major order.</p>
<h3 id="gpukrigingvariancereduction"><code>GPUKrigingVarianceReduction</code></h3>
<p>Scores prospective measurement sites by the reduction in summed latent simple-kriging variance and greedily selects a budgeted sequence. Import it from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply packed <code>float32x2</code> <code>observationPositions</code>, <code>candidatePositions</code> and <code>targetPositions</code> in one planar coordinate space with the same units as the covariance range. Each target contributes equally. Observation values are unnecessary.</p>
<p>The eight-word <code>float32</code> <code>parameters</code> view holds a covariance and an independent <code>measurementErrorVariance</code> for each existing or prospective measurement. The spherical, exponential, Gaussian and supported Matérn families follow <code>GPULocalKriging</code>'s effective-range convention. The process nugget contributes latent covariance when coordinates coincide. A noiseless candidate at an already observed or selected site is redundant. With measurement error, a repeat measurement can still reduce uncertainty. The range and total prior observed variance must encode as positive normal float32 values. A positive normalized error fraction must also be normal, and the packed latent sill and nugget must have positive combined variance. Extreme noise-to-signal ratios can round both normalized latent components to zero and are rejected.</p>
<p>For each remaining candidate <code>c</code>, the gain is the sum over targets <code>t</code> of <code>Cov(t,c | sites)^2 / (Var(c | sites) + measurementErrorVariance)</code>. One observation LU factorization initializes a conditional covariance rectangle. Every selected site applies a rank-one Schur update before the next round. The GPU uses a compensated sum. Equal computed gains with equal gain bounds favor the lower candidate row. Exactly known targets contribute zero. A nonredundant conditional observed variance at or below one millionth of prior observed variance, or a best gain that the rounding bounds cannot distinguish, clears validity and both stopping flags.</p>
<p>The graph writes these caller-owned views. All status views hold one <code>uint32</code> row.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.varianceReduction</code></td>
<td><code>float32</code> initial gain per candidate, including with a zero pick budget.</td>
</tr>
<tr>
<td><code>output.selectedCandidateRows</code></td>
<td><code>uint32</code> zero-based input row per pick. Unused slots are <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>output.selectedVarianceReduction</code></td>
<td><code>float32</code> marginal gain per pick. Unused slots are NaN.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>uint32</code> flag. Zero for malformed inputs, unsupported conditioning or numerical failure. Earlier results from that run are diagnostic only.</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>Number of picks written.</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One when a valid run has no positive gain remaining.</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One when a valid run exhausts its budget with positive gain remaining.</td>
</tr>
</tbody>
</table>
<p>The GPU accepts 0–32 observations, 1–128 candidates, 1–256 targets and <code>maximumIterations</code> from zero to the lesser of the candidate count and 32. At these bounds the largest covariance binding is 384 KiB, and the graph declares <code>5 + 3 * maximumIterations</code> commands. Pick output views may be empty at a zero budget. Writes preserve capacity beyond the requested candidate and pick prefixes. Coordinate and covariance data can change between submissions. Counts, view layouts, spatial context and the pick budget are fixed at construction.</p>
<p><code>GPUKrigingVarianceReductionOperation</code> and <code>CPUKrigingVarianceReductionOperation</code> take the same <code>KrigingVarianceReductionOperationProps</code> with declared row counts and graph value names for the four inputs and seven outputs. For CPU-resident arrays, call <code>computeKrigingVarianceReductionOnCPU</code> with the packed inputs and pick budget. The CPU forms evaluate covariances and pivots in float64 and round published gains to float32, so borderline conditioning and near ties may differ. Their limits are 4,194,304 float64 covariance entries and 67,108,864 entries times <code>observationCount + maximumIterations + 1</code>.</p>
<p>{/* lens:GPUKrigingVarianceReduction */}</p>
<p>{/* parameters: GPUKrigingVarianceReduction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpukrigingvariancereduction-parameters"><code>GPUKrigingVarianceReduction</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUKrigingVarianceReduction</code>.</p>
<ul>
<li>Packer: <code>getGPUKrigingVarianceReductionParameterValues(covariance, measurementErrorVariance?)</code>, writes <code>GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>measurementErrorVariance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKrigingVarianceReductionParameterValues</code>:</p>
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
<td><code>model</code></td>
<td><code>GPUPredictionCovarianceModel</code></td>
<td>Family. <code>'matern'</code> needs <code>smoothness</code>; <code>'matern-3/2'</code> and <code>'matern-5/2'</code> do not.</td>
</tr>
<tr>
<td><code>range</code></td>
<td><code>number</code></td>
<td>Effective range, positive.</td>
</tr>
<tr>
<td><code>sill</code></td>
<td><code>number</code></td>
<td>Partial sill, at least 0.</td>
</tr>
<tr>
<td><code>nugget</code> (optional)</td>
<td><code>number</code></td>
<td>Process microscale variance; observation error is separately supplied per observation.</td>
</tr>
<tr>
<td><code>smoothness</code> (optional)</td>
<td><code>GPUPredictionCovarianceSmoothness</code></td>
<td>Matern smoothness <code>nu</code>: <code>0.5</code> (the exponential model), <code>1.5</code> or <code>2.5</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpukrigingmutualinformation"><code>GPUKrigingMutualInformation</code></h3>
<p>Ranks prospective measurements by their conditional Gaussian mutual information with a fixed set of latent prediction targets and greedily selects a budgeted sequence. Import it from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply packed <code>float32x2</code> observation, candidate and target coordinates in the same planar space and units as the covariance range. Site locations and the covariance model determine the gains.</p>
<p>The eight-word <code>float32</code> <code>parameters</code> view uses the same covariance and independent <code>measurementErrorVariance</code> as <code>GPUKrigingVarianceReduction</code>. Both parameter-length constants describe the same layout. The mutual-information alias is <code>GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH</code>. The spherical, exponential, Gaussian and supported Matérn families follow <code>GPULocalKriging</code>'s effective-range convention. The process nugget is shared by exact coordinate matches. Independent measurement noise is added to observed and prospective measurement pivots. The range and prior observed variance must encode as positive normal float32 values. A positive normalized noise fraction must also be normal, and the normalized sill and nugget must retain positive combined variance.</p>
<p>For a candidate measurement <code>Y</code>, the observations and previous picks <code>C</code>, and the latent targets <code>T</code>, subtracting scalar Gaussian conditional entropies gives <code>0.5 * log(Var(Y | C) / Var(Y | C,T))</code> nats. The block determinant identity gives the same ratio from the joint covariance. The GPU applies rank-one Schur updates to a joint covariance and factors the unknown targets in one cooperative workgroup before initial scoring and after each pick. It computes the explained variance <code>E</code> from the squared norm of the whitened candidate–target cross-covariance. Finite gains use a stable equivalent of <code>0.5 * log1p(E / Var(Y | C,T))</code> to retain weak gains when the two variances round to the same value.</p>
<p>Repeated target coordinates are deduplicated. A noiseless observation or pick makes a coincident target known. Candidates already known without noise and designs with no unknown targets have zero gain. Exact revelation of a still-random target by a noiseless candidate has positive-infinite gain, and selection can continue after such a pick. Repeated measurements with independent noise can yield finite positive gains. Equal computed scores prefer the lower candidate input row.</p>
<p>The GPU rejects unresolved nonstructural pivots at or below one millionth of the corresponding prior variance and requires normal positive pivots. Residual latent variance below minus four millionths of the prior latent variance clears validity. Very small float32 cross-covariance products can underflow. Near ties and near-singular targets can yield different results from the float64 host form.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.mutualInformation</code></td>
<td><code>float32</code> initial gain in nats per candidate, including with a zero pick budget.</td>
</tr>
<tr>
<td><code>output.selectedCandidateRows</code></td>
<td><code>uint32</code> zero-based candidate input rows in pick order. Unused slots are <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>output.selectedMutualInformation</code></td>
<td><code>float32</code> marginal gain in nats per pick. Unused slots are NaN.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One <code>uint32</code> row. Zero for malformed coordinates, invalid parameters or unresolved pivots. Any scores and picks written in that submission are diagnostic on failure.</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>One <code>uint32</code> row with the number of picks written.</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One <code>uint32</code> row. One when a valid run has no positive gain remaining at working precision.</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One <code>uint32</code> row. One when a valid run reaches its budget with positive gain remaining.</td>
</tr>
</tbody>
</table>
<p>Both stopping flags are zero on numerical failure.</p>
<p>The GPU accepts 0–32 observations, 1–128 candidates, 1–256 targets and a pick budget of zero to the lesser of the candidate count and 32. The graph declares at most 199 commands. The largest scratch bindings are the 416-by-416 float32 joint covariance (692,224 bytes) and the 256-by-256 float32 target factor (262,144 bytes). Declaration checks that the device supports eight storage bindings per shader stage, the required binding sizes and dispatch layouts, 64-invocation workgroups and 32 bytes of workgroup storage for target factorization before registering transient resources. Later pick rounds are armed only after a successful pick. Writes preserve destination tails beyond the candidate and pick prefixes. The two pick views may be empty at a zero budget. Counts, view layouts, spatial context and the pick budget are fixed at construction. Coordinate and parameter view contents may change between submissions.</p>
<p>Add the direct producer with <code>graph.add(producer)</code>. The named <code>GPUKrigingMutualInformationOperation</code> and <code>CPUKrigingMutualInformationOperation</code> share <code>KrigingMutualInformationOperationProps</code>, with row counts and graph value names for four inputs and seven outputs. For host-resident arrays, prefer <code>computeKrigingMutualInformationOnCPU</code>. The CPU forms return the same packed results using float64 arithmetic with float32 scores. They allow up to 4,194,304 combined covariance and factor elements and 67,108,864 estimated elements of conditioning, factorization and projection work, with a pick budget bounded by the candidate count.</p>
<p>{/* lens:GPUKrigingMutualInformation */}</p>
<p>{/* parameters: GPUKrigingMutualInformation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpukrigingmutualinformation-parameters"><code>GPUKrigingMutualInformation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUKrigingMutualInformation</code>.</p>
<ul>
<li>Packer: <code>getGPUKrigingMutualInformationParameterValues(covariance, measurementErrorVariance?)</code>, writes <code>GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>measurementErrorVariance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKrigingMutualInformationParameterValues</code>:</p>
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
<td><code>model</code></td>
<td><code>GPUPredictionCovarianceModel</code></td>
<td>Family. <code>'matern'</code> needs <code>smoothness</code>; <code>'matern-3/2'</code> and <code>'matern-5/2'</code> do not.</td>
</tr>
<tr>
<td><code>range</code></td>
<td><code>number</code></td>
<td>Effective range, positive.</td>
</tr>
<tr>
<td><code>sill</code></td>
<td><code>number</code></td>
<td>Partial sill, at least 0.</td>
</tr>
<tr>
<td><code>nugget</code> (optional)</td>
<td><code>number</code></td>
<td>Process microscale variance; observation error is separately supplied per observation.</td>
</tr>
<tr>
<td><code>smoothness</code> (optional)</td>
<td><code>GPUPredictionCovarianceSmoothness</code></td>
<td>Matern smoothness <code>nu</code>: <code>0.5</code> (the exponential model), <code>1.5</code> or <code>2.5</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspacetimekriging"><code>GPUSpaceTimeKriging</code></h3>
<p>Predicts values and latent variance at space-time query points by solving a local space-time covariance system per query.</p>
<p>Local simple or ordinary space-time kriging over the separable, product-sum, metric, sum-metric and Gneiting covariance families (gstat 2.1-6 definitions, and Gneiting 2002), with metric, octant or staged neighbor search. Full reference: <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#space-time-kriging">Space-time kriging</a>.</p>
<ul>
<li><code>observations.w</code> includes a sample only when it is greater than zero; zero, negative and NaN
validity values skip the sample.</li>
<li>Every covariance parameter and the search radius, time window and anisotropy change per frame through <code>parameters</code> without a recompile.</li>
<li>Pass <code>temporalContext</code>, and <code>queryTemporalContext</code> for the query times; both must be <code>float32-relative</code>, with the same unit and epoch.</li>
<li>A system below <code>KRIGING_PIVOT_RATIO_TOLERANCE</code> (1e-4) reports status 2 and writes its pivot ratio to <code>values.z</code>.</li>
<li><code>sampleIndex</code> (construction-time, default <code>'auto'</code>): auto scans every sample through 4,096 samples, then uses the per-frame metric grid. Forced <code>'brute-force'</code> scans at most 1,048,576 samples; <code>'grid'</code> always indexes, with a structural sample-row ceiling of <code>GPU_SPACE_TIME_KRIGING_INDEX_MAXIMUM_SAMPLE_COUNT</code> (1,073,741,808). The usable indexed row count is constrained separately by the device and by every shared packed sample binding. For a 128 MiB storage binding, <code>observations</code> as <code>float32x4</code> (16 bytes per observation) holds at most 8,388,608 observations at byte offset zero, or 8,388,607 at byte offset 16. Query/output chunking does not split this shared observation binding. Other sample bindings, dispatch limits and scratch must also fit. Coincident samples, wide ties or restrictive filters can make an indexed query visit the whole index.</li>
<li>Verified against independent binary64 solves for every family, mode and search; GSTools 1.7.0 for the metric family. <strong>gstat fixtures pending</strong> (R not available).</li>
</ul>
<h4 id="fixed-stations-to-population-exposure">Fixed stations to population exposure</h4>
<p>Open <code>#/story/sensor-exposure-journey</code> in the spatial analysis showcase, or call its local
<code>runSensorExposureJourney(device, signal?)</code> with a WebGPU device. The synthetic fixture has two fixed
stations, six original observation rows, two four-second periods and sixteen population cells in
four zones. The station stack supplies an original-row slot. The scene skips missing slots and
uses <code>floor(slot / periodCount)</code> to recover the station ordinal. The four accepted readings keep
their original values and times, including two readings in the same station period. The scene
uses one local planar metre frame and subtracts a common origin from the signed Int64 Unix times
before converting observations and cell query times to float32 seconds. The offsets are exact for
this fixture.</p>
<p>Simple kriging uses a known mean of 10 µg/m³ and a separable spherical covariance with unit marginal
sills, a joint sill of 4, ranges of 400 metres and 4 seconds, zero nuggets and zero observation
error. The search radius is 250 metres and the six neighbor slots hold every eligible observation
in this fixture. The runner returns cell predictions, latent variance, solve status, validity and
the raw float32 neighbor count. Status zero and a finite prediction are both required for a cell
to contribute to the zonal mean.</p>
<p>The zone mean divides the sum of population × prediction by covered population. Every original
cell contributes to total population. A valid zero-population cell counts as valid and adds zero
weight. The fixture expects coverage for 410 of 610 residents, including 50 of 130 for Fringe and
zero of 120 for Outer. A zero covered population yields a missing mean. The map distinguishes
unsupported cells even inside a zone with a usable mean. The between-zone Gini assigns each
covered resident their zone's mean and therefore omits variation within zones.</p>
<p>The runner submits one compute graph and then reads 16 buffers, each with a WebGPU staging copy.
The readings, model, search radius and population distribution are illustrative. Mobile tracks
and mobile-sensor sampling bias remain open. <a href="https://github.com/visgl/luma-contributors/tree/master/examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey">Showcase example source</a></p>
<p>{/* parameters: GPUSpaceTimeKriging generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspacetimekriging-parameters"><code>GPUSpaceTimeKriging</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpaceTimeKriging</code>.</p>
<ul>
<li>Packer: <code>getGPUSpaceTimeKrigingParameterValues(settings)</code>, writes <code>GPU_SPACE_TIME_KRIGING_PARAMETER_LENGTH</code> (28) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpaceTimeKrigingParameterValues</code>:</p>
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
<td><code>covariance</code></td>
<td><code>SpaceTimeVariogramModel</code></td>
<td>Space-time covariance, for example the result of <code>fitSpaceTimeVariogramModel</code>.</td>
</tr>
<tr>
<td><code>searchAnisotropy</code> (optional)</td>
<td><code>number</code></td>
<td>Spatial units per unit of time of the neighbor metric <code>sqrt(h^2 + (anisotropy u)^2)</code>. Defaults to the <code>anisotropy</code> of a metric or sum-metric covariance; required otherwise.</td>
</tr>
<tr>
<td><code>searchRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Largest spatial lag of a neighbor. Defaults to infinity.</td>
</tr>
<tr>
<td><code>maximumTimeLag</code> (optional)</td>
<td><code>number</code></td>
<td>Largest absolute time lag of a neighbor. Defaults to infinity.</td>
</tr>
<tr>
<td><code>mean</code> (optional)</td>
<td><code>number</code></td>
<td>Known mean of <code>simple</code> mode. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpudotdensity-and-gpurandompointsinpolygon"><code>GPUDotDensity</code> and <code>GPURandomPointsInPolygon</code></h3>
<p><code>GPUDotDensity</code>: Normalized features are bounded by 16,777,215. The triangle CDF uses segmented
saturating counts; packed outputs must satisfy logical and co-bound aligned-range checks.</p>
<p><strong><code>GPUDotDensity</code></strong>: Places seeded random dots inside polygons in proportion to a count column, one dot per stated number of units.</p>
<p><a href="/luma-contributors/fn/dot-density">View Dot density (result)</a></p>
<p><strong><code>GPURandomPointsInPolygon</code></strong>: Samples a requested number of seeded, uniformly distributed points inside each polygon.</p>
<p><a href="/luma-contributors/fn/random-points-in-polygon">View Random points in polygon (result)</a></p>
<p><strong><code>GPURandomPointsOnLine</code></strong>: Samples seeded points along lines, uniformly per unit of arc length.</p>
<p><a href="/luma-contributors/fn/random-points-on-line">View Random points on line (result)</a></p>
<p>Maximum: <code>GPUDotDensity</code> holds at most <code>getGPUDotDensityMaximumCapacity(device)</code> (8388608 on a default device) dots.</p>
<p>Dasymetric dot-density maps: <code>value * dotsPerUnit</code> random dots inside each polygon, per category,
optionally concentrated by a weight raster such as built-up area. Changing the dot value with zoom
only adds or removes dots; existing dots never move, so there is no flicker.
<code>GPURandomPointsInPolygon</code> places an integer count of uniform random points per feature. Its internal triangulation limits the polygon layout to <code>getGPUPolygonTriangulationMaximumNodeCount(device)</code> scratch nodes (see <code>GPUPolygonTriangulation</code>).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUDotDensity, getGPUDotDensityParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDotDensity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">featureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">dotPositions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">categories</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ids</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">status</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">requiredCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.dots;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">failedCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">??</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> peoplePerDot</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">x0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">y0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ch</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'dots'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDotDensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, featureOffsets, polygonOffsets, ringOffsets, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// four-level polygon layout</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32, featureCount * categoryCount rows, feature-major</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    categoryCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputs.mask </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {mask: inputs.mask} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {}), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, weights in [0, 1]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {positions: dotPositions, dots: {ids, status: {count, overflow, requiredCount}}, categories, status: {failedCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUDotDensityParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, dotsPerUnit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> peoplePerDot,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maskPlacement: {origin: [x0, y0], cellSize: [cw, ch]}})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>A slot (feature, category) draws the integer part of float32 <code>x = value * dotsPerUnit</code>, plus
one if its seeded Philox uniform <code>u</code> is below <code>frac(x)</code>, monotone in <code>dotsPerUnit</code>.
Every exactly representable integer request remains exact before per-slot clamping and
empty-feature rejection; subtracting the random draw from a large integer is not used.
The fractional round-up probability is quantized by the 24-bit uniform draw, within one
<code>2^-24</code> quantum of the requested fraction (for example <code>2^-25</code> rounds up with probability
<code>2^-24</code>). This does not weaken the exact representable-integer guarantee.</li>
<li>Dot <code>j</code> of a slot is placed exactly, keyed by Philox <code>(seed, slot, j, attempt)</code> and independent of the
dot value and of other slots, so coarser dot values give a stable prefix of the finer dots. Every
polygon is triangulated on the GPU (<code>GPUPolygonTriangulation</code>; the first ring of a polygon is the
shell, later rings are holes), a triangle is picked in proportion to its area (binary search of the
feature's cumulative areas, 32-bit fixed point) and the point is uniform in it. Thin or concave
polygons in a large bounding box lose no dots. With a mask a candidate is also kept with probability
equal to its cell weight, and a masked dot is retried up to <code>maximumAttempts</code> times (default 32;
ignored without a mask).</li>
<li>Dots are ordered by feature, category and rank (offsets from a prefix scan). <code>dots.ids</code> holds the
feature row of each dot and <code>dots.status.count</code> is safe as an instance count; rows past it are NaN /
<code>0xffffffff</code>.</li>
<li>Both polygon samplers expose optional <code>slotStarts</code> and <code>slotCounts</code>, one uint32 row per
(feature, category) slot for dot density, or per feature for random polygon points.
<code>slotStarts</code> contains pre-clamp starts without a terminal. Read a slot's stored dot
interval as <code>[min(start, writtenCount), min(start + slotCounts[slot], writtenCount))</code>, where
<code>writtenCount = dots.status.count</code>. Multiply both ends by two for a flat XY array.
Requests <code>[2, 2]</code> with capacity three therefore delimit <code>[0, 2)</code> and <code>[2, 3)</code>.</li>
<li><code>maskPlacement</code> names <code>{origin: [x, y], cellSize: [dx, dy]}</code> in polygon position units.
Signed steps are preserved, including negative Y; defaults are origin <code>[0,0]</code> and steps <code>[1,1]</code>.</li>
<li>Compact <code>status.overflow</code> reports final output capacity only. Optional <code>candidateOverflow</code>
reports a per-slot/per-line count clamped before sampling; <code>requiredCount</code> counts retained
requests and is then a lower bound. The uint32 prefix bound limits each slot to
<code>min(capacity + 1, floor(0xffffffff / slotCount), 2^31)</code> requests. With 65,536 slots and capacity
65,536, a slot requesting 65,536 retains 65,535 and sets candidateOverflow, while final overflow
stays zero. Growing the output alone cannot remove the prefix bound.
For one line requesting three points at capacity 1, the retained request count is 2:
<code>[count, requiredCount, overflow, candidateOverflow] = [1, 2, 1, 1]</code>. Requesting
two instead gives <code>[1, 2, 1, 0]</code>: final overflow can occur without candidate loss.
When that per-slot limit is at or below final capacity, construction requires
<code>dots.status.candidateOverflow</code> (or <code>points.status.candidateOverflow</code> for line sampling),
because clamping could otherwise leave a short result with no visible loss flag.</li>
<li>Empty polygons and degenerate rings from clipping are skipped on the GPU. A ring is degenerate
when it has fewer than three vertices or every first-vertex fan triangle has exact orientation zero,
matching <code>GPUStudyWindowPreparation</code>; an uncertified orientation is retained. A degenerate shell
makes its entire polygon empty. Removing these entries while retaining feature rows preserves
triangle selection and Philox draws bitwise.</li>
<li>Features with zero total area get zero slots, so they consume no capacity and contribute zero to
<code>slotCounts</code>, <code>dots.status.count</code> and <code>dots.status.requiredCount</code>. Their clamped requested dot counts
are reported in <strong><code>status.failedCount</code></strong>, without an exception.</li>
<li><strong><code>status.failedCount</code></strong> also counts other placement failures, which keep a NaN slot: untriangulable
polygons, exceeded triangulation budgets, non-finite areas and masked dots whose attempts all missed
(probability <code>(1 - w)^maximumAttempts</code> for mean mask weight <code>w</code>). A feature with no requested dots
reports nothing.</li>
<li><strong>Coordinates.</strong> Dots are uniform in coordinate space, so <code>spatialContext</code> is planar/native only (omitted
means planar/native), on <code>GPUDotDensity</code>, <code>GPURandomPointsInPolygon</code> and <code>GPURandomPointsOnLine</code>.
Longitude/latitude throws. <code>GPUDotDensity</code> and <code>GPURandomPointsInPolygon</code> declare <code>measure: 'area'</code>:
an azimuthal-equidistant local frame throws; project into a Lambert equal-area frame.
<code>GPURandomPointsOnLine</code> declares <code>measure: 'distance'</code>: a Lambert equal-area local frame throws;
use an azimuthal-equidistant frame.</li>
<li>Ring roles follow GeoArrow position, not an even-odd test: ring 0 of each polygon is the shell and
later rings are holes (either winding). The triangulation scratch is about 56 bytes per input vertex.</li>
</ul>
<p><strong><code>GPURandomPointsOnLine</code></strong> places <code>counts</code> points per line uniformly in arc length (<code>GeoSeries.sample_points</code>
on lines). The Philox key is <code>(line, rank, 0, 0)</code> with key <code>(seed, 3)</code>, so the prefix of points is stable
as counts grow. Outputs are a bounded <code>positions</code> buffer and a compact <code>points</code> record (<code>ids</code> = line row,
<code>status</code> with <code>count</code>, <code>overflow</code>, optional <code>candidateOverflow</code>, <code>requiredCount</code>), plus optional <code>fractions</code>. Parameters reuse
<code>getGPUDotDensityParameterValues</code> (<code>seed</code>). Points matched <code>LineString.interpolate</code> at the pinned Philox
fractions to 2e-5 relative. Not provided: <code>cluster_poisson</code> sampling.</p>
<p>The length and sampling passes use the same segment norm. When directly squaring a segment's
components could underflow or overflow, the norm uses exponent scaling. For subnormal segment
lengths, the running arc lengths and sampling target retain separate exponents. This lets several
subnormal segments contribute to a normal-length line. Lines whose total length exceeds the
finite float32 range draw no points. Input and output bindings, including the compact point status views,
are captured at construction. The per-frame contents of input views remain live.</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUDotDensity */}</p>
<p><a href="/luma-contributors/fn/dot-density">View Dot density (datum)</a></p>
<p><a href="/luma-contributors/fn/dot-density">View Dot density (kernel)</a></p>
<p><a href="/luma-contributors/fn/dot-density">View Dot density (graph)</a></p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPURandomPointsInPolygon */}</p>
<p><a href="/luma-contributors/fn/random-points-in-polygon">View Random points in polygon (datum)</a></p>
<p><a href="/luma-contributors/fn/random-points-in-polygon">View Random points in polygon (kernel)</a></p>
<p><a href="/luma-contributors/fn/random-points-in-polygon">View Random points in polygon (graph)</a></p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPURandomPointsOnLine */}</p>
<p><a href="/luma-contributors/fn/random-points-on-line">View Random points on line (datum)</a></p>
<p><a href="/luma-contributors/fn/random-points-on-line">View Random points on line (kernel)</a></p>
<p><a href="/luma-contributors/fn/random-points-on-line">View Random points on line (graph)</a></p>
<p>{/* parameters: GPUDotDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpudotdensity-parameters"><code>GPUDotDensity</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUDotDensity</code>.</p>
<ul>
<li>Packer: <code>getGPUDotDensityParameterValues(settings)</code>, writes <code>GPU_DOT_DENSITY_PARAMETER_LENGTH</code> (8) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDotDensityParameterValues</code>:</p>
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
<td>Random seed. Every dot position is a pure function of the seed and its (slot, rank).</td>
</tr>
<tr>
<td><code>dotsPerUnit</code> (optional)</td>
<td><code>number</code></td>
<td>Dots per unit of value (the reciprocal of "people per dot"), usually zoom dependent. Ignored by GPURandomPointsInPolygon . Zero or a non-finite value draws no dots. Defaults to 1.</td>
</tr>
<tr>
<td><code>maskPlacement</code> (optional)</td>
<td><code>{ origin: readonly [number, number]; cellSize: readonly [number, number]; }</code></td>
<td>Mask origin and signed cell steps in polygon position units. Defaults to origin [0,0], cellSize [1,1].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPURandomPointsOnLine generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurandompointsonline-parameters"><code>GPURandomPointsOnLine</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURandomPointsOnLine</code>.</p>
<ul>
<li>Packer: <code>getGPUDotDensityParameterValues(settings)</code>, writes <code>GPU_DOT_DENSITY_PARAMETER_LENGTH</code> (8) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>seed</code>; other settings in the shared layout are ignored.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDotDensityParameterValues</code>:</p>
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
<td>Random seed. Every dot position is a pure function of the seed and its (slot, rank).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};