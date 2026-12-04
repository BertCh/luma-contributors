var e={slug:`api/gpu-spatial-analysis/landscape-ecology`,title:`Landscape ecology recipes`,html:`<h1 id="landscape-ecology-recipes">Landscape ecology recipes</h1>
<p>Related tasks: <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology">urban morphology and visibility</a> · <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">workflow recipes</a>.</p>
<p>Command-graph recipes append GPU kernels to a caller-owned graph. Inputs remain caller-owned.
Outputs are graph-owned transient views unless the caller supplies an <code>output</code> prop. Copy a
transient result to read it back on the CPU. The deprecated resistance recipe also accepts a
mixed <code>GPUGraph</code> and runs its named-port solve on the CPU. The bounded implementations document
their numerical definitions, provenance and failure signals.</p>
<h2 id="caller-owned-outputs-and-limits">Caller-owned outputs and limits</h2>
<p>Most recipes take an optional <code>output</code> prop. <code>addRasterResistanceConnectivityRecipe</code> requires
<code>output.potentials</code>, <code>output.vertexCurrents</code>, <code>output.diagnostics</code> and <code>output.solverStatus</code>. Every
supplied view must belong to the same graph and have the required format and length. Omitted
optional destinations use graph-owned transient views. The returned <code>outputs</code> map contains the
views the recipe used.</p>
<table>
<thead>
<tr>
<th>Recipe</th>
<th><code>output</code> entries</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>addLandscapeMetricsRecipe</code></td>
<td><code>patchMetrics</code>, <code>classMetrics</code>, <code>classAdjacency</code>, <code>aggregation</code>, <code>landscape</code>, <code>landscapeAggregation</code>, <code>landscapeCohesion</code>, and with <code>reconcilePatches</code> <code>reconciledPatches</code>, <code>patchParents</code></td>
</tr>
<tr>
<td><code>addPatchProximityRecipe</code></td>
<td><code>core</code>, <code>distances</code>, <code>metrics</code>, <code>horizontal</code>, <code>fields</code>, and with <code>reconcilePatches</code> <code>reconciledPatches</code>, <code>patchParents</code></td>
</tr>
<tr>
<td><code>addResistanceConnectivityRecipe</code></td>
<td><code>potentials</code>, <code>currents</code>, <code>diagnostics</code>, <code>status</code></td>
</tr>
<tr>
<td><code>addSparseResistanceConnectivityRecipe</code></td>
<td><code>potentials</code>, <code>currents</code>, <code>vertexCurrents</code>, <code>diagnostics</code>, <code>status</code></td>
</tr>
<tr>
<td><code>addRasterResistanceConnectivityRecipe</code></td>
<td>required <code>potentials</code>, <code>vertexCurrents</code>, <code>diagnostics</code>, <code>solverStatus</code>; optional <code>currents</code>, <code>edges</code>, <code>conductances</code> and the <code>status</code> scalars</td>
</tr>
<tr>
<td><code>addSegregationDecompositionRecipe</code></td>
<td><code>indices</code>, <code>validity</code>, <code>decomposition</code>, and with <code>randomization</code> <code>distribution</code>, <code>inference</code></td>
</tr>
<tr>
<td><code>addSegregationCounterfactualRecipe</code></td>
<td>the decomposition entries, <code>compositionOnly</code>, <code>spatialOnly</code></td>
</tr>
<tr>
<td><code>addPopulationSupportAlignmentRecipe</code></td>
<td><code>populations</code>, <code>alignmentCode</code>, <code>matchedMask</code>, <code>status</code> (storage for the named status stages)</td>
</tr>
</tbody>
</table>
<p>Limits are named constants and are rejected with a message that starts with the recipe ID and names
the prop: 256 classes (landscape metrics), 256 vertices, 65,536 edges and 4,096 iterations (dense
resistance), 1,048,576 vertices and 2,097,152 edges (sparse resistance), 1,048,576 cells and
2,097,152 edge slots (raster resistance), 65,536 replicates (decomposition) and 2,048 units
(counterfactual). Patch proximity
checks its patches-times-cells distance fields against the device storage binding size.</p>
<p>The landscape and segregation totals are reductions (<code>GPUReduction</code>) over per-patch or per-unit
terms, so the sums are tree sums rather than a serial loop and can differ from the former results in
the last float32 digits. Landscape patch measurements reuse <code>GPURasterPatchMetrics</code>; bounded
16-column raster runs accumulate integer same-class side counts and class adjacency. Class
perimeter, squared-area and weighted-perimeter sums use deterministic sorted segmented reductions.
Patch reconciliation unions seam neighbors in parallel and compresses their roots, always retaining
the lowest original patch ID. The counterfactual quantile mapping remains bounded at 2,048 units.</p>
<h2 id="addlandscapemetricsrecipe--ec01"><code>addLandscapeMetricsRecipe</code> — EC01</h2>
<p>Caller-owned output buffers must be distinct from each other and from both input buffers,
including the optional reconciliation outputs. The recipe rejects aliases before appending nodes.</p>
<p>Supply the complete raster <code>width</code>, <code>height</code>, physical <code>cellSize</code>, one patch ID per cell, and one
class ID per patch. Patch IDs outside <code>patchClasses.length</code> are background. Class IDs outside
<code>classCount</code> are excluded. The caller labels connected patches using the declared <code>connectivity</code>
(4 or 8); the recipe retains that provenance and counts adjacency through four orthogonal sides,
including when patches were labelled using eight-connectivity. To reconcile tile seams on the
complete resident raster, set <code>reconcilePatches: true</code>: GPU union/find merges adjacent same-class
patch IDs under the requested connectivity and relabels each cell with its smallest canonical ID.
Tile IDs must be globally unique before this operation; tile-local ID collisions cannot be inferred.
The returned provenance retains both the input and reconciled labels and the parent mapping.
Merged-away patch rows have zero area. Halos must be removed before assembling the complete grid;
there is no implicit out-of-core fetch or independently normalized per-tile summary.
Every supplied <code>output</code> view is checked for packed format, exact logical length, ownership,
STORAGE binding usage/ranges and aliases before allocating defaults or scheduling reconciliation. Patch metrics/parents have
one row per patch; class metrics/aggregation one per class; adjacency has <code>classCount</code> squared rows;
reconciled labels have one row per cell; landscape metrics have one row. Correct a rejected view and
retry with the same recipe ID on the unchanged graph.
Use exactly one patch-label spelling: <code>patches</code> is the legacy zero-based patch-row raster,
with out-of-range rows as background; <code>denseLabels</code> accepts the native <code>GPURasterPatchLabels</code>
port (0 background, labels 1..N). The dense adapter maps label <code>k</code> to patch row <code>k - 1</code> and retains
<code>converged</code>, <code>overflow</code> and <code>componentCount</code> evidence; never pass native labels as <code>patches</code>.
For unit cells, native labels <code>[0, 1, 1]</code> with one class give patch area <strong>2</strong>, excluding the first
background cell. Keep <code>patchClasses[0]</code> as the class for label 1. Incomplete native labels suppress
the dependent measurements; preserve the input status when retrying.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addLandscapeMetricsRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Native 3 x 1 labels [0, 1, 1], with complete producer status, imported into graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> denseLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addLandscapeMetricsRecipe>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'denseLabels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> patchClasses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one row, containing class 0</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> landscape</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addLandscapeMetricsRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native-landscape'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  denseLabels, patchClasses, classCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, connectivity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// landscape.outputs.patchMetrics row 0 area = 2 square units (two foreground cells).</span></span></code></pre>
<p>Both inputs, <code>patches</code> and <code>patchClasses</code>, must be packed <code>uint32</code> views whose buffers include
<code>Buffer.STORAGE</code>. Format, stride, graph ownership and aligned binding ranges/usage are checked before
any defaults or reconciliation, so correcting a rejected input permits the same retry.</p>
<ul>
<li><code>patchMetrics</code>: <code>[area, perimeter, cellCount, sameClassDirectedSideCount]</code>.</li>
</ul>
<p>The following slots are scalar words after reading the packed outputs; <code>p</code> and <code>c</code> are zero-based
patch and class rows. Areas use square <code>cellSize</code> coordinate units and perimeters use its length
unit. Percentages are already 0–100, with no hectare conversion.</p>
<table>
<thead>
<tr>
<th>Metric</th>
<th>Actual slot</th>
<th>Unit and undefined cases</th>
</tr>
</thead>
<tbody>
<tr>
<td>AREA</td>
<td><code>patchMetrics[4 * p]</code>, <code>classMetrics[4 * c]</code>, <code>landscape[2]</code></td>
<td>Square coordinate units; empty patch rows have 0 area; excluded patch rows retain their measured area; excluded class rows and valid landscape area omit those cells</td>
</tr>
<tr>
<td>MESH</td>
<td><code>classMetrics[4 * c + 2]</code>, <code>landscape[1]</code></td>
<td>Square coordinate units; class MESH is NaN with no valid landscape cells (the landscape sum is then NaN)</td>
</tr>
<tr>
<td>COHESION</td>
<td><code>classMetrics[4 * c + 3]</code>, <code>landscapeCohesion[0]</code></td>
<td>Percent; NaN with at most one valid landscape cell or zero weighted perimeter</td>
</tr>
<tr>
<td>AI</td>
<td><code>aggregation[c]</code>, <code>landscapeAggregation[0]</code></td>
<td>Percent; a class with at most one cell is NaN; its landscape contribution is 0; an empty landscape is NaN</td>
</tr>
<tr>
<td>CONTAG</td>
<td><code>landscape[0]</code></td>
<td>Percent; NaN with fewer than two present classes or a present class with no valid adjacency</td>
</tr>
</tbody>
</table>
<p>On metre grids, MESH in hectares is <code>landscape[1] / 10_000</code>; AREA uses the same conversion.
A <code>100 m × 100 m</code> single patch has <code>10,000 m² = 1 ha</code>, and its landscape MESH is also
<code>10_000 m²</code>, hence <code>1 ha</code>. For a single valid raster cell, class <code>aggregation[0]</code> is NaN and
<code>landscapeAggregation[0]</code> is 0; cohesion is NaN. These cell-count cases hold even when the cell's
physical area is 10,000 m².
Patch measurements retain excluded-class areas: patch rows <code>[0, 0, 1]</code>, classes <code>[0, 1]</code>,
<code>backgroundClass: 0</code> and cell area 6 produce patch areas <code>[12, 6]</code>, but valid landscape area 6.
Class/landscape exclusion does not erase the measured geometry of an existing patch.</p>
<ul>
<li><code>classMetrics</code>: <code>[area, sumPatchPerimeters, effectiveMeshSize, cohesionPercent]</code>.</li>
<li><code>classAdjacency</code>: directed same/different-class side counts in a dense class-by-class matrix.</li>
<li><code>aggregation</code>: 100 × observed same-class joins / maximum joins for that class's cell count.</li>
<li><code>landscape</code>: <code>[contagionPercent, effectiveMeshSize, validLandscapeArea, presentClassCount]</code>.</li>
<li><code>landscapeAggregation</code>: area-weighted class aggregation percentage. Undefined single-cell class
indices contribute zero, matching <code>lsm_l_ai</code> in landscapemetrics 2.2.1; an empty landscape is NaN.</li>
<li><code>landscapeCohesion</code>: cohesion percentage computed from all valid patches together, using their
pooled perimeter and perimeter-weighted square-root cell count. It is not an average of class
cohesion percentages; empty/single-cell landscapes and zero-perimeter policies yield NaN.</li>
</ul>
<p>Perimeters include domain boundaries and background contacts by default. <code>countBoundary: false</code>
excludes outer-domain contacts, and <code>countBackground: false</code> independently excludes contacts with
invalid/excluded classes. <code>backgroundClass</code> can designate one otherwise-valid class as excluded;
it does not enter class area or adjacency. These choices change perimeter-derived metrics and must
be recorded with results. Background does not enter valid
landscape area or the contagion adjacency distribution. Mesh size is the sum of squared patch areas
divided by total valid landscape area; landscape mesh sums the class values. Cohesion uses
<code>100 (1 - sum(p) / sum(p sqrt(n))) / (1 - 1/sqrt(N))</code>, where <code>p</code> is patch perimeter, <code>n</code> is patch cell
count and <code>N</code> is total valid landscape cell count. Square cells match the standard raster perimeter
convention; rectangular cells use their physical perimeters explicitly. Aggregation uses single-count
adjacencies and the compact-square maximum. Classes containing a single cell have undefined
aggregation (NaN), and empty/single-cell landscapes have undefined cohesion.</p>
<p>By default, contagion uses class area proportions multiplied by row-normalized directed adjacency probabilities,
with normalization by twice the log of the number of present classes. It is NaN with fewer than two
classes or when a present class has no valid adjacency. Set <code>contagionWeighting: 'adjacency'</code> for
landscapemetrics 2.2.1's joint-adjacency distribution, each pair count divided by all valid pair counts.
The modes differ when class area shares differ from their adjacency shares, including interior
background. This explicit choice preserves the area-weighted default and upstream reproduction.</p>
<p>The measurement path uses scratch proportional to cells plus patches plus the class adjacency
table, with no patches-times-cells allocation or raster scan per patch/class pair. The input labels
are adapted from zero-based patch rows to the dense one-based raster labels. Class and landscape
formulas and all public output layouts are unchanged; class tree sums may differ from the former
serial sums within float32 rounding tolerance (relative <code>1e-5</code>). Empty patch rows remain zero,
including merged-away rows; empty class aggregation and cohesion remain NaN.</p>
<p>The four-sides-per-cell integer counters require at most 1,073,741,823 cells. Device storage binding
limits also apply to the cell labels (4 bytes per cell) and patch output (16 bytes per patch); at the
portable 128 MiB limit these permit at most 33,554,432 cells and 8,388,608 patch rows. These limits
are checked before graph nodes are appended. The final dense class summary remains bounded at
256 classes. No timing claims are made for this implementation until GPU measurements are run.</p>
<h2 id="addpatchproximityrecipe--ec02"><code>addPatchProximityRecipe</code> — EC02</h2>
<p>Explicit <code>mode: 'boundary'</code> uses O(cells + patches + candidateCapacity) storage. <code>candidateRadius</code>
(default <code>searchRadius</code>) bounds the neighbor search. Inspect per-patch certification and
<code>status.candidateOverflow</code>: a radius cannot certify an omitted neighbor, and capacity overflow
invalidates all rows. In boundary mode <code>status.overflow</code> is always 0 and <code>status.requiredCount</code> is the patch
count; <code>status.count</code> is the number of valid patches. The first two words of the four-word
<code>uint32</code> view <code>intermediates.candidateRequirement</code> are the unclamped directed boundary-cell
candidate count and the capacity-exhaustion flag (0 or 1); the remaining words are reserved scratch.
Insufficient radius can set <code>candidateOverflow</code> while these first two words remain <code>[0, 0]</code>;
capacity exhaustion sets word 1 and invalidates every patch row. The reference layout remains the
default. Boundary work is bounded by 4,096 neighborhood visits, 1,073,741,823 rows and 1,431,655,765 candidate records, plus device limits.</p>
<p>Use exactly one patch-label spelling: <code>patches</code> is the legacy zero-based patch-row raster,
with out-of-range rows as background; <code>denseLabels</code> accepts the native <code>GPURasterPatchLabels</code>
port (0 background, labels 1..N). The dense adapter maps label <code>k</code> to patch row <code>k - 1</code> and retains
<code>converged</code>, <code>overflow</code> and <code>componentCount</code> evidence; never pass native labels as <code>patches</code>.
For unit cells, native labels <code>[0, 1, 1]</code> with one class give patch area <strong>2</strong>, excluding the first
background cell. Keep <code>patchClasses[0]</code> as the class for label 1.</p>
<p>The <code>proximity.inputStatus?.converged</code>, <code>proximity.inputStatus?.overflow</code> and
<code>proximity.inputStatus?.componentCount</code> guards are GPU views. After the submission finishes, read word zero
from each supplied guard's buffer, honoring the view's byte offset. Compare the decoded component count
with <code>patchClasses.length</code>; compare the decoded convergence and overflow words with zero.
A supplied convergence word of zero, nonzero producer overflow, or too many
components suppresses dependent measurements to NaN. In boundary mode it also clears every
<code>outputs.validity</code> row and <code>status.count</code> to zero; requested reconciliation labels and parents
become <code>0xffffffff</code>. This upstream labeling loss does not set search <code>status.candidateOverflow</code>.
That flag retains its radius/candidate-capacity meaning and the four-word
<code>intermediates.candidateRequirement</code> layout above remains unchanged. Check both input guards and
search diagnostics: a zero search flag cannot certify unfinished labels.</p>
<p>For nonconvergence, recover at the labeling producer (for example, increase its iteration budget
and finish labeling), then rerun the dependent recipe with the producer's guards still connected.
For producer/component capacity loss, rebuild the producer and affected consumers with sufficient
storage and patch-class rows. For search loss, increase <code>candidateRadius</code> or <code>candidateCapacity</code>
as indicated by the search diagnostics and rebuild. A later clean submission with converged,
fitting labels and sufficient search coverage restores validity, count, measurements and
reconciliation; resubmission can reuse existing allocations when the new input fits them.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addPatchProximityRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Native 3 x 1 labels [0, 1, 1], with complete producer status, imported into graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> denseLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addPatchProximityRecipe>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'denseLabels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> patchClasses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one row, containing class 0</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> proximity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addPatchProximityRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native-proximity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  denseLabels, patchClasses, edgeDepth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, searchRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// proximity.outputs.metrics row 0 patchArea = 2 square units, not 1 background cell.</span></span></code></pre>
<p>Use complete-domain patch labels and physical rectangular cell sizes. Landscape metric cell widths
and heights must remain finite and positive after float32 rounding; values such as <code>1e-47</code> round
to zero and are rejected before output reservation. <code>edgeDepth</code> is a distance in
the same units. A pixel is core only when its center is strictly farther than this depth from its
patch exterior, including background and the outer raster boundary. The exact cell-rectangle
boundary distance is used, not the distance between cell centers. <code>core</code> retains the per-cell mask.</p>
<p><code>distances</code> contains pairwise nearest rectangle-boundary distances; diagonal entries are infinity.
<code>metrics</code> contains <code>[patchArea, coreArea, nearestSameClassPatchDistance, proximity]</code>.
Use <code>output.metrics</code> to supply a destination for these per-patch rows. Self hits are
excluded; proximity sums other same-class patch area divided by squared edge-to-edge separation for
patches within <code>searchRadius</code>. No eligible neighbor gives infinite nearest distance and zero proximity.
Distinct same-class labels touching at an edge/corner yield zero distance and infinite proximity;
reconcile connected-component labels before treating these as ecological patches. Nodata is a core
barrier, but proximity is Euclidean separation, not a least-cost movement path. Process seams before
summaries. The exact separable rectangle transform computes horizontal distance to each patch, then vertical
Euclidean minimization. Core classification examines only the physical depth neighborhood. Work is
<code>O(P*C*(width+height) + P²*C)</code> and scratch is <code>O(P*C)</code> for <code>P</code> patches and <code>C</code> cells, replacing the
former pairwise <code>O(P²*C²)</code> cell comparison. No approximation or jump-flood error is introduced.
<code>intermediates.horizontal</code> and <code>intermediates.fields</code> expose the distance construction. Optional
<code>reconcilePatches: true</code> with <code>connectivity</code> performs the same seam union before measuring distances;
merged-away patch rows remain empty. Large patch counts still require explicit memory budgeting.</p>
<p>The default <code>distanceModel: 'cell-boundary'</code> retains rectangle separation. Choose <code>'cell-center'</code>
for raster edge-cell-center ENN distances, matching landscapemetrics; no eligible neighbor then gives
NaN nearest distance and zero proximity. The same physical search radius applies to the selected
metric. <code>coreModel: 'raster-erosion'</code> interprets integer <code>edgeDepth</code> as four-neighbor erosion layers,
while the default <code>'physical'</code> retains physical center-to-boundary depth. <code>coreBoundary: 'edge'</code>
(default) treats the outer domain as an edge; <code>'open'</code> ignores the domain exterior. Interior nodata
and other patches remain barriers in both modes. Direct landscapemetrics 2.2.1 core fixtures map
<code>consider_boundary=FALSE</code> to edge and <code>TRUE</code> to open, reflecting that pinned implementation's actual
padding behavior. These are explicit alternatives, not silent changes to existing results.</p>
<p><code>urban-landscape.R</code> directly executes upstream core and ENN on two separated patches touching the
domain boundary. The pinned package has no proximity-index function (<code>lsm_p_prox</code> is absent); the
proximity fixture explicitly composes its direct patch area and ENN for exactly two patches as
<code>otherArea / ENN²</code>. This composed evidence is distinguished from direct upstream core/ENN calls.</p>
<h2 id="addresistanceconnectivityrecipe--ec03-deprecated"><code>addResistanceConnectivityRecipe</code> — EC03 (deprecated)</h2>
<p>Use <code>addSparseResistanceConnectivityRecipe</code> for a GPU-resident solve or
<code>CPUResistanceConnectivityOperation</code> for a mixed graph. Both overloads take an undirected
edge list with one row per branch and one finite nonnegative conductance per edge, plus distinct
source and sink vertices. Parallel conductances add. Zero conductance is a barrier and self edges
carry no current. Convert positive resistance to conductance with <code>1 / resistance</code>.</p>
<ul>
<li>The <code>GPUCommandGraph</code> overload takes bound <code>edges</code> and <code>conductances</code> views. It preserves the
original single-thread float32 shader, recursive-residual stopping rule, final current-balance
check and <code>-solve</code> and <code>-edge-currents</code> node IDs. Caller-supplied output views must use disjoint
buffers across the recipe.</li>
<li>The <code>GPUGraph</code> overload takes <code>ResistanceConnectivityOperationProps</code> with logical input names,
<code>edgeCount</code> and all four named output destinations. It returns the names under <code>outputs</code> and
<code>status</code> with solver provenance. It runs grounded conjugate gradients in float64 and recomputes
balance, energy and currents from the published float32 voltages using float64 arithmetic.
If the recursive residual allows an early stop but current balance fails, it can use the remaining
iterations. Iteration counts and convergence can therefore differ between overloads.</li>
</ul>
<p>Both overloads accept 2–256 vertices, 1–65,536 edges and 1–4,096 iterations. They default to 256
iterations and a positive finite absolute current-balance tolerance of <code>1e-5</code>. They publish the
packed layouts below, retain reachable candidate voltages when certification fails, and mask
signed currents and certified resistance when current balance fails.</p>
<h2 id="cpuresistanceconnectivityoperation"><code>CPUResistanceConnectivityOperation</code></h2>
<p>Use this standalone mixed-graph stage for one source and one sink. Supply the <code>uint32x2</code> edge list
and <code>float32</code> conductances by distinct logical names, plus <code>edgeCount</code>, <code>vertexCount</code>, <code>source</code>
and <code>sink</code>. Supply all four logical names under <code>output</code>. The graph may supply new input values
on each execution. <code>computeResistanceConnectivityOnCPU</code> takes packed arrays instead and derives
<code>edgeCount</code> from the conductance array.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Packed format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>potentials</code></td>
<td><code>float32</code> per vertex</td>
<td>Candidate voltages. Vertices outside the grounded component have NaN voltages.</td>
</tr>
<tr>
<td><code>currents</code></td>
<td><code>float32</code> per edge</td>
<td>Signed current from the first endpoint to the second. Uncertified results are masked with NaN.</td>
</tr>
<tr>
<td><code>diagnostics</code></td>
<td>one <code>float32x4</code> row</td>
<td>Effective resistance, true maximum current residual, dissipated energy and recursive residual norm.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>one <code>uint32x4</code> row</td>
<td>Converged word, iteration count, source reachability and invalid edge count.</td>
</tr>
</tbody>
</table>
<p>The standalone APIs use float64 grounded conjugate gradients and certify current balance from
float32 voltages, including sink extraction. An empty edge list reports a disconnection with zero
current rows. The <code>maximumIterations</code> default is 256. The absolute current-balance <code>tolerance</code>
defaults to <code>1e-5</code> and must be positive and finite. Use 2–1,048,576 vertices and 0–2,097,152 edges,
with <code>maximumIterations * (edgeCount + vertexCount) &#x3C;= 2 ** 26</code>. The CPU vertex limit bounds live
vertex arrays to about 48 MiB. Packed edge inputs use at most 24 MiB.</p>
<p>Computation lens coverage is pending a mixed-graph voltage and current scenario.</p>
<p>{/* lens:CPUResistanceConnectivityOperation */}</p>
<h2 id="cpupairwiseresistanceoperation"><code>CPUPairwiseResistanceOperation</code></h2>
<p>Supply a caller-built undirected conductance network and 2–32 focal rows in the desired input
order. The stage reads edge rows as <code>uint32x2</code>, conductances as <code>float32</code> and focal vertex indices
as <code>uint32</code> from three distinct graph values. It solves grounded Laplacians on the CPU with
float64 Jacobi-preconditioned conjugate gradients. Zero-conductance branches are barriers.
Parallel conductances add and self branches carry no current.</p>
<p>The stage emits <code>focalCount * (focalCount - 1) / 2</code> rows in strict upper-triangle focal-position
order. Each <code>pairs</code> row contains the two original vertex indices. <code>resistance</code> is a float32 scalar
in inverse-conductance units, with a <code>uint32</code> validity word per pair. Two occurrences of the same
valid vertex yield certified zero resistance. A disconnected pair yields NaN with zero validity
and counts as resolved. A reachable unfinished pair may have a finite candidate with zero validity.
Use only rows with <code>validity = 1</code> as certified resistances.</p>
<p>Supply logical output names for <code>pairs</code>, <code>resistance</code>, <code>validity</code>, and the four <code>uint32</code> scalar
vectors under <code>output.status</code>:</p>
<ul>
<li><code>complete</code> is 1 when every pair is certified or proven disconnected.</li>
<li><code>invalidCount</code> counts invalid edge rows. Any invalid edge row suppresses all solves.</li>
<li><code>unresolvedCount</code> counts pairs with out-of-range focal indices, suppressed solves or no
definitive result.</li>
<li><code>iterationLimitReached</code> is 1 when an unresolved solve reaches its iteration budget without
meeting the true residual tolerance.</li>
</ul>
<p>Choose <code>vertexCount</code> from 1–1,048,576 and <code>edgeCount</code> from 0–2,097,152. The per-pair
<code>maximumIterations</code> defaults to 256 and <code>tolerance</code> defaults to <code>1e-5</code> with <code>0 &#x3C; tolerance &#x3C; 1</code>.
The combined budget must satisfy
<code>pairCount * maximumIterations * (edgeCount + vertexCount) &#x3C;= 2 ** 26</code>.
Counts, name bindings and solver settings are fixed at construction. Graph values may change
between runs. <code>computePairwiseResistanceOnCPU</code> accepts packed arrays and derives the edge and
focal counts. The table contains focal resistances and validity. For a one-pair raster current map,
use <code>addRasterResistanceConnectivityRecipe</code>.</p>
<p>Computation lens coverage is pending a focal-network scenario and recording.</p>
<p>{/* lens:CPUPairwiseResistanceOperation */}</p>
<h2 id="addsparseresistanceconnectivityrecipe--ec03"><code>addSparseResistanceConnectivityRecipe</code> — EC03</h2>
<p>Sparse grounded weighted-Laplacian resistance solve with unit current injection at <code>source</code> and
the <code>sink</code> held at potential zero. It runs on public luma.gl APIs: <code>GPUSort</code> and <code>GPUCOOToCSR</code>
build the CSR matrix, and a domain-specific Jacobi-preconditioned conjugate gradient (an unrolled,
GPU-gated bounded sequence) solves it. Use it instead of <code>addResistanceConnectivityRecipe</code> when a
network exceeds 256 vertices or 65,536 edges; the recipes are not interchangeable automatically.</p>
<p>Props: <code>edges</code> (<code>uint32x2</code>, each undirected edge once; 1 to 2,097,152 rows), <code>conductances</code>
(<code>float32</code>, one finite nonnegative value per edge), <code>vertexCount</code> (2 to 1,048,576), <code>source</code>, <code>sink</code>,
<code>maximumIterations</code> (1 to 4,096, default 1,024, compile-time), <code>tolerance</code> (absolute maximum
current-conservation residual, default 1e-4) and <code>connectivityIterations</code> (1 to 1,024, default 128,
compile-time). The unrolled iterations set the command node count, which the result reports as
<code>estimatedCommandNodeCount</code> (an upper bound: a fixed allowance of 64 for the sort, CSR assembly and
setup, which the published sort and scan grow with the edge count up to 55 at the largest input,
plus 5 per PCG iteration and 2 per connectivity round, at most about 22,700) and checks against the default budget of 32,768 nodes before any node is added. Parallel
conductances add, zero conductance is a barrier and self edges carry no
current. An endpoint at or beyond <code>vertexCount</code>, or a non-finite or negative conductance, makes the
edge invalid: invalid edges are counted in <code>status.w</code> and nothing is solved.</p>
<ul>
<li><code>potentials</code>: candidate voltages, also when the iteration budget is exhausted. NaN when the solve
did not run, or when the component labels converged and the vertex is outside the sink component.</li>
<li><code>currents</code>: signed current from the first endpoint to the second; NaN unless converged.</li>
<li><code>vertexCurrents</code>: Circuitscape-style node current, the larger of the summed inflow and outflow of
the incident edge currents (equal to <code>(sum |branch| + |injection|) / 2</code> under conservation, so the
source and sink read 1). NaN unless converged, or outside the sink component.</li>
<li><code>diagnostics</code>: <code>[effectiveResistance, maximumTrueResidual, dissipatedEnergy, recursiveResidualNorm]</code>.
Effective resistance is <code>potentials[source]</code>, NaN unless converged. Residual and energy are NaN
unless the solve ran. The energy of a unit current equals the effective resistance.</li>
<li><code>status</code>: <code>[converged, iterations, reachable, invalidEdges]</code>. <code>iterations</code> is the number of PCG
iterations actually run. <code>reachable</code> is 1 when the source and sink share a component label (labels
spread only along positive-conductance edges, so a match proves connectivity), 0 when the labels
converged and differ or any edge is invalid, and 2 when they differ but propagation did not
converge within <code>connectivityIterations</code>. Raise <code>connectivityIterations</code> when <code>reachable</code> is 2.
The solve still runs when <code>reachable</code> is 2; nothing is masked in that case. <code>converged</code> is 1 only
when no edge is invalid, <code>reachable</code> is not 0, the independently recomputed true maximum current
residual (over every vertex) is at most <code>tolerance</code>, and the resistance and energy are finite.
When <code>reachable</code> is 2 (labels undetermined), <code>converged</code> additionally requires the maximum
residual to be below <code>1 / vertexCount</code>, which proves the source reaches the sink.</li>
</ul>
<p>The provenance records the inputs, tolerance, both iteration budgets and
<code>solver: 'grounded-jacobi-conjugate-gradient'</code>.</p>
<p>Limits: 1,048,576 vertices and 2,097,152 edges (4,194,304 half-edges; this covers a 1024 x 1024
four-neighbour raster with 2,095,104 edges). The graph holds about <code>5 * maximumIterations + 2 * connectivityIterations + 30</code> nodes plus the sort nodes (at most about 22,600), below the
repository compile-cost cap of 32,768. The default configuration has about 5,400 nodes.</p>
<p>Precision: storage and arithmetic are float32. Dot products and the residual and energy reductions
are deterministic pairwise trees without float atomics, so results are reproducible for fixed inputs,
device and size. The dominant error is cancellation in <code>v_i - v_j</code> (about <code>eps * |v| * g</code>), which
grows with conductance contrast times voltage magnitude (<code>v_source</code> equals the effective
resistance). Normalise conductances so that the largest is about 1 before calling; the recipe does
not rescale silently. If <code>converged</code> is 0 with a small residual, loosen <code>tolerance</code> or rescale.
The default tolerance is 1e-4 (the small recipe uses 1e-5). Validation: the Circuitscape.jl 7-vertex
golden for all six pairs (voltages, branch currents and node currents), agreement with the small
recipe on a 200-vertex graph with a disconnected component, and a 64 x 64 lattice against a float64
oracle.</p>
<p>Iteration count and watchdog risk: Jacobi-PCG on an <code>N x N</code> grid needs O(N) iterations (roughly 200
to 600 at N = 64, thousands at N = 1024); the cap is 4,096 and an unconverged run reports
<code>converged = 0</code> with its residual. The whole graph is one submission with no continuation. A
1024 x 1024 problem at 4,096 iterations moves hundreds of gigabytes in one command buffer and can
trigger a GPU watchdog device loss (about 2 s on Windows and Chrome). Keep large problems to fewer
iterations or smaller grids. About 20,000 dispatches are encoded per execution even after
convergence (gated dispatches run zero workgroups), so expect several to tens of milliseconds of
encoding. No multigrid or stronger preconditioner is provided.</p>
<h2 id="addrasterresistanceconnectivityrecipe--ec03-r"><code>addRasterResistanceConnectivityRecipe</code> — EC03-R</h2>
<p>Circuit connectivity across a resistance raster between one source cell and one sink cell. Each cell
is a vertex. Each pair of neighbouring cells with data is an edge with conductance</p>
<p><code>g(a, b) = 2 / (R(a) + R(b)) / edgeLength(a, b)</code>,</p>
<p>the inverse of the mean resistance of the two cells per unit of ground distance between their
centres. Diagonal neighbours use the diagonal length. Resistance is per unit ground length: an edge
is a resistor of <code>mean(R) * edgeLength</code>.</p>
<p>This is not Circuitscape's convention. Circuitscape's raster pairwise mode uses <code>1 / mean(R)</code> for
cardinal neighbours and <code>1 / (sqrt(2) * mean(R))</code> for diagonal ones and never divides by the cell
size. On a planar grid of square cells of size <code>s</code> (<code>cellSizeMode: 'uniform'</code>) every conductance here
is Circuitscape's divided by <code>s</code>, so the current map is the same and potentials and effective
resistance are <code>s</code> times Circuitscape's (two cells with <code>R = 1</code> and <code>s = 30</code> give 30; Circuitscape
gives 1). With rectangular cells, and in <code>'geographic'</code> and <code>'web-mercator'</code> mode where the edge
length changes with the row, the conductance ratios differ and the current map differs too. The spec
pins the convention with two-cell, three-cell and 2 x 2 circuits solved by hand; no Circuitscape
raster output is used. The edge list and the conductances are built on
the GPU, one invocation per edge slot, and solved by <code>addSparseResistanceConnectivityRecipe</code> with
unit current injected at <code>source</code> and the <code>sink</code> held at potential zero. The recipe composes its
stages through the recipe builder and returns <code>contributors</code>, <code>outputs</code>, <code>intermediates</code>, <code>status</code>
(per stage) and <code>provenance</code>.</p>
<p>Props: <code>grid</code> (the raster grid), <code>resistance</code> (a published raster band: buffer or texture; scale,
offset and the no-data value are resolved first), <code>parameters</code> (at least 8 float32 values packed by
<code>getRasterResistanceConnectivityParameterValues(grid, target, cellSizeMode)</code>: the affine and the row georeference, so a
new georeference does not recompile), <code>neighborhood</code> (4 or 8, default 8), <code>cellSizeMode</code> (default
<code>'uniform'</code>), <code>source</code> and <code>sink</code> (cell indices <code>row * width + column</code>), and the sparse solve's
<code>maximumIterations</code> (1 to 4,096, default 1,024), <code>tolerance</code> (default 1e-4) and
<code>connectivityIterations</code> (1 to 1,024, default 128). Compile-time: the grid size, <code>neighborhood</code>,
<code>cellSizeMode</code>, <code>source</code>, <code>sink</code>, <code>tolerance</code> and the iteration budgets; per-frame: <code>parameters</code> and
the resistance values.</p>
<p>Edge length: in <code>'uniform'</code> mode the affine maps the pixel step to a world step, so rotated and
sheared grids are exact (lengths are in affine units; geographic degrees are not meters).
<code>'web-mercator'</code> and <code>'geographic'</code> measure WGS84 ground meters with the row scale at the midpoint
row of the edge, the rule of the terrain flow measures, and need an axis-aligned grid on every
frame. When updating the georeference, call
<code>getRasterResistanceConnectivityParameterValues(grid, target, cellSizeMode)</code> with the recipe's
fixed mode; pass <code>undefined</code> for <code>target</code> when allocating a fresh parameter array. Geographic and
Web Mercator updates reject rotation/shear. Uniform mode supports both rotation and shear.</p>
<p>Edge slots have a fixed layout, <code>cell * slotsPerCell + direction</code>: east and south for four
neighbours (two slots per cell), plus south-east and south-west for eight (four slots per cell).
A slot whose neighbour is off the grid is the self edge <code>(cell, cell)</code>; a slot touching a no-data
cell has zero conductance. <code>currents</code>, <code>edges</code> and <code>conductances</code> follow this layout.</p>
<p>No-data, zero and negative resistance:</p>
<ul>
<li>No-data (zero validity, the band's no-data value, or a non-finite resistance including
<code>+Infinity</code>) removes the cell from the circuit, like an absolute barrier: its edges have zero
conductance and its potential and current are NaN.</li>
<li>A cell with data and a zero or negative resistance is invalid. It cannot be represented in a
conductance Laplacian (zero resistance is an infinite conductance), so it is not silently treated
as a barrier or a short circuit: such cells are counted in stage <code>resistance</code> (<code>invalidCount</code>),
every edge they share with a cell with data gets a NaN conductance, and the sparse solve counts
those edges (<code>solverStatus.w</code>, stage <code>solve</code> <code>invalidCount</code>) and publishes no potentials. Clamp
resistances to a positive minimum, or mark them no-data, before calling.</li>
<li>Two neighbouring positive resistances so small that <code>2 / (R(a) + R(b)) / edgeLength</code> exceeds the
float32 maximum (about 3.4e38; for example <code>R = 1e-35</code> on both sides of a <code>1e-4</code> cell) are
invalid in the same way: the edge gets a NaN conductance and both cells are counted in stage
<code>resistance</code>, so that count is nonzero whenever the solve reports invalid edges.</li>
</ul>
<p>Outputs (caller-owned): <code>potentials</code> and <code>vertexCurrents</code> (one per cell, the current map; NaN outside
the sink's component), <code>diagnostics</code> and <code>solverStatus</code> as in the sparse recipe (<code>solverStatus</code> is
its <code>status</code>), and optionally <code>currents</code> (one per edge slot), <code>edges</code> and <code>conductances</code>. The status
stages are <code>resistance</code> (<code>invalidCount</code>) and <code>solve</code> (<code>converged</code>, <code>iterationCount</code>,
<code>iterationLimitReached</code>, <code>invalidCount</code>); pass <code>output.status</code> views to read them, otherwise they
are graph-owned. Read the third word of <code>solverStatus</code> for the sparse solve's reachability code.</p>
<p>Limits: at most 1,048,576 cells (the vertex limit of the sparse solve) and at most 2,097,152 edge
slots (its edge limit): 1024 × 1024 cells with four neighbours, 524,288 cells (for example
1024 × 512) with eight. Both are rejected at construction with a message that names the limit. The
command node count is the sparse recipe's plus an allowance of 16 for the adapter stages, reported
as <code>estimatedCommandNodeCount</code>. The precision and watchdog notes of the sparse recipe apply; with
ground meters as edge lengths the conductances are small, which the solve tolerates but does not
rescale.</p>
<p>Validation: a binary64 dense circuit solve of the same edge list on small grids (uniform resistance,
a no-data wall with a one-cell gap that carries the whole current, no-data holes including NaN and
<code>+Infinity</code>, both neighbourhoods, a sheared affine and a geographic grid) checks every conductance,
potential and node current and the effective resistance; a closed wall reports the sink unreachable;
zero and negative resistances, and positive resistances whose conductance overflows float32, are
counted and block the solve. The edge list is checked against an adjacency built by comparing
every pair of cells (each neighbouring pair exactly once, no other edges) on non-square grids, one-row
and one-column grids and non-square cells, with four and eight neighbours.</p>
<h2 id="addsegregationdecompositionrecipe--ec04"><code>addSegregationDecompositionRecipe</code> — EC04</h2>
<p>Supply four common-support population tables in this order: baseline, composition-only
counterfactual, spatial-only counterfactual, final. Every <code>float32x2</code> row holds focal and complement
group counts. <code>supportId</code> and <code>counterfactualMethod</code> record the caller's explicit alignment and
counterfactual construction. This recipe does not silently align geographic units, construct a
counterfactual or infer that two equal-length tables describe the same boundaries.</p>
<p>Each table's dissimilarity is <code>0.5 sum(abs(focal/focalTotal - complement/complementTotal))</code>.
Negative/nonfinite counts, or a zero regional group total, invalidate that scenario. <code>indices</code>
contains the four statistics, and <code>validity</code> preserves each scenario's validity. <code>decomposition</code>
contains <code>[observedChange, compositionComponent, spatialComponent, conservationResidual]</code> using the
two-factor Shapley average of both replacement orders. Its components sum to observed change up to
floating-point error. This compares supplied counterfactuals. Optional <code>randomization</code> adds a paired within-support label
exchange test: each spatial unit independently swaps baseline/final labels, and each replicate
recomputes both dissimilarities. The null requires exchangeability of those two labels within each
unit and allows spatial dependence and fixed locations.</p>
<p>Set <code>randomization.replicates</code> and supply a <code>seed</code> to generate swaps with <code>Philox4x32-10</code>.
<code>provenance.randomization</code> then records <code>source: 'generated'</code>, <code>generator</code> and <code>seed</code>.
For caller-supplied swaps, pass a <code>swaps</code> mask with one <code>uint32</code> 0/1 value per replicate and unit,
in replicate-major order. This route ignores any seed and records <code>source: 'supplied'</code> and the live
<code>swaps</code> view in provenance. For replay, preserve the exact mask contents used for the submission.</p>
<p>The recipe returns separate distribution and inference outputs. Inference contains
<code>[observedChange, twoSidedPlusOneP, validReplicates, extremeReplicates]</code>. Any invalid replicate
withholds the p-value instead of silently dropping it. A replicate
is extreme when its absolute change is at least that of the observed change recomputed in the
replicates' own serial summation order, so an exchange that leaves both tables unchanged (no swap,
every swap, or swaps of units whose baseline and final rows are equal) ties it exactly; the
published <code>observedChange</code> stays the tree-reduced difference of <code>indices</code>, which can differ from
it by a few float32 units in the last place. Every option is validated before the recipe adds a
command node. Caller outputs must have disjoint logical byte ranges from all population tables,
optional swap masks and other outputs, including aliases imported through different handles.
Disjoint ranges may share one graph buffer handle when they are used in separate dispatches;
co-bound read/write views must use separate physical buffers. These checks occur before scenario
nodes or transient outputs are added, so a corrected output can retry the same recipe ID.
All supplied binding ranges and STORAGE usages are also checked here, including large optional
swap tables and caller-owned inference outputs; an invalid device binding reserves no output IDs.
Alternative segregation statistics remain separately named analyses.</p>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationchange"><code>GPUSegregationChange</code></a> extends the comparison
to the global and local <code>GPUSegregation</code> tables and offers an additional pooled-row null.</p>
<h2 id="explicit-support-alignment-and-counterfactual-generation">Explicit support alignment and counterfactual generation</h2>
<p><code>addPopulationSupportAlignmentRecipe</code> joins <code>sourceIds</code> and <code>targetIds</code> on GPU, reordering focal and
complement counts onto a caller-chosen support. Duplicate or missing IDs produce NaN rows.
The recipe returns <code>{contributors, outputs, intermediates, status, provenance}</code>. Under
<code>status.stages</code>, <code>missing-targets</code>, <code>ambiguous-targets</code> and <code>excluded-sources</code> each expose a
one-row <code>uint32</code> <code>status.invalidCount</code>. The <code>alignment</code> stage exposes a one-row <code>uint32</code>
<code>status.complete</code>, set to 1 when the supports match one-to-one with no excluded source rows.
The four views address the corresponding words of the contributor's certificate and require no
extra GPU commands. <code>intermediates</code> is empty because this recipe adds one contributor.
Use conservative areal redistribution before aligning IDs when geographic supports differ.</p>
<h2 id="gpupopulationsupportalignment"><code>GPUPopulationSupportAlignment</code></h2>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.population-support-alignment">View population support alignment (result)</a></p>
<h3 id="how-it-computes">How it computes</h3>
<p>{/* lens:GPUPopulationSupportAlignment */}</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.population-support-alignment">View population support alignment (graph)</a></p>
<p>The synthetic fixture includes a unique reordered match, duplicate source and target IDs, a missing
target, an excluded source, and a valid <code>0xffffffff</code> ID. Its target alignment codes are
<code>[0, 2, 1, 2, 2, 0]</code>, its matched mask is <code>[1, 0, 0, 0, 0, 1]</code>, and its packed status is
<code>[0, 1, 3, 1]</code>.</p>
<p>The class takes <code>GPUPopulationSupportAlignmentProps</code> with four required views.
<code>output.populations</code> is <code>float32x2</code> with one row per target. <code>output.alignmentCode</code> and
<code>output.matchedMask</code> are <code>uint32</code> with one row per target, and <code>output.status</code> is one
<code>uint32x4</code> row. <code>GPUPopulationSupportAlignmentRecipeProps</code> lets callers supply any of these
views under <code>output</code> and allocates transient views for omissions. The recipe returns the row
views under <code>outputs</code> and the certificate scalars under <code>status.stages</code>.
Two indexed <code>GPUKeyLookup</code> operations replace exhaustive source/target scans: one matches targets to
sources and reports excluded sources, and one detects repeated target IDs. Counts use parallel
reductions. Work is sorting plus indexed lookups; no invocation scans an entire support table.
Population values are copied without checking whether they are finite or nonnegative. This stage
aligns identifiers; downstream segregation statistics validate population counts.</p>
<p>The diagnostic <code>alignmentCode</code> is <code>0</code> for a unique match, <code>1</code> for no source, and <code>2</code> for an ambiguous
source or target. <code>POPULATION_SUPPORT_ALIGNMENT_CODES</code> exports <code>MATCHED</code>, <code>MISSING</code> and <code>AMBIGUOUS</code>;
<code>decodePopulationSupportAlignmentCode(code)</code> returns <code>'matched'</code>, <code>'missing'</code>, <code>'ambiguous'</code>, or
<code>'unknown'</code> for an unrecognized code. A missing source takes precedence over a repeated target.
<code>matchedMask</code> is <code>1</code> only for a unique match and <code>0</code> otherwise. Pass it as a downstream <code>mask</code>
(for example, to column quantiles); diagnostic codes must not select rows. The old <code>validity</code>
output has been removed. A matched row certifies its IDs only, not finite population values.
The contributor requires all four output views and rejects outputs sharing a graph handle or a
known imported physical buffer, naming both conflicting ports. Distinct imports of one buffer do not isolate writes.
Alignment recipes validate input layouts and all supplied output layouts, graph ownership and
aliases before allocating transient outputs, so a corrected override can retry with the same ID
on the same graph after a validation error.
Only the four declared output keys participate in layout, ownership and alias validation;
metadata on an override variable is ignored.
The contributor and operation forms use
<code>[complete, missingTargetRows, ambiguousTargetRows, excludedSourceRows]</code> for their packed status.
Excluded rows are counted individually even if they share an ID. Every uint32 identifier, including
<code>0xffffffff</code>, is a valid support ID. Internally, a zero high word widens keys to uint32x2 so the
key lookup's missing-key sentinel cannot discard that ID.</p>
<p>Per-frame inputs are the contents of <code>populations</code>, <code>sourceIds</code> and <code>targetIds</code>. View lengths and
output bindings are compile-time. All inputs must be single packed views, and widened keys and
sort scratch must fit device storage bindings. There are no coordinates or numeric parameters.</p>
<h2 id="cpupopulationsupportalignmentoperation"><code>CPUPopulationSupportAlignmentOperation</code></h2>
<p>Prefer this CPU stage when support data is already on the host. It uses maps in expected
O(sourceCount + targetCount) time, then publishes exactly the same populations, alignment codes,
matched mask and packed status as the GPU contributor. <code>computePopulationSupportAlignmentOnCPU</code> exposes the pure
typed-array calculation without a device. The CPU implementation has no GPU scratch or binding
limit. Both paths require nonempty source/target support and exactly two population components per
source ID. Nonfinite or negative population values are copied unchanged. No arithmetic or additional
rounding is applied to populations.</p>
<h2 id="gpupopulationsupportalignmentoperation"><code>GPUPopulationSupportAlignmentOperation</code></h2>
<p>Both operation classes accept the same <code>PopulationSupportAlignmentOperationProps</code>: logical graph
names for <code>populations</code>, <code>sourceIds</code> and <code>targetIds</code>, a positive <code>targetCount</code>, and output names for
<code>populations</code>, <code>alignmentCode</code>, <code>matchedMask</code> and <code>status</code>. Use these stages beside other CPU/GPU
operations in the published <code>GPUGraph</code>. The compiler lowers the GPU stages directly, and the
executor handles transfers at CPU/GPU boundaries. The output populations can feed the next GPU contributor
without application-managed readback/upload glue.</p>
<p>The CPU operation uses the construction-time <code>targetCount</code> to size its outputs and check the number of target IDs at execution.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {CPUPopulationSupportAlignmentOperation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Number of target analysis-unit rows, fixed when constructing this operation.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> analysisUnitCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'population-alignment'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUPopulationSupportAlignmentOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  populations: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sourcePopulation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceIds: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sourceIds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetIds: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'analysisIds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetCount: analysisUnitCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    populations: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'alignedPopulation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    alignmentCode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'alignmentCodes'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    matchedMask: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'matchedRows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'alignmentStatus'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Later GPU operations consume the logical value 'alignedPopulation'.</span></span></code></pre>
<p>Node specs compare maps with an independent exhaustive scan over all 729 pairs of three-row
supports, hand-calculated duplicate/missing cases, and a 100,001-row reorder. Headless specs compare
every CPU/GPU output exactly (including NaNs and all uint32 IDs) and chain CPU alignment into GPU
alignment over 257 rows. Headless execution is part of the lead's verification gates.</p>
<h2 id="segregation-counterfactual-generation">Segregation counterfactual generation</h2>
<p><code>addSegregationCounterfactualRecipe</code> takes aligned baseline/final tables and explicitly selects
<code>composition</code>, <code>dual-composition</code> or <code>share</code>. It implements the PySAL empirical-CDF convention:
average-tie percentile ranks map to linearly interpolated quantiles of the comparison distribution.
Composition targets each source unit's total through subtraction, subject to rounding. Dual
composition maps both groups independently. Share mode rescales each group when it has positive
mapped mass. Zero-population units have zero
composition. Both replacement-order tables are returned and passed to the existing Shapley recipe.
The current implementation supports 2,048 units, with bounded GPU sorting/ranking; inputs are not
silently sampled. The package's baseline-minus-final decomposition sign is reversed to this API's
explicit final-minus-baseline convention.</p>
<p>Caller-owned outputs must have disjoint logical byte ranges from the baseline/final inputs and
from other results. To share an allocation between <code>compositionOnly</code> and <code>spatialOnly</code>, create both
disjoint subviews on <strong>one graph buffer handle</strong>. Separate imports of the same physical buffer are
rejected when either handle is written, even with disjoint ranges. Views bound together in one
dispatch additionally need disjoint aligned binding ranges. A read-only and a writable binding in
the same dispatch must use <strong>different physical buffers</strong>: for example, <code>indices</code> and
<code>decomposition</code> cannot share a buffer even at bytes 0 and 256. All supplied output formats, lengths,
graph ownership and these alias rules are checked before declaring transient views or adding
commands. After correcting a rejected override, the recipe can be retried with the same ID on the
same graph.</p>
<p>The direct recipe schedules generation before dissimilarity decomposition, including when
used within a prepared recipe. The result exposes both stages in order, the generated tables
and decomposition outputs, and an empty <code>intermediates</code> record. The four
<code>status.stages[].status.complete</code> views alias the four existing dissimilarity validity words
in baseline, composition-only, spatial-only and final order.</p>
<h2 id="gpusegregationcounterfactualtables"><code>GPUSegregationCounterfactualTables</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add the producer to a
<code>GPUCommandGraph</code> to generate the two replacement tables directly. For a mixed graph, use
the named CPU or GPU operation below.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td>Optional producer ID. Defaults to <code>'segregation-counterfactual'</code>.</td>
</tr>
<tr>
<td><code>baseline</code>, <code>final</code></td>
<td>Packed <code>float32x2</code> views of focal and complement counts in the same unit order, each with 1–2,048 rows.</td>
</tr>
<tr>
<td><code>method</code></td>
<td>Required construction-time choice of <code>'composition'</code>, <code>'dual-composition'</code> or <code>'share'</code>.</td>
</tr>
<tr>
<td><code>output.compositionOnly</code>, <code>output.spatialOnly</code></td>
<td>Caller-owned packed <code>float32x2</code> views with the same row count as the inputs.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Optional caller-owned two-word <code>uint32</code> view in composition-only, spatial-only order. Each word is 1 when every generated count in that table is finite and nonnegative.</td>
</tr>
</tbody>
</table>
<p>Each direction maps averaged percentile ranks to linearly interpolated comparison
quantiles. Zero-size units contribute zero composition. An unusable count, including a NaN
from a missing or ambiguous aligned row, withholds both tables. Each group needs positive
regional mass in both periods. Inspect the alignment diagnostics when source-only IDs fall
outside the chosen support. The producer does no coordinate transformation.</p>
<p>Composition reconstructs the complement by subtracting the mapped focal count from the
original unit total. Even a representable minority count can disappear if the total and focal
count round to the same value. Identical <code>(2 ** 60, 1)</code> rows produce <code>(2 ** 60, 0)</code> in both
the GPU and CPU paths. Dual composition maps both groups independently, so the unit total
can change. Share mode rescales each mapped column to its original regional total, subject
to rounding. A zero mapped mass gives that column NaNs and clears that table's validity
word. The other column and reverse direction retain their own results.</p>
<p>The reference GPU path uses two serial quadratic dispatches with six scratch floats per
row per direction. Keep counts and intermediate totals within the finite float32 range.
The caller-selected row count, method and bindings stay fixed during execution. Use disjoint
logical output ranges and the graph-buffer and aligned-binding rules described above.</p>
<p>{/* lens:GPUSegregationCounterfactualTables */}</p>
<h3 id="gpusegregationcounterfactualoperation"><code>GPUSegregationCounterfactualOperation</code></h3>
<p>Import the operation from the same package subpath and add it to a <code>GPUGraph</code>. Set
<code>baseline</code> and <code>final</code> to logical values in packed <code>float32x2</code> format. Supply <code>unitCount</code>
and <code>method</code> at construction. All three output names are required, including the two-word
<code>validity</code> value. The 2,048-unit reference cap applies.</p>
<h3 id="cpusegregationcounterfactualoperation"><code>CPUSegregationCounterfactualOperation</code></h3>
<p>Use the same logical ports for host-held populations. The CPU operation packs multiple
chunks and uses a float64 sort and tie scan in O(n log n), rounding each count to float32
at output. Near ties and at float32 range limits it can differ from GPU generation. The CPU
operation has no 2,048-unit cap. Use <code>computeSegregationCounterfactualOnCPU</code> for contiguous
<code>Float32Array</code> inputs outside a graph. The published mixed executor handles transfers when
CPU and GPU stages are connected.</p>
<h2 id="gputwogroupsegregationchangeoperation"><code>GPUTwoGroupSegregationChangeOperation</code></h2>
<p>Pass generated or caller-supplied population tables to the deterministic two-group form of
<a href="#gpusegregationchange"><code>GPUSegregationChange</code></a>. For example, given a <code>GPUGraph</code> with
<code>baseline</code> and <code>alignedFinal</code> population values on the same support:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSegregationCounterfactualOperation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTwoGroupSegregationChangeOperation</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unitCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSegregationCounterfactualOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  baseline: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'baseline'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  final: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'alignedFinal'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  unitCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'composition'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    compositionOnly: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'composition'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    spatialOnly: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spatial'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counterfactualValidity'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTwoGroupSegregationChangeOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  populations: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'baseline'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'composition'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spatial'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'alignedFinal'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  unitCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  supportId: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'analysis-units'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  counterfactualMethod: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'composition'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indices: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'indices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'indexValidity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    decomposition: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'changeAndTerms'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {complete: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The change operation reinterprets each packed count view as scalar row-major storage over
the same buffer and byte offset. It supports the five scopes of the direct contributor,
up to 65,536 units and 16 scales, subject to command and device binding limits. The default
is global and aspatial. A CSR scale can name <code>overflow</code> and <code>candidateOverflow</code> loss flags.
The required output status name is <code>complete</code>. Unsupported resource names in the input
and output status records are rejected. This form computes deterministic decomposition.</p>
<p>An undefined counterfactual index withholds the corresponding Shapley terms and residual.
The endpoint change can remain defined. Table validity certifies generated counts, while
the change operation independently checks whether each index is defined. The four scenario
blocks of <code>indices</code> and <code>validity</code> follow the supplied order. Each row of
<code>decomposition</code> holds the final-minus-baseline change, composition term, spatial term and
residual.</p>
<p>An optional logical <code>parameters</code> name binds a live two-row <code>float32</code> value in
<code>[selfWeight, atkinsonInequalityAversion]</code> order. With the port omitted, the operation
uses its configured numeric settings and their defaults.</p>
<p>{/* parameters: GPUTwoGroupSegregationChangeOperation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputwogroupsegregationchangeoperation-parameters"><code>GPUTwoGroupSegregationChangeOperation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTwoGroupSegregationChangeOperation</code>.</p>
<ul>
<li>Packer: <code>getGPUSegregationParameterValues(settings?, id?)</code>, writes <code>GPU_SEGREGATION_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSegregationParameterValues</code>:</p>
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
<td><code>selfWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative weight of a unit in its own environment, defaulting to 1 with zero excluding it.</td>
</tr>
<tr>
<td><code>atkinsonInequalityAversion</code> (optional)</td>
<td><code>number</code></td>
<td>Atkinson inequality-aversion parameter in (0, 1), defaulting to 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="references-and-measured-scaling">References and measured scaling</h2>
<p><code>modules/analysis/test/oracles/urban-ecology.py</code> records NumPy/SciPy/Shapely/NetworkX composed references.
<code>urban-ecology-advanced.py</code> directly executes segregation 2.5.3 for all three counterfactual methods,
Shapley components and all replay assignments of the four-unit paired-label fixture. It pins momepy
0.10.0, NumPy 2.2.6 and Shapely 2.1.2 and records the pandas version; these are direct upstream calls,
not reimplementations of the GPU formulas. <code>urban-landscape.R</code> directly executes landscapemetrics
2.2.1 and terra 1.9.50 for patch area/perimeter, class and landscape mesh/cohesion/aggregation (including a single-cell class), both boundary-edge
policies, and joint-adjacency contagion on square-cell fixtures with interior background. Upstream
hectares are converted to square projected units. Rectangular-cell physical edge lengths are tested
independently; this is not blanket upstream metric parity. Circuitscape Julia was not executed locally. The small resistance solver additionally passes six
source/sink comparisons against the pinned Circuitscape upstream <code>sgNetworkVerify2</code> golden files:
all seven-node potentials, absolute branch currents and unit-source effective resistances agree
within <code>1e-4</code>, alongside true residual and energy checks. These are authentic upstream regression
outputs, not values generated by our SciPy oracle. The pinned tree
<code>4e0d29d3a7f2ed542a9f2ade782ea554c54b4ae7</code> identifies Circuitscape.jl 6.1.0, but its legacy
verification configuration declares 3.5.5 and the historical golden-producing binary is unspecified.
No freshly executed Julia-version parity is claimed. The repository provenance manifest and licenses described in <code>modules/analysis/test/oracles/upstream-golden/README.md</code>
retain source URLs, hashes and unmodified inputs/outputs. Independent SciPy nonuniform-network
solves and exact electrical-network identities cover additional cases. The focused GPU golden
suite passed six cases; a node integrity test verifies the retained bytes and expected values.</p>
<p>The measured execution record
separates preparation, compilation, first execution, repeated resident wall time, readback and
scratch memory. Native Apple WebGPU passed exact proximity at 32², 128² and 256² cells; the largest resident median was
about 18.4 ms. Sparse resistance benchmarks are pending re-measurement (EC03).</p>
<p>The 2026-10-24 execution record describes the former serial landscape measurement path; the
replacement above has not yet been benchmarked. That historical record
reruns those proximity curves and adds complete class/landscape summaries at 32²,
128² and 256² cells. Two rectangular classes provide closed-form aggregation, pooled cohesion,
mesh and area checks; the largest absolute certificate error is below <code>1e-5</code>. Landscape summary
resident medians were approximately 1.3, 9.2 and 34.4 ms, including seven graph stages and the
certificate copy. These measurements cover two patches, not high patch-count landscapes. The
focused final numerical/lens/reference suites passed 88 GPU tests; node/kernel-capacity audits
passed 35 tests. Final repository-wide gates are recorded separately.</p>
<h2 id="gpusegregationchange"><code>GPUSegregationChange</code></h2>
<p>Use <code>GPUSegregationChange</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> to attribute
a change in <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpusegregation">segregation indices</a>
to population composition and spatial redistribution. Add the producer with
<code>graph.add(new GPUSegregationChange(props))</code>.</p>
<p>Supply four packed, row-major float32 count tables, starting with baseline and ending with
final. Put the composition-only counterfactual second and the spatial-only counterfactual third.
Each table has the same unit rows and group columns. Use <code>supportId</code> and
<code>counterfactualMethod</code> to identify the alignment and how the counterfactuals were constructed. Each scale uses either <code>null</code> for the aspatial
form or a square CSR weights table on that same support. The default is <code>[null]</code>.
Use <code>spatialForm: 'environment'</code> (default) or <code>'smoothed-population'</code> as in <code>GPUSegregation</code>.</p>
<p><code>scope: 'global'</code> (default) compares every column in <code>getGPUSegregationLayout</code> at each scale.
Choose <code>localEnvironment</code>, <code>localEntropy</code>, <code>localDissimilarity</code> or <code>localTheil</code> for the
corresponding local table, in scale-major order. Rows within a local scale follow unit order
with group as the inner dimension for <code>localEnvironment</code> and <code>localDissimilarity</code>.
Compute the number of floats per scenario or draw with
<code>getGPUSegregationChangeValueCount(scope, unitCount, groupCount, scaleCount)</code>.</p>
<table>
<thead>
<tr>
<th>Caller-owned output</th>
<th>Format and layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>indices</code></td>
<td>Float32 values in four consecutive scenario blocks, with scales in order within each block.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Uint32 flags in the same layout, 1 for a defined value.</td>
</tr>
<tr>
<td><code>decomposition</code></td>
<td>One float32x4 row per selected value with observed change, composition, spatial and conservation residual in order.</td>
</tr>
<tr>
<td><code>randomization.distribution</code></td>
<td>Float32 final-minus-baseline differences in replicate-major order.</td>
</tr>
<tr>
<td><code>randomization.pValue</code></td>
<td>One float32 two-sided Monte Carlo plus-one p-value per value.</td>
</tr>
<tr>
<td><code>randomization.validCount</code> and <code>randomization.extremeCount</code></td>
<td>Uint32 counts of finite and at-least-as-extreme draws per value.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One uint32 word, set when every decomposition component and requested p-value is finite.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>Optional uint32 word, set when Monte Carlo inference is requested.</td>
</tr>
</tbody>
</table>
<p>The observed change is final minus baseline. The composition contribution averages the
baseline-to-composition-only and spatial-only-to-final differences. The spatial contribution
averages the baseline-to-spatial-only and composition-only-to-final differences. The residual
subtracts both contributions from the observed change.</p>
<p>A negative or nonfinite count invalidates its scenario. Undefined statistics are NaN. An
undefined counterfactual value withholds the corresponding Shapley contributions and residual.
The endpoint difference and its permutation p-value can still be defined. A nonzero CSR <code>overflow</code> or <code>candidateOverflow</code>
flag withholds weight-dependent results at that scale. Supply those two loss flags when present
and check any other CSR status before calling. Counts, weighted counts and intermediate totals
must remain finite in float32. Local composition rows with all-zero shares or with a share
outside <code>[0, 1]</code> are withheld.</p>
<p>Numeric defaults are <code>selfWeight: 1</code> and <code>atkinsonInequalityAversion: 0.5</code>. The live float32
<code>parameters</code> view holds <code>[selfWeight, atkinsonInequalityAversion]</code>. A negative or nonfinite
self weight withholds weighted values that depend on the local environment. Aspatial values and
environment-form global diversity stay available. Nonfinite aversion or a value outside the
open interval <code>(0, 1)</code> withholds Atkinson columns. The GPU rechecks both settings on submission.</p>
<p>Enable inference with <code>randomization</code> and the matching <code>output.randomization</code> views. Use
<code>paired-support-label-exchange</code> when the two period labels are jointly exchangeable under
independent within-unit swaps. Each draw swaps complete group-count vectors between periods
at matched units. Supply a uint32 seed or a live <code>swaps</code> view with one binary uint32 word per
unit per draw, in replicate-major order. A nonbinary word invalidates its draw. For Monte Carlo
inference, supplied masks must replay independent uniform draws with replacement under the
paired null. With a complete enumeration of equally probable assignments, use
<code>extremeCount / assignmentCount</code> after confirming a defined observed change and
<code>validCount == assignmentCount</code>.</p>
<p>Use <code>pooled-row-permutation</code> when the two periods' unit vectors are exchangeable across both
period and location. Each draw shuffles the pooled vectors without replacement across all
labelled period and unit slots, giving each period the original number of units. Supply a
numeric uint32 seed or a live one-word uint32 seed view for either seeded model.</p>
<p>The Monte Carlo p-value is <code>(1 + extremeCount) / (1 + replicates)</code>. A draw is extreme if its
computed float32 magnitude is at least the computed magnitude of the observed change.
Rounding can distinguish mathematically equal changes. An undefined observed change or any
undefined draw withholds that p-value. Local p-values are per selected value. Apply a
multiple-testing adjustment when the analysis calls for one.</p>
<p>Use 2–16 groups, up to 65,536 units, 16 scales, and 128 draws. The combined workload must
fit the shared command budget, and each view and temporary must fit device storage limits.
The distribution grows as <code>replicates * valueCount</code>, which can be large for local scopes.
Outputs need disjoint logical byte ranges and outputs written together need disjoint aligned
bindings. The status words can share a buffer in adjacent uint32 slots.</p>
<h3 id="fixed-margin-person-allocation">Fixed-margin person allocation</h3>
<p>Set <code>randomization: {model: 'person-allocation', seed, replicates}</code> when people are
exchangeable over labelled slots within each period. The observed baseline and final tables
declare the margins separately. Each draw uses the Philox counter stream to independently
assign people without replacement within each period, preserving every unit's population and
every group's total. The seed is a uint32 number or a live one-word uint32 view.</p>
<p>This reference route supports up to 1,024 units and 1,024 people per period, including empty
units. The existing group, scale, replicate, command and storage limits also apply. Endpoints
require finite, nonnegative integer counts for allocation. Both signed zeros are accepted.
Nonzero subnormal counts are rejected from their stored bits. Fractional counts can still
produce defined observed point estimates under the ordinary scenario rules.</p>
<p>Supply <code>output.randomization.personAllocation</code> for this model. Its four packed uint32 views
are defined by <code>GPUSegregationChangePersonAllocationOutput</code>.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Length and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>seed</code></td>
<td>One word with the actual seed used for the submission, including the value read from a live view.</td>
</tr>
<tr>
<td><code>drawCount</code></td>
<td>One word with the requested number of replicate pairs, including unusable draws.</td>
</tr>
<tr>
<td><code>marginIssues</code></td>
<td>Two words in baseline, final order. Bit 0 flags a nonfinite, negative or fractional cell. Bit 1 flags a nonnegative integer cell or sum of accepted cells above the population cap. Zero means the margins are usable.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Two words per replicate in baseline, final order. One certifies allocation. Zero flags an unusable margin or exhaustion of the four random-word attempts for a person slot.</td>
</tr>
</tbody>
</table>
<p>The <code>seed</code>, <code>drawCount</code> and <code>marginIssues</code> outputs are written together and need disjoint
aligned bindings. All output views need disjoint logical byte ranges. Use one graph import
handle for each native buffer that has a writable view, including buffers with several wrappers.</p>
<p>An empty endpoint can allocate successfully while yielding undefined statistics. Unusable
differences are NaN. For each statistic, <code>drawCount - validCount</code> gives the number of unusable
replicate pairs. A finite observed difference and finite values in every requested draw are
required for <code>(1 + extremeCount) / (1 + drawCount)</code>. The absolute tail includes ties in computed
float32 magnitudes. If all labelled assignments are enumerated separately and the observed and
enumerated differences are finite, the exact tail is the fraction of equally probable
assignment pairs at least as extreme. Distinct assignments can yield the same count table.</p>
<p>{/* lens:GPUSegregationChange */}</p>
<h3 id="binary64-cell-currents">Binary64 cell currents</h3>
<p>Use <code>computeResistanceCellCurrentsOnCPU</code> with typed edge endpoints, conductances
and source and sink vertex rows. Grounded Jacobi-preconditioned conjugate gradients
compute the voltages in binary64. A cell's current is the larger of its summed
inflow and outflow. The result includes a binary64 effective resistance, maximum
residual, cell currents, one validity word per vertex and solve status. Unreachable
or uncertified cells have zero validity and NaN current. The wildlife showcase uses
the current and validity to display corridors over its raster graph.</p>
<p>{/* parameters: GPUSegregationChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusegregationchange-parameters"><code>GPUSegregationChange</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSegregationChange</code>.</p>
<ul>
<li>Packer: <code>getGPUSegregationParameterValues(settings?, id?)</code>, writes <code>GPU_SEGREGATION_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSegregationParameterValues</code>:</p>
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
<td><code>selfWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative weight of a unit in its own environment, defaulting to 1 with zero excluding it.</td>
</tr>
<tr>
<td><code>atkinsonInequalityAversion</code> (optional)</td>
<td><code>number</code></td>
<td>Atkinson inequality-aversion parameter in (0, 1), defaulting to 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};