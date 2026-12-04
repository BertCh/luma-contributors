var e={slug:`api/gpu-spatial-analysis/operators-accessibility`,title:`GPU Spatial Analysis: Accessibility & change of support`,html:`<h1 id="accessibility--change-of-support">Accessibility &#x26; change of support</h1>
<h3 id="gpuaccessibilityinverse"><code>GPUAccessibilityInverse</code></h3>
<p>Fits a fixed number of continuous facility locations to a planar accessibility surface sampled at
points. Create the views, pack settings with <code>getGPUAccessibilityInverseParameterValues</code>, and add
the contributor with <code>graph.add(new GPUAccessibilityInverse(props))</code>. Each submission reads the
observations, initial coordinates and parameter words and starts a new fit. Changing a view layout,
the presence of the mask, the spatial context or the iteration budget requires rebuilding the graph.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format and size</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code>, <code>observedAccessibility</code></td>
<td>One packed <code>float32x2</code> sample coordinate and one <code>float32</code> distance per observation.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional observation-aligned <code>uint32</code> view. Nonzero keeps the row.</td>
</tr>
<tr>
<td><code>initialFacilities</code>, <code>output.facilities</code>, <code>output.gradients</code></td>
<td>Packed <code>float32x2</code>, one row per facility in initial order.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Four packed <code>float32</code> words for temperature, distance smoothing, Adam learning rate and RMSE tolerance.</td>
</tr>
<tr>
<td><code>output.residual</code></td>
<td>One <code>float32</code> RMSE at the final evaluated iterate.</td>
</tr>
<tr>
<td><code>output.lossHistory</code></td>
<td><code>maximumIterations + 1</code> packed <code>float32</code> losses. Slot zero holds the initial half mean squared error. Slot <code>i</code> measures the result after <code>i</code> updates. Unwritten slots are NaN.</td>
</tr>
<tr>
<td><code>output.validity</code>, <code>output.status</code></td>
<td>A separate packed one-row <code>uint32</code> view for each flag and count. Output views must be disjoint from inputs and from each other.</td>
</tr>
</tbody>
</table>
<p>Use 1–16 facilities, 1–16,384 observations and 0–512 Adam updates. The default budget is 128.
The command graph has <code>6 * maximumIterations + 15</code> nodes. Its largest scratch binding at these
limits is 2,424,832 bytes. With a budget of zero the operator evaluates only the initial model.
The fit stops and sets <code>converged</code> when the absolute RMSE is at most <code>lossTolerance</code>. The initial
iterate and the last budget iterate both get this test. <code>iterationCount</code> counts completed updates.
If the budget expires before convergence, <code>iterationLimitReached</code> is one and the final usable
iterate is available. A usable fit sets <code>approximation</code> and <code>validity</code> to one.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>For each facility the smoothed Euclidean distance is <code>r = sqrt(dx² + dy² + smoothing²)</code>.
With <code>m</code> the closest smoothed distance, the prediction is
<code>m - temperature * log(mean(exp((m - r) / temperature)))</code>. The manual adjoint multiplies
distance derivatives by normalized exponential weights. Each retained observation contributes
equally to half mean squared error. The <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels">fitting kernels</a>
provide bias-corrected Adam. Updates apply to offsets from the starting coordinates. The loss,
gradient and rank describe this local iterate. Adding the offset back to each starting position
rounds the published coordinate to float32.</p>
<p><code>unresolvedCount</code> is the coordinate count minus the numerical rank of the final prediction
Jacobian <code>J</code>. The rank counts eigenvalues of <code>JᵀJ</code> above <code>1e-5</code> times the largest nonnegative
eigenvalue. A failed eigensolve marks all coordinates unresolved.</p>
<h4 id="known-limits">Known limits</h4>
<ul>
<li>The local optimization uses native planar Euclidean distances and caller-supplied starting sites
in one linear coordinate unit. Permuting the facility labels preserves the objective, and
collinear observations can admit reflected solutions. A low loss or full local rank cannot
establish uniqueness. Network accessibility requires a different forward model.</li>
<li>The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addstraightlinecatchmentsrecipe">straight-line catchments recipe</a> can supply
observations sampled at raster cell centers. <code>GPUDistanceField</code> snaps seeds to their containing
cells and measures between cell centers. Seeds in the same cell lose subcell position in the
forward output. Positive temperature and distance smoothing can introduce additional model bias.</li>
<li>Finite coordinate magnitudes and retained observed distances are at most <code>1e12</code>, and
observed distances must be nonnegative. The operator excludes bad unmasked rows and counts them
in <code>invalidCount</code> even when the parameter words are invalid. The three strictly positive settings
are bounded by <code>[1e-12, 1e12]</code> in float32. The tolerance also accepts zero.</li>
<li>No usable observations, invalid parameters, unusable model coordinates, or a nonzero residual
whose half mean squared error falls below the normal float32 floor <code>2^-126</code> give validity zero.
The final float outputs are then NaN. Earlier finite loss history stays available.</li>
</ul>
<p>{/* lens:GPUAccessibilityInverse */}</p>
<p>{/* parameters: GPUAccessibilityInverse generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuaccessibilityinverse-parameters"><code>GPUAccessibilityInverse</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUAccessibilityInverse</code>.</p>
<ul>
<li>Packer: <code>getGPUAccessibilityInverseParameterValues(settings?)</code>, writes <code>GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAccessibilityInverseParameterValues</code>:</p>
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
<td><code>temperature</code> (optional)</td>
<td><code>number</code></td>
<td>Soft-min temperature in the coordinate unit. Defaults to 1.</td>
</tr>
<tr>
<td><code>distanceSmoothing</code> (optional)</td>
<td><code>number</code></td>
<td>Positive Euclidean smoothing radius in the coordinate unit. Defaults to 0.001.</td>
</tr>
<tr>
<td><code>learningRate</code> (optional)</td>
<td><code>number</code></td>
<td>Adam coordinate update scale in the coordinate unit. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>lossTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute RMSE threshold in the coordinate unit. Defaults to 0.001.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpucatchmentaccessibility"><code>GPUCatchmentAccessibility</code></h3>
<p>Scores each demand location by the supply-to-demand ratios of the facilities whose catchments reach it, with two-step floating catchment areas.</p>
<p><a href="/luma-contributors/fn/catchment-accessibility">View Catchment accessibility (2SFCA) (result)</a></p>
<p>Floating catchment accessibility on any <code>GPUSpatialWeights</code> (the <code>access</code> package <code>two_step_fca</code>).
<code>method: '2sfca'</code> or <code>'3sfca'</code>, with <code>supply</code>, <code>demand</code>, <code>facilityWeights</code> (row <code>j</code> lists the demand
points <code>i</code> with weight <code>f(cost)</code>), optional <code>demandWeights</code> (row <code>i</code> lists facilities; it defaults to
<code>facilityWeights</code>, which is only valid for symmetric self-join weights and is not checked) and the
caller-owned <code>output: {accessibility, ratios?, reachableFacilities?, demandValidity?}</code> (<code>GPUCatchmentAccessibilityOutput</code>).
A demand row whose <code>demand</code> is NaN or infinite is missing: it adds nothing to any facility's ratio, and
the optional <code>demandValidity</code> output (<code>uint32</code> per demand row) is 0 for it and 1 otherwise, as in
<code>GPUHuffTradeAreas</code>. Its own accessibility does not read its demand and stays valid.</p>
<p>Pass a weights producer's <code>outputWeights</code> port to retain its status and metadata. Supplied nonzero
<code>overflow</code> or <code>candidateOverflow</code>, or supplied zero <code>status.complete</code>, on either weights table
suppresses all accessibility scores to NaN. These are independent positive certificates: a zero
<code>complete</code> suppresses results even when both negative loss flags are zero. Optional explicit
<code>costsComplete</code> (one <code>uint32</code>, nonzero means complete) independently certifies the costs behind
both tables; zero suppresses all scores and ratios to NaN and all reachable counts to
<code>0xffffffff</code>. Keep inherited certificates on both orientations when also supplying this word. Facility-weights loss suppresses the ratios too; demand-weights loss suppresses ratios only
for 3SFCA, whose selection totals depend on those rows. Demand-weights loss sets every
<code>reachableFacilities</code> entry to <code>0xffffffff</code> (unknown), while facility-weights loss alone leaves
the complete forward count usable. <code>demandValidity</code> continues to report finite demand only. After the
producer rebuilds complete weights, clears negative loss flags and sets all supplied positive
certificates nonzero, the next submission restores the ordinary
scores/counts without recompilation. Both trade-area demos forward described search ports and
display unavailable summaries instead of totals computed from suppressed outputs.
Construction captures both weights descriptions, including getter-backed status views. Each
submission reads the current words from those views.</p>
<ul>
<li>2SFCA: <code>R_j = S_j / sum_i P_i w_ji</code>, <code>A_i = sum_j w_ij R_j</code>.</li>
<li>3SFCA (Wan, Zou and Sternberg 2012; PySAL <code>access</code> <code>three_stage_fca</code>) applies the selection weight
<code>G_ij = w_ij / T_i</code>, <code>T_i = sum_k w_ik</code> over demand row <code>i</code>, together with the decay <code>w</code>. The ratio step
reads the facility weights, <code>R_j = S_j / sum_i P_i w_ji^2 / T_i</code>, and the score step the demand weights,
<code>A_i = sum_j (w_ij^2 / T_i) R_j</code>. Both are <code>G_ij W_ij</code> only when the demand weights are the transpose of
the facility weights. Demand rows with <code>T_i = 0</code> are skipped. Matches <code>access</code> 1.1.10 on network costs
for binary, exponential and Gaussian decay.</li>
<li>Supply conservation holds for both methods, with any decay function (binary, Gaussian, a network-cost
kernel), when the demand-side weights are the transpose of the facility-side weights: <code>w_ij = w_ji</code> for
every pair, with the same set of pairs. Then <code>sum_i P_i A_i = sum_j S_j</code> over the facilities that capture
demand (<code>sum_i P_i w_ji > 0</code>, or <code>sum_i P_i G_ij > 0</code> for 3SFCA). For 2SFCA this is
<code>sum_i P_i A_i = sum_j R_j sum_i P_i w_ij</code>, and the inner sum is the denominator of <code>R_j</code>, so each
facility contributes exactly <code>S_j</code>. It breaks when the two steps use different weights (different
decays or radii, or a <code>demandWeights</code> that is not the transpose), and by the supply of facilities with no
demand in range, which is not allocated to anyone. Sums are f32, so the identity holds to rounding. The
default <code>demandWeights = facilityWeights</code> satisfies the condition for symmetric self-join weights.
3SFCA differs in what <code>A_i</code> means, a selection-weighted average of the <code>R_j</code>, not in conservation.</li>
</ul>
<p>When an intermediate product, sum, or selection total goes beyond the normal float32 exponent
range, the kernels carry mantissas and integer exponents through the relevant sum and division.
The score pass also retains the exponent of a facility ratio outside the normal float32 range.
Optional <code>ratios</code> publishes the float32 values. A finite ratio that overflows is published as
signed infinity, and its facility can still contribute a finite amount to accessibility.</p>
<p><code>demandValidity</code> describes finite demand. A row with missing demand is excluded from facility
ratio denominators and can still have a finite accessibility score from other demand rows. Use the inherited completeness evidence
to decide whether that score is available.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUCatchmentAccessibility, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCatchmentAccessibilityProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addCatchmentExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCatchmentAccessibilityProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">    'facilityWeights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'demandWeights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'costsComplete'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'method'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  facilityWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCatchmentAccessibilityProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facilityWeights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  demandWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCatchmentAccessibilityProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facilityWeights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  costsComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Public producer handles keep status.complete optional in their static type.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">facilityWeights.status?.complete) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'addCatchmentExample facilityWeights.status.complete must be supplied'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">demandWeights.status?.complete) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'addCatchmentExample demandWeights.status.complete must be supplied'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Check handle presence only; a zero GPU word must reach the consumer for suppression.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // supply/ratios: F rows; demand/accessibility/demandValidity/reachableFacilities: D rows.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // facilityWeights: F rows into D; demandWeights: D rows into F; each complete is one word.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCatchmentAccessibility</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'2sfca'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, facilityWeights, demandWeights, costsComplete</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Pass producer <code>outputWeights</code> handles without rebuilding their CSR/status maps. This example
accepts their public weights type, then checks that both inherited certificate handles exist
to make the dependency explicit; the library keeps them optional. The original handles are passed
through unchanged, including zero certificate contents. Retain caller-owned output buffers for readback and read exactly F facility or D demand
rows, rather than spare allocation capacity. With one facility, two unit demands and only the
first edge retained, complete=0 suppresses both scores instead of publishing the misleading
partial <code>[1, 0]</code>. Completing both orientations and restoring their certificates yields <code>[0.5, 0.5]</code>
for unit supply. Clearing a loss word without restoring missing edges is not recovery.</p>
<p>A non-finite demand, or a non-finite ratio from a non-finite supply, is a missing value and adds nothing.
The operator reads weights, not positions, so it has no <code>spatialContext</code>; distance units and the coordinate
space (planar, or great-circle meters) are those of the weights' producer.
When both <code>facilityWeights</code> and <code>demandWeights</code> carry <code>spatialContext</code>, the contexts must be
compatible; otherwise construction throws.</p>
<p>This is the one 2SFCA/3SFCA kernel. Over a network cost matrix, turn the matrix into weights with
<code>GPUNetworkCostWeights</code>, or use the <code>catchment</code> option of
<a href="/luma-contributors/docs/api/gpu-network"><code>GPUNetworkAccessibility</code></a>, which composes the two.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUCatchmentAccessibility */}</p>
<p><a href="/luma-contributors/fn/catchment-accessibility">View Catchment accessibility (2SFCA) (datum)</a></p>
<p><a href="/luma-contributors/fn/catchment-accessibility">View Catchment accessibility (2SFCA) (formula)</a></p>
<p><a href="/luma-contributors/fn/catchment-accessibility">View Catchment accessibility (2SFCA) (kernel)</a></p>
<p><a href="/luma-contributors/fn/catchment-accessibility">View Catchment accessibility (2SFCA) (graph)</a></p>
<h3 id="gpuhufftradeareas"><code>GPUHuffTradeAreas</code></h3>
<p>Estimates the probability that each demand location patronises each facility from facility attractiveness and distance-decay weights, and each facility's expected demand.</p>
<p><a href="/luma-contributors/fn/huff-trade-areas">View Huff trade areas (result)</a></p>
<p>Huff probabilities <code>p_ij = A_j^alpha w_ij / sum_k A_k^alpha w_ik</code> from <code>attractiveness</code> and
<code>demandWeights</code>, with <code>alpha</code> from a one-element <code>parameters</code> view. The trade area of demand <code>i</code> is its
modal facility (lowest ID on ties, <code>GPU_HUFF_NO_TRADE_AREA</code> when none). Props: <code>attractiveness</code> (<code>float32</code>,
one row per facility), <code>demandWeights</code> (row <code>i</code> lists the facilities of demand <code>i</code>), optional <code>parameters</code>
(<code>float32</code>, <code>GPU_HUFF_TRADE_AREAS_PARAMETER_LENGTH</code> = 1 word written by
<code>getGPUHuffTradeAreasParameterValues({exponent})</code>; without the view <code>alpha = 1</code>), and the caller-owned
<code>output</code> (<code>GPUHuffTradeAreasOutput</code>) with the required <code>tradeArea</code> (<code>uint32</code> per demand row). Optional
outputs are <code>probabilities</code> (one per <code>demandWeights</code> slot, aligned with <code>demandWeights.neighbors</code>),
<code>tradeAreaProbability</code> (per demand row) and <code>expectedDemand</code>, <code>expectedDemand_j = sum_i P_i p_ij</code>, which
needs <code>facilityWeights</code> (the transpose of <code>demandWeights</code>) and <code>demand</code>. A demand row whose <code>demand</code> is
NaN or infinite is missing: as in <code>GPUCatchmentAccessibility</code> it adds nothing to <code>expectedDemand</code>, and
the optional <code>demandValidity</code> output (<code>uint32</code> per demand row, needs <code>demand</code>) is 0 for it and 1 otherwise.
A reachable facility at row 0 is a valid trade area even when demand is NaN:
with that sole facility, <code>tradeArea = 0</code>, <code>tradeAreaProbability = 1</code>, <code>demandValidity = 0</code> and
its expected-demand contribution is zero. Facility row 0 is not a missing-value sentinel.
Like <code>GPUCatchmentAccessibility</code> it reads weights only and has no
<code>spatialContext</code>. When both <code>demandWeights</code> and <code>facilityWeights</code> carry <code>spatialContext</code>, the contexts
must be compatible; otherwise construction throws.</p>
<p>Each submission writes zero to probability slots past the terminal CSR offset, including when a
reused weights table shrinks or becomes empty. Zero attractiveness or zero weight contributes no
probability. Attractiveness and weights must be finite to count: a negative, NaN or infinite
attractiveness or weight excludes that slot in the same way (probability 0, never the trade area,
no captured demand), and the remaining facilities share the row. Normalization uses row-centred log scores before exponentiation; changing the common
scale of positive attractiveness leaves probabilities, the winning facility and expected demand
unchanged within float32 rounding, even when the unnormalized powers overflow or underflow.
Relative scores use the original binary mantissas, retaining differences between adjacent float32
attractiveness values; exact weighted ties at the default exponent keep the lowest facility ID.
Expected-demand contributions combine the demand's binary exponent before rounding: a share that
rounds to zero may still make a representable contribution when demand is large. Signed finite
demand keeps its sign; non-finite demand remains missing.</p>
<p>Supplied nonzero <code>demandWeights.status.overflow</code> or <code>candidateOverflow</code>, or supplied zero
<code>demandWeights.status.complete</code>, suppresses every trade area
to <code>GPU_HUFF_NO_TRADE_AREA</code> and every probability (including padding and winning probabilities) to
NaN. Either forward or reverse weights loss suppresses every <code>expectedDemand</code> value to NaN;
reverse weights loss leaves forward probabilities usable. Each orientation's positive <code>complete</code>
word is checked independently of its negative flags. The optional <code>demandValidity</code> still reports
finite demand only. Clear negative input flags and restore every supplied positive certificate
after rebuilding complete weights to recover ordinary results on the next submission of the same graph.
Construction captures the weights descriptions and their getter-backed status views.</p>
<p>For network costs, pass explicit <code>costsComplete</code> and any matrix horizon to both
<code>GPUNetworkCostWeights</code> orientations, requesting each <code>output.status.complete</code>. Huff consumes
those inherited certificates; it has no direct <code>costsComplete</code> prop. A finite matrix horizon
must reach the requested weights cutoff even when the search converged. The converter refuses
completeness evidence without its publication destination, preventing silent loss of that evidence.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNetworkCostWeights, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkCostWeightsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUHuffTradeAreas, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUHuffTradeAreasProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CertifiedMatrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNetworkCostWeightsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'costs'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'rowCount'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'columns'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'parameters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'costLimit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNetworkCostWeightsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costsComplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CertifiedOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostWeightsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNetworkCostWeightsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addHuffExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CertifiedMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  facilityOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CertifiedOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">demandOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CertifiedOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUHuffTradeAreasProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'facilityWeights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'demandWeights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Matrix: F facility rows x D demand columns, in caller-declared network cost units.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // matrix.parameters: four float32 decay words; costsComplete/costLimit: one word each.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // facilityOutput.offsets: F+1; demandOutput.offsets: D+1; neighbors/weights: slot capacities.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> facilityWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">matrix, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'huff-facility-weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, orientation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: facilityOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> demandWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkCostWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">matrix, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'huff-demand-weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, orientation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'columns'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: demandOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(facilityWeights);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(demandWeights);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUHuffTradeAreas</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, facilityWeights: facilityWeights.outputWeights,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    demandWeights: demandWeights.outputWeights</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // attractiveness/expectedDemand: F; demand/tradeArea/winning probability/demandValidity: D.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // probabilities: demand slot capacity; retain all input/output buffer owners for reads/writes.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {facilityWeights, demandWeights};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>With complete unit weights, one facility and two unit demands, winning probabilities are <code>[1, 1]</code>
and expected demand is <code>[2]</code>. Writing matrix <code>costsComplete = 0</code> suppresses trade areas and
probabilities and makes expected demand NaN through both converters. Finishing costs, restoring
that word and clearing capacity loss restores <code>[1, 1]</code> and <code>[2]</code>. If just the facility orientation
is incomplete, forward probabilities stay usable but expected demand is NaN. Do not replace an
inherited zero certificate with an unrelated positive word.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUHuffTradeAreas */}</p>
<p><a href="/luma-contributors/fn/huff-trade-areas">View Huff trade areas (datum)</a></p>
<p><a href="/luma-contributors/fn/huff-trade-areas">View Huff trade areas (formula)</a></p>
<p><a href="/luma-contributors/fn/huff-trade-areas">View Huff trade areas (kernel)</a></p>
<p><a href="/luma-contributors/fn/huff-trade-areas">View Huff trade areas (graph)</a></p>
<p>{/* parameters: GPUHuffTradeAreas generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuhufftradeareas-parameters"><code>GPUHuffTradeAreas</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUHuffTradeAreas</code>.</p>
<ul>
<li>Packer: <code>getGPUHuffTradeAreasParameterValues(settings?)</code>, writes <code>GPU_HUFF_TRADE_AREAS_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUHuffTradeAreasParameterValues</code>:</p>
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
<td><code>exponent</code> (optional)</td>
<td><code>number</code></td>
<td>Attractiveness exponent <code>alpha</code>, positive and finite. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocationallocation-command-node-budget"><code>GPULocationAllocation</code> command-node budget</h3>
<p>The command-node ceiling for one <code>GPULocationAllocation</code> graph is 32,768
(<code>GPU_MAXIMUM_COMMAND_NODE_COUNT</code>), for both dense <code>costs</code> and sparse <code>sparseCosts</code>.
The estimate starts at four nodes for dense costs or 73 for sparse costs. Sparse costs add
one validation node when weights are supplied or the operation is not p-median. Either
route adds one node when <code>costsComplete</code> or <code>costLimit</code> is supplied, and one node for p-median
or a weighted swap phase. Each requested selection adds three nodes. An enabled swap phase
adds one setup node and <code>(6 + 2 × L) × maximumSwapIterations</code> nodes, where <code>L</code> starts with the
facility scan and includes each level obtained by dividing the previous length by 256 and
rounding up, through the first length of 256 or fewer. The sparse estimate reserves 64
nodes for the transpose sort. Set covering has no swap phase.</p>
<p>Construction rejects larger graphs even when all buffers fit the device. For example, a
dense p-median request with a 512 MiB binding limit, 8,000 candidate facilities, 7,800
selections, one demand row and 1,000 swap iterations needs
<code>4 + 1 + 3 × 7800 + 1 + (6 + 2 × 2) × 1000 = 33,406</code> nodes.
Lower <code>maximumSwapIterations</code> or, if the problem permits, <code>maximumFacilityCount</code>.</p>
<p>See the full location-allocation inputs, outputs and device limits in the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocationallocation">spatial statistics guide</a>.</p>
<p>For <code>GPUBoundedFacilityAllocation</code>, the one-word <code>contributor.status.complete</code> certifies
valid enumeration on complete supplied costs. Supply a one-row <code>uint32</code> view as
<code>output.ports.status.complete</code> to choose the destination.</p>
<h3 id="gpuarealinterpolation"><code>GPUArealInterpolation</code></h3>
<p>targetZoneCount times categories.categoryCount is at most 4,294,967,294, reserving the final scan
sentinel; device bindings impose lower limits.</p>
<p>Transfers source-zone values to target zones by rasterized overlap area, with extensive or intensive area-share weights.</p>
<p><a href="/luma-contributors/fn/areal-interpolation">View Areal interpolation (result)</a></p>
<p>Maximum: at most <code>getGPUArealInterpolationMaximumCellCount(device)</code> (<code>2^25 - 1</code> on a default device) grid cells; with <code>cellWeights</code>, <code>unweightedFastPath: false</code> or a longitude/latitude raster at most <code>GPU_AREAL_INTERPOLATION_MAXIMUM_WEIGHTED_PAIR_COUNT</code> (<code>2^24 - 1</code>) pair slots.</p>
<p>Area-weighted transfer between two zone systems (tobler <code>area_interpolate</code>, CARTO <code>ENRICH_POLYGONS</code>) on
a common fine raster. Rasterize both systems to the same grid with <code>GPUPolygonRasterization</code> (or any zone
raster) and pass the two zone views, so H3 or hexagon rasters work too.</p>
<ul>
<li>Props: <code>grid</code> (<code>GPURasterMetadata</code>; its <code>width * height</code> is the cell count), <code>sourceZones</code>, <code>targetZones</code>
(<code>uint32</code>, one row per grid cell; a value at or above the count means no zone), <code>sourceZoneCount</code>, <code>targetZoneCount</code>, optional <code>cellWeights</code> (a dasymetric raster; area becomes a
sum of weights, and non-finite or non-positive cells carry no area), <code>denominator</code> (per kind, see
below), <code>mode</code> (<code>'extensive'</code> by default or <code>'intensive'</code>, which selects <code>output.weights.weights</code>),
<code>categories</code> (<code>{sourceCategories, categoryCount}</code>) and the caller-owned <code>output</code>
(<code>GPUArealInterpolationOutput</code>): <code>weights</code> (a CSR with <code>targetZoneCount + 1</code> offsets; the neighbor
capacity is the maximum number of pairs), <code>status.overflow</code>, and the optional <code>status.requiredPairCount</code>,
<code>alternateWeights</code> (the other normalization, from the same run), <code>areas</code> (raw overlap area per slot),
the diagnostics below and <code>categoryShares</code> (<code>T x K</code>, required with <code>categories</code>).
If <code>weights.status.overflow</code> is supplied, it must reference the same buffer and byte offset as
<code>output.status.overflow</code>, so downstream consumers such as <code>GPUSpatialLag</code> suppress incomplete
weights. Independent nested overflow storage is rejected at construction. Optional nested
<code>weights.status.count</code> reports the readable entry count, <code>requiredCount</code> reports the unclamped pair
count, and <code>candidateOverflow</code> is set to zero on every submission because this route has no
candidate truncation. Unsupported nested diagnostics (<code>uncertainCount</code>, <code>invalidCount</code>,
<code>unresolvedCount</code>, <code>complete</code>, <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>, <code>approximation</code>) are rejected at construction
with their full paths. <code>weights.distances</code> is not produced by this operation.
The change-of-support recipe uses a supplied <code>output.extensiveWeights.status.overflow</code> as
its canonical word when <code>output.status.overflow</code> is absent. If both overrides are supplied,
they must reference the same buffer and byte offset. The supplied destination is written and
returned, so downstream lag suppression and caller readback observe the same capacity flag.
A nested <code>count</code> destination must use a different physical buffer from CSR <code>offsets</code>: its copy
dispatch reads offsets and writes count. If nested <code>requiredCount</code> and outer <code>requiredPairCount</code>
are distinct destinations, they must also use different physical buffers. Identical required-count
aliases may share one word. Disjoint byte slices of the same physical buffer do not satisfy these
read/write restrictions.</li>
<li>The cell weight <code>m</code> (1, or <code>cellWeights</code>) summed per source <code>s</code> and target <code>t</code> gives <code>a_st</code>. Extensive:
<code>w_ts = a_st / A_s</code>. Intensive: <code>w_ts = a_st / B_t</code>. <code>A_s</code> and <code>B_t</code> are the zone or overlap areas.
Rows are targets and neighbors are sources, so the CSR invariants hold; it is a cross weights matrix.</li>
<li>Denominators (default change). <code>denominator</code> is one value for both kinds or
<code>{extensive?, intensive?}</code>, and the default is <code>{extensive: 'zone', intensive: 'overlap'}</code>. <code>'zone'</code>
divides by the whole zone (for extensive variables, tobler <code>area_interpolate</code> with
<code>allocate_total=False</code>): the part of a source that falls outside the target system is not
moved onto the targets, and is now reported (below). <code>'overlap'</code> divides by the part overlapping the
other system (tobler's own default, <code>allocate_total=True</code>; tobler's intensive denominator is always
the overlap). The extensive default therefore differs from tobler's: a source half outside the
target system with value 100 transfers 50 here and 100 in tobler, unless <code>'overlap'</code> is passed. The intensive default is <code>'overlap'</code> because a target only partly covered by sources
should be the mean of what covers it, not diluted toward zero; earlier versions used <code>'zone'</code> for both.
Pass <code>denominator: 'zone'</code> to restore the old intensive result.</li>
<li>Mass-conservation diagnostics. <code>output.sourceAreas</code> (<code>sourceZoneCount</code> rows) is the raster area of each source
(0 when it rasterized to no cell), <code>sourceTransferredFractions</code> is the overlap area over the extensive
denominator (<code>1 - f</code> of the extensive mass is lost; with <code>'zone'</code>, the share of the source that lies
in the target system; NaN without raster area), and <code>status.invalidCount</code> (one <code>uint32</code>) counts sources with no
raster area, whose mass is lost. They are exact for the rasterized zones, not for the polygons.</li>
<li>Sources smaller than a cell. <code>sourceAnchorCells</code> (<code>sourceZoneCount</code> cell indices; out of range means none)
gives a zone without cells a fallback cell, for example the cell containing its label point. The claim
is made in a transient copy of <code>sourceZones</code>, in ascending source order, and succeeds only if the cell
belongs to no source or to one that keeps another cell. Remaining empty sources stay in <code>status.invalidCount</code>.</li>
<li>Coordinates. Planar by default (areas are cell counts or <code>cellWeights</code> sums, which is an equal-share
only on an equal-area raster). With <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> and <code>parameters</code> (the per-frame <code>getGPUPolygonRasterizationParameterValues(grid)</code>
view, the same view as <code>GPUPolygonRasterization.parameters</code>), each cell weighs its spherical area
<code>R^2 dLon (sin(top) - sin(bottom))</code>, times <code>cellWeights</code>. <code>R</code> comes from <code>getGPUAuthalicSphereRadius</code>:
the WGS84 authalic radius or <code>context.sphereRadius</code>, in the context's length unit. Pair <code>areas</code> and
<code>sourceAreas</code> use that unit squared: square meters by default, square kilometers with
<code>units: 'kilometers'</code> (previously still square meters).
<strong>Breaking:</strong> longitude/latitude now requires <code>metric: 'great-circle'</code>; <code>'none'</code> throws.
Declares <code>measure: 'area'</code>: an azimuthal-equidistant local frame throws; project into a Lambert equal-area frame.
North-up grids (a negative packed cell height) are handled: the area of a stored row follows the mirrored row.
Other spaces throw. Checked against a numeric integral of <code>R^2 cos(lat)</code> (<code>spherical_cell_area.py</code>).</li>
<li>Categorical share <code>(t, k)</code> is the overlap area with sources of class <code>k</code> divided by the area of <code>t</code>
covered by any source, so it sums to 1 where covered.</li>
<li>On overflow the offsets clamp to capacity, <code>status.overflow</code> is 1 and <code>status.requiredPairCount</code> gives the size
needed.</li>
<li>Readable entries end at the last CSR offset, <code>offsets[targetZoneCount]</code> (also the optional nested
<code>weights.status.count</code>). Read <code>neighbors</code>, <code>weights</code>, <code>areas</code> and <code>alternateWeights</code> only through that
prefix. Compact pair readbacks end at their published <code>count</code>. Later bytes are unspecified across
routes and submissions.</li>
<li><code>unweightedFastPath</code> (default on, used when there are no <code>cellWeights</code>) takes pair areas from run lengths
and zone areas from counts instead of per-cell accumulation. Results in the readable prefix are
bitwise identical when each pair and zone count is at most 2^24, the exact float32 integer range.
Larger counts can round differently: with 33,554,435 unit cells in one pair, run-length conversion
gives 33,554,436 whereas a 256-lane float32 segmented reduction can give 33,554,432. The fast path was 1.4x
faster on the explorer's graph, about 35 percent on 384 by 384 zone denominators and about equal for the
overlap denominator, where the two radix sorts dominate.</li>
<li>Cell centers decide membership, so every area is a cell count and accuracy is about one cell along every
boundary; slivers smaller than a cell can be missed. It is never an exact polygon intersection. f32 sums
are exact up to 2^24 cells per zone. Results are deterministic.</li>
</ul>
<p>Transfer the values with <code>GPUSpatialLag</code> over the area shares (its source count is the <code>values</code> row
count, <code>sourceZoneCount</code>; <code>columnCount</code> transfers several variables at once). The tobler <code>area_interpolate</code> extensive and intensive results match to 1e-5 on
grid-aligned zones when <code>allocate_total</code> is set to match the denominator (<code>False</code> for <code>'zone'</code>, <code>True</code> for <code>'overlap'</code>).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUArealInterpolation, GPUSpatialLag} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceZoneCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> targetZoneCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceZones</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> targetZones</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// targetZoneCount + 1 entries</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighbors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// pair capacity</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// pair capacity</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> alternateWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// pair capacity</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one shared status word</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> population</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// sourceZoneCount rows</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populationOnTargets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// targetZoneCount rows</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUArealInterpolation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, sourceZones, targetZones, sourceZoneCount, targetZoneCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {weights: {offsets, neighbors, weights, status: {overflow}}, alternateWeights, status: {overflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLag</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: {offsets, neighbors, weights, status: {overflow}}, values: population, output: populationOnTargets</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUArealInterpolation */}</p>
<p><a href="/luma-contributors/fn/areal-interpolation">View Areal interpolation (datum)</a></p>
<p><a href="/luma-contributors/fn/areal-interpolation">View Areal interpolation (formula)</a></p>
<p><a href="/luma-contributors/fn/areal-interpolation">View Areal interpolation (kernel)</a></p>
<p><a href="/luma-contributors/fn/areal-interpolation">View Areal interpolation (graph)</a></p>
<h3 id="gpupycnophylacticinterpolation"><code>GPUPycnophylacticInterpolation</code></h3>
<p>Smooths zone totals into a non-negative raster surface whose cells sum back to each zone total.</p>
<p><a href="/luma-contributors/fn/pycnophylactic">View Pycnophylactic interpolation (result)</a></p>
<p>Tobler pycnophylactic interpolation on a raster. Props: <code>grid</code> (<code>GPURasterMetadata</code>), <code>zones</code> (<code>uint32</code>; a value at or
above <code>zoneCount</code> is outside), <code>zoneCount</code>, <code>totals</code> (per zone), <code>maximumIterations</code> (0 to 512,
compile-time), <code>kernel</code> (<code>'rook'</code>, the default 4-neighbor mean, or <code>'box'</code>, a 3x3 mean including the cell)
and the caller-owned <code>output</code> (<code>GPUPycnophylacticInterpolationOutput</code>) whose <code>mass</code> is the mass per cell. Each cell starts at <code>total / area(zone)</code>. Each iteration takes the focal mean over in-area
neighbors, restores the zone total additively, clamps negatives to 0 and rescales multiplicatively to the
total; zero-sum zones fill uniformly. Totals hold to f32 accuracy and values are non-negative after every
iteration. Zone sums are fixed-order segmented sums over cells sorted once by zone. There is no ancillary
initial surface and no barrier. <code>'rook'</code> on a checkerboard has a -1 eigenmode (Tobler's original); <code>'box'</code>
is smoother. Reference: Tobler (1979), JASA 74(367).</p>
<p>Construction captures the grid and affine, iteration budget, and output and status view bindings.
The contents of the bound input views are read on every submission. The writable status fields
are <code>converged</code>, <code>iterationCount</code>, and <code>invalidCount</code>.</p>
<ul>
<li>Deviation from Tobler (1979). The restoring step is additive, then clamped, then multiplicative.
Tobler alternates smoothing with a volume-restoring adjustment; the multiplicative step is kept
because it is the only variant here that keeps exact totals and non-negativity together, but where
the additive step clamped it can leave flat plateaus, and an additive-only variant would go negative
next to much larger zones.</li>
<li>Convergence. <code>maximumIterations</code> is the cap. A one-row <code>tolerance</code> (per frame) compares, after each
iteration, the largest <code>|new - old| / (total / area(zone))</code> over all cells with it. Once at or below
the tolerance the surface is final: the per-cell kernels of every remaining compiled iteration are
skipped through a GPU-written indirect dispatch, and the surface is not copied forward (one settle pass
copies the scratch raster only when the last iteration that ran wrote it, including when an odd
number of budgeted iterations remain unused). The published surface preserves each represented
zone's total. Deterministic.
<code>output.status.converged</code> and <code>output.status.iterationCount</code> (one <code>uint32</code> each; they need <code>tolerance</code>) report
whether it converged and how many iterations ran; with 0 iterations both are 0. A NaN or negative tolerance never converges.
The comparison is inclusive and relative to the zone mean. For a three-cell rook grid with
zones <code>[0,0,1]</code> and totals <code>[4,8,3]</code>, step two gives masses <code>[13/8,19/8,8]</code>:
absolute change <code>9/8</code> divided by mean 2 equals tolerance <code>9/16</code>, so a two-step budget
publishes <code>[converged, iterationCount, invalidCount] = [1,2,1]</code>.</li>
<li>Zones without cells. A zone smaller than a cell has no raster cell and its total used to vanish
silently. <code>zoneAnchorCells</code> (<code>zoneCount</code> cell indices) lets such a zone claim a fallback cell (see
<code>GPUArealInterpolation.sourceAnchorCells</code>; ascending zone order, the cell's owner must keep one cell),
and <code>output.status.invalidCount</code> counts zones that still have no cell or no area.</li>
<li>Coordinates. With a <code>longitude-latitude</code> <code>spatialContext</code> plus <code>parameters</code> (as above; north-up grids are handled) the smoothed
quantity is density per context length unit squared (per square meter by default, per square kilometer
with <code>units: 'kilometers'</code>, previously still per square meter). Cell areas use
<code>getGPUAuthalicSphereRadius</code> in the context's length unit, and totals are enforced on density times the spherical
cell area, so <code>output.mass</code> is mass per cell (density times area) and the optional <code>output.density</code>
view is the surface itself. Without it every cell counts the same, which is only right on an equal-area raster.
<strong>Breaking:</strong> longitude/latitude now requires <code>metric: 'great-circle'</code>; <code>'none'</code> throws.
Declares <code>measure: 'area'</code>: an azimuthal-equidistant local frame throws; project into a Lambert equal-area frame.
The focal mean is still by cell index, so away from the equator it is anisotropic on the ground.</li>
<li>Limits. Counts are f32 sums, exact to 2^24 cells per zone; a larger zone loses count precision (the
mass still holds to f32 accuracy). Oracles: a float64 numpy reimplementation of the documented
algorithm including tolerance and anchors (<code>pycnophylactic.py</code>).</li>
</ul>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUPycnophylacticInterpolation */}</p>
<p><a href="/luma-contributors/fn/pycnophylactic">View Pycnophylactic interpolation (datum)</a></p>
<p><a href="/luma-contributors/fn/pycnophylactic">View Pycnophylactic interpolation (formula)</a></p>
<p><a href="/luma-contributors/fn/pycnophylactic">View Pycnophylactic interpolation (kernel)</a></p>
<p><a href="/luma-contributors/fn/pycnophylactic">View Pycnophylactic interpolation (graph)</a></p>
<h3 id="gpusegregation"><code>GPUSegregation</code></h3>
<p>Computes aspatial and spatial segregation indices from a unit-by-group count table, with per-unit contributions.</p>
<p>Use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationchange"><code>GPUSegregationChange</code></a> to decompose
changes in these indices across four aligned scenarios and test them under row-level permutation nulls.</p>
<p><a href="/luma-contributors/fn/segregation-indices">View Segregation indices (result)</a></p>
<p>Segregation indices from a unit-by-group count table, aspatial or spatial (PySAL <code>segregation</code>).</p>
<ul>
<li>Props: <code>groupCount</code> <code>K</code> (2 to 16), <code>groupCounts</code> (<code>units * K</code> float32, row-major; the unit count is
<code>groupCounts.length / K</code>),
<code>scales</code> (default <code>[null]</code>; <code>null</code> is aspatial, otherwise one square <code>GPUSpatialWeights</code> per bandwidth,
which gives the multiscale profile), <code>selfWeight</code> (1), <code>atkinsonInequalityAversion</code> (<code>b</code>, 0.5, in
<code>(0, 1)</code>), <code>spatialForm</code> and <code>output</code>: <code>indices</code> (<code>scales * stride</code> floats, layout from <code>getGPUSegregationLayout(K)</code>: entropy,
multi-group dissimilarity, diversity, dissimilarity <code>[K]</code>, isolation <code>[K]</code>, Atkinson <code>[K]</code>, interaction
<code>[K * K]</code>) and optional per-unit views (<code>localEnvironment</code>, <code>localEntropy</code>, <code>localDissimilarity</code>,
<code>localTheil</code>, per scale; sum defined contributions with a NaN-skipping sum).</li>
<li><code>missingCountPolicy: 'zero'</code> (default) replaces each negative or non-finite group count with
zero independently. <code>missingCountPolicy: 'exclude-unit'</code> removes the entire unit when any
group count is negative or non-finite, from every numerator and group/population total at
every scale. An observed zero is a valid count under both policies.
Excluded source units contribute nothing to any local environment. Excluded target units
have empty environments and NaN local results, including in <code>smoothed-population</code> form;
the remaining smoothed group/population totals omit those targets as well.</li>
<li>Optional <code>output.invalidUnitCount</code> is one uint32 word, overwritten each submission. It counts
input units with at least one negative or non-finite count before applying either policy.
For aspatial rows <code>[[8, NaN], [2, 8]]</code>, exclusion gives dissimilarity 0 and invalidUnitCount 1.
Replacing NaN with observed 0 gives dissimilarity .8 and invalidUnitCount 0; replacing it with
observed 2 gives .6 and invalidUnitCount 0. The default per-entry policy gives .8 for NaN.</li>
<li>Construction captures group count, scale membership, CSR-port maps, numeric defaults and output
maps. Later caller-prop mutations do not alter the validated graph. Counts, CSR buffer contents
and an optional parameters view remain per-frame inputs.</li>
<li>A nonzero <code>scales[s].status.overflow</code> or <code>candidateOverflow</code> means the CSR lost neighbors.
Weight-dependent global and local outputs for scale <code>s</code> are then NaN; other scales remain usable.
Global diversity remains defined from the original group totals in the <code>environment</code> form.
It is also suppressed in <code>smoothed-population</code>, where those totals depend on the weights.
Restoring complete weights and clearing the flags restores that scale on the next submission.
Carry the producer's <code>overflow</code> and <code>candidateOverflow</code> views alongside its CSR. Verify
completeness and omit <code>complete</code>, <code>requiredCount</code>, <code>converged</code>, <code>iterationLimitReached</code> and
<code>unresolvedCount</code> before passing the scale. When search and analysis use separate graphs, import
the same physical overflow buffer into each consuming graph; displaying that flag separately
does not qualify otherwise finite indices.</li>
<li><code>spatialForm: 'environment'</code> (default) is the Reardon and O'Sullivan (2004) form: <code>pi_im = x~_im / t~_i</code>
with <code>x~_im = selfWeight x_im + sum_j w_ij x_jm</code> (<code>j</code> over the active slots: positive weight, another
unit; a self slot in the weights is not read, so a unit is never counted twice) replaces <code>p_im</code>, and the sums keep the unit populations
<code>t_i</code>. <code>'smoothed-population'</code> replaces the whole table by the smoothed table <code>x~</code> and runs the aspatial
formulas on it, which equals PySAL's spatially implicit indices (PySAL also rounds the smoothed counts).</li>
<li>With <code>P_m = X_m / T</code>, <code>E = sum P ln(1 / P)</code>, <code>E_i = sum pi ln(1 / pi)</code> and <code>I = sum P (1 - P)</code>: Theil
<code>H = sum_i t_i (E - E_i) / (E T)</code>; multi-group <code>D = sum_i sum_m t_i |pi_im - P_m| / (2 T I)</code>;
<code>D_g = sum_i t_i |pi_ig - P_g| / (2 T P_g (1 - P_g))</code>; isolation <code>xPx_g = sum_i (x_ig / X_g) pi_ig</code>;
interaction <code>xPy_gh = sum_i (x_ig / X_g) pi_ih</code>; Atkinson
<code>A_g = 1 - P / (1 - P) |sum_i (1 - pi_ig)^(1 - b) pi_ig^b t_i / (P T)|^(1 / (1 - b))</code>.
The Atkinson divisor is the actual positive group total <code>X_g = P T</code>, preserving scale invariance
for small normal float32 populations. Undefined indices
are NaN, never 0 (0 means perfectly even): H and the diversity with an empty total, H also with a single
present group (<code>E = 0</code>, while <code>E</code> itself is the defined 0), D with an empty total or <code>I = 0</code>, <code>D_g</code> and
<code>A_g</code> for a group with zero or all of the population, and isolation and interaction of a group with no
population. A unit with an empty environment (no population in it or its neighbors) has NaN local values
and contributes nothing to the sums, so use a NaN-skipping sum to add the local outputs up to the global
indices; unit contributions to <code>D_g</code> and H are also NaN when that global index is undefined. Behavior
change: these were 0.</li>
<li>With <code>selfWeight: 0</code>, a populated island can have an empty environment. Its population stays in
<code>T</code> and the group totals, but its undefined local entropy contribution is omitted from global H.
Thus H is the NaN-skipping sum of <code>localTheil</code>, including in this case. Earlier versions
incorrectly added the island's population share to H. Isolation plus exposures to the other
groups then sum to the share of that group's population with defined environments, which can
be less than 1.</li>
<li>Small-sample bias: the indices are not bias corrected. <code>D</code> and <code>H</code> are biased upward when units hold
few people, because sampling noise alone makes unit compositions differ from the global one even under
random allocation (Cortese, Falk and Cohen 1976; Winship 1977; Carrington and Troske 1997). Compare
units of similar size, or against a random-allocation null, before reading a small <code>D</code> or <code>H</code> as
segregation. Isolation and interaction are less affected but depend on the group share.</li>
<li>Float32 counts and totals are integer exact only up to 2^24 = 16,777,216 total population; above that
<code>T</code> and <code>X_m</code> round (about 6e-8 relative per addition).</li>
<li>Sums are f32, within 1e-5 to 2e-4 relative of float64 and of PySAL on the test fixtures. Memory is
<code>O(units * K^2)</code> per scale. The boundary-based <code>SpatialDissim</code> and permutation inference are not
provided: PySAL's evenness null redraws every person's unit from the unit sizes (a binomial or
multinomial draw per unit) and reruns the whole index pipeline per simulation, whereas the permutation
operators here shuffle values across rows of an existing weights structure, so it needs its own
count-table resampling kernel. <code>atkinsonInequalityAversion</code> and <code>selfWeight</code> supply construction
defaults; an optional <code>parameters</code> view packed by <code>getGPUSegregationParameterValues</code> overrides
them per frame.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createTransientView, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSegregation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSegregationLayout,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegregationOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeights</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addTwoGroupSegregation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  groupCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  scales</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)[]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSegregationOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unitCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> groupCounts.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> layout</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUSegregationLayout</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// stride 13 float32 indices per scale</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSegregationOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indices: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-indices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scales.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> layout.stride),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    invalidUnitCount: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-invalid-units'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    localEnvironment: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-environment'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scales.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> unitCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    localEntropy: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-local-entropy'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scales.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> unitCount),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    localDissimilarity: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-local-dissimilarity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scales.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> unitCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    localTheil: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segregation-local-theil'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scales.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> unitCount)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSegregation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    groupCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, groupCounts, scales, missingCountPolicy: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exclude-unit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> output;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Counts are people per unit and group. Each scale's global indices occupy 13 words, beginning
at <code>scale * layout.stride</code>. Local compositions are dimensionless fractions, local entropy is
in nats, and local dissimilarity and Theil values are dimensionless contributions. Local
two-group views use <code>(scale * unitCount + unit) * 2 + group</code>; scalar-per-unit views use
<code>scale * unitCount + unit</code>. The invalid-unit count is shared by all scales.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUSegregation */}</p>
<p><a href="/luma-contributors/fn/segregation-indices">View Segregation indices (datum)</a></p>
<p><a href="/luma-contributors/fn/segregation-indices">View Segregation indices (formula)</a></p>
<p><a href="/luma-contributors/fn/segregation-indices">View Segregation indices (kernel)</a></p>
<p><a href="/luma-contributors/fn/segregation-indices">View Segregation indices (graph)</a></p>
<p>{/* parameters: GPUSegregation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpusegregation-parameters"><code>GPUSegregation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSegregation</code>.</p>
<ul>
<li>Packer: <code>getGPUSegregationParameterValues(settings?, id?)</code>, writes <code>GPU_SEGREGATION_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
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