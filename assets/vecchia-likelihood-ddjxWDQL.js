var e={slug:`api/gpu-spatial-analysis/vecchia-likelihood`,title:`Vecchia likelihood (STM-07)`,html:`<h1 id="vecchia-likelihood-stm-07">Vecchia likelihood (STM-07)</h1>
<p>Nearest-neighbour Gaussian process likelihood, fitting and prediction. The likelihood of ordered points factors into one conditional per point, <code>log L = -1/2 Σ [log 2π + log d_i + r_i² / d_i]</code>, and each conditional is a small kriging solve on earlier points, which is what <code>GPULocalKriging</code> already does.</p>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUVecchiaLogLikelihood,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUVecchiaFisherScoring,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUVecchiaSpaceTimeLogLikelihood,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  buildVecchiaConditioningSets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getVecchiaMaxMinOrdering,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  buildVecchiaPredictionNeighborhoods,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  fitVecchiaCovarianceFisherScoring,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximizeVecchiaLogLikelihood,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUVecchiaLogLikelihoodParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUVecchiaSpaceTimeLogLikelihoodParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getVecchiaLogLikelihoodResult,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getVecchiaFisherEvaluation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getVecchiaNuggetFloor</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<h2 id="conditioning-sets-cpu-setup">Conditioning sets (CPU setup)</h2>
<p><code>buildVecchiaConditioningSets({positions, neighborCount, order, validity, times, timeScale})</code> returns CSR <code>{offsets, neighbors, counts, formats}</code> over the input row order: for each row, the <code>neighborCount</code> (at most 32) rows earlier in the Vecchia order that are nearest. <code>order</code> is any permutation; <code>getVecchiaMaxMinOrdering(positions)</code> gives the exact max-min order (Guinness 2018). Pass <code>times</code> and <code>timeScale</code> (spatial units per unit of time) to use the space-time metric <code>sqrt(h² + (timeScale·u)²)</code>. Build once per ordering; the sets do not depend on the covariance. <code>buildVecchiaPredictionNeighborhoods({positions, queries, neighborCount})</code> is the same search from arbitrary finite query points over the data, including points outside its extent. Empty, singleton, coincident and all-masked data are supported. Both builders use only finite XY rows with a nonzero setup mask (and finite times when supplied), preserving original source-row IDs. Setup masks retain their nonzero convention: negative integer values such as <code>Int8Array.of(-1)</code> include a row; zero or NaN excludes it. This differs from the packed observation's float validity lane, which includes only strictly positive values. Inputs require complete XY pairs and mask/time columns covering all selected rows. An explicit <code>rowCount</code> selects a prefix, so longer full-source mask/time columns remain valid. <code>order</code> must be an exact in-range permutation of the selected rows without duplicates; supplying <code>times</code> requires an explicit finite <code>timeScale</code>.</p>
<p><code>counts</code> contains <code>{rowCount, neighborCount, entryCount}</code>: the result row domain, the requested maximum width even when no span fills it, and the readable number of CSR entries. <code>formats</code> declares both arrays as <code>uint32</code>. <code>uploadVecchiaNeighborhoods(sets, uploadUint32)</code> calls your <code>(array, 'uint32')</code> uploader and returns <code>{neighborhoodOffsets, neighborhoods, neighborCount}</code> ready for a consumer; prediction counts refer to query rows, while its neighbor IDs refer to data rows. Builders return <code>PreparedVecchiaConditioningSets</code> with guaranteed metadata; the legacy <code>VecchiaConditioningSets</code> type still accepts caller-constructed <code>{offsets, neighbors}</code> values. The uploader takes the prepared form. CPU evaluators similarly return prepared result types with guaranteed evidence, while their existing result types allow callers to omit the new evidence field.</p>
<p>The conditioning builder uses the GPU Vecchia width limit of 32. The prediction builder accepts positive integer widths beyond 32, including geographic conformal calibration's default 64 and supported widths through 256; downstream GPU solve classes enforce their own width limits. Both setup routes reject allocation products above <code>MAXIMUM_VECCHIA_ENTRY_COUNT = 2,147,483,647</code> entries and row counts above 2,147,483,646; this is a representability ceiling for signed grid links and uint32 CSR offsets, not a claim that such allocations fit available memory.</p>
<h2 id="gpuvecchialoglikelihood"><code>GPUVecchiaLogLikelihood</code></h2>
<p><code>neighborhoods</code> and <code>neighborhoodOffsets</code> are the CSR above; <code>positions</code> and <code>observations</code> have one row per site; <code>parameters</code> is written by <code>getGPUVecchiaLogLikelihoodParameterValues({model, range, sill, nugget})</code>, per frame, with no recompile.</p>
<p>Each site's solve is the <code>simple</code> mode of <code>GPULocalKriging</code> over its conditioning set: <code>d_i</code> is <code>values.y</code>, and the observation error variance of the site is added to it. A site with an empty conditioning set, or whose conditioning rows are all unusable (validity not strictly positive, non-finite value, error variance or position), contributes its marginal term with variance <code>sill + nugget</code>, in this class, in the space-time class and in <code>GPUVecchiaFisherScoring</code> alike; rebuilding the sets after changing <code>validity</code> is therefore not required for a finite likelihood. Observations are residuals from any known mean; subtract an estimated trend first.</p>
<p><strong>Outputs</strong> (<code>output</code>):</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Rows</th>
<th>Content</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>conditionals</code></td>
<td>one per site</td>
<td><code>[mean, variance d_i, pivot ratio, retained]</code> from the kriging solve</td>
</tr>
<tr>
<td><code>conditionalStatus</code></td>
<td>one per site</td>
<td>the solve status</td>
</tr>
<tr>
<td><code>siteTerms</code></td>
<td>one per site</td>
<td><code>-1/2 (log 2π + log d_i + r_i² / d_i)</code>; NaN if excluded or failed</td>
</tr>
<tr>
<td><code>siteStatus</code></td>
<td>one per site</td>
<td>0 used, 1 excluded, 2 solve failed, 3 variance non-positive</td>
</tr>
<tr>
<td><code>logLikelihood</code></td>
<td>2</td>
<td><code>[high, low]</code> double-single total: <code>high + low</code></td>
</tr>
<tr>
<td><code>status</code></td>
<td>3 words</td>
<td><code>[failedSiteCount, excludedSiteCount, usedSiteCount]</code></td>
</tr>
</tbody>
</table>
<p><code>getVecchiaLogLikelihoodResult(total, words)</code> returns an object containing <code>logLikelihood</code>, <code>failedSiteCount</code>, <code>excludedSiteCount</code> and <code>usedSiteCount</code>. Read the total with <code>const {logLikelihood} = getVecchiaLogLikelihoodResult(total, words)</code>. Both retained numeric readers validate the full layout before interpreting it and accept <code>Uint8Array</code> or <code>ArrayBuffer</code> readback as bytes: likelihood needs two float32 components, Fisher needs twenty, and each needs three uint32 status words. Partial four-byte elements and short ports throw. <code>decodeGPUVecchiaLogLikelihoodResult({logLikelihood, status, neighborhoodStatus?})</code> and <code>decodeGPUVecchiaFisherScoringResult({totals, status, neighborhoodStatus?})</code> provide named port reads, respecting each byte view's offset and length. The space-time counterpart is <code>decodeGPUVecchiaSpaceTimeLogLikelihoodResult</code>. Named decoders reject typed arrays whose element type differs from the port (<code>Float32Array</code> totals, <code>Uint32Array</code> counts/evidence); retained readers continue to accept numeric arrays. Byte detection works across realms. Each class also has a <code>decode&#x3C;Class>Status</code> helper returning named counts, <code>complete</code>, <code>overflow</code> and <code>candidateOverflow</code>. The total is a fixed-point sum of the float32 terms, so it does not depend on the order or on a float32 accumulation.</p>
<p><strong>Failure.</strong> Any site that does not solve, or has a non-positive conditional variance, is counted in <code>status[0]</code> and the whole likelihood is NaN. It is a failed likelihood, not a partial one.
This includes a marginal site with no conditioning rows: a nonzero <code>conditionalStatus</code> from an
invalid site position (or space-time timestamp) gives <code>siteStatus = 2</code>, a NaN site term and NaN
total. Excluded observations are handled first and retain <code>siteStatus = 1</code>; a valid empty
conditioning set still contributes its ordinary marginal Gaussian density.
All three contributors and operation forms accept optional <code>neighborhoodStatus: {overflow?, candidateOverflow?}</code> uint32 scalar input ports. A nonzero supplied loss word suppresses every likelihood, score and information total with NaN. Exact CPU-built CSR needs no certificate. Solve counts keep their existing meaning; optional <code>output.neighborhoodStatus</code> is a separate three-word uint32 port <code>[complete, overflow, candidateOverflow]</code> describing the input neighborhoods. The CPU evaluators always return that evidence array. Its <code>complete</code> describes the CSR only; the named result decoders combine it with solve counts and finite totals to determine overall <code>status.complete</code>. Either loss word suppresses decoded results even if the certificate's <code>complete</code> word is inconsistent. Site terms and conditionals remain provisional when input loss is present. Clearing the input loss words restores totals on the next evaluation, including reuse of a compiled graph.</p>
<p>Input <code>neighborhoodStatus.complete</code> is unsupported: every Vecchia constructor and CPU evaluator rejects it, even alongside a separate zero loss flag. These routes consume negative <code>overflow</code>/<code>candidateOverflow</code> flags, and do not assume that either flag is equivalent to a producer's independent positive completeness certificate. Use a completeness-aware consumer when the producer supplies <code>complete</code>.</p>
<p>CPU input loss flags must be nonempty <code>Uint32Array</code> word views; byte views and other array-like objects are rejected. GPU loss flags and optional evidence destinations are captured once and validated as packed uint32 graph views before use.</p>
<p>The spatial contributor captures its output views at construction so its solve and likelihood
stages use the same conditional-status destination. Replacing the caller's output map afterward
does not redirect either stage; write buffer contents to change per-frame inputs.</p>
<p><strong>Limits and floors.</strong> Exponential and Matérn 3/2 only. <code>getGPUVecchiaLogLikelihoodParameterValues</code> throws if a Matérn 3/2 nugget is below <code>getVecchiaNuggetFloor(covariance)</code>, which is <code>1e-3</code> of the sill (0 for the exponential). Prediction does not use this floor. Row and conditioning-set sizes are compile-time. All three GPU routes accept <code>neighborCount</code> in 1..32 (<code>MAXIMUM_VECCHIA_NEIGHBOR_COUNT = 32</code>), enforced by their private solve arrays; the CPU evaluators solve all usable CSR slots. Over-width CSR has route-specific selection: GPU spatial likelihood retains the nearest <code>neighborCount</code> usable rows, whereas GPU Fisher and space-time likelihood retain the first <code>neighborCount</code> usable CSR entries in visit order. Unusable entries do not consume that width. CPU twins evaluate all usable slots, so an over-width input can yield different likelihoods. Build CSR with the intended width to compare forms.</p>
<p>{/* lens:GPUVecchiaLogLikelihood */}</p>
<p>{/* parameters: GPUVecchiaLogLikelihood generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvecchialoglikelihood-parameters"><code>GPUVecchiaLogLikelihood</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUVecchiaLogLikelihood</code>.</p>
<ul>
<li>Packer: <code>getGPUVecchiaLogLikelihoodParameterValues(covariance)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaLogLikelihoodParameterValues</code>:</p>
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
<td><code>GPUVecchiaCovarianceModel</code></td>
<td>Correlation family applied to the spatial lag scaled by the range.</td>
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
<td>Process microscale variance. Matern 3/2 needs at least <code>VECCHIA_NUGGET_FLOOR_FRACTION * sill</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvecchiafisherscoring"><code>GPUVecchiaFisherScoring</code></h2>
<p>One evaluation of the likelihood, the score and the expected information in <code>(log sill, log range, log nugget)</code>, per Guinness 2019. Fixed-point totals, one <code>[high, low]</code> pair per cell: read them with <code>getVecchiaFisherEvaluation(totals, status)</code>. Rows of its <code>siteTerms</code> are <code>[logLik, score(3), information(6)]</code>.</p>
<p><code>fitVecchiaCovarianceFisherScoring({initial, evaluate, ...})</code> runs the CPU outer loop: Fisher steps in log parameters, halving line search, at most 30 iterations by default. <code>stopReason</code> is <code>converged</code> when the decrement meets tolerance, <code>iteration-limit</code> when the budget is exhausted, <code>initial-failure</code> when the initial evaluation is unusable, or the legacy <code>line-search-stall</code> when no usable acceptable step can be found. For that legacy reason, the optional <code>stallReason</code> distinguishes <code>direction-failure</code> (information/score could not resolve all required branches; no line search occurred) from <code>line-search-rejected</code> (the line search found no acceptable step). At a fixed positive nugget equal to its floor, the fitter conservatively requires both feasible one-sided sill branches to be resolved; failure of either branch stops the fit even when the other provides a usable direction. <code>converged</code>, <code>iterationLimitReached</code> and <code>failed</code> accompany the stop reason. A stall preserves the last usable finite fit, including the initial fit if no step was accepted. <code>history</code> records accepted steps only: each row contains the accepted post-step likelihood and the pre-step decrement that proposed it, with no initial or rejected trial row.</p>
<p>With <code>fitNugget: false</code>, the requested nugget is the initial nugget (zero if omitted). The effective nugget is at least the sill-dependent model floor; while the floor is active it moves with the sill even though the requested nugget is fixed. An estimated nugget pinned to the floor also follows the trial sill in either direction. <code>atNuggetFloor</code> reports that constraint.</p>
<p>{/* lens:GPUVecchiaFisherScoring */}</p>
<h2 id="gpuvecchiaspacetimeloglikelihood"><code>GPUVecchiaSpaceTimeLogLikelihood</code></h2>
<p>Same outputs as the spatial form, over the per-frame <code>SpaceTimeVariogramModel</code> covariance of <code>GPUSpaceTimeKriging</code> (separable, product-sum, metric, sum-metric, Gneiting). <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target, searchAnisotropy)</code> packs the layout of <code>getGPUSpaceTimeKrigingParameterValues</code> and enforces the floor for smooth components (the exact coincident discontinuity from the model parameters must be at least <code>1e-3</code> of <code>C(0, 0)</code>; finite probe lags are not used). Conditioning sets come from the CSR; <code>GPUSpaceTimeKriging</code> itself has no CSR path and is unchanged, so that contributor stays within the core eight storage buffers.</p>
<p>There is no space-time Fisher kernel: families have different parameter sets. Use <code>maximizeVecchiaLogLikelihood({initial, evaluate})</code>, a CPU Nelder-Mead over the free per-frame parameters (usually log-transformed).</p>
<p>{/* lens:GPUVecchiaSpaceTimeLogLikelihood */}</p>
<p>{/* parameters: GPUVecchiaSpaceTimeLogLikelihood generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvecchiaspacetimeloglikelihood-parameters"><code>GPUVecchiaSpaceTimeLogLikelihood</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUVecchiaSpaceTimeLogLikelihood</code>.</p>
<ul>
<li>Packer: <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 28 elements.</li>
<li><code>searchAnisotropy</code> (<code>number</code>): Space units per unit of time, needed when the model has none.</li>
</ul>
</li>
<li>Packer: <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 28 elements.</li>
<li><code>searchAnisotropy</code> (<code>number</code>): Space units per unit of time, needed when the model has none.</li>
</ul>
</li>
<li>Packer: <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 28 elements.</li>
<li><code>searchAnisotropy</code> (<code>number</code>): Space units per unit of time, needed when the model has none.</li>
</ul>
</li>
<li>Packer: <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 28 elements.</li>
<li><code>searchAnisotropy</code> (<code>number</code>): Space units per unit of time, needed when the model has none.</li>
</ul>
</li>
<li>Packer: <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 28 elements.</li>
<li><code>searchAnisotropy</code> (<code>number</code>): Space units per unit of time, needed when the model has none.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code> for <code>{ type: "separable"; sill: number; spatial: SpaceTimeVariogramStructure; temporal: SpaceTimeVariogramStructure; }</code>:</p>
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
<td><code>type</code></td>
<td><code>'separable'</code></td>
<td>Selects the product of spatial and temporal correlations.</td>
</tr>
<tr>
<td><code>sill</code></td>
<td><code>number</code></td>
<td>Total variance in squared observation units, nonnegative for fits and strictly positive for GPU kriging and Vecchia packing.</td>
</tr>
<tr>
<td><code>spatial</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Spatial structure in distance units, with nugget plus sill equal to one.</td>
</tr>
<tr>
<td><code>temporal</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Temporal structure in time-lag units, with nugget plus sill equal to one.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code> for <code>{ type: "product-sum"; k: number; spatial: SpaceTimeVariogramStructure; temporal: SpaceTimeVariogramStructure; }</code>:</p>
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
<td><code>type</code></td>
<td><code>'product-sum'</code></td>
<td>Selects the sum of the marginal covariances plus their scaled product.</td>
</tr>
<tr>
<td><code>k</code></td>
<td><code>number</code></td>
<td>Nonnegative weight on the product of the marginal covariances, in inverse variance units.</td>
</tr>
<tr>
<td><code>spatial</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Spatial structure with range in distance units and variance in squared observation units.</td>
</tr>
<tr>
<td><code>temporal</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Temporal structure with range in time-lag units and variance in squared observation units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code> for <code>{ type: "metric"; joint: SpaceTimeVariogramStructure; anisotropy: number; }</code>:</p>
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
<td><code>type</code></td>
<td><code>'metric'</code></td>
<td>Selects a single structure on the joint space-time distance.</td>
</tr>
<tr>
<td><code>joint</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Joint structure with range in spatial distance units after scaling the time lag.</td>
</tr>
<tr>
<td><code>anisotropy</code></td>
<td><code>number</code></td>
<td>Positive scale converting time lag to spatial distance in the joint metric.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code> for <code>{ type: "sum-metric"; spatial: SpaceTimeVariogramStructure; temporal: SpaceTimeVariogramStructure; joint: SpaceTimeVariogramStructure; anisotropy: number; }</code>:</p>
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
<td><code>type</code></td>
<td><code>'sum-metric'</code></td>
<td>Selects the sum of spatial, temporal and joint structures.</td>
</tr>
<tr>
<td><code>spatial</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Spatial structure with range in distance units and variance in squared observation units.</td>
</tr>
<tr>
<td><code>temporal</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Temporal structure with range in time-lag units and variance in squared observation units.</td>
</tr>
<tr>
<td><code>joint</code></td>
<td><code>SpaceTimeVariogramStructure</code></td>
<td>Joint structure with range in spatial distance units after scaling the time lag.</td>
</tr>
<tr>
<td><code>anisotropy</code></td>
<td><code>number</code></td>
<td>Positive scale converting time lag to spatial distance in the joint metric.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUVecchiaSpaceTimeLogLikelihoodParameterValues(model, target?, searchAnisotropy?)</code> for <code>{ type: "gneiting"; nugget: number; sill: number; spatialRange: number; temporalRange: number; alpha: number; gamma: number; beta: number; tau: number; }</code>:</p>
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
<td><code>type</code></td>
<td><code>'gneiting'</code></td>
<td>Selects the Gneiting correlation with space-time interaction controlled by <code>beta</code>.</td>
</tr>
<tr>
<td><code>nugget</code></td>
<td><code>number</code></td>
<td>Nonnegative microscale covariance in squared observation units, added only at zero spatial and temporal lag.</td>
</tr>
<tr>
<td><code>sill</code></td>
<td><code>number</code></td>
<td>Partial sill in squared observation units, nonnegative for fits and strictly positive for GPU kriging and Vecchia packing.</td>
</tr>
<tr>
<td><code>spatialRange</code></td>
<td><code>number</code></td>
<td>Positive distance at which the structured covariance at zero time lag is <code>sill * exp(-3)</code>.</td>
</tr>
<tr>
<td><code>temporalRange</code></td>
<td><code>number</code></td>
<td>Positive time lag at which the structured covariance at zero spatial distance is <code>sill * exp(-3)</code>.</td>
</tr>
<tr>
<td><code>alpha</code></td>
<td><code>number</code></td>
<td>Temporal smoothness, in (0, 1].</td>
</tr>
<tr>
<td><code>gamma</code></td>
<td><code>number</code></td>
<td>Spatial smoothness, in (0, 1].</td>
</tr>
<tr>
<td><code>beta</code></td>
<td><code>number</code></td>
<td>Space-time interaction, in [0, 1]; 0 is separable.</td>
</tr>
<tr>
<td><code>tau</code></td>
<td><code>number</code></td>
<td>Temporal exponent, at least <code>beta</code> in two spatial dimensions.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="operation-forms-and-cpu-twins">Operation forms and CPU twins</h2>
<p><code>GPUVecchiaLogLikelihoodOperation</code>, <code>GPUVecchiaSpaceTimeLogLikelihoodOperation</code> and <code>GPUVecchiaFisherScoringOperation</code> use graph-value names for the same ports, including optional loss inputs and evidence output. Their CPU twins are <code>CPUVecchiaLogLikelihoodOperation</code>, <code>CPUVecchiaSpaceTimeLogLikelihoodOperation</code> and <code>CPUVecchiaFisherScoringOperation</code>. The pure evaluators are <code>computeVecchiaLogLikelihoodOnCPU</code>, <code>computeVecchiaSpaceTimeLogLikelihoodOnCPU</code> and <code>computeVecchiaFisherScoringOnCPU</code>; each accepts an optional <code>id</code> for validation errors.</p>
<p>Coordinates and effective ranges use the native planar distance unit. Times are relative ticks in the temporal context's unit, and <code>timeScale</code>/<code>searchAnisotropy</code> use planar distance units per tick. Observations use the modeled variable's unit; observation error, sill, nugget and conditional variance use its square. Log likelihood and scores in log parameters are dimensionless. The observation fourth component is a float mask: strictly positive includes; zero, negative and NaN exclude. CSR offsets count entries; neighborhoods are source row indices; retained counts are live usable-row counts. Packed outputs use the exact row and component counts above; any allocated tail beyond those counts is unspecified.</p>
<h2 id="prediction">Prediction</h2>
<p>Prediction does not get a new contributor: use <code>GPULocalKriging</code> in <code>simple</code> mode with <code>buildVecchiaPredictionNeighborhoods</code> and the same parameters. The existing kriging rules apply, including no nugget floor, so a smooth covariance with no nugget can report status 2 at some queries. For space-time, use <code>GPUSpaceTimeKriging</code> with its own neighbour search.</p>
<h2 id="float32-on-the-gpu">Float32 on the GPU</h2>
<p>Repeat of <a href="https://github.com/visgl/luma-contributors/blob/master/scripts/experiments/vecchia-float32.mjs">the float32 experiment</a>, same points, conditioning sets, ordering (<code>random</code>), grid and kernels, with <code>GPUVecchiaLogLikelihood</code> on an Apple GPU (Metal, headless Chrome) compared with a binary64 CPU reference of the same sets. Run: <code>VITE_VECCHIA_FLOAT32_STUDY=1 VITE_VECCHIA_FLOAT32_STUDY_SIZES=10000 npx vitest run --project headless --silent=false modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/vecchia-float32-gpu-study.spec.ts</code>. The binary64 reference reproduces the emulated experiment's <code>ll64 at best</code> and gaps to the printed digits. n = 10,000, m = 30.</p>
<table>
<thead>
<tr>
<th>Kernel</th>
<th>Nugget / sill</th>
<th>Failed sites</th>
<th>Error</th>
<th>Gap</th>
<th>Same best range</th>
<th>ms per evaluation</th>
</tr>
</thead>
<tbody>
<tr>
<td>Exponential</td>
<td>0</td>
<td>0</td>
<td>0.0021</td>
<td>4.2</td>
<td>yes</td>
<td>15</td>
</tr>
<tr>
<td>Exponential</td>
<td>1e-3</td>
<td>0</td>
<td>0.0095</td>
<td>3.1</td>
<td>yes</td>
<td>15</td>
</tr>
<tr>
<td>Exponential</td>
<td>0.1</td>
<td>0</td>
<td>0.00054</td>
<td>0.07</td>
<td>yes</td>
<td>16</td>
</tr>
<tr>
<td>Matérn 3/2</td>
<td>0</td>
<td>6,578</td>
<td>n/a</td>
<td>43</td>
<td>n/a</td>
<td>15</td>
</tr>
<tr>
<td>Matérn 3/2</td>
<td>1e-4</td>
<td>48</td>
<td>n/a</td>
<td>25</td>
<td>n/a</td>
<td>15</td>
</tr>
<tr>
<td>Matérn 3/2</td>
<td>1e-3</td>
<td>0</td>
<td>0.21</td>
<td>16</td>
<td>yes</td>
<td>16</td>
</tr>
<tr>
<td>Matérn 5/2</td>
<td>0</td>
<td>9,411</td>
<td>n/a</td>
<td>136</td>
<td>n/a</td>
<td>16</td>
</tr>
<tr>
<td>Matérn 5/2</td>
<td>1e-4</td>
<td>1,211</td>
<td>n/a</td>
<td>24</td>
<td>n/a</td>
<td>16</td>
</tr>
<tr>
<td>Matérn 5/2</td>
<td>1e-3</td>
<td>0</td>
<td>0.092</td>
<td>12</td>
<td>yes</td>
<td>16</td>
</tr>
<tr>
<td>Matérn 5/2</td>
<td>1e-2</td>
<td>0</td>
<td>0.016</td>
<td>5.9</td>
<td>yes</td>
<td>15</td>
</tr>
<tr>
<td>Gaussian</td>
<td>0</td>
<td>9,046</td>
<td>n/a</td>
<td>n/a</td>
<td>n/a</td>
<td>15</td>
</tr>
<tr>
<td>Gaussian</td>
<td>1e-4</td>
<td>3,055</td>
<td>n/a</td>
<td>40</td>
<td>n/a</td>
<td>15</td>
</tr>
<tr>
<td>Gaussian</td>
<td>1e-3</td>
<td>0</td>
<td>0.46</td>
<td>16</td>
<td>yes</td>
<td>17</td>
</tr>
<tr>
<td>Gaussian</td>
<td>1e-2</td>
<td>0</td>
<td>0.0050</td>
<td>7.1</td>
<td>yes</td>
<td>15</td>
</tr>
</tbody>
</table>
<p>"Error" is the largest absolute difference from the binary64 log-likelihood over the ten-point range grid and "gap" is how far the best grid point sits above the next. Where sites failed the likelihood is NaN by design, so no error is defined. The failures are stricter than the emulated Cholesky failures because <code>GPULocalKriging</code> also reports status 2 at a pivot ratio below <code>1e-4</code>.</p>
<ul>
<li>At n = 100,000, m = 30 (about 100 ms per evaluation on the same GPU): exponential 1e-3 error 0.26 against a gap of 45, Matérn 3/2 1e-3 error 0.51 against a gap of 42, Matérn 3/2 1e-2 error 0.016 against 13. Exponential with <strong>no</strong> nugget now reports 18 failed sites, from the kriging pivot-ratio check on closely spaced neighbours, so the conclusion that the exponential is safe at any nugget does not extend past n = 10,000 under this solver. Use a small nugget.</li>
<li>At n = 500,000 one evaluation takes about 570 ms; the single-threaded setup (conditioning sets by grid) about 2 s.</li>
<li>With max-min ordering at n = 10,000 the same pattern holds: exponential 1e-3 error 0.0096, Matérn 3/2 1e-3 error 0.19, Gaussian 1e-3 error 0.73, same best range.</li>
</ul>
<p>Fisher scoring in float32 was within binary64 precision for six datasets at n = 2,500 and two at n = 10,000 (exponential and Matérn 3/2, four to six iterations, parameters agreeing to about 5 digits, log-likelihood within 0.001). When the data has no nugget and Matérn 3/2 is held at the floor, Fisher scoring zigzags in binary64 as well as float32, so <code>converged</code> is not reached in 30 iterations: that limit is not an arithmetic one.</p>
<p>GpGp, the intended external oracle, is R-only; the reference here is a binary64 CPU implementation of the same conditioning sets and the same ordering.</p>`};export{e as default};