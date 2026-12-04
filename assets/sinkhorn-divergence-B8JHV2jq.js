var e={slug:`api/gpu-spatial-analysis/sinkhorn-divergence`,title:`Sinkhorn divergence between spatial distributions (STM-09)`,html:`<h1 id="sinkhorn-divergence-between-spatial-distributions-stm-09">Sinkhorn divergence between spatial distributions (STM-09)</h1>
<p><code>GPUSinkhornDivergence</code> measures how different two mass fields on the same grid are, in the units of squared distance: the debiased entropic optimal transport cost (the Sinkhorn divergence of Genevay et al. 2018 and Feydy et al. 2019). It is zero for identical fields and grows as mass has to move farther, which makes it a verification score for forecast and observed fields that does not suffer the "double penalty" of cell-by-cell error, and a comparison of two density maps.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSinkhornDivergenceParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSinkhornDivergence</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>The classes are in <code>src/gpu-spatial-analysis/optimal-transport/</code>.</p>
<h2 id="definition">Definition</h2>
<p>For masses <code>a</code> and <code>b</code> on the grid, normalized to sum to one, and the squared Euclidean cost <code>C</code> between cell centers,</p>
<pre><code>OT(a, b) = min over couplings P of  &#x3C;P, C> + epsilon KL(P | a x b)
S(a, b)  = OT(a, b) - OT(a, a) / 2 - OT(b, b) / 2
</code></pre>
<p><code>S</code> is zero when <code>a = b</code>, never negative, and symmetric. Plain <code>OT(a, a)</code> is not zero (the entropic bias), which is why the divergence subtracts it. Both masses are normalized, so a difference in total mass is not seen, and there is no unbalanced (KL-marginal) variant. The POT function <code>ot.bregman.empirical_sinkhorn_divergence</code> (0.9.7.post1) is a different quantity: its documentation says it does not include the entropic terms, and it differs from <code>S</code> by 0.05 on the <code>epsilon</code> 0.5 fixture case.</p>
<h2 id="gpusinkhorndivergence"><code>GPUSinkhornDivergence</code></h2>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSinkhornDivergence, getGPUSinkhornDivergenceParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> divergence</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> components</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> marginalError</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> iterationLimitReached</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> iterationCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> approximation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sinkhorn</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSinkhornDivergence</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,             </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GPURasterMetadata: only width and height are used</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  source,           </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, width * height masses in raster row order</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  target,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters,       </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'> from getGPUSinkhornDivergenceParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    divergence,     </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 1 row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    components,     </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, 3 rows: OT(a, b), OT(a, a), OT(b, b)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    marginalError,  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, 1 row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {converged, iterationLimitReached, iterationCount, invalidCount, approximation}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sinkhorn);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sinkhorn.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  epsilon: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  tolerance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1e-4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  epsilonStart: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scalingFactor: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.8</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Per-frame (no recompile): the contents of <code>parameters</code> (cell width and height, <code>epsilon</code>, <code>tolerance</code>, <code>epsilonStart</code>, <code>scalingFactor</code>) and of both mass fields. Compile-time (a new graph): the grid size, <code>maximumIterations</code>, <code>transportRadius</code>, and which optional outputs exist. Extra prop: <code>id</code>, <code>spatialContext</code> (planar/native only).</p>
<ul>
<li><code>parameters</code> is <code>[cellWidth, cellHeight, epsilon, tolerance, epsilonStart, scalingFactor]</code> (<code>GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH</code> is 6). <code>epsilon</code> is in squared position units. Iteration <code>k</code> uses <code>max(epsilon, epsilonStart * scalingFactor^k)</code>; the defaults (<code>epsilonStart = epsilon</code>, <code>scalingFactor = 1</code>) are no schedule. <code>tolerance</code> defaults to <code>GPU_SINKHORN_DIVERGENCE_DEFAULT_TOLERANCE</code> (1e-4). The packer throws on a value that is not positive and finite, on <code>epsilonStart &#x3C; epsilon</code> and on <code>scalingFactor</code> outside <code>(0, 1]</code>.</li>
<li>Masses must be non-negative and finite. A negative or non-finite cell is counted in <code>status.invalidCount</code> and treated as zero. If either field has no mass, or the parameters are unusable, <code>divergence</code> and the other values are NaN, <code>iterationCount</code> is 0 and neither <code>converged</code> nor <code>iterationLimitReached</code> is set.</li>
<li>Each field is normalized independently after rescaling by a power of two chosen from its largest finite mass. The multiplier stays normal and finite and every rescaled mass is below four, so even a raw total beyond float32 range is supported. For example, <code>[3, 2]</code> and <code>[2, 3]</code> give the same distributions when either or both fields are multiplied by <code>2^126</code>; every input remains finite. The CPU twin uses float64 totals and supports the same case.</li>
<li><code>components</code> are reported because the divergence is a difference of them and carries their rounding.</li>
<li><code>marginalError</code> is the L1 distance between the cross plan's target marginal and the normalized target masses, measured before the last target-side update. <code>converged</code> is one only when the cross plan and both symmetric self plans each have L1 marginal error at most <code>tolerance</code> before their updates, with the regularization at its final value. The symmetric plans have equal row and column residuals. A small <code>marginalError</code> alone does not certify convergence. <code>iterationLimitReached</code> is one when <code>maximumIterations</code> (1 to <code>GPU_SINKHORN_DIVERGENCE_MAXIMUM_ITERATIONS</code>, 1000; default <code>GPU_SINKHORN_DIVERGENCE_DEFAULT_MAXIMUM_ITERATIONS</code>, 100) ran out first, in which case the latest potentials are still used.</li>
<li>The residual pass must use the exact packed final <code>epsilon</code>. A distinct <code>epsilonStart</code> with <code>scalingFactor = 1</code> never reaches it and exhausts the budget, even if it differs by only one float32 step. The website scene displays <code>iteration limit reached (estimate)</code> alongside its distance and cost readout when this flag is set; it clears the indication after a converged run.</li>
<li><code>transportRadius</code> (in grid cells; GPU integer range <code>[0, 2048]</code>, compile-time, default the longer side minus one, which is exact) limits each 1D blur window. A smaller radius drops Gibbs kernel terms beyond it. It is exact when the dropped terms are negligible against the nearest mass and sets <code>status.approximation</code>; a cell with no mass in its window gets a huge potential, so keep the window large against the gaps between masses.</li>
<li>A positive-mass cell unreachable through the blur window contributes its entire normalized mass to the residual. Repeated unreachable potentials do not count as convergence. For example, <code>[1, 0, 0]</code> to <code>[0, 0, 1]</code> on a <code>3 x 1</code> grid with <code>transportRadius = 1</code> has cross marginal error <code>1</code> and reaches the iteration limit for tolerance below <code>1</code>.</li>
<li>Grid sides are limited to <code>GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE</code> (2048) because one blur invocation walks a row or a column. The cell limit is 2^24 (float32 counts). The command node estimate is <code>10 + 7 * maximumIterations</code>, plus one for cross-plan output. The fixed nodes include the per-field maxima before the rescaled mass sums.</li>
</ul>
<p>The direct class publishes resolved destinations at <code>sinkhorn.output</code> after <code>graph.add(sinkhorn)</code>.
All three entry points capture declared grid fields and output and status destinations by name
at construction, including fields supplied through inherited getters.
Omitted <code>marginalError</code> and status destinations receive graph-owned views; explicit destinations are
preserved. <code>status.approximation</code> describes the configured support, including invalid or empty
frames that perform zero iterations. Bind these views to readback or downstream nodes before compiling the graph. Read <code>output.status.converged</code> and <code>output.status.iterationLimitReached</code> alongside the
retained iterate. <code>transportRadius: 0</code> requests diagonal-only support. Omit <code>transportRadius</code>
to use full support. Named operations capture the radius at construction. A truncated window
sets <code>approximation</code> on both backends.</p>
<p>Use <code>sinkhorn.getParameterValues(settings)</code> for checked uploads: when encoded <code>epsilonStart > epsilon</code>,
the encoded scaling factor must be below one. An omitted factor or one rounded to one is rejected.
The free packer retains the raw layout for applications testing solver exhaustion explicitly.</p>
<p>The direct contributor can also publish <code>output.crossPlan</code> for GPU composition. Supply distinct
packed <code>float32</code> destinations named <code>sourceLogMass</code>, <code>targetLogMass</code>, <code>sourcePotential</code>,
<code>targetPotential</code> and <code>epsilon</code>. The four field views each have a row per cell, in raster order.
The epsilon view has one row and holds the live regularization after the last update, including
when the iteration budget ends during an epsilon schedule. Zero-mass cells use a finite masked-log
sentinel. An unusable solve writes NaN to all five destinations. Inspect
<code>output.status.converged</code> and <code>output.status.invalidCount</code> before certifying a downstream result.</p>
<p>{/* lens:GPUSinkhornDivergence */}</p>
<p>{/* parameters: GPUSinkhornDivergence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusinkhorndivergence-parameters"><code>GPUSinkhornDivergence</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSinkhornDivergence</code>.</p>
<ul>
<li>Packer: <code>getGPUSinkhornDivergenceParameterValues(settings)</code>, writes <code>GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH</code> (6) <code>float32</code> values.</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSinkhornDivergenceParameterValues</code>:</p>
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
<td><code>cellWidth</code></td>
<td><code>number</code></td>
<td>Cell width in position units. Positive and finite.</td>
</tr>
<tr>
<td><code>cellHeight</code></td>
<td><code>number</code></td>
<td>Cell height in position units. Positive and finite.</td>
</tr>
<tr>
<td><code>epsilon</code></td>
<td><code>number</code></td>
<td>Entropic regularization, in squared position units (the cost is the squared distance between cell centers). Positive. In float32 the log-domain exponents reach <code>maximum cost / epsilon</code>, and each carries an absolute rounding error of about <code>6e-8</code> times that, so keep <code>epsilon</code> at least about <code>1e-3</code> times the squared grid diagonal.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Largest L1 marginal error allowed in each of the cross plan and both symmetric self plans before their updates at the final epsilon. Defaults to <code>GPU_SINKHORN_DIVERGENCE_DEFAULT_TOLERANCE</code>.</td>
</tr>
<tr>
<td><code>epsilonStart</code> (optional)</td>
<td><code>number</code></td>
<td>First regularization of the epsilon schedule, at least <code>epsilon</code>. Defaults to <code>epsilon</code> (no scaling).</td>
</tr>
<tr>
<td><code>scalingFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Factor in <code>(0, 1]</code> applied to the regularization each iteration until it reaches <code>epsilon</code>: iteration <code>k</code> uses <code>max(epsilon, epsilonStart * scalingFactor^k)</code>. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputransportmorph"><code>GPUTransportMorph</code></h2>
<p><code>GPUTransportMorph</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> interpolates a weighted
point or raster distribution along a coupling. Put both distributions in one planar frame. A
positive plan entry at source position <code>x</code> and target position <code>y</code> keeps its mass and moves to
<code>(1 - time) * x + time * y</code>. This is McCann
displacement interpolation for an optimal coupling. The dense point route follows the plan the
caller supplies.</p>
<table>
<thead>
<tr>
<th>Input route</th>
<th>Coupling</th>
<th>Limits</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>points</code>, <code>plan.kind: 'quantile'</code></td>
<td>Monotone coupling of sorted 1D supports</td>
<td>65,536 rows per support and at most <code>sourceCount + targetCount - 1</code> intervals</td>
</tr>
<tr>
<td><code>points</code>, <code>plan.kind: 'dense'</code></td>
<td>Packed source-major mass matrix with target row varying fastest</td>
<td>65,536 rows per support and 1,048,576 source–target pairs</td>
</tr>
<tr>
<td><code>sinkhorn-grid</code></td>
<td>Cross coupling reconstructed from normalized log masses, dual potentials and live epsilon</td>
<td>1,024 cells on one orthogonal affine grid and 1,048,576 cell pairs</td>
</tr>
</tbody>
</table>
<p>For point input, supply packed <code>float32x2</code> positions and one <code>float32</code> mass per row on each
side in common units. Coordinate components must be finite with magnitude at most 1e18. Point
masses and dense weights must be finite and in [0, 1e12]. Dense mode rejects pairs that touch a
rejected input row and retains legitimate zero masses for marginal diagnostics. It can also
inherit <code>complete</code> and <code>approximation</code> from the plan producer.</p>
<p>For the exact 1D route, supply ascending x positions with y equal to zero. Repeated positions
and zero masses are allowed. Cumulative mass is computed as uint64 on a shared power-of-two
lattice derived from the occupied bits. The source event owns a common interval when starts
coincide. Prefix overflow suppresses all atoms and increments <code>invalidCount</code>. Lost lattice
precision and positive subnormal input masses or intervals also contribute to invalidity.
Published masses and position reductions use float32.</p>
<p>For the raster route, add the direct Sinkhorn solver first with <code>graph.add(sinkhorn)</code>, requesting
<code>output.crossPlan</code>. Wrap its two normalized log-mass views with <code>makeGPURasterBand</code>, then pass the
potentials, live <code>epsilon</code>, solver <code>parameters</code> as <code>sinkhornParameters</code> and resolved
<code>sinkhorn.transportRadius</code> to the morph. Forward the solver's <code>converged</code> and <code>invalidCount</code>
destinations when available. Use identity-calibrated float32 buffer bands. The route accepts the
solver's masked-log sentinel, a band validity mask or raw no-data. Solver cell width and height
must match the grid's affine axis lengths within four float32 ULPs. A mismatch clears validity on
replay. The grid's affine controls the row order, cell centers and physical cell area. Its area
must be finite in float32 and at least 1e-30 square native units.</p>
<p>The raster route honors the solver's per-axis cutoff. It reconstructs each pair as
<code>exp(log(a) + log(b) + ((f + g) - cost) / epsilon)</code> for squared center-to-center distance.
Each moved atom deposits onto up to four cells with weights that sum to one.
<code>output.raster.density</code> integrates as <code>sum(density * abs(det(affine)))</code>. Regularization spreads
the coupling and deposition discretizes the moved mass. The resultant density can differ from
an unregularized displacement interpolation.</p>
<p>Add the contributor with <code>graph.add(morph)</code>. Pack <code>[time, massTolerance]</code> for replay using
<code>getGPUTransportMorphParameterValues</code>. For the raster route pass the same construction grid
to the packer, which appends its six affine coefficients. The grid, shape, buffer layout, plan
kind, radius and optional ports are fixed for a graph.</p>
<p>Each published atom has a position, positive mass, <code>sourceRows</code> and <code>targetRows</code>. Read the prefix
ending at <code>output.status.count</code>. Provision caller-owned atom views of the same capacity.
<code>requiredCount</code> and <code>overflow</code> describe any truncation. The source-row maps return the conditional
target mean in <code>barycentricPositions</code> and its interpolation with the source vertex in
<code>projectedPositions</code>. A row with empty or unusable plan mass has validity zero and NaN positions.
For a different display projection, use <code>projectTransportMorphRow</code> with the full source row's
weights and projected target coordinates. It averages the coordinates in the display frame
before interpolating. <code>interpolateTransportMorphProjection</code> accepts an already aligned
destination in that frame.</p>
<p><code>massDiagnostics</code> is one <code>float32x4</code> row containing full atom mass, observed source marginal L1
error, observed target marginal L1 error and raster integral. The point routes repeat full
atom mass in the fourth word. Diagnostics, the maps and the raster density use the retained
plan before atom truncation. A positive usable raster result has valid zero density in empty
cells. Unusable or zero-mass raster results have zero validity and NaN density.</p>
<p><code>status.complete</code> requires usable parameters and positive mass, no rejected records or truncated
atoms, marginal error bounds within tolerance, and any supplied upstream certificates. The bounds
include conservative float32 roundoff, so a tight tolerance can clear completeness even when
the observed errors are zero. Quantile mode also checks equality of the integer CDF totals.
Raster mode checks near-unit mass and closure of the raster integral. An unconverged supplied
plan can still yield an estimate with completeness clear. <code>status.approximation</code> marks the
raster route or approximation inherited from a supplied dense plan.</p>
<h3 id="use-sinkhorn-cross-factors-in-a-named-graph">Use Sinkhorn cross factors in a named graph</h3>
<p>Set <code>output.crossPlan</code> on <code>GPUSinkhornDivergenceOperation</code> or
<code>CPUSinkhornDivergenceOperation</code> to request all five named destinations. Each destination
must name a distinct graph value that the operation does not read as an input. The normalized
log masses and dual potentials each use <code>grid.width * grid.height</code> packed <code>float32</code> rows in
raster order. The live <code>epsilon</code> uses one packed <code>float32</code> row.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraph, gpuGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSinkhornDivergenceOperation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> transportRadius</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> grid.width </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> grid.height;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-masses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gpuGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {length: cellCount}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-masses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gpuGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {length: cellCount}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'solver-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gpuGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> crossPlan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceLogMass: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-log-mass'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetLogMass: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-log-mass'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourcePotential: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-potential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  targetPotential: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-potential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  epsilon: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'live-epsilon'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> solverStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {converged: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'solver-converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, invalidCount: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'solver-invalid-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSinkhornDivergenceOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  source: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-masses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  target: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-masses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'solver-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  transportRadius,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {divergence: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'divergence'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, crossPlan, status: solverStatus}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Add the morph as a <code>GPUContributorOperation</code> from <code>@luma-contributors/analysis/analysis-core</code>.
Map its input ports to the five factor values, both solver status values, the same
<code>solver-parameters</code> value and a separate morph parameter value. In <code>createContributor</code>,
resolve the values with <code>getView</code> and wrap the two log-mass vectors with <code>makeGPURasterBand</code>
from <code>@luma-contributors/analysis/raster-analysis</code> as identity-calibrated <code>float32</code> buffer bands.
Construct <code>GPUTransportMorph</code> with <code>input.kind: 'sinkhorn-grid'</code>, the same grid and radius,
those bands as <code>source</code> and <code>target</code>, and the potential and <code>epsilon</code> views. Pass the solver
parameter view as <code>input.sinkhornParameters</code> and forward the <code>converged</code> and <code>invalidCount</code>
views so <code>status.complete</code> accounts for solver status. With GPU inputs, the GPU solver and morph
can run in one command submission with the five factors internal to the graph. The CPU operation
can feed the same morph through a mixed CPU-to-GPU graph.</p>
<p>The live <code>epsilon</code> is the regularization used by the last executed half-update. On a budget exit
it can exceed the requested final <code>epsilon</code>. The solver publishes its current factors with
<code>converged = 0</code>. The morph can publish provisional atoms with <code>complete = 0</code> when it receives
that status. On usable solves, logs for zero or rejected mass use a finite masked sentinel and
<code>invalidCount</code> counts rejected mass inputs. An unusable solve fills all five destinations with NaN.
The CPU solver uses float64 internally. If a potential rounds to a nonfinite float32 value, its
five factor outputs are NaN while divergence and status still describe the float64 solve.
The morph uses the NaN <code>epsilon</code> to withhold the dependent result.</p>
<p>Both operations use balanced transport in a planar native-metric context. The GPU solver allows
up to 2,048 cells per side, a separate 2^24-cell cap subject to the side and device storage limits,
and 1,000 iterations. The CPU twin allows up to 2,147,483,647 cells subject to available memory
and uses the caller's iteration budget without the GPU unroll cap. The morph accepts up to
1,024 cells and 1,048,576 candidate pairs on one orthogonal affine grid. The packed solver cell
sizes must match that grid's axis lengths as described above. Masses and packed parameter values
can change on replay. The operations capture grid metadata, resolved spatial context, iteration
budget, radius and destination names at construction.</p>
<p>Standalone CPU callers can set <code>includeCrossPlan: true</code> in the fourth argument to
<code>computeSinkhornDivergenceOnCPU</code>. The returned <code>crossPlan</code> contains the same five <code>Float32Array</code>
fields with the same publication rules. Omitting <code>includeCrossPlan</code> returns the divergence
and diagnostics fields alone.</p>
<p>{/* lens:GPUTransportMorph */}</p>
<p>{/* parameters: GPUTransportMorph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputransportmorph-parameters"><code>GPUTransportMorph</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTransportMorph</code>.</p>
<ul>
<li>Packer: <code>getGPUTransportMorphParameterValues(settings)</code>, writes <code>GPU_TRANSPORT_MORPH_PARAMETER_LENGTH</code> (2; points) or <code>GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH</code> (8; with <code>grid</code>) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTransportMorphParameterValues</code>:</p>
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
<td><code>time</code></td>
<td><code>number</code></td>
<td>Displacement time between zero (source) and one (target), inclusive.</td>
</tr>
<tr>
<td><code>massTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance on each L1 marginal error and on raster mass closure. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>grid</code> (optional)</td>
<td><code>GPURasterMetadata</code></td>
<td>Shared raster grid. Omit for point inputs. Pass the grid used to construct the contributor.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="how-it-runs">How it runs</h2>
<p>In the log domain the dual iteration is <code>g_j = -epsilon * LSE_i(f_i / epsilon + log a_i - C_ij / epsilon)</code> and the same for <code>f</code>. The Gibbs kernel <code>exp(-C / epsilon)</code> is separable in the two grid axes, so each log-sum-exp over all cells is two 1D passes, one along rows and one along columns: the raster convolution pattern in the log semiring, at <code>O(cells * (width + height))</code> per update instead of <code>O(cells^2)</code>. The three problems <code>(a, b)</code>, <code>(a, a)</code> and <code>(b, b)</code> run in one batch, the symmetric ones with the averaged update <code>f &#x3C;- (f + T f) / 2</code>. Each first half-iteration measures all three marginal errors before applying the updates, using <code>mass * |exp((old - T(old)) / epsilon) - 1|</code>. A tiled reduction sums each plan's residual separately. A one-thread node requires all three to meet tolerance at the final epsilon, applies the schedule and disarms a GPU dispatch gate, so finished iterations launch nothing; zero-mass cells are masked rather than given a log of minus infinity. The divergence is <code>sum a (f_ab - f_aa) + sum b (g_ab - g_bb)</code>, with the differences formed before the tiled sum (plain float32 inside tiles of a few hundred cells, then a fixed pairwise merge; not a compensated float sum, which the test GPU's shader compiler removes).</p>
<p><code>GPUSinkhornDivergenceOperation</code> and <code>CPUSinkhornDivergenceOperation</code> use the same three-plan stopping rule and explicit iteration budget. The CPU twin evaluates the same optional bounded transport windows in float64; near the tolerance, rounding can change the stopping iteration between the two forms.</p>
<h2 id="single-precision">Single precision</h2>
<p>The exponents reach <code>maximum cost / epsilon</code> and each carries a relative rounding of 6e-8, so keep <code>epsilon</code> at least about 1e-3 times the squared grid diagonal (the exponent range at most 1000; the specs run at most 200). The marginal-error test cannot resolve changes below about <code>6e-8 * maximum cost / epsilon</code>, so a tolerance below that never converges (at an exponent range of 100 and a tolerance of 1e-5, several random cases did not converge in 800 iterations even for identical inputs; they still agreed to 4e-6 of the cost).</p>
<h2 id="validation">Validation</h2>
<ul>
<li><strong>POT.</strong> POT 0.9.7.post1 (MIT) was unpacked into a scratch directory, not installed; the generator is <code>test/oracles/stm09-sinkhorn-pot.py</code> and the fixture <code>fixtures/stm09-sinkhorn-pot.json</code> (seven grids from 8 by 8 to 16 by 16, the largest exponent range 196, with zero cells, anisotropic cells, identical inputs and point masses). The cost is evaluated from POT's coupling (<code>ot.sinkhorn</code>, <code>sinkhorn_log</code>, marginal tolerance 1e-13) as <code>&#x3C;P, C> + epsilon KL(P | a x b)</code>. A converged GPU run agrees with POT to 3e-7 of the cost or better in the divergence and in each component (the spec allows 1e-6). The independent binary64 dense reference in the test directory agrees with POT to 1e-7.</li>
<li><strong>Closed form.</strong> Two point masses at squared distance <code>d2</code> give <code>S = d2</code> for any <code>epsilon</code> (one coupling cell, no entropy, <code>OT(a, a) = 0</code>); checked on three cell sizes.</li>
<li><strong>Zero for identical inputs and non-negative.</strong> On ten random sparse pairs (grids 5 to 7 cells a side, exponent range 30 to 150) with 400 iterations and the default tolerance, <code>S(a, a)</code> and the negative part of <code>S(a, b)</code> stay within <code>1.1 * 2^-24 * 150</code>, about 9.8e-6, of <code>OT(a, b)</code>; the plain <code>OT(a, a)</code> is above 0.1, so the debiasing is what makes it vanish. Converged runs are far closer: 1e-9 to 4e-7 of the cost. Distinct inputs are positive by at least 1e-3 of the cost, and <code>S(a, b)</code> and <code>S(b, a)</code> agree within the same bound.</li>
<li>Also checked: invariance to the scale of each field, invalid cells, unusable inputs, the iteration limit, the epsilon schedule, a short blur window against the exact one (and a window of three cells that is clearly wrong), growth with distance, and bitwise repeatability.</li>
<li>Not measured: GPU speed at 2048 by 2048.</li>
</ul>
<h2 id="gpupointcloudsinkhorn"><code>GPUPointCloudSinkhorn</code></h2>
<p><code>GPUPointCloudSinkhorn</code> fits a balanced, entropically regularized coupling between two
independently located point clouds in a shared native planar frame. Each cloud accepts 1 to
16,384 points. Pass packed <code>float32x2</code> <code>sourcePositions</code> and <code>targetPositions</code> with matching
packed <code>float32</code> <code>sourceMass</code> and <code>targetMass</code> views. The lengths can differ. Each cloud needs
finite nonnegative weights and positive total mass. The solve normalizes each cloud to total
one. Zero-weight rows can have arbitrary coordinates.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Required caller-owned destination</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>sourceLogMass</code>, <code>sourcePotential</code>, <code>sourceMarginal</code></td>
<td>Separate packed <code>float32</code> views with one row per source point.</td>
</tr>
<tr>
<td><code>targetLogMass</code>, <code>targetPotential</code>, <code>targetMarginal</code></td>
<td>Separate packed <code>float32</code> views with one row per target point.</td>
</tr>
<tr>
<td><code>transportCost</code>, <code>marginalError</code></td>
<td>Separate one-row <code>float32</code> views for squared ground cost and the larger of the two L1 marginal errors.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code> row. One means the coupling is usable.</td>
</tr>
<tr>
<td><code>status.converged</code>, <code>status.iterationCount</code>, <code>status.iterationLimitReached</code>, <code>status.invalidCount</code></td>
<td>Separate one-row <code>uint32</code> views.</td>
</tr>
</tbody>
</table>
<p>Allocate packed, aligned destinations on buffers separate from the inputs, with disjoint
writable binding ranges. Create a packed <code>float32</code> parameter view with at least four words.
<code>getGPUPointCloudSinkhornParameterValues</code> writes
<code>[epsilon, tolerance, Math.fround(1 / Math.fround(epsilon)), 0]</code>. Use the packed reciprocal in
coupling reconstruction. The final word is positive zero and preserves the shader's specified
rounding order.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUPointCloudSinkhornParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudSinkhorn,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointCloudSinkhornOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourcePositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> targetPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceMass</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> targetMass</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSinkhornOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUPointCloudSinkhornParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({epsilon: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSinkhorn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourcePositions, targetPositions, sourceMass, targetMass,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p><code>maximumIterations</code> is an integer from 1 to 1,000 complete sweeps and defaults to 100. Input
and parameter contents can change between submissions of the compiled graph. Shapes, view
identities, optional native planar <code>spatialContext</code>, destinations and iteration budget are
fixed at construction.</p>
<p>An entry is zero if either published log mass equals
<code>GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS</code>. Otherwise reconstruct it using the stored
float32 coordinates, factors and packed reciprocal. The potentials are dimensionless.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> reconstructPointCloudMass</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  sourceX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">sourceY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">targetX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">targetY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  sourceLogMass</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">targetLogMass</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  sourcePotential</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">targetPotential</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inverseEpsilon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (sourceLogMass </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      targetLogMass </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> round</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.fround;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> differenceX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourceX </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> targetX);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> differenceY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourceY </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> targetY);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cost</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(differenceX </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">**</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(differenceY </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">**</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> product</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(cost </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inverseEpsilon);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scaledCost</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> product </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> **</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> -</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">126</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> product </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> high</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourcePotential, targetPotential);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> low</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourcePotential, targetPotential);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shift</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">low </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scaledCost</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ?</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(high </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> low) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scaledCost)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    :</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(high </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> scaledCost) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> low);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">round</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sourceLogMass </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> targetLogMass) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> shift));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The margin passes evaluate both sets of sums on those factors after a full sweep, with GPU
float32 exponential and reduction rounding. <code>converged</code> means the larger L1 discrepancy from
the normalized input masses met <code>tolerance</code>. A valid budget exit publishes the last factors
and sets <code>iterationLimitReached</code>. <code>iterationCount</code> counts attempted complete sweeps, including
one that detects a pairwise range failure.</p>
<p><code>transportCost</code> sums the coupling times the rounded squared distance, in squared coordinate
units. It excludes entropy and self terms. Positive weighted costs enter the reduction as the
coupling score plus <code>log(cost)</code>. Cost keeps a separate log scale through the full reduction, so
small terms can contribute to a normal total even if their individual weights or row costs
underflow. Zero and subnormal totals publish as zero.</p>
<p>Positive-mass coordinates must be zero or normal float32 with magnitude at most 2^48 per
component. A nonzero component of a cross-cloud displacement must have magnitude at least
2^-63 to keep its square normal. Epsilon is in [2^-126, 2^126], tolerance is in [2^-126, 2],
and the scaled squared cost is capped at 16,384. For tight tolerances, keep the scaled cost
near or below 1,000. Malformed rows, zero total mass, unusable parameter words, pairwise range
failure or a nonfinite or overflowing total cost yield <code>validity = 0</code> and NaN float outputs.
<code>invalidCount</code> counts only malformed input rows.</p>
<p>Each sweep recomputes pair distances and streams the log-sum-exp reductions, retaining up to
16 partial summaries per query row and reusing the scratch buffers. Storage grows linearly
with the cloud sizes, and pair work per sweep grows with their product. Device storage limits
apply. This solve covers point-to-point transport. Semi-discrete capacity allocation and
browser throughput qualification remain open.</p>
<p>{/* lens:GPUPointCloudSinkhorn */}</p>
<p>{/* parameters: GPUPointCloudSinkhorn generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupointcloudsinkhorn-parameters"><code>GPUPointCloudSinkhorn</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPointCloudSinkhorn</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudSinkhornParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudSinkhornParameterValues</code>:</p>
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
<td><code>epsilon</code></td>
<td><code>number</code></td>
<td>Float32 regularization in [2^-126, 2^126], in squared position units.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute L1 tolerance for each marginal, in (0, 2] as a normal float32. Defaults to 1e-4.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};