var e={slug:`api/gpu-spatial-analysis/operators-statistics`,title:`GPU Spatial Analysis: Spatial statistics`,html:`<h1 id="spatial-statistics">Spatial statistics</h1>
<p>Space-time clustering (ST-DBSCAN and ST-OPTICS through the optional <code>times</code> of <code>GPUDBSCAN</code> and
<code>GPUOPTICS</code>) is described in <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-clustering">Space-time clustering</a>. OPTICS exposes optional
one-word <code>output.ports.status.iterationCount</code>, <code>converged</code> and <code>invalidCount</code> views for visited rows,
completed ordering and excluded rows. Space-time statistics on
cubes are in <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-statistics">Space-time statistics</a>.</p>
<h3 id="gpuglobalspatialstatistics"><code>GPUGlobalSpatialStatistics</code></h3>
<p>Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive uint32 count outputs
preserve exact populations; float32 statistics remain rounded. Tiled reductions are the default;
mode reference retains its previous limit.</p>
<p>Summarise a tract column with global Moran’s I, Geary’s C and General G from queen weights, each with an analytic z-score and p-value.</p>
<p><a href="/luma-contributors/fn/global-spatial-statistics">View Global autocorrelation (result)</a></p>
<p>Global spatial autocorrelation from a <code>GPUSpatialWeights</code> CSR and a value column, each statistic with
its analytic expectation, variance, z-score and normal p-value (<code>analyticAlternative</code>, default <code>'two-sided'</code>).
Pick the statistics with <code>statistics</code> (compile-time). The <code>output.summary</code> layout (<code>GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT</code>) is fixed,
and blocks that were not requested hold NaN. <code>values</code> and <code>secondValues</code> may be <code>float32</code> or
<code>uint32</code> (for example the <code>uint32</code> counts of <code>addPointsInPolygonsChoroplethRecipe</code>); counts are
converted to f32 by one node, exact below 2^24, so the results equal those of an f32 copy bit for bit.</p>
<ul>
<li><code>moran</code>: Moran's I with esda's <code>VI_norm</code> and <code>VI_rand</code> (sample kurtosis).</li>
<li><code>geary</code>: Geary's C with <code>VC_norm</code> and <code>VC_rand</code>.</li>
<li><code>getisOrdG</code>: Getis-Ord General G, which needs non-negative ratio-scale data: when any analysis
value is negative the whole G block is NaN. Its randomization variance
uses the Getis–Ord analytical moments, evaluated in centered form to avoid f32 cancellation in
<code>E[G^2] - E[G]^2</code>. Both <code>varianceNormality</code> and <code>varianceRandomization</code> report this variance;
their z and p fields use the same normal approximation. These are analytical results, not
sampled permutations. <a href="https://pysal.org/esda/_modules/esda/getisord.html">esda.G</a> calls these
<code>VG</code> and <code>z_norm</code> and binarizes its weights. Match it with binary weights and <code>islands: 'keep'</code>.
This card retains row-standardized weights for all three statistics, so its G is the weighted
generalization. The former NaN normality fields were unpopulated slots, not failed arithmetic.
Zeros are allowed when the pair-product denominator is positive; a zero denominator makes G
and its variance undefined. Positive constant values give G = E[G], variance zero and NaN z/p.</li>
<li><code>bivariateMoran</code>: <code>(n / S0) sum w_ij zx_i zy_j / sqrt(sum zx^2 sum zy^2)</code>, which equals esda's
<code>Moran_BV</code> when row-standardized weights have <code>S0 = n</code>. Under randomization of <code>y</code>, <code>E = 0</code>;
variance is <code>(n/S0)^2 sum_j (b_j - mean(b))^2 / ((n-1) sum zx^2)</code>, where
<code>b_j = sum_i w_ij zx_i</code>. Both variables must have positive variance; constant <code>y</code> makes the
statistic, variance, z and p undefined. esda itself offers only permutation inference.</li>
<li><code>joinCount</code>: BB, BW and WW joins of a binary column (nonzero is black) over binarized weights.
Ordered-pair counts in <code>output.joinCounts</code> are exact integers; summary counts are half those
numbers and can be half-integers for asymmetric weights. Cliff-Ord randomization
moments are given for BB and BW.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGlobalSpatialStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGlobalSpatialStatisticsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'summary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> joinCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'joinCounts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGlobalSpatialStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, values, statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'moran'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'getisOrdG'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'joinCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {summary, joinCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// summary[GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.moran + GPU_GLOBAL_SPATIAL_STATISTIC_FIELD.zRandomization]</span></span></code></pre>
<p>Neighbors, islands and re-standardization follow the shared rules of the local statistics (see
<code>GPUHotSpotAnalysis</code> and <code>GPULocalMoran</code>):</p>
<ul>
<li>
<p><strong>Neighbors.</strong> A neighbor is a slot with a finite positive weight to another analysis row.
Nonfinite/nonpositive weights, the row's own slot and out-of-range IDs are not neighbors,
consistently in tiled and reference modes.</p>
</li>
<li>
<p><strong>Re-standardization.</strong> Weights are used as given, except when <code>weights.information.transform</code> is <code>'row'</code>:
each row is then divided by the sum of its active weights everywhere (<code>S0</code>, <code>S1</code>, <code>S2</code>, the reverse
weights <code>w'_ji</code> and the cross products), so masked, missing and island neighbors drop out and the
row still sums to 1 (esda on the subset <code>W</code>, re-row-standardized).</p>
</li>
<li>
<p><strong>Islands.</strong> An island is an included row (mask nonzero, every value finite) with no active slot.
The rule looks at out-links only; for symmetric weights it equals the old in-or-out rule.
<code>islands: 'exclude'</code> (default, compile-time) removes islands from <code>n</code>, the moments, <code>S0</code>, <code>S1</code>,
<code>S2</code> and from the neighbors of other rows, in one pass with no cascade (a row whose only neighbors
were islands keeps its place in <code>n</code> and adds no weight). <code>islands: 'keep'</code> is esda's convention.
The summary <code>islandCount</code> reports the islands under either policy. esda parity needs <code>'keep'</code>.</p>
</li>
<li>
<p><strong>Incomplete weights.</strong> A nonzero <code>weights.status.overflow</code> or <code>weights.status.candidateOverflow</code>,
or a supplied <code>weights.status.complete</code> equal to zero, makes the weight sums, mean, variance
and every statistic block (including analytic p-values) NaN. Population, island and black
counts remain available. In this case, <code>output.joinCounts</code> holds 0 to indicate the counts
are unavailable. Display consumers must check all
supplied loss diagnostics. Unavailable means or lags have no quadrant, and join counts are
unavailable until recovery.
This applies to packed and chunked weights in both <code>mode: 'tiled'</code> and
<code>mode: 'reference'</code>, even when no output status is requested. Pass the producer's <code>outputWeights</code>
directly so its loss flags and certificate travel with the CSR buffers.
Observed joins use up to one fractional digit: asymmetric weights can produce half joins.
The showcase tooltip reads the published join class (the no-class sentinel means no data),
and the quadrant legend counts unavailable rows separately from its reported island total.</p>
</li>
<li>
<p><strong>Loss diagnostics.</strong> Optional <code>output.status.overflow</code> and <code>output.status.candidateOverflow</code>
forward the producer's flags separately as 0 or 1. Overflow reports final capacity loss.
Candidate overflow reports intermediate loss. Contiguity pair-only loss reports <code>[0, 1]</code>,
even if the final slots are ample. Optional <code>output.status.inputIncomplete</code> is one when a
supplied input certificate is zero. Each of these diagnostics is zero when its corresponding
input field is absent. The writable status fields are <code>overflow</code>, <code>candidateOverflow</code>,
<code>inputIncomplete</code> and <code>invalidCount</code>, each a one-row uint32 view. Supplying
another writable field, such as <code>output.status.complete</code>, throws during construction.</p>
<p><code>GPUGlobalSpatialStatistics</code> accepts a certificate on packed weights or on the root
<code>weights.status</code> of chunked weights. Both modes reject child-chunk certificates. The
diagnostics are overwritten on every submission. With both overflow flags clear, a root
certificate changing from zero to one clears <code>inputIncomplete</code> and lets inference resume
wherever the statistic is defined. Increasing final output capacity cannot recover dropped
candidates.
Bind <code>weights.status.overflow</code>, <code>candidateOverflow</code> and <code>complete</code> as one-row uint32 views.
A view can select a word in a larger buffer. A supplied <code>requiredCount</code> needs the
producer's final overflow flag covering those slots. For chunked
weights, supply the producer's aggregate final overflow at the root. Verify completeness before
omitting <code>converged</code>, <code>iterationLimitReached</code> or <code>unresolvedCount</code> and passing the CSR.</p>
<p>For <code>GPULocalMoran</code>, a <code>requiredCount</code> above retained CSR slots (the terminal offset), a supplied
<code>count</code>, or capacity also makes spatial statistics unavailable. Child terminal offsets are
summed for a chunk-root requirement. Its output <code>overflow</code> includes this count-proven final
truncation; <code>candidateOverflow</code> keeps the input candidate-loss meaning. Count views are captured,
validated and checked for graph ownership before nodes are allocated.</p>
</li>
<li>
<p><strong>Chunk status.</strong> Loss flags must be aggregated on outer <code>weights.status</code>. Local Moran,
hot-spot, local Geary and both global modes reject loss flags on individual CSR chunks at
construction, even if the outer port is also present, rather than silently ignore them.</p>
</li>
<li>
<p><code>analyticAlternative: 'two-sided' | 'greater' | 'lesser'</code> selects the normal tail.
Analytic tests accept those three tails.
<code>getInferenceMetadata()</code> returns a <code>GPUInferenceMetadata</code> for a legend. Under non-Gaussian
data prefer the randomization fields.</p>
</li>
</ul>
<p>When every off-diagonal symmetric pair weight <code>(w_ij + w_ji)/2</code> has the same positive value,
Geary's C is identically 1 under every permutation. Its normality and randomization variances
are exactly 0; z-scores and p-values are undefined (NaN). Both modes determine this from the
effective pair weights, retaining addition-rounding errors, rather than rounded moment equalities.
On a complete symmetric support, variance uses deviations from a common pair weight, divided by
<code>S0</code> before squaring. This preserves tiny positive variances near invariance even when all weights
are rescaled: nine rows <code>0..8</code>, unit off-diagonal weights except <code>w_01 = 1 + 2^-23</code>, have
randomization variance <code>3.0702463789201337e-18</code> and z <code>-0.8819171037</code>, including when every weight is
multiplied by <code>2^-60</code>. Inference always uses centered <code>C-1</code> arithmetic. The published C is <code>1 + (C-1)</code>
when <code>|C-1| &#x3C; 1/2</code>, so uniform complete weights give exactly 1, and otherwise its direct nonnegative
quadratic numerator: labels <code>[0,0,1,1]</code>, <code>w_01 = w_10 = 1</code> and every other off-diagonal weight
<code>2^-60</code> give positive C approximately <code>5.204170427930421e-18</code>. This pass does not depend on the
ordinary float32 ratio: labels <code>[1,1,1,1+2^-23]</code> with complete weights <code>2^-112</code> (<code>w_01</code> doubled)
give C <code>12/13</code>, randomization variance <code>1/169</code> and z <code>-1</code>.
These pair passes add per-chunk scratch arrays and a quadratic chunk-pair dispatch term;
the constructor's command-node budget includes them.</p>
<p>The summary block reports <code>n</code>, <code>S0</code>, <code>S1</code>, <code>S2</code>, the mean, the variance, the black count and the
island count. <code>n</code> is counted in <code>u32</code> and the mean gets a second-pass correction
(<code>mean += sum(x - mean) / n</code>), so a large offset does not bias the variance; the row count must be
at most 4,294,963,199 for scalable routes, with device binding limits and exact uint32 counts.
The statistics do not change when the values are multiplied by a constant, so the values are divided
by a power of two near their mean magnitude before the moment sums (an exact operation; only the
reported mean and variance are scaled back) and the weights enter the variances as <code>S1 / S0^2</code> and
<code>S2 / S0^2</code>. Large data therefore keeps its inference: 40,000 values near 300,000, a standard
deviation of 5e7, or 1.2e7 rows with 60 neighbors no longer overflow float32 in the General G,
Moran or Geary variances.
<code>w_ji</code> comes from a binary search of row <code>j</code>. Column sums come from a deterministic transpose: a
stable sort of slots by neighbor. Per-row partials are reduced by fixed-shape workgroup trees, and
join counts by u32 atomics. Results are bitwise reproducible, and values, weights and the mask
change per frame without a rebuild. Inference is NaN when <code>n &#x3C; 4</code>, <code>S0 = 0</code>, or the values are
constant (G reports zero variance for positive constant values, with NaN z/p). Constant values give NaN Moran's I and Geary's C: the centering corrects the f32 mean
quotient with one <code>fma</code> remainder step, so constant data centers to exactly 0 on every adapter.
<code>E[I]</code> and <code>E[C]</code> are NaN below two rows (join counts of an empty input stay 0).</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUGlobalSpatialStatistics */}</p>
<p><a href="/luma-contributors/fn/global-spatial-statistics">View Global autocorrelation (datum)</a></p>
<p><a href="/luma-contributors/fn/global-spatial-statistics">View Global autocorrelation (formula)</a></p>
<p><a href="/luma-contributors/fn/global-spatial-statistics">View Global autocorrelation (kernel)</a></p>
<p><a href="/luma-contributors/fn/global-spatial-statistics">View Global autocorrelation (graph)</a></p>
<h3 id="gpuhotspotanalysis-and-gpulocalmoran"><code>GPUHotSpotAnalysis</code> and <code>GPULocalMoran</code></h3>
<p><code>GPULocalMoran</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive
uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPUHotSpotAnalysis</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings.
Additive uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPUHotSpotAnalysis</code>, <code>GPULocalMoran</code> and <code>GPULocalGeary</code> accept optional uint32 scalars
<code>output.status.invalidCount</code>, <code>output.status.overflow</code> and <code>output.status.candidateOverflow</code>.
Construction captures these destinations and rejects any other defined field in <code>output.status</code>,
including <code>complete</code>.
<code>invalidCount</code> counts selected input rows with nonfinite values; masked rows, islands and
undefined analytic tests do not count. <code>overflow</code> and <code>candidateOverflow</code> forward the producer's
corresponding final-capacity and intermediate-loss flags as 0 or 1. Moran's <code>overflow</code> also includes
loss detected by comparing required and retained counts. All requested status scalars are
overwritten on every encoding, independently of multiple-testing correction.</p>
<p>All three reject producer <code>complete</code>, <code>iterationLimitReached</code>, <code>unresolvedCount</code> and <code>converged</code>
views on packed weights, at the root of chunked weights and within individual chunks.
For hot spot and Local Geary, a supplied <code>requiredCount</code> requires the producer's final <code>overflow</code>
covering those slots. For chunked weights, supply the aggregate final <code>overflow</code> at the root.</p>
<p><code>GPUHotSpotAnalysis.selfWeight</code> accepts a numeric default or a packed float32 view from
<code>getGPUHotSpotAnalysisParameterValues</code> hosted in a <code>GPUParameterBuffer</code>. Updating that buffer
between encodings switches between Gi (<code>0</code>) and Gi* (positive), or changes the focal weight,
without rebuilding the graph. Numeric defaults and the packer reject positive weights that
round below the smallest normal float32 (<code>2^-126</code>), preventing underflow or GPU flushing from
silently changing Gi* to Gi. Exactly zero remains valid for Gi.
The existing <code>parameters</code> view still controls fixed moments;
its layout and the fixed confidence bins are unchanged.</p>
<p><code>minimumNeighbors</code> defaults to <strong>1</strong> for both hot spots and local Moran. An island never gets a
hot-spot z-score solely from its own value, including with a positive <code>selfWeight</code>.</p>
<p>Score tract values against neighbouring values with local Moran’s I, analytic conditional-randomisation z-scores, and corrected significance.</p>
<p><a href="/luma-contributors/fn/local-morans-i">View Local Moran's I (result)</a></p>
<p><code>GPUHotSpotAnalysis</code>: Score each tract with Getis-Ord Gi* from binary queen weights, returning z-scores, 90, 95 and 99% confidence bins and corrected p-values.</p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-gi-star">View Hot spots (Getis-Ord Gi*) (result)</a></p>
<p>Local spatial autocorrelation on caller-supplied square <code>weights</code>. Rows count when their <code>mask</code> is
nonzero and their value is finite; excluded rows are neither foci nor neighbors. <code>n</code>, the mean <code>X</code>
and the population standard deviation <code>S</code> are taken over the analysis rows (see islands below), or
from per-frame <code>fixedMoments</code>. The mean gets a second-pass correction (<code>mean += sum(x - mean) / n</code>),
and the centered values are the stored first-pass deviations minus the mean of those deviations (one
scheme with <code>GPUGlobalSpatialStatistics</code>, the permutation tests and <code>GPUEmergingHotSpots</code>), so a large
offset biases neither the variance nor the z-scores; <code>n</code> is counted in <code>u32</code>. Sums run in slot order
with fixed-order reductions, so outputs are bitwise reproducible. Analytic p-values are never exactly
0: they are floored at the smallest normal float32 (1.17549435e-38), the same rule in the global,
local, hot-spot and emerging-hot-spot statistics.</p>
<p>Fixed moments pin the population count, mean and variance. Changing the mask can still change
active neighbors, re-standardized weights and local z-scores. Counts through 2^24 use the legacy
count word; larger counts through uint32 maximum use the packer's exact high/low 16-bit words.
<code>globalCounts</code> preserves that exact count; the float32 <code>globalStatistics</code> count is rounded.
Significance must remain strictly between zero and one after float32 packing, in both the
declarative parameter schema and the public packer.</p>
<p>For computed moments, Moran and Gi also detect a constant leave-one-out population using exact
extrema multiplicities. Such a conditional null has undefined z and p even when subtracting its
variance from the global moments leaves positive rounding noise. The local Moran statistic stays
defined. This donor check is disabled for external fixed moments, whose full population is unavailable.
Conditional inference is also undefined when equal effective weights cover every donor: its lag
is invariant even when the donors differ. CPU references count selected extrema and their
multiplicities once, so leave-one-out constant checks preserve linear sparse-graph traversal.</p>
<p>These contributors capture construction settings and port maps once. To change resident inputs
between submissions, write their buffer contents; replacing a caller's props, weights metadata or
output map does not change an existing contributor. Build a new contributor for those changes.</p>
<p>Shared semantics (also <code>GPULocalGeary</code>):</p>
<ul>
<li>
<p><strong>Inputs and outputs.</strong> <code>values</code> is <code>float32</code> or <code>uint32</code> (counts are converted to f32 by one
node, exact below 2^24), so the <code>uint32</code> counts of a points-in-polygons aggregation chain without a
cast. Every caller-owned result view lives in one <code>output</code> bag (<code>GPUHotSpotAnalysisOutput</code>,
<code>GPULocalMoranOutput</code>, <code>GPULocalGearyOutput</code>); the CPU settings type is
<code>GPUSpatialAutocorrelationSettings</code>.</p>
</li>
<li>
<p><strong>Neighbors.</strong> A neighbor is a slot with a positive weight that points at another included row.
Zero-weight slots, the focal row's own slot and out-of-range IDs are not neighbors: they are not
counted in <code>neighborCounts</code> or <code>minimumNeighbors</code>. If either <code>weights.status.overflow</code> or
<code>weights.status.candidateOverflow</code> is nonzero, the weights are incomplete. Floating statistic
and inference outputs (including raw and adjusted p-values) are NaN, and significance classes
(<code>quadrants</code> or <code>bins</code>) are 0. This also suppresses ungated Moran quadrants. The statistic's
own optional status forwards both producer flags. <code>neighborCounts</code> is 0 for every row during
loss, meaning unavailable, not that the retained CSR has no neighbors. Population/island counts
retain their meanings; <code>invalidCount</code> still counts nonfinite input values rather than
incomplete neighborhoods. When loss clears, active-neighbor counts are recomputed normally.</p>
</li>
<li>
<p><strong>Re-standardization.</strong> Weights are used as given, except when <code>weights.information.transform</code> is
<code>'row'</code>: then each row's weights are divided by their sum over the active neighbors, so masked or
missing neighbors drop out and the row still sums to 1 (esda on the subset <code>W</code>, re-row-standardized,
not a lag that shrinks toward 0). Without masking this changes nothing beyond rounding. Weights
with no declared transform are never rescaled.</p>
</li>
<li>
<p><strong>Islands.</strong> An island is an included row with no neighbor among the included rows.
<code>islands: 'exclude'</code> (default, compile-time) removes islands from <code>n</code>, the mean and the variance and
writes NaN for every output. <code>islands: 'keep'</code> is the esda convention: islands stay in the moments;
their local statistic is the formula value (local I and the spatial lag are 0, local Geary is 0),
and z and p are NaN because they are not tested. The decision is one pass with no cascade: a row
whose only neighbors were islands has no neighbor among the analysis rows, gets NaN, and stays in
<code>n</code>. <code>globalStatistics</code> is <code>[n, mean, variance, sd, islandCount]</code> under either policy. esda
parity specs use <code>'keep'</code>.</p>
</li>
<li>
<p><strong><code>minimumNeighbors</code></strong> (default 1, compile-time integer). Rows with fewer neighbors get NaN z and p
and bin or quadrant 0; the moments are unchanged. The default only rejects rows without a
neighbor, since no row can have a z-score from its own value. Esri recommends at least 8
neighbors for Gi* (pass <code>minimumNeighbors: 8</code>); the normal approximation of local Moran is poor
below about 4.</p>
</li>
<li>
<p><strong><code>multipleTesting</code></strong> (<code>'none'</code> default, <code>'bonferroni'</code>, <code>'holm'</code>, <code>'benjamini-hochberg'</code>,
<code>'benjamini-yekutieli'</code>, compile-time) adjusts the two-sided p-values through
<code>GPUMultipleTestingAdjustment</code>; the family is every row with a defined z-score, independent of any
viewport. The optional <code>output.adjustedPValues</code> holds the adjusted values (equal to <code>pValues</code> for
<code>'none'</code>).
<code>getInferenceMetadata(settings)</code> takes the same <code>GPUSpatialAutocorrelationSettings</code> that are packed
into <code>parameters</code> (validated identically) and returns a <code>GPUInferenceMetadata</code> (two-sided,
analytic, the method, the significance level, the tested-rows definition) for building a legend.</p>
</li>
<li>
<p><strong>Legend contract.</strong> Bins and quadrants mean the same thing for every correction method. A Gi*
bin of level <code>L</code> means the adjusted p-value (the plain p-value for <code>'none'</code>) is at most <code>0.10</code>,
<code>0.05</code> or <code>0.01</code> for <code>L = 1, 2, 3</code>, and the sign is the sign of z. A local Moran quadrant is the
sign pair of the centered value and the lag, reported only where the adjusted p-value is at most
<code>significanceLevel</code>. With <code>'none'</code>, Gi* bins use the critical values <code>1.645, 1.960, 2.576</code>,
which is the same rule.</p>
</li>
<li>
<p><code>GPUHotSpotAnalysis</code> writes the Getis-Ord Gi* z-score per row for arbitrary weights:
<code>z_i = sum_j w_ij (x_j - X) / (S sqrt((n S1_i - W_i^2) / (n - 1)))</code>, with <code>W_i = sum_j w_ij</code> and
<code>S1_i = sum_j w_ij^2</code>. The focal row enters through <code>selfWeight</code> (default 1,
classic Gi*), never through the matrix; a row's own value alone never produces a z-score. The
z-score is unchanged when every value is shifted by a constant. It equals esda's
<code>G_Local(star=True)</code> analytic <code>Zs</code> for positive data (esda normalizes by the sum of values, which
flips the sign when the mean is negative). <code>selfWeight: 0</code> is the exact Ord-Getis Gi (esda
<code>G_Local(star=False)</code>), which standardizes with the mean and variance of the <code>n - 1</code> other
observations: <code>z_i = (sum_j w_ij x_j - W_i mu_i) / (s_i sqrt(((n - 1) S1_i - W_i^2) / (n - 2)))</code>.
With row-standardized weights <code>selfWeight: 1</code> weighs the focal row as much as all its neighbors,
so prefer <code>0</code> there. Optional outputs: the two-sided p-value, the adjusted p-value, the neighbor
count (the focal row not included) and a <code>sint32</code> confidence bin in <code>-3..3</code> (99/95/90% hot or cold).</p>
</li>
<li>
<p><code>GPULocalMoran</code> writes the z-score of local Moran's I with the analytic moments of conditional
randomization, the null esda's permutation test samples: <code>E[L_i] = W_i mu</code>,
<code>Var[L_i] = sigma^2 (N S1_i - W_i^2) / (N - 1)</code> over the other <code>N = n - 1</code> rows. Optional outputs
are <code>localI</code> (<code>(n - 1) c_i L_i / sum c^2</code>, esda's <code>Is</code>; NaN when the values are constant, 0 for
kept islands), the spatial lag <code>L_i = sum_j w_ij c_j</code>,
the p-value, the adjusted p-value, the neighbor count and the esda quadrant code (1 HH, 2 LH, 3 LL,
4 HL; 0 when not significant at the per-frame <code>significanceLevel</code>).
<code>quadrantGating</code> (<code>'analytic'</code> default or <code>'none'</code>, compile-time) chooses what <code>quadrants</code> holds. With
<code>'analytic'</code> it is nonzero only where the analytic p-value (adjusted when <code>multipleTesting</code> is set) is
significant. With <code>'none'</code> it
is the ungated quadrant from the signs of the centered value and the spatial lag, for every included
row with a nonzero centered value and lag, and 0 otherwise, so another test can gate it, for example the
<code>significant</code> mask of <code>GPULocalPermutationTest</code> (esda's <code>q</code> with <code>p_sim</code>). <code>zScores</code> and <code>pValues</code> do
not change. <code>'none'</code> cannot be combined with <code>multipleTesting</code> (the constructor throws).
Local Moran significance does not depend on <code>|c_i|</code>: a row near the mean can be significant.</p>
</li>
</ul>
<p>Checked against esda 2.10 on 200 points with 6-nearest-neighbor weights: <code>localI</code> matches <code>Is</code> to
3e-7, the z-score tracks esda's 99,999-permutation <code>z_sim</code> (correlation 0.999997, largest gap 0.03),
and Gi* matches <code>Zs</code> to 1e-7. A 60-row fixture with an island and masked rows pins <code>G_Local</code> (star
and non-star), <code>Moran_Local</code>, <code>Geary_Local</code> and the statsmodels adjustments for <code>islands: 'keep'</code>,
<code>'exclude'</code> and the re-standardized masked case.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNeighborSearch, GPUHotSpotAnalysis, GPULocalMoran,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUNeighborSearchParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNeighborSearchProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUHotSpotAnalysisProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalMoranProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> searchInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNeighborSearchProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> searchParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUHotSpotAnalysisProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> giZ</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUHotSpotAnalysisProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zScores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> giP</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUHotSpotAnalysisProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bins</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUHotSpotAnalysisProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bins'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moranI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'localI'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moranZ</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zScores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moranP</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quadrants</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quadrants'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> readbackBuffers</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">giZ</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">giP</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">moranI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">moranZ</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">moranP</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitAndRequireComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> search</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNeighborSearch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">searchInputs, mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'radius'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: searchParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(search);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUHotSpotAnalysis</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: search.outputWeights, values, parameters,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {zScores: giZ, bins, pValues: giP}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalMoran</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: search.outputWeights, values, parameters,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {localI: moranI, zScores: moranZ, pValues: moranP, quadrants}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">searchParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNeighborSearchParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'radius'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bounds, searchRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitAndRequireComplete</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Application submits and checks both search loss flags.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">buffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">view</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(view.byteOffset, view.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, bytes.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> gi</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {z: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(readbackBuffers.giZ, giZ), p: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(readbackBuffers.giP, giP)};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moran</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  I: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(readbackBuffers.moranI, moranI),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  z: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(readbackBuffers.moranZ, moranZ),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  p: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readFloat32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(readbackBuffers.moranP, moranP)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({giZ: gi.z[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], giP: gi.p[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], moranI: moran.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">I</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], moranZ: moran.z[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], moranP: moran.p[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span></code></pre>
<p>Pass the producer's <code>outputWeights</code> directly. Rebuilding a weights object from only its CSR buffers
drops the search's completeness signals. For a line of four points spaced one unit apart, radius
1.1 requires six directed neighbor slots: capacity one reports overflow and suppresses Moran
inference; capacity six permits the defined tests. After candidate loss, even ample final capacity
must leave inference unavailable until the producer reports a complete neighborhood.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUHotSpotAnalysis <em>/}
{/</em> lens:GPULocalMoran */}</p>
<p><code>GPULocalMoran</code>:</p>
<p><a href="/luma-contributors/fn/local-morans-i">View Local Moran's I (datum)</a></p>
<p><a href="/luma-contributors/fn/local-morans-i">View Local Moran's I (formula)</a></p>
<p><a href="/luma-contributors/fn/local-morans-i">View Local Moran's I (kernel)</a></p>
<p><a href="/luma-contributors/fn/local-morans-i">View Local Moran's I (graph)</a></p>
<p><code>GPUHotSpotAnalysis</code>:</p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-gi-star">View Hot spots (Getis-Ord Gi*) (datum)</a></p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-gi-star">View Hot spots (Getis-Ord Gi*) (formula)</a></p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-gi-star">View Hot spots (Getis-Ord Gi*) (kernel)</a></p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-gi-star">View Hot spots (Getis-Ord Gi*) (graph)</a></p>
<p>{/* parameters: GPUHotSpotAnalysis generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuhotspotanalysis-parameters"><code>GPUHotSpotAnalysis</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUHotSpotAnalysis</code>.</p>
<ul>
<li>Packer: <code>getGPUHotSpotAnalysisParameterValues(settings?)</code>, writes <code>GPU_HOT_SPOT_ANALYSIS_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
<li>Packer: <code>getGPUSpatialAutocorrelationParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUHotSpotAnalysisParameterValues</code>:</p>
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
<td>Non-negative focal weight. Zero selects Gi, a positive value selects Gi*. Positive weights must round to a normal float32 (at least 2^-126); smaller values are rejected rather than silently switching statistics. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUSpatialAutocorrelationParameterValues</code>:</p>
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
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided significance level of <code>GPULocalMoran</code> quadrants, in <code>(0, 1)</code>, applied to the adjusted p-value when <code>multipleTesting</code> is set. Defaults to <code>0.05</code>. <code>GPUHotSpotAnalysis</code> ignores it and always reports 90/95/99% bins.</td>
</tr>
<tr>
<td><code>fixedMoments</code> (optional)</td>
<td><code>GPUSpatialAutocorrelationFixedMoments</code></td>
<td>Optional moments that replace the moments of the current rows.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPULocalMoran generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulocalmoran-parameters"><code>GPULocalMoran</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalMoran</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialAutocorrelationParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialAutocorrelationParameterValues</code>:</p>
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
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided significance level of <code>GPULocalMoran</code> quadrants, in <code>(0, 1)</code>, applied to the adjusted p-value when <code>multipleTesting</code> is set. Defaults to <code>0.05</code>. <code>GPUHotSpotAnalysis</code> ignores it and always reports 90/95/99% bins.</td>
</tr>
<tr>
<td><code>fixedMoments</code> (optional)</td>
<td><code>GPUSpatialAutocorrelationFixedMoments</code></td>
<td>Optional moments that replace the moments of the current rows.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocalgeary"><code>GPULocalGeary</code></h3>
<p>Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive uint32 count outputs
preserve exact populations; float32 statistics remain rounded.</p>
<p>Measure how much each tract differs from its neighbours with local Geary c, where small values mean similar surroundings.</p>
<p><a href="/luma-contributors/fn/local-gearys-c">View Local Geary's C (result)</a></p>
<p>Neighbor, row re-standardization and <code>islands</code> semantics follow <code>GPULocalMoran</code>. The output is
<code>output.statistic</code>; the parameters and the permutation adapter are described under
Additional spatial statistics below.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPULocalGeary */}</p>
<p><a href="/luma-contributors/fn/local-gearys-c">View Local Geary's C (datum)</a></p>
<p><a href="/luma-contributors/fn/local-gearys-c">View Local Geary's C (formula)</a></p>
<p><a href="/luma-contributors/fn/local-gearys-c">View Local Geary's C (kernel)</a></p>
<p><a href="/luma-contributors/fn/local-gearys-c">View Local Geary's C (graph)</a></p>
<h3 id="gpulocalspatialheteroscedasticity"><code>GPULocalSpatialHeteroscedasticity</code></h3>
<p>Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive uint32 count outputs
preserve exact populations; float32 statistics remain rounded.</p>
<p>Descriptive LOSH divides each row's weighted neighbor residual power by the study-wide mean
residual power. Positive usable neighbors are normalized within each row. Masked rows, nonfinite
values and islands have no residual; an all-zero or absent residual field leaves the statistic
undefined. The per-row <code>output.status</code> codes remain <code>0</code> defined, <code>1</code> excluded, <code>2</code> undefined and
<code>3</code> incomplete weights.</p>
<p>When the focus and every eligible neighbor have the same finite value, their residual is exactly
zero for either power. This avoids turning GPU weighted-mean division error into a normalized
LOSH pattern. Such zero residuals still count in <code>residualCount</code>; an entirely zero residual field
has undefined statistics and normalized residuals (NaN), with per-row status 2 for eligible rows.
Residuals accumulate weighted differences from the focus before division, so a focus equal to
the mean of unequal neighbors also retains zero when balanced differences cancel. Addition and
product rounding errors are retained using integer-significand helpers, so the four-neighbor
sum <code>1 + float32(.1) - 1 - float32(.1)</code> does not leave a false residual. Subnormal rounding-error
terms remain subject to the helpers' documented float32 limits.</p>
<p>Either upstream overflow or candidateOverflow (including a flag on an individual chunk) makes
all LOSH statistics and normalized residuals NaN, every per-row status INCOMPLETE, and residualCount
zero. The same compiled graph recovers after both input loss causes clear. The local-variability
recipe therefore suppresses LOSH consistently with its Moran stage.</p>
<p>The global mean uses parallel maximum, count and sum reductions. Residuals are divided by their
maximum before summation, so a finite mean does not overflow merely because its unscaled total
would overflow. Exponent-scaled quotients avoid underflow of a large divisor's reciprocal;
the mean is reconstructed from a bounded mantissa and two finite power-of-two scales.
No invocation scans all rows to form the mean. Float32 results may differ from
the former running mean through reduction order.</p>
<p>Per-frame <code>residualPower</code> accepts a packed float32 view from
<code>getGPULocalSpatialHeteroscedasticityParameterValues</code> hosted in a <code>GPUParameterBuffer</code>; write
<code>1</code> or <code>2</code> between encodings to switch absolute deviations and squared deviations. Numeric
powers remain supported as uploaded defaults. View shapes, optional outputs and chunk topology
are compile-time. The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/losh-residual-permutation">conditional residual inference</a> wrapper
accepts the same parameter view.</p>
<p>{/* parameters: GPULocalSpatialHeteroscedasticity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulocalspatialheteroscedasticity-parameters"><code>GPULocalSpatialHeteroscedasticity</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalSpatialHeteroscedasticity</code>.</p>
<ul>
<li>Packer: <code>getGPULocalSpatialHeteroscedasticityParameterValues(settings?)</code>, writes <code>GPU_LOCAL_SPATIAL_HETEROSCEDASTICITY_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULocalSpatialHeteroscedasticityParameterValues</code>:</p>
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
<td><code>residualPower</code> (optional)</td>
<td><code>2 | 1</code></td>
<td>Absolute-deviation power: 1 for absolute deviation, 2 for variance. Defaults to 2.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumultivariatelocalgearypermutationtest"><code>GPUMultivariateLocalGearyPermutationTest</code></h3>
<p>Conditional randomization tests multivariate local Geary statistics over complete, unmasked
rows. Islands and incomplete rows remain untested; incomplete weights invalidate inference.
Both outer and chunk-local <code>overflow</code> and <code>candidateOverflow</code> flags suppress the statistic,
p-values and retained simulations with NaN and classes with <code>0xffffffff</code>; clearing the flags
restores the same graph. Included islands remain in the population moments and donor pool.
<code>correction: 'bonferroni'</code> counts all complete rows, including islands, while <code>multipleTesting</code>
uses only rows with a finite p-value. Equal-tail inference includes ties in both tails; the
legacy <code>esda-min-tail</code> uses the strict complement <code>P - upper</code>, so an all-tied conditional
distribution has p-value <code>1 / (P + 1)</code>. A significant value equal to the simulated mean receives
class 2 under the existing direction convention.
Direction uses mean simulated-minus-observed differences, with tied draws contributing exact zero;
ten draws all equal to 4 therefore retain class 2 and legacy p-value 1/11.</p>
<p>The descriptive <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#local-variability"><code>GPUMultivariateLocalGeary</code></a>
can write <code>output.includedCount</code>, the uint32 size of the joint complete-case population, including islands.</p>
<p>Both descriptive modes and both inference strategies center columns on a finite eligible reference
observation in a separate stored pass before their running moment updates. This preserves population
variance for representable translations close to a float32 spacing. Observed and simulated
distances use differences of original values divided by the column deviation; they never subtract
two stored standardized donors, which could merge distinct small observations far from the reference.
The inference constructor exposes <code>estimatedCommandNodeCount</code>, including each chunk's observed
row tiles and row-by-permutation simulation tiles, setup/reductions, loss folding and correction, and rejects an
estimate above 32,768 before scratch allocation. Smaller tiles can increase this graph cost.</p>
<p>Numeric significance must remain strictly between zero and one after float32 packing. Tiled
inference does not retain the simulation matrix: omit <code>output.simulations</code>, or use <code>strategy: 'exact'</code> within its 256-row and 4096-permutation limits to retain every draw.</p>
<p>Both strategies accept <code>seed</code> as a nonnegative safe integer or exactly two uint32 Philox key
words. Defaults are seed <code>[0,0]</code>, 999 fixed draws, significance level .05 and inclusive equal
tails. Set <code>permutationCount</code> and <code>significanceLevel</code> to change the defaults. The optional
resident uint32 <code>parameters</code> view overrides numeric seed and
threshold defaults; its three words are <code>[seedLow, seedHigh, float32 bits of significanceLevel]</code>.
It contains no active draw count: draws are fixed at construction. Use the packer for each
frame's settings. On the fixed route <code>getInferenceMetadata()</code> decodes captured words and an
optional argument cannot override inference. With resident parameters, pass actual current
settings or packed Uint32Array words to <code>getInferenceMetadata(...)</code>; omission throws.</p>
<p><code>pseudoPValues</code> contains the raw values. <code>adjustedPValues</code> contains the values after correction
and equals the raw output when correction is disabled. <code>family: 'tested'|'complete'</code> controls
whether an included island contributes to Bonferroni's denominator. An explicit family requires
Bonferroni; other corrections or none reject it. Omitted family defaults to complete for
<code>correction:'bonferroni'</code>, tested for <code>multipleTesting:'bonferroni'</code>. Untested observation rows
have NaN p-values.</p>
<p>Values, mask, CSR contents and parameter contents are per-frame. View shapes, variable count,
maximum permutations, strategy, tile sizes, maximum neighbors, tail convention, correction choice
and optional outputs stay compile-time. The tiled simulation stages the parameter words beside
the valid-row count to keep each kernel within eight storage-buffer bindings. The conditional
randomization, tie handling and multiple-testing formulas are unchanged.</p>
<p>{/* parameters: GPUMultivariateLocalGearyPermutationTest generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumultivariatelocalgearypermutationtest-parameters"><code>GPUMultivariateLocalGearyPermutationTest</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMultivariateLocalGearyPermutationTest</code>.</p>
<ul>
<li>Packer: <code>getGPUMultivariateLocalGearyPermutationTestParameterValues(settings?)</code>, writes <code>GPU_MULTIVARIATE_LOCAL_GEARY_PERMUTATION_TEST_PARAMETER_LENGTH</code> (3) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMultivariateLocalGearyPermutationTestParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number | readonly [number, number]</code></td>
<td>Nonnegative safe-integer seed or two uint32 Philox words, preserving every high bit. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Significance threshold in (0, 1), compared as float32. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>permutationCount</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed number of draws, resolved at construction, not a per-frame parameter. Defaults to 999.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuassuncaoreisstandardization"><code>GPUAssuncaoReisStandardization</code></h3>
<p>Standardize each tract's rate against the pooled rate and Poisson noise, turning event counts and populations into one z-score per tract.</p>
<p><a href="/luma-contributors/fn/assuncao-reis-standardization">View Assuncao-Reis rates (result)</a></p>
<p>Empirical-Bayes standardized rates of Assuncao and Reis (1999), the transformation behind
<code>esda.Moran_Rate</code> and <code>esda.Moran_Local_Rate</code>. It writes one standardized value per row and no
spatial statistic; Moran statistics of rate data come from composing it with the existing nodes.
Lives in <code>spatial-autocorrelation/gpu-rate-standardization</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUAssuncaoReisStandardization, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAssuncaoReisStandardizationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> events</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'events'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'populations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standardizedRates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'standardizedRates'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'statistics'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'invalidCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standardization</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAssuncaoReisStandardization</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  events, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 or uint32 view (counts are converted to f32, exact below 2^24)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  populations, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 or uint32 view, population at risk</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    standardizedRates, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 view, NaN for rows outside the analysis</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    statistics, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, [n, b, s2, a, totalPopulation]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {invalidCount} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32 scalar</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>Definition (identical to <code>esda.smoothing.assuncao_rate</code>), over the <code>m</code> valid rows with rates
<code>p_i = e_i / n_i</code>: <code>b = sum e / sum n</code>, <code>s2 = sum n_i (p_i - b)^2 / sum n</code>,
<code>a = s2 - b / (sum n / m)</code>, <code>v_i = a + b / n_i</code> (replaced by <code>b / n_i</code> where <code>v_i &#x3C; 0</code>), and
<code>z_i = (p_i - b) / sqrt(v_i)</code>.</p>
<ul>
<li><strong>Negative prior variance.</strong> <code>a</code> is negative when the rates vary less than Poisson noise predicts.
esda does not clamp <code>a</code>: it keeps the negative <code>a</code> wherever <code>v_i</code> stays non-negative and falls
back to the pure Poisson variance <code>b / n_i</code> only for rows where <code>v_i &#x3C; 0</code> (large populations,
where <code>b / n_i</code> is smallest). This node does the
same, for parity, and <code>statistics[3]</code> reports the unclamped <code>a</code>. The EB smoothing in
<code>rate-smoothing</code> clamps the prior variance at zero instead (a different, also standard
convention for shrinkage); the two are not meant to agree when <code>a &#x3C; 0</code>.</li>
<li><strong>Missing rows.</strong> A row is valid when it is unmasked, its events are finite and non-negative, and
its population is finite and positive. Other rows write NaN, are excluded from <code>b</code>, <code>s2</code>, <code>m</code>
and the mean population, and are excluded by the downstream statistic. <code>output.status.invalidCount</code>
counts the unmasked rows that were rejected. Rows where <code>v_i</code> is not positive (for example <code>b = 0</code>)
write NaN, as esda's 0 / 0 does.</li>
<li><strong>Precision.</strong> <code>m</code> is a u32; sums are fixed-order two-level workgroup trees (no float atomics,
bitwise reproducible); <code>b</code> gets a second-pass correction and <code>s2</code> is formed from centered
deviations. Scalable count/index bounds and device limits apply.</li>
</ul>
<p>Composition (no statistic code is duplicated):</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createTransientView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUAssuncaoReisStandardization, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAssuncaoReisStandardizationProps, GPUGlobalSpatialStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGlobalSpatialStatisticsProps, GPULocalMoran, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalMoranProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> events</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'events'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUAssuncaoReisStandardizationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'populations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zScores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zScores'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'localI'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'summary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standardizedRates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rates'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rows);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAssuncaoReisStandardization</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({events, populations, output: {standardizedRates}}));</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// EB Moran's I (esda.Moran_Rate, transformation 'r'): row-standardized weights.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGlobalSpatialStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// weights.information.transform === 'row'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: standardizedRates,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'moran'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    islands: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'keep'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// esda's convention</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {summary}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// EB local Moran (esda.Moran_Local_Rate): GPULocalMoran, or GPULocalPermutationTest('localMoran').</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalMoran</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: standardizedRates,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    islands: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'keep'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {zScores, localI}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p><code>summary[moran + statistic]</code>, <code>summary[moran + expected]</code> and <code>summary[moran + zRandomization]</code>
equal <code>Moran_Rate.I</code>, <code>.EI</code> and <code>.z_rand</code> (esda recomputes the Moran of the standardized values and
ignores the EB sampling variance); <code>localI</code> equals <code>Moran_Local_Rate.Is</code>. Row-standardized weights
are re-standardized over the active neighbors, so NaN rows drop out of the neighborhoods of the
rows that remain.</p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUAssuncaoReisStandardization */}</p>
<p><a href="/luma-contributors/fn/assuncao-reis-standardization">View Assuncao-Reis rates (datum)</a></p>
<p><a href="/luma-contributors/fn/assuncao-reis-standardization">View Assuncao-Reis rates (formula)</a></p>
<p><a href="/luma-contributors/fn/assuncao-reis-standardization">View Assuncao-Reis rates (kernel)</a></p>
<p><a href="/luma-contributors/fn/assuncao-reis-standardization">View Assuncao-Reis rates (graph)</a></p>
<h3 id="gpumultipletestingadjustment"><code>GPUMultipleTestingAdjustment</code></h3>
<p>Exact integer ranks support at most 2,147,483,648 rows, subject to published sort and device
bindings.</p>
<p>Adjust a column of per-tract p-values for multiple testing, returning corrected values that are significant when at most alpha.</p>
<p><a href="/luma-contributors/fn/multiple-testing-adjustment">View Multiple-testing adjustment (result)</a></p>
<p>Adjusts a column of per-row p-values for multiple testing on the GPU. <code>method</code> is <code>'none'</code>,
<code>'bonferroni'</code>, <code>'holm'</code>, <code>'benjamini-hochberg'</code> or <code>'benjamini-yekutieli'</code>, and
<code>output.adjustedPValues</code> holds the same numbers as statsmodels <code>multipletests</code> (<code>bonferroni</code>, <code>holm</code>, <code>fdr_bh</code>, <code>fdr_by</code>), in
<code>[0, 1]</code>. <code>getMultipleTestingAdjustedPValues</code> is the float64 CPU reference with the same semantics.</p>
<ul>
<li>
<p><strong>Permutation p-value floor.</strong> A permutation p-value is never below <code>m / (P + 1)</code> (<code>m</code> is 2 for the
<code>'two-sided'</code> default, else 1), so with <code>P = 999</code> the two-sided floor is 0.002. Then
Bonferroni and Holm cannot reject in a family of more than 25 rows at <code>alpha = 0.05</code>, and with
10,000 rows Benjamini-Hochberg can reject with 400 rows at the floor and all others at one. Nothing warns at run
time. <code>getPermutationRejectionFloor({permutationCount, alternative, rowCount, alpha, method})</code>
is the CPU helper that answers it before you run: it returns <code>pValueFloor</code>, <code>canReject</code>,
<code>minimumRowsAtFloor</code> (Infinity when <code>canReject</code> is false) and, for Bonferroni and Holm,
<code>maximumRowCount</code>. The minimum counts rows sufficient <strong>when all other p-values are one</strong>;
it is not necessary for a general family. For example, with 99 permutations and eight rows,
the two-sided floor is .02 and the helper returns four at alpha=.05 under BH. Eight attainable
p-values of .04 all adjust to .04 and reject, with zero rows at the floor.
At alpha=1 every tested row rejects because adjustments cap at one; minimumRowsAtFloor is zero
for a nonempty family (even all-one p-values reject), and maximumRowCount is then
Infinity for Bonferroni and Holm. The helper uses the supplied binary64 alpha without tolerance
slack or float32 rounding. For Benjamini-Yekutieli the floor scenario is multiplied by the harmonic sum of
<code>rowCount</code>. Near a decision boundary the budget helper resolves this comparison with rational arithmetic
or certified high-precision bounds before rounding the harmonic factor. The same predicate determines
required draws and sufficient floor occupancy. For 73 rows, 255 two-sided draws and
alpha=0.03808209987270469, it reports canReject=false, minimumRowsAtFloor=Infinity and 256 required draws;
the next representable host cutoff permits rejection with 255 draws. Raise
<code>permutationCount</code> (the floor needs <code>P + 1 >= m rowCount / alpha</code> for Bonferroni
and Holm) when <code>canReject</code> is false. The helper requires an integer <code>permutationCount</code> in
<code>[1, 2^31 - 1]</code>, an integer <code>rowCount</code> in <code>[0, 2^32 - 1]</code>, <code>alpha</code> in <code>(0, 1]</code>, and a supported
<code>alternative</code>; invalid settings throw. Sequential stopping does not change the floor.</p>
</li>
<li>
<p><strong>Family.</strong> The family is every tested row: a row whose p-value is finite and in <code>[0, 1]</code>. NaN
rows are not tested and get NaN. There is no mask prop by design: run the statistic and this node
on the full analysis set and apply a viewport or display mask only when rendering, otherwise
panning changes the family size <code>m</code> and makes the visible rows look more or less significant.</p>
</li>
<li>
<p><strong><code>minimumFamilySize</code>.</strong> <code>m = max(testedRows, minimumFamilySize)</code>; rows without a p-value count as
<code>p = 1</code>. Use it to pin <code>m</code> when the tested set can shrink (for example an analysis mask that
follows the viewport). <code>output.finiteTestCount</code> reports the number of finite probabilities in <code>[0,1]</code>;
<code>output.effectiveFamilySize</code> reports <code>m = max(finiteTestCount, minimumFamilySize)</code>, the denominator
used for correction. The two quantities are independently selectable. Each count view holds
exactly one uint32 word.
The GPU contributor accepts <code>minimumFamilySize</code> up to 2^31. The host helper
<code>getMultipleTestingAdjustedPValues</code> and CPU twin <code>computeMultipleTestingAdjustmentOnCPU</code> accept
up to 2^32 - 1. Their allocation and sorting depend only on the supplied p-value rows, including
when the logical family is larger. For Benjamini-Yekutieli the host harmonic factor uses at most
64 terms, then an Euler-Maclaurin expansion with remainder below binary64 rounding.</p>
</li>
</ul>
<p>The exported bound is <code>MAXIMUM_MULTIPLE_TESTING_EXACT_HARMONIC_TERMS = 64</code>.</p>
<ul>
<li><strong>Which method.</strong> Local statistics of neighboring rows share observations, so their p-values are
dependent. Benjamini-Hochberg only controls the false discovery rate under independence or
positive regression dependence; use <code>'benjamini-yekutieli'</code> (Benjamini-Hochberg times
<code>c(m) = sum 1/i</code>, a cost of about <code>ln m</code> in power) for controlled error under arbitrary
dependence. Holm controls the family-wise error rate and is uniformly more powerful than
Bonferroni.</li>
<li><strong>Significance.</strong> For every method a row is significant at level <code>alpha</code> exactly when
<code>adjustedPValue &#x3C;= alpha</code>, so 0.10 / 0.05 / 0.01 bins are consistent by construction. Tied
p-values get identical adjusted values.</li>
<li><strong>Cost.</strong> <code>none</code> and Bonferroni are O(n). The step procedures add a 30-bit <code>GPUSort</code> plus a
deterministic cumulative maximum (Holm) or minimum (Benjamini) scan in workgroup memory, a few
linear kernels in all. At most 2,147,483,648 rows (ranks are exact uint32 integers), within device limits; results are
independent of scheduling.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUMultipleTestingAdjustment, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMultipleTestingAdjustmentProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUMultipleTestingAdjustmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> adjustedPValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUMultipleTestingAdjustmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'adjustedPValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMultipleTestingAdjustment</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pValues, method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'benjamini-yekutieli'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {adjustedPValues}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// significant at 5%: adjustedPValues[i] &#x3C;= 0.05</span></span></code></pre>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUMultipleTestingAdjustment */}</p>
<p><a href="/luma-contributors/fn/multiple-testing-adjustment">View Multiple-testing adjustment (datum)</a></p>
<p><a href="/luma-contributors/fn/multiple-testing-adjustment">View Multiple-testing adjustment (formula)</a></p>
<p><a href="/luma-contributors/fn/multiple-testing-adjustment">View Multiple-testing adjustment (kernel)</a></p>
<p><a href="/luma-contributors/fn/multiple-testing-adjustment">View Multiple-testing adjustment (graph)</a></p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUMultipleTestingAdjustment, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMultipleTestingAdjustmentProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMultipleTestingAdjustmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload [.02, NaN].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUMultipleTestingAdjustmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'adjustedPValues'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'finiteTestCount'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'effectiveFamilySize'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMultipleTestingAdjustment</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pValues, method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bonferroni'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumFamilySize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission/readback: adjusted≈[.20,NaN], finiteTestCount=1, effectiveFamilySize=10.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Thresholding at alpha=.05 produces mask [0,0] and significantCount=0.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// method:'none' preserves [.02,NaN], counts remain 1 and 10, mask [1,0], significantCount=1.</span></span></code></pre>
<h3 id="gpurasterfalsediscoveryratemask"><code>GPURasterFalseDiscoveryRateMask</code></h3>
<p>Exact integer ranks support at most 2,147,483,648 cells, subject to sort and device binding limits.</p>
<p>Field significance of a p-value raster: adjust every tested cell for multiple testing and mask the cells that survive.</p>
<p>Run it on the p-value output of a Mann-Kendall, Welch or correlation operator so a trend map shows only
cells that remain significant after correction (Wilks 2016: testing every grid point without a
multiplicity adjustment overstates the result). It composes <code>GPUMultipleTestingAdjustment</code> on the cells
whose p-value is finite and in <code>[0, 1]</code> and whose optional <code>validity</code> is nonzero, so the family is exactly
the valid cells and is not changed by a display mask. <code>method</code> is <code>'benjamini-hochberg'</code> (default),
<code>'benjamini-yekutieli'</code> (for dependent local statistics), <code>'holm'</code> or <code>'bonferroni'</code>.</p>
<ul>
<li>
<p><code>output.significant</code> is 1 where <code>adjusted &#x3C;= alpha</code>, which is statsmodels' <code>multipletests</code> <code>reject</code>.
<code>alpha</code> is a per-frame parameter (<code>getGPURasterFalseDiscoveryRateMaskParameterValues</code>).</p>
<p>A target must contain at least one float32 word;
short targets reject before mutation and larger targets retain their trailing words.</p>
</li>
<li>
<p>Optional outputs include <code>adjustedPValues</code>, <code>finiteTestCount</code> (after the <code>validity</code> mask),
<code>effectiveFamilySize</code> (after minimum-family padding), and <code>significantCount</code> (the number of nonzero
significant-mask cells after adjustment and alpha thresholding). All raster count views are
exactly one uint32 word. A zero significance count does not imply an empty tested family. Other outputs include
<code>criticalPValue</code> (the largest raw p-value that is significant, the Benjamini-Hochberg step-up
threshold; NaN when none) and <code>histogram</code>, the counts of tested p-values over equal bins of <code>[0, 1]</code>
by the published <code>GPURasterHistogram</code>. A histogram that is flat means no signal; a spike near zero
means there is some.</p>
</li>
<li>
<p><strong>Reference.</strong> The adjusted p-values reuse the statsmodels fixtures of <code>GPUMultipleTestingAdjustment</code>;
the mask is checked against those, against the 15 p-values of Benjamini and Hochberg (1995, four
rejections at q = 0.05) and against the textbook step-up and step-down rules written independently.
statsmodels itself was not run for the mask.</p>
</li>
<li>
<p><strong>float32 limit.</strong> Adjusted p-values are float32, so a cell whose adjusted value is within a few ulp of
<code>alpha</code> may fall on either side of statsmodels' float64 decision.</p>
</li>
<li>
<p>At most 2,147,483,648 cells, subject to sort and device limits. This is a field operation on a linear cell array, so it needs no raster grid.</p>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterFalseDiscoveryRateMask, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFalseDiscoveryRateMaskProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> trendPValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterFalseDiscoveryRateMaskProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> trendValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterFalseDiscoveryRateMaskProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> alphaParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterFalseDiscoveryRateMaskProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> significant</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterFalseDiscoveryRateMaskProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'significant'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> criticalPValue</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterFalseDiscoveryRateMaskProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'criticalPValue'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFalseDiscoveryRateMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellCount: width </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> height,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pValues: trendPValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  validity: trendValidity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'benjamini-hochberg'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: alphaParameters, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// getGPURasterFalseDiscoveryRateMaskParameterValues({alpha: 0.05})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {significant, criticalPValue}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>{/* lens:GPURasterFalseDiscoveryRateMask */}</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPULocalMoran, GPULocalPermutationTest, GPUMultipleTestingAdjustment,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalMoranProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalPermutationTestProps,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMultipleTestingAdjustmentProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> commonInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalMoran.createCommonMaskNodes>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moranInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalMoranProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> permutationInputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> adjustedPValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMultipleTestingAdjustmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'adjustedPValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> common</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalMoran.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommonMaskNodes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, commonInputs);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> node</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> common.nodes) graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(node);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalMoran</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">moranInputs, mask: common.mask}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalPermutationTest</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">permutationInputs, mask: common.mask}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMultipleTestingAdjustment</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pValues: permutationInputs.output.pseudoPValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'benjamini-hochberg'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {adjustedPValues}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> diagnostics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {membershipStatus: common.membershipStatus, complete: common.complete};</span></span></code></pre>
<p>Use the same observation values/row domain in both consumers. <code>commonInputs.mask</code> is an
observation/polygon-row membership mask, never a per-point candidateTruncated mask. Supplied
valuesComplete and membershipStatus.complete must be nonzero, while supplied membership
overflow, candidateOverflow, uncertainCount, antimeridianUncertainCount and poleUncertainCount
must be zero. Any failure suppresses the whole family. Retain diagnostics beside corrected
probabilities; an empty tested family from incomplete values cannot certify absence of signal.</p>
<p>{/* parameters: GPURasterFalseDiscoveryRateMask generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterfalsediscoveryratemask-parameters"><code>GPURasterFalseDiscoveryRateMask</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURasterFalseDiscoveryRateMask</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFalseDiscoveryRateMaskParameterValues(settings)</code>, writes <code>GPU_RASTER_FALSE_DISCOVERY_RATE_MASK_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFalseDiscoveryRateMaskParameterValues</code>:</p>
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
<td><code>alpha</code></td>
<td><code>number</code></td>
<td>Significance level (false discovery rate for the Benjamini procedures), in <code>(0, 1]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocalpermutationtest-and-gpuglobalpermutationtest"><code>GPULocalPermutationTest</code> and <code>GPUGlobalPermutationTest</code></h3>
<p>For recording one row's raw conditional draws, import <code>createLocalPermutationReplay</code> and
<code>LocalPermutationReplayProps</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Add the test to the same recording graph first, then add the returned command-node producer.
Replay requires whole-CSR weights: exactly one chunk covering all test rows. Multi-chunk
weights are rejected when constructing the replay, even after the test has been lowered;
repeating the lowering step cannot enable that unsupported form. A supported whole-CSR test
that has not been lowered instead reports that the test must be lowered first.
The helper borrows the test's prepared inputs and replays its full permutation budget, including
when sequential testing stopped early. Use <code>output.permutationCounts[row]</code> from the test to select
the prefix used by its decision. A zero replay-info count means the row is unavailable or invalid;
suppress its distribution. Captures use <code>gpu-replay</code> provenance and name the pinned row.
The helper snapshots the test, row and both output view references before validating them;
later edits to the caller's props or nested output map cannot replace a validated binding.
Upload new values to the captured row view to change the pin. Row-domain metadata belongs to
the capture; the producer has no <code>keySpace</code> option. The scenario reads <code>replayInfo</code> alongside
<code>nullDistribution</code>, omits a zero-count replay and publishes exactly the reported prefix (for
example five values when five draws were requested into a 99-value allocation). Missing or
out-of-capacity replay counts are rejected before sidecar publication.</p>
<p><code>GPUGlobalPermutationTest</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings.
Additive uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPULocalPermutationTest</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings.
Additive uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPULocalPermutationTest</code>: Test each tract’s local Moran I against 99 conditional permutations, returning pseudo p-values, adjusted values and a significance mask.</p>
<p><a href="/luma-contributors/fn/local-permutation-test">View Local permutation test (result)</a></p>
<p><code>GPUGlobalPermutationTest</code>: Test global Moran’s I against 99 relabelings of the tracts, returning the pseudo p-value and the simulated reference distribution.</p>
<p><a href="/luma-contributors/fn/global-permutation-test">View Global permutation test (result)</a></p>
<p>Both contributors support at most <code>MAXIMUM_PERMUTATION_COUNT = 1,048,576</code> requested draws per
submission, subject to tighter device limits. Global inference additionally requires
<code>(maximumPermutations+1) * sum(ceil(chunkRows/2048)) &#x3C;= 16,777,215</code>; each partial CSR chunk contributes
a row block. At 2^20 draws only 15 blocks fit. The general packer's representable integer range
does not enlarge this contributor budget. A 50,000-row Bonferroni family with doubled tails at
.05 needs 1,999,999 draws; at the supported ceiling at most 26,214 family rows fit that floor.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getPermutationRejectionFloor, MAXIMUM_PERMUTATION_COUNT}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> globalRowBlockCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Sum ceil(chunkRows/2048), not ceil(totalRows/2048).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getPermutationRejectionFloor</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  permutationCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">50000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, alpha: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bonferroni'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  alternative: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'two-sided'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, pValueConstruction: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'doubled-minimum-tail'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  contributorBudget: {maximumPermutations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">MAXIMUM_PERMUTATION_COUNT</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, globalRowBlockCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(plan.requiredPermutations, plan.maximumSupportedPermutations, plan.attainableWithinBudget);</span></span></code></pre>
<p>Permutation inference (pseudo p-values) over a <code>GPUSpatialWeights</code> CSR, following PySAL esda's
<code>p_sim</code> with the corrections below. Both contributors read a uint32 parameter view written with
<code>getGPUPermutationParameterValues</code> from a <code>GPUPermutationSettings</code> object
<code>{seed, permutationCount, significanceLevel}</code>. Changing the seed, the permutation count (up to the
compile-time <code>maximumPermutations</code>), the values or the weights never rebuilds the graph. <code>values</code>
and <code>secondValues</code> are <code>float32</code> or <code>uint32</code> (converted to f32, exact below 2^24), and every result
view lives in the <code>output</code> bag (<code>GPULocalPermutationTestOutput</code>, <code>GPUGlobalPermutationTestOutput</code>).</p>
<ul>
<li><code>GPULocalPermutationTest</code> does conditional randomization for <code>localMoran</code>, <code>localGeary</code>, <code>localG</code>,
<code>localGStar</code> (a self weight of 1), <code>localBivariateMoran</code>, <code>localLeeL</code>, <code>localJoinCount</code> and
<code>localBivariateJoinCount</code> (see <strong>Bivariate, join-count and Lee statistics</strong> below). For each tested row and permutation it draws an ordered sample
of <code>k_i</code> distinct other analysis rows (a partial Fisher-Yates over their compacted positions) and
assigns them to the row's weight slots. It writes <code>exceedances</code>, <code>pseudoPValues</code>, an optional
<code>observed</code> statistic, an optional <code>adjustedPValues</code>, and a <code>significant</code> mask. Rows with more than
<code>maximumNeighbors</code> (64 at most) neighbors are not tested and set <code>output.status.overflow</code>.
<strong>Negative data.</strong> <code>localG</code> and <code>localGStar</code> are defined for non-negative data: the ranking
drops the denominator as a positive constant, which fails for negative values (with
<code>alternative: 'greater'</code> the p-value would be the lower tail). Values are only known on the GPU, so
when any analysis row is negative no row is tested: <code>exceedances</code> is
<code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code>, <code>pseudoPValues</code>, <code>adjustedPValues</code> and <code>observed</code> are NaN,
<code>significant</code> is 0 and the optional <code>output.status.invalidCount</code> holds the number of negative
analysis rows. The status view contains one uint32 and is written as zero for other statistics.
Zero is allowed in the input data.</li>
<li><code>GPUGlobalPermutationTest</code> handles <code>moran</code>, <code>geary</code>, <code>getisOrdG</code>, <code>bivariateMoran</code> (<code>y</code>
permuted) and <code>leesL</code> (Lee's spatial Pearson, <code>x</code> and <code>y</code> permuted together).
<code>output.summary</code> (<code>GPU_GLOBAL_PERMUTATION_SUMMARY</code>) holds the observed statistic, <code>p_sim</code>, the
exceedance count, the permutation count used, the simulated mean and standard deviation, <code>z_sim</code>,
<code>p_z_sim</code>, the minimum and maximum, and the island and analysis row counts (<code>islandCount</code>,
<code>analysisCount</code>). Optional outputs are the <code>referenceDistribution</code> and its <code>histogram</code> (GeoDa's
permutation plot). <strong>Negative data.</strong> <code>getisOrdG</code> is defined for non-negative data, like the
analytical G of <code>GPUGlobalSpatialStatistics</code> (which also makes its G block NaN when any analysis
value is negative). When any analysis row is negative the observed statistic, every p-value,
<code>zSimulated</code>, the simulated summaries and the <code>referenceDistribution</code> are NaN, the <code>histogram</code> is
all zero, and the optional <code>output.status.invalidCount</code> (one uint32, 0 for every other statistic)
holds the number of negative analysis rows.</li>
</ul>
<p><code>pZSimulated</code> is the one-tailed normal probability of <code>abs(zSimulated)</code>, floored at
<code>1.17549435e-38</code>: <code>max(.5 * getTwoSidedPValue(zSimulated), 1.17549435e-38)</code>. At |z|=2 the
unfloored mathematical value is about .02275013. This convention is independent of permutation
<code>alternative</code>; <code>pseudoPValue</code> instead uses inclusive permutation counts, the chosen tail,
finite-draw correction and any stopping rule.</p>
<p><strong>Sequential stopping (<code>stopAfterExceedances</code>, opt-in).</strong></p>
<p><code>getInferenceMetadata(settings)</code> describes the requested budget. Its <code>requestedPermutationCount</code>
names that budget. Decode actual readback with the matching helper. Fixed runs must record the requested count. Besag–Clifford
runs record L at the first inclusive-tail exceedance count h, or P when never stopped; reaching
h exactly at P uses the stopped formula. Decoders reject counts inconsistent with the metadata.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGlobalPermutationTest, GPULocalPermutationTest, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPermutationSettings,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUGlobalPermutationTestInferenceMetadata,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPULocalPermutationTestInferenceMetadata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> globalTest</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGlobalPermutationTest</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localTest</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalPermutationTest</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPermutationSettings</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Actual settings uploaded for this submission.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> globalSummaryReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localCountsReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Source observation rows; counts are in this row domain.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> globalInference</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUGlobalPermutationTestInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  globalTest.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings), globalSummaryReadback</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localInference</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPULocalPermutationTestInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  localTest.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings), localCountsReadback, rowCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(globalInference.actualPermutationCount, globalInference.stoppingRule);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(localInference.actualPermutationCounts, localInference.stoppingRule);</span></span></code></pre>
<p>Besag and Clifford (1991, "Sequential Monte
Carlo p-values", Biometrika 78(2)): set the compile-time integer <code>h</code> in <code>[1, maximumPermutations]</code>
and each test consumes its permutations in index order, stopping at the first <code>L</code> whose exceedance
count (the count the p-value uses for the chosen <code>alternative</code>: <code>g</code>, <code>l</code> or <code>min(g, l)</code>) equals <code>h</code>.
Then <code>p = min(1, m h / L)</code> (<code>m</code> is 2 for <code>'two-sided'</code>, else 1), <code>exceedances</code> is <code>h</code> and <code>L</code> is
reported: <code>GPULocalPermutationTest</code> writes it per row to the optional <code>output.permutationCounts</code>
(uint32; <code>P</code> for a row that never reached <code>h</code>, <code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code> for an untested
row; the output is supported on fixed runs too: each tested row records the requested fixed count,
and each untested row retains <code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code>), and <code>GPUGlobalPermutationTest</code> writes it to the
<code>permutationCount</code> field of <code>output.summary</code>. A row or test that never reaches <code>h</code> keeps the
standard <code>min(m (M + 1), P + 1) / (P + 1)</code>, so with <code>h > P</code> the results equal the unstopped run bit
for bit; reaching <code>h</code> exactly at <code>L = P</code> counts as a stop (<code>p = m h / P</code>). The Philox stream of
permutation <code>p</code> is unchanged, so the first <code>L</code> permutations are those of the full run and <code>L</code> does not
depend on the dispatch shape. The <code>'folded'</code> alternative is rejected (its statistic needs the mean
of the whole run). Omitting the prop keeps today's behavior and kernels unchanged.</p>
<ul>
<li>Local: each row loops over permutations in its own invocation and <code>break</code>s at <code>L</code>, so a clearly
non-extreme row costs about <code>h / (tail probability)</code> permutations instead of <code>P</code>. <code>significant</code>,
<code>adjustedPValues</code> and the Geary <code>classes</code> use the stopped p-value.</li>
<li>Global: the permutations run in fixed batches of <code>permutationBatchSize</code> when provided, otherwise
<code>getGPUGlobalPermutationBatchSize(rows, maximumPermutations)</code> (about 128 row-block workgroups per
batch so the GPU stays occupied, at most 64 batches). The batch is also the most permutations
computed past <code>L</code>. <code>permutationBatchSize</code> materializes each permuted variable once per row and
permutation before the pair kernel gathers its values. It accepts an integer in
<code>[1, maximumPermutations + 1]</code>, at most <code>2^25</code> elements per materialized variable and at most
4096 unrolled batches; <code>estimatedCommandNodeCount</code> also enforces the shared command node budget.
With or without early stopping, the shuffle sequence and sum order are unchanged, so the results
are bit-identical to the inline shuffle for the same seed. The observed statistic runs separately
before the first sequential batch. After each batch a one-workgroup
node scans that batch's tail flags in permutation order, keeps the running counts in a GPU state
word and zeroes the indirect dispatches of the remaining batches, so the stopping index does not
depend on the batch size. <code>referenceDistribution</code>, <code>histogram</code>, <code>simulatedMean</code>,
<code>simulatedStandardDeviation</code>, <code>zSimulated</code>, <code>minimum</code> and <code>maximum</code> use the first <code>L</code> permutations
only (<code>referenceDistribution</code> is NaN past <code>L</code>).</li>
<li>Typical use is <code>h</code> between 10 and 20 with large <code>P</code> (a LISA map with <code>P = 999</code>, <code>h = 10</code>): rows
with <code>p</code> far above 0.05 stop after tens of permutations while the significant rows run to <code>P</code>.</li>
</ul>
<p><strong>Tail (<code>alternative</code>).</strong> The type is the shared <code>GPUInferenceAlternative</code> and the default is now <code>'two-sided'</code>: with <code>g = #{sim >= observed}</code>
and <code>l = #{sim &#x3C;= observed}</code>, <code>p = min(2 (min(g, l) + 1), P + 1) / (P + 1)</code>. A row (or a global
statistic) whose simulations all tie the observed value has <code>g = l = P</code> and <code>p = 1</code>. <code>'directed'</code>
(<code>p = (min(g, l) + 1) / (P + 1)</code>) is esda's legacy default and is anti-conservative: the tail is
chosen from the data and not doubled, so under the null <code>p</code> is about twice too small. Its tie
handling deviates from esda on purpose: esda uses <code>min(g, P - g)</code>, and <code>P - g</code> counts only
simulations strictly below the observed value, so when simulations tie the observed value (discrete
data, zero-inflated counts, a constant neighborhood) esda reports the smallest attainable
<code>p = 1/(P+1)</code> (for 20 equal simulations: 0.0476 for a tied observed value), while <code>min(g, l)</code> reports</p>
<ol>
<li>The two agree whenever no simulation equals the observed value (pinned against esda 2.10.0).
<code>'folded'</code> matches esda's undirected test exactly; <code>'greater'</code> and <code>'lesser'</code>
match esda's one-sided tests. Do not combine <code>'directed'</code> with <code>multipleTesting</code>.</li>
</ol>
<p><strong>Neighbors, islands and re-standardization.</strong> One rule, shared with the other Stream A statistics:
a neighbor slot is <em>active</em> when its neighbor is a valid row other than the row itself, its weight is
positive, and the neighbor is an included row (mask nonzero, finite value). Zero-weight slots are not
neighbors: they are not counted in <code>k_i</code> and are never drawn. An <em>island</em> is an included row with no
active slot. <code>islands: 'exclude'</code> (default) drops islands from the analysis: NaN outputs, and they
are not counted in <code>n</code>, the mean, the variance or <code>S0</code>, and not neighbors of other rows. There is no
cascade: a row whose only neighbors were islands stays in <code>n</code> with no neighbor, so it is not tested
(global tests add 0 to <code>S0</code> for it). <code>islands: 'keep'</code> reproduces esda: islands stay in <code>n</code> and the
moments, their local statistic is the formula value with a zero lag (<code>observed</code>, for example local
I = 0), but they are never tested (<code>exceedances</code> is <code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code>, p-value NaN).
Parity specs against esda use <code>islands: 'keep'</code>. Island counts are reported in the optional
one-row <code>output.islandCount</code> (local) or <code>summary[GPU_GLOBAL_PERMUTATION_SUMMARY.islandCount]</code> (global).
When <code>weights.information.transform</code> is <code>'row'</code>, each analysis row's active weights are re-standardized to
sum to 1, in the lags and in <code>S0</code>, so a masked or missing neighbor drops out instead of shrinking
the row sum below 1 (numerically identical when nothing is dropped); other transforms are used as
given. A nonzero <code>weights.status.overflow</code> or <code>candidateOverflow</code>, or a supplied zero
<code>weights.status.complete</code>, suppresses the analysis at root and child-chunk scope. Both tests
write NaN p-values and an analysis count of zero. Every supplied loss condition applies,
including with a positive weights certificate. The two loss flags are read from the first
logical word of packed uint32 input views. A supplied <code>complete</code> view must have exactly one
packed uint32 word. Nonzero offsets are allowed when the device-aligned binding range fits.</p>
<p>Both tests accept one-word packed uint32 output status views. In the local test, the required
<code>overflow</code> and optional <code>neighborOverflow</code> report an analysis row above <code>maximumNeighbors</code>.
The global test writes zero to its optional <code>overflow</code> word. <code>weightsOverflow</code> reports inherited
final weights capacity loss. <code>candidateOverflow</code> reports inherited candidate capacity loss.
<code>invalidInput</code> reports a draw count outside <code>[1, maximumPermutations]</code> or an invalid local
significance cutoff. <code>invalidCount</code> counts analysis rows with negative values rejected by
Getis–Ord inference.</p>
<table>
<thead>
<tr>
<th>Optional status word</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>For local inference, one when the analysis population is nonempty and every eligible row was tested without weights loss, invalid settings, neighbor-capacity loss or rejected values. If every analysis row is ineligible by design and the run has no failure, the certificate is one. Global inference requires a finite pseudo p-value for its nonempty analysis population.</td>
</tr>
<tr>
<td><code>ineligibleCount</code></td>
<td>Local inference only. Counts kept islands, rows with no surviving neighbor, rows with zero observed local joins, rows with intrinsically undefined normalization, and rows unable to draw the required number of distinct others.</td>
</tr>
</tbody>
</table>
<p>Exact equality of eligible source values distinguishes zero variance by design from a nonconstant
population whose moments underflow. For Getis–Ord, an exact nonzero count determines whether
the denominator population is all zero. Arithmetic failures that suppress eligible tests clear
<code>complete</code>.</p>
<p>A supplied zero weights certificate clears <code>complete</code> and leaves both inherited capacity flags
clear when the only failure was the upstream certificate. To identify tests row by row, use an
exceedance count other than <code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code>. Each supplied status word is
overwritten every submission.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statusBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'createDataView'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// statusBuffer has at least 20 bytes and a fitting aligned device binding range.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(statusBuffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The logical flag is byte 4; the remaining three uint32 words are spare capacity.</span></span></code></pre>
<p>The mean is a fixed-order tree sum followed by a
second-pass correction of the deviations, and <code>n</code> is an exact uint32, so large-offset data keep
<code>sum(z) = 0</code> to f32 accuracy.</p>
<p>Local permutation construction rejects an estimated command graph above 32,768 nodes before
scratch allocation. Its conservative bound is <code>256 + 3*C + T + 2*L + F + N + K</code>. C is the CSR chunk
count (one for whole weights), T the sum of row-tile counts, and L the polarity-aware root/chunk
loss-check count: distinct negative <code>overflow</code>/<code>candidateOverflow</code> views count once together,
and distinct positive <code>complete</code> views count separately. The same view with both polarities counts twice.
F is the number of requested scalar cause-fold passes: for <code>weightsOverflow</code>,
<code>max(1,ceil(distinctOverflowViews/7))</code>; for <code>candidateOverflow</code>,
<code>max(1,ceil(distinctCandidateOverflowViews/7))</code>; plus one if <code>invalidInput</code> is requested.
Absent cause outputs add zero. N is <code>C+1</code> if <code>neighborOverflow</code> is requested, otherwise zero.
K is zero when both <code>complete</code> and <code>ineligibleCount</code> are omitted. Otherwise it is <code>C+2</code> for clearing,
row classification and publication, plus one if <code>complete</code> is requested. Centered statistics add
two nodes for exact equality evidence. Getis–Ord adds one node for its nonzero count.
Each polarity-aware loss check contributes
preparation and weights-loss status work. Count opposite meanings separately even when they
share storage.</p>
<p><strong>Permutation count.</strong> A resident draw request outside <code>[1, maximumPermutations]</code> leaves local
rows untested and writes NaN p-values for both tests. It sets <code>invalidInput</code> where supplied.
The global summary's permutation count and simulated summaries are NaN. Its observed statistic
is still reported when defined. Validate on the
CPU with <code>getGPUPermutationParameterValues(settings, {maximumPermutations})</code> or the contributor's
<code>getParameterValues(settings)</code>, both of which throw.</p>
<p><strong>Multiple testing (local).</strong> At 999 permutations the smallest two-sided p-value is 0.002, so a large
family may be unable to reject after correction: check <code>getPermutationRejectionFloor</code> (see
<code>GPUMultipleTestingAdjustment</code>). <code>multipleTesting</code> is <code>'none'</code> (default), <code>'bonferroni'</code>, <code>'holm'</code>,
<code>'benjamini-hochberg'</code> or <code>'benjamini-yekutieli'</code>, run through <code>GPUMultipleTestingAdjustment</code> over the
pseudo p-values of all tested rows (never a display mask). <code>output.adjustedPValues</code> receives the
adjusted values, and <code>output.significant</code> is <code>adjustedPValue &#x3C;= level</code>; with <code>'none'</code> it is the exact
integer-ratio comparison against the exact dyadic value of the stored float32 level. Requesting <code>output.adjustedPValues</code> with
<code>multipleTesting: 'none'</code> copies the p-values and preserves that integer decision. At a float32
boundary the copied p-value can equal <code>level</code> even when the integer comparison rejects
significance: for example, correctly rounded <code>13 / 22</code> is <code>0.5909090638160706</code>, while
the exact product <code>level * 22</code> is less than 13. At <code>level = float32(9/22)</code>, the exact product
is 8.999999940395355, so 9/22 is also rejected even though a float32 product rounds to 9.
Shader division may instead produce the neighboring
float <code>0.5909091234207153</code> through reciprocal multiplication. The numeric p-value columns
have float32 accuracy; the uncorrected significance decision uses the counts directly and
does not depend on which quotient rounding the device produces.
Zero or nonfinite normalization denominators make a local statistic unavailable before testing
and replay: observed/p-values are NaN, exceedances are NOT_TESTED, significant is zero and replay
count is zero. This covers constant centered statistics and zero-total local G/G*.
Validation and observation reuse the same stored denominator. Bivariate denominators split each
sum of squares into mantissa and integer exponent with <code>frexp</code>. Their scaled mantissa product
stays in <code>[0.25, 2)</code>; its square root is rescaled with <code>ldexp</code>, handling odd exponents of either
sign. This prevents intermediate overflow/underflow even if the compiler regroups floating
arithmetic; simply writing separate square roots does not provide that guarantee.
For local G a dominant focal value uses a direct sum of the other values with integer-recovered
addition-error compensation; subtracting it from the rounded total or repeatedly adding small terms
to an uncompensated large sum can erase the complement. On a unit-weight ten-row cycle with values
<code>[2^25, 2^24, 1, 1, 1, 1, 1, 1, 1, 1]</code>, row zero's denominator is 16777224 and its observed G is
0.9999995231628418. Draw/replay comparisons retain their public raw-term units, with the same
validated observation and positive per-row normalization.
Undefined global reference members are NaN and do not enter histograms; an empty finite reference
has NaN minimum and maximum, and incomplete references cannot publish inference.
General G needs at least two strictly positive analyzed values; the contributor counts them
before interpreting its scale, so cancellation in the moment identity cannot turn a zero
pair-product denominator into a tested statistic. With no permutations the CPU twin preserves a
defined observation but reports NaN inference and an empty reference.
<code>getInferenceMetadata(settings)</code> on either contributor (the same <code>GPUPermutationSettings</code> that are
packed, validated identically)
returns a <code>GPUInferenceMetadata</code> (alternative, permutation count, seed, multiple-testing method,
significance level decoded from the same packed words and a <code>testedRowsDefinition</code> sentence) for
legends. Settings getters are captured once; metadata cannot reread a different seed, count or level.</p>
<p><strong>Bivariate, join-count and Lee statistics.</strong> Definitions below use <code>c = x - mean</code> over the analysis
rows, <code>SS = sum c^2</code>, <code>n</code> analysis rows and the weights as given (re-standardized for <code>'row'</code>
weights). Parity: statistics against esda 2.10 at f32 accuracy, p-values against the twin of the
Philox draws, plus a Monte Carlo bound against esda <code>p_sim</code> (R = 9999).</p>
<ul>
<li><code>localBivariateMoran</code> (esda <code>Moran_Local_BV</code>, needs <code>secondValues</code>): <code>I_i = (n - 1) c^x_i sum_j w_ij c^y_j / sqrt(SS_x SS_y)</code>; the focus keeps <code>x</code>, the drawn neighbors supply <code>y</code>. The optional
<code>quadrants</code> output is esda's <code>q</code> in the PySAL scheme (1 high-high, 2 low-high, 3 low-low, 4
high-low in <code>x_i</code> and the lag of <code>y</code>); it is not gated by significance.</li>
<li><code>localLeeL</code> (esda <code>Spatial_Pearson_Local</code>, needs <code>secondValues</code>): <code>L_i = n (sum_j w_ij c^x_j)(sum_j w_ij c^y_j) / sqrt(SS_x SS_y)</code>. A drawn row supplies both its <code>x</code> and its <code>y</code> (the pair stays
together), the focus value does not enter. For row-standardized weights the mean of the local
values is the global <code>L</code>. esda's own p-value is the <code>'directed'</code> one (anti-conservative); the
default here is <code>'two-sided'</code>.</li>
<li><code>leesL</code> in <code>GPUGlobalPermutationTest</code> (esda <code>Spatial_Pearson</code>, element <code>[0, 1]</code>): <code>L = z'W'Wz / 1'W'W1 = n sum_i (sum_j w_ij c^x_j)(sum_j w_ij c^y_j) / (sqrt(SS_x SS_y) sum_i (sum_j w_ij)^2)</code>,
with the rows of <code>(x, y)</code> permuted together by the swap-or-not shuffle (esda permutes the rows of
<code>Z</code>). Note that esda's global version does not row-standardize <code>W</code>; here <code>'row'</code> weights are
re-standardized over active slots, others are used as given. The smoothing factors esda reports
at <code>[0, 0]</code> and <code>[1, 1]</code> are not exposed. (<code>GPUSpatialPearson</code> is a different statistic: the
weighted correlation across edges.)</li>
<li><code>localJoinCount</code> (esda <code>Join_Counts_Local</code>, binary <code>values</code>): <code>LJC_i = x_i sum_j x_j</code> over the active
neighbors with binary weights (the weight values are ignored), where a value is a join only when
it is exactly 1. Only rows with <code>LJC_i > 0</code> are tested; the others get NaN p-values and
<code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code>, as esda sets their <code>p_sim</code> to NaN. The tail that detects
clustering is <code>'greater'</code>. With ties (discrete statistics) esda's <code>'two-sided'</code> p-value
(percentile based) is not <code>2 min(g, l)</code>; the parity specs therefore use <code>'greater'</code>.</li>
<li><code>localBivariateJoinCount</code> (esda <code>Join_Counts_Local_BV</code>, <code>joinCase</code>): <code>'CLC'</code> (co-location) counts
neighbors with <code>x_j = y_j = 1</code> for a focus with <code>x_i = y_i = 1</code>; <code>'BJC'</code> (no co-location) counts
neighbors with <code>x_j = 0, y_j = 1</code> for a focus with <code>x_i = 1, y_i = 0</code>. A drawn row supplies its <code>x</code>
and <code>y</code> together. <strong>Deviation from esda for <code>'BJC'</code>:</strong> esda observes the count above but
simulates <code>x_i sum_j y_j</code>, which ignores <code>y_i = 0</code> and <code>x_j = 0</code>, so its p-values do not test the
statistic it reports (on the specs' fixture they differ by up to 0.09 at R = 9999). This
implementation simulates the observed statistic; <code>'CLC'</code> is identical to esda.</li>
<li><code>localGeary</code> classification (<code>classes</code> output, <code>GPU_LOCAL_GEARY_CLASS</code>; Anselin 2019, esda
<code>Geary_Local(labels=True)</code>): with <code>m</code> the mean of the local Geary values over the analysis rows, a
significant row (<code>p &#x3C;= level</code>, or <code>adjustedPValue &#x3C;= level</code> with <code>multipleTesting</code>) is 1
(high-high, positive association: <code>c_i &#x3C; m</code> and <code>x_i</code> above the mean), 2 (low-low: <code>c_i &#x3C; m</code>, <code>x_i</code>
below the mean) or 3 (negative association: <code>c_i > m</code>); an insignificant row is 4 and a row that
is not tested (NaN p-value), or exactly at a mean, is 0 (esda: NaN). esda's own docstring calls
codes 1 and 2 "outlier" and "cluster"; the numeric rule is ported, not the words. Small <code>c_i</code> means
similar neighbors, so the tail of clustering is <code>'lesser'</code> (also the tail declared by
<code>GPU_LOCAL_GEARY_PERMUTATION_ADAPTER</code>). The p-value compares a row with its conditional reference
distribution; the association label compares its local Geary value with the mean across rows.
A one-sided alternative does not guarantee an empty association class. For example, the
independent eight-row audit fixture gives a high-high class with <code>'greater'</code> at level 0.5.
The classification is not available analytically.</li>
</ul>
<p><strong>Global shuffle.</strong> Each permutation relabels the analysis values through a keyed swap-or-not
shuffle (Hoang, Morris and Rogaway 2012, <code>6 ceil(log2 n) + 6</code> rounds, round keys and salts from
Philox 4x32-10 on the seed and the permutation index), so no sort runs per permutation and nothing
of size <code>P x n</code> is stored. The earlier four-round Feistel network is no longer used by the global
test because it is not uniform on small domains: with 400000 draws the marginal of <code>pi(0)</code> and the
joint placement of fixed pairs reject uniformity far below the 0.1 percent level for domains of
10 to 50 elements (joint chi-square p-values below 1e-100; marginal p-values from 4e-4 at <code>n = 50</code>
down to 1e-139 at <code>n = 10</code>), while swap-or-not passes (all 150 chi-square p-values above 0.0023,
none below 1e-3). At 20000 draws on rook lattices and random kNN graphs with <code>n</code> = 30 to 5000
both shuffles reproduce the analytic randomization mean and variance of Moran's I (<code>E = -1/(n-1)</code>,
esda <code>VI_rand</code>) to within about 2.7 standard errors, so the Feistel bias is a small-domain,
joint-placement effect that the variance check alone does not see; it is removed rather than
tolerated. The Knox and Mantel tests and the GWR non-stationarity test use the same swap-or-not
shuffle.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPULocalPermutationTest, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalPermutationTestProps, GPU_PERMUTATION_PARAMETER_LENGTH, getGPUPermutationParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exceedances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exceedances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pseudoPValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pseudoPValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> significant</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'significant'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> adjustedPValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'adjustedPValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> islandCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'islandCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalPermutationTestProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'permutations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_PERMUTATION_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUPermutationParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, permutationCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">99</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {maximumPermutations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> test</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalPermutationTest</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, values, statistic: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'localMoran'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumPermutations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, multipleTesting: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'benjamini-yekutieli'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, islands: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exclude'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    exceedances, pseudoPValues, significant, adjustedPValues, islandCount, status: {overflow}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(test);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Preview with 99 permutations, then refine on idle:</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, permutationCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(test.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> metadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> test.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings);</span></span></code></pre>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPULocalPermutationTest <em>/}
{/</em> lens:GPUGlobalPermutationTest */}</p>
<p><code>GPULocalPermutationTest</code>:</p>
<p><a href="/luma-contributors/fn/local-permutation-test">View Local permutation test (datum)</a></p>
<p><a href="/luma-contributors/fn/local-permutation-test">View Local permutation test (formula)</a></p>
<p><a href="/luma-contributors/fn/local-permutation-test">View Local permutation test (kernel)</a></p>
<p><a href="/luma-contributors/fn/local-permutation-test">View Local permutation test (graph)</a></p>
<p><code>GPUGlobalPermutationTest</code>:</p>
<p><a href="/luma-contributors/fn/global-permutation-test">View Global permutation test (datum)</a></p>
<p><a href="/luma-contributors/fn/global-permutation-test">View Global permutation test (formula)</a></p>
<p><a href="/luma-contributors/fn/global-permutation-test">View Global permutation test (kernel)</a></p>
<p><a href="/luma-contributors/fn/global-permutation-test">View Global permutation test (graph)</a></p>
<p>{/* parameters: GPUGlobalPermutationTest generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuglobalpermutationtest-parameters"><code>GPUGlobalPermutationTest</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGlobalPermutationTest</code>.</p>
<ul>
<li>Packer: <code>getGPUPermutationParameterValues(settings, options?)</code>, writes <code>GPU_PERMUTATION_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>options</code> (<code>{maximumPermutations?: number}</code>)</li>
</ul>
</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPermutationParameterValues</code>:</p>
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
<td>Random seed, an integer in <code>[0, 2^53)</code>. Results are a pure function of the seed, the inputs and <code>permutationCount</code>, independent of the dispatch shape. Per frame.</td>
</tr>
<tr>
<td><code>permutationCount</code></td>
<td><code>number</code></td>
<td>Number of permutations <code>P</code>, in <code>[1, maximumPermutations]</code> of the contributor. The count is never clamped: a value outside that range makes the kernels write NaN p-values and sets <code>output.status.invalidInput</code> if supplied. The global summary's <code>permutationCount</code> is NaN. Validate on the CPU with the contributor's <code>getParameterValues</code> or the <code>maximumPermutations</code> option of <code>getGPUPermutationParameterValues</code>.</td>
</tr>
<tr>
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Significance level for the local mask, strictly in (0, 1) after float32 rounding. Defaults to 0.05. Ignored by the global test.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPULocalPermutationTest generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulocalpermutationtest-parameters"><code>GPULocalPermutationTest</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalPermutationTest</code>.</p>
<ul>
<li>Packer: <code>getGPUPermutationParameterValues(settings, options?)</code>, writes <code>GPU_PERMUTATION_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>options</code> (<code>{maximumPermutations?: number}</code>)</li>
</ul>
</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPermutationParameterValues</code>:</p>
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
<td>Random seed, an integer in <code>[0, 2^53)</code>. Results are a pure function of the seed, the inputs and <code>permutationCount</code>, independent of the dispatch shape. Per frame.</td>
</tr>
<tr>
<td><code>permutationCount</code></td>
<td><code>number</code></td>
<td>Number of permutations <code>P</code>, in <code>[1, maximumPermutations]</code> of the contributor. The count is never clamped: a value outside that range makes the kernels write NaN p-values and sets <code>output.status.invalidInput</code> if supplied. The global summary's <code>permutationCount</code> is NaN. Validate on the CPU with the contributor's <code>getParameterValues</code> or the <code>maximumPermutations</code> option of <code>getGPUPermutationParameterValues</code>.</td>
</tr>
<tr>
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Significance level for the local mask, strictly in (0, 1) after float32 rounding. Defaults to 0.05. Ignored by the global test.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialpearson-and-gpugammastatistic"><code>GPUSpatialPearson</code> and <code>GPUGammaStatistic</code></h3>
<p><code>GPUSpatialPearson</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive
uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPUGammaStatistic</code>: Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive
uint32 count outputs preserve exact populations; float32 statistics remain rounded.</p>
<p><code>GPUSpatialPearson</code>: Correlate a tract variable with a second variable at its neighbours, returning one edge-weighted Pearson coefficient.</p>
<p><a href="/luma-contributors/fn/spatial-pearson">View Spatial Pearson correlation (result)</a></p>
<p><code>GPUGammaStatistic</code>: Reduce neighbour pairs to one Gamma value: the weighted mean cross-product, squared difference or absolute difference.</p>
<p><a href="/luma-contributors/fn/gamma-statistic">View Hubert's Gamma (result)</a></p>
<p>Both statistics sum over directed edges with positive weight to another included row, in three
fixed-order stages. Neither reports an analytic p-value; their permutation adapters and the other
details are described under Additional spatial statistics below.</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUSpatialPearson <em>/}
{/</em> lens:GPUGammaStatistic */}</p>
<p><code>GPUSpatialPearson</code>:</p>
<p><a href="/luma-contributors/fn/spatial-pearson">View Spatial Pearson correlation (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-pearson">View Spatial Pearson correlation (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-pearson">View Spatial Pearson correlation (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-pearson">View Spatial Pearson correlation (graph)</a></p>
<p><code>GPUGammaStatistic</code>:</p>
<p><a href="/luma-contributors/fn/gamma-statistic">View Hubert's Gamma (datum)</a></p>
<p><a href="/luma-contributors/fn/gamma-statistic">View Hubert's Gamma (formula)</a></p>
<p><a href="/luma-contributors/fn/gamma-statistic">View Hubert's Gamma (kernel)</a></p>
<p><a href="/luma-contributors/fn/gamma-statistic">View Hubert's Gamma (graph)</a></p>
<h3 id="additional-spatial-statistics-and-bounded-optimization">Additional spatial statistics and bounded optimization</h3>
<p>Solver contracts have dedicated sections: <a href="#gpuazpregions"><code>GPUAZPRegions</code></a>,
<a href="#gpuwardregions"><code>GPUWardRegions</code></a>, <a href="#gpumaxpregions"><code>GPUMaxPRegions</code></a>,
<a href="#gpulocationallocation"><code>GPULocationAllocation</code></a>,
<a href="#gpuboundedfacilityallocation"><code>GPUBoundedFacilityAllocation</code></a> and
<a href="#gpucapacityconstrainedallocation"><code>GPUCapacityConstrainedAllocation</code></a>. These links preserve this
section as an entry point for existing solver references; the Rose and edge-statistics contracts
remain below.</p>
<p>Rose rows retain the uint32 ceiling 4,294,967,295. There is no separate 2^24 group cap:
<code>groupCount * summaryStride</code> and <code>groupCount * circular.binCount</code> must each fit uint32 and
device bindings. Empirical-Bayes contributors allow 4,294,967,039 rows. Scan accepted count totals
are bounded by 4,294,967,294, reserving <code>0xffffffff</code> for overflow.</p>
<p><code>GPURoseStatistic</code> accepts <code>'radians'</code> or <code>'degrees'</code> with any of the four origins
<code>'positive-x-counter-clockwise'</code>, <code>'positive-x-clockwise'</code>, <code>'positive-y-counter-clockwise'</code> and
<code>'positive-y-clockwise'</code>. The origin applies to both the histogram bins and the mean angle.
Directional angles cover a full turn, and axial angles put opposite vectors in the same bin
over a half turn. A segment with finite endpoints and nonzero displacement contributes even
when endpoint subtraction would overflow or its squared length falls outside the float32 range.
The statistic uses a power-of-two rescaling for these extreme directions in both binning and
moment calculation. Construction bounds row, group and flattened output addressing.</p>
<p><code>GPULocalGeary</code> writes source-aligned <code>sum_j w_ij (z_i - z_j)^2</code> values to <code>output.statistic</code>
(<code>GPULocalGearyOutput</code>, with the optional <code>globalStatistics</code>), with the neighbor, re-standardization and <code>islands</code> semantics of
<code>GPULocalMoran</code> (an island is NaN under <code>'exclude'</code>, the default, and 0 under <code>'keep'</code>, esda's
convention; a constant variable gives NaN). It has no analytic classification: use permutation
inference (<code>GPULocalPermutationTest</code> with <code>statistic: 'localGeary'</code> and <code>classes</code> gives the Anselin
2019 positive / negative association classes, see above). <code>GPU_LOCAL_GEARY_PERMUTATION_ADAPTER</code> declares the <code>'lesser'</code> tail, because small <code>c_i</code>
means similar neighbors (a cluster). <code>GPUSpatialPearson</code> is the weighted Pearson correlation across
directed spatial edges <code>(x_i, y_j)</code>; <code>secondValues</code> is required and checked at construction.
<code>GPUGammaStatistic</code> reports the weighted mean centered
cross-product, squared difference, or absolute difference over those edges, into the one-row
<code>output.statistic</code> (<code>GPUEdgeAssociationOutput</code>; <code>float32</code> or <code>uint32</code> values). Both skip the focal
row's own slot and zero-weight slots, and reduce the edges in three fixed-order stages (per-workgroup
moments, per-workgroup centered sums around the combined means, one combining workgroup), so they use
the whole device and stay deterministic. The local Geary, Pearson, and two Gamma forms expose
<code>GPUPermutationStatisticAdapter</code> descriptors that name a statistic of the existing permutation
contributors; they do not duplicate permutation loops. Only two of them test the same statistic:
local Geary, and squared-difference Gamma (Geary's numerator over a constant), provided both use
identical effective weights and donor populations, and selected labels have positive variance.
Constant labels give squared-difference Gamma 0 while Geary is undefined, so the mapping does not
apply to them. Gamma retains supplied weights after masking; the permutation engine re-normalizes
surviving rows tagged <code>transform: 'row'</code>. To obtain the exact
mapping, materialize the selected weights, apply any intended normalization once, and pass the same
result tagged <code>transform: 'raw'</code> to both calculations with the same explicit mask. If isolated
rows remain in that population, select <code>islands: 'keep'</code> in the permutation engine; otherwise mask
them out of both calculations before materializing the weights.
For example, masking the .75 edge in a [.25,.75] row leaves .25 in Gamma but 1 in the engine;
the audit labels give Gamma 85/13 > 72/13 while re-normalized Geary gives 33/35 &#x3C; 9/7.
The cross-product
Gamma adapter runs the <code>'moran'</code> test and the Pearson adapter the <code>'bivariateMoran'</code> test. These
order permutations like the edge statistic only on regular weights: every row or every column
with the same total weight for Gamma (for example row-standardized weights), every column with the
same total for Pearson. On other graphs they are tests of Moran's I and of bivariate Moran's I.
The Gamma mappings require a univariate input (<code>secondValues</code> omitted or identical to <code>values</code>);
with a distinct second variable they do not test the bivariate Gamma edge statistic.
All row/column-total conditions apply to the effective weights after selection. For Pearson with
missing data, supply an explicit joint complete-case mask: the bivariate permutation engine drops
an entire incomplete pair, while the descriptive edge coefficient can use a finite value at
either end independently. The absolute-difference Gamma operation has no matching shared test;
use its descriptive result or a separate absolute-difference randomization test. Unknown operation
names are rejected instead of selecting Moran implicitly.
Example: on the star 0-1, 0-2, 0-3 with the edge 3-4 and binary weights, the values
(7, 2, 4, 1, 11) and (11, 2, 1, 7, 4) have cross-product Gamma -10 and -11.0625 but Moran pair sums
-80 and -64. <code>GPUGammaStatistic</code> is not <code>esda.Gamma</code> (a plain sum, uncentered by default, not
divided by the edge weight), and <code>GPUSpatialPearson</code> is not <code>esda.Spatial_Pearson</code> (Lee's L, see
<code>leesL</code>).</p>
<p>Both edge contributors return NaN when either outer <code>weights.status.overflow</code> or
<code>weights.status.candidateOverflow</code> is nonzero. For chunked weights, aggregate these flags on the
outer status port. Construction rejects chunk-local loss flags and requires final <code>overflow</code>
covering the slots of any supplied <code>requiredCount</code>. It also rejects producer <code>complete</code>,
<code>iterationLimitReached</code>, <code>unresolvedCount</code> and <code>converged</code> views at the matrix and chunk levels.
Pearson also handles
overflow or underflow of the product of its two finite sums of squares with bounded significands
and integer exponents for the division by their square roots. This prevents GPU arithmetic
regrouping from restoring the unrepresentable product; individual moment sums must still fit float32.
Each eligible edge marginal's exact range is checked independently of its rounded weighted mean;
if either marginal is constant, its variance and the Pearson coefficient are undefined (NaN).</p>
<p><code>GPURoseStatistic</code> consumes planar line starts and ends. Its required
<code>GPUCircularStatisticsContract</code> makes directional versus axial interpretation, radians or degrees, angular
origin, and equal-width bin count explicit. It reports count, mean angle, resultant length,
circular variance, Rayleigh z, and the weighted Rose bins for every group, in
<code>output: {summary, bins}</code>. The descriptive mean, resultant length, variance and bins use the
positive finite <code>weights</code>; invalid lines or weights are excluded. The descriptive resultant is
clamped to <code>[0,1]</code> before publication and circular variance <code>1 - resultant</code>, so rounding identical
non-cardinal directions cannot publish a negative variance. Rayleigh z uses <strong>each valid
segment once</strong>, with unweighted resultant $\\bar R_0$ and valid segment count $n$:</p>
<p>$$z = n\\bar R_0^2 = \\frac{(\\sum_i\\cos\\phi_i)^2 + (\\sum_i\\sin\\phi_i)^2}{n}.$$</p>
<p>Here $\\phi_i=\\theta_i$ for directional data and $2\\theta_i$ for axial data. This corrects the
previous use of total descriptive weight as sample size: metres of street are not independent
observations, and changing their units must not change z. Weighted descriptive <code>resultantLength</code>
is distinct from $\\bar R_0$. No p-value is returned. Under independent uniform directions the
usual <a href="https://github.com/circstat/circstat-matlab/blob/master/circ_rtest.m">Rayleigh approximation</a>
is $p\\approx e^{-z}[1+(2z-z^2)/(4n)-(24z-132z^2+76z^3-9z^4)/(288n^2)]$;
spatially dependent street segments do not establish that null assumption. This planar rose is
separate from <a href="https://pysal.org/giddy/generated/giddy.directional.Rose.html">giddy Rose</a>, which
forms directional LISA vectors and uses permutations of sector counts for inference.</p>
<h3 id="gpuazpregions"><code>GPUAZPRegions</code></h3>
<p><code>GPUAZPRegionsOperation</code>, <code>CPUAZPRegionsOperation</code> and <code>computeAZPRegionsOnCPU</code> are its GPU graph, CPU graph and pure CPU forms.</p>
<p><code>GPUAZPRegions</code> is a greedy AZP with batched moves: a bounded, deterministic local search from
caller-supplied contiguous labels with no tabu list, annealing or reactive escape, so it stops at the
first local optimum and the result depends on <code>initialLabels</code> (for several starts, run several
instances from different initial partitions and keep the smallest <code>objective</code>). Each round every row
finds its best improving move (the largest reduction of the within-region sum of squares from leaving
its region for an adjacent one) and the round applies an independent set of them at once: every region
takes part in at most one selected move, chosen by gain and then by a stable seed-keyed row order
(two atomic-max claim passes over the regions), so the selected gains add up exactly and the objective
falls strictly every round. Each destination must first pass its own relative gain cutoff
(<code>4e-6</code> times its four squared-moment terms); the row then ranks only those admissible destinations.
A lower-gain destination remains eligible when a higher-gain destination fails its own cutoff.
The best admissible move of a round is always selected, so a round without a move is
the local optimum. Contiguity is kept by a <strong>local articulation test</strong> instead of a search of the whole
source region: a row may leave region A only when its A-neighbors stay connected to each other through
rows of A within two steps of it (at most 128 rows, scanning neighbor lists of at most 64 entries;
a larger neighborhood or a hub refuses the
move). The test is sufficient, never necessary, so a region never becomes disconnected, but a safe
move whose reconnecting path is longer is refused: the result is a local optimum with respect to the
moves that pass the test, not necessarily to every contiguity-preserving move (on random lattice
partitions the test refuses about 1% of the safe moves). A row only moves to the region of one of its
neighbors, which keeps the destination connected. The initial labels are checked on the GPU as well: a
region that is not connected adds its extra components to <code>invalidCount</code> and the search does not run.
The operator publishes <code>output: {labels, objective, status}</code>: the final within-region sum of squares
(the same quantity as <code>withinSumOfSquares</code> of <code>GPURegionPartitionEvaluation</code> on the same table,
recomputed from the returned labels) plus packed iteration, convergence, iteration-limit, and
invalid-count status. <code>iterationCount</code> counts the rounds that applied at least one move, not single
moves; <code>maximumIterations</code> is a hard compile-time bound on rounds (a round applies many moves, so far
fewer are needed than the single moves of earlier versions). The seed is per frame: the one-word
<code>parameters</code> view written with <code>getGPUAZPRegionsParameterValues({seed})</code> fixes tie order, so a new seed
is a buffer write. Optional <code>extensiveValues</code> and <code>extensiveThreshold</code> forbid a move that would leave
the source region below the threshold (the max-p constraint). A multi-start AZP is deferred: one
instance already costs <code>maximumIterations</code> rounds of row-parallel work, so parallel starts would
multiply the dispatch count rather than fill idle lanes. AZP accepts 1–8 attribute columns, 1–256
move rounds, and a region capacity of 2 through the input row count. At a 128 MiB storage binding
limit, the attribute and region tables each hold at most 33,554,432 words and the input CSR has at
most 16,777,216 neighbor slots. After the local optimum the one-thread round-finish kernel zeroes a GPU-written indirect
dispatch, so the remaining rounds launch only that kernel.</p>
<p>The AZP CPU twin obeys the same explicit <code>maximumIterations</code> bound. Its pure function defaults to
256 rounds when the budget is omitted. A successful batch on the last permitted round reports
<code>converged = 0</code> and <code>iterationLimitReached = 1</code>; a no-move round must execute to prove convergence.</p>
<p><code>GPUAZPRegions</code>, <code>GPUMaxPRegions</code> and <code>GPUWardRegions</code> share two input rules. <strong>Attributes are
standardized by default</strong> (<code>standardize</code>, default true): each column becomes a z-score over its finite
rows with the population standard deviation (divisor <code>n</code>, the <code>sklearn</code> <code>StandardScaler</code> convention),
a constant column becomes zero, and <code>objective</code> is in z-score units. Pass <code>standardize: false</code> for the
raw-unit behavior of earlier versions (a default change). The shared standardizer also used by the
minimum spanning forest rescales extreme finite columns by a power of two before centering, so
squaring their deviations does not overflow or underflow float32. A nonconstant column remains
informative after a change of units; float32 input quantization and device subnormal flushing still
apply. Mean terms retain input-subtraction, summation and division residuals in two float32 lanes,
including through the fixed workgroup reduction. Variance and final scores subtract that split
mean directly, preserving genuine small positive and negative residuals. Variance terms use
pairwise lane sums followed by the fixed workgroup tree.
The AZP, Max-P and Ward CPU twins likewise treat only zero population deviation as a
constant column; a small nonzero deviation retains the column's information.
<strong>Adjacency is undirected</strong>: row <code>i</code> is
adjacent to <code>j</code> when either row lists the other, so directed (for example k-nearest-neighbor) weights
are symmetrized inside the operator with <code>GPUSpatialWeightsTranspose</code>; weights whose
<code>information.symmetric</code> is <code>true</code> skip that pass. All three take a per-frame <code>uint32</code> <code>parameters</code>
view holding <code>[seed]</code> (<code>getGPUAZPRegionsParameterValues</code>, <code>getGPUWardRegionsParameterValues</code>,
<code>getGPUMaxPRegionsParameterValues</code>) and write <code>output: {labels, objective, status}</code>.</p>
<p>AZP and Max-P suppress their partitions when either supplied <code>weights.status.overflow</code> or
<code>weights.status.candidateOverflow</code> is nonzero: labels are <code>0xffffffff</code>, the objective is NaN,
and every status word is zero (including <code>converged</code>/<code>feasible</code>). Their CPU functions accept
the same scalar arrays in <code>input.status</code>, and both operation forms accept optional graph value
names in <code>weights.status</code>. Loss is unavailable adjacency, not an invalid feature. Clearing the
flags on a later submission restores ordinary computation, including repeated <code>1 → 0 → 1</code> changes
on the same compiled graph and flag buffer. Declared props and weights/status/output fields are
captured once, including inherited or non-enumerable getters. The captured maps keep their
construction-time identities while the buffers remain per-frame inputs.</p>
<p>{/* parameters: GPUAZPRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuazpregions-parameters"><code>GPUAZPRegions</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUAZPRegions</code>.</p>
<ul>
<li>Packer: <code>getGPUAZPRegionsParameterValues(settings?)</code>, writes <code>GPU_AZP_REGIONS_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAZPRegionsParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Reproducible tie-order seed, an integer in <code>[0, 2^32 - 1]</code>. Defaults to 0. Record the seed used to create <code>initialLabels</code> next to it.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuwardregions"><code>GPUWardRegions</code></h3>
<p><code>GPUWardRegionsOperation</code>, <code>CPUWardRegionsOperation</code> and <code>computeWardRegionsOnCPU</code> expose the same merge schedules and round budgets.</p>
<p><code>GPUWardRegions</code> begins with one region per row and repeatedly merges the adjacent pair with the
smallest Ward increase in within-region squared error. <code>targetRegionCount</code> and <code>maximumIterations</code>
bound the search; disconnected weights can stop it before the target, which is reported through
<code>output.status</code> (<code>GPU_WARD_STATUS_LAYOUT</code>).</p>
<p>Both schedules accept 1–8 attribute columns and a target of 1 through the input row count. The
iteration budget is at most the input row count minus the target. At a 128 MiB storage binding
limit, the input CSR is capped at 16,777,216 neighbor slots and the region table at 33,554,432 words.</p>
<p>The Ward CPU twin obeys the same explicit round budget, including zero. With zero rounds and valid
input it returns the singleton partition and reports the iteration limit unless the target is already
met. Invalid input sets <code>invalidCount</code> and leaves both <code>converged</code> and <code>iterationLimitReached</code> zero,
including at a zero-round budget, for both merge schedules and operation forms. The pure CPU function
defaults to <code>rowCount - targetRegionCount</code> rounds when the budget is omitted.</p>
<p>Ward captures declared options, output maps and adjacency status fields by property read at
construction, including inherited/non-enumerable getters. Later caller-map changes cannot remove
a declared loss flag; buffer contents remain per-frame inputs.
Both Ward operation forms require each supplied <code>weights.status.overflow</code> or <code>candidateOverflow</code>
value name to be a nonempty string. Omit an unused flag; an empty string is rejected rather than
silently disconnecting loss propagation.
With <code>standardize: false</code>, both GPU and CPU Ward keep each region's feature offsets relative to
its own representative row. A merge rebases the absorbed offsets to the retained representative;
costs combine the two representative values and offset means. The objective stays in raw squared
units. A distant first row does not erase differences among other rows, and representable
translations retain the earlier small-difference behavior. The raw GPU region table holds
<code>rows * (2 * columnCount + 2)</code> float32 words; the standardized table holds
<code>rows * (columnCount + 1)</code> words. Each must fit <code>getGPUWardMaximumRegionTableWordCount(device)</code>.</p>
<p>Ward suppresses partition outputs if either <code>weights.status.overflow</code> or
<code>weights.status.candidateOverflow</code> is nonzero: every label is <code>0xffffffff</code>, <code>objective</code> is NaN,
and iteration/convergence fields are zero. The flags retain their separate final-output and
candidate-loss meanings; neither contributes to <code>invalidCount</code>. Both operation forms accept the
same optional <code>weights.status</code> graph values; the pure CPU function accepts corresponding uint32
arrays in <code>input.status</code>. Clearing both flags on a later submission permits merging again.</p>
<p><code>GPUWardRegions</code> has a compile-time <code>mergeSchedule</code>. The default <code>'sequential'</code> applies one merge per
unrolled iteration (always the globally cheapest adjacent pair), so reaching <code>k</code> regions from <code>n</code> rows
needs <code>n - k</code> iterations. <code>'mutual-nearest'</code> makes every iteration a round: each region finds its cheapest
adjacent region (Ward increase, ties by the same seed-keyed pair order), and every pair that chose each
other merges at once. Many graphs need far fewer rounds than sequential merges, but a star graph
needs <code>n - k</code> rounds because only the center and its chosen leaf are reciprocal. <code>maximumIterations</code>
is an upper bound on rounds, not a logarithmic convergence guarantee. When a round would pass
<code>targetRegionCount</code>, exact radix selection keeps only the cheapest pairs in the total order. Above
4,096 rows, counting and byte-wise radix histograms run across multiple workgroups. <code>status[iterationCount]</code>
still counts merges, <code>objective</code> is still the sum of the merges' Ward increases (the within-region sum of
squares of <code>labels</code>), and a <code>status</code> view of five words receives the number of rounds in word
<code>GPU_WARD_ROUND_COUNT_STATUS_WORD</code>. It is opt-in because the result can differ from <code>'sequential'</code>. Without
contiguity constraints (complete adjacency) Ward's linkage is reducible, so both schedules build the same
dendrogram and agree whenever the target is a natural cut (every merge below it is cheaper than every
merge above it, as for well separated clusters), which the <code>scipy.cluster.hierarchy.ward</code> fixture checks.
At other targets a round can merge a costly reciprocal pair before a cheaper pair that exists only after
other merges of the same round, so the partitions differ; with contiguity constraints Ward can also have
inversions (a merged region can be cheaper to join than its parts), which makes them differ further.
Either result is a valid contiguous partition with an exact objective.</p>
<p>Both schedules contract a GPU-resident graph of unique undirected region pairs after each merge or
round. Internal edges and duplicate boundary pairs are discarded, edge dispatches shrink with the
active edge count, and one Ward cost is shared by both endpoints. Costs are recomputed only when an
endpoint's region moments changed. Merges update parent links; dense row labels are published once
at the end with race-free pointer doubling. These changes retain each schedule's seeded tie order
and moment arithmetic. The sequential schedule still has <code>n - k</code> dependent merge decisions, and
contraction adds scratch and dispatch overhead, so small inputs do not imply a speedup.</p>
<p>{/* parameters: GPUWardRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuwardregions-parameters"><code>GPUWardRegions</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUWardRegions</code>.</p>
<ul>
<li>Packer: <code>getGPUWardRegionsParameterValues(settings?)</code>, writes <code>GPU_WARD_REGIONS_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWardRegionsParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Reproducible tie-order seed, an integer in <code>[0, 2^32 - 1]</code>. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumaxpregions"><code>GPUMaxPRegions</code></h3>
<p><code>GPUMaxPRegionsOperation</code>, <code>CPUMaxPRegionsOperation</code> and <code>computeMaxPRegionsOnCPU</code> expose the GPU graph, CPU graph and pure CPU routes.</p>
<p><code>GPUMaxPRegions</code> is a parallel multi-seed Max-P: <code>startCount</code> (compile time, default 16, at most 64)
independent constructions share every dispatch. Each start plants many region seeds at once and grows all
regions together in gated rounds, so there is no row cap. A <em>seed wave</em> plants a seed at every
unassigned row that is a local minimum of its Philox 4x32-10 key of <code>(row, start; seed)</code> (seed read from
<code>parameters</code>) among the unassigned rows next to it, is not next to a growing region and is below the
wave's key cut; the first wave cuts to about <code>0.4 / s</code> of the rows, with <code>s = ceil(threshold / mean(extensiveValues))</code> the expected region size, later waves cut 1.3 times as many, and a wave starts
when no region is growing or <code>ceil(s / 2)</code> rounds after the previous one. Each growing region then claims
one frontier row per round: rows offer themselves with a key made of their number of unassigned
neighbors (fewest first, which keeps regions compact) and their squared distance to the region mean, a
region keeps its smallest key and a row offered by several regions joins the smallest. Region sums are
updated by their single owner, so no float atomics are involved. A region that reaches the threshold
stops, and a region with no frontier left under the threshold is marked failed. The rows of failed
regions and rows that no region reached then join the most similar adjacent completed region in
label-propagation rounds; a failed region with no completed neighbor stays and is reported in the
status. The returned start has the fewest under-threshold regions, then the most regions, then the
smallest within-region sum of squares of all grown regions (frozen before enclave rows join,
including regions that are subsequently absorbed in full), then the lowest
start index; the status reports the region count, any infeasible remainder, the <code>selectedStart</code> and the
<code>improvementIterationCount</code> (successful rounds applying at least one move, rather than reassigned
rows; formerly named <code>improvementMoveCount</code>), and <code>objective</code> is the exact within-region sum of squares of the returned
labels. <code>maximumIterations</code> bounds refinement rounds on both CPU and GPU; a round can move several
independent rows. With <code>maximumIterations > 0</code> (default 0) the selected construction is refined by greedy AZP
moves that leave each donor at or above the threshold, which lowers <code>objective</code> at the same region
count (the AZP phase reads the same <code>parameters</code> view); spopt's <code>MaxPHeuristic</code> anneals instead.
After refinement, <code>feasible</code> and <code>infeasibleRegionCount</code> are recomputed from the returned
memberships; a receiving region can repair a deficit and become feasible.</p>
<p>The original six <code>GPU_MAX_P_STATUS_LAYOUT</code> words remain unchanged: <code>regionCount</code>, <code>feasible</code>,
<code>infeasibleRegionCount</code>, <code>invalidCount</code>, <code>selectedStart</code>, <code>improvementIterationCount</code>.
Optional <code>output.evidence</code> adds five
<code>uint32</code> words (<code>GPU_MAX_P_EVIDENCE</code>): <code>constructionLimitReached</code>, <code>constructionSettled</code>,
<code>improvementEnabled</code>, <code>improvementConverged</code>, <code>iterationLimitReached</code>. Read them with
<code>decodeGPUMaxPRegionsEvidence</code>, which accepts typed words or packed bytes and rejects missing/partial
words. CPU results expose the same evidence. Settled construction is not a proof of global
infeasibility; unfinished growth or possible enclave absorption sets the construction limit word.
Disabled improvement has both improvement convergence and limit words zero, unlike exhausted
improvement. Invalid input or adjacency loss clears all evidence, with recovery after loss clears.
Requesting evidence adds probe/reduction/publication and loss-suppression nodes to the construction
budget; omission preserves the no-evidence admission contract.</p>
<p>Both CPU and GPU limit growth to <code>min(maximumGrowthSteps, 2 * rowCount + 2)</code> rounds and enclave
assignment to <code>min(maximumGrowthSteps, rowCount + 1)</code> rounds. At the limit they publish the current
partition: unreached rows become singleton regions, unfinished regions contribute to
<code>infeasibleRegionCount</code>, and <code>feasible</code> is zero while any under-threshold region remains.
An unreached singleton whose own extensive value meets the threshold is feasible, including
when a short seed-wave budget left it unassigned.
After enclave propagation, each unfinished remainder is split only across disconnected
components. A connected remainder stays together even if its seed was absorbed. A retained
component keeps the original ID (the seed's component when the seed remains, otherwise the
component with the smallest row); extra components use their smallest row before dense label
publication. Completed regions keep their memberships. Raising <code>maximumGrowthSteps</code> permits
more enclave propagation before this component check.</p>
<p>The rounds are unrolled to <code>maximumGrowthSteps</code> (compile time, default 256, at most 4096) and gated on
the GPU, so rounds after the construction has settled launch nothing and every dispatch is
<code>O(startCount * (rowCount + neighborCount))</code>. Max-P accepts 1–8 attribute columns, 1–64 starts,
1–4,096 growth steps, and 0–256 improvement rounds. Its seeding estimate is capped at 1,048,576
rows. At a 128 MiB storage binding limit, input CSR capacity is at most 8,388,608 neighbor slots.
A region claims one row per round, so a region needing more
rows than <code>maximumGrowthSteps + 1</code> cannot complete during growth (one seed plus at most one added row
per round) and is reported under the threshold unless enclave assignment absorbs it; seed waves are spaced
half an expected region apart, so raise <code>maximumGrowthSteps</code> (nine command nodes per round) when the
threshold needs regions of more than about <code>maximumGrowthSteps / 4</code> rows. The seven per-start row
buffers use <code>startCount * rows * (2 * columnCount + 12) * 4</code> bytes in total; each must fit one
storage binding. This includes the two component planes for unfinished remainders. Standardization,
adjacency, scans and final evaluation/refinement need additional scratch, and the unrolled
construction obeys the command-node budget. Against <code>spopt</code>'s
<code>MaxPHeuristic</code> (test/oracles/statistics-max-p.py, spopt 0.8.0, lattices and Delaunay graphs of 144 to
900 rows) the construction reaches 0.975 to 1.04 of spopt's best region count with every region at the
threshold and contiguous; its objective before the optional AZP improvement is up to 1.55 times spopt's
annealed objective.</p>
<p>{/* parameters: GPUMaxPRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumaxpregions-parameters"><code>GPUMaxPRegions</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMaxPRegions</code>.</p>
<ul>
<li>Packer: <code>getGPUMaxPRegionsParameterValues(settings?)</code>, writes <code>GPU_MAX_P_REGIONS_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMaxPRegionsParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Reproducible seed of the random seed-row order of every start (and of the improvement phase's tie order), an integer in <code>[0, 2^32 - 1]</code>. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocationallocation"><code>GPULocationAllocation</code></h3>
<p>The direct contributor selects facilities; its named graph and CPU forms below retain the same cost and status contracts.</p>
<p><code>GPULocationAllocation</code> consumes a row-major demand-by-facility cost matrix and implements bounded
greedy p-median, maximum-coverage, and set-covering selection. Pair it with
<code>GPUNetworkCostMatrix</code> for network costs, or provide any dense cost matrix (<code>costs</code>) or a sparse one
(<code>sparseCosts</code>, below). Outputs include selected facility flags, nearest assignments, the objective, uncovered demand count, completion, and invalid
input count. The contributor keeps selection on the GPU, but it does not claim the integer-programming
optimum or application-specific facility constraints of a packaged solver.</p>
<p>Construction captures numeric options, nested output maps, weights and evidence bindings, and the
<code>sparseCosts.offsets</code>, <code>sparseCosts.facilities</code> and <code>sparseCosts.costs</code> views. Reassigning a field such
as <code>sparseCosts.costs</code> after construction leaves the original view bound. The captured buffers’
contents remain live per submission. <code>GPULocationAllocationGraphOperation</code>,
<code>CPULocationAllocationOperation</code> and <code>computeLocationAllocationOnCPU</code> provide the named GPU graph,
CPU graph and pure CPU forms. <code>addNetworkLocationAllocationAdapter</code> consumes a labelled network
matrix with explicit facility axis and trip direction, forwarding finality and horizon independently.
It transposes a facility-row matrix for the demand-major consumer. Existing <code>assignments</code> are
facility row indices; the adapter's facility-node map and optional <code>assignmentNodes</code> translate those
rows back to network nodes. Only facility rows require one individual start node per row, without
<code>startRows</code>. The adapter accepts grouped demand starts with <code>facilityAxis: 'columns'</code>.
For facilities in columns, assignments map through <code>targetNodes</code>, or directly to the column index
when no target-node map is supplied. For facilities in rows, assignments map through <code>startNodes</code>.
When the matrix supplies <code>sourceComplete</code>, both it and <code>converged</code> must be nonzero for the matrix
to certify completion. All matrix and allocation views must belong to the target graph. Keep
writable views, including <code>assignmentNodes</code>, clear of the logical byte ranges of inputs and other
outputs. The adapter checks the supplied view shapes and storage bindings before adding nodes or
allocating scratch. The mapping pass requires <code>assignmentNodes</code> to use a different backing buffer
from <code>assignments</code> and the facility-node map it reads.</p>
<p>Read the full seven-word status in order: selected facility count, uncovered demand count,
completion, invalid input count, improving swaps applied, swap convergence, swap iteration limit.
Supplied <code>costsComplete</code> (one <code>uint32</code>) and <code>costLimit</code> (one <code>float32</code>, in matrix cost units) are
independent evidence: a zero certificate or an insufficient/NaN horizon clears completion.
A supplied coverage horizon must reach <code>coverageDistance</code> for maximum coverage and set covering;
unrestricted p-median requires <code>+Infinity</code>. The horizon is checked even without <code>costsComplete</code>.
Omitting evidence keeps the supplied-matrix assumption; it does not certify an unfinished search.
For true costs <code>[0, 2]</code>, a visible matrix <code>[0, Infinity]</code> at horizon 1 cannot certify coverage at
cutoff 4, even if the network search converged within its horizon. At horizon 2 the full matrix
covers both unit demands and the numerical objective recovers to 2, but completion remains zero:
the supplied horizon still does not certify every cost up to the requested cutoff. The three
submissions give:</p>
<table>
<thead>
<tr>
<th>Matrix horizon</th>
<th>Objective</th>
<th>Complete</th>
</tr>
</thead>
<tbody>
<tr>
<td>1</td>
<td>1</td>
<td>0</td>
</tr>
<tr>
<td>2</td>
<td>2</td>
<td>0</td>
</tr>
<tr>
<td>4</td>
<td>2</td>
<td>1</td>
</tr>
</tbody>
</table>
<p>This assumes valid input and a nonzero supplied <code>costsComplete</code>; the horizon is independent evidence.
Certified input, completed selection, swap convergence and global optimality are distinct claims.
Completion of greedy selection does not certify swap convergence. For example, a one-swap budget
can yield <code>[2, 0, 1, 0, 1, 0, 1]</code> while a second improving swap remains; increasing the budget enough
to apply that swap and check its neighbors can yield <code>[2, 0, 1, 0, 2, 1, 0]</code>. Dense and sparse costs,
the contributor, and both graph operation forms use the same word meanings.</p>
<h4 id="gpuboundedfacilityallocation"><code>GPUBoundedFacilityAllocation</code></h4>
<p><code>GPUBoundedFacilityAllocation</code> has a separate three-word status: unassigned demand rows, valid
input, global-optimum certificate. A valid feasible p-center result gives <code>[0, 1, 1]</code>; greedy
capacitated p-median gives <code>[0, 1, 0]</code>. One demand row exceeding every available selected capacity
gives <code>[1, 1, 0]</code>. A zero certificate in capacitated mode reflects its demand-order greedy rule.
Its separate one-word <code>contributor.status.complete</code> certifies
valid enumeration on complete supplied costs. Supplied <code>costsComplete</code> must be nonzero and a
supplied <code>costLimit</code> must be <code>+Infinity</code> for either unbounded objective. Bind a caller-owned
one-row <code>uint32</code> certificate destination through <code>output.ports.status.complete</code>. Incomplete evidence clears
this word and the p-center optimum word while preserving local diagnostics; clearing loss and
restoring the horizon restores certification on resubmission. Read the original three diagnostic
words and the separate word with <code>decodeGPUBoundedFacilityAllocationStatus(statusRead, completeRead)</code>.
It accepts <code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code> reads and rejects short/partial layouts;
local valid-input or unassigned counts alone do not certify a complete decision.
Negative demand is invalid: one p-center demand row of -1 gives <code>[1, 0, 0]</code>. General allocation's
<code>invalidCount</code> counts invalid entries, not just their presence or the number of affected rows.
Two costs of -1 and NaN in one row of a three-demand matrix give full status
<code>[0, 3, 0, 2, 0, 0, 0]</code> in both dense and sparse forms, before any selection or swaps run.</p>
<p>Set covering scores a facility by the number of uncovered demand rows it would cover, not by their
weight: as in <code>spopt</code>'s <code>LSCP</code>, every reachable row must be covered, including a row whose
<code>demandWeights</code> entry is 0. <code>demandWeights</code> enters the p-median and maximum-coverage objectives only.</p>
<p>A <code>+Infinity</code> cost marks an unreachable demand-facility pair. Unreachable demand is never summed
into the p-median objective: the objective is the weighted cost of the reachable rows, the
unreachable rows are counted in <code>uncoveredDemandCount</code> (not <code>invalidCount</code>, which marks invalid input
and stops the run), their assignment is <code>0xffffffff</code> and their <code>assignedCosts</code> entry is <code>+Infinity</code>.
Greedy and swap steps compare p-median candidates lexicographically, first by the demand weight left
unreachable and then by the reachable cost, so one unreachable row cannot swamp the float32 cost
differences of the others.</p>
<p>After the greedy construction, p-median and maximum coverage run a Teitz-Bart vertex-substitution
(swap) phase, bounded by <code>maximumSwapIterations</code> (compile-time, integer 0 to 1000, default 100; 0 is
pure greedy; set covering has no swap phase). Each iteration scores every (selected facility, unselected
candidate) swap in parallel, applies the single best strictly improving swap (ties go to the lowest
selected facility, then the lowest candidate) and stops when none improves. A swap must gain more than
1e-6 of the objective scale, which keeps f32 summation noise from cycling. It needs
<code>maximumFacilityCount * facilityCount &#x3C;= 2^24</code> (scores are kept per pair). The <code>status</code> output now has seven words: after the four earlier ones,
<code>swapIterationCount</code> (swaps applied), <code>converged</code> (1 when no improving swap remains, so the result is a
swap-local optimum) and <code>iterationLimitReached</code> (1 when the budget was used up, so local optimality is
not verified); all three are 0 when the phase is off. Behavior change: swaps are on by default, so
p-median and coverage results can differ from (and are never worse than) the old greedy result, and
<code>output.status</code> must hold seven words. Greedy maximum coverage alone has the <code>(1 - 1/e)</code> guarantee
relative to the optimum (Nemhauser, Wolsey and Fisher), which the swap phase preserves because it never
lowers the covered weight; greedy p-median has no constant-factor guarantee. With certified costs,
a permitted round finding no improvement above the implemented threshold certifies a swap-local
optimum for p-median or maximum coverage. Greedy completion, a disabled swap phase or budget
exhaustion alone does not certify that optimum. For example, facilities covering <code>{0,1,3,4}</code>,
<code>{0,1,2}</code> and <code>{3,4,5}</code> with six unit demands and two selections give greedy coverage 5; one swap
can raise coverage to 6. A swap-local certificate still does not establish the integer-programming
optimum. It is checked against a brute-force optimum on small
instances, and p-median against a randomized weighted fixture with <code>+Infinity</code> entries whose exact optimum
comes from the integer program solved by <code>scipy.optimize.milp</code> (generator and package versions in
<code>test/oracles/p-median-oracle.py</code>).</p>
<p>Swap scoring uses the Whitaker fast-interchange gain decomposition in the form of Resende and Werneck
("A fast swap-based local search procedure for location problems", Annals of Operations Research,
2007). With <code>d1</code> and <code>d2</code> the cost of a demand row to its nearest and second-nearest selected facility,
<code>w</code> its weight and <code>c(i, j)</code> the cost of candidate <code>i</code> to row <code>j</code>, swapping out <code>r</code> for <code>i</code> changes the
p-median cost by <code>gain(i) - loss(r) + extra(i, r)</code>, where <code>gain(i)</code> sums <code>w * max(0, d1 - c(i, j))</code> over
all rows, <code>loss(r)</code> sums <code>w * (d2 - d1)</code> over the rows served by <code>r</code>, and <code>extra(i, r)</code> sums
<code>w * (d2 - max(c(i, j), d1))</code> over the rows served by <code>r</code> with <code>c(i, j) &#x3C; d2</code>. Unreachable rows keep the
lexicographic rule: a separate reachable-weight term (which <code>d2 = +Infinity</code> and a newly reached row
feed) takes precedence over the cost term. Maximum coverage has the same shape with <code>gain(i)</code> the weight
of the uncovered rows <code>i</code> covers, <code>loss(r)</code> the weight covered only by <code>r</code>, and <code>extra(i, r)</code> the part of
it that <code>i</code> also covers. One thread scores all <code>maximumFacilityCount</code> swaps of one candidate in a single
ascending pass over that candidate's costs, writing only its own pair entries (no atomics), and a
fixed workgroup tree sums the objective scale (sparse input: <code>loss(r)</code> too), so an iteration costs <code>O(facilityCount * demandCount)</code> work (dense) instead of <code>O(maximumFacilityCount * facilityCount * demandCount)</code> and the
sums do not depend on scheduling. The earlier per-pair kernels summed per-row differences; the
decomposition sums the same terms grouped differently, so the applied swap is the same except where
float32 summation order changes a near-tie, which the 1e-6 threshold guards (the small integer
fixtures in the specs sum exactly, and the specs require identical swaps). The dense kernel visits every row of a
candidate, so each row served by <code>r</code> adds its own net term <code>w * (min(max(c, d1), d2) - d1)</code> (and the
reachable weight it loses if neither <code>d2</code> nor <code>c</code> reaches it) instead of a separate <code>loss(r)</code> and
<code>extra(i, r)</code>; no large <code>d2</code> terms cancel, which a spec with <code>d2</code> about <code>1e7 * d1</code> checks in float32.
The sparse kernel cannot visit unlisted pairs, so it sums <code>loss(r)</code> per selected facility (one
workgroup each) and adds <code>extra(i, r)</code>. For a fully reachable solution the comparison cap described
below bounds the individual terms; float32 summation order can still change near-ties.</p>
<p>Every finite nonnegative cost is reachable, including values at or above <code>1e30</code>; only <code>+Infinity</code>
marks an unreachable pair. This rule applies to greedy scores, swaps and final assignments in both
representations. Assignment ties choose the lowest facility row. A coverage threshold of <code>+Infinity</code>
covers all reachable pairs and never covers unreachable pairs.</p>
<p>P-median greedy scores and swap cost totals, gains and tolerance comparisons use a common binary
scale when the complete weighted demand sum risks overflow. The cost exponent uses costs and
weights from the same demand row and excludes zero products, so unrelated maxima on
noncontributing rows do not erase small improvements. For p-median swaps, when every positive-weight
demand row is already reachable, the exponent instead bounds the weighted nearest costs for that
iteration, with headroom for the sparse sum of capped terms. Weighted comparison costs are capped
at twice that scaled objective before differences are formed: a larger cost cannot improve the
current solution. This prevents unused, enormous
fallback costs from erasing a small gain through scaling or sparse loss/extra cancellation. A swap
that can reach new positive-weight demand retains the full input product scale. These bounds affect
comparisons only; assigned costs and the reported objective remain in caller units.
Swap reach weights and maximum-coverage swap gains, losses, totals and tolerance likewise share a
weight exponent. The tolerance remains relative to the total demand weight, including uncovered
rows, even when its raw sum overflows.
This allows a representable improvement even when the previous objective overflows float32.
Assigned costs and the final objective remain in caller units;
score arithmetic retains the usual float32 rounding.
The CPU twin honors the same explicit or default swap budget. It reports a limit after the last
permitted applied swap, and convergence only when a permitted iteration finds no improvement.</p>
<p><code>sparseCosts</code> replaces the dense matrix with CSR rows: <code>offsets</code> (<code>demandCount + 1</code> non-decreasing
<code>uint32</code>, from 0 to the entry count), <code>facilities</code> (strictly ascending and below <code>facilityCount</code> within a
row) and <code>costs</code> (<code>float32</code>), with at least one entry; a pair that is not listed is unreachable
(<code>+Infinity</code>), and a coverage distance that is <code>+Infinity</code> does not cover unlisted pairs. Exactly one of
<code>costs</code> and <code>sparseCosts</code> is given. Every operation (greedy p-median, maximum coverage, set covering and
the swap phase) supports it and gives the result of the equivalent dense matrix. Violations of the CSR
structure, NaN or negative costs count in <code>invalidCount</code>. The GPU builds the facility-major transpose
once (a stable radix sort of the entries by facility and a binary search of the segment offsets), which
the facility-side loops read, so greedy scores and swap candidates scan only the listed pairs and the
work scales with the entry count; hub rows are validated with the shared load-balanced loop, and the
demand loops scan the shorter of the row and the selected-facility list. The dense <code>demand rows x facilityCount</code> limit no longer applies: the entry count is at most
<code>getGPULocationAllocationMaximumSparseEntryCount(device)</code> (16,777,216 on a default device, the 8-byte
transpose entry in one 128 MiB binding), the demand row count <code>offsets.length - 1</code> at most
<code>getGPULocationAllocationMaximumDemandCount(device)</code>, and the facility count and swap pair limits are
unchanged.</p>
<p>Selected-facility lists are compacted deterministically in ascending facility-row order with
256-lane scan/scatter passes. Each compiled swap round contributes <code>6 + 2 * L</code> command nodes,
where <code>L</code> counts the facility scan level and repeated ceil-divisions by 256 until at most 256
entries remain. <code>estimatedCommandNodeCount</code> includes these passes and the independent final
completeness check when either evidence port is supplied; construction must fit the shared
32,768-node budget (<code>GPU_MAXIMUM_COMMAND_NODE_COUNT</code>). See the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpulocationallocation-command-node-budget">allocation command-node budget</a>
for the formula and examples. Once no swap improves, two one-thread launches remain per compiled swap
round: the apply kernel and the list-dispatch publisher, which disarms the cooperative compaction
passes. The other gated passes do not launch. Maximum coverage and set covering also gate
greedy scoring after a step chooses nothing.</p>
<p><code>alternative</code> (compile-time; a change recompiles) selects the tail, with esda's definitions. With <code>R</code>
permutations, <code>g</code> is the number of simulated values <code>>= observed</code> and <code>l</code> the number <code>&#x3C;= observed</code>:</p>
<table>
<thead>
<tr>
<th><code>alternative</code></th>
<th>pseudo p-value</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'directed'</code> (default)</td>
<td><code>(min(g, R - g) + 1) / (R + 1)</code>, the previous behavior</td>
</tr>
<tr>
<td><code>'greater'</code></td>
<td><code>(g + 1) / (R + 1)</code></td>
</tr>
<tr>
<td><code>'lesser'</code></td>
<td><code>(l + 1) / (R + 1)</code></td>
</tr>
<tr>
<td><code>'two-sided'</code></td>
<td><code>min(2 (min(g, l) + 1) / (R + 1), 1)</code></td>
</tr>
<tr>
<td><code>'folded'</code></td>
<td><code>(f + 1) / (R + 1)</code>, <code>f</code> = number of simulated values with <code>abs(sim - mean) >= abs(observed - mean)</code></td>
</tr>
</tbody>
</table>
<p><code>exceedances</code> holds the numerator count of the chosen tail, and <code>significant</code> and the Benjamini-Hochberg
path use the same p-value. <code>'two-sided'</code> doubles the p-value against <code>'directed'</code> and cannot go below
<code>2 / (R + 1)</code>, so raise <code>permutations</code> when testing a small level.</p>
<p><code>'folded'</code> matches esda 2.10 exactly: <code>mean</code> is the mean of the <code>R</code> simulated statistics (the observed
value is excluded, as esda computes it from the reference distribution), ties count, and the test is
symmetric about that mean. The kernels run two sweeps over the same deterministic stream (a sum, then
the count); the other tails keep one. <code>'two-sided'</code> is not esda's definition: esda 2.10 places the
observed value at a percentile of the simulated statistics and counts simulations beyond the
interpolated percentiles, which would need every simulated value of a row stored and sorted. The two
can differ by a few counts (a 20-permutation fixture gives 3/21 in esda and 2/21 here). Use <code>'folded'</code>
when an undirected test must agree with esda.</p>
<p>On skewed data <code>'folded'</code> can flag far fewer rows than <code>'two-sided'</code>. With local Moran's I over a
right-skewed variable (hot spots on a low background), a low-value row's conditional distribution is
left-skewed, so its observed value sits in the short tail and the long tail holds simulations just as
far from the mean. Low-low rows that <code>'greater'</code> flags then mostly fail <code>'folded'</code>, while high-high rows
pass. esda 2.10 behaves the same: on a 1,500-point hot-spot field it flags 211 rows with <code>'folded'</code> and
551 with <code>'two-sided'</code>.</p>
<p>Random numbers come from Philox 4x32-10 counter streams, keyed by the 64-bit seed with the counter
<code>(block, row, permutation, tag)</code>. Results are therefore a pure function of the seed and inputs,
independent of the dispatch shape. The observed and simulated statistics run through the same f32
code, positive constant factors are dropped from the comparisons, and exceedances are integers. The
significance and BH tests compare correctly rounded f32 products, never quotients. Global pair sums
use fixed-shape workgroup trees. Every output is bitwise reproducible for a seed.</p>
<p>Maximum: all limits derive from the device's <code>maxStorageBufferBindingSize</code>; the values below are for a default device (128 MiB). <code>GPUAZPRegions</code> and <code>GPUWardRegions</code> take at most <code>getGPURegionalizationMaximumSlotCount(device)</code> (<code>2^24</code>) <code>weights.neighbors</code> slots (AZP symmetrized adjacency and Ward contracted edge records hold 8 bytes per slot in one binding; Ward also reserves a hash table at exactly twice the input slot capacity) and <code>GPUMaxPRegions</code> at most <code>getGPUMaxPMaximumSlotCount(device)</code> (<code>2^23</code>, its AZP refinement symmetrizes again); <code>GPUAZPRegions</code> tables are at most <code>getGPUAZPMaximumTableWordCount(device)</code> (<code>2^25</code>) words. Ward's region table is at most <code>getGPUWardMaximumRegionTableWordCount(device)</code> (<code>2^25</code>) words: <code>rows x (columnCount + 1)</code> when standardized, <code>rows x (2 * columnCount + 2)</code> when raw. <code>GPULocationAllocation</code> takes at most <code>getGPULocationAllocationMaximumFacilityCount(device)</code> (<code>2^24</code>) facilities, <code>getGPULocationAllocationMaximumDemandCount(device)</code> (<code>11184810</code>) demand rows and <code>getGPULocationAllocationMaximumCostCount(device)</code> (<code>2^25</code>) cost entries.</p>
<p><code>GPUAZPRegions</code>: Improve contiguous starting regions by moving border tracts, returning region labels, the within-region sum of squares and status words.</p>
<p><a href="/luma-contributors/fn/azp-regions">View AZP regions (result)</a></p>
<p>The former 16-round budget stopped while improving moves remained; 32 rounds were also insufficient.
The example now allows 64 rounds, including a no-move round to establish convergence. A round
can move only one tract per participating region; the budget is not a count of full boundary sweeps.
Check <code>status[GPU_AZP_STATUS_LAYOUT.converged]</code> before interpreting the result as a local optimum under the bounded
connectivity test.</p>
<p><code>GPUMaxPRegions</code>: Grow as many contiguous regions as possible that each reach a minimum extensive total, returning labels, the within-region sum of squares and status words.</p>
<p><a href="/luma-contributors/fn/max-p-regions">View Max-p regions (result)</a></p>
<p><code>GPUWardRegions</code>: Merge adjacent tracts by smallest Ward cost into a target region count, returning labels and the within-region sum of squares.</p>
<p><a href="/luma-contributors/fn/ward-regions">View Ward regions (result)</a></p>
<p><code>GPULocationAllocation</code>: Choose p facilities from candidate tracts to minimize population-weighted cost, returning selected flags, nearest-facility assignments and the objective.</p>
<p><a href="/luma-contributors/fn/location-allocation">View Location allocation (result)</a></p>
<p><code>GPURoseStatistic</code>: Summarize planar line directions as a weighted rose, returning count, mean angle, resultant length, circular variance, Rayleigh z and sector bins.</p>
<p><a href="/luma-contributors/fn/rose-statistic">View Rose statistic (result)</a></p>
<p>The regionalization and location-allocation cards use community areas 1 to 8 (136 contiguous north-side
tracts) of the Chicago tract data, so the unrolled algorithms stay small. Their label values are
nominal identifiers, not scores. The location-allocation cost matrix is straight-line kilometres between
tract vertex-mean centres, prepared on the CPU as the input; the figure does not draw it.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPUAZPRegions <em>/}
{/</em> lens:GPULocationAllocation <em>/}
{/</em> lens:GPUMaxPRegions */}</p>
<p><code>GPUAZPRegions</code>:</p>
<p><a href="/luma-contributors/fn/azp-regions">View AZP regions (datum)</a></p>
<p><a href="/luma-contributors/fn/azp-regions">View AZP regions (formula)</a></p>
<p><a href="/luma-contributors/fn/azp-regions">View AZP regions (kernel)</a></p>
<p><a href="/luma-contributors/fn/azp-regions">View AZP regions (graph)</a></p>
<p><code>GPUMaxPRegions</code>:</p>
<p><a href="/luma-contributors/fn/max-p-regions">View Max-p regions (datum)</a></p>
<p><a href="/luma-contributors/fn/max-p-regions">View Max-p regions (formula)</a></p>
<p><a href="/luma-contributors/fn/max-p-regions">View Max-p regions (kernel)</a></p>
<p><a href="/luma-contributors/fn/max-p-regions">View Max-p regions (graph)</a></p>
<p><code>GPULocationAllocation</code>:</p>
<p><a href="/luma-contributors/fn/location-allocation">View Location allocation (datum)</a></p>
<p><a href="/luma-contributors/fn/location-allocation">View Location allocation (formula)</a></p>
<p><a href="/luma-contributors/fn/location-allocation">View Location allocation (kernel)</a></p>
<p><a href="/luma-contributors/fn/location-allocation">View Location allocation (graph)</a></p>
<p>{/* lens:GPURoseStatistic <em>/}
{/</em> lens:GPUWardRegions */}</p>
<p><code>GPUWardRegions</code>:</p>
<p><a href="/luma-contributors/fn/ward-regions">View Ward regions (datum)</a></p>
<p><a href="/luma-contributors/fn/ward-regions">View Ward regions (formula)</a></p>
<p><a href="/luma-contributors/fn/ward-regions">View Ward regions (kernel)</a></p>
<p><a href="/luma-contributors/fn/ward-regions">View Ward regions (graph)</a></p>
<p><code>GPURoseStatistic</code>:</p>
<p><a href="/luma-contributors/fn/rose-statistic">View Rose statistic (datum)</a></p>
<p><a href="/luma-contributors/fn/rose-statistic">View Rose statistic (formula)</a></p>
<p><a href="/luma-contributors/fn/rose-statistic">View Rose statistic (kernel)</a></p>
<p><a href="/luma-contributors/fn/rose-statistic">View Rose statistic (graph)</a></p>
<h3 id="gpucapacityconstrainedallocation"><code>GPUCapacityConstrainedAllocation</code></h3>
<p>Assign weighted planar demand to fixed facility sites with <code>GPUCapacityConstrainedAllocation</code>
from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Each point goes to the site that minimizes
<code>squaredDistance - weight</code>. Rounded ties favor the lowest enabled facility row. For raster-derived
demand, supply cell centers in the input affine's row order and convert density to total mass per
cell before upload.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format</th>
<th>Rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>demandPositions</code>, <code>facilityPositions</code></td>
<td><code>float32x2</code></td>
<td>One per demand point or facility</td>
</tr>
<tr>
<td><code>demandMass</code>, <code>capacities</code></td>
<td><code>float32</code></td>
<td>One per corresponding position</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>float32</code></td>
<td>Two, from <code>getGPUCapacityConstrainedAllocationParameterValues(stepSize, relativeTolerance)</code></td>
</tr>
<tr>
<td><code>output.facilityIds</code></td>
<td><code>uint32</code></td>
<td>One per demand point</td>
</tr>
<tr>
<td><code>output.achievedMass</code>, <code>output.weights</code></td>
<td><code>float32</code></td>
<td>One per facility</td>
</tr>
<tr>
<td><code>output.maximumRelativeCapacityError</code></td>
<td><code>float32</code></td>
<td>One</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>, <code>validity</code>, <code>approximation</code></td>
<td><code>uint32</code></td>
<td>One per field</td>
</tr>
</tbody>
</table>
<p>All views are single packed views. Use separate buffers for every output and keep them disjoint
from inputs. Supply coordinates in a common native planar frame, with finite components of absolute
value at most <code>2^50</code>. Use zero or positive normal float32 masses and capacities up to <code>2^100</code>. Both
totals must be positive and agree within <code>2e-5</code> relative to the larger total. The graph checks balance
once per submission using exact binary32 input masses. A zero-capacity site is disabled and publishes
zero achieved mass and weight <code>-Infinity</code>. A zero-mass point still receives a facility row.</p>
<p>Add the contributor with <code>graph.add(new GPUCapacityConstrainedAllocation(props))</code>. Set
<code>maximumIterations</code> at construction (0 to 128, default 64) for the number of dual updates after the
initial unweighted assignment. The graph supports 1 to 262,144 demand points and 1 to 64 facilities,
subject to device storage and dispatch limits. Update input values and the parameter view between
submissions. Choose <code>stepSize</code> in squared coordinate units, in <code>[2^-126, 2^100]</code>. A squared length
representative of the study region is a starting value. <code>relativeTolerance</code> is in <code>[0, 1]</code> and
defaults to <code>1e-3</code>.</p>
<p>Each update uses the capacity deficit divided by total capacity and scales the step by the inverse
square root of the one-based update number. A common offset keeps the first enabled site's weight
at zero. The kernels score all enabled sites per point and use sharded integer bins to accumulate
grouped mass exactly before rounding it for publication. The error threshold is inclusive and is
applied to the largest <code>abs(assignedMass - capacity) / capacity</code> over enabled sites using the exact
assigned mass. The separately rounded error diagnostic can overflow to <code>+Infinity</code>. Indirect
dispatches skip the remaining solve work once the stopping condition is met.</p>
<p>For valid inputs, <code>validity</code> and <code>approximation</code> are one. <code>converged</code> certifies that the published
assignments meet the tolerance before mass publication rounding. <code>iterationCount</code> is the number of
dual updates evaluated. If the budget ends first, <code>iterationLimitReached</code> is one and the outputs
describe the last evaluated diagram. Demand mass is indivisible, so a heavy demand row or
coincident facilities can make a tolerance infeasible. Float32 scoring can affect near ties.
Invalid submissions clear the status fields and publish <code>0xffffffff</code> facility IDs, zero achieved
mass, NaN weights and infinite error.</p>
<p>The power-diagram formulation follows <a href="https://www.inf.fu-berlin.de/inst/pubs/tr-b-92-09.abstract.html">Aurenhammer, Hoffmann and Aronov</a>.
The dual and cell-mass gradient are described by <a href="https://doi.org/10.4171/jems/889">Kitagawa, Mérigot and Thibert</a>.
This contributor uses damped subgradient ascent on sampled demand.</p>
<p>{/* lens:GPUCapacityConstrainedAllocation */}</p>
<p>{/* parameters: GPUCapacityConstrainedAllocation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpucapacityconstrainedallocation-parameters"><code>GPUCapacityConstrainedAllocation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUCapacityConstrainedAllocation</code>.</p>
<ul>
<li>Packer: <code>getGPUCapacityConstrainedAllocationParameterValues(stepSize, relativeTolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>stepSize</code> (<code>number</code>)</li>
<li><code>relativeTolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpusparsefacilitylocation"><code>GPUSparseFacilityLocation</code></h3>
<p>Use <code>GPUSparseFacilityLocation</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> to
open exactly <code>maximumFacilityCount</code> sites among planar candidates. Supply packed
<code>float32x2</code> candidate and demand coordinates in a common projected or local frame and
one finite nonnegative <code>float32</code> weight per demand row. Add the contributor with
<code>graph.add(producer)</code>.</p>
<p>The graph builds candidate-major compressed sparse rows (CSR) of demand points within
the inclusive Euclidean cutoff using the grid index. Supply a five-word <code>float32</code>
<code>parameters</code> view packed by <code>getGPUSparseFacilityLocationParameterValues({bounds, cutoffDistance})</code>.
The lattice bounds must contain every demand point. Candidates may be outside those bounds.
Each packed lattice span must be finite and at least 2^-126, including after subnormal
endpoints flush to zero. The cutoff range is 2^-63 through 2^39 in native units and
demand weights may be at most 2^39. Point, weight, parameter and optional seed contents
can change between submissions. Layouts, spatial context, objective, grid shape,
facility budget, iteration budget and start count are fixed at construction.</p>
<p>Bind distinct output buffers. <code>output.coverage.offsets</code> has one more row than the
candidate input. <code>demandRows</code>, <code>distances</code> and <code>weights</code> share an edge capacity. Only
the prefix ending at <code>output.coverage.status.count</code> is live. Each candidate row lists
ascending demand IDs with aligned Euclidean distances and original weights.
<code>requiredCount</code> is the number of pairs before truncation, saturated at the maximum
<code>uint32</code>. <code>overflow</code> flags truncation. A truncated row can retain a different subset
across runs, and overflow withholds the allocation.</p>
<p><code>maximum-coverage</code> maximizes total served weight. <code>p-median</code> first maximizes served
weight, then minimizes weighted Euclidean distance on the served subset. For usable
results, <code>selectedFacilities</code> contains exactly the requested number of one flags,
<code>assignments</code> gives the nearest open candidate with ties resolved by lower row, and
<code>assignedCosts</code> gives its distance. Unserved demand has assignment <code>0xffffffff</code>
and cost <code>+Infinity</code>. The scalar <code>coveredWeight</code> reports served weight in both modes.
The scalar <code>objective</code> reports covered weight for maximum coverage and weighted
distance on served demand for p-median.</p>
<p>The first start is greedy with ties resolved by lower candidate row. Each additional
start uses a one-row <code>uint32</code> seed to rotate an evenly spaced first pick, then finishes
greedily. The graph scores open-to-closed swaps in parallel on the sparse coverage lists
and verifies the winning gain with a separate GPU pass before applying it. It ranks
served weights and weighted distances using exact sums and products of the stored
float32 values, then rounds the winning totals once for publication. Swap ties prefer
the lower removed row, then the lower added row. Tied starts preserve the earliest result.</p>
<p>All nine status bindings across the coverage and allocation outputs are one-row
<code>uint32</code> views. Allocation <code>complete</code> certifies full coverage input and a usable fixed-size
selection. <code>approximation</code> identifies that selection as heuristic. <code>iterationCount</code>
totals applied swaps across starts. <code>converged</code> requires every start to verify local
convergence or every candidate to be open. <code>iterationLimitReached</code> marks exhaustion
of at least one start's budget before convergence is proved. Exhausted starts keep their
incumbents, and a zero swap budget gives a greedy result. If independent gain verification
disagrees with a proposed move, the start keeps its incumbent and clears convergence.
<code>invalidCount</code> counts nonfinite coordinate rows and invalid weight rows separately.
With usable lattice bounds, a demand outside them counts as invalid. Coverage overflow
or invalid input clears selection flags, emits missing assignments and publishes NaN totals.</p>
<p>Each point input can have up to 1,048,576 rows. The grid may have up to 1,048,576
cells and coverage may have up to 16,777,216 edge slots. The facility count is 1 to 64
and cannot exceed the candidate count. <code>startCount</code> is 1 to 8 (default 1) and
<code>maximumIterations</code> is 0 to 1,000 applied swaps per start (default 32). Enabled swaps
also require at most 16,777,216 candidate-by-open score slots. The 32,768 command-node
ceiling and device storage and dispatch limits further constrain these combinations.</p>
<p>The dense route of <a href="#gpulocationallocation"><code>GPULocationAllocation</code></a> uses four bytes
per candidate-demand pair in one binding. An aligned zero-offset view at a 128 MiB
binding limit fits 33,554,432 pairs, or 5,792 candidates and demands in a square
problem. With 10,000 candidates it fits 3,355 demand rows. A 10,000-by-10,000 matrix
needs 400,000,000 bytes. The sparse contributor stores coverage proportional to
the chosen edge capacity and uses tiled score reductions. It works best with small
cutoffs and sparse grid occupancy. Dense clusters and large cutoffs increase search
and swap work.</p>
<p>The small exhaustive CPU fixtures verify the gap for the returned facility IDs. The
planted maximum-coverage example improves from 37 to the exact 41 served weight,
and the cutoff p-median example retains 27 served weight while reducing weighted
distance from 84 to the exact 78. These are fixture results. The runtime certificates
describe coverage, usability and swap-local convergence.</p>
<p>{/* lens:GPUSparseFacilityLocation */}</p>
<p>{/* parameters: GPUSparseFacilityLocation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpusparsefacilitylocation-parameters"><code>GPUSparseFacilityLocation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSparseFacilityLocation</code>.</p>
<ul>
<li>Packer: <code>getGPUSparseFacilityLocationParameterValues(settings)</code>, writes <code>GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSparseFacilityLocationParameterValues</code>:</p>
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
<td><code>bounds</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Inclusive demand-grid extent in native planar units. Each float32 span must be finite and at least 2^-126 even if subnormal endpoints flush.</td>
</tr>
<tr>
<td><code>cutoffDistance</code></td>
<td><code>number</code></td>
<td>Inclusive Euclidean cutoff in the same units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurobustfacilitychoice"><code>GPURobustFacilityChoice</code></h3>
<p>Compare supplied facility plans or other intervention options over equally probable cost scenarios.
Pass a packed float32 <code>costs</code> view from the same graph, with cost at
<code>decision * scenarioCount + scenario</code>. Use the same units throughout the matrix. Lower costs
are preferred. Pack the one-row float32 <code>parameters</code> view with
<code>getGPURobustFacilityChoiceParameterValues(alpha)</code> and declare the contributor with
<code>graph.add(new GPURobustFacilityChoice(props))</code>. The graph owns scratch, and the caller owns the
packed inputs and outputs. Keep each output binding range disjoint. Matrix and parameter contents
can change before replay. Counts, view shapes and presence of the optional one-row uint32
<code>costsComplete</code> input are fixed when the contributor is declared.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and length</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>scenarioMinimum</code></td>
<td>float32, <code>scenarioCount</code></td>
<td>Lowest cost among supplied decisions in each scenario.</td>
</tr>
<tr>
<td><code>regrets</code></td>
<td>float32, <code>decisionCount * scenarioCount</code></td>
<td>Cost minus that scenario’s minimum in input order.</td>
</tr>
<tr>
<td><code>maximumRegret</code></td>
<td>float32, <code>decisionCount</code></td>
<td>Largest regret for each decision.</td>
</tr>
<tr>
<td><code>conditionalValueAtRisk</code></td>
<td>float32, <code>decisionCount</code></td>
<td>Upper-tail cost CVaR for each decision.</td>
</tr>
<tr>
<td><code>expectedCost</code></td>
<td>float32, <code>decisionCount</code></td>
<td>Arithmetic mean cost for each decision.</td>
</tr>
<tr>
<td><code>selectedDecisions</code></td>
<td>uint32, 3</td>
<td>Lowest-scoring decision per criterion. The order in <code>GPU_ROBUST_FACILITY_CHOICE_SELECTION</code> is minimax regret, cost CVaR, expected cost. Equal published scores select the lowest decision index.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>uint32, 1</td>
<td>One certifies all outputs for this submission.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>uint32, 1</td>
<td>Exact count of nonfinite, subnormal or oversized cost cells.</td>
</tr>
</tbody>
</table>
<p>For <code>S</code> equally probable scenarios, let <code>m = S * (1 - alpha)</code>. Starting at the largest cost,
CVaR gives the first <code>floor(m)</code> costs unit weight and gives the next cost the fractional
part of <code>m</code> when it is positive. Divide the weighted sum by <code>m</code> to get the empirical upper-tail form of the
<a href="https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf">Rockafellar–Uryasev objective</a>.
At <code>alpha = 0</code> it yields the mean. At <code>m &#x3C;= 1</code> it yields the maximum. The GPU derives the tail
mass from the packed alpha bits and accumulates the mean and tail numerators in exact signed
integer units. It rounds the final averages once to float32, ties to even, and writes subnormal
results as positive zero.</p>
<p>The matrix supports 1–2,047 decisions and 1–256 scenarios. Each cost must be zero or a finite
signed float32 value with magnitude in <code>[2^-126, 2^118]</code>. Alpha must be in <code>[0, 1)</code> after
float32 packing. An invalid cost, invalid alpha or supplied <code>costsComplete</code> other than one
clears <code>status.complete</code>, writes NaN to every float output and writes <code>0xffffffff</code> to each
selection slot. <code>status.invalidCount</code> counts only invalid cost cells. The fixed 14-node graph
uses scratch proportional to the matrix size and 14,336 bytes of workgroup storage for the
cost reduction. Candidate generation and scenario scoring are upstream workflow steps.</p>
<p>Set the construction option <code>allowInfeasibleCosts</code> to <code>true</code> to accept positive infinity as a
known exclusion. Any such cell excludes its entire decision from the scenario minima and all
three objectives. Excluded decisions keep their input rows, publish NaN scores and regrets,
and add zero to <code>status.invalidCount</code> for the infinite cells. Malformed cells anywhere in the
matrix still count as invalid, and an empty feasible set clears <code>status.complete</code>. The enabled
path declares 16 nodes. The preceding finite-only contract and 14-node graph apply by default.
To generate costs from facility sets and scenario demand in the same graph, use
<a href="#gpufacilityscenarioevaluation"><code>GPUFacilityScenarioEvaluation</code></a>.</p>
<p>{/* lens:GPURobustFacilityChoice */}</p>
<p>{/* parameters: GPURobustFacilityChoice generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurobustfacilitychoice-parameters"><code>GPURobustFacilityChoice</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURobustFacilityChoice</code>.</p>
<ul>
<li>Packer: <code>getGPURobustFacilityChoiceParameterValues(alpha)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>alpha</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpufacilityscenarioevaluation"><code>GPUFacilityScenarioEvaluation</code></h3>
<p>Evaluate facility sets over equally probable scenarios. Declare the contributor with
<code>graph.add(new GPUFacilityScenarioEvaluation(props))</code>. For supplied facility sets or decision
costs, give one opaque uint32 identity per decision in <code>candidateIds</code>. For equal published
objective scores, the earlier decision row wins. Use the published row or candidate ID to
identify the winning plan.</p>
<p>In demand mode (<code>scenario.kind = 'demand'</code>), pack distinct zero-based facility indices at
<code>selectedFacilities[decision * selectCount + slot]</code>, travel costs at
<code>travelCosts[facility * demandCount + demandRow]</code>, and nonnegative weights at
<code>demand[scenario * demandCount + demandRow]</code>. Travel costs use common units and stay fixed
across scenarios in a submission. For each matrix cell, the contributor sums demand times the
cheapest reachable selected facility's travel cost at each location. It evaluates uncapacitated
service. Subnormal float32 products become positive zero, and a fixed float32 reduction tree
determines the sum.</p>
<p>Demand and finite travel operands accept zero or positive normal float32 values up to <code>2^59</code>.
Positive infinity marks unreachable travel. Zero demand contributes zero without reading
travel costs at that location. Unreachable positive demand publishes an infinite cell and
excludes that decision from all objectives, preserving its row. An invalid or repeated facility
index, malformed used demand or travel data, or a sum above <code>2^118</code> publishes NaN for that cell
and invalidates ranking. Facility indices are checked even at zero demand. Malformed cells
still count in an excluded decision.</p>
<p>In supplied-cost mode (<code>scenario.kind = 'costs'</code>), pass the packed float32 matrix at
<code>scenario.costs[decision * scenarioCount + scenario]</code>. The contributor copies it byte for byte.
The finite costs follow the selector's signed range, with zero and normal float32 magnitudes
from <code>2^-126</code> through <code>2^118</code>. When reusing a generated matrix that contains unreachable
costs, set <code>scenario.allowInfeasibleCosts: true</code> to preserve decision exclusions. The default
policy counts positive infinity as invalid. All modes use <code>GPURobustFacilityChoice</code> and the
same one-row float32 alpha in <code>[0, 1)</code>.
With the same packed costs, alpha and infeasibility policy, complete runs use the same ranking
schedule and tie breaker as the standalone selector.</p>
<p>The matrix supports 1–2,047 decisions and 1–256 scenarios. Demand mode supports 1–32
facilities, 1–256 demand locations, and 1–8 selected facilities per decision, up to the number
of facilities. The product <code>decisionCount * scenarioCount * demandCount</code> is at most 1,048,576.
The bindings and selector workgroup storage must fit the device limits.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and length</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>costs</code></td>
<td>float32, <code>decisionCount * scenarioCount</code></td>
<td>Decision-major cost matrix, available for diagnostics even when ranking is incomplete.</td>
</tr>
<tr>
<td><code>scenarioMinimum</code></td>
<td>float32, <code>scenarioCount</code></td>
<td>Minimum cost among eligible decisions in each scenario.</td>
</tr>
<tr>
<td><code>regrets</code></td>
<td>float32, <code>decisionCount * scenarioCount</code></td>
<td>Cost minus the eligible scenario minimum, in decision-major order.</td>
</tr>
<tr>
<td><code>maximumRegret</code>, <code>conditionalValueAtRisk</code>, <code>expectedCost</code></td>
<td>float32, <code>decisionCount</code> each</td>
<td>Per-decision objective scores. Excluded rows have NaN scores and regrets.</td>
</tr>
<tr>
<td><code>selectedDecisions</code>, <code>selectedDecisionIds</code></td>
<td>uint32, 3 each</td>
<td>Winner rows and original IDs in the minimax regret, cost CVaR and expected cost order of <code>GPU_ROBUST_FACILITY_CHOICE_SELECTION</code>.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>uint32, 1</td>
<td>One certifies ranking. An empty feasible set clears completeness.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>uint32, 1</td>
<td>Counts malformed cost cells independently of upstream loss. Known infeasibility contributes zero.</td>
</tr>
<tr>
<td><code>status.inputIncomplete</code></td>
<td>uint32, 1</td>
<td>One when a supplied upstream certificate differs from one or generated candidates exceed capacity.</td>
</tr>
</tbody>
</table>
<p>Each optional certificate (<code>candidatesComplete</code>, <code>scenario.costsComplete</code>, and
<code>scenario.demandComplete</code>) is a one-row uint32 view. In supplied-cost mode, <code>demandComplete</code>
certifies the demand used upstream to prepare the matrix. A missing certificate supplies no
evidence about upstream truncation. For routed inputs, certify source completeness, convergence
and coverage of the required routing horizon before publishing the costs certificate. Convert each
candidate facility mask from <code>GPUBoundedFacilityAllocation</code> to a row of selected facility indices
before passing it to demand mode. Check <code>status.complete</code>
before using the rankings. On incomplete runs, all ranking floats are NaN, and winner rows and
IDs are <code>0xffffffff</code>. An opaque candidate ID can itself contain that value, so interpret IDs
together with status and winner rows.</p>
<p>The caller owns all outputs and must use disjoint writable ranges. Graph-owned scratch is
released with the compiled graph. Source kind, counts, view shapes, certificate presence and
the supplied-cost infeasibility policy are fixed at declaration. Update the contents of the
inputs and alpha between submissions. Every output is rewritten. Demand mode declares 21
commands. Supplied-cost mode declares 16 by default or 18 with infeasibility handling enabled.</p>
<h4 id="generated-facility-sets">Generated facility sets</h4>
<p>Use <code>GPUGeneratedFacilityScenarioEvaluationProps</code> with <code>scenario.kind: 'generated-demand'</code>
and the demand and travel-cost layouts above. Set <code>scenario.selectCount</code> to the number of
facilities per set and <code>decisionCount</code> to the allocated candidate capacity. If supplied,
<code>scenario.mask</code> has one packed uint32 per facility row and admits each row with a nonzero
value. Omitting the mask admits every facility. The optional top-level <code>candidatesComplete</code>
word certifies eligibility coverage when it equals one.</p>
<p>In this mode, omit top-level <code>candidateIds</code> and <code>scenario.selectedFacilities</code>. Supply the
caller-owned <code>output.candidates.ids</code> with <code>decisionCount</code> uint32 rows and
<code>output.candidates.selectedFacilities</code> with <code>decisionCount * selectCount</code> packed uint32 rows
at <code>decision * selectCount + slot</code>. Facility rows increase within each tuple, and the tuples
are ordered lexicographically. With four eligible facilities and <code>selectCount</code> equal to two,
the order is <code>(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)</code>. The ID sets bit <code>r</code> for each selected
facility row <code>r</code>. A set keeps its ID and can change position as eligibility or capacity changes.
Keep facility row assignments consistent across submissions to preserve the meaning of these IDs.
Equal published objective scores select the earliest tuple.</p>
<table>
<thead>
<tr>
<th><code>output.candidates.status</code> field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>requiredCount</code></td>
<td>Exact tuple count for the supplied eligibility mask. Zero if fewer than <code>selectCount</code> rows are eligible.</td>
</tr>
<tr>
<td><code>count</code></td>
<td><code>min(requiredCount, decisionCount)</code>, the number of live rows at the front of the candidate views.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One if the tuple count exceeds capacity.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One if all tuples fit and <code>candidatesComplete</code>, when present, equals one. An empty enumeration can be complete.</td>
</tr>
</tbody>
</table>
<p>Each status field is a one-row uint32 view. Unused rows publish <code>0xffffffff</code> in the candidate
views and positive infinity in <code>output.costs</code>. These rows are excluded from ranking and contribute
zero to <code>output.status.invalidCount</code>. On overflow or a failed eligibility, travel-cost or demand
certificate, <code>output.status.inputIncomplete</code> is one, all ranking floats are NaN, and winner rows
and IDs are <code>0xffffffff</code>. The cost matrix remains available for diagnostics. A complete empty
enumeration or an all-infeasible pool has no winner and clears <code>output.status.complete</code>.</p>
<p>Generation supports 1–32 facilities and 1–8 selections per set, up to <code>facilityCount</code>, for
an exact requirement of up to 10,518,300 sets. Capacity is 1–2,047 decisions with 1–256 scenarios
and 1–256 demand locations. The demand limits above apply, including at most 1,048,576
<code>decisionCount * scenarioCount * demandCount</code> terms based on allocated capacity. Mask and
certificate presence are fixed at construction. Update their values between submissions.
Generated-demand mode declares 22 commands.</p>
<p>{/* lens:GPUFacilityScenarioEvaluation */}</p>
<p>{/* parameters: GPUFacilityScenarioEvaluation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpufacilityscenarioevaluation-parameters"><code>GPUFacilityScenarioEvaluation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFacilityScenarioEvaluation</code>.</p>
<ul>
<li>Packer: <code>getGPURobustFacilityChoiceParameterValues(alpha)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>alpha</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpudbscan"><code>GPUDBSCAN</code></h3>
<p>Cluster planar points by density (DBSCAN), returning compact cluster labels, core flags and the cluster count.</p>
<p><a href="/luma-contributors/fn/dbscan-clustering">View DBSCAN clustering (result)</a></p>
<p>Maximum: <code>gridSize</code> has at most <code>getGPUGridIndexMaximumCellCount(device)</code> (<code>2^25 - 1</code> on a default device: <code>cells + 1</code> uint32 cell offsets in one 128 MiB binding) cells; with <code>output.clusterCentroids</code> and sorted sums the cluster capacity is at most <code>GPU_DBSCAN_MAXIMUM_SORTED_CLUSTER_COUNT</code> (<code>2^24 - 1</code>, one 256-thread workgroup per cluster).</p>
<p>DBSCAN density clustering of planar points. Bounds, <code>epsilon</code>, and <code>minimumSamples</code> are per-frame
parameters (<code>getGPUDBSCANParameterValues</code>). A point is core when at least <code>minimumSamples</code>
valid points lie within its <code>epsilon</code> neighborhood, counting the point itself.
<code>gridSize</code> is a compile-time maximum
lattice. Each encoding derives an active lattice whose cells are at least <code>epsilon</code> wide, so the
3×3 neighborhood search is always exact and <code>epsilon</code> changes never recompile. The neighbor scans
read positions and core flags from copies in grid-cell order, so the points of one cell are read
from consecutive memory whatever the input order. Clusters are joined
by a lock-free union-find that hooks larger roots under smaller ones. Labels are therefore
canonical: compact cluster IDs follow the smallest core row of each cluster, and a border point
joins the adjacent cluster with the smallest root. Outputs are per-point labels, roots, and core
flags, the cluster count, a compact list of cluster representatives, and cluster sizes and
centroids, all in the <code>output</code> bag. The settings type is <code>GPUDBSCANSettings</code>.</p>
<p>With zero positions, only cluster counts, sizes, centroids and compact status scalars are written.
The zero-length per-point views may share their unused input buffer; no dummy storage row is
required. Writable cluster outputs still need valid storage bindings and disjoint logical ranges;
sizes and centroids may share an aligned binding prefix because separate passes fill them.
The optional <code>clusters.status.candidateOverflow</code> is a writable publication output too: it must
not overlap labels or other outputs, share an input buffer, or alias another publish binding.
Such aliases are rejected at construction instead of allowing a zero flag to overwrite a label.
The output map, compact cluster map and nested status map are captured before validation.
Replacing a caller-owned candidate destination afterward cannot redirect publication into labels.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUDBSCAN, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDBSCANProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_DBSCAN_PARAMETER_LENGTH, getGPUDBSCANParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addDBSCANExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUDBSCANProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">    'parameters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'gridSize'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'spatialContext'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'times'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'temporalContext'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Planar example without times: positions/labels: N rows.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Compact cluster columns share their declared capacity.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'dbscan'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_DBSCAN_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUDBSCANParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      bounds: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], epsilon: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumSamples: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDBSCAN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {parameterBuffer}; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// write this owner between submissions; keep output owners for reads</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>These typed examples take caller-imported input/output views. Keep their buffer owners for
readback; returned parameter owners are the objects to write between submissions. Positions and
per-point outputs have N readable rows. Compact cluster IDs, sizes and centroids are readable
only through <code>clusters.status.count</code> (clamped to their shared capacity). The contributor writes
unused centroid rows as <code>(0, 0)</code>, preserving its documented fill guarantee; this fill does not
make them live clusters.</p>
<p>With <code>minimumSamples = 1</code> every point is a core point, so clusters are the connected components of the
graph that joins points within <code>epsilon</code>, with no noise. That is PostGIS <code>ST_ClusterWithin(geom, distance)</code> (single-linkage clustering by distance, with the same transitive chaining); larger values
are <code>ST_ClusterDBSCAN(geom, eps, minpoints)</code>. Pass <code>GPUDBSCAN</code> labels to
<a href="#gpugroupgeometry"><code>GPUGroupGeometry</code></a> and <a href="#gpugroupconvexhull"><code>GPUGroupConvexHull</code></a> for cluster
bounds, centers and outlines.</p>
<p><code>denseBoxShortcut: true</code> enables the FDBSCAN dense-box shortcut. Points are binned into boxes of side
<code>0.7 * epsilon</code>, and a box with at least <code>minimumSamples</code> points makes all of its points core without a
neighbor scan. Labels, roots and core flags are identical to the plain algorithm. The union kernel
still scans neighbors, so the measured gain on 200,000 clustered points is only 3 to 9 percent, and
the option is off by default. Points whose box index exceeds 2^16 skip the shortcut.</p>
<p>For indirect rendering, import an indirect draw record's instance count with
<code>graph.importGPUData(id, drawCommands.getInstanceCountData(0))</code> and pass that one-row <code>uint32</code> view
as <code>output.clusters.status.count</code>.</p>
<p><code>sumOrder</code> defaults to <code>'sorted'</code> (stable sort of members by cluster, then a fixed-order segmented sum):
because labels are canonical, <code>clusterCentroids</code> is bitwise reproducible across encodings on one device,
and cluster sizes are exact either way. <code>'atomic'</code> skips the sorts but uses float atomics, so last bits vary
between runs. Behavior change: last-bit differences versus the previous atomic default.</p>
<p><code>spatialContext</code> (optional) declares the coordinate space of <code>positions</code>. Omitted or planar, the search is
Euclidean in position units. It measures distance, so <code>local-lambert-equal-area</code> frames throw. <code>{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code> clusters
<code>[longitude, latitude]</code> degrees with <code>epsilon</code> a great-circle distance in meters (kilometers with
<code>units: 'kilometers'</code>, or any <code>sphereRadius</code>; the mean Earth radius by default). Then <code>bounds</code> are
<code>[minLon, minLat, maxLon, maxLat]</code> degrees inside <code>[-180, 180] x [-90, 90]</code>. The neighbor test is the
haversine term against <code>sin^2(epsilon / (2 R))</code>, and each encoding sizes its cells to
<code>epsilon / R</code> of latitude by <code>2 asin(sin(epsilon / (2 R)) / cos(maxAbsLatitude))</code> of longitude (the whole
extent in one column near a pole), so the 3x3 search stays exact. The search wraps at the
antimeridian: points on the two sides of +-180 are neighbours when their great-circle distance is within
<code>epsilon</code>, so a cluster straddling +-180 is one cluster, as in <code>GPUOPTICS</code>. Cluster centroids remain arithmetic
means of the coordinates. For seam-safe centroids, rotate about a central meridian <code>c</code>:
wrap each <code>longitude - c</code> into <code>[-180, 180]</code>, rotate the bounds consistently, cluster, then inverse-rotate
and wrap each centroid's longitude. At <code>c = 180</code> degrees, <code>[179.9, -179.9]</code> becomes approximately
<code>[-0.1, 0.1]</code>; their centroid rotates back to the antimeridian. Naively unwrapping to <code>180.1</code>
violates the supported bounds. Keep latitude and geographic bounds within <code>[-90, 90]</code> and
<code>[-180, 180]</code> respectively. <code>denseBoxShortcut</code>
is planar only, and other metrics (rhumb, ellipsoidal) throw. Geographic results match scikit-learn
<code>DBSCAN(metric='haversine')</code> on the test scene.
Planar positions are float32, so the representable spacing near a coordinate of magnitude <code>M</code> is about
<code>M * 1.2e-7</code>: UTM northings near 5e6 are only 0.5 m apart, and an <code>epsilon</code> below a few such spacings
(a few metres) is unreliable. Subtract a local origin from the coordinates (and from <code>bounds</code>) before
upload so the spacing stays far below <code>epsilon</code>.
The encoded planar epsilon must lie in the inclusive interval
<code>[SPATIAL_CLUSTERING_MINIMUM_PLANAR_EPSILON, SPATIAL_CLUSTERING_MAXIMUM_PLANAR_EPSILON]</code> =
<code>[2^-63, 2^63]</code> in position units, so squared-distance arithmetic remains usable. The geographic
route instead requires positive finite epsilon in the sphere radius's length unit and
<code>0.5 * epsilon / sphereRadius &#x3C; 1.5707963</code> radians. Both routes require finite representable
lattice extents, cell sizes and indices; a mathematically positive radius alone does not certify
a usable float32 lattice. Use the contributor's <code>getParameterValues(settings)</code> to include its
captured context in validation.
Pass optional <code>spatialContext</code> to <code>getGPUDBSCANParameterValues(settings)</code> to warn on short <code>epsilon</code> values; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPUDBSCAN */}</p>
<p><a href="/luma-contributors/fn/dbscan-clustering">View DBSCAN clustering (datum)</a></p>
<p><a href="/luma-contributors/fn/dbscan-clustering">View DBSCAN clustering (formula)</a></p>
<p><a href="/luma-contributors/fn/dbscan-clustering">View DBSCAN clustering (kernel)</a></p>
<p><a href="/luma-contributors/fn/dbscan-clustering">View DBSCAN clustering (graph)</a></p>
<p>{/* parameters: GPUDBSCAN generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpudbscan-parameters"><code>GPUDBSCAN</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUDBSCAN</code>.</p>
<ul>
<li>Packer: <code>getGPUDBSCANParameterValues(settings)</code>, writes <code>GPU_DBSCAN_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDBSCANParameterValues</code>:</p>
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
<td><code>bounds</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> extent of the data. Points outside it, or with a non-finite coordinate, are excluded and labeled noise. Bounds should cover the data: they size the active cell lattice, and a tighter extent makes the neighbor search cheaper. Bounds with <code>maxX &#x3C; minX</code> or <code>maxY &#x3C; minY</code> exclude every point.</td>
</tr>
<tr>
<td><code>epsilon</code></td>
<td><code>number</code></td>
<td>Neighbor radius. Positive; on the planar route its float32 value must lie in [2^-63, 2^63].</td>
</tr>
<tr>
<td><code>minimumSamples</code></td>
<td><code>number</code></td>
<td>Integer <code>>= 1</code>. A point is a core point when its epsilon-neighborhood, including the point itself, holds at least this many points.</td>
</tr>
<tr>
<td><code>timeEpsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Space-time clustering (ST-DBSCAN): two points are neighbors only when, besides the spatial test, their relative times differ by at most this many ticks of the contributor's <code>temporalContext</code> unit. Positive. Required when the contributor has <code>times</code>, and ignored otherwise. Stored at index 6.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialkmeans"><code>GPUSpatialKMeans</code></h3>
<p>Partition planar points into k clusters by Lloyd iterations, returning labels, centers, sizes, squared distances, inertia and status.</p>
<p><a href="/luma-contributors/fn/k-means-clustering">View K-means (result)</a></p>
<p>Deterministic k-means over planar points (scikit-learn <code>KMeans</code>, PostGIS <code>ST_ClusterKMeans</code>). Props:
<code>positions</code>, optional planar <code>spatialContext</code> (longitude/latitude throws; project first; it measures
distance, so <code>local-lambert-equal-area</code> frames also throw), <code>clusterCount</code>
(1 to 256), <code>maximumIterations</code> (1 to 64), <code>initialization</code> (<code>'kmeans++'</code> by default, or <code>'first-valid'</code>),
<code>restartCount</code> (1 to 32, default 1), the per-frame <code>parameters</code> view
(<code>getGPUSpatialKMeansParameterValues({seed, tolerance})</code>, <code>GPU_SPATIAL_KMEANS_PARAMETER_LENGTH</code> <code>uint32</code> words) and the
<code>output</code> bag: <code>labels</code> (cluster or noise), <code>centers</code> (<code>k</code> rows), optional <code>sizes</code>, <code>squaredDistances</code> (the
explain column), <code>inertia</code> (a one-row <code>float32</code>: the total inertia, the sum of <code>squaredDistances</code>),
<code>status.iterationCount</code> and <code>status.converged</code>.
Behavior change: the default <code>initialization</code> was <code>'first-valid'</code>, which is order dependent and can place
centers next to each other. Here <code>'kmeans++'</code> makes one seeded D-squared draw per round;
scikit-learn uses greedy multiple-trial initialization. Identical seeds across those implementations
do not imply identical centers, partitions or inertia. Each point goes to the nearest center with
lowest-ID ties; means are fixed-order chunked reductions (no sort). Reproducibility applies to this
implementation's seed and input order on one device. Reordering rows can change draws and tie outcomes;
<code>'kmeans++'</code> uses <code>log</code>, whose rounding WGSL does not pin down across devices.</p>
<p>With <code>centerCoordinates: true</code> (the default), k-means accumulates each cluster’s offsets from the
point used to seed or relocate it. It adds back that cluster’s origin when publishing the center,
which rounds to float32. The example also sets <code>centerCoordinates: true</code>. Use explicit
<code>centerCoordinates: false</code> for historical raw-coordinate arithmetic, which can lose local offsets
and distort inertia far from the origin.
Behavior change (2026-11-10): the <code>'kmeans++'</code> draws are Philox 4x32-10 blocks per <code>(row, round)</code> under the
registered purpose <code>kMeansPlusPlusSeeding</code>, mapped to the open interval <code>(0, 1)</code>; they were a private integer hash
whose largest value mapped to exactly 1. The centers a given <code>seed</code> selects therefore differ from earlier builds.
When every remaining point coincides with a chosen center, the next center repeats the lowest valid row (finite, not
NaN) and its empty cluster is relocated; a center is NaN only when it could not be initialized at all.</p>
<p>Behavior change (empty clusters): a center that receives no point is no longer left in place. After every
assignment step the empty clusters (lowest ID first) are relocated like scikit-learn's
<code>_relocate_empty_clusters_dense</code>: they take the points with the largest squared distance to their assigned
center, farthest first, and the donor clusters' counts and sums lose those points before the means are
taken. Ties in distance go to the lowest row. scikit-learn's <code>argpartition</code> leaves the order among the
relocated points unspecified; here it is always descending distance. If every point sits on its center
nothing is relocated, and a cluster that is still empty (or whose only member was taken) moves to the mean of
the largest cluster (lowest ID on ties). A center that is NaN because it could not be initialized (fewer valid
points than <code>k</code>) is never relocated. The selection is a single-workgroup iterated argmax with no atomics and
no readback; it costs <code>O(n E)</code> for <code>E</code> empty clusters and nothing when none is empty.</p>
<p><code>restartCount</code> runs that many independent seeded initializations, each with its own Lloyd iterations, and
returns the one with the lowest total inertia (a fixed-order compensated sum; a tie goes to the lowest
restart index). Restart <code>r</code> uses the seed <code>getGPUSpatialKMeansRestartSeed(seed, r)</code> (restart 0 uses <code>seed</code>), so any
single restart can be reproduced with <code>restartCount: 1</code> and that seed. The default of 1 matches
scikit-learn's <code>n_init='auto'</code> for k-means++. Restarts are separate node chains in the graph, so graph size
and GPU time grow linearly with <code>restartCount</code>; <code>status.iterationCount</code>, <code>status.converged</code>,
<code>status.iterationLimitReached</code> and <code>inertia</code> describe the selected lowest-inertia restart,
rather than the last restart executed. Record the input seed, input order, restart count and derived
restart seed when reproducing a particular run.
<code>restartCount</code> above 1 needs <code>'kmeans++'</code> (<code>'first-valid'</code> has no randomness).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpatialKMeans, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialKMeansProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_SPATIAL_KMEANS_PARAMETER_LENGTH, getGPUSpatialKMeansParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addKMeansExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialKMeansProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // N >= 8 positions/labels; centers: 8 float32x2 rows; sizes: 8 uint32 words.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kmeans'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_SPATIAL_KMEANS_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUSpatialKMeansParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// two uint32 words; tolerance occupies its packed float32 bit pattern</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> kmeans</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialKMeans</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, clusterCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, initialization: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kmeans++'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    centerCoordinates: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(kmeans);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUSpatialKMeansParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {kmeans, parameterBuffer, status: kmeans.output.status};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>After <code>graph.add(kmeans)</code>, omitted stopping destinations are published at <code>kmeans.output.status</code>:
<code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code>, each one <code>uint32</code>. Supplied destinations
are retained. <code>maximumIterations</code> is a cap, and <code>tolerance</code> (per frame, default 0) is the largest
Euclidean center displacement in position units, not its square or an inertia change. A zero
tolerance requires an exact fixed point, including tiny representable nonzero movements. A final
permitted round that meets tolerance reports <code>[converged, iterationLimitReached] = [1, 0]</code>;
exhaustion before meeting it reports <code>[0, 1]</code> and retains the current iterate. After an
iteration whose shift is at most <code>tolerance</code>, the one-thread convergence check zeroes a GPU-written
indirect dispatch, so the later iterations' assign, reduction and relocation kernels do not launch; the
result equals running every iteration when <code>tolerance</code> is 0 (an exact fixed point). The optional one-row
<code>status.iterationCount</code> and <code>status.converged</code> outputs report the iterations used and the flag. The seed and tolerance
are <code>parameters</code> words and the k-means++ round and the restart index come from a GPU cursor word, so the graph compiles one pipeline per kernel at any <code>k</code> and
<code>restartCount</code>, and restart scoring is a two-stage (per-chunk, then fixed-order) reduction.</p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUSpatialKMeans */}</p>
<p><a href="/luma-contributors/fn/k-means-clustering">View K-means (datum)</a></p>
<p><a href="/luma-contributors/fn/k-means-clustering">View K-means (formula)</a></p>
<p><a href="/luma-contributors/fn/k-means-clustering">View K-means (kernel)</a></p>
<p><a href="/luma-contributors/fn/k-means-clustering">View K-means (graph)</a></p>
<p>{/* parameters: GPUSpatialKMeans generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialkmeans-parameters"><code>GPUSpatialKMeans</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialKMeans</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialKMeansParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_KMEANS_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialKMeansParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the <code>'kmeans++'</code> draws, an integer in <code>[0, 2^32 - 1]</code>. Default 0. Restart <code>r</code> is seeded with <code>getGPUSpatialKMeansRestartSeed(seed, r)</code>.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Convergence tolerance: an iteration converges when the largest center shift (Euclidean, in position units) is at most this value. Finite and <code>>= 0</code>; default <code>0</code>, which stops only at an exact fixed point and so gives the same result as running every iteration. A positive value trades exactness for fewer iterations. After convergence the remaining iterations' assign, reduction and relocation kernels are skipped through a GPU-written indirect dispatch, so each one costs only a one-thread convergence check.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuhdbscan"><code>GPUHDBSCAN</code></h3>
<p>Cluster planar points by density at every scale (HDBSCAN), returning compact cluster labels, core distances and the cluster count. Optional relative times and a per-frame time scale enable <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-clustering#st-hdbscan">scaled ST-HDBSCAN</a> through the same contributor.</p>
<p><a href="/luma-contributors/fn/hdbscan-clustering">View HDBSCAN clustering (result)</a></p>
<p>HDBSCAN density clustering of planar points, fully on the GPU, matching scikit-learn's <code>HDBSCAN</code> with its
defaults (<code>cluster_selection_method='eom'</code>, <code>allow_single_cluster=False</code>, <code>cluster_selection_epsilon=0</code>,
Euclidean) up to a relabeling of the clusters. Props: <code>positions</code> (at most
<code>GPU_HDBSCAN_MAXIMUM_ROW_COUNT</code>, 4,194,304 rows on the default
<code>coreDistanceSearch: 'bvh'</code> route), the compile-time <code>minimumClusterSize</code>
(<code>min_cluster_size</code>, at least 2) and <code>minimumSamples</code> (<code>min_samples</code>, the point itself counted, 1 to 32,
default <code>min(minimumClusterSize, 32)</code>), and <code>output: {labels, coreDistances?, status?: {count}}</code>. Labels are
compact cluster IDs or <code>0xffffffff</code> for noise; non-finite points are noise.</p>
<p>The default core-distance search walks a BVH with a private per-point top-k list (the point
itself is the first sample). Opt-in <code>coreDistanceSearch: 'neighbor-search'</code> uses a
<code>GPUNeighborSearch</code> k-nearest self join as a reference route, limited to
<code>GPU_HDBSCAN_REFERENCE_MAXIMUM_ROW_COUNT</code> = 1,048,576 rows and rejecting
<code>times</code>. Both routes retain the downstream pipeline: the exact minimum spanning tree over the mutual
reachability distance by Boruvka (unrolled <code>ceil(log2 rows) + 1</code> rounds of the same kernels, gated on the GPU
component count; each point walks a Hilbert-sorted BVH and skips nodes that hold only its own component);
the single-linkage dendrogram by parallel parent splicing over the sorted tree, with Euler-tour pointer
doubling for subtree sizes; condensing by pointer jumping; stability as a fixed-order segmented sum; and
excess-of-mass selection by heavy-path tree contraction. The tree passes use GPU convergence flags and
indirect dispatch gates, including on deep chains; the row maximum bounds transient storage.
Where mutual reachability distances tie, several minimum spanning trees exist and the GPU breaks ties by point
rows, which can condense a few points differently from scikit-learn: on the oracle scenes
(<code>test/oracles/spatial-clustering-hdbscan.py</code>) the spanning-tree weights are identical and the adjusted Rand
index is at least 0.98. Membership probabilities, outlier scores, <code>allow_single_cluster</code> and <code>'leaf'</code>
selection are not provided.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUHDBSCAN, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUHDBSCANProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addHDBSCANExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUHDBSCANProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // positions, labels and optional coreDistances: N rows; output.status.count: one word.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUHDBSCAN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, minimumClusterSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">15</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumSamples: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPUHDBSCAN */}</p>
<p><a href="/luma-contributors/fn/hdbscan-clustering">View HDBSCAN clustering (datum)</a></p>
<p><a href="/luma-contributors/fn/hdbscan-clustering">View HDBSCAN clustering (formula)</a></p>
<p><a href="/luma-contributors/fn/hdbscan-clustering">View HDBSCAN clustering (kernel)</a></p>
<p><a href="/luma-contributors/fn/hdbscan-clustering">View HDBSCAN clustering (graph)</a></p>
<p>{/* parameters: GPUHDBSCAN generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuhdbscan-parameters"><code>GPUHDBSCAN</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUHDBSCAN</code>.</p>
<ul>
<li>Packer: <code>getGPUHDBSCANParameterValues(settings)</code>, writes <code>GPU_HDBSCAN_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUHDBSCANParameterValues</code>:</p>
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
<td><code>timeScale</code></td>
<td><code>number</code></td>
<td>Spatial position units per temporal-context tick. Finite and non-negative; zero ignores time distances.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointminimumspanningforest"><code>GPUPointMinimumSpanningForest</code></h3>
<p>Build a minimum spanning forest with <code>GPUPointMinimumSpanningForest</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. The producer runs Boruvka rounds on
an undirected graph. Construct it with <code>{input, parameters, output, maximumIterations?}</code>
and add it with <code>graph.add(producer)</code>.</p>
<ul>
<li>For <code>input.kind: 'points'</code>, supply packed <code>float32x2</code> planar <code>positions</code>,
<code>neighborCount</code>, and optional planar <code>spatialContext</code>. The candidates are the
undirected union of the directed nearest-neighbor rows. One direction suffices.</li>
<li>For <code>input.kind: 'edges'</code>, supply <code>vertexCount</code>, packed <code>uint32x2</code> <code>endpoints</code> and
equally long packed <code>float32</code> <code>weights</code>. Use finite nonnegative weights, including
zero. Parallel edges are allowed. Self loops are ignored.</li>
</ul>
<p>Pack the <code>float32</code> <code>parameters</code> view of length <code>GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH</code>
(2) with <code>getGPUPointMinimumSpanningForestParameterValues</code>. The inclusive <code>distanceThreshold</code>
defaults to positive infinity. The inclusive <code>verificationRadius</code> defaults to zero.
Write new input or parameter contents before replaying the graph. Input route, shapes,
neighbor count, verification mode, and the round budget are fixed at construction.</p>
<p>Supply caller-owned output views. The length of <code>output.ids</code> sets the common edge
capacity for <code>ids</code> (<code>uint32</code>), <code>endpoints</code> (<code>uint32x2</code>), <code>weights</code> (<code>float32</code>) and
<code>persistencePairs</code> (<code>float32x2</code>). The valid prefix is ordered by weight, lower endpoint,
higher endpoint and source slot. IDs identify caller edge rows or directed CSR slots in
the current point submission. Endpoints identify the original vertices. Each finite H0
pair is <code>(0, weight)</code>, including a zero-death pair for a zero-weight edge. The essential
classes have no finite pair.</p>
<p><code>output.clusterLabels</code> is one <code>uint32</code> per vertex. It stores the minimum vertex index in
each component after cutting edges above <code>distanceThreshold</code>. Labels use the entire
incumbent, including edges beyond the compact output capacity.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>requiredCount</code>, <code>overflow</code></td>
<td>Written edge prefix, total incumbent edges, and flag for output truncation.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>Candidate generation dropped edges.</td>
</tr>
<tr>
<td><code>componentCount</code></td>
<td>Trees in the entire incumbent before threshold cutting, including isolated vertices.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Malformed edge rows or invalid positions. Invalid positions stay isolated.</td>
</tr>
<tr>
<td><code>iterationCount</code>, <code>iterationLimitReached</code>, <code>converged</code></td>
<td>Merge rounds run, budget exhaustion, and whether any crossing edge remains. Exhaustion publishes the incumbent.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>The graph converged with valid input, certified neighbor membership on the point route, and no candidate loss or output truncation. An invalid raw threshold clears this flag and writes missing labels (<code>0xffffffff</code>).</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>Zero for caller edges. One on the point route until the full Euclidean tree is certified.</td>
</tr>
<tr>
<td><code>cutPropertyVerified</code></td>
<td>Every pair within the verification radius passes the exact forest path check.</td>
</tr>
<tr>
<td><code>euclideanMinimumSpanningTreeVerified</code></td>
<td>The radius check certifies the full Euclidean tree.</td>
</tr>
</tbody>
</table>
<p>Each status is a one-row <code>uint32</code> view. Supply both verification status views only with
<code>input.verification: 'radius-cut'</code>.</p>
<p>The forest is exact for the available graph after convergence, using float32 edge weights.
The kNN graph can omit Euclidean MST edges. The point route scales positions by one
power of two for the indexed search and rounds edge lengths once against exact squared
midpoints in the original units. It requests an extra neighbor where the indexed k limit
allows, then trims the rows to k by rank and checks close cutoffs against the original
coordinates. Close cutoffs or sparse k at the indexed maximum can require scanning every
point for an affected row. The original indexed search's candidate budget still applies.
If an omitted neighbor should rank ahead of a retained neighbor, or a spread of more than
123 set-bit exponents can make a squared difference subnormal after scaling on sparse kNN
input, <code>complete</code> is zero and the available forest is still published.</p>
<p>The optional radius check examines exact squared distances for coordinates on a common
dyadic lattice with magnitudes fitting 30 bits in lattice units. It withholds both
certificates if the lattice is unsuitable or the exact edge weights decrease in the rounded
edge order. Each pair within the radius must have a forest path whose largest edge is at
most the pair distance. A full certificate also requires one component and a radius that
covers the exact heaviest forest edge. Pairs outside that radius cannot violate a tree cut.
The certificates cover the entire incumbent before compact output truncation.</p>
<p>Admitted shapes have 1–65,536 vertices and at most 16,777,216 candidate slots. The point
route accepts 1–256 neighbors per point (clamped to the available other rows when there
are at least two vertices), coordinates with absolute value at most 2^61, and at most
2,048 vertices with radius verification. The Boruvka budget is 0 through
<code>ceil(log2(vertexCount)) + 1</code> and defaults to that upper bound. Device buffer and binding
limits apply separately.</p>
<p>{/* lens:GPUPointMinimumSpanningForest */}</p>
<p>{/* parameters: GPUPointMinimumSpanningForest generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointminimumspanningforest-parameters"><code>GPUPointMinimumSpanningForest</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPointMinimumSpanningForest</code>.</p>
<ul>
<li>Packer: <code>getGPUPointMinimumSpanningForestParameterValues(settings?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointMinimumSpanningForestParameterValues</code>:</p>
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
<td><code>distanceThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive single-linkage cutoff, in edge-weight units. Defaults to +Infinity.</td>
</tr>
<tr>
<td><code>verificationRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive radius for the opt-in cut check, in native point units. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation"><code>GPUSpatialWeightsMinimumSpanningTree</code>, <code>GPUSkaterRegions</code>, and <code>GPURegionPartitionEvaluation</code></h3>
<p><code>GPUSpatialWeightsMinimumSpanningTree</code>: Find the minimum spanning forest of a contiguity graph by attribute dissimilarity, returning tree-edge flags, component labels and edge costs.</p>
<p>Either weights loss flag suppresses the forest: tree flags are zero, component labels are
<code>0xffffffff</code> (unavailable), and compact count/requiredCount are zero. The producer's <code>output</code>
port carries compact candidateOverflow for either upstream cause; compact overflow only reports
compact destination capacity. SKATER on the same weights suppresses labels (<code>0xffffffff</code>),
region count (zero/unavailable), cut IDs (no cut) and gains (NaN). Clearing loss restores normal
results on resubmission. Showcase/explorer region and coloring readouts withhold definite results
while either producer flag is set; a sentinel is never a region, color or observed count.
<code>GPUSkaterRegionsOperation</code> and <code>CPUSkaterRegionsOperation</code> accept the two graph value names under
<code>weights.status</code>. The pure <code>computeSkaterRegionsOnCPU</code> accepts the corresponding uint32 arrays
under <code>input.status</code>, alongside its flat CSR arrays, and uses the same suppression sentinels.
Both operation forms read the supplied loss values on every run of a reused compiled graph;
clearing a loss word restores normal outputs on the next run.
Pass the complete producer weights port to every forest and partition stage, including REDCAP
and Ward; a clean supplied status has the same result as omitted status. MST's packed
<code>output.status</code> requires <code>GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.length</code> words (now two):
<code>invalidCount</code> stays at word zero and <code>candidateOverflow</code> at word one reports either upstream
adjacency loss cause as 0/1, even without compact edges. Increase old one-word allocations to
the named length. Compact <code>output.edges.status.candidateOverflow</code> reports the same adjacency loss.
SKATER consumes the forest's loss word through <code>treeStatus</code>, in both operation forms and its CPU
twin. On clean and suppressed frames it writes one region-count word and
<code>maximumRegionCount - 1</code> cut entries; spare output capacity stays untouched.
Forest, SKATER, LOSH and multivariate Geary capture their declared props and nested port maps at
construction, including inherited getters and masks. Change GPU buffer contents to resubmit;
construct a new contributor to change a view or destination.
Both named SKATER operations accept <code>weights.status.overflow</code> and <code>candidateOverflow</code> value names
and apply this suppression before CPU forest traversal or GPU cuts. The pure CPU twin accepts the
same scalar arrays in <code>input.status</code>. A missing forest label during loss is unavailable, not an
invalid-tree exception. Only one <code>regionCount</code> word and <code>maximumRegionCount - 1</code> cut-log words are
written, including during suppression; spare destination words are preserved. A supplied SKATER
<code>regionCount</code> must be a packed <code>uint32</code> view holding at least one word; empty views are rejected
at construction.
SKATER retries a nonfinite intermediate gain with an exponent-separated weighted squared norm.
A finite gain remains eligible even when squaring a raw mean difference alone would overflow;
genuinely nonfinite gains and nonfinite side means remain ineligible.
Finite columns constant within an initial tree are removed from that tree's sums before they
can overflow; they contribute exactly zero to every cut. Constant detection is per tree, so a
different feature value on an island does not affect another tree's cuts. Nonfinite columns
are not removed this way and retain the documented invalid-input behavior.</p>
<p><a href="/luma-contributors/fn/spatial-weights-minimum-spanning-tree">View Minimum spanning tree (result)</a></p>
<p><code>GPUSkaterRegions</code>: Cut a spanning tree greedily where the within-region sum of squares falls most, returning region labels, cut edges and cut gains.</p>
<p><a href="/luma-contributors/fn/skater-regions">View SKATER regions (result)</a></p>
<p>This example sets <code>minimumRegionSize: 5</code> (spopt's <code>floor</code>) because the default of one permits
singleton regions. Each cut maximizes SSD reduction among cuts satisfying that floor; it does
not balance region sizes and may stop below the target if no feasible cut remains.</p>
<p><code>GPURegionPartitionEvaluation</code>: Score any label column by within-region, between-region and total sum of squares, region sizes, boundary share and pseudo-F.</p>
<p>A nonzero supplied weights loss flag (<code>overflow</code> or <code>candidateOverflow</code>, including a flag on any
CSR chunk) makes <code>crossLinkFraction</code> NaN. The remaining statistics depend only on labels and
values and remain available.
Outer chunk-level loss flags must be nonempty packed <code>uint32</code> views, just like whole-CSR flags.
Loss views must also have packed <code>uint32</code> layout and a byte offset divisible by four; invalid
outer, whole-CSR and chunk-local flags are rejected at construction with the public field name.
Regional and global moments use member origins for same-sign columns, preserving constant
stored float32 columns exactly. Mixed-sign columns use zero origins. Parallel regional sum
stages retain subtraction and summation residuals in two float32 lanes, including residuals
below 2^-103; grand sums and bounded summary merges retain the same residuals. Between SSD
forms each regional contrast as (N S_r - n_r S) / (n_r N) from split sums in the global frame
and exact products before one division, so regions with identical distributions give exactly
zero. A constant table has exactly zero within,
between and total SSD; the documented zero-within pseudo-F is 1 when it is defined.
Pseudo-F combines normal mantissas, degrees of freedom and exponent differences, avoiding both
an overflowing product and an underflowing mean square when its SSDs and ratio are representable.
The final summary combines row and label tiles with published parallel scalar reductions, then
publishes their totals without a serial tile scan. Float32 SSD rounding can differ from the
previous sequential tile merge and between devices with different reduction strategies.</p>
<p><a href="/luma-contributors/fn/region-partition-evaluation">View Region partition evaluation (result)</a></p>
<p>These cards use community areas 1 to 8 (136 contiguous north-side Chicago tracts). The spanning-tree card
draws tree edges as segments between GPU-computed tract centroids.</p>
<p>SKATER accepts 1–16 attribute columns. At a 128 MiB storage binding limit, its arc and row statistic
tables each hold at most 33,554,432 words, with two words plus one per attribute per slot or row.
The minimum spanning forest accepts 1–32 attribute columns. Its attribute, row and slot scratch
bindings each hold at most 33,554,432 32-bit entries. Partition evaluation accepts 1–32 attribute
columns, up to 16,777,216 label rows, label capacity up to 33,554,431, and at most 33,554,432
entries in <code>labelCapacity * columnCount</code> at that binding size. The minimum spanning forest
shares the 32,768 estimated command-node limit.</p>
<p>Spatially constrained regionalization over a contiguity graph (PySAL spopt <code>SpanningForest</code> and SKATER,
Assuncao et al. 2006).</p>
<ul>
<li><code>GPUSpatialWeightsMinimumSpanningTree</code>: Boruvka minimum spanning forest over a symmetric
<code>GPUSpatialWeights</code> (every link in both rows; for directed weights build the union with
<code>GPUSpatialWeightsTranspose</code> first, unlike the AZP, Max-P and Ward operators, which symmetrize
themselves because the tree's edge IDs are the caller's CSR slots). The edge cost is the squared Euclidean distance between (optionally standardized)
attribute rows. A total order of <code>(cost, lower-row CSR slot)</code> makes the forest unique and equal to
Kruskal under that order, with integer atomics and no float races. <code>output</code> holds <code>treeEdgeFlags</code>
(per CSR slot), <code>componentLabels</code> (the minimum row of each tree) and, optionally, a compact <code>edges</code>
list (<code>ids</code> plus <code>status: {count, overflow, requiredCount?, candidateOverflow?}</code>) with <code>edgeEndpoints</code>, <code>edgeDissimilarities</code> and <code>standardizedValues</code>. It unrolls <code>ceil(log2 rows)</code> rounds. Tied costs
can pick different edges than scipy's traversal order, with the same total cost.
Non-finite attribute entries are skipped as in <code>GPUAZPRegions</code>, <code>GPUWardRegions</code> and <code>GPUMaxPRegions</code>:
the standardization mean and deviation use the finite entries of each column, so one NaN no longer
makes every edge cost NaN, and the entry stays non-finite in <code>standardizedValues</code>. Every link that
touches a row with a non-finite entry costs <code>+Infinity</code>, so it joins the forest last and the forest
still spans each connected component. The optional <code>output.status</code> stores the skipped-entry count,
before standardization, at <code>GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.invalidCount</code>; its second word,
<code>GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.candidateOverflow</code>, independently reports adjacency loss.
Unlike the three solvers above, the tree is still built when the count is nonzero. Pass the status
view to <code>GPUSkaterRegions</code> as <code>treeStatus</code>: like those solvers, SKATER then makes no cut while the
count is nonzero (each tree stays one region and every <code>cutEdges</code> entry is <code>GPU_SKATER_NO_CUT</code>).
A nonzero adjacency-loss word suppresses labels/count/cuts/gains instead of publishing a partition.</li>
<li><code>GPUSkaterRegions</code>: greedy SKATER cuts of that tree. Each step evaluates the sum-of-squared-deviation
reduction of every tree edge in parallel (Euler-tour side sums) and applies the best one, ties to the
lowest slot, while honoring <code>minimumRegionSize</code>. The reduction is computed in its direct form
<code>nA nB / (nA + nB) |mean A - mean B|^2</code> from the two sides' sizes and attribute sums (the Ward increase), not as
a difference of three sums of squares, so a small gain inside a quiet region whose mean is far from zero is not
lost to float32 rounding; the side sums carry the exact rounding error of each addition. What remains is the
last place of the region's attribute sum spread over the smaller side, which centred attributes keep small. The target region count and the minimum size are
per-frame <code>parameters</code> words written with
<code>getGPUSkaterRegionsParameterValues({regionCount, minimumRegionSize})</code>
(<code>GPU_SKATER_REGIONS_PARAMETER_LENGTH</code> words); at most <code>min(maximumRegionCount - 1, rows - 1)</code> steps
are compiled, so the
partition with k regions is a prefix of the one with k + 1. <code>output</code> holds <code>labels</code> (the row index of
each region's top), <code>regionCount</code>, <code>cutEdges</code> and <code>cutGains</code>. The partitions equal spopt <code>SpanningForest</code> (squared-Euclidean metric) exactly, including
floors and islands; spopt's <code>islands='increase'</code> adds the tree count to <code>n_clusters</code>, while here the
target counts every region. SKATER does not center attributes itself: the tree's <code>standardize</code>
(default true) does, and <code>standardizedValues</code> should be passed as the SKATER <code>values</code> so the cuts and
the tree share a metric and the f32 subtree-sum subtraction stays well conditioned.
The optional cut logs still contain <code>maximumRegionCount - 1</code> entries; entries beyond the attainable
cuts are <code>GPU_SKATER_NO_CUT</code> and zero gain.</li>
<li><code>GPURegionPartitionEvaluation</code>: scores any label column (SKATER, <code>GPUDBSCAN</code>, <code>GPUSpatialKMeans</code>):
region count, within, between and total sum of squared deviations, smallest and largest region, the
fraction of weights-graph links that cross regions (a compactness proxy) and the number of ignored
rows, plus per-label sizes and within-region deviations. The summary also holds <code>pseudoF</code>, the
Calinski-Harabasz statistic <code>(between / (k - 1)) / (within / (n - k))</code>, pinned against
<code>sklearn.metrics.calinski_harabasz_score</code> (NaN where undefined, 1 when the within-region dispersion
is zero, as sklearn). <code>output</code> holds <code>summary</code> (<code>GPU_REGION_PARTITION_EVALUATION_LAYOUT</code>: <code>withinSumOfSquares</code>,
<code>betweenSumOfSquares</code>, <code>totalSumOfSquares</code>, ...) and the optional <code>regionSizes</code> and
<code>regionWithinSumOfSquares</code>. GPU evaluation stages row and label tiles through bounded
256-item reductions; <code>GPU_REGION_PARTITION_EVALUATION_MAXIMUM_COLUMNS = 32</code> limits attribute
columns, not row or label tiles. Row, label-offset and <code>labelCapacity * columnCount</code> binding
limits above still apply.
<code>betweenSumOfSquares</code> is computed directly as <code>sum over regions of n_r |mean_r - mean|^2</code>, not as
<code>total - within</code>, so it and <code>pseudoF</code> keep their digits when the partition explains a small share of the total
(it equals <code>total - within</code> up to float32 rounding).
A labelled row with a NaN or infinite value in any column is left out of every statistic, as an unlabelled row
is: it is counted in <code>ignoredRows</code>, and the optional one-row <code>output.invalidRowCount</code> says how many such rows
there were. One missing value removes one row; it no longer turns every statistic into NaN.</li>
</ul>
<p><code>labelCapacity</code> is an exclusive source-label bound, not a region count. On path 0–1–2–3 with
attributes <code>[0, 0, 10, 10]</code>, SKATER can return <code>[0, 0, 2, 2]</code> and region count 2. Evaluate these
labels with capacity 3 or the default 4; capacity 2 silently excludes rows labelled 2. Alternatively,
compact first and retain the join keys:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {compactRegionLabels} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compact</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> compactRegionLabels</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// labels = [0, 0, 1, 1], sourceLabels = [0, 2], count = 2</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labelCapacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, compact.count); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 2; size per-label outputs to this capacity</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload compact.labels for evaluation; sourceLabels[compact.labels[row]] recovers the source key.</span></span></code></pre>
<p>For all-missing labels, true count is zero but capacity and per-label allocations are at least 1;
all rows are ignored, region sizes are zero and pseudo-F is undefined. Optional scalar
<code>labelsComplete</code> (<code>uint32</code>, nonzero means complete) carries solver finality independently of
adjacency loss. Supplying it requires <code>output.labelsComplete</code>, which publishes normalized 0/1;
output-only publishes 1 and omission assumes ordinary complete labels. Scores remain readable
for provisional partitions, so inspect this evidence before presenting them as final.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpatialWeightsMinimumSpanningTree, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeightsMinimumSpanningTreeProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSkaterRegions, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSkaterRegionsProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_SKATER_REGIONS_PARAMETER_LENGTH, getGPUSkaterRegionsParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addSkaterExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialWeightsMinimumSpanningTreeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  tree</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialWeightsMinimumSpanningTreeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">    'treeEdgeFlags'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'componentLabels'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'standardizedValues'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSkaterRegionsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // values/standardizedValues: N*3 floats; treeEdgeFlags: CSR slots; componentLabels/labels: N.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // tree.status: two words; output.regionCount: one; optional cut logs: 11 entries.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsMinimumSpanningTree</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, columnCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: tree</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'skater'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_SKATER_REGIONS_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUSkaterRegionsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({regionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSkaterRegions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: inputs.weights, treeEdgeFlags: tree.treeEdgeFlags,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    componentLabels: tree.componentLabels, treeStatus: tree.status,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: tree.standardizedValues, columnCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), maximumRegionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {parameterBuffer};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>SKATER, Ward, AZP and Max-p expose <code>estimatedCommandNodeCount</code> and reject construction when this
upper bound exceeds the shared 32,768-node limit. The estimate includes transitive adjacency,
sort/scan, contiguity and nested refinement nodes. Published primitives have named conservative
allowances, checked against emitted graphs in node tests. A GPU dispatch gate saves execution
after convergence; the construction budget still counts every unrolled round.</p>
<p>Include the producer's final overflow view with any <code>requiredCount</code>. Verify completeness and
convergence before supplying a CSR that carries <code>complete</code>, <code>converged</code>, <code>iterationLimitReached</code>
or <code>unresolvedCount</code>, then omit those views from the regionalization input. This rule also
applies to each chunk supplied for partition evaluation.</p>
<p>SKATER's bound includes loss aggregation and each requested suppression pass. With loss ports
and all four outputs, 4,094 rows and <code>maximumRegionCount: 4094</code> require 32,773 nodes and are refused.
Ward and AZP snapshot their iteration budgets (and Ward's schedule) before validation. Ward's
mutual-nearest estimate uses 18 nodes per round through 4,096 input rows and 45 per round above
that threshold, matching the cooperative and radix selection routes respectively.</p>
<p>Cost: the publish and apply kernels are single-threaded and each SKATER step is
<code>O(sum of side sizes)</code>, which suits thousands of units and is quadratic on path-like trees of 100,000
rows or more. Once a step finds no cut or the target region count is reached, the one-thread kernels
zero a GPU-written indirect dispatch, so the remaining steps launch only their one-thread kernels. The
step index comes from a GPU cursor word, so every step shares one pipeline per kernel.</p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsMinimumSpanningTree <em>/}
{/</em> lens:GPUSkaterRegions <em>/}
{/</em> lens:GPURegionPartitionEvaluation */}</p>
<p><code>GPUSpatialWeightsMinimumSpanningTree</code>:</p>
<p><a href="/luma-contributors/fn/spatial-weights-minimum-spanning-tree">View Minimum spanning tree (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-minimum-spanning-tree">View Minimum spanning tree (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-minimum-spanning-tree">View Minimum spanning tree (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-minimum-spanning-tree">View Minimum spanning tree (graph)</a></p>
<p><code>GPUSkaterRegions</code>:</p>
<p><a href="/luma-contributors/fn/skater-regions">View SKATER regions (datum)</a></p>
<p><a href="/luma-contributors/fn/skater-regions">View SKATER regions (formula)</a></p>
<p><a href="/luma-contributors/fn/skater-regions">View SKATER regions (kernel)</a></p>
<p><a href="/luma-contributors/fn/skater-regions">View SKATER regions (graph)</a></p>
<p><code>GPURegionPartitionEvaluation</code>:</p>
<p><a href="/luma-contributors/fn/region-partition-evaluation">View Region partition evaluation (datum)</a></p>
<p><a href="/luma-contributors/fn/region-partition-evaluation">View Region partition evaluation (formula)</a></p>
<p><a href="/luma-contributors/fn/region-partition-evaluation">View Region partition evaluation (kernel)</a></p>
<p><a href="/luma-contributors/fn/region-partition-evaluation">View Region partition evaluation (graph)</a></p>
<p>{/* parameters: GPUSkaterRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuskaterregions-parameters"><code>GPUSkaterRegions</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSkaterRegions</code>.</p>
<ul>
<li>Packer: <code>getGPUSkaterRegionsParameterValues(settings)</code>, writes <code>GPU_SKATER_REGIONS_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSkaterRegionsParameterValues</code>:</p>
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
<td><code>regionCount</code></td>
<td><code>number</code></td>
<td>Target region count, clamped to <code>maximumRegionCount</code> on the GPU. A value at or below the number of forest trees cuts nothing.</td>
</tr>
<tr>
<td><code>minimumRegionSize</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum region size in rows. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugroupgeometry"><code>GPUGroupGeometry</code></h3>
<p>Summarize the geometry of each label group, returning counts, bounds, centres, medoids, standard distances and ellipses.</p>
<p><a href="/luma-contributors/fn/group-geometry">View Group geometry (result)</a></p>
<p>Planar only: <code>spatialContext</code> defaults to native planar coordinates and a longitude/latitude context
throws at construction (project first with <code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>).
Geographic group centroids live in <code>GPUGeometryMeasures</code>.
Declares <code>measure: 'distance'</code>: a Lambert equal-area local frame throws; use an
azimuthal-equidistant frame.</p>
<p>Per-label summaries over a <code>uint32</code> label column, for example the output of <code>GPUDBSCAN</code>:
count, bounds <code>[minX, minY, maxX, maxY]</code>, mean center, weighted center, weight sum, medoid, standard
deviational ellipse and standard distance.</p>
<ul>
<li>Props: <code>positions</code> (<code>float32x2</code>), <code>labels</code>, <code>groupCount</code>, optional <code>noiseLabel</code> and <code>weights</code>,
<code>parameters</code> (the <code>getGPUGeographicDistributionParameterValues</code> layout: origin, standard deviations,
ellipse convention), <code>medoidMaximumGroupSize</code> (default 4096) and <code>output</code>.</li>
<li>Outputs (all optional, at least one): <code>counts</code>, <code>bounds</code> (<code>float32x4</code>), <code>meanCenters</code>,
<code>weightedCenters</code> and <code>weightSums</code> (need <code>weights</code>), <code>medoidIndices</code>, <code>ellipses</code>
(<code>[angle, sigmaX, sigmaY]</code>, weighted when <code>weights</code> is given), <code>standardDistances</code> and <code>status.overflow</code>.</li>
<li>Labels at or above <code>groupCount</code> (for example DBSCAN noise, <code>0xffffffff</code>), a label equal to
<code>noiseLabel</code>, and rows with a non-finite coordinate are excluded. For empty groups, requested
<code>counts</code> and <code>weightSums</code> are zero, every other requested float summary is NaN, and requested
<code>medoidIndices</code> is <code>GPU_GROUP_GEOMETRY_NO_MEDOID</code>.</li>
<li>The medoid is the included row with the smallest summed Euclidean distance to the group, lowest row
on ties, unweighted. For extreme coordinate spans, the kernel uses one power-of-two scale per
group to keep candidate costs comparable and finite. It is quadratic per group, so a group
larger than <code>medoidMaximumGroupSize</code> gets
no medoid and sets <code>output.status.overflow</code>.</li>
<li>Sums are fixed-order, so results are bitwise reproducible.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGroupGeometry, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGroupGeometryProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupGeometryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> clusterLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupGeometryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'labels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupGeometryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGroupGeometryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'counts'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'bounds'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'meanCenters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'medoidIndices'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'ellipses'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupGeometry</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, labels: clusterLabels, groupCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUGroupGeometry */}</p>
<p><a href="/luma-contributors/fn/group-geometry">View Group geometry (datum)</a></p>
<p><a href="/luma-contributors/fn/group-geometry">View Group geometry (formula)</a></p>
<p><a href="/luma-contributors/fn/group-geometry">View Group geometry (kernel)</a></p>
<p><a href="/luma-contributors/fn/group-geometry">View Group geometry (graph)</a></p>
<p>{/* parameters: GPUGroupGeometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugroupgeometry-parameters"><code>GPUGroupGeometry</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGroupGeometry</code>.</p>
<ul>
<li>Packer: <code>getGPUGeographicDistributionParameterValues(settings?)</code>, writes <code>GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeographicDistributionParameterValues</code>:</p>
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
<td><code>origin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Local origin <code>[x, y]</code> subtracted from every position before any sum, so float32 sums keep precision when the planar coordinates are large (for example Web Mercator meters). Choose a point near the data. Defaults to <code>[0, 0]</code>.</td>
</tr>
<tr>
<td><code>standardDeviations</code> (optional)</td>
<td><code>number</code></td>
<td>Number of standard deviations that scale <code>standardDistances</code>, <code>ellipses</code> and the vertex rings (ArcGIS offers 1, 2 and 3). Any positive number is accepted. Defaults to <code>1</code>.</td>
</tr>
<tr>
<td><code>ellipseConvention</code> (optional)</td>
<td><code>GPUGeographicDistributionEllipseConvention</code></td>
<td>Axis scaling of the ellipse: <code>'root-two'</code> scales the axes by <code>sqrt(2)</code> as the ArcGIS Directional Distribution tool does, <code>'standard'</code> uses the plain standard deviation along each principal axis. Defaults to <code>'root-two'</code>.</td>
</tr>
<tr>
<td><code>orientationOnly</code> (optional)</td>
<td><code>boolean</code></td>
<td>Treat lines as undirected (angles are doubled before averaging, so a line and its reverse agree). Only affects <code>directionalMeans</code>. Defaults to <code>false</code>.</td>
</tr>
<tr>
<td><code>medianTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance, in position units, under which the last Weiszfeld step counts as converged for <code>medianConverged</code>. The iteration stops once every non-empty group's last step is at most this value. Non-negative. Defaults to <code>GPU_GEOGRAPHIC_DISTRIBUTION_DEFAULT_MEDIAN_TOLERANCE</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugroupconvexhull"><code>GPUGroupConvexHull</code></h3>
<p>Outline each label group by its convex hull, returning hull vertices in CSR layout with emitted counts and true sizes.</p>
<p><a href="/luma-contributors/fn/group-convex-hull">View Group convex hull (result)</a></p>
<p>Planar only: a longitude/latitude <code>spatialContext</code> throws at construction; project first with
<code>createGPULocalFrame</code> and <code>GPULocalFrameProjection</code>.</p>
<p>Convex hull per label (Andrew monotone chain), for cluster and hot-region outlines and trajectory
footprints (PostGIS <code>ST_ConvexHull</code> per group, <code>GeoSeries.convex_hull</code>). Props: <code>positions</code>, <code>labels</code>,
<code>groupCount</code>, optional <code>noiseLabel</code>, <code>maximumVerticesPerGroup</code> (at least 3), <code>vertexCapacity</code> and
<code>output</code>: <code>vertexIndices</code>, optional <code>vertexPositions</code>, <code>offsets</code> (<code>groupCount + 1</code>), <code>counts</code>, optional
<code>sizes</code> (true hull sizes) and <code>status.overflow</code> (0 or 1). Optional one-row diagnostics
<code>status.groupOverflow</code> and <code>status.vertexOverflow</code> identify the per-group and total vertex limits,
respectively. Every supplied status is rewritten each frame, including empty groups.</p>
<p>Read <code>status.groupOverflow</code> for the per-group limit and <code>status.vertexOverflow</code> for the total
vertex limit. Use the boolean <code>status.overflow</code> when either limit is sufficient to flag a result.</p>
<ul>
<li>Hulls are counter-clockwise, not closed, and start at the smallest <code>(x, y)</code> vertex. Collinear points
are excluded, equal points collapse to the lowest row, one distinct point gives one vertex, and
all-collinear points give the two extremes.</li>
<li>Orientation is exact: coordinates are snapped to a 2^29 lattice with one global power-of-two scale,
and the sign is computed with 64-bit integer arithmetic. Output positions are the original floats.</li>
<li>The lattice is global, derived from the extent of all rows rather than per group. The hull is exact
for the snapped points, not for the raw floats, and adding a distant group (or any row that widens
the extent) can change the lattice scale and so the hull of an unrelated small group.</li>
<li>A hull over the per-group cap is dropped whole. Groups are admitted in group order until the total
capacity runs out, and the first group that does not fit and all later ones are dropped (<code>counts</code> 0,
<code>sizes</code> still true).</li>
<li><code>extremePointFilter</code> (default <code>true</code> up to 65536 groups) is an Akl-Toussaint filter before the sorts:
per group it finds the eight extreme lattice points (min and max of x, y, x + y and x - y) and gives
every row strictly inside their octagon (exact test) the excluded-row key. Boundary and collinear
rows are kept, so the hull is bit for bit the same with <code>true</code> or <code>false</code>. <code>GPUSort</code> has a fixed
length and cannot be skipped from the GPU, so the three sorts still cover every row; the saving is in
the prefilter and chain, which skip the discarded run. The extreme tables hold 16 words per group, so
forcing it on above 65536 groups throws.</li>
<li><code>prefilterLevels</code> (0 to 4, <code>GPU_GROUP_CONVEX_HULL_MAXIMUM_PREFILTER_LEVELS</code>; default 2 from 8192 rows)
discards points inside nested octagon-like filters before the chain. For one 500k-point disk the median
went from 551 ms (level 0) to 36, 8.8 and 7.6 ms (levels 1 to 3); 64 groups of 500k: 33 to 7.3 ms. With
4096 small groups the levels cost 2 to 3 ms (3.0 ms at level 0), so set 0 there.</li>
<li>The chain is one invocation per group, so a group whose points are all on the hull stays serial. For a
concave outline, close a raster <code>GPUDistanceField</code>; exact alpha shapes stay on the CPU.</li>
</ul>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPUGroupConvexHull */}</p>
<p><a href="/luma-contributors/fn/group-convex-hull">View Group convex hull (datum)</a></p>
<p><a href="/luma-contributors/fn/group-convex-hull">View Group convex hull (formula)</a></p>
<p><a href="/luma-contributors/fn/group-convex-hull">View Group convex hull (kernel)</a></p>
<p><a href="/luma-contributors/fn/group-convex-hull">View Group convex hull (graph)</a></p>
<h3 id="gpuneighborhoodsummary"><code>GPUNeighborhoodSummary</code></h3>
<p>Summarise each tract's neighbourhood from a spatial weights table, returning a row-standardised mean of values and the entropy of neighbour labels.</p>
<p><a href="/luma-contributors/fn/neighborhood-summary">View Neighborhood summary (result)</a></p>
<p>Per-row summaries of a neighborhood over a <code>GPUSpatialWeights</code> CSR (momepy <code>describe</code>, generalized and
categorical spatial lag). The members of row <code>i</code>, in fixed order, are the focal row (with
<code>includeFocal</code>, weight <code>focalWeight</code>, default 1) and then the active CSR slots in slot order. A slot
is active when its weight is positive; zero-weight slots, a listed self slot, out-of-range slots,
zero-mask neighbors and, for numeric statistics, non-finite values are skipped. Zero-weight slots are
therefore not members (<code>count</code>, <code>min</code>, <code>max</code>, <code>median</code> and the categorical outputs ignore them),
which differs from libpysal <code>lag_spatial</code> and momepy when zero weights are listed. When
<code>weights.information.transform</code> is <code>'row'</code> the slot weights are divided by the sum of the active slot
weights, so <code>sum</code> (the lag) stays a weighted average when neighbors are masked or non-finite (the
focal weight is unchanged). Numeric and categorical members use separate normalization denominators:
a neighbor with a missing numeric value can still contribute its category. Category <code>0xffffffff</code>
is reserved for missing category/no mode and is excluded from categorical membership, including
the focal row; its numeric value can still contribute. Category masses are summed before the
common normalization, with focal mass accounted for separately. Category comparisons retain a
renormalized sum and its addition residual, so differently partitioned equal masses reach the
lowest-category tie rule instead of being ordered by one rounding error.
Both forms suppress every included row's numeric summaries, including <code>count</code>, and entropy to
NaN and its mode to <code>GPU_NEIGHBORHOOD_SUMMARY_NO_MODE</code> when supported upstream evidence reports loss.
A masked-out focal row keeps <code>count</code> 0, other numeric statistics and entropy NaN, and the same
no-mode sentinel. Clearing loss and restoring supplied convergence restores results on the next run.</p>
<p>The pure CPU helper <code>computeNeighborhoodSummaryOnCPU</code> reads the producer’s supported evidence.
At matrix or chunk scope, nonzero <code>status.overflow</code> or <code>status.candidateOverflow</code>, zero
<code>status.complete</code>, or a <code>status.requiredCount</code> that exceeds the retained extent suppresses included
rows. The helper checks the required count against available terminal offsets, <code>status.count</code>, and
neighbor capacity. At matrix scope, nonzero <code>status.iterationLimitReached</code> or zero <code>status.converged</code> also
suppresses included rows. The top-level <code>weightsIterationLimitReached</code> and <code>weightsConverged</code>
inputs use the same polarity, and loss reported through either input takes effect. The helper
rejects chunk-local stopping fields and rejects <code>status.unresolvedCount</code>, <code>status.invalidCount</code>
and <code>status.approximation</code> at either scope.</p>
<p>The direct <code>GPUNeighborhoodSummary</code> reads <code>overflow</code> and <code>candidateOverflow</code> at matrix or chunk
scope and <code>converged</code> and <code>iterationLimitReached</code> from the outer <code>weights.status</code>. Nonzero overflow
or iteration-limit flags or zero convergence suppress included rows. Construction rejects
<code>complete</code>, <code>requiredCount</code>, <code>unresolvedCount</code>, <code>invalidCount</code> and <code>approximation</code> at either scope,
and rejects chunk-local <code>converged</code> and <code>iterationLimitReached</code>.</p>
<p>The named graph forms, <code>GPUNeighborhoodSummaryOperation</code> and <code>CPUNeighborhoodSummaryOperation</code>, bind
<code>overflow</code>, <code>candidateOverflow</code>, <code>converged</code> and <code>iterationLimitReached</code> at matrix scope. Both reject
those bindings on child chunks, so pass aggregate flags covering the whole matrix in <code>weights.status</code>.
They reject the same five unsupported evidence fields as the direct GPU form at either scope.
For these fields, all three graph forms check own properties and inherited getters. Use
<code>computeNeighborhoodSummaryOnCPU</code> with the intact CPU result when it carries <code>status.complete</code>.</p>
<p>When <code>valuesFormat</code> is omitted, both graph operations use the bound <code>float32</code> or <code>uint32</code> vector format. A supplied <code>valuesFormat</code> must match the bound vector.</p>
<p>For two adjacent rows with values <code>[10, 20]</code> and no focal inclusion, complete neighborhoods have
count/mean rows <code>[1, 20]</code> and <code>[1, 10]</code>. Candidate loss makes both pairs NaN; masking the second
focal row instead keeps its count zero and its mean NaN. Restoring complete neighborhoods and
clearing loss recovers the two original rows. The separate GPU median-overflow word is not a
certificate that the upstream neighborhoods are complete.
With <code>k</code> members, weights <code>w</code> and values <code>x</code>:</p>
<ul>
<li><code>count</code> is <code>k</code>, <code>weightSum</code> is <code>W</code>, <code>sum</code> is <code>sum w x</code> (the lag) and <code>mean</code> is <code>sum / W</code> (NaN when
<code>W = 0</code>). The GPU scales the mean's accumulation when weighted products risk underflow or
when products or totals risk overflow. The <code>sum</code> and <code>weightSum</code> columns report their raw
float32 accumulations.</li>
<li><code>min</code> and <code>max</code> are unweighted. <code>standardDeviation</code> is the weighted population deviation about the
mean, NaN when <code>W = 0</code>. Variance retains the mean in relative coordinates around a valid
member, so rounding a large absolute mean does not change the spread. When relative weights
or weighted squares risk underflow, the GPU accumulates their products with separate binary
exponents and restores the value units after the square root.</li>
<li><code>median</code> is unweighted (the mean of the two middle values for even <code>k</code>) for rows with at most
<code>maximumNeighbors</code> members (default 32, at most 64). Larger rows give a NaN median and set
<code>output.status.overflow</code>, which is required when <code>median</code> is requested; their other summaries
remain available. Optional overflow output is rewritten as zero even without a median request.</li>
<li><code>output.modes</code> (<code>uint32</code>) is the category with the largest weighted frequency, ties to the lowest category
(<code>GPU_NEIGHBORHOOD_SUMMARY_NO_MODE</code> for none). <code>output.entropy</code> is the Shannon entropy (natural log) of the
weighted category shares. Categorical cost is <code>O(k^2)</code> per row.</li>
</ul>
<p><code>statistics</code> fixes the order of the <code>output.table</code> columns (no repeats): column <code>c</code> of row <code>i</code> is at
<code>i * statistics.length + c</code>. <code>values</code> may be <code>float32</code> or <code>uint32</code> counts (one conversion node,
exact below 2^24). The numeric and categorical parts are two kernels, each below the eight
storage buffer limit. Sums run in member order in f32, so results are deterministic.
The CPU twin rounds <code>focalWeight</code> to the validated float32 prop before float64 arithmetic; a
zero-weight focal row is a member for counts/extrema/median but cannot define a weighted mean
by itself. Finite extrema and even medians cover the full float32 value range. The GPU's raw
weighted sums and row-normalization sums still require float32 range. CPU medians remain
uncapped; GPU median overflow reports only that member limit, while upstream completeness
flags explain suppressed input-dependent results.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNeighborhoodSummary, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNeighborhoodSummaryProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeNeighborhoodSummaryOnCPU, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> CPUNeighborhoodSummaryInput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addNeighborhoodExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNeighborhoodSummaryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNeighborhoodSummaryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'categories'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNeighborhoodSummaryProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'table'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'modes'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'entropy'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // values/categories: N; table: N*4 floats; modes/entropy: N; median overflow: one word.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNeighborhoodSummary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, output, includeFocal: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'standardDeviation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'median'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> summarizeProducerOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  producer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUNeighborhoodSummaryInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeNeighborhoodSummaryOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">producer, values}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// preserve the intact producer's flat/nested completeness evidence</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'median'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  );</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUNeighborhoodSummary */}</p>
<p><a href="/luma-contributors/fn/neighborhood-summary">View Neighborhood summary (datum)</a></p>
<p><a href="/luma-contributors/fn/neighborhood-summary">View Neighborhood summary (formula)</a></p>
<p><a href="/luma-contributors/fn/neighborhood-summary">View Neighborhood summary (kernel)</a></p>
<p><a href="/luma-contributors/fn/neighborhood-summary">View Neighborhood summary (graph)</a></p>
<h3 id="gpuempiricalbayesrates"><code>GPUEmpiricalBayesRates</code></h3>
<p>Shrink each tract's crude rate toward the pooled rate according to its population, returning smoothed rates, raw rates and moments.</p>
<p><a href="/luma-contributors/fn/empirical-bayes-rates">View Empirical Bayes rates (result)</a></p>
<p>Global empirical-Bayes standardization and smoothing of rates (esda <code>assuncao_rate</code>, as used by
<code>Moran_Rate</code> and <code>Moran_Local_Rate</code> with <code>adjusted=True</code>, and <code>Empirical_Bayes</code>). Over the included rows
(nonzero optional <code>mask</code>, finite nonnegative event count <code>e</code>, finite population <code>b > 0</code>; esda gives NaN for <code>b = 0</code>, here the
row is excluded): <code>y = e / b</code>, <code>m = sum e / sum b</code>, <code>s2 = sum b (y - m)^2 / sum b</code>, <code>a = s2 - m / mean(b)</code>.</p>
<p>Rows require finite nonnegative events, finite positive populations and a nonzero supplied
mask. Excluded rows output NaN. Optional <code>output.status.invalidCount</code> counts unmasked invalid
event/population rows, including negative events. Events <code>[-10,2,2,2]</code>, populations <code>[10,10,10,10]</code>
give <code>[NaN,.2,.2,.2]</code>.</p>
<p><code>events</code> and <code>populations</code> are <code>float32</code> or <code>uint32</code> (for example the <code>uint32</code> <code>counts</code> of
<code>addPointsInPolygonsChoroplethRecipe</code>; one conversion node, exact below 2^24). Outputs go in <code>output</code>:</p>
<ul>
<li><code>output.standardizedRates</code>: <code>z = (y - m) / sqrt(v)</code> with <code>v = a + m / b</code>, replaced by <code>m / b</code> when negative
(esda's guard).</li>
<li><code>output.smoothedRates</code>: <code>r = w y + (1 - w) m</code> with <code>w = a / (a + m / b)</code>. By default (<code>clampPriorVariance: true</code>)
<code>a</code> is clamped at 0 (Marshall 1991, GeoDa), so <code>w</code> stays in <code>[0, 1]</code> and <code>a &#x3C;= 0</code> (counts no more dispersed
than Poisson, common for small <code>n</code> or low counts) shrinks every rate fully to <code>m</code>. esda <code>Empirical_Bayes</code>
does not clamp, so with <code>a &#x3C; 0</code> its <code>w</code> leaves <code>[0, 1]</code> and rates are pushed away from <code>m</code>, possibly below
zero. Pass <code>clampPriorVariance: false</code> for exact esda parity. This is a default change.</li>
<li><code>standardizedRates</code> never clamps <code>a</code>; it keeps esda's <code>assuncao_rate</code> guard (<code>v = m / b</code> when <code>a + m / b &#x3C; 0</code>).</li>
<li>Optional <code>output.rawRates</code> and <code>output.summary</code> (<code>GPU_EMPIRICAL_BAYES_SUMMARY</code>, 8 floats: count, event sum,
population sum, pooled rate, weighted rate variance, prior variance, clamped prior variance). The
<code>priorVariance</code> slot stays unclamped (esda <code>ebi_a</code>); <code>clampedPriorVariance</code> is <code>max(a, 0)</code>.</li>
<li>Optional <code>output.includedCount</code> writes the exact included-row count to a single uint32 word.</li>
</ul>
<p>Sums are fixed-order two-level trees, so results are bitwise reproducible. Excluded rows are NaN, which
<code>GPULocalMoran</code>, <code>GPUGlobalSpatialStatistics</code> and the permutation tests exclude. Write
<code>standardizedRates</code> to a transient view and pass it as <code>values</code>. For the neighborhood-pooled variant see
<a href="#gpuspatialempiricalbayesrates"><code>GPUSpatialEmpiricalBayesRates</code></a>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUEmpiricalBayesRates, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUEmpiricalBayesRatesProps, GPUGlobalSpatialStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGlobalSpatialStatisticsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> events</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'events'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'populations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> z</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'standardizedRates'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGlobalSpatialStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'summary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUEmpiricalBayesRates</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({events, populations, output: {standardizedRates: z}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGlobalSpatialStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights, values: z, statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'moran'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], output: {summary}})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<h4 id="how-it-computes-15">How it computes</h4>
<p>{/* lens:GPUEmpiricalBayesRates */}</p>
<p><a href="/luma-contributors/fn/empirical-bayes-rates">View Empirical Bayes rates (datum)</a></p>
<p><a href="/luma-contributors/fn/empirical-bayes-rates">View Empirical Bayes rates (formula)</a></p>
<p><a href="/luma-contributors/fn/empirical-bayes-rates">View Empirical Bayes rates (kernel)</a></p>
<p><a href="/luma-contributors/fn/empirical-bayes-rates">View Empirical Bayes rates (graph)</a></p>
<h3 id="gpuspatialempiricalbayesrates"><code>GPUSpatialEmpiricalBayesRates</code></h3>
<p>Invalid focal rows output NaN; invalid donors are excluded. The spatial smoother exposes no
invalidCount port; use its eligibility rules and NaN focal outputs. Nonfinite or negative events
and nonfinite/nonpositive populations are invalid.</p>
<p>Pool each tract with its queen neighbours into a local prior, returning spatial rates and shrunken rates per tract.</p>
<p><a href="/luma-contributors/fn/spatial-empirical-bayes-rates">View Spatial Empirical Bayes rates (result)</a></p>
<p>Neighborhood-pooled rate smoothing (esda 2.10 <code>Spatial_Rate</code> and <code>Spatial_Empirical_Bayes</code>, libpysal 4.15
weights). The neighborhood of an included row <code>i</code> is <code>i</code> plus its active neighbors (slots with positive
weight to another row, the shared neighbor rule) that are included
(nonzero optional <code>mask</code>, finite nonnegative <code>events</code>, finite positive <code>populations</code>), at both focus and donor rows; only the weights' structure counts (esda sets
<code>transform = 'b'</code>; a slot stored with weight 0 is not a neighbor here). With <code>E = sum e</code>, <code>B = sum b</code> and <code>n</code> members: the spatial rate is <code>E / B</code>
(<code>Spatial_Rate.r</code>), the local prior mean is <code>m = E / B</code>, the local variance is
<code>s2 = sum b (e / b - m)^2 / B</code>, <code>a = max(s2 - m / (B / n), 0)</code>, and the smoothed rate is
<code>w e_i / b_i + (1 - w) m</code> with <code>w = a / (a + m / b_i)</code>. <code>events</code> and <code>populations</code> are <code>float32</code> or
<code>uint32</code>. Outputs are the optional <code>output.spatialRates</code>, <code>output.smoothedRates</code>, <code>output.priorMeans</code> and
<code>output.priorVariances</code> (NaN for excluded rows). One invocation reduces each row
over its ascending slots, so results are bitwise reproducible. An eligible isolate retains its own
rate; an invalid focus is NaN. Zero event counts remain eligible. For events <code>[6,-2]</code>, populations
<code>[30,10]</code> and reciprocal unit edges, the spatial rates are <code>[.2,NaN]</code>: the negative-event row is
excluded both as a focus and as a donor. The spatial-rate recipe's default <code>islandPolicy: 'undefined'</code>
instead returns <code>[NaN,NaN]</code>; its <code>'own-rate'</code> policy retains <code>[.2,NaN]</code>.</p>
<p>If <code>weights.status.overflow</code> or <code>weights.status.candidateOverflow</code> is nonzero on the outer
weights or any CSR chunk, the neighborhoods are incomplete. Every requested rate and prior
output is NaN until all supplied loss flags are zero. The weight structure and loss views are
captured at construction; replacing the caller's status object cannot remove that guard.
The retained GPU buffer contents remain inputs to each submission.</p>
<p>The rate-smoothing showcase also withholds the selected county's neighborhood-pooled readout
and clears its neighbor outline while either weights loss flag is set. The county's own births,
exposure and raw rate remain available; the neighborhood readout and outline recover when both
flags clear.</p>
<p>esda 2.10.0 <code>Spatial_Empirical_Bayes</code> itself sets <code>r_var[r_var &#x3C; 0] = 0</code>, so the clamp matches esda and needs
no option (unlike the global <code>Empirical_Bayes</code>, which does not clamp; see
<a href="#gpuempiricalbayesrates"><code>GPUEmpiricalBayesRates</code></a>). The spec pins esda 2.10.0 on a 6x6 queen lattice (spatial
rate within 1e-5 relative, smoothed within 2e-4 in f32) and on low-dispersion counts where the local <code>a</code>
clamps. Deviations: a neighborhood with no events gives <code>0 / 0 = NaN</code> in esda and 0 here; rows excluded by the
mask or a non-positive population are skipped as neighbors instead of raising; a neighbor ID equal to the
focus row is skipped, where esda would count it twice.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpatialEmpiricalBayesRates, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialEmpiricalBayesRatesProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> events</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'events'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'populations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> smoothedRates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialEmpiricalBayesRatesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'smoothedRates'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialEmpiricalBayesRates</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({events, populations, weights, output: {smoothedRates}}));</span></span></code></pre>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPUSpatialEmpiricalBayesRates */}</p>
<p><a href="/luma-contributors/fn/spatial-empirical-bayes-rates">View Spatial Empirical Bayes rates (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-empirical-bayes-rates">View Spatial Empirical Bayes rates (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-empirical-bayes-rates">View Spatial Empirical Bayes rates (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-empirical-bayes-rates">View Spatial Empirical Bayes rates (graph)</a></p>
<h3 id="gpubym2conditionalmode"><code>GPUBYM2ConditionalMode</code></h3>
<p>Fit the joint conditional Poisson posterior mode of areal log-relative risks at caller-supplied
BYM2 mixing <code>phi</code> and precision <code>tau</code>. Expected counts <code>E</code> set the baseline and the additional
intercept is fixed at zero. Each fitted mean is
<code>E[i] * exp(structuredEffects[i] + unstructuredEffects[i])</code>.</p>
<p>The structured field has sum zero. For the graph Laplacian <code>Q = D - W</code>, the operator computes
the geometric mean <code>s</code> of the diagonal of the constrained inverse <code>Q+</code> and uses <code>s * Q</code> as the
intrinsic precision. It scales the structured field by <code>sqrt(phi / tau)</code> and the independent
standard normal field by <code>sqrt((1 - phi) / tau)</code>. Uniformly rescaling the conductances preserves
the scaled prior in exact arithmetic. Both mixing endpoints are supported. At zero mixing the
graph still undergoes CSR and connectivity validation and spatial factorization is skipped.
The independent effect can have a nonzero mean. <a href="https://doi.org/10.1177/0962280216660421">Riebler, Sørbye, Simpson and Rue (2016)</a></p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format and shape</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>counts</code></td>
<td>Packed <code>uint32</code>. Original observed counts for 2–16 areas, each at most 16,777,216.</td>
</tr>
<tr>
<td><code>expectedCounts</code></td>
<td>Packed <code>float32</code>. One finite nonnegative expected count per area. A zero expectation requires a zero observed count.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>One square packed CSR with 1–256 allocated neighbor slots. Use ascending unique neighbor IDs with no self slots. Positive weights are symmetric conductances. Zero weights do not connect areas. Capacity after the terminal offset is ignored.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Three packed <code>float32</code> values for mixing in [0, 1], finite precision of at least 2^-96, and Newton step tolerance in [1e-6, 1e-2]. The tolerance defaults to 2e-6.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>Construction-time Newton update budget from 0 to 64, default 24.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Four packed <code>float32</code> views with exactly one row per area, and one <code>output.validity</code> word and four one-row <code>uint32</code> status views.</td>
</tr>
</tbody>
</table>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUBYM2ConditionalMode, getGPUBYM2ConditionalModeParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUBYM2ConditionalModeProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> views</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUBYM2ConditionalModeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counts'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'expectedCounts'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'weights'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bym2-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUBYM2ConditionalModeParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({mixing: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, precision: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUBYM2ConditionalMode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">views, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}));</span></span></code></pre>
<p>Input contents can change between graph submissions while view shapes and the Newton budget stay
fixed. Each fit starts at zero and uses dense float32 Cholesky with a bounded line search. At the
area cap the Newton matrix is 31 × 31, and initialization uses eight storage bindings. The precision
floor reserves exponent headroom for the likelihood curvature. Ill-conditioned graphs and extreme
inputs can still invalidate the fit.</p>
<p>The four outputs are the additive <code>structuredEffects</code> and <code>unstructuredEffects</code>, their sum in
<code>logRelativeRisks</code>, and <code>fittedCounts</code> with the expected-count offset applied. All output views
must be disjoint from the inputs, including supplied CSR status and distance views. The effect
and status publications can use disjoint regions of one buffer. Views bound within one
publication require disjoint aligned binding ranges.</p>
<ul>
<li><code>validity</code> is one for a finite result, including a budget exit. A malformed or disconnected CSR,
invalid count or parameter, or unresolved numerical fit clears validity and publishes NaN in
all four row outputs.</li>
<li><code>converged</code> certifies that every area's full Newton displacement in each additive effect is
within <code>tolerance * max(1, abs(currentEffect))</code>. With a zero budget the initial iterate is
certified if its gradient is zero.</li>
<li><code>iterationCount</code> counts attempted Newton updates. A finite budget exit with convergence still
unresolved has <code>iterationLimitReached = 1</code> and <code>converged = 0</code>.</li>
<li><code>inputIncomplete</code> flags a supplied zero CSR completeness word or nonzero overflow, candidate
overflow or input incompleteness. Those inputs invalidate the fit.</li>
</ul>
<p>Interpret the result as a mode conditional on the supplied hyperparameters. Hyperparameter
integration, posterior uncertainty and scaling disconnected components remain open.</p>
<p>{/* lens:GPUBYM2ConditionalMode */}</p>
<p>{/* parameters: GPUBYM2ConditionalMode generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpubym2conditionalmode-parameters"><code>GPUBYM2ConditionalMode</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUBYM2ConditionalMode</code>.</p>
<ul>
<li>Packer: <code>getGPUBYM2ConditionalModeParameterValues(parameters, id?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUBYM2ConditionalModeParameterValues</code>:</p>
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
<td><code>mixing</code></td>
<td><code>number</code></td>
<td>Fraction assigned to the scaled spatial prior, in [0, 1].</td>
</tr>
<tr>
<td><code>precision</code></td>
<td><code>number</code></td>
<td>Overall prior precision, a finite float32 of at least 2^-96.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Additive-effect Newton step tolerance. Defaults to 2e-6.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuemerginghotspots"><code>GPUEmergingHotSpots</code></h3>
<p>Classify a space-time cube into ArcGIS emerging hot and cold spot categories, returning Gi* z-scores, Mann-Kendall trends and categories.</p>
<p><a href="/luma-contributors/fn/emerging-hot-spots">View Emerging hot spots (result)</a></p>
<p>ArcGIS-style emerging hot spot analysis over a dense space-time cube, on a regular lattice or on any
spatial weights.
<code>values</code> is indexed <code>cell * sliceCount + slice</code> (the <code>GPUTemporalReduction</code> layout, <code>cell = row * gridWidth + column</code>); a <code>float32</code> view treats NaN as a missing bin, a <code>uint32</code> view (for example
<code>GPUTemporalReduction</code> <code>validCount</code>) is read as <code>f32(count)</code>. An optional per-cell <code>mask</code> excludes cells.
<code>cellCount</code> must be less than <code>2^24</code>. The full <code>cellCount * sliceCount</code> array must fit one
storage binding. <code>getCommandNodes</code> checks that binding limit.</p>
<p>Keep cell identities and period order fixed across the entire cube and the weights rows. Joining
independently sorted occupied-cell tables is insufficient: use one cell dictionary and one period
axis, then build the dense cube in that order. For dictionary <code>[20, 10]</code>, events in cells
<code>[10, 20, 20]</code> at periods <code>[0, 1, 1]</code> give counts <code>[0, 2, 1, 0]</code>. An observed empty bin is zero;
an unknown observation is float NaN and is excluded from the population. When gathering sparse
unsigned counts, set <code>GPUKeyLookupGather.unmatchedValue: 0</code> for observed-empty bins; its default
unsigned no-match sentinel is not a missing observation to this contributor. For <code>[0, 2, 1, 0]</code>,
the independent population count is 4, mean is 0.75 and variance is 0.6875.</p>
<p>Pass exactly one neighborhood: <code>gridWidth</code> and <code>gridHeight</code> for the lattice, with a per-frame
<code>radius</code> in cells, or <code>weights</code> over the cells (rows are cells) plus a compile-time <code>selfWeight</code>,
which works on H3 cells, polygons or points. With binary weights equal to the lattice disc, weights
mode reproduces lattice mode.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUEmergingHotSpots, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUEmergingHotSpotsProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addEmergingExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUEmergingHotSpotsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // values/giZScores/p-values: 64*64*24; trends/category/counts/lastValidSlice: 64*64.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Optional globalStatistics: four float32 words; includedCount: one uint32 word.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'emerging'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hotSpots</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUEmergingHotSpots</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, gridWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gridHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sliceCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">24</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(hotSpots);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, temporalWindow: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, confidenceLevel: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.95</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(hotSpots.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {hotSpots, parameterBuffer, metadata: hotSpots.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getInferenceMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings)};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Defaults changed: <code>multipleTesting</code> is <code>'benjamini-hochberg'</code> (it was no correction), <code>confidenceLevel</code> is 0.95
(it was 0.9), the trend level is <code>1 - confidenceLevel</code>, <code>minimumTrendSliceCount</code> is 10, and
<code>finalSlice</code> is <code>'require'</code>. Pass <code>multipleTesting: 'none'</code> for the previous rule.
Use <code>getGPUEmergingHotSpotsCriticalZ(confidenceLevel)</code> to look up the two-sided normal critical z
for 0.9, 0.95 or 0.99. The lookup rejects other levels.</p>
<p>Passes (deterministic, no float atomics):</p>
<ol>
<li>
<p>Global <code>n</code>, mean and population standard deviation of valid bins: fixed workgroup trees over
4096-bin blocks, followed by a workgroup tree over block partials. A second-pass mean correction
and stored centered deviations keep an additive offset from destroying the variance and Gi*.
When a range bound certifies that the unscaled square sum fits, the reduction uses the
original float32 arithmetic. Otherwise it scales the corrected deviations by a common power
of two before squaring, divides the scaled square sum by the exact included-bin count, then
restores the variance to the original units. This covers overflow of an individual square or
of the undivided sum of finite squares when the final variance has enough float32 headroom.
For six bins <code>0..5</code> scaled by <code>2^62</code>, the population variance is <code>(35/12) * 2^124</code>.</p>
<p>Raw-value and first-deviation partial sums and their merges must fit float32 before division.
For example, two values of <code>2^127</code> overflow the raw sum even though their mean and variance
fit. The mean, its correction and the Gi* window intermediates must also fit float32. Near the
float32 maximum, rounding in the scaled squares, sums or division can turn a finite binary64
variance into positive infinity during restoration. Gi* scores are outside the supported
numerical range in that case.</p>
</li>
<li>
<p>Space-time Gi* per bin: the spatial neighbors (lattice cells with <code>dx^2 + dy^2 &#x3C;= radius^2</code>, or
the cell's weights row plus the cell itself at <code>selfWeight</code>) over the current and <code>temporalWindow</code>
previous slices, <code>z = sum w (x - X) / (S sqrt((n S1 - W^2) / (n - 1)))</code> over valid bins.
The weighted route scales each slice's coefficients by a power of two. Its centered coefficient
moments use a verified strict majority among usable coefficients in each slice when comparable
to the positive focal weight. Otherwise they use the smallest comparable usable coefficient,
with the focal coefficient as fallback. Masked and non-finite neighbor bins cannot choose the
scale or origin. The temporal merge converts each slice's weighted sum and coefficient moments
to the largest scale in the window and a common origin before combining them. The weighted route
uses compensated sums for the centered coefficient squares and population residual mean.
It carries the rounding corrections for both weighted and unweighted deviations through the
temporal merge. Zero coefficients for valid bins outside
the neighborhood/window are included, avoiding subtraction of large nearly equal squared sums.
Exactly uniform weights over the full population have zero spread and undefined Gi*;
nearly uniform weights retain their small positive spread and valid scores.
The numerator removes the same common coefficient before summation. Over the complete
population that coefficient cancels exactly, so long unit-weight rows sum only the exceptional
coefficients. Power-of-two rescaling of the near-uniform weights preserves these scores.
With complete weights and the cube and mask fixed, removing a CSR edge whose neighbor is
excluded at every slice in a focal window preserves that focal bin's Gi* score and raw p-value
on the same device. If the neighbor participates in another window, removing the edge can
change other scores, adjusted p-values, trends and classifications. The all-output bitwise
comparison covers removal of an edge whose neighbor is excluded at every slice of the cube.</p>
</li>
<li>
<p>Two-sided normal p-values <code>erfc(|z| / sqrt(2))</code> of every valid Gi* bin, adjusted by
<code>GPUMultipleTestingAdjustment</code> over the whole family of valid bins of the cube (never a display
mask). A bin is hot or cold when its adjusted p-value is at most <code>1 - confidenceLevel</code>, with the
sign of z. With <code>multipleTesting: 'none'</code> the rule is <code>|z| >= criticalZ</code> with the same two-sided
critical values, and the p-value passes are skipped unless <code>output.pValues</code> or
<code>output.adjustedPValues</code> is requested. Bins within a temporal window overlap and neighboring cells share observations, so the
tests are dependent: Benjamini-Hochberg is only guaranteed under positive dependence, and
<code>'benjamini-yekutieli'</code> controls the false discovery rate under arbitrary dependence at a cost in
power of about <code>ln m</code>. The cube needs fewer than 2^31 bins and every binding must also fit the
device's <code>maxStorageBufferBindingSize</code>; the device limit is normally tighter.</p>
</li>
<li>
<p>Per-cell Mann-Kendall on the finite z series: exact integer <code>S</code>, tie-corrected variance
<code>[n(n-1)(2n+5) - sum t(t-1)(2t+5)] / 18</code> (ties by exact f32 equality), continuity-corrected z, and a
two-sided p-value from the Numerical Recipes <code>erfcc</code> fit. Consecutive Gi* values share
<code>temporalWindow</code> slices, so the series is serially correlated and this p-value is anti-conservative
(ESRI has the same property): treat the trend level as a screening threshold. Cells with fewer
than <code>minimumTrendSliceCount</code> finite slices (default 10, ESRI guidance) get NaN <code>trendZ</code> and
<code>trendP</code>.</p>
</li>
<li>
<p>Classification into the 17 <code>GPU_EMERGING_HOT_SPOTS_CATEGORIES</code> (0 = no pattern, hot 1..8, cold 9..16:
new, consecutive, intensifying, persistent, diminishing, sporadic, oscillating, historical) plus
<code>UNDETERMINED</code> (17).</p>
</li>
</ol>
<p>Sporadic follows current ArcGIS Pro: a sporadic hot (cold) spot has a statistically significant hot
(cold) final slice, with fewer than 90% hot (cold) slices and no cold (hot) slice. A cell with only
hot (or only cold) history and a non-significant final slice is therefore <code>NO_PATTERN</code>, not sporadic.
Earlier versions labelled such a cell sporadic, and the default changed. Pass
<code>sporadicRequiresFinalSlice: false</code> to the packer (a per-frame setting, no rebuild) to reproduce results
computed under the older rule; it changes only that neutral-final case.</p>
<p><code>UNDETERMINED</code> marks a cell whose category cannot be decided: with <code>finalSlice: 'require'</code> (the
default) a cell with data whose last slice is missing, and a cell that is persistent in one direction
(Intensifying, Persistent or Diminishing, hot or cold) but has fewer finite slices than
<code>minimumTrendSliceCount</code>. It is never silently reported as Persistent. <code>finalSlice: 'last-valid'</code>
keeps the old behavior, where the last finite slice stands in for the final slice, so a stale cell can
be labelled New or Persistent for a period it has no data in. Cells without any finite slice stay
<code>NO_PATTERN</code>. The optional <code>output.lastValidSlice</code> gives each cell's last finite slice index
(<code>GPU_EMERGING_HOT_SPOTS_NO_SLICE</code>, <code>0xffffffff</code>, for none).
A missing final slice alone does not suppress the trend: <code>trendZ</code> and <code>trendP</code> remain defined
when there are enough finite slices, even when the category is <code>UNDETERMINED</code>.</p>
<p>Topology options, output routes and neighborhood descriptors (including chunk and status handles)
are snapshotted at construction. Buffer contents remain per-frame inputs. If any supplied
<code>weights.status.overflow</code> or <code>candidateOverflow</code> flag is nonzero, including aggregate or nested
chunk flags, every Gi* bin, raw/adjusted p-value, <code>trendZ</code> and <code>trendP</code> is NaN,
even when <code>minimumTrendSliceCount</code> is zero. Every cell publishes category 17 (<code>UNDETERMINED</code>),
zero <code>trendS</code>, zero hot/cold slice counts and <code>GPU_EMERGING_HOT_SPOTS_NO_SLICE</code> for
<code>lastValidSlice</code>. On complete neighborhoods, all-missing cells retain <code>NO_PATTERN</code> (category 0)
alongside finite cells with no qualifying pattern. Category 0 is not a missing-data test:
a finite, nonsignificant Gi* series such as <code>[0.3, 0.2, 0.1]</code> can also produce it. Clearing all loss flags restores scores,
trends, counts and categories on the next submission of the same graph. Independent input
<code>globalStatistics</code> and exact <code>includedCount</code> remain available because
they do not depend on neighborhood edges.</p>
<p>Legend contract: category codes never change meaning with <code>multipleTesting</code>, <code>confidenceLevel</code> or
<code>finalSlice</code>; those options only change which bins are hot or cold and which cells are undetermined.
<code>getInferenceMetadata(settings)</code> returns a plain <code>GPUInferenceMetadata</code> for the legend, derived from the
same <code>GPUEmergingHotSpotsSettings</code> that <code>getParameterValues(settings)</code> packs. With an explicit
<code>criticalZ</code> and no correction, <code>significanceLevel</code> is the two-sided normal tail of the encoded
float32 critical value (<code>criticalZ: 1</code> gives <code>0.3173105079</code>); otherwise it is
<code>1 - confidenceLevel</code>. The separately configured trend level is unchanged. The space-time
recipe snapshots each settings update once before packing and publishing metadata, including
accessor-backed settings. <code>getParameterValues</code> takes <code>multipleTesting</code> from the node and rejects a
different <code>settings.multipleTesting</code>, so the packed values and the legend cannot disagree.</p>
<p><code>criticalZ</code> is only accepted with <code>multipleTesting: 'none'</code> (the parameter packer throws otherwise).
Without a correction <code>confidenceLevel</code> must be 0.9, 0.95 or 0.99 or <code>criticalZ</code> must be given; with a
correction any level in <code>(0, 1)</code> works.</p>
<p>The parameter packer also checks the encoded float32 domain. Radii, windows and minimum trend
lengths must stay finite; <code>criticalZ</code> must stay positive; trend and bin significance levels must
stay strictly between 0 and 1; and <code>persistentFraction</code> must stay above 0.5 and at most 1. Values
that overflow, underflow to zero, or round onto a forbidden boundary throw before writing the target.
Unsupported <code>multipleTesting</code> names are rejected by both the packer and the contributor.</p>
<p>Per-frame parameters (radius, temporal window, confidence level, critical z, trend significance,
persistence fraction, minimum trend length, the Sporadic rule) live in a parameter buffer and never rebuild the graph.
Compile-time: <code>gridWidth</code>, <code>gridHeight</code>, <code>sliceCount</code> (at most 256), <code>maximumRadius</code> (at most 32),
<code>multipleTesting</code>, <code>finalSlice</code>, value format, optional views. Outputs are caller-owned fields of
<code>output</code> (<code>GPUEmergingHotSpotsOutput</code>): <code>giZScores</code> (per bin), <code>trendZ</code>, <code>trendP</code>, <code>trendS</code>, <code>category</code>,
<code>hotSliceCount</code>, <code>coldSliceCount</code> (per cell), optional <code>pValues</code> and <code>adjustedPValues</code> (per bin),
optional <code>lastValidSlice</code> (per cell) and optional <code>globalStatistics</code>
<code>[n, mean, variance, standardDeviation]</code> as float32. Optional <code>includedCount</code> is the exact uint32
count of finite bins in unmasked cells, including bins whose Gi* is undefined.
Empty input publishes four zero moments and count zero. Constant input has zero variance and
undefined Gi*, rather than a zero z-score.</p>
<h4 id="how-it-computes-17">How it computes</h4>
<p>{/* lens:GPUEmergingHotSpots */}</p>
<p><a href="/luma-contributors/fn/emerging-hot-spots">View Emerging hot spots (datum)</a></p>
<p><a href="/luma-contributors/fn/emerging-hot-spots">View Emerging hot spots (formula)</a></p>
<p><a href="/luma-contributors/fn/emerging-hot-spots">View Emerging hot spots (kernel)</a></p>
<p><a href="/luma-contributors/fn/emerging-hot-spots">View Emerging hot spots (graph)</a></p>
<p>{/* parameters: GPUEmergingHotSpots generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuemerginghotspots-parameters"><code>GPUEmergingHotSpots</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUEmergingHotSpots</code>.</p>
<ul>
<li>Packer: <code>getGPUEmergingHotSpotsParameterValues(settings, target?, id?)</code>, writes <code>GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least 8 elements. A new array is returned when omitted.</li>
<li><code>id</code> (<code>unknown</code>): Error-message identity, supplied by the contributor for instance-specific diagnostics.</li>
</ul>
</li>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEmergingHotSpotsParameterValues</code>:</p>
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
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Lattice mode: spatial neighborhood radius in lattice cells. Cell <code>(dx, dy)</code> offsets with <code>dx * dx + dy * dy &#x3C;= radius * radius</code> are neighbors (the focal cell included, so <code>0</code> is the focal cell alone). Clamped to the compile-time <code>maximumRadius</code>. Ignored in weights mode. Defaults to <code>0</code>.</td>
</tr>
<tr>
<td><code>temporalWindow</code></td>
<td><code>number</code></td>
<td>Temporal window <code>k >= 0</code>: neighbors span the current slice and the <code>k</code> previous slices.</td>
</tr>
<tr>
<td><code>confidenceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Confidence level of hot and cold bins, in <code>(0, 1)</code>. A bin is hot or cold when its adjusted two-sided p-value is at most <code>1 - confidenceLevel</code>. With <code>multipleTesting: 'none'</code> only <code>0.9</code>, <code>0.95</code> and <code>0.99</code> (the tabulated critical z values) or an explicit <code>criticalZ</code> are accepted. Defaults to <code>0.95</code> (it was <code>0.9</code>).</td>
</tr>
<tr>
<td><code>criticalZ</code> (optional)</td>
<td><code>number</code></td>
<td>Explicit critical z that overrides <code>confidenceLevel</code> for hot and cold bins. Only meaningful without a correction: it requires <code>multipleTesting: 'none'</code> and throws otherwise, because a fixed critical z cannot express a family-wise or false discovery rate threshold.</td>
</tr>
<tr>
<td><code>multipleTesting</code> (optional)</td>
<td><code>GPUMultipleTestingMethod</code></td>
<td>The compile-time <code>multipleTesting</code> of the node these settings feed. It does not change the packed values; it makes the packer reject a <code>criticalZ</code> combined with a correction and decide whether <code>confidenceLevel</code> must be tabulated. Defaults to <code>'benjamini-hochberg'</code>, like the node. <code>GPUEmergingHotSpots.getParameterValues</code> fills it from the node and rejects a different value.</td>
</tr>
<tr>
<td><code>trendSignificanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided p-value at or below which the Mann-Kendall trend is significant, in <code>(0, 1)</code>. Defaults to <code>1 - confidenceLevel</code>. Consecutive Gi* z values share <code>temporalWindow</code> slices, so the series is serially correlated and this p-value is anti-conservative (ESRI has the same property); treat it as a screening threshold.</td>
</tr>
<tr>
<td><code>minimumTrendSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Cells with fewer finite slices than this get NaN <code>trendZ</code> and <code>trendP</code>, and a persistent cell that would need the trend decision gets <code>UNDETERMINED</code>. A non-negative integer; <code>0</code> disables the guard. Defaults to 10, ESRI's guidance for Mann-Kendall.</td>
</tr>
<tr>
<td><code>persistentFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction of slices that makes a spot persistent or historical, in <code>(0.5, 1]</code>. Default <code>0.9</code>.</td>
</tr>
<tr>
<td><code>sporadicRequiresFinalSlice</code> (optional)</td>
<td><code>boolean</code></td>
<td>Whether Sporadic hot and cold need a statistically significant hot (cold) final slice, as current ArcGIS Pro defines them. Defaults to <code>true</code>. <code>false</code> restores the older rule that also labels a cell with a non-significant final slice Sporadic when it has only hot (cold) history, so results computed before the change can be reproduced. Only that neutral-final case changes; a location that fails the new test is <code>NO_PATTERN</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="addspacetimehotspotsrecipe"><code>addSpaceTimeHotSpotsRecipe</code></h3>
<p>Turn timestamped events into an emerging hot spot map, returning the month-by-cell cube, Gi* z-scores, trends and categories.</p>
<p><a href="/luma-contributors/fn/space-time-hot-spots-recipe">View Space-time hot spots (result)</a></p>
<p>Timestamped events to an emerging hot spot map: <code>GPUCalendarBuckets</code> decodes the event times, an
adapter bins every event into a dense <code>cell * sliceCount + slice</code> cube, <code>GPUEmergingHotSpots</code>
classifies it and an ordinal <code>GPUColorScale</code> colors the categories (18 palette entries, 0 to 17).</p>
<p>For <code>cells.kind: 'lattice'</code>, optional <code>cells.spatialContext</code> describes positions and bounds, defaults to
native planar, and rejects longitude/latitude. <code>result.spatialContext</code> returns this resolved context;
with caller-supplied cell IDs it carries <code>cells.weights.spatialContext</code> when declared.</p>
<p>For <code>output.status</code>, bind GPU destinations only to <code>skippedEventCount</code>, <code>groupOverflow</code>, and
<code>groupRequiredCount</code>. An unsupported field declared with GPU storage fails during preparation,
before the caller graph is changed. This includes inherited and non-enumerable data properties.
The recipe leaves unsupported status getters, CPU attachment getters, and lazy metadata array
elements unread. It reads each supported status getter once for preparation and declaration.</p>
<p>Slices are absolute time steps, the ArcGIS "time step interval", so the Mann-Kendall trend runs over
a monotone axis:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  addSpaceTimeHotSpotsRecipe, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpaceTimeHotSpotsRecipeProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addSpaceTimeExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpaceTimeHotSpotsRecipeProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">    'parameters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'settings'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'slices'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'multipleTesting'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // One encoded timestamp per event; inputs include the typed calendar and cell metadata.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'space-time-hot-spots'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> spaceTime</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addSpaceTimeHotSpotsRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, parameters: parameterBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    settings: {temporalWindow: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    slices: {step: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'month'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, interval: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: {year: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2022</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, month: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, count: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    multipleTesting: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'benjamini-yekutieli'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spaceTime.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">setSettings</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({temporalWindow: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {spaceTime, parameterBuffer};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Slice <code>floor((stepIndex(t) - stepIndex(origin)) / (interval * stepsPerUnit))</code> holds the events at
local time <code>t</code> (the same UTC-offset semantics as <code>GPUCalendarBuckets</code>). <code>stepIndex</code> counts whole
steps: <code>year</code>, <code>year * 4 + quarter - 1</code>, <code>year * 12 + month - 1</code>, days since the epoch for <code>'day'</code> and
<code>'week'</code> (a week is 7 days anchored to the origin day), hours since the epoch for <code>'hour'</code>. It is
integer arithmetic on the GPU (Hinnant's <code>days_from_civil</code>) and on the CPU
(<code>getSpaceTimeSliceIndex</code>). Events before the origin or past the last slice are skipped and counted
in the <code>slice-range</code> status stage (<code>invalidCount</code>, or the <code>output.status.skippedEventCount</code> override). The sorted path's
<code>cube-counts</code> stage also reports <code>requiredCount</code> (the <code>output.status.groupRequiredCount</code> destination).</p>
<p>Optional <code>timeZone: GPUCalendarBucketsTimeZone</code> forwards a transition table from
<code>getGPUTimeZoneTransitionTable</code> to <code>GPUCalendarBuckets</code>, which searches it per row on the GPU.
It is mutually exclusive with <code>utcOffsets</code>; setting both throws. With an <code>'hour'</code> step, local
slices on transition days are 0 h or 2 h long, so use UTC for hourly cubes.</p>
<p>A trend requires consecutive time slices. For cyclic profiles such as hour of day or weekday,
use a non-trend summary such as <code>GPUCalendarBuckets</code> <code>hourWeekdayCounts</code>.</p>
<p><code>multipleTesting</code> (default <code>'benjamini-hochberg'</code>) and <code>finalSlice</code> (default <code>'require'</code>) pass through
to <code>GPUEmergingHotSpots</code>. The per-frame <code>settings</code> (<code>GPUSpaceTimeHotSpotsRecipeSettings</code>: the emerging
hot spot settings without <code>multipleTesting</code>) are packed by the recipe into its <code>parameters</code>
<code>GPUParameterBuffer</code>, and <code>result.inference</code> (a plain <code>GPUInferenceMetadata</code> object) is
<code>GPUEmergingHotSpots.getInferenceMetadata</code> of the same object; <code>result.setSettings</code> repacks both. The
result also has optional <code>pValues</code>, <code>adjustedPValues</code> and <code>lastValidSlice</code> outputs.</p>
<h4 id="how-it-computes-18">How it computes</h4>
<p>{/* lens:addSpaceTimeHotSpotsRecipe */}</p>
<p><a href="/luma-contributors/fn/space-time-hot-spots-recipe">View Space-time hot spots (formula)</a></p>
<p><a href="/luma-contributors/fn/space-time-hot-spots-recipe">View Space-time hot spots (kernel)</a></p>
<p><a href="/luma-contributors/fn/space-time-hot-spots-recipe">View Space-time hot spots (graph)</a></p>
<h3 id="gpugeographicdistribution"><code>GPUGeographicDistribution</code></h3>
<p>Select at least one actual terminal view: counts, weightSums, meanCenters, medianCenters,
medianConverged, standardDistances, ellipses, directionalMeans (with lineEnds), ellipseVertices
or circleVertices. An empty output is invalid. Counts alone is a genuinely minimal request.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGeographicDistribution, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeographicDistributionProps}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One uint32 for one group.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicDistributionProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {positions, parameters, output: {counts}};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeographicDistribution.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props, device.limits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">plan.feasible) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">JSON</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">stringify</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(plan.constraints.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">filter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">check</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">check.satisfied)));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicDistribution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props));</span></span></code></pre>
<p><code>reduction:'auto'</code> selects chunked through 64 groups, sorted above 64; this is a crossover,
not a maximum group count. Forced chunked accepts at most 256 groups over the whole domain.
Preflight with actual device limits checks selected-route bindings and allocation sizes,
including grouped partial-sum scratch, vertex products and median command budget. These can
fail before allocation even when the group count fits. A topology-only plan without limits
does not certify bindings. Both routes are deterministic; float32 sum association can differ.</p>
<p>Measure the weighted centre, spread and ellipse of tract centroids, returning mean centre, standard distance and ellipse per group.</p>
<p><a href="/luma-contributors/fn/geographic-distribution">View Geographic distribution (result)</a></p>
<p><code>GPUGeographicDistribution</code> computes the ArcGIS "Measuring Geographic Distributions" statistics
over planar points, per group or per masked selection: counts, weight sums, mean centre, Weiszfeld
median centre, standard distance, standard deviational ellipse, linear directional mean, and
polygon rings for the ellipse and the standard-distance circle. Every statistic is Euclidean:
<code>spatialContext</code> (default native planar) rejects <code>longitude-latitude</code> at construction with a
"project positions to a planar frame first" error, and <code>GPURoseStatistic</code> does the same. A
spherical mean centre (normalised mean of 3D unit vectors) and a great-circle standard distance are
deferred, because they need a second implementation of every reduction pass in both the chunked and
the sorted path.</p>
<p>Declares <code>measure: 'distance'</code>: a Lambert equal-area local frame throws; use an
azimuthal-equidistant frame.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGeographicDistribution, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeographicDistributionProps, GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH, getGPUGeographicDistributionParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> groupIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'groupIds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanCenters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'meanCenters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ellipses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ellipses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ellipseVertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeographicDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ellipseVertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> x0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> y0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distribution-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicDistribution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, weights, groupIds, groupCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, mask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {meanCenters, ellipses, ellipseVertices}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUGeographicDistributionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({origin: [x0, y0], standardDeviations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>Inputs: <code>positions</code> (<code>float32x2</code>, fewer than 2^24 rows), optional <code>weights</code> (a non-finite,
negative or zero weight excludes the row), <code>groupIds</code> with compile-time <code>groupCount</code> (ids at or
above it are excluded), <code>mask</code>, and <code>lineEnds</code> for the directional mean.</li>
<li>Per-frame parameters (no recompile): <code>origin</code> (local origin subtracted before every sum for
float32 stability), <code>standardDeviations</code>, <code>ellipseConvention</code> (<code>'root-two'</code> scales the axes by
<code>sqrt(2)</code>, <code>'standard'</code> does not), <code>orientationOnly</code>, <code>medianTolerance</code>.</li>
<li>Median centre: Weiszfeld steps from the mean centre, all groups together, for at most the
compile-time <code>maximumMedianIterations</code> (default 24). Behavior change: the steps stop after the first one
in which every non-empty group moved at most <code>medianTolerance</code> (a GPU-written indirect dispatch skips the
rest), instead of always running <code>maximumMedianIterations</code> steps; <code>medianConverged</code> is then 1 for every
non-empty group.</li>
<li>Divisors are the weight sum, as in ArcGIS (not <code>n - 1</code>). Second moments are central (a mean
pass, then a pass about the mean), never <code>E[x^2] - E[x]^2</code>. No small-sample degrees-of-freedom
correction is applied, so for small <code>n</code> the spread is biased low by <code>sqrt((n - 1) / n)</code>; there is
no confidence interval or significance test.</li>
<li><code>ellipses</code> holds <code>[angle, sigmaX, sigmaY]</code> per group. As in ArcGIS the "y" axis is the long one
(<code>sigmaY >= sigmaX</code>). <code>angle</code> is counter-clockwise from +x of the short x axis, so the long axis
points at <code>angle + pi / 2</code>; a ring vertex is <code>M + R(angle) (sigmaX cos t, sigmaY sin t)</code>.
The larger eigenvalue uses a Jacobi correction. The smaller is the determinant divided by the
larger eigenvalue, with the determinant taken from a second, centered row pass: <code>p</code> is the
coordinate of larger variance, <code>r = s - a p</code> the compensated transverse residual with
<code>a = cov / var(p)</code>, and <code>det = var(p) * (var(r) - cov(r, p)^2 / var(p))</code>. Variance below the
float32 ulp of the rounded covariance entries is retained: points <code>±(100, 99) ± (1/64, 1/64)</code>
give a short axis of <code>0.000111039</code>, and the exactly collinear pair <code>±(1, float32(0.1))</code> gives
exactly 0, on both reduction routes. The pass adds one <code>groupCount * 20</code>-byte scratch binding.</li>
<li><code>directionalMeans</code> holds <code>[meanAngle, circularVariance, meanLength]</code> (angles counter-clockwise
from +x). With <code>orientationOnly</code>, angles are doubled before averaging and the mean angle lies in
<code>(-pi/2, pi/2]</code>.</li>
<li>Nonfinite and zero-length lines are excluded from every directional sum, including mean length,
while their valid start positions still contribute to the point statistics. Both reduction
routes use the same inclusion rule. Weighted medians use the Vardi-Zhang correction at a
coincident point; a coincident weight at least as large as the other points' pull fixes the iterate.</li>
<li>Settings must remain finite after float32 packing, and <code>standardDeviations</code> must remain positive.
Input coordinate/weight products, line squared lengths, moment sums and the covariance trace
must remain finite in float32; rescale units when these intermediates would overflow. The
ellipse discriminant scales its norm to avoid squaring an already large variance.</li>
<li><code>ellipseVertices</code> and <code>circleVertices</code> are counter-clockwise rings of <code>polygonVertexCount</code>
(default 64) vertices per group, not closed, ready for a deck.gl <code>PolygonLayer</code> or <code>PathLayer</code>.</li>
<li>The median centre runs at most <code>maximumMedianIterations</code> (default 24) Weiszfeld steps from the mean
centre; <code>medianConverged</code> is 1 when the last step moved at most <code>medianTolerance</code>.</li>
<li>Empty groups report 0 counts, weight sums and <code>medianConverged</code>, and NaN in the other outputs.</li>
<li>Determinism: rows are sorted by group once and every sum, including each Weiszfeld step, is a
fixed-order segmented tree sum. No float atomics; repeated encodings are bitwise identical.</li>
</ul>
<h4 id="how-it-computes-19">How it computes</h4>
<p>{/* lens:GPUGeographicDistribution */}</p>
<p><a href="/luma-contributors/fn/geographic-distribution">View Geographic distribution (datum)</a></p>
<p><a href="/luma-contributors/fn/geographic-distribution">View Geographic distribution (formula)</a></p>
<p><a href="/luma-contributors/fn/geographic-distribution">View Geographic distribution (kernel)</a></p>
<p><a href="/luma-contributors/fn/geographic-distribution">View Geographic distribution (graph)</a></p>
<p>{/* parameters: GPUGeographicDistribution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeographicdistribution-parameters"><code>GPUGeographicDistribution</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeographicDistribution</code>.</p>
<ul>
<li>Packer: <code>getGPUGeographicDistributionParameterValues(settings?)</code>, writes <code>GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeographicDistributionParameterValues</code>:</p>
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
<td><code>origin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Local origin <code>[x, y]</code> subtracted from every position before any sum, so float32 sums keep precision when the planar coordinates are large (for example Web Mercator meters). Choose a point near the data. Defaults to <code>[0, 0]</code>.</td>
</tr>
<tr>
<td><code>standardDeviations</code> (optional)</td>
<td><code>number</code></td>
<td>Number of standard deviations that scale <code>standardDistances</code>, <code>ellipses</code> and the vertex rings (ArcGIS offers 1, 2 and 3). Any positive number is accepted. Defaults to <code>1</code>.</td>
</tr>
<tr>
<td><code>ellipseConvention</code> (optional)</td>
<td><code>GPUGeographicDistributionEllipseConvention</code></td>
<td>Axis scaling of the ellipse: <code>'root-two'</code> scales the axes by <code>sqrt(2)</code> as the ArcGIS Directional Distribution tool does, <code>'standard'</code> uses the plain standard deviation along each principal axis. Defaults to <code>'root-two'</code>.</td>
</tr>
<tr>
<td><code>orientationOnly</code> (optional)</td>
<td><code>boolean</code></td>
<td>Treat lines as undirected (angles are doubled before averaging, so a line and its reverse agree). Only affects <code>directionalMeans</code>. Defaults to <code>false</code>.</td>
</tr>
<tr>
<td><code>medianTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance, in position units, under which the last Weiszfeld step counts as converged for <code>medianConverged</code>. The iteration stops once every non-empty group's last step is at most this value. Non-negative. Defaults to <code>GPU_GEOGRAPHIC_DISTRIBUTION_DEFAULT_MEDIAN_TOLERANCE</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuregionstatistics"><code>GPURegionStatistics</code></h3>
<p><code>GPURegionStatistics</code>, <code>GPURegionMask</code> and <code>GPUPickRegionMask</code> capture construction settings and
nested port maps. Shape view identities, histogram domain pairs, grid metadata, pick filters and
output/status views stay as validated even when the caller later mutates its props objects.
Update the contents of shape, value, mask, pick and other GPU views for per-frame changes.
Rectangle bounds (four floats), polygon storage (at least three vertices), vertex-count storage,
screen transforms (20 floats), every packed positions chunk used by a shape, and pick results
(at least four words) are validated at construction, including on the grid path.
A caller mask must use packed <code>uint32</code> rows (byte stride 4); aligned nonzero byte offsets work.
Compose a mask producer as <code>region: {kind: 'mask', ...producerOutput}</code> to preserve its optional
<code>status.overflow</code>. A nonzero flag sets <code>regionTruncated</code>, just as the direct pick-region route does;
the flag is read again on each submission, and omitted status means complete input.
For a <code>GPURegionStatistics</code> producer, pass its complete output, including <code>summary</code>. The consumer
reads the producer's <code>regionTruncated</code> and <code>candidatesTruncated</code> bits as mask membership loss,
preserving both reasons and ignoring <code>selectionTruncated</code>: compact-ID capacity does not truncate
the source-aligned mask. This summary takes precedence over aggregate <code>status.overflow</code>.
For a standalone mask producer without a summary, <code>status.overflow</code> must describe mask membership.</p>
<p>The compact <code>output.selectedRows.status.overflow</code> reports final selection capacity loss;
optional <code>candidateOverflow</code> reports truncated region input or grid candidate loss. Its <code>requiredCount</code> counts
selected rows reaching compaction and is a lower bound when candidates were lost.</p>
<p><code>GPURegionStatistics</code>: Select tract centroids inside a lasso and reduce them to counts, sum, mean, extremes and a histogram.</p>
<p><a href="/luma-contributors/fn/region-statistics">View Region statistics (result)</a></p>
<p><code>GPUPickRegionMask</code>: Convert a region-pick result into a deduplicated 0/1 mask over the source rows.</p>
<p><a href="/luma-contributors/fn/pick-region-mask">View Pick region mask (result)</a></p>
<p><code>GPURegionMask</code>: Test every point against a rectangle or lasso, writing one 0/1 mask value per row.</p>
<p><a href="/luma-contributors/fn/region-mask">View Region mask (result)</a></p>
<p>Selects points inside a per-frame rectangle, circle, lasso polygon (world space or screen pixels
through a view-projection transform), pick region (<code>GPUIndexPickingTarget.addRegionPass</code> result),
or caller mask, and reduces them into selected count, value count, sum, mean, minimum, maximum, and
a fixed-bin histogram packed into one small <code>output.summary</code> buffer. Optional stable selected IDs
(<code>output.selectedRows</code>, a <code>GPUCompactOutput</code>) and a 0/1 <code>output.mask</code> stay on the GPU for
highlighting. <code>GPURegionStatisticsReadback</code> reads the summary through a
<code>GPUReadbackRing</code> without stalling. <code>GPURegionMask</code> and <code>GPUPickRegionMask</code> are exported as
standalone building blocks.
Readback <code>binCount</code> must be an integer from 0 through 65,536; zero still copies the 32-byte header.
A failed copy releases its reserved ring slot before rethrowing, so an immediate valid retry can
use that slot.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURegionStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURegionStatisticsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lasso</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lassoCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> transform</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURegionStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURegionStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURegionStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'summary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> selectedRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURegionStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selectedRows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURegionStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  region: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygon'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, vertices: lasso, vertexCount: lassoCount.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    screenTransform: transform.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, values, histogram: {binCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {summary: summary, selectedRows}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Rectangle and lasso regions are inclusive, as luma.gl <code>GPUPointSpatialQuery</code> is for bounds and
polygons: a point exactly on the boundary is selected. Lasso membership is even-odd with an exact
side test. A point is on an edge when it lies in the edge's bounding box and the exact orientation
sign is zero; otherwise a straddling edge counts when the exact orientation sign puts the point
strictly on its inner side, so no f32 crossing abscissa decides the result.</p>
<p><code>GPURegionMask</code> writes a <code>GPURegionMaskOutput</code>. <code>GPUPickRegionMask</code> writes a
<code>GPUPickRegionMaskOutput</code> with a source-aligned <code>mask</code> and <code>status.overflow</code> set to 0 or 1.
Omit <code>status.antimeridianUncertainCount</code> and <code>status.poleUncertainCount</code> when constructing a
pick mask, since the pick route has no geographic polygon diagnostics. Both <code>GPUPickRegionMask</code>
and a <code>{kind: 'pick-region', picks}</code> region read the packed pick result from <code>picks</code>.</p>
<p>Coordinates: <code>spatialContext</code> defaults to native planar. Rectangle, lasso and pick regions are
topological tests and also accept <code>longitude-latitude</code> (metric <code>'none'</code>): edges are straight lines
in degree space and require linear edges. Prepare polygons that cross ±180 or enclose a pole with
<code>GPULonLatPolygonPreparation</code>. Optional <code>output.status.antimeridianUncertainCount</code> and
<code>output.status.poleUncertainCount</code> report unprepared rings in <code>GPURegionMask</code> and
<code>GPURegionStatistics</code>. These one-row <code>uint32</code> counters are cleared and rewritten every encoding
for world-space lon/lat lassos; planar contexts, screen-space lassos and other region kinds leave
them untouched. A lasso consumes one ring at a time, including an empty prepared copy through a
zero active vertex count. A <code>'radius'</code> region is a planar distance in
position units, so it throws at construction in <code>longitude-latitude</code> (the region kind is
compile-time); project positions to a planar frame first, or use a rectangle or lasso. Geographic
metrics are rejected. Radius selections measure distance and reject <code>local-lambert-equal-area</code> frames. <code>GPURegionMask</code> takes the same <code>spatialContext</code>; <code>GPUPickRegionMask</code> reads no
positions and has none.</p>
<p>An optional <code>spatialIndex: {kind: 'grid', index, candidateCapacity}</code> takes a caller-built
<code>GPUGridIndex</code> over the same positions and reduces only candidates from the cells a world-space
rectangle, circle, or lasso touches. Results match the full scan except for float reassociation in
<code>sum</code> and <code>mean</code>. Candidate queries include a one-cell halo around the touched cell rectangle
to cover float32 binning differences. <code>candidateCapacity</code> bounds these candidates before the exact
predicate: narrowing a region can still leave candidate loss when the halo includes neighboring rows.
The <code>candidatesTruncated</code> flag reports capacity overflow or rows missing from the
index.</p>
<p><strong>Summary words.</strong> <code>output.summary</code> holds <code>8 + binCount</code> <code>uint32</code> words (<code>GPU_REGION_STATISTICS_SUMMARY_LAYOUT</code>):
0 <code>selectedCount</code>, 1 <code>valueCount</code>, 2 <code>sum</code> (f32 bits), 3 <code>mean</code> (f32 bits), 4 <code>minimum</code> (f32 bits), 5 <code>maximum</code>
(f32 bits), 6 <code>histogramOutsideCount</code>, 7 <code>flags</code>, then the bins. <code>flags</code> bits (<code>GPU_REGION_STATISTICS_FLAGS</code>):
1 <code>selectionTruncated</code> (<code>output.selectedRows.ids</code> too small), 2 <code>regionTruncated</code> (lasso vertex count above
capacity, or pick-region overflow), 4 <code>candidatesTruncated</code> (grid candidate stage incomplete); other bits are 0.
<code>decodeGPURegionStatistics</code> and <code>GPURegionStatisticsReadback</code> decode the words. The same flags are also available
as named one-row status scalars beside the header, which keeps its words: optional <code>output.status.overflow</code> is 1
when bit 1 or 2 is set and <code>output.status.candidateOverflow</code> is 1 when bit 4 is set (it is not folded into
<code>overflow</code>). Optional <code>output.selectedRows.status.candidateOverflow</code> reports bits 2 or 4 separately
from <code>output.selectedRows.status.overflow</code>; <code>selectedRows.status.requiredCount</code> counts selected rows
reaching final compaction and is a lower bound when the region input or grid candidates were truncated.</p>
<p>An optional <code>output.drawInstanceCount</code> (one-row <code>uint32</code> view, for example the instance-count word
of an indirect draw record) receives the same capacity-clamped selected count as
<code>output.selectedRows.status.count</code> on every encoding, so selected rows can be drawn instanced through
<code>output.selectedRows.ids</code> without a readback. It requires <code>output.selectedRows</code>; statistics-only
graphs read the count from <code>output.summary</code>.</p>
<h4 id="how-it-computes-20">How it computes</h4>
<p>{/* lens:GPURegionStatistics <em>/}
{/</em> lens:GPUPickRegionMask <em>/}
{/</em> lens:GPURegionMask */}</p>
<p><code>GPURegionStatistics</code>:</p>
<p><a href="/luma-contributors/fn/region-statistics">View Region statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/region-statistics">View Region statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/region-statistics">View Region statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/region-statistics">View Region statistics (graph)</a></p>
<p><code>GPUPickRegionMask</code>:</p>
<p><a href="/luma-contributors/fn/pick-region-mask">View Pick region mask (datum)</a></p>
<p><a href="/luma-contributors/fn/pick-region-mask">View Pick region mask (formula)</a></p>
<p><a href="/luma-contributors/fn/pick-region-mask">View Pick region mask (kernel)</a></p>
<p><a href="/luma-contributors/fn/pick-region-mask">View Pick region mask (graph)</a></p>
<p><code>GPURegionMask</code>:</p>
<p><a href="/luma-contributors/fn/region-mask">View Region mask (datum)</a></p>
<p><a href="/luma-contributors/fn/region-mask">View Region mask (formula)</a></p>
<p><a href="/luma-contributors/fn/region-mask">View Region mask (kernel)</a></p>
<p><a href="/luma-contributors/fn/region-mask">View Region mask (graph)</a></p>
<h3 id="gpuzonalstatistics"><code>GPUZonalStatistics</code></h3>
<p>Reduce tract values to one count, sum, mean and deviation per community area, using per-row zone membership.</p>
<p><a href="/luma-contributors/fn/zonal-statistics">View Zonal statistics (result)</a></p>
<p>Choropleth aggregation. Each point is joined to the polygon feature that contains it (an internal
<code>GPUPointInPolygonJoin</code>), or the caller supplies per-point feature rows. The points are then
reduced per feature to count, valid-value count, sum, weighted sum and weight sum, mean, minimum,
maximum, density (count divided by a caller area or a GPU shoelace area), and a feature-value
<code>[min, max]</code> extent for color scales.</p>
<p>These are exclusive assignment summaries: one point contributes to at most one polygon row.
For PIP, request <code>polygonAssignmentCounts</code> for this count and <code>polygonMembershipCounts</code> for every
matching polygon.
For one point strictly inside each of two overlapping polygons, assignment counts are <code>[1,0]</code>
(lowest polygon row wins), whereas membership counts are <code>[1,1]</code>. For every <strong>strict</strong> match, put
polygons on the left of <code>GPUSpatialPredicateJoin</code> with <code>predicate: 'contains'</code>, request weights,
and difference adjacent CSR offsets. A weights-only join also requires top-level
<code>output.status.overflow</code>; request <code>uncertainCount</code> and publish candidate loss before using offsets.
The caller-owned views below follow the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#readback-destinations-used-below">readback storage example</a>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpatialPredicateJoin, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialPredicateJoinProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialPredicateJoinProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'left'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> points</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialPredicateJoinProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'right'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// All destinations, including the status scalars, are caller-owned and readback-capable.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpatialPredicateJoinProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uncertainCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialPredicateJoin</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  left: polygons, right: points, predicate: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'contains'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, how: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'inner'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, candidateCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {overflow, candidateOverflow, uncertainCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Read exactly <code>polygonCount + 1</code> CSR offsets, starting at zero and nondecreasing, and exactly one
word each from the top-level <code>output.status</code> for <code>overflow</code>, <code>candidateOverflow</code> and <code>uncertainCount</code>. All three words must explicitly
equal zero before differencing; missing words are not success. The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins">join guide decoder</a>
checks these conditions.</p>
<p>Boundary points follow <code>boundaryRule</code> (passed to the join). The default <code>'half-open'</code> counts a point
on an edge or vertex shared by coverage features exactly once, whatever the feature row order; points
on the outer right or top edge of the coverage are counted by no feature. <code>'closed'</code> counts every
boundary point (smallest containing row wins) and <code>'open'</code> only strict interiors.</p>
<p>Polygon features use the four-level <code>GPUPolygonGeometryPort</code> layout (<code>positions</code>, <code>featureOffsets</code>,
<code>polygonOffsets</code>, <code>ringOffsets</code>; one output row per feature, multipart features included) with the
join options; their <code>sourceIds</code> are not read. Point positions are the top-level <code>positions</code>.</p>
<p>The output views you pass select the statistics at compile time. Empty features give a sum of 0 and
NaN for the mean, minimum and maximum. <code>sumOrder: 'sorted'</code> stably sorts points by feature and
reduces each segment in a fixed tree order, so sums are bitwise reproducible at a bounded cost. It is
the default when every point-rate input (positions, values, weights, <code>pointFeatureRows</code>) is packed.
Chunked inputs fall back to <code>sumOrder: 'atomic'</code>, whose float atomics can vary in the last bits
between runs and serialize when many points share a feature.</p>
<p>The fixed-station exposure example uses <code>feature-rows</code> and reduces each zone twice to retain both
the population with a usable prediction and the total population. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#fixed-stations-to-population-exposure">Fixed stations to population exposure</a></p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUZonalStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUZonalStatisticsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> features</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Extract</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUZonalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'features'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">kind</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUZonalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incomes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUZonalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> households</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUZonalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weights'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One exclusive assignment count per polygon, matching PIP's polygonAssignmentCounts.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonAssignmentCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> densities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> extent</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// two rows: [minimum mean, maximum mean]</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Caller-owned STORAGE | COPY_SRC | COPY_DST buffers, as in the linked readback factory.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uncertainCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUZonalStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  features, positions, values: incomes, weights: households,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    pointCount: polygonAssignmentCounts, mean, densities, extent, extentStatistic: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {overflow, candidateOverflow, uncertainCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p><code>output.status.uncertainCount</code> (one <code>uint32</code> row) reports the join's uncertain candidate pairs. A nonzero
value means some points could not be classified and the per-feature statistics may be low.
In <code>features: {kind: 'feature-rows', pointFeatureRows, featureCount, status}</code>, callers can supply
<code>overflow</code>, <code>candidateOverflow</code>, <code>uncertainCount</code>, <code>antimeridianUncertainCount</code> and
<code>poleUncertainCount</code>. Every supplied scalar requires a matching <code>output.status</code> destination in a
separate physical buffer. Diagnostics copy on every encoding; absent inputs clear their matching
destinations. Uncertainty counters preserve their numeric counts rather than becoming booleans.
Retain these diagnostics alongside the summaries when passing means to inference; polygon weights
being complete does not certify point membership. The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#zonal-values-and-inference">join guide</a>
shows the public common-mask helper.</p>
<p>Optional <code>output.status.candidateOverflow</code> is 1 when the join's candidate capacity or BVH leaf capacity was too
small, and optional <code>output.candidateTruncated</code> (polygon features only; one packed <code>uint32</code> per point) flags the
points whose membership may be incomplete: the points whose candidates were dropped, or every point after a BVH
leaf overflow. Both are the <code>GPUPointInPolygonJoin</code> outputs passed through. For caller-supplied
feature rows, <code>candidateOverflow</code> copies <code>features.status.candidateOverflow</code>, or clears to zero
when absent. <code>candidateTruncated</code> stays in the point-row domain; it is not a polygon inference mask.</p>
<ul>
<li>Variance. <code>output.variance</code> and <code>output.standardDeviation</code> are the unbiased estimates in two
passes around a refined mean, so there is no <code>E[v^2] - E[v]^2</code> cancellation. Both use divisor <code>n - 1</code> without weights (<code>numpy.var(v, ddof=1)</code>). With reliability weights,
the variance uses
the corrected numerator <code>sum w d^2 - (sum w d)^2 / V1</code>, divided by <code>V1 - V2 / V1</code>,
with deviations <code>d</code> around the refined mean, <code>V1 = sum w</code>, <code>V2 = sum w^2</code>. For
nonnegative reliability weights this is equivalent to
<code>numpy.cov(v, aweights=w, ddof=1)</code>. A feature with fewer than two valid rows, or a non-positive
denominator, gives NaN, never 0. Variances need packed point views (not chunked vectors) and follow
<code>sumOrder</code> for the initial sums; mean-refinement and deviation reductions use stable fixed trees
in both sum orders. For nonnegative weights at risk of cancellation or an out-of-range squared
weight sum, a scaled pair-product reduction computes the denominator as
<code>2 * sum(i &#x3C; j) w_i * w_j / V1</code>. Signed weights use <code>V1 - V2 / V1</code>.
Checked against numpy in <code>zonal_variance.py</code>.</li>
<li>Float32 product overflow. In <strong>both</strong> <code>'sorted'</code> and <code>'atomic'</code> sum orders, a finite value and
finite weight remain value-valid when their product overflows float32. The product is omitted
from <code>sum</code>, while the row remains in <code>pointCount</code>, <code>validCount</code>, <code>weightSum</code>, <code>minimum</code> and <code>maximum</code>.
For values <code>[2^127, 2]</code>, weights <code>[4, 1]</code>, and both rows assigned to one polygon: <code>pointCount = 2</code>,
<code>validCount = 2</code>, <code>sum = 2</code>, <code>weightSum = 5</code>, <code>mean ≈ 0.4</code>, <code>minimum = 2</code>, <code>maximum = 2^127</code>.
Overflowing deviation terms are also omitted: the reported variance is about <code>0.8192</code> and
standard deviation about <code>0.9051</code>, despite the enormous true spread. Finite summaries do not
certify that every arithmetic term survived. Signed weights remain accepted: values <code>[0,0,0,5]</code>
with weights <code>[2,2,2,-1]</code> give mean <code>-1</code>, corrected variance <code>-12.5</code> and NaN standard deviation.
Negative corrected variance is retained; it is not clamped to zero.</li>
<li>Weighted density. <code>output.weightedDensities</code> is <code>weightSum / area</code> (needs <code>weights</code>); the area rules
of <code>densities</code> apply (finite and positive, else NaN).</li>
<li>Coordinates. <code>spatialContext</code> accepts planar (default) or <code>longitude-latitude</code> with metric <code>'none'</code>.
Membership runs <code>GPUPointInPolygonJoin</code> with a containment-only context derived from <code>spatialContext</code>
(metric <code>'none'</code>), so in degrees it is topological with straight edges (not geodesics) and polygons
require linear edges. Prepare polygons that cross ±180 or enclose a pole with
<code>GPULonLatPolygonPreparation</code>; optional one-row <code>uint32</code>
<code>output.status.antimeridianUncertainCount</code> / <code>output.status.poleUncertainCount</code> report unprepared
rings and are cleared every encoding on the geographic polygon route. Planar polygon contexts
do not run those ring checks. The feature-row route copies supplied geographic counters and
clears matching destinations when absent, as above. The shoelace area of degrees is
wrong, so a longitude-latitude context rejects GPU areas (<code>densities</code>, <code>weightedDensities</code>,
<code>featureAreas</code> without <code>areas</code>) at construction: pass spherical <code>areas</code> in square meters, for example
from <code>GPUGeometryMeasures</code>. GPU-computed planar areas and densities measure area and reject
<code>local-azimuthal-equidistant</code> frames; supplied <code>areas</code> and means-only configurations do not trigger
this area-frame restriction. Counts, sums, means, extrema and variances need no area.</li>
<li>Not provided: median and quantiles (they need a per-feature sort of the values), weighted minima and
maxima, fractional polygon coverage (a point belongs to a feature or it does not).</li>
</ul>
<h4 id="how-it-computes-21">How it computes</h4>
<p>{/* lens:GPUZonalStatistics */}</p>
<p><a href="/luma-contributors/fn/zonal-statistics">View Zonal statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/zonal-statistics">View Zonal statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/zonal-statistics">View Zonal statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/zonal-statistics">View Zonal statistics (graph)</a></p>
<h3 id="gpufocalstatistics"><code>GPUFocalStatistics</code></h3>
<p>Summarise each raster cell's moving window, writing the window mean, deviation and valid-cell count per cell.</p>
<p><a href="/luma-contributors/fn/focal-statistics">View Focal statistics (result)</a></p>
<p>Moving-window statistics over a float32 raster, like ArcGIS <code>FocalStatistics</code> and GRASS
<code>r.neighbors</code>: mean, sum, min, max, range, population standard deviation, and the count of valid
cells. The radius, window shape, minimum count, and center nodata policy are per-frame.
A cell is nodata when it is not finite (NaN or an infinity), equals the optional <code>noDataValue</code>, or
has a zero <code>validity</code> word; nodata cells are left out of every window. (Before 2026-11-10 an
infinity was kept as a value, which gave an infinite mean and a NaN standard deviation.)
The operator is raster-only: it reads a lattice of values and never positions, so it takes no
<code>spatialContext</code>, its <code>grid</code> (<code>GPURasterMetadata</code>) only sizes the raster, and its radius is in
cells, not ground units. Cell size and shape (for example
lon/lat cells that shrink with latitude) are the caller's concern.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUFocalStatistics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUFocalStatisticsProps, getGPUFocalStatisticsParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> focalParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> raster</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> standardDeviation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'standardDeviation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> min</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'min'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> max</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'max'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUFocalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUFocalStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: raster, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// row-major float32, NaN = nodata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32, 0 = nodata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    noDataValue: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional sentinel</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GPURasterMetadata: width * height cells, any affine</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// compile-time cap, at most 64</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: focalParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 4 float32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {mean, standardDeviation, min, max, counts} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// any non-empty subset</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">focalParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUFocalStatisticsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, shape: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'circle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<ul>
<li>With <code>r = min(radius, maximumRadius)</code>, square windows cover <code>|dx|, |dy| &#x3C;= floor(r)</code>. Circles
use the same bounds and keep offsets with <code>dx^2 + dy^2 &#x3C;= r^2</code>. Negative and NaN radii give an
empty window.</li>
<li>Window cells outside the raster and nodata cells are skipped, so edge windows are clipped.
A cell is nodata (NaN) with fewer than <code>max(minimumCount, 1)</code> valid cells, or when its own value
is nodata and <code>propagateCenterNoData</code> is set. <code>count</code> is written for every cell.</li>
<li>Direct gather visits valid cells in fixed row-major order without atomics. If adding the next
value to the running float32 sum would exceed the finite float32 range, the moments kernel
continues counting valid cells and replays the window if its statistics are defined. Replay
accumulates the float32 values as signed integers in ten 32-bit words per invocation. It rounds
the exact sum and the exact sum divided by the valid count independently to nearest-even
float32. Replay writes the result bits directly, preserving subnormal results and allowing a
signed infinite sum with a finite mean.</li>
<li>Population standard deviation uses a centered pass around the rounded mean and computes the
deviations in scaled units on the sum replay path. For windows that stay on the ordinary
sum path, recovery from overflow in a deviation or squared-deviation total still depends on
backend float32 behavior. Rounding the mean to one endpoint can still bias the ordinary
two-value standard deviation. Subnormal inputs and ordinary subnormal outputs remain subject
to backend flush-to-zero behavior.</li>
<li>Each gather visits at most <code>(2r + 1)^2</code> candidate cells, up to 16,641 for a radius-64 square.
Sum replay adds a gather, and standard deviation uses further gathers as needed. Moments and
extremes are separate kernels, each scheduled only when one of its outputs is requested. The
separable and summed-area variants remain open.</li>
</ul>
<h4 id="how-it-computes-22">How it computes</h4>
<p>{/* lens:GPUFocalStatistics */}</p>
<p><a href="/luma-contributors/fn/focal-statistics">View Focal statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/focal-statistics">View Focal statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/focal-statistics">View Focal statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/focal-statistics">View Focal statistics (graph)</a></p>
<p>{/* parameters: GPUFocalStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpufocalstatistics-parameters"><code>GPUFocalStatistics</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFocalStatistics</code>.</p>
<ul>
<li>Packer: <code>getGPUFocalStatisticsParameterValues(settings)</code>, writes <code>GPU_FOCAL_STATISTICS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFocalStatisticsParameterValues</code>:</p>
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
<td><code>radius</code></td>
<td><code>number</code></td>
<td>Window radius in cells. A square window covers <code>|dx|, |dy| &#x3C;= floor(radius)</code>; a circle covers offsets with <code>dx^2 + dy^2 &#x3C;= radius^2</code> inside that square. Clamped to the contributor's compile-time <code>maximumRadius</code>.</td>
</tr>
<tr>
<td><code>shape</code> (optional)</td>
<td><code>GPUFocalStatisticsShape</code></td>
<td>Window shape. Defaults to <code>'square'</code>.</td>
</tr>
<tr>
<td><code>minimumCount</code> (optional)</td>
<td><code>number</code></td>
<td>Cells whose window has fewer valid cells are nodata. Defaults to 1.</td>
</tr>
<tr>
<td><code>propagateCenterNoData</code> (optional)</td>
<td><code>boolean</code></td>
<td>When true, a nodata center cell yields nodata statistics. Defaults to false.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpusimilarlocations"><code>GPUSimilarLocations</code></h3>
<p>Rank rows by weighted distance in standardized attribute space to a reference, returning ranks, distances and the best row ids.</p>
<p><a href="/luma-contributors/fn/similar-locations">View Similar locations (result)</a></p>
<p>Maximum: <code>columnCount</code> is at most <code>GPU_SIMILAR_LOCATIONS_MAXIMUM_COLUMN_COUNT</code> (one 256-lane reduction per column within a uint32 dispatch) and the value table at most <code>getGPUSimilarLocationsMaximumValueCount(device)</code> (<code>2^25</code> on a default device) float32 values.</p>
<p>Ranks rows by weighted Euclidean distance, in standardized attribute space, to a reference row or the mean
of several selected rows (the ArcGIS Similarity Search task; checked against NumPy, SciPy and scikit-learn distances). Props: <code>values</code> (row-major <code>rowCount * columnCount</code>), <code>columnCount</code>,
<code>referenceMask</code> (a <code>uint32</code> mask of the reference rows), optional <code>mask</code>, per-frame <code>parameters</code>
(<code>getGPUSimilarLocationsParameterValues</code>: result count, most or least similar, reference exclusion and
attribute weights), <code>standardization</code> (<code>'z-score'</code>, or <code>'rank'</code> for percentiles; compile-time) and
<code>resultCapacity</code> (compile-time size of <code>output.topIds</code>).</p>
<ul>
<li>Outputs: <code>ranks</code> (0 is the most similar; unranked rows hold <code>GPU_SIMILAR_LOCATIONS_NO_RANK</code>),
<code>distances</code> (NaN when unranked), <code>topIds</code> (the best rows in rank order) and <code>status.count</code>.
The entire supplied <code>topIds</code> view is rewritten: unused words, including capacity beyond
<code>resultCapacity</code>, hold <code>GPU_SIMILAR_LOCATIONS_NO_RANK</code>.</li>
<li>Rows with a non-finite attribute or a zero mask are never ranked. A stable <code>GPUSort</code> on the distance bits
keeps ties on the lowest ID.</li>
<li><code>'z-score'</code> uses population standard-deviation units (divisor <code>n</code>). Apply the same normalization to reference rows,
candidates and displayed attribute readouts; percentile units belong only to <code>'rank'</code>.</li>
<li><code>'rank'</code> standardization uses average-tie percentile ranks <code>(rank - 1) / (validCount - 1)</code>.
It scans pairs below 4096 rows and sorts each column from 4096 rows. Z-scores use population
deviation over all valid rows, including references; a constant column contributes zero.
Variance is accumulated relative to a valid row. For z-score distances, the common column
mean cancels: reference accumulation and candidate subtraction occur in a common binary
frame before scaling by the column deviation, retaining opposite large finite endpoints. The centroid retains a high word and a rounding residual,
including when multiple references have a mean between representable coordinates.</li>
<li>Distances are weighted Euclidean distances to the mean standardized reference vector. Cosine
similarity is not an available metric. With no valid reference every distance is NaN, every
rank/top ID is <code>GPU_SIMILAR_LOCATIONS_NO_RANK</code> and <code>status.count</code> is zero.</li>
<li>Attribute weights must remain finite after float32 packing. <code>resultCount</code> must be a nonnegative
integer exactly representable in float32 (all integers through <code>2^24</code> are exact). For z-score
standardization, relative coordinate sums, central squared deviations and weighted distance sums must
remain representable in float32; shift/rescale columns when these intermediate quantities would overflow.</li>
</ul>
<h4 id="how-it-computes-23">How it computes</h4>
<p>{/* lens:GPUSimilarLocations */}</p>
<p><a href="/luma-contributors/fn/similar-locations">View Similar locations (datum)</a></p>
<p><a href="/luma-contributors/fn/similar-locations">View Similar locations (formula)</a></p>
<p><a href="/luma-contributors/fn/similar-locations">View Similar locations (kernel)</a></p>
<p><a href="/luma-contributors/fn/similar-locations">View Similar locations (graph)</a></p>
<p>{/* parameters: GPUSimilarLocations generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpusimilarlocations-parameters"><code>GPUSimilarLocations</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSimilarLocations</code>.</p>
<ul>
<li>Packer: <code>getGPUSimilarLocationsParameterValues(settings, columnCount)</code>, writes <code>getGPUSimilarLocationsParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>columnCount</code> (<code>number</code>): Number of attributes of the contributor.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSimilarLocationsParameterValues</code>:</p>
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
<td><code>resultCount</code></td>
<td><code>number</code></td>
<td>Number of top-ranked rows reported in <code>output.topIds</code>, clamped to the compile-time capacity.</td>
</tr>
<tr>
<td><code>direction</code> (optional)</td>
<td><code>'most' | 'least'</code></td>
<td><code>'most'</code> ranks the nearest rows first; <code>'least'</code> ranks the farthest first. Defaults to <code>'most'</code>.</td>
</tr>
<tr>
<td><code>excludeReference</code> (optional)</td>
<td><code>boolean</code></td>
<td>Excludes the reference (selected) rows from the ranking. Defaults to true.</td>
</tr>
<tr>
<td><code>weights</code> (optional)</td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>Non-negative weight per attribute. Defaults to 1 for every attribute.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpumultimodalanaloguesearch"><code>GPUMultimodalAnalogueSearch</code></h3>
<p>Rank geographic analogues for each query with weighted feature-block distances and per-block
contributions. Import <code>GPUMultimodalAnalogueSearch</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add it with
<code>graph.add(new GPUMultimodalAnalogueSearch(props))</code>.</p>
<p>Pack place features as row-major <code>float32</code> <code>values</code>. Each contiguous block in <code>blocks</code> declares its
<code>columnCount</code> and either <code>'cosine'</code> or <code>'euclidean'</code> as its <code>metric</code>. Each <code>queryIds</code> entry is a
source row index into the same table. The source row itself is always excluded from its matches.
A query can refer to a row excluded by either candidate mask. An out-of-range query ID yields an
empty result for that query.</p>
<p>Cosine distance uses L2-normalized embeddings. Two zero vectors have distance zero, and one zero
vector paired with a nonzero vector has distance one. Euclidean distance divides each column
difference by its population standard deviation (divisor <code>n</code>). Each block fits its deviations
over all complete rows with a nonzero block-presence flag when <code>blockMask</code> is supplied. Constant
columns contribute zero. A zero <code>blockMask</code> word in (place, block) order or any nonfinite cell
makes the whole block missing for that place. The optional <code>mask</code> (one word per candidate) and
<code>regionMask</code> (one word per query and candidate, query-major) retain nonzero entries without
changing those feature statistics.</p>
<p>The first <code>parameters</code> word holds <code>exclusionRadius</code>, followed by one weight per block. All
controls are zero or positive normal float32 values. A zero radius disables position testing.
A positive radius requires packed <code>positions</code> and excludes pairs with unusable positions or
distances at or below the radius. The default is planar native distance. For longitude and
latitude in degrees, declare <code>coordinateSpace: 'longitude-latitude'</code> and <code>metric: 'great-circle'</code>
in <code>spatialContext</code>. The radius uses the declared distance units (meters by default). A custom
sphere radius must be between the smallest positive normal float32 and <code>2^126</code>.</p>
<p>For an eligible pair, each shared positive-weight block contributes its distance times its weight,
divided by the sum of those shared weights. Pairs with no shared positive-weight block yield no
match. Lower weighted distances rank first. Equal computed distances sort by ascending source row.
All destinations are caller-owned.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>topIds</code></td>
<td>Source row IDs in (query, rank) order. Unfilled slots hold <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>distances</code></td>
<td>Combined distances in (query, rank) order. Unfilled slots hold NaN.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One for every filled slot and zero otherwise, in (query, rank) order.</td>
</tr>
<tr>
<td><code>counts</code></td>
<td>Number of filled slots per query, capped at <code>resultCapacity</code>.</td>
</tr>
<tr>
<td><code>contributions</code></td>
<td>Weighted terms in (query, rank, block) order. Missing, disabled and unfilled terms are NaN. Finite terms sum to the distance within float32 rounding.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One scalar <code>uint32</code> for the entire submission.</td>
</tr>
</tbody>
</table>
<p>Malformed parameter words or a positive radius without positions clear all results and set
<code>status.complete</code> to zero. Completeness also clears when an eligible positive-weight Euclidean
block has a largest absolute computed standardized difference greater than zero and below
<code>2^-63</code>. Squaring can underflow in float32, so treat the retained ranking and contributions as
best effort in this case. A frame with all weights zero intentionally returns empty results and
reports completeness.</p>
<p>The reference-tier route scores and sorts the full query-by-place product even at top-1. It
supports 1–8 blocks, 1–256 total columns, 1–65,536 places, 1–4,096 queries and up to 256 slots per
query, limited by the place count. Set <code>maximumPairCount</code> explicitly, with a ceiling of
1,048,576 pairs. The product of pair count and total column count is limited to 67,108,864.
The selected route needs up to eight storage bindings per shader stage. Aligned views and
scratch planes must fit the device binding limits.</p>
<p>View shapes, optional port presence, block descriptors, spatial context, result capacity and
scan budget are fixed at construction. The contents of input views can change on replay.
Writable views can share a graph handle with disjoint logical ranges and disjoint aligned ranges
where they are co-bound. Put <code>topIds</code> and <code>contributions</code> in separate buffers because the
explanation pass reads the former and writes the latter.</p>
<p>{/* lens:GPUMultimodalAnalogueSearch */}</p>
<h4 id="graph-and-cpu-forms-of-multimodal-analogue-search">Graph and CPU forms of multimodal analogue search</h4>
<p>Import <code>GPUMultimodalAnalogueSearchOperation</code>, <code>CPUMultimodalAnalogueSearchOperation</code> and
<code>computeMultimodalAnalogueSearchOnCPU</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Use either operation class with <code>graph.add(new Operation(props))</code>, where <code>Operation</code> is the
selected class. <code>MultimodalAnalogueSearchOperationProps</code> declares <code>rowCount</code>, <code>queryCount</code>,
block descriptors, spatial context, result capacity and the pair budget. Supply the logical
names of the inputs and outputs in place of bound views. The GPU operation resolves a single
packed chunk per port and uses the direct contributor and its limits above. The CPU operation
reads host arrays through the mixed executor. The named ports and dimensions are fixed at
construction. Their input contents can change on each run. Destroy the compiled graph before
calling the GPU operation's <code>destroy()</code>.</p>
<p>Both forms rank eligible pairs by increasing score, with ties broken by ascending source row.
They skip missing blocks and renormalize weights over the shared positive-weight blocks. The
query row itself is excluded. The optional candidate and query-region masks and the inclusive
planar or great-circle radius retain the layouts above. Read <code>output.counts</code> and
<code>output.status.complete</code> before consuming the query-major slots. Unfilled IDs are <code>0xffffffff</code>,
and unfilled distances and missing or disabled contributions are NaN.</p>
<p>For host-resident tables, call <code>computeMultimodalAnalogueSearchOnCPU(input, options)</code> with packed
typed arrays in the same layouts. Positions use two float32 elements per place. The result
includes a one-word <code>Uint32Array</code> at <code>status.complete</code>. Both CPU forms scan the full query-by-place
product under an explicit positive safe-integer <code>maximumPairCount</code> and sort candidates one query
at a time. Packed parameter, feature and contribution lengths must fit uint32. <code>resultCapacity</code>
is between one and the place count. CPU-only inputs can exceed eight blocks. For these inputs,
pack the float32 radius followed by one float32 weight per block directly.</p>
<p>The CPU computes feature statistics, scores, contributions and radius comparisons in float64.
Great-circle exclusion wraps the longitude delta before converting it to radians. Ranking uses
scores rounded to float32, and contributions round at publication. Magnitudes at or below
<code>2^-150</code> round to zero. GPU float32 intermediates can change order near score ties or eligibility
near radius thresholds. Malformed controls or a positive radius without positions clear
completeness for either backend. The GPU also clears completeness on detected Euclidean
squared-norm underflow. Valid controls with all weights zero yield a complete empty result.</p>
<p>{/* parameters: GPUMultimodalAnalogueSearch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumultimodalanaloguesearch-parameters"><code>GPUMultimodalAnalogueSearch</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMultimodalAnalogueSearch</code>.</p>
<ul>
<li>Packer: <code>getGPUMultimodalAnalogueSearchParameterValues(settings, blockCount)</code>, writes <code>getGPUMultimodalAnalogueSearchParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>blockCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMultimodalAnalogueSearchParameterValues</code>:</p>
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
<td><code>exclusionRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive exclusion radius in spatial context units. Zero disables the radius test.</td>
</tr>
<tr>
<td><code>weights</code> (optional)</td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>One non-negative weight per block. Defaults to 1. Zero disables that block.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocaloutlierfactor"><code>GPULocalOutlierFactor</code></h3>
<p>Score each point's local density against its neighbours' over a kNN table, returning k-distance, density, LOF and an outlier mask.</p>
<p><a href="/luma-contributors/fn/local-outlier-factor">View Local outlier factor (result)</a></p>
<p>Local Outlier Factor (Breunig 2000; geo <code>OutlierDetection</code>, scikit-learn <code>LocalOutlierFactor</code>, Sedona
<code>ST_LocalOutlierFactor</code>) over a kNN table. <code>neighbors</code> is a <code>GPUSpatialWeights</code> with <code>distances</code>, typically
<code>GPUNeighborSearch</code> in <code>'knn'</code> mode as a self join; the weight values are unused. Per row it writes
<code>kDistance</code> (the largest neighbor distance), <code>localReachabilityDensity = 1 / (mean max(kDistance_j, d_ij) + densityFloor)</code> and <code>lof = mean(lrd_j) / lrd_i</code>, which equals <code>-negative_outlier_factor_</code>, all in the <code>output</code> bag. Optional
outputs are an <code>outlier</code> mask (<code>lof > threshold</code>) and a one-row <code>outlierCount</code> (integer atomics, deterministic).
<code>parameters</code> (<code>getGPULocalOutlierFactorParameterValues({threshold, densityFloor = 1e-10})</code>) change per
frame without recompiling. There is no default <code>threshold</code>: LOF has no null distribution, so no cut is
calibrated (the former hidden 1.5 is gone). Omit it and the mask and count are all 0 while <code>lof</code> is
unaffected; otherwise pick a cut from the score distribution. LOF is exploratory, not inferential: no
p-value, nothing "significant". Choose <code>k</code> (the neighbor count of the table) of at least 10 and larger than
the smallest group that should count as a cluster rather than as outliers (Breunig 2000), and compare
scores only at the same <code>k</code>. The input must be a true kNN list; with ties at the k-th distance a list cut
at exactly <code>k</code> entries changes the k-distance neighborhood (as in scikit-learn). The class reads only
distances; <code>neighbors.spatialContext</code> describes their length unit, which also applies to <code>densityFloor</code>.
Optional <code>spatialContext</code> declares the floor's context and is checked against <code>neighbors.spatialContext</code>
using metric-results compatibility when both are supplied: effective distance units and metric
parameters must match. Omitted great-circle units mean meters and cannot be paired with an
explicit kilometer floor; convert the numeric floor and declare matching units. LOF itself is a unit-free ratio. The floor keeps coincident clusters finite at density <code>1 / densityFloor</code>, and
points whose neighbors are such duplicates score enormous values, as in scikit-learn, so use a <code>k</code> above
the duplicate count or a larger floor. A row with no neighbors gets kDistance 0, density 0 and lof 1 and is
never flagged, including when the threshold is below one. Neighbor IDs outside the row range are
excluded from k-distance, reachability density and LOF alike. A declared non-kNN provenance is
refused: provide a k-nearest-neighbor table; a radius list has density-dependent neighborhoods.
The packed density floor and its reciprocal must both be finite in float32; rescale distances
and the floor together if needed. The GPU scales large reachability distances and neighbor
densities during accumulation so their averages can remain finite even when the raw sums overflow.
When <code>neighbors.status</code> reports nonzero <code>overflow</code>, <code>candidateOverflow</code> or <code>iterationLimitReached</code>,
supplies a zero <code>converged</code> or <code>complete</code> flag, or reports <code>requiredCount</code> above the physical
neighbor-slot capacity, all three numerical outputs are NaN and the outlier mask and count are zero.
Clearing the loss evidence restores the ordinary scores on the next submission. Inspect the upstream status to distinguish incomplete support from a valid fit.
A disjoint density or score view may share the classification mask/count buffer; classification
uses private copies of density or score inputs that share the classification mask/count buffer,
avoiding conflicting read/write storage usages.
Against
a pinned scikit-learn run (24 points with <code>k = 5</code>, and a duplicate case) kDistance was within 2e-6 relative
and lof within 1e-4, with the mask and count exact.</p>
<h4 id="how-it-computes-24">How it computes</h4>
<p>{/* lens:GPULocalOutlierFactor */}</p>
<p><a href="/luma-contributors/fn/local-outlier-factor">View Local outlier factor (datum)</a></p>
<p><a href="/luma-contributors/fn/local-outlier-factor">View Local outlier factor (formula)</a></p>
<p><a href="/luma-contributors/fn/local-outlier-factor">View Local outlier factor (kernel)</a></p>
<p><a href="/luma-contributors/fn/local-outlier-factor">View Local outlier factor (graph)</a></p>
<p>See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">local variability and regression extensions</a> for the expanded
statistics, fixed, finite-grid or golden-section-selected multiscale fits, generalized local models, pooled panels and regimes.</p>
<p>{/* parameters: GPULocalOutlierFactor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulocaloutlierfactor-parameters"><code>GPULocalOutlierFactor</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalOutlierFactor</code>.</p>
<ul>
<li>Packer: <code>getGPULocalOutlierFactorParameterValues(settings?)</code>, writes <code>GPU_LOCAL_OUTLIER_FACTOR_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULocalOutlierFactorParameterValues</code>:</p>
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
<td><code>threshold</code> (optional)</td>
<td><code>number</code></td>
<td>Rows with <code>lof > threshold</code> are flagged in the <code>outlier</code> mask and counted. There is no default: LOF has no null distribution, so no cut is calibrated (Breunig et al. 2000 give none; values near 1 are as dense as their neighbors, well above 1 locally sparse, and the scale depends on <code>k</code> and the data). Choose it from the score distribution, for example a top fraction. When omitted the packed threshold is NaN, no row is flagged, the <code>outlier</code> mask is all 0 and <code>outlierCount</code> is 0; the <code>lof</code> scores are unaffected. The flag is exploratory, not a significance statement.</td>
</tr>
<tr>
<td><code>densityFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Added to each row's mean reachability distance before inverting it, so a cluster of coincident points (mean reachability 0) gets a large finite density <code>1 / densityFloor</code> instead of infinity. Must be positive and finite. Defaults to scikit-learn's <code>1e-10</code>. Raise it (for example to the coordinate resolution) to make duplicate-heavy data less extreme. Its unit is the length unit of <code>neighbors.spatialContext</code>; declare the context of this value through <code>GPULocalOutlierFactorProps.spatialContext</code> to check compatibility.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};