var e={slug:`api/gpu-spatial-analysis/scoring-rules`,title:`Proper scoring rules`,html:`<h1 id="proper-scoring-rules">Proper scoring rules</h1>
<p>Scores of probabilistic forecasts against observed values: the continuous ranked probability score
(CRPS), the energy score and the variogram score, for ensembles such as conditional Gaussian
simulations, and Gaussian CRPS, negative log, threshold Brier and central interval scores for
kriging predictions. Lower is better for all of them. Each is proper for the predictive
distribution, event probability or interval quantiles that it evaluates.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUEnsembleScores, GPUGaussianPredictiveScores} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>The classes are in the directory <code>src/gpu-spatial-analysis/scoring-rules/</code>. The re-export line
<code>export * from './scoring-rules/index';</code> in <code>src/gpu-spatial-analysis/index.ts</code> is what makes the
import above resolve. Gaussian CPU helpers and CPU/GPU operation forms are exported from the
same public entry point.</p>
<h2 id="definitions">Definitions</h2>
<p>Definitions are those of scoringRules 1.1.3 (Jordan, Krueger and Lerch, Journal of Statistical
Software 90(12), 2019). With members <code>x_1 ... x_m</code> and observation <code>y</code>:</p>
<table>
<thead>
<tr>
<th>Score</th>
<th>scoringRules function</th>
<th>Formula</th>
</tr>
</thead>
<tbody>
<tr>
<td>CRPS</td>
<td><code>crps_sample(method = "edf")</code></td>
<td><code>(1/m) sum_i abs(x_i - y) - 1/(2 m^2) sum_i sum_j abs(x_i - x_j)</code></td>
</tr>
<tr>
<td>Energy score</td>
<td><code>es_sample</code> (Gneiting et al. 2008)</td>
<td>the same with Euclidean norms of the <code>d</code>-vectors</td>
</tr>
<tr>
<td>Variogram score of order <code>p</code></td>
<td><code>vs_sample(p = ...)</code> (Scheuerer and Hamill 2015)</td>
<td><code>sum_(i,j) w_ij (abs(y_i - y_j)^p - (1/m) sum_k abs(x_ki - x_kj)^p)^2</code></td>
</tr>
<tr>
<td>Gaussian CRPS</td>
<td><code>crps_norm</code> (Gneiting et al. 2005)</td>
<td><code>sd (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))</code>, <code>z = (y - mean) / sd</code></td>
</tr>
<tr>
<td>Gaussian negative log score</td>
<td>negative normal log density</td>
<td><code>log(sd) + log(2 pi)/2 + (y - mean)^2/(2 sd^2)</code></td>
</tr>
<tr>
<td>Threshold Brier score</td>
<td>binary event probability score</td>
<td><code>(P(Y > threshold) - 1{y > threshold})^2</code></td>
</tr>
<tr>
<td>Central interval score</td>
<td>proper interval score at noncoverage <code>alpha</code></td>
<td><code>(upper - lower) + 2/alpha (lower - y) 1{y &#x3C; lower} + 2/alpha (y - upper) 1{y > upper}</code></td>
</tr>
</tbody>
</table>
<h3 id="fair-and-non-fair-ensemble-variants">Fair and non-fair ensemble variants</h3>
<p>scoringRules 1.1.3 defines only the non-fair forms above, the empirical-distribution scores whose
member-pair term is divided by <code>2 m^2</code>. They are the default (<code>estimator: 'empirical'</code>). They are biased
upward for a finite ensemble: even a calibrated ensemble of <code>m</code> draws scores worse, by
<code>E|X - X'| / (2m)</code>, than its distribution would.</p>
<p>With <code>estimator: 'fair'</code> the pair term of the CRPS and the energy score is divided by <code>2 m (m - 1)</code>
instead (Ferro 2014; Zamo and Naveau 2018). That removes the bias and lets scores of ensembles with
different member counts be compared. The fair variant is an extension of this package: scoringRules
1.1.3 does not define it, so no scoringRules value exists for it. It needs <code>memberCount >= 2</code>. The
variogram score has no fair variant here. The deprecated <code>fair</code> boolean remains the old spelling:
<code>true</code> means <code>'fair'</code>, <code>false</code> means <code>'empirical'</code>. Supplying both spellings with different meanings
throws at construction (or on entry to the CPU helper); write <code>estimator</code> alone. Unknown estimator
strings are rejected with the accepted values. These rules apply to both operation forms too.</p>
<h2 id="gpuensemblescores">GPUEnsembleScores</h2>
<p>Variogram pair count is at most 2,147,483,647 to prevent flattened-index overflow; all score inputs
and outputs remain device-binding bounded. The estimated GPU graph is limited to 32,768 command
nodes.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUEnsembleScores} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ensemble</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> observations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> variogramPairs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> variogramWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> crps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> energyScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> variogramScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUEnsembleScores</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ensemble,        </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, memberCount * dimension rows, member-major</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  observations,    </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, dimension rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  memberCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dimension: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4096</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  estimator: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'empirical'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  variogramOrder: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  variogramPairs,  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32x2'>: ordered site pairs [i, j]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  variogramWeights, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional GraphDataView&#x3C;'float32'>, one weight per pair</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {crps, energyScore, variogramScore}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(scores);</span></span></code></pre>
<ul>
<li><code>ensemble</code> is member-major, row <code>member * dimension + site</code>. That is the layout of
<code>GPUConditionalGaussianSimulation</code> <code>output.values</code>, so a simulation batch is scored in place.</li>
<li><code>output.crps</code> has one row per site. <code>output.energyScore</code> and <code>output.variogramScore</code> have one row
each and score the whole field. At least one output is required.</li>
<li><code>variogramPairs</code> lists ordered pairs; every listed pair contributes one term. Listing every
<code>[i, j]</code> with <code>i != j</code> reproduces <code>vs_sample</code> with its default unit weights, which sums the full
symmetric matrix. A list of neighbouring pairs restricts the score to them: the all-pairs form
costs <code>O(d^2 m)</code>, so for large fields use neighbour pairs, a documented choice that matches the
<code>w_vs</code> weights argument of <code>vs_sample</code>.</li>
<li>Variogram weights must be finite and nonnegative. Zero is a valid weight. A negative or nonfinite
weight (including a negative subnormal; signed zero is valid), a nonfinite pair endpoint or a pair index at or beyond <code>dimension</code> gives a NaN variogram
score. Other independently requested scores remain available. Weights are checked during the
existing pair evaluation, including when they reside on the GPU.</li>
<li>Nonfinite ensemble members give NaN CRPS/energy scores; NaN observations propagate to the score
that uses them. Only requested scores are evaluated.</li>
</ul>
<p>All value inputs use the same caller-chosen value unit <code>U</code>. <code>memberCount</code> and <code>dimension</code> are integer
counts; <code>dimension</code> defines the site row domain of observations and CRPS. <code>variogramPairs</code> contains
zero-based site indices into observations and each member's site rows, not caller IDs.
<code>variogramOrder</code>, weights and <code>estimator</code> are dimensionless; <code>variogramOrder</code> defaults to 0.5 and
must be finite and positive after float32 rounding on the GPU. <code>id</code> is an optional node-name prefix.
CRPS and energy have units <code>U</code>; variogram has units <code>U^(2 * variogramOrder)</code> for dimensionless
weights. Only the first <code>dimension</code> CRPS rows are written; any extra allocated tail is unspecified.
Scalar score outputs must have exactly one row. Numbers and the output map are captured at
construction while GPU resource identities are preserved.</p>
<h3 id="operation-forms-and-cpu-results">Operation forms and CPU results</h3>
<p><code>GPUEnsembleScoresOperation</code> and <code>CPUEnsembleScoresOperation</code> take the same settings, graph input
names and output selection, for example <code>output: {crps: 'siteScore'}</code>. The accepted output keys are
<code>crps</code>, <code>energyScore</code> and <code>variogramScore</code>; a typo such as <code>energyScroe</code> is rejected before declaring
ports. Both twins require variogram output and pair input together, reject weights without pairs,
and reject fair scoring with fewer than two members at construction. Empty selections also fail
at construction. Each operation captures declared names, settings and output selections once,
including values from inherited or non-enumerable getters. Later edits to the caller's
configuration leave the existing destinations and shapes intact. The contributor's public <code>props</code> retains
the caller's estimator choice. Copy a contributor's props with <code>{...scores.props, estimator: 'fair'}</code>
to choose the fair estimator. Resolved defaults are stored separately for execution.
GPU lowering checks every port's element format. <code>operation.getOutput('crps')</code> on the GPU wrapper
preserves a literal selection and destination name; an unselected port returns <code>undefined</code>.
Keys covered only by a string index signature remain possibly absent, even when their value type
is <code>string</code>. Declared required keys such as <code>crps</code> remain required.</p>
<p><code>computeEnsembleScoresOnCPU</code> takes typed arrays and returns only the selected keys. A literal
<code>scores</code> tuple makes those result keys required in TypeScript. A dynamic array retains optional
keys because the selected set is only known at runtime. A tuple element that is a union of score
names guarantees neither score; a union of tuples requires only keys present in every alternative. Without <code>scores</code>, CRPS and energy are
computed, plus variogram when pairs are supplied. Requesting variogram without pairs throws.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeEnsembleScoresOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeEnsembleScoresOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ensemble: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> **</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 53</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), observations: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {memberCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, dimension: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, estimator: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fair'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scores: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'crps'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(result.crps[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 1; energyScore is absent because it was not selected.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidWeight</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeEnsembleScoresOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ensemble: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), observations: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  variogramPairs: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), variogramWeights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {memberCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, dimension: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scores: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'energyScore'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'variogramScore'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(invalidWeight.variogramScore[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], invalidWeight.energyScore[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// NaN, 1</span></span></code></pre>
<p>The CPU helper uses binary64 arithmetic with one float32 rounding at output. It drops the GPU's
member/workgroup limits and evaluates the numeric variogram order in binary64; GPU order is rounded
to float32. For well-conditioned scores, relative tolerance <code>3e-5</code> is appropriate between backends;
multidimensional energy and empirical CRPS can still need an absolute error bound near cancellation.</p>
<h3 id="how-it-is-computed">How it is computed</h3>
<p>The CRPS runs one 64-lane workgroup per site. Lane <code>l</code> adds the terms of members <code>l</code>, <code>l + 64</code>, ...
in order, then a fixed binary tree adds the lanes, so the f32 sum does not depend on scheduling.
The fair CRPS integrates nonnegative sorted intervals: each member finds its rank and successor,
with ties ordered by member index. One-dimensional fair energy uses the same interval identity.
Multidimensional energy and variogram scores write one term per member or per pair and the published
<code>GPUReduction</code> sums them. There are no float atomics. The result is repeatable on one device; the
published reduction may use subgroup collectives where the device offers them, and their order is
the device's.</p>
<p>Cost: <code>O(m^2 d)</code> for the CRPS and energy score, <code>O(P m)</code> for the variogram score over <code>P</code> pairs.
<code>memberCount</code> is at most 65,535, <code>dimension</code> at most 67,108,863 (<code>floor((2^32 - 1) / 64)</code>), and
<code>memberCount * dimension</code> at most 4,294,967,294. The ensemble must fit one storage binding.
Tile larger fields by calling the class on subsets of sites
for the CRPS; the energy and variogram scores are scores of the whole field.</p>
<p>Accuracy: f32. The CRPS and variogram scores agree with a binary64 evaluation to about
<code>2e-5</code> relative on the test fixtures. Empirical CRPS is a difference of two means of similar size
when the ensemble is wide relative to the error, so its absolute error scales with the spread.
Fair CRPS and scalar fair energy use nonnegative intervals to avoid that cancellation: with two
members they equal the observation's distance from the interval between the members. Variogram
pair endpoints are decoded into bounded mantissas and integer exponents before subtraction.
This preserves subnormal gaps without unconditionally halving them, including on devices that flush
subnormal arithmetic. Order 1 uses a common power-of-two frame to retain small exact differences
between large gaps; order 0.5 rationalizes close square roots. Other orders use a frame based on the
largest pair magnitude. Bounded member discrepancies are summed before dividing once by member count.
Only the final weighted squared discrepancy is restored to value units, on both CPU and GPU. A
perfect finite forecast therefore stays zero even when the individual powers would overflow. Identical finite fields
therefore retain zero even when their endpoint difference exceeds float32 range.</p>
<p>{/* lens:GPUEnsembleScores */}</p>
<h2 id="gpugaussianpredictivescores">GPUGaussianPredictiveScores</h2>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGaussianPredictiveScores} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prediction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> variance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> observations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> crps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> logScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> brierScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> intervalScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> gaussianScores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGaussianPredictiveScores</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  means: prediction,      </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// kriging prediction</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  variances: variance,    </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// kriging variance, squared value units</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  observations,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  brierThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,      </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// defines the strict event y > 1; required with brierScore</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  intervalAlpha: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,     </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// central 90% interval; optional, default 0.05</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {crps, logScore, brierScore, intervalScore}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>The closed-form CRPS of <code>N(mean, variance)</code> per site, for <code>GPUKriging</code>, <code>GPULocalKriging</code> and
<code>GPUConditionalGaussianSimulation</code> <code>output.moments</code> (split into means and variances). Use the
leave-one-out prediction and variance of <code>GPUKriging</code> with the sample values to score kriging by
cross-validation. A zero variance is a point forecast and scores the absolute error; a negative or
NaN variance scores NaN.</p>
<p><code>crps</code> remains required. An omitted output map or null/missing <code>output.crps</code> is rejected at
construction with the contributor ID and <code>output.crps</code> in the diagnostic.
The three additional outputs are optional, each with one row per mean:</p>
<ul>
<li><code>logScore</code> is the <strong>negative</strong> log density, so lower is better and values can be negative.
A zero-variance forecast has a point mass and no continuous Gaussian density: this output is
NaN; use CRPS, Brier or interval scores for point forecasts.</li>
<li><code>brierScore</code> scores <code>P(Y > brierThreshold) = Phi((mean - brierThreshold)/sd)</code>. An observation
exactly at the threshold is a non-event. At zero variance the forecast probability is 1
precisely when <code>mean > brierThreshold</code>, otherwise 0. The small normal tail is evaluated directly
with complementary erf; when the event occurs, its survival residual is used directly rather
than subtracting a probability rounded to one. Scores at six and eight standard deviations
retain their representable values (about 9.73e-19 and 3.87e-31).
Beyond ten standard deviations the squared small tail is below float32 range. That branch
saturates before division, keeping Brier scores finite for extreme standardized thresholds.</li>
<li><code>intervalScore</code> scores the central Gaussian interval with half-width
<code>-Phi^-1(intervalAlpha/2) * sd</code>. At zero variance its width is zero and the score is
<code>2 * abs(y - mean) / intervalAlpha</code>. The centered calculation avoids cancellation in
<code>mean +/- halfWidth</code> for predictions with a large offset.</li>
</ul>
<p>Additional scores require finite means, observations and nonnegative finite variances; invalid
rows produce NaN on those ports. Settings are captured at construction. <code>brierThreshold</code> must
be finite after float32 rounding. <code>intervalAlpha</code> is rounded to float32, defaults to 0.05, and
must lie in <code>[2^-125, 1)</code> after rounding; its half-tail must remain a normal float32 value.
This keeps both the tail parameter and penalty coefficient representable. Use a representable
level in that range when a requested level is refused.</p>
<p>Packed and chunked contributors support every score. Chunked ports must share ordered chunk
lengths, and all four scores fit the core limit of eight storage bindings, including chunk
parameters. Omitting the optional outputs retains the original CRPS calculation and graph shape.
Both routes accept at most 4,294,967,295 means in total. Each chunk must fit the device's
storage binding limit and at most 16,777,216 addressable 256-lane workgroups per dispatch.
The chunk plan and parameter upload must fit the 32,768-command-node budget.</p>
<p>The CPU helper <code>computeGaussianPredictiveScoresOnCPU(input, {scores, brierThreshold, intervalAlpha})</code> always returns CRPS; <code>scores</code> selects any of <code>logScore</code>, <code>brierScore</code> and
<code>intervalScore</code>. It evaluates in binary64 and rounds outputs once to float32. Gaussian score
options are exposed on the existing contributor; no new Gaussian operation class is exported.</p>
<p>For a common transformation <code>y' = c*y + d</code>, <code>mean' = c*mean + d</code>, <code>variance' = c^2*variance</code>,
with <code>c > 0</code> and the threshold transformed likewise, CRPS and interval score multiply by <code>c</code>,
log score increases by <code>log(c)</code>, and Brier score stays unchanged.</p>
<p><code>2 Phi(z) - 1 = erf(z / sqrt(2))</code> has no WGSL built-in. The kernel sums the all-positive series
<code>erf(x) = 2/sqrt(pi) exp(-x^2) sum_n 2^n x^(2n+1) / (2n + 1)!!</code> for <code>x &#x3C;= 4</code> (no cancellation in
f32) and takes 1 beyond, which truncates <code>erf</code> by less than <code>1.6e-8</code> (<code>|z|</code> above 5.7). The
agreement with <code>math.erf</code> on the fixture is within <code>2e-6</code>.
The leading term is evaluated as <code>|error| * erf(...)</code> and only the bounded correction is scaled
by the deviation. For <code>|error| > 4 sqrt(2) * deviation</code>, the kernel uses
<code>|error| - deviation / sqrt(pi)</code> before dividing, so an overflowing standardized error does not
turn a finite representable score into infinity.</p>
<p>A Gaussian ensemble scored with <code>GPUEnsembleScores</code> converges to this score as <code>m</code> grows: the test
suite checks a 200-member quantile ensemble of <code>N(0, 1)</code> against <code>crps_norm(1; 0, 1)</code> within
<code>2e-3</code>.</p>
<p>{/* lens:GPUGaussianPredictiveScores */}</p>
<h2 id="verification">Verification</h2>
<ul>
<li>
<p><code>gaussian-proper-scores.oracle.py</code> beside the Gaussian score specs uses SciPy normal
<code>logpdf</code>, survival probabilities and quantiles to generate independent literals for all four
ports. Its 12-row fixture includes threshold ties, point forecasts, invalid moments, and a
translated/rescaled copy. Node specs check the CPU and numerical helpers;
headless specs check packed/chunked contributors against those same literals. Small-tail
Brier cases at both signs of six/eight deviations use relative tolerances that reject zero.
Their GPU relative tolerance is <code>2e-5</code>: near eight deviations, one float32 ULP in the
exponential's argument contributes about <code>7.63e-6</code> after squaring the tail. The budget allows
two exponent ULPs plus argument and polynomial rounding. The binary64 CPU evaluation retains
its tighter <code>2e-6</code> relative check.
GPU tolerances allow float32 transcendental and interval-penalty rounding.</p>
</li>
<li>
<p>Oracle <code>test/oracles/scoring-rules.py</code> writes <code>fixtures/scoring-rules.json</code>: binary64
evaluations of the definitions above, with the CRPS cross-checked against the exact integral of
<code>(F_m - 1{y &#x3C;= x})^2</code> and the Gaussian CRPS against numerical integration.</p>
</li>
<li>
<p>Oracle <code>test/oracles/scoring-rules-fair.py</code> (NumPy and SciPy) writes
<code>fixtures/scoring-rules-fair.json</code> for the fair variants, which scoringRules does not define: the
fair CRPS by order statistics, the fair energy score as a mean over distinct pairs
(<code>scipy.spatial.distance.pdist</code>), and the closed-form CRPS and energy score of the standard normal
distribution, which the mean of the fair scores over many small ensembles must equal (and the
non-fair mean must exceed). Spec <code>gpu-ensemble-scores-fair.spec.ts</code>.</p>
</li>
<li>
<p><strong>The external scoringRules fixture is pending.</strong> scoringRules is an R package and R was not
installed where the fixture was made. A sibling script that calls <code>crps_sample</code>, <code>es_sample</code>,
<code>vs_sample</code> and <code>crps_norm</code> on the same inputs should replace the self-computed values.</p>
</li>
<li>
<p>Specs in <code>test/gpu-spatial-analysis/scoring-rules/</code>: GPU values against the fixture, hand values
(members 0, 1, 2 with <code>y = 0</code> score <code>5/9</code>, fair <code>1/3</code>), bitwise repeatability, propriety of the
CRPS on simulated data, kernel limits and prop validation.</p>
</li>
</ul>`};export{e as default};