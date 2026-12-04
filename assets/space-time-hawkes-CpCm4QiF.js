var e={slug:`api/gpu-spatial-analysis/space-time-hawkes`,title:`Space-time Hawkes process (STM-08)`,html:`<h1 id="space-time-hawkes-process-stm-08">Space-time Hawkes process (STM-08)</h1>
<p><code>GPUSpaceTimeHawkes</code> fits a self-exciting point process to a catalogue of events with a position and a time: how much of the activity is background, how many events each event triggers, how fast and how far the triggering reaches. It is the fixed-kernel space-time Hawkes model fitted by expectation-maximization (Veen and Schoenberg 2008, the "branching process" EM), with the parent search bounded in time and distance. ETAS (earthquake magnitudes, Omori-Utsu decay, parametric MLE steps) is later work and is not in this item.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSpaceTimeHawkesParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpaceTimeHawkes,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpaceTimeHawkesOperation</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>The classes are in <code>src/gpu-spatial-analysis/space-time-hawkes/</code>.</p>
<h2 id="model">Model</h2>
<p>For an event at place <code>s</code> and time <code>t</code> the conditional intensity is</p>
<pre><code>lambda(s, t) = mu + sum over earlier events i of
               omega * beta * exp(-beta (t - t_i)) / (2 pi sigma^2) * exp(-|s - s_i|^2 / (2 sigma^2))
</code></pre>
<table>
<thead>
<tr>
<th>Parameter</th>
<th>Meaning</th>
<th>Unit</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>mu</code> (<code>background</code>)</td>
<td>Background rate, constant in space and time</td>
<td>events per unit area and time unit</td>
</tr>
<tr>
<td><code>omega</code> (<code>branchingRatio</code>)</td>
<td>Expected offspring per event; below one the process is stable</td>
<td>none</td>
</tr>
<tr>
<td><code>beta</code> (<code>decayRate</code>)</td>
<td>Rate of the exponential time kernel; mean lag <code>1 / beta</code></td>
<td>per time unit</td>
</tr>
<tr>
<td><code>sigma</code> (<code>spatialStandardDeviation</code>)</td>
<td>Standard deviation of the isotropic Gaussian offspring displacement</td>
<td>position units</td>
</tr>
</tbody>
</table>
<p>Each iteration is one E-step and one finite-window M-step. The E-step gives every event <code>j</code> the probability <code>p_jj = mu / lambda_j</code> that it is background and <code>p_ij</code> that earlier event <code>i</code> triggered it. Write <code>S = sum p_ij</code>, <code>L = sum p_ij lag_ij</code> and <code>M(beta) = sum_i -expm1(-beta (T-t_i))</code>. The M-step sets <code>mu = sum_j p_jj / (A T)</code> and <code>sigma^2 = sum p_ij d_ij^2 / (2 S)</code>. It maximizes <code>Q(beta) = S log(beta) - beta L - S log(M(beta))</code>, refitting <code>omega = S/M(beta)</code> at each candidate decay. This includes the finite-window compensator derivative omitted by the uncorrected <code>S/L</code> decay update. The branching-ratio floor is retained. The profile score <code>S E[u] - L/T</code> decreases strictly in <code>beta</code>, so its root, bracketed by <code>beta*T</code> in <code>[1e-6, S T/L]</code>, is the unique maximizer. Newton steps start at the entering decay and fall back to bisection outside the bracket. The GPU makes eight refinements with tiled window integrals; the CPU twin makes up to 64. Both publish the last evaluated iterate. Both then evaluate the actual catalogue likelihood at the updated fit, and restore the entering fit when it is lower by more than <code>2^-16</code> times the summed magnitudes of the log intensities, the compensator and the entering likelihood (the float32 rounding allowance). That iteration then counts toward the budget without changing the fit. A fitted <code>beta*T = 1e-6</code> represents the zero-decay boundary, where <code>omega</code> can be large while <code>omega*beta</code> remains finite.</p>
<p>What is not modelled, and what that costs:</p>
<ul>
<li>The spatial window edge: offspring that would fall outside the window are not accounted for, as the compensator uses the whole plane. Keep <code>sigma</code> small against the window; in the recovery spec (<code>sigma</code> 0.02 on a unit square) this biases <code>omega</code> low by about 3 percent.</li>
<li>A background that varies in space or time (the research plan names a kernel-smoothed <code>mu(s)</code>); <code>mu</code> is one number.</li>
<li>Pairs beyond <code>maximumLag</code> or <code>maximumDistance</code> are dropped and the kernel is not renormalized: choose them at several <code>1 / beta</code> and several <code>sigma</code>.</li>
<li>Simultaneous events (equal times) do not trigger each other.</li>
<li>Standard errors and any inference on the parameters. EM gives point estimates.</li>
</ul>
<h2 id="gpuspacetimehawkes"><code>GPUSpaceTimeHawkes</code></h2>
<p>On GPU, squared initialSpatialStandardDeviation must be finite normal float32 and at least 2^-126.
The CPU reference retains its wider variance domain.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpaceTimeHawkes, getGPUSpaceTimeHawkesParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> times</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// allocated with length: 9</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> estimates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> logLikelihood</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fittedLogLikelihood</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> backgroundProbability</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> iterationLimitReached</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> iterationCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> approximation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hawkes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpaceTimeHawkes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions,        </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x2'></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  times,            </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, relative to the start of the window</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters,       </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// graph view of the application-owned parameter buffer</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumParents: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    estimates,      </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 4 rows: background, branchingRatio, decayRate, spatialStandardDeviation</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    logLikelihood,  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, 1 row at the parameters entering the last update</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fittedLogLikelihood, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, 1 row at the published estimates</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    backgroundProbability, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, one row per event, in input row order</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {converged, iterationLimitReached, iterationCount, candidateOverflow, invalidCount, approximation}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(hawkes);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Initialize before the first encoding; repeat this owner write to update the same graph.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUSpaceTimeHawkesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  windowArea: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  windowDuration: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">400</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumLag: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  initialBackground: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  initialBranchingRatio: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  initialDecayRate: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  initialSpatialStandardDeviation: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Per-frame (no recompile): the contents of <code>parameters</code> (window area and duration, <code>maximumLag</code>, <code>maximumDistance</code>, <code>tolerance</code>, the four starting values) and of <code>positions</code> and <code>times</code>. Compile-time (a new graph): the event count, <code>maximumIterations</code>, <code>maximumParents</code>, and which optional outputs exist. Extra props: <code>id</code>, <code>spatialContext</code> (planar/native only) and <code>temporalContext</code> (<code>float32-relative</code>, checked and exposed, nothing converted).</p>
<p>Inputs:</p>
<ul>
<li><code>times</code> are float32 in <code>[0, windowDuration]</code>, relative to the start of the observation period, in the unit of the time kernel. A row with a non-finite position or a time outside the window is excluded and counted in <code>status.invalidCount</code>.</li>
<li>Coordinates are float32. Subtract a nearby origin in float64 before upload when they are large (UTM metres); differences of large float32 values lose their low bits, and the origin cannot be removed on the GPU after rounding.</li>
<li>Starting values must be positive. If they or the window are not, the estimates are NaN, <code>iterationCount</code> is 0 and neither <code>converged</code> nor <code>iterationLimitReached</code> is set.</li>
</ul>
<p>Outputs and status:</p>
<ul>
<li><code>estimates</code> hold the iterate after the last executed iteration. <code>fittedLogLikelihood</code> is evaluated at those estimates and is the diagnostic to use when comparing fitted models. Legacy <code>logLikelihood</code> remains the likelihood at the parameters entering the last update; even a converged fit can have a different value within its tolerance. Both compensators use the whole-plane spatial mass.</li>
<li><code>backgroundProbability</code> is <code>p_jj</code> at the published estimates; NaN for excluded rows or an invalid fit, including a catalogue consisting only of events at the observation-window endpoint. <code>1 - p_jj</code> is the probability that the event was triggered.</li>
<li><code>converged</code> is one when the largest relative change of any estimate in an iteration is at most <code>tolerance</code>; <code>iterationLimitReached</code> is one when <code>maximumIterations</code> ran out first. In that case the latest estimates are still published. <code>iterationCount</code> is the number of executed iterations.</li>
<li><code>candidateOverflow</code> is the number of events whose candidate parents inside the lag bound exceeded <code>maximumParents</code>: only the most recent <code>maximumParents</code> were examined for them, so their intensity is understated. A nonzero value means the bound should be raised (or the lag bound lowered).</li>
<li><code>approximation</code> is always one: the spatial edge and the parent bounds are intentional approximations.</li>
</ul>
<p>The background compensator multiplies bounded mantissas and combines exponents before rescaling,
so a finite three-factor result survives intermediate overflow from changing area or time units.
The Kepler fit summary pairs estimates with <code>fittedLogLikelihood</code>; the optional entering-iterate
<code>logLikelihood</code> remains a separate contributor diagnostic.</p>
<p>GPU limits (named constants, checked with named messages): <code>maximumIterations</code> from 1 to <code>GPU_SPACE_TIME_HAWKES_MAXIMUM_ITERATIONS</code> (1000), default <code>GPU_SPACE_TIME_HAWKES_DEFAULT_MAXIMUM_ITERATIONS</code> (100); <code>maximumParents</code> per event from 1 to <code>GPU_SPACE_TIME_HAWKES_MAXIMUM_PARENTS</code> (4096), default <code>GPU_SPACE_TIME_HAWKES_DEFAULT_MAXIMUM_PARENTS</code> (256). Total events range from 2 to 2^24, the exact float32 integer range of the counts, and at most 8,388,608 for the 16-byte event table in a default 128 MiB binding. <code>estimatedCommandNodeCount</code> is an upper bound of the command nodes: six fixed nodes, an allowance of 64 for the published sort, and at most 32 nodes per iteration, plus two for fitted-likelihood publication and one when the resolved budget output is bound.</p>
<p>{/* lens:GPUSpaceTimeHawkes */}</p>
<h3 id="parameter-packer">Parameter packer</h3>
<p><code>getGPUSpaceTimeHawkesParameterValues</code> packs <code>[windowArea, windowDuration, maximumLag, maximumDistance, tolerance, initialBackground, initialBranchingRatio, initialDecayRate, initialSpatialStandardDeviation]</code> (<code>GPU_SPACE_TIME_HAWKES_PARAMETER_LENGTH</code> is 9; <code>tolerance</code> defaults to <code>GPU_SPACE_TIME_HAWKES_DEFAULT_TOLERANCE</code>, 1e-4) and throws if a value is not positive and finite. <code>GPU_SPACE_TIME_HAWKES_ESTIMATE_LENGTH</code> is 4. <code>GPU_SPACE_TIME_HAWKES_INTENSITY_FLOOR</code> and <code>GPU_SPACE_TIME_HAWKES_BRANCHING_RATIO_FLOOR</code> are the floors described below.</p>
<p>{/* parameters: GPUSpaceTimeHawkes generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspacetimehawkes-parameters"><code>GPUSpaceTimeHawkes</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpaceTimeHawkes</code>.</p>
<ul>
<li>Packer: <code>getGPUSpaceTimeHawkesParameterValues(settings)</code>, writes <code>GPU_SPACE_TIME_HAWKES_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpaceTimeHawkesParameterValues</code>:</p>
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
<td><code>windowArea</code></td>
<td><code>number</code></td>
<td>Area of the observation window, in squared position units. Positive and finite.</td>
</tr>
<tr>
<td><code>windowDuration</code></td>
<td><code>number</code></td>
<td>Length of the observation period in the unit of <code>times</code>. Event times lie in <code>[0, duration]</code>; an event outside it is excluded. Positive and finite.</td>
</tr>
<tr>
<td><code>maximumLag</code></td>
<td><code>number</code></td>
<td>Parents more than this many time units before an event are not considered. Positive.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Parents farther than this many position units from an event are not considered. Positive.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Largest relative change of any estimate between two iterations that counts as converged. Defaults to <code>GPU_SPACE_TIME_HAWKES_DEFAULT_TOLERANCE</code>.</td>
</tr>
<tr>
<td><code>initialBackground</code></td>
<td><code>number</code></td>
<td>Starting background rate, events per unit area and time unit. Positive.</td>
</tr>
<tr>
<td><code>initialBranchingRatio</code></td>
<td><code>number</code></td>
<td>Starting branching ratio, expected offspring per event. Positive.</td>
</tr>
<tr>
<td><code>initialDecayRate</code></td>
<td><code>number</code></td>
<td>Starting rate of the exponential time kernel, per time unit. Positive.</td>
</tr>
<tr>
<td><code>initialSpatialStandardDeviation</code></td>
<td><code>number</code></td>
<td>Starting standard deviation of the Gaussian offspring displacement, in position units. Positive.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="operation-form">Operation form</h2>
<p><code>GPUSpaceTimeHawkesOperation</code> accepts graph-value names for <code>positions</code>, <code>times</code>, <code>parameters</code>
and each requested output, plus <code>rowCount</code> and the contributor's construction options. The graph
compiler lowers the GPU operation directly. <code>CPUSpaceTimeHawkesOperation</code> uses the same port
names and publishes the same two likelihood diagnostics. GPU and CPU share a default of 100 iterations;
CPU honors an explicit longer budget without the GPU unrolling cap. Both operation forms accept
<code>output.status.maximumIterations</code> (one uint32 word) beside <code>iterationCount</code> to report the resolved budget;
the standalone CPU result always includes <code>maximumIterations</code>. Callers needing the former CPU reference
budget should pass <code>{maximumIterations: 1000}</code>. <code>maximumParents</code>
bounds only GPU enumeration; CPU examines all eligible parents.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpaceTimeHawkesOperation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> operation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpaceTimeHawkesOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'hawkes-fit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'eventPositions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  times: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'eventTimes'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'hawkesParameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    estimates: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    logLikelihood: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'enteringLikelihood'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fittedLogLikelihood: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fittedLikelihood'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {iterationCount: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'iterations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, candidateOverflow: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parentOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>The independent two-event density fixture uses events <code>(0,0,0)</code> and <code>(1,0,1)</code> with
<code>A=1</code>, <code>T=2</code>, <code>mu=1</code>, <code>omega=0.5</code>, <code>beta=sigma=1</code>. The second intensity is
<code>1 + exp(-1.5)/(4*pi)</code> and the integrated offspring mass is
<code>0.5 * (2-exp(-2)-exp(-1))</code>. It checks both the entering and fitted likelihoods through
contributor and operation forms.</p>
<h2 id="how-it-runs">How it runs</h2>
<ol>
<li>Events are stably sorted by time (a radix sort of the order-preserving float key) into a table of position and time; excluded rows get a NaN time and sort last.</li>
<li>For each event one thread binary-searches the first earlier event inside the lag bound and walks the candidates up to <code>maximumParents</code> back, the ordered pair enumeration of a time-sorted list used by the Knox tests. Pairs outside the distance bound or with a non-positive lag are skipped.</li>
<li>The intensity is accumulated in the log domain in one pass with a running maximum (log-sum-exp), together with the lag- and distance-weighted sums, so no division by a tiny <code>lambda</code> occurs.</li>
<li>Event statistics are summed in tiles of consecutive events in float32 and the tile partials by a fixed pairwise (cascade) sum, so results are bitwise repeatable on a device.</li>
<li><code>maximumIterations</code> iterations are unrolled. Each update profiles decay with eight tiled window-integral passes and refits the branching ratio. A second event pass checks the actual likelihood before acceptance. A scalar node tests convergence and disarms the E-step dispatch gate; remaining control nodes return without changing the fit.</li>
<li>When <code>fittedLogLikelihood</code> is requested, two final reduction nodes evaluate the log intensities and temporal mass at the published estimates. This same event evaluation writes <code>backgroundProbability</code> when requested, replacing its separate evaluation. The command-node estimate adds an allowance of two nodes. The operation form and CPU twin accept the same optional fitted-likelihood output.</li>
</ol>
<p>Cost per iteration includes two <code>events * min(maximumParents, candidates in the lag bound)</code> parent walks and eight tiled window-integral passes. No benchmark has been run on a GPU for this item.</p>
<h2 id="single-precision-what-was-measured">Single precision: what was measured</h2>
<p>The following measurements predate the finite-window decay optimizer. They characterize the E-step arithmetic. The revised optimizer was checked on the device against the binary64 reference (see Validation).</p>
<p>The single-precision techniques come from Ko, Suchard and Holbrook (2024), who report a float32 kernel that runs reliably at one million events with log-sum-exp and a floor on tiny sums. They were measured here with <a href="https://github.com/visgl/luma-contributors/blob/master/scripts/experiments/stm08-hawkes-float32.mjs">stm08-hawkes-float32.mjs</a>, a CPU emulation of binary32 (<code>Math.fround</code> after every operation, denormals flushed) on a simulated catalogue of 987,262 events (unit square, <code>mu</code> 2, <code>omega</code> 0.5, <code>beta</code> 2, <code>sigma</code> 0.01, six EM iterations), against binary64 arithmetic on the same float32-rounded inputs:</p>
<table>
<thead>
<tr>
<th>Technique</th>
<th>Measured effect</th>
</tr>
</thead>
<tbody>
<tr>
<td>Log-sum-exp (running maximum) against a plain float32 sum of the terms</td>
<td>No difference at ordinary scales: both agree with binary64 to about 1e-8 per EM step. They differ only when the rates approach the float32 range. Rescaling positions so that <code>mu</code> and the offspring terms fall to about 1e-34 (position scale 1e17) leaves log-sum-exp at 1e-7 and the plain sum at 4e-6; at 1e18 it is 1e-7 against 3e-4 (the background responsibility off by 0.02); at 1e19 the plain sum gives NaN and log-sum-exp still fails because the rate itself is no longer representable. These scales are not physical, they locate where the plain sum fails.</td>
</tr>
<tr>
<td>Floor on the background rate before the logarithm</td>
<td>A floor of 1e-30 (the first choice here) ruined the fit at position scale 1e17 and beyond (relative error about 1), because the true rate was below it. The floor is therefore the smallest normal float32, <code>GPU_SPACE_TIME_HAWKES_INTENSITY_FLOOR</code>. With a start of <code>mu = 0</code> and no floor the logarithm is minus infinity; with the floor it is finite.</td>
</tr>
<tr>
<td>Tiled summation of the log-likelihood terms (about 244 events per tile, plain float32 inside)</td>
<td>One float32 accumulator over 987,262 events: relative error 5.5e-3. Tiles with the tile partials summed in float32: 1.5e-6. Neumaier compensation across tiles, on the CPU: 1.3e-6. The tiling does nearly all the work; the compensation adds little at this size, and on a GPU whose shader compiler reassociates float sums a float Neumaier term is removed altogether, so the tile partials are now merged by a fixed pairwise sum (about <code>log2(tileCount)</code> roundings of the total).</td>
</tr>
<tr>
<td>Float32 arithmetic of the E-step, all of the above in place</td>
<td>About 1e-8 relative error per EM step at one million events.</td>
</tr>
</tbody>
</table>
<p>The dominant error at one million events is not the arithmetic but the float32 time axis: rounding the inputs to float32 alone moved one EM step by 0.9 percent (relative, largest estimate) for a window of 250,000 time units with mean lag 0.5, because float32 spacing at 250,000 is 0.016. Choose the time unit and origin so that <code>windowDuration * 6e-8</code> is far below the shortest lag scale; a window longer than about 1e4 to 1e5 lag scales needs to be split in time. Position rounding is the same issue in space (subtract an origin in float64).</p>
<h2 id="validation">Validation</h2>
<ul>
<li><strong>Finite-window oracle.</strong> SciPy score equations independently pin the eight-event fit; direct dense likelihood evaluation pins the four-event square's entering likelihood (about -10.594463), first-step increase, and boundary optimum (about -7.975385). The ordinary CPU budget is tested against explicit 100, and longer reference fits explicitly request 1000. Generated square-update kernels also pass host interpreter evaluation. On the test GPU (Apple Metal, headless Chromium), the four-event square increases its likelihood on the first step and converges to the boundary optimum with a finite-difference score below 0.003. An omitted budget and an explicit 100 also give identical eight-event fits and the resolved budget 100.</li>
<li><strong>Reference.</strong> A binary64 EM written from the definition above (<code>stm08-hawkes-reference.ts</code>), checked against an independent three-event finite-window score root. With the revised optimizer, the GPU stays within the specs' 1e-5 relative of it after 1, 3 and 5 iterations, and within 3e-4 at convergence, where the stopping iteration can differ by one.</li>
<li><strong>External oracle: pending.</strong> The ETAS R package (0.7.2, GPL) is the oracle named for this item. R is not installed where this was built, ETAS fits a magnitude-dependent model this operator does not have, and no ETAS fixture has been generated. Nothing here claims agreement with ETAS.</li>
<li><strong>Recovery on simulated data with known parameters (historical measurements).</strong> Catalogues of about 1,500 events are simulated from <code>mu</code> 2, <code>omega</code> 0.5, <code>beta</code> 2, <code>sigma</code> 0.02 on a unit square over 400 time units. Before the finite-window decay correction, 24 independent binary64 fits gave standard deviations of 0.059 (<code>mu</code>), 0.016 (<code>omega</code>), 0.106 (<code>beta</code>) and 0.00037 (<code>sigma</code>), and means 2.018, 0.486, 2.028 and 0.0197. The spatial edge remains unmodelled. The recovery specs recompute the reference distribution with the revised estimator; on the test GPU, the three recovery fits and the negative controls (<code>omega</code> below 0.1 for a catalogue simulated with <code>omega</code> 0, and separation of background and triggered labels) pass.</li>
</ul>`};export{e as default};