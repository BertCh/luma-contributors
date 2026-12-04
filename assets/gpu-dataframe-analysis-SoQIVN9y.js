var e={slug:`api/gpu-dataframe-analysis`,title:`GPU Dataframe analysis contributors`,html:`<h1 id="gpu-dataframe-analysis-contributors">GPU Dataframe analysis contributors</h1>
<h2 id="overview">Overview</h2>
<p>The <code>@luma-contributors/analysis/dataframe-analysis</code> entry point exports analysis contributors for GPU-resident
columns: column profiles, quantiles and class breaks, color scales, group statistics, ensemble folds, key lookups,
composite scores, inequality measures, calendar buckets, period indices, cube layout transposes, relative times,
time-window filters, temporal reductions,
and pair-statistics tools (variograms, correlograms, Ripley's K, point-pattern indices). Each is an
algorithm or workflow that declares resources and command nodes into a caller-owned
<code>GPUCommandGraph</code> through <code>getCommandNodes(graph)</code> (<code>GPUCommandNodeProducer</code>). A contributor never compiles,
submits, encodes, or reads back.</p>
<h3 id="execution-and-ownership-of-wide-numeric-operations">Execution and ownership of wide numeric operations</h3>
<p>The entry point also exports one-shot functions. These create a separate graph on every call and
await a summary on the CPU; use the contributor when the result must compose into an existing graph.</p>
<table>
<thead>
<tr>
<th>API</th>
<th>Execution and transfer cost</th>
<th>Ownership</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUWideNumericScan</code></td>
<td>Declares nodes in the caller's graph over resident word vectors; no implicit upload, submission or readback.</td>
<td>Caller owns input vectors, initialized output words, compilation, encoding, submission and optional readback.</td>
</tr>
<tr>
<td><code>runWideNumericKernel</code></td>
<td>Creates a graph, allocates and initializes its result buffer, compiles, encodes, submits, and awaits readback of <code>max(16, resultWordCount * 4)</code> bytes. Returns <code>resultWordCount</code> words.</td>
<td>Borrows resident inputs. Releases its compiled graph and result buffer on exit and destroys an unfinished encoder if encoding fails.</td>
</tr>
<tr>
<td><code>aggregateInteger64OnGpu</code>, <code>aggregateInteger64Range</code></td>
<td>Resident-vector one-shot aggregation through <code>runWideNumericKernel</code>; reads 44 bytes and returns a CPU summary.</td>
<td>Borrows input vectors and validity; releases its graph and result buffer.</td>
</tr>
<tr>
<td><code>scanWideNumericColumnOnGpu</code></td>
<td>Resident-vector one-shot narrowing diagnostics; reads 24 bytes and returns a CPU report.</td>
<td>Borrows input vectors and validity; releases its graph and result buffer.</td>
</tr>
<tr>
<td><code>aggregateDecimal128OnGpu</code></td>
<td>Resident-vector one-shot decimal aggregation; reads 76 bytes and returns a CPU summary.</td>
<td>Borrows word vectors and validity; releases its graph and result buffer.</td>
</tr>
<tr>
<td><code>makeDecimal128WordVectors</code></td>
<td>Uploads an Arrow Decimal128 column's words and, when needed, validity. Does not submit a scan or read back.</td>
<td>Caller must invoke the returned <code>destroy()</code> to release the uploaded vectors.</td>
</tr>
<tr>
<td><code>aggregateDecimal128Column</code></td>
<td>Uploads an Arrow Decimal128 column, performs the one-shot decimal aggregation, and awaits its summary readback.</td>
<td>Releases the uploaded vectors in <code>finally</code> as well as the scan's graph and result buffer.</td>
</tr>
</tbody>
</table>
<p>A graph-resident count of present nonzero values can feed another node without a CPU wait:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUVector} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUWideNumericScan} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> resultBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  data: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_DST</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'present-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: resultBuffer.usage}, resultBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUWideNumericScan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'present-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, words, resultWordCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  phaseBodies: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'if (present &#x26;&#x26; any(pair != vec2u(0u))) { atomicAdd(&#x26;result[0], 1u); }'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Add downstream nodes reading output before compiling.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Before reusing this graph, reset resultBuffer to zero, then encode and submit again.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Once all consumers have finished: compiled.destroy(); resultBuffer.destroy();</span></span></code></pre>
<p>For an explicit CPU summary, use the one-shot path and await its readback:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUVector} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {aggregateInteger64OnGpu} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> aggregateInteger64OnGpu</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({device, words, signed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// summary.sum is a bigint on the CPU. The caller still owns words.</span></span></code></pre>
<h2 id="when-to-use-it">When to use it</h2>
<p>Use these contributors for the fixed analyses that map and dashboard applications repeat every
frame, where inputs are packed graph views and results must stay on the GPU. Use the
<a href="https://luma.gl/docs/api-reference/experimental/gpu-dataframe-operations"><code>GPUDataFrame</code> query API</a> when the question is a general expression,
filter, or aggregation plan.</p>
<ul>
<li><code>GPUGroupStatistics</code> groups by a 32- or 64-bit key and computes many statistics per group (moments,
median, percentiles, mode, unique count). Use <code>GPUDataFrameGroupedAggregationQuery</code> for dense
categorical keys and standard aggregations.</li>
<li><code>GPUKeyLookup</code> looks up each left row's key in a right table and supports 1:n aggregates and 64-bit
keys. Use <code>GPUDataFrameJoinQuery</code> for a unique right-side key lookup between dataframes.</li>
<li><code>GPUAsOfJoin</code> finds the latest eligible right time at or before each left time, with optional
groups and tolerance.</li>
<li><code>GPUIntervalOverlapJoin</code> joins two unsorted tables of half-open Int64 intervals and writes
a bounded list of original row pairs.</li>
<li><code>GPUPartitionWindows</code> adds rank, lag, lead and inclusive running totals to an unsorted
partitioned table, preserving original row order.</li>
<li><code>GPUColumnProfile</code> fuses count, nulls, moments, histogram, distinct estimate, and top categories
into one statistics panel. Use <code>GPUDataFrameHistogramQuery</code> when you only need an explicit
histogram.</li>
<li><code>GPUTimeWindowFilter</code> publishes compacted source rows, optional caller IDs, masks, and fade weights for a window that moves
every frame, including exact <code>Int64</code> time words. Express a fixed time predicate as a dataframe
filter expression instead.</li>
</ul>
<h2 id="quick-start">Quick start</h2>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#point-density-from-device-to-readback">complete GPU walkthrough</a>
for device creation, buffer imports, submission, typed readback and cleanup. The
<a href="/luma-contributors/docs/api#first-run-time-window-filter">complete first-run time-window filter</a> supplies the
family-specific runnable example. A time-window filter
uses a compact output object rather than a single output view:</p>
<p>Import <code>Float32Array.of(0, 10, 20)</code> as a three-row <code>float32</code> timestamps view. Times and
window bounds share an epoch and units. Allocate the output views below, then add the filter
with this checked function.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTimeWindowFilter, getGPUTimeWindowFilterParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addTimeWindowExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  rows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> window</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'time-window-example-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTimeWindowFilterParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({start: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, end: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">15</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWindowFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps, window: window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {rows, status: {count, overflow, requiredCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> window;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Keep the returned window buffer until the compiled graph has been destroyed.</p>
<table>
<thead>
<tr>
<th>Output port</th>
<th>Format and rows</th>
<th>Expected readback</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>rows</code></td>
<td><code>uint32</code>, capacity 3</td>
<td>First <code>count[0]</code> source-row indices only: <code>[1]</code></td>
</tr>
<tr>
<td><code>status.count</code></td>
<td><code>uint32</code>, 1</td>
<td><code>[1]</code>, clamped to capacity</td>
</tr>
<tr>
<td><code>status.requiredCount</code></td>
<td><code>uint32</code>, 1</td>
<td><code>[1]</code>, accepted count before capacity truncation</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td><code>uint32</code>, 1</td>
<td><code>[0]</code>; 1 means accepted rows were dropped</td>
</tr>
</tbody>
</table>
<p>The inclusive window accepts only timestamp 10. Spare row slots have no result meaning; use the
count rather than reading the entire capacity as accepted rows. Submit and read the buffers with
the walkthrough's lifecycle, reading overflow alongside IDs. When overflow is nonzero, resize and
rerun or propagate incompleteness. Rewrite the window buffer with the packer to move the window
without recompiling. Destroy the compiled graph before the window and other caller-owned buffers.</p>
<h2 id="conventions">Conventions</h2>
<ul>
<li><strong>Graph views in, graph views out.</strong> Inputs and outputs are <code>GraphDataView</code>, <code>GraphVectorView</code>, or
<code>GraphTextureView</code> objects created on the target graph. Outputs are always caller-owned; scratch
storage is graph transients that die with <code>compiled.destroy()</code>. Contributors never compile, encode,
submit, or read back.</li>
<li><strong>Per-frame values never recompile.</strong> Viewports, thresholds, radii, observer positions, budgets,
and region shapes are read from storage views, usually a <code>GPUParameterBuffer</code> that the
application rewrites with <code>write()</code>. Lengths, capacities, grid sizes, and which optional views
exist are compile-time topology; each prop's TSDoc says which category it belongs to.</li>
<li><strong>Bounded results report overflow on the GPU.</strong> Compact ID lists use <code>GPUCompactOutput</code>
(<code>ids</code> and a <code>status</code> with <code>count</code>, <code>overflow</code> and optional <code>requiredCount</code>). <code>status.count</code> is clamped
to <code>ids.length</code> and can be an indirect draw instance count; <code>status.overflow</code> is rewritten every
encoding.</li>
<li><strong>Rows and IDs.</strong> <code>GPUTimeWindowFilter.output.rows</code> always contains zero-based source rows;
optional <code>output.ids</code> contains caller identities from <code>sourceIds</code>. Node and transient IDs are <code>\${id}-&#x3C;step></code>, so two instances in one graph need
different <code>id</code> props.</li>
<li><strong>One import per buffer.</strong> Import a buffer once (for example with <code>graph.importGPUData()</code> or
<code>GPUParameterBuffer.importToGraph()</code>) and pass the returned view to every contributor that reads
it, so the graph tracks hazards on one logical handle.</li>
<li><strong>Shared contracts.</strong> Four shapes mean the same on every analysis page:
<ul>
<li><strong>Status.</strong> Status words follow their owning output contract. Shared status bags use
<code>output.status.overflow</code>, <code>output.status.converged</code>, and <code>output.status.code</code> for regression-style fits. Stage-specific loss (for example <code>status.candidateOverflow</code>) is a separate word from the final-output <code>status.overflow</code>, and per-model fits such as <code>GPUVariogramModelFit</code> write one status per model in a plain <code>output.status</code> vector, not a scalar bag.
Domain-specific numeric-loss flags such as <code>columns[i].output.status.sumOverflow</code> use their documented output locations.</li>
<li><strong>Grid.</strong> Raster and terrain contributors take <code>grid: GPURasterMetadata</code>, and their packers read
the cell size from it (see <a href="/luma-contributors/docs/api/gpu-terrain/concepts#conventions">GPU Terrain conventions</a>).</li>
<li><strong>Network.</strong> Network contributors take <code>topology: GPUNetworkTopology</code> (<code>offsets</code>, <code>neighbors</code>,
<code>weights</code>, optional <code>nodePositions</code>). Its CSR part can be passed as <code>GPUSpatialWeights</code> (see
<a href="/luma-contributors/docs/api/gpu-network/concepts#conventions">GPU Network conventions</a>).</li>
<li><strong>Polygons.</strong> Polygons use the four-level <code>GPUPolygonGeometryPort</code>: <code>kind: 'polygons'</code>,
<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>. Contributors with a single
geometry take the same fields flat, without <code>kind</code> (<code>GPUPolygonGeometryFields</code>). See
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Shared ports</a>.</li>
</ul>
</li>
</ul>
<h2 id="gputimewindowfilter"><code>GPUTimeWindowFilter</code></h2>
<p>Filter timestamped rows against an inclusive time window, producing a row mask and compact accepted source-row indices in <code>output.rows</code>. Use <code>rows</code> as gather indices. Optional <code>sourceIds</code> and <code>output.ids</code> must be supplied together: the latter maps each retained row to its opaque caller identity. Both destinations have the same capacity and must use separate buffers. For times <code>[0, 10]</code>, source IDs <code>[1, 0]</code>, and window <code>[0, 0]</code>, the result is <code>rows = [0]</code>, <code>ids = [1]</code>; gathering attributes <code>[10, 20]</code> by <code>rows</code> returns <code>[10]</code>.</p>
<p>Optional <code>output.status.candidateOverflow</code> is rewritten to zero: this exact filter has no
candidate stage. It is a writable output and must be disjoint from the compact rows and IDs, all other
outputs and every input, including application <code>sourceIds</code>.</p>
<p>The time filter, key lookup and temporal reduction capture declared input, output and nested status
bindings once at construction, including inherited getters. Later edits to those JavaScript maps
do not redirect writes. Buffer contents remain per-frame values.</p>
<p><a href="/luma-contributors/fn/time-window-filter">View Time Window Filter (result)</a></p>
<p>The lens tags the summary scalar with <code>count</code> and the accepted source-row array with <code>compact</code>.
The first retained source row is 513; the result cardinality and compact panel length are 588.</p>
<p>Filters timestamped rows (instants) or time intervals (trail segments) against a per-frame window
and publishes stable compacted rows, optional caller IDs, a clamped count, and optional mask, fade weights, segment clip
fractions, per-track visible counts, and an indirect <code>instanceCount</code>. All outputs live in one
<code>output</code> prop (<code>GPUTimeWindowFilterOutput</code>: compact <code>rows</code> and <code>status</code>, optional mapped <code>ids</code>, plus <code>outputMask</code>, <code>fadeWeights</code>,
<code>clipFractions</code>, <code>trackVisibleCounts</code>, <code>drawInstanceCount</code>); <code>trackIds</code> is an input. The per-frame settings object is <code>GPUTimeWindowFilterSettings</code> (<code>GPUTimeWindowFilterWordSettings</code> for Int64 words), packed by <code>getGPUTimeWindowFilterParameterValues</code> or <code>getGPUTimeWindowFilterWordParameterValues</code>. Timestamps come in three
forms, chosen by the view format:</p>
<ul>
<li><code>float32</code> relative to an application epoch, the cheapest path;</li>
<li><code>float32</code> plus <code>timestampsLow</code> (double-single, from <code>splitTimestamps</code>) for inputs that arrive as
float64;</li>
<li>exact <code>Int64</code> words: a <code>uint32x2</code> view holding each value's little-endian <code>(low, high)</code> words,
for example Arrow <code>Int64</code> or <code>Timestamp</code> epoch milliseconds uploaded without a CPU pass
(<code>getInt64TimeWords</code>). The window is
then a <code>uint32</code> parameter buffer written with <code>getGPUTimeWindowFilterWordParameterValues</code>, whose start
and end are a <code>number</code> (with a sub-unit fraction for a smooth playhead) or a <code>bigint</code>. Kernels
order times lexicographically on the words and subtract with a borrow before converting to
float32, so acceptance is exact for every <code>Int64</code> value, including an <code>INT64_MIN</code>/<code>INT64_MAX</code>
"unbounded" window over pre-1970 rows, with no epoch to choose; fade and clip differences have the
right sign for any two values and are exact below 2^24 units.</li>
<li>The window is inclusive. A reversed window (<code>end &#x3C; start</code>) accepts nothing, interval rows that
span it included, and NaN timestamps are never accepted (edge-policy table
<code>TIME_WINDOW_EDGE_POLICY</code> in the tests).</li>
</ul>
<p>The time-window packers validate the encoded settings before writing the destination. The float
packer requires each endpoint to be exactly representable as two finite float32 lanes. The Int64
word packer accepts signed 64-bit <code>bigint</code> endpoints or <code>number</code> endpoints with a safe integer part
and an exactly representable float32 fraction. Word-mode membership compares the fraction's bits,
so a positive subnormal fraction remains distinct from zero. A fade duration is either zero or
finite and at least <code>2^-126</code> after float32 packing. The word packer checks destination capacity
after reading the settings and writes all eight words together. A validation failure leaves the
destination unchanged.</p>
<p>Arrow null validity is separate from the timestamp words: null can have physical words <code>[0,0]</code>,
just like a valid epoch-zero time. For nullable time use the unsorted route with
<code>additionalPredicates: [{kind: 'selection', mask: timeValidity}]</code>. With <code>[null,0n,10n]</code> and
window <code>[0n,0n]</code>, only source row 1 is eligible. Sorted mode is suitable only for an all-valid
view or a separately established contiguous valid slice with its source-row offset retained;
order validation alone cannot detect nulls.</p>
<p>Double-single inclusion is exact for the <strong>encoded pairs</strong>, which may differ from original
doubles. Request <code>splitTimestamps(values, {requireExact: true})</code> when membership must preserve
original doubles; it rejects the first row not exactly represented by finite high/low lanes.
The default retains its rounding policy. Window endpoints must be exactly encodable regardless
of the row-splitting policy. Use Int64 words for integer timestamps.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {splitTimestamps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exactRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> splitTimestamps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> +</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> **</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> -</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], {requireExact: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// splitTimestamps([1 + 2 ** -25 + Number.EPSILON], {requireExact: true}) throws at row 0.</span></span></code></pre>
<p>Time-window packers validate all returned lanes before writing reusable targets. Float endpoints
require finite high/low lanes with no low-lane rounding; word endpoints require exact Int64 words
and an exactly representable float32 fraction in <code>[0,1)</code>. Positive fades must remain positive and
finite in float32; explicit zero disables them. Rejections preserve caller-supplied targets.</p>
<p>Word splitting takes <code>whole = floor(endpoint)</code> and rounds <code>endpoint - whole</code> to float32. Negative
fractions use that floor convention: <code>-0.125</code> is integer <code>-1</code> plus fraction <code>0.875</code>. If the rounded
fraction reaches 1, carry one into the integer and store fraction 0. The numeric integer part,
including that carry, must be a safe integer. Use <code>9007199254740992n</code> for the wide integer
endpoint; numeric <code>2**53</code> is rejected even though it is itself representable as a double.
The integer must also fit signed Int64. Exactly representable equal windows remain valid;
exactly representable reversed windows remain valid and accept no rows.</p>
<p>Exact reconstruction means comparing <code>Number(joinTimeWords(low, high)) + packedFraction</code> with
the <strong>original numeric endpoint</strong>, after fraction rounding and carry. Comparing only with
<code>endpoint - floor(endpoint)</code> is insufficient: that subtraction can lose a negative residual.
The word-window packer checks full reconstruction before writing: it rejects
<code>-0.125 + 2**-56</code>, which would otherwise encode as <code>-0.125</code>. Use <code>bigint</code> for integer endpoints
outside the safe-integer range. Both time-window packers leave a supplied target unchanged on
rejection, including failed reconstruction, invalid fades and endpoint-order loss.</p>
<h3 id="sorted-range-mode">Sorted range mode</h3>
<p>When the instants are sorted by time (the usual layout of a recorded track or event log), set
<code>sorted: true</code>. The accepted rows are then one contiguous range, found by two binary searches.
Both encodings use two parallel boundary invocations with at most 32 midpoint steps each.
Float/high-low mode publishes the count in a separate constant-work pass. In Int64 mode the
first lane publishes the range and count after both searches finish in the same workgroup.
Finding the range takes O(log n), with no mask pass, scan or compaction. Publishing row IDs
dispatches one invocation per <code>output.rows</code> capacity slot, returning early past the live count;
a full-size row output therefore adds O(n) dispatch work even without masks or order validation.
The range is written to
<code>output.rowRange</code> (<code>[firstRow, rowCount]</code>, <code>rowCount</code> unclamped),
<code>output.drawFirstInstance</code> (the draw record's <code>firstInstance</code>, so the instance index is the row
index) and the usual status words and <code>output.drawInstanceCount</code>; <code>output.rows</code> receives only its
first <code>min(count, rows.length)</code> source-row indices from a kernel that returns early past the count.
An optional gather maps these rows through <code>sourceIds</code> into <code>output.ids</code>. A caller that reads only the range passes a small <code>rows</code> view. Acceptance
uses the same comparison helpers as the mask path (double-single <code>timestampsLow</code> and Int64 words
included), so the rows are exactly those the mask path accepts.</p>
<ul>
<li>Precondition: <code>timestamps</code> (with <code>timestampsLow</code>) is non-decreasing in row order and has no NaN. The
default path does not scan for this. Set <code>validateOrder: true</code> with <code>output.orderViolations</code> (one
<code>uint32</code>) to count adjacent descents on every encoding; it is an O(n) pass, as expensive as the mask
path, so use it while developing or after an upload, not per frame.</li>
<li>Instants only: <code>endTimestamps</code>, <code>additionalPredicates</code>, <code>trackIds</code>, <code>output.trackVisibleCounts</code> and
<code>output.clipFractions</code> are refused, and views must be single packed (unchunked).</li>
<li><code>output.outputMask</code> and <code>output.fadeWeights</code> are still allowed and still cost O(n), so leave them
out when scrubbing very large data.</li>
<li>A reversed window (<code>end &#x3C; start</code>) gives an empty range.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTimeWindowFilter} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compactOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTimeWindowFilterOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sortedInstants</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rowRange</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> drawInstanceCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> window</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWindowFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sorted: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps: sortedInstants,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  window: window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compactOutput, rowRange, drawInstanceCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTimeWindowFilter, getGPUTimeWindowFilterParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compactOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTimeWindowFilterOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> drawCountView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentStarts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentEnds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fadeWeights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> clipFractions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> now</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> trailLength</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> window</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWindowFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps: segmentStarts, endTimestamps: segmentEnds,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  window: window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // \`output\` is a \`GPUTimeWindowFilterOutput\`: the compact list plus the optional views.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compactOutput, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rows, status: {count, overflow, optional requiredCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fadeWeights, clipFractions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    drawInstanceCount: drawCountView</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTimeWindowFilterParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({start: now </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> trailLength, end: now, startFadeDuration: trailLength}));</span></span></code></pre>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> departureValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> BigInt64Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uploadedDepartureWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUData</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTimeWindowFilterOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> playheadMs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUData} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTimeWindowFilter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTimeWindowFilterWordParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getInt64TimeWords</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> window</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'window'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// \`departureValues\` is the BigInt64Array of an Arrow Int64 or Timestamp column. Upload its words</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// as a \`uint32x2\` GPUData (one row per timestamp) with the luma.gl Arrow or GPUData APIs.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> departureWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getInt64TimeWords</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(departureValues);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> departures</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUData</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> uploadedDepartureWords; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// from departureWords</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWindowFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps: graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUData</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'departures'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, departures),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  window: window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">window.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTimeWindowFilterWordParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({start: playheadMs </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3_600_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, end: playheadMs}));</span></span></code></pre>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUTimeWindowFilter */}</p>
<p><a href="/luma-contributors/fn/time-window-filter">View Time Window Filter (datum)</a></p>
<p><a href="/luma-contributors/fn/time-window-filter">View Time Window Filter (formula)</a></p>
<p><a href="/luma-contributors/fn/time-window-filter">View Time Window Filter (kernel)</a></p>
<p><a href="/luma-contributors/fn/time-window-filter">View Time Window Filter (graph)</a></p>
<p>{/* parameters: GPUTimeWindowFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputimewindowfilter-parameters"><code>GPUTimeWindowFilter</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUTimeWindowFilter</code>.</p>
<ul>
<li>Packer: <code>getGPUTimeWindowFilterParameterValues(settings)</code>, writes <code>GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
<li>Packer: <code>getGPUTimeWindowFilterWordParameterValues(settings)</code>, writes <code>GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH</code> (8) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTimeWindowFilterParameterValues</code>:</p>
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
<td><code>start</code></td>
<td><code>number</code></td>
<td>Inclusive window start.</td>
</tr>
<tr>
<td><code>end</code></td>
<td><code>number</code></td>
<td>Inclusive window end. A window with <code>end &#x3C; start</code> accepts nothing.</td>
</tr>
<tr>
<td><code>startFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 0 to 1 after <code>start</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
<tr>
<td><code>endFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 1 to 0 before <code>end</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUTimeWindowFilterWordParameterValues</code>:</p>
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
<td><code>start</code></td>
<td><code>number | bigint</code></td>
<td>Inclusive window start.</td>
</tr>
<tr>
<td><code>end</code></td>
<td><code>number | bigint</code></td>
<td>Inclusive window end. A window with <code>end &#x3C; start</code> accepts nothing.</td>
</tr>
<tr>
<td><code>startFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 0 to 1 after <code>start</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
<tr>
<td><code>endFadeDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Ramp from 1 to 0 before <code>end</code>. Zero disables it, and a positive duration must pack to at least 2^-126.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpustreamingwindowaggregation"><code>GPUStreamingWindowAggregation</code></h2>
<p>Maintain exact grouped statistics as batches arrive and older observations expire. Import
<code>GPUStreamingWindowAggregation</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>. Both window
edges are inclusive. Use the same signed Int64 tick unit and epoch for the packed timestamps,
<code>temporalContext</code>, and per-frame settings. The sum is in observation units and the sum of squares
is in squared units. The table and integer behavior below apply to signed 32-bit observations
(<code>sint32</code>). See <a href="#float32-observations">Float32 observations</a> for the alternate view layouts.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Packed format</th>
<th>Length</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>timestamps</code></td>
<td><code>uint32x2</code>, low word first</td>
<td><code>groupCount * batchRowCapacity</code></td>
</tr>
<tr>
<td><code>values</code></td>
<td><code>sint32</code></td>
<td><code>groupCount * batchRowCapacity</code></td>
</tr>
<tr>
<td><code>mask</code>, optional</td>
<td><code>uint32</code></td>
<td><code>groupCount * batchRowCapacity</code></td>
</tr>
<tr>
<td><code>batchRowCounts</code></td>
<td><code>uint32</code></td>
<td><code>groupCount</code></td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>uint32</code></td>
<td><code>GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH</code></td>
</tr>
<tr>
<td><code>state.rows</code></td>
<td><code>uint32x3</code></td>
<td><code>groupCount * residentRowCapacity</code></td>
</tr>
<tr>
<td><code>state.summary</code></td>
<td><code>uint32</code></td>
<td><code>groupCount * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT</code></td>
</tr>
<tr>
<td><code>state.window</code></td>
<td><code>uint32</code></td>
<td>5</td>
</tr>
<tr>
<td><code>output.count</code>, <code>output.validity</code></td>
<td><code>uint32</code></td>
<td><code>groupCount</code></td>
</tr>
<tr>
<td><code>output.sum</code>, <code>output.sumOfSquares</code></td>
<td><code>uint32x3</code></td>
<td><code>groupCount</code></td>
</tr>
<tr>
<td><code>output.minimum</code>, <code>output.maximum</code></td>
<td><code>sint32</code></td>
<td><code>groupCount</code></td>
</tr>
<tr>
<td>Each <code>output.status</code> field</td>
<td><code>uint32</code></td>
<td>1</td>
</tr>
</tbody>
</table>
<p>Put group <code>g</code>’s batch at <code>g * batchRowCapacity</code> and give its active prefix length in
<code>batchRowCounts[g]</code>. Use all zero counts for expiration alone. A zero mask skips a row. Timestamps
can arrive in any order within a batch. Rows before <code>start</code> are already expired. Defer unmasked
rows after <code>end</code>, which would refuse the update. Rows with equal timestamps count independently.</p>
<p>Allocate the three state views in caller-owned persistent buffers and initialize the fifth word
of <code>state.window</code> to zero. Use <code>reset: true</code> with the initial batch. Add the contributor with
<code>graph.add(new GPUStreamingWindowAggregation(props))</code>, compile once, and rewrite batch inputs
and packed parameters before each encoding. Keep the three state buffers together and order
submissions that share them. Use disjoint writable binding ranges. State, statistic outputs and
read-only inputs use separate buffers. Keep the group layout and temporal context fixed.</p>
<p>A successful update sets <code>status.complete = 1</code>. A malformed batch, unusable window or exhausted
resident capacity preserves the last committed state and republishes its statistics, or zeros
before the first commit. <code>status.validity</code> reports whether the requested bounds and batch are
usable. <code>status.candidateOverflow</code> reports a checked group whose eligible resident count would
exceed <code>residentRowCapacity</code>. Both edges must be nondecreasing between commits unless the update
resets the stream. A successful submission always admits its batch as new observations.</p>
<p>Empty groups publish zeros and <code>output.validity = 0</code>. The sum uses signed 96-bit two’s-complement
and the sum of squares uses unsigned 96-bit integers. Both pack low, middle and high words
consecutively. Combine the words with BigInt shifts of 0, 32 and 64 bits, then apply
<code>BigInt.asIntN(96, words)</code> for a signed sum. The absolute sum is at most <code>2^39</code>, and the squared
sum is at most <code>2^70</code>.</p>
<p>Each update walks the batch prefix of each group. It revisits a group’s resident prefix when the
earliest retained timestamp precedes the new start, removes expired contributions, compacts the
survivors and rebuilds the extrema. Expiration uses two walks of at most 256 resident slots per
group. <code>groupCount</code> is 1–65,536. <code>batchRowCapacity</code> and <code>residentRowCapacity</code> are each 1–256.
The device must support eight storage bindings per shader stage and each packed view must fit
its binding byte limit. The maximum group and resident
capacities together exceed a 128 MiB binding. The graph uses five nodes per update.</p>
<h3 id="float32-observations">Float32 observations</h3>
<p>Use a packed <code>float32</code> <code>values</code> view. The constructor infers the route from the view format.
Use <code>GPUStreamingWindowAggregationProps&#x3C;'float32'></code> for explicitly typed props and
<code>GPUStreamingWindowAggregationOutput&#x3C;'float32'></code> for explicitly typed outputs. Allocate
<code>output.sum</code>, <code>output.sumOfSquares</code>, <code>output.minimum</code> and <code>output.maximum</code> as packed <code>float32</code>
columns with <code>groupCount</code> rows. The per-group count and validity columns use <code>uint32</code>.</p>
<p>Each occupied <code>uint32x3</code> row in <code>state.rows</code> holds the timestamp low word, timestamp high word
and observation bits. Allocate <code>state.summary</code> with
<code>groupCount * GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT</code> <code>uint32</code> words. Its
seven words per group hold the count, sum bits, sum-of-squares bits, minimum bits, maximum bits,
and the low and high words of the earliest timestamp. <code>state.window</code> and the parameter packer
use the five-word layouts described above. Clear the initialized word, start with a reset, and
dedicate the state buffers to one format, group layout and temporal context.</p>
<p>A zero mask skips the row. The preflight counts and skips unmasked NaN and infinities before
examining their timestamps. Finite observations before <code>start</code> have already expired. A finite
observation after <code>end</code> refuses the update. Both endpoints are inclusive, and equal timestamps
count as separate observations. Expiration keeps the surviving rows in arrival order. For a group
with an active batch prefix, an expiry or a reset, preflight accumulates the surviving and eligible
new observations exactly. Sums and sums of squares round once to the nearest Float32, with ties
to even and support for subnormal results. Zero sums and empty statistics publish positive zero.
For extrema, negative zero precedes positive zero.</p>
<p>Preflight accumulates sums and sums of squares in signed 18-word integers in units of <code>2^-298</code>.
It adds each finite observation as a shifted significand and computes its square with the
shared exact float32 product routine. The window operation handles nearest-even rounding
and refuses the update if either statistic would round to infinity.</p>
<p>Supply <code>sumOverflow</code> and <code>invalidCount</code> as additional one-row <code>uint32</code> destinations in
<code>output.status</code>. <code>sumOverflow</code> marks an in-capacity group whose sum or sum of squares would round
to infinity. <code>invalidCount</code> counts nonfinite, unmasked observations in checked prefixes, including
ones whose timestamps are outside the requested window. An unusable window or malformed reset
skips all prefixes. An oversized prefix is refused without reading that group's rows.
<code>candidateOverflow</code> marks a checked group whose eligible count after expiry and insertion exceeds
resident capacity. Either overflow clears <code>complete</code>. <code>validity</code> reports whether the window and
batch inputs are usable. A refused update preserves every word of all three persistent buffers
and republishes the previous committed statistics, or zeros before the first commit.
<code>complete = 1</code> certifies the update over finite, unmasked, eligible observations.</p>
<p>The Float32 route supports 1–65,536 groups and 1–256 batch and resident slots per group. It uses
five command nodes, a transient seven-word candidate summary per group and a ten-word frame view.
A group with no batch rows, expiry or reset reuses its committed summary. The device must support
eight storage bindings per shader stage, and every packed binding must fit the device's byte limit.</p>
<p>{/* lens:GPUStreamingWindowAggregation */}</p>
<p>{/* parameters: GPUStreamingWindowAggregation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpustreamingwindowaggregation-parameters"><code>GPUStreamingWindowAggregation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUStreamingWindowAggregation</code>.</p>
<ul>
<li>Packer: <code>getGPUStreamingWindowAggregationParameterValues(settings)</code>, writes <code>GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUStreamingWindowAggregationParameterValues</code>:</p>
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
<td><code>start</code></td>
<td><code>bigint</code></td>
<td>-</td>
</tr>
<tr>
<td><code>end</code></td>
<td><code>bigint</code></td>
<td>-</td>
</tr>
<tr>
<td><code>reset</code> (optional)</td>
<td><code>boolean</code></td>
<td>Clear prior state before inserting this batch. Required on the first successful update.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpucolumnquantiles-gpuclassbreaks-gpucolorscale-and-gpubivariateclassification"><code>GPUColumnQuantiles</code>, <code>GPUClassBreaks</code>, <code>GPUColorScale</code>, and <code>GPUBivariateClassification</code></h2>
<p>Choropleth classification on the GPU, every frame, with no readback: exact quantiles and
percentile filters, class breaks, and colour scales that write a packed <code>rgba8</code> column a deck.gl
layer can bind as an attribute. Each output can feed the next contributor as a graph view, so a brush
or filter change recolours the map without a CPU round trip.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUColumnQuantiles, GPUClassBreaks, GPUColorScale, getGPUColumnQuantilesParameterValues, getGPUClassBreaksParameterValues, getGPUColorScaleParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantileParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantiles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outputMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> filterBounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> breakParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> breaks</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> palette</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scaleParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> colors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classIndices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUColumnQuantiles</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, mask, quantileCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: quantileParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {quantiles, validCount, outputMask, filterBounds} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// outputMask may be a transient</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUClassBreaks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, mask: outputMask, maximumClassCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  methods: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quantile'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'natural-breaks'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'head-tail'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// omitted: capacity and layout compatible methods</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: breakParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {breaks, classCount, classCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUColorScale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, mask: outputMask, domain: breaks, classCount, palette,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: scaleParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumDomainCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumPaletteCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {colors, classIndices, classCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">quantileParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUColumnQuantilesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({quantiles: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.75</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], filterRange: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.95</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">breakParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUClassBreaksParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'natural-breaks'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, classCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">scaleParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUColorScaleParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({scale: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'threshold'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, paletteCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Any of these writes takes effect on the next encoding, with no recompile.</span></span></code></pre>
<p>Threshold settings can omit the numeric <code>domainCount</code> when the color scale reads its class count from
the resident <code>classCount</code> view. With a fixed domain, pass the number of active domain entries as
<code>domainCount</code>.</p>
<p>When classifying a density raster, use its grid-sized live prefix rather than the allocation's
spare rows. <code>makeGPURasterBand(...).storage.values</code> borrows that prefix and preserves the source
byte offset; it does not copy or reset the view to offset zero.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUClassBreaks} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterBand, makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getViewBindingRange, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Five readable allocation rows [2,4,6,8,1000], possibly at a nonzero byteOffset.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> densityValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUClassBreaksOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(densityValues, grid).storage.values; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// length 4</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUClassBreaks.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumClassCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, methods: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'equal-interval'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  bindings: [{name: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values.0'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getViewBindingRange</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values).size,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    bufferByteLength: values.buffer.byteLength}]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, device.limits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">plan.feasible) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Class-break route exceeds device or command limits'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUClassBreaks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, maximumClassCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, methods: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'equal-interval'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], parameters, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Pack parameters with {method: 'equal-interval', classCount: 2} and capacity 2.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Four live values: edges [2,5,8], counts [2,2]. Explicitly using five rows instead:</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// edges [2,501,1000], counts [4,1]. Inner edges are (minimum+maximum)/2.</span></span></code></pre>
<p><code>rowCount</code> is the live population. Physical <code>bindings</code> overrides describe actual aligned ranges
and backing sizes, merged with required inferred bindings: names are <code>values.0</code>, <code>mask.0</code>,
<code>parameters</code>, <code>output.breaks</code>, <code>output.classCount</code>, <code>output.classCounts</code>. Alignment prefixes count
in <code>byteLength</code>; backing size is <code>bufferByteLength</code>. Supplying one override never disables checks
on the other bindings. Inspect <code>plan.constraints</code> for failed admission, including the estimated
command-node budget; raw construction and encoding also preflight the actual views. For example,
with 18 classes and compiled approximate natural breaks (<code>methods: ['natural-breaks']</code>,
<code>naturalBreaksMode: 'approximate'</code>), 659 nonempty chunks estimate 32,725 command nodes;
660 estimate 32,771 and reject
against the 32,768-node budget. A logical row limit alone does not certify an executable graph.
For equal-interval-only methods, the same 660 one-row chunks estimate 5,384 nodes and are feasible.</p>
<ul>
<li>
<p>Class rule shared by all four contributors: breaks are edges <code>e[0..k]</code> (<code>e[0]</code> the smallest and
<code>e[k]</code> the largest finite value). A value is in class <code>i</code> when <code>i</code> inner edges <code>e[1..k-1]</code> are at
or below it (d3 <code>scaleThreshold</code>/<code>bisectRight</code>), compared on numeric order-preserving <code>u32</code> keys
that treat <code>-0</code> and <code>+0</code> as equal. Both zeros enter the upper class at a zero inner edge;
raw keys still preserve their bits for extrema. Values outside <code>[e[0], e[k]]</code> clamp to the end classes. NaN and masked
rows are skipped (class <code>0xffffffff</code>, the no-data colour). Colours are <code>r | g &#x3C;&#x3C; 8 | b &#x3C;&#x3C; 16 | a &#x3C;&#x3C; 24</code>.</p>
</li>
<li>
<p><code>GPUColumnQuantiles</code>: exact order statistics by four 8-bit radix-select passes over the ordered
keys (no sort): up to 64 per-frame probabilities, <code>'lower' | 'higher' | 'nearest' | 'linear' | 'midpoint'</code> (numpy names; <code>'linear'</code> is d3 and R-7). The default rank is <code>fround(fround(n - 1) * p)</code> and
every interpolation step is rounded separately (no fused multiply-add). CPU interpolation uses
wider arithmetic. The packed <code>filterRange</code> controls select observed values for <code>filterBounds</code>
and <code>outputMask</code>. See <a href="#percentile-filter-ranks">Percentile filter ranks</a>. About 1.8 ms at
1M rows and 3.5 ms at 4M rows for 9 quantiles plus the filter (Apple M-series, headless Chromium).</p>
<ul>
<li>Which rank is exact. The default rank <code>fround(fround(n - 1) * p)</code> is a float32 product and is
not exact: its fraction is lost from rank 2^23 (16,777,216 rows at <code>p = 0.95</code>: <code>linear</code>
returns <code>x[lo]</code>, numpy interpolates by 0.25), and the float32 <code>p</code> can put <code>floor(h)</code> one rank
from numpy's at any size (101 rows at <code>p = 0.59</code>). The optional <code>rationalProbabilities</code> view
(<code>getGPUColumnQuantilesRationalProbabilityValues([[19, 20], [1, 2]])</code>, uint32 pairs
<code>numerator, denominator</code>) replaces the float32 probabilities: the rank
<code>floor((n - 1) numerator / denominator)</code> and its remainder come from a 64-bit integer product
and division, exact for every row count, and the <code>linear</code> fraction is the correctly rounded
float32 of <code>remainder / denominator</code>. It agrees with <code>numpy.quantile</code> 2.5.4 for <code>linear</code>
everywhere tested, and for the other methods except where numpy's own float64 product
<code>(n - 1) * q</code> lands just below or just above an integer the exact product equals: just below,
<code>lower</code> and <code>midpoint</code> are one rank off (101 rows, <code>q = 0.29</code>: numpy <code>lower</code> returns <code>x[28]</code>,
the exact rank is 29); just above, <code>higher</code> and <code>midpoint</code> are (101 rows, <code>q = 0.55</code>: numpy
<code>higher</code> returns <code>x[56]</code>, the exact rank is 55). <code>GPUGroupStatistics</code> uses the
float32 rank. See <a href="#quantile-only-ranks">Quantile-only ranks</a> for the large
<code>GPUClassBreaks</code> route. Fixture and generator:
<code>modules/analysis/test/oracles/dataframe-quantile-rational-rank.py</code>.</li>
<li>The total counts all logical rows, including masked or missing rows. With
<code>rationalProbabilities</code> the cap is 2,147,483,647 rows across chunks with either, both or
neither filter output. With float32 probabilities alone the cap is 16,777,216 rows.
A 128 MiB float32 binding holds 33,554,432 rows per chunk. Device binding and command
budgets apply. CPU float-only ranks use the same rounded products through 16,777,216
valid rows and float64 products above that count. For <code>p=.7</code>, lower interpolation on rows
0..10 is 7. Filtering rows 0..9 by <code>[.7,1]</code> gives bounds <code>[7,9]</code> and excludes row 6.
Invalid original probabilities such as <code>-1e-50</code> and <code>1+Number.EPSILON</code> remain invalid and
yield NaN instead of rounding to valid endpoints.</li>
</ul>
</li>
<li>
<p>CPU slot counts above 64 use the public backend-neutral <code>getColumnQuantilesParameterValues</code>
and <code>getColumnQuantilesRationalProbabilityValues</code>. The existing <code>getGPU...</code> packers retain
the 64-slot limit. Do not hand-pack a numeric interpolation header to bypass it.</p>
</li>
</ul>
<p>The CPU packers and operation are available from the dataframe entry:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  CPUColumnQuantilesOperation, getColumnQuantilesParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getColumnQuantilesRationalProbabilityValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> floatParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getColumnQuantilesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({quantiles: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">fill</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ratios</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getColumnQuantilesRationalProbabilityValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> rows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: values </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">instanceof</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ?</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'float32'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> :</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'uint32'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, chunks: [{values, length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}], </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">pack</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> values</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rationalProbabilities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, ratios]) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // NaN float slots ensure the rational route cannot pass through float fallback.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> rationalProbabilities</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ?</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getColumnQuantilesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({quantiles: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">fill</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)})</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    :</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> floatParameters;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> operation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPUColumnQuantilesOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, parameters: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, quantileCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rationalProbabilities: rationalProbabilities </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'ratios'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> :</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {quantiles: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quantiles'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, validCount: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> operation.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">execute</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({inputs: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">rows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)), parameters: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">rows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(parameters),</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(rationalProbabilities </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {rationalProbabilities: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">rows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(rationalProbabilities)} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // result['quantiles'] is 65 ones: each median is (0+2)/2=1; validCount is [2].</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li>
<p><code>GPUColumnQuantiles</code>, the <code>GPUClassBreaks</code> quantile and box-plot methods, and the
<code>GPUGroupStatistics</code> medians and percentiles share a sample policy. They use finite unmasked
values, exclude NaN and ±Infinity, and treat <code>-0</code> and <code>+0</code> as equal. An invalid probability or
an empty sample yields NaN for the affected quantile. See <a href="#quantile-only-ranks">Quantile-only ranks</a>
for how an invalid inner-edge probability affects class breaks. When <code>x[high] - x[low]</code> overflows
float32, the convex form <code>x[low] * (1 - t) + x[high] * t</code> keeps linear interpolation finite.</p>
</li>
<li>
<p>Custom class edges must remain nondecreasing after float32 packing; repeated edges are allowed.
Signed zeros compare equal for class membership and maximum-gap distinctness. Ordered opacity
endpoints that collapse to one float32 value are rejected; deliberately equal endpoints retain
the full-opacity policy. Natural approximation uses per-range scales and publishes input-unit
edges even across tiny/extreme ranges.</p>
</li>
<li>
<p>Omitted <code>methods</code> resolves capacity and layout compatible methods. Box plot is excluded below
six classes; approximate natural breaks is excluded if maximumClassCount exceeds its bin count.
Explicit incompatible selections reject. The raw chunked contributor omits maximum-breaks and
packed-only exact/monotone natural breaks from its defaults. CPU operations pack their source
chunks and support maximum-breaks with either omitted <code>methods</code> or explicit
<code>methods: ['maximum-breaks']</code>; select <code>method: 'maximum-breaks'</code> in the per-frame parameters too.
For chunks <code>[1,2]</code>, <code>[7,8]</code> and two classes, the largest gap is 5, so the edges are
<code>[1,4.5,8]</code>, class count <code>[2]</code> and class counts <code>[2,2]</code>. GPU operation lowering still
requires one packed values chunk; the raw GPU contributor supports chunk-compatible methods.</p>
</li>
<li>
<p>Natural row limits apply only when natural breaks is enabled. Equal-interval-only declarations
ignore unused natural route row/storage limits; option values and storage/mode compatibility
are still validated. Approximate natural breaks requires maximumClassCount &#x3C;= naturalBreaksBinCount.
The CPU reference computes exact float64 Fisher–Jenks, distinct from the default GPU histogram
refinement: for <code>[174,15,79,177,157,114,36,56,179,166,104,100000]</code>, four classes give CPU inner
edges <code>[79,157,100000]</code> versus host approximation mirror <code>[104,157,100000]</code> (not a GPU measurement).
<code>provenance.naturalBreaksMode</code>, <code>provenance.naturalBreaksAlgorithm</code> and <code>provenance.methods</code>
record the route: CPU algorithm <code>'exact-fisher-jenks-float64'</code>; GPU approximation
<code>'histogram-refinement'</code>, exact <code>'exact-fisher-jenks-normalized-float32'</code>, or monotone
<code>'monotone-quantized-dynamic-programming'</code>.</p>
</li>
<li>
<p>The pure function and CPUClassBreaksOperation both accept empty input. A fitted two-class
method returns NaN edges, classCount 0 and zero counts; custom edges <code>[-5,0,7]</code> retain those
edges, classCount 2 and counts <code>[0,0]</code>. GPU forms reject a resolved zero-row view, so guard
only the GPU route. A nonempty view with no eligible finite sample remains admissible.</p>
</li>
<li>
<p><code>GPUClassBreaks</code>: per-frame <code>method</code> and <code>classCount</code> among the compiled <code>methods</code>:
<code>'equal-interval'</code>, <code>'quantile'</code> (linear quantiles at nominal probabilities <code>i / k</code>, with
<a href="#quantile-only-ranks">exact ranks on the large quantile-only route</a>), <code>'standard-deviation'</code>
(classes of <code>interval</code> sample standard deviations centred on the mean, as mapclassify <code>StdMean</code>
and R classInt <code>'sd'</code>), <code>'head-tail'</code> (Jiang's
breaks with a per-frame head ratio, default 0.4; 1 gives mapclassify's rule), <code>'box-plot'</code>
(six classes, per-frame hinge), <code>'maximum-breaks'</code> (float32 midpoints of the <code>k - 1</code> largest gaps
between distinct sorted values; if a midpoint rounds to the lower observation, use the upper
observation so lower-edge membership separates them), <code>'natural-breaks'</code> (Fisher-Jenks, see below), and
<code>'custom'</code>. Head/tail and maximum breaks may return fewer classes; <code>classCount</code> reports <code>k</code>
(0 with no finite values, 1 when they are all equal). Infinities are missing for every edge, so
<code>e[0]</code> and <code>e[k]</code> bound the inner edges. Kernels of unselected methods return at
once, except the two radix sorts of <code>'maximum-breaks'</code>, which run every frame when compiled.
When exact or monotone natural breaks and maximum breaks are compiled together, they share the
input-key sort. Maximum breaks still sorts the gaps separately.
Natural-breaks layers and refinement rounds and head/tail rounds read their index from a GPU
state word and are dispatched indirectly, so the pipeline count does not grow with
<code>maximumClassCount</code> and finished rounds launch no workgroups. Moments use a fixed-order Chan merge, so every output is bitwise
reproducible. About 3 to 4 ms per frame at 1M rows with six methods compiled. Every closed-form
method is checked against mapclassify 2.11 and natural breaks against the exact Fisher-Jenks
partition (an f64 dynamic program, agreeing with jenkspy 0.4.1) by the committed generator
<code>test/oracles/dataframe-class-breaks.py</code>.</p>
<p>For adjacent float32 observations <code>[1,1+2^-23]</code>, maximum breaks publishes edges
<code>[1,1.0000001192092896,1.0000001192092896]</code> and counts <code>[1,1]</code>. Use lower-edge closure
(<code>'left'</code>) when applying these edges; closure can matter when a stored edge equals an
observation. Class-break comparisons treat -0 and +0 as equal.</p>
<ul>
<li><code>naturalBreaksMode: 'exact'</code> explicitly selects a full Fisher–Jenks dynamic program for
<code>'natural-breaks'</code>. The default <code>'approximate'</code> retains the histogram and refinement path below.
With the exact mode's default storage setting (<code>'auto'</code>), the solver materializes interval costs
through 1,024 rows and recomputes them above that through 8,192 rows. Explicit <code>'materialized'</code>
and <code>'recompute'</code> have those same respective row limits, with up to 64 classes. Both limits count
masked and missing rows.
To fit up to 16,384 rows or up to 128 classes, select
<a href="#tiled-exact-natural-breaks">tiled exact natural breaks</a> explicitly.
A radix sort places selected finite values first. Equal numeric values (including signed
zeros) cannot be split; the produced count is <code>min(requested, distinct finite values)</code>.
Each inner edge is the first value of the upper class, included in that class. This matches
GeoDa's <code>&#x3C; break</code> assignment contract, pinned to
<a href="https://github.com/GeoDaCenter/geoda/blob/37510860bd9f7b8ae145c15759f7abc5ab217cf3/Explore/CatClassification.cpp#L806">GeoDa 37510860, CatClassification.cpp</a>.
GeoDa's randomized natural-break search itself is not the exact reference; the independent
reference is <a href="https://github.com/mthh/jenkspy/blob/3ff493f8b18af5c0e165d9963ba35ad7dc8f5043/jenkspy/src/_jenks.c">jenkspy 0.4.1</a>.
For the materialized and recomputed routes, the objective is total within-class squared
deviation. Exact means the global optimum of
the documented GPU arithmetic recurrence: divide values by the largest power of two at or
below <code>max(abs(min), abs(max))</code>
(the magnitude itself for subnormal scales, one for zero), subtract each interval's scaled last value, then
compute each interval's centered sum of squares by backward Welford updates in f32,
then enumerate every eligible split using f32 score addition. Division decomposes both operands with <code>frexp</code>,
divides bounded mantissas, then applies their exponent difference with <code>ldexp</code>; no extreme reciprocal is formed. Arithmetic ties retain the
lowest last split, recursively within the prefix. This is not an f64 or real-arithmetic
guarantee: normalization can underflow tiny values and close objectives can round together;
device multiply-add contraction can also affect close partitions. Work is <code>O(k n²)</code> and
scratch is <code>O(n² + k n)</code> when materialized, or <code>O(k n)</code> when recomputed (two score
rows and the partition backpointers). Recomputation eliminates the quadratic allocation
but repeats the Welford arithmetic; it does not promise lower latency. The 8192-row cap
is a bounded-work contract, not a measured interactive-performance guarantee. Scratch
bindings are checked against the actual device limit. There is no CPU solve, submission or readback. NaNs/masked rows are omitted; infinities are
omitted from the objective and counted in the end classes, as in the approximate mode.</li>
<li><code>naturalBreaksMode: 'monotone'</code> selects a separate <strong>approximate</strong> full-data dynamic program,
for up to <strong>262144 source rows</strong> and 64 classes. It sorts the finite selected values and
uses full distinct source-value boundaries with monotone pruning, avoiding the histogram mode's restricted
initial boundaries and subsequent single-cut local search. It is useful when a full-column
partition search is wanted and exhaustive f32 recurrence optimization is too expensive.
Normalized positions are quantized onto <code>[0, 1048575]</code> (20 bits); exact 64-bit integer
prefix moments avoid raw floating-point prefix cancellation. Interval costs and DP score
additions are still f32, and divide-and-conquer pruning assumes mathematical monotonicity.
<strong>Neither real-arithmetic optimality nor parity with exact mode is guaranteed.</strong> Widely
separated outliers can collapse small distinctions under quantization; this is not a universal
accuracy improvement over the histogram/refinement mode. Edges remain actual source values,
equal numeric values (including signed zero) are indivisible, and arithmetic ties prefer the
lowest split. Each breadth-first search level distributes endpoints and candidate scans across
workgroups; pipelines are reused and inactive levels dispatch no work. Normal search work is
<code>O(k n log n)</code> with <code>O(k n)</code> storage. If rounding leaves a feasible endpoint without a valid
candidate in its pruned interval, that endpoint falls back to exhaustive search to preserve a
valid partition, so worst-case work remains <code>O(k n²)</code>. This fallback does not certify
optimality. Device binding limits are checked before scratch allocation. No GPU-to-CPU readback
or CPU solve is performed.</li>
<li>With the default approximate mode, <code>'natural-breaks'</code> seeks the partition into <code>k</code> classes of
least total within-class squared
deviation. A coarse dynamic program over <code>naturalBreaksBinCount</code> equal-width bins of
<code>[min, max]</code> (2 to 2048, default 2048; when this method is compiled, the bins also cap the class count, so <code>maximumClassCount</code> above <code>naturalBreaksBinCount</code> is rejected at construction in this mode) sums count, position and squared position of each bin as
exact 64-bit integers, so the class cost is evaluated without the cancellation of <code>S2 - S1^2 / n</code>
in f32 and without a bin-by-bin cost table. A layer of the dynamic program is one workgroup that
exploits the monotone split points of the cost (the quadrangle inequality) over <code>log2(bins)</code>
barrier-separated levels: <code>O(k B log B)</code> work in all, against <code>O(k B^2)</code> before. The bins cannot
see structure finer than <code>range / bins</code>, so the breaks are then refined on the rows, and no
longer snap to bin edges: red-black coordinate descent in which each break, with its two
neighbours fixed, takes the best split of the values in its two adjacent classes (odd breaks and
then even breaks, so a pass never moves two interacting breaks and the cost only falls). The
first window of a break covers the data extent of its two classes, so a heavy outlier cannot hide
the structure, and the window then shrinks around the chosen cell boundary until a cell is
below an f32 ulp. If empty classes show that the bins collapsed the most populated class (one
extreme outlier puts the whole bulk into one bin), the coarse stage runs again over the range of
that class with the classes the empty ones would have held. Rounds end once no cut moved with
every break zoomed twice, at most eight; a column usually settles in two rounds, that is five
passes over the rows (one for the class extents, two per round). Every inner edge <code>e[i]</code> is an
actual data value, the smallest value of class <code>i</code>; mapclassify and jenkspy report the
largest value of each class (<code>b[i-1]</code>), so <code>e[i]</code> is the smallest data value above <code>b[i-1]</code>
and the classes are the same. A class count above the number of distinct values (which
mapclassify and jenkspy refuse) yields one class per distinct value, like <code>'maximum-breaks'</code>;
the produced count is <code>classCount</code>.
For wide finite ranges, the coarse histogram and local refinement work in scaled coordinates
to keep interval subtraction finite. Published breaks use the original input units. If an
eligible finite range is nonconstant and consists entirely of zeros and subnormals, the
approximate GPU route publishes zero classes, NaN breaks and zero counts. A constant
subnormal column still gives one class. The CPU twin retains subnormal values.</li>
<li>Accuracy: on the 34 reference cases (10 columns from lognormal and cluster mixtures to heavy
ties, an extreme outlier of 1e6 times the spread, an outlier pair and a Pareto tail, <code>k</code> from 2
to 10) 32 equal the exact partition, bit for bit in the edges. The other two stop in a
neighbouring local optimum of the coordinate descent (a goodness of variance fit within 2e-6
of the optimum; one of them is the partition mapclassify 2.11 itself returns, which is not
optimal). On random well-scaled columns about 1 in 300 does. On 180 random heavy-tailed
columns (Pareto tails, outliers, clusters beside an outlier) 179 were exact and the other was
within a fit of 4e-8. Structure narrower than a bin that is not the most populated class (for
example several clusters in one bin beside an outlier, when a lighter class also collapses)
keeps the coarse allocation and is refined locally only.
The previous implementation snapped breaks to bin edges (an error up to <code>range / 1024</code>) and
cost <code>O(k B^2)</code> for the cost table and the layers.</li>
</ul>
</li>
<li>
<p><code>GPUColorScale</code>: <code>linear</code>, <code>sqrt</code>, <code>pow</code>, <code>log</code> (kepler's <code>logFloor</code> for <code>v &#x3C;= 0</code>), <code>symlog</code>,
<code>quantize</code>, <code>threshold</code>/<code>quantile</code> (binary search over the active edges), and <code>ordinal</code> (a
<code>uint32</code> code column). Scale, domain, palette, <code>clamp</code>, and <code>'step'</code>/<code>'linear'</code> interpolation are
per frame. A multi-stop domain with as many stops as palette entries is piecewise linear, like a
d3 multi-stop scale. A <code>classCount</code> view (for example <code>GPUClassBreaks.classCount</code>) holds a
class count <code>k</code>, and the domain then has <code>k + 1</code> edges. <code>'step'</code> colours are exact; <code>'linear'</code>
blends round half up (within 1 per channel of a double-precision reference).</p>
</li>
<li>
<p><code>GPUBivariateClassification</code>: two columns and two edge views give <code>classId = yClass * classCountX + xClass</code> (up to 16 per axis), a colour from an <code>n x n</code> palette, per-class counts,
and optional value-by-alpha (<code>alphaValues</code> mapped through a per-frame <code>[low, high]</code> to
<code>[minimumAlpha, 1]</code> times the palette alpha).</p>
</li>
<li>
<p>Optional outputs are independent: <code>GPUColorScale</code> accepts any nonempty subset of colors,
class indices and class counts; <code>GPUBivariateClassification</code> accepts any nonempty subset of
colors, joint class IDs and joint counts. Counts exclude masked/NaN rows. Every encoding clears
the first <code>maximumPaletteCount</code> words for <code>GPUColorScale</code> and the first <code>maximumClassCount ** 2</code>
words for <code>GPUBivariateClassification</code>, including unused class slots within those prefixes.
Larger count views preserve their trailing caller-owned words. Omitting colors still produces
requested IDs/counts.
Both constructors snapshot the selected outputs and other declared props; later mutation of the
caller's objects does not remove count writers or change the validated topology. GPU buffer
contents remain per-frame.
<code>GPUScalarScale</code> always writes mapped values and may also write validity. <code>GPUClassBreaks</code>
always writes breaks/classCount and may also write classCounts. <code>GPUColumnQuantiles</code> always
writes quantiles/validCount; outputMask and filterBounds can each be requested independently.</p>
</li>
<li>
<p>Integer columns: <code>GPUClassBreaks.values</code> accepts <code>uint32</code> and <code>sint32</code> in addition to <code>float32</code>. One
internal pass converts the column to <code>float32</code> (exact to 2^24) and every method behaves as for that
float column. <code>GPUColorScale.values</code> accepts <code>sint32</code> (always numeric) and <code>uint32</code> with
<code>integerValues: 'numeric'</code>, which reads the integers as numbers and applies the <code>scale</code> parameter; the
default <code>'ordinal'</code> keeps <code>uint32</code> as category codes. The value format is topology (fixed at compile
time). This is what lets a count column (for example dense <code>GPUGroupStatistics</code> <code>rowCount</code>) feed a
choropleth without a float copy.</p>
</li>
<li>
<p><code>GPUClassBreaksOperation</code> and <code>CPUClassBreaksOperation</code> infer the values format and row count
from the input vector. Optional <code>valuesFormat</code> and <code>rowCount</code> assert that inferred schema;
both forms reject a mismatch. CPUClassBreaksOperation accepts genuinely empty input; GPU
lowering requires at least one input row, including when <code>rowCount</code> is omitted. The same props object selects either execution form. Constructors snapshot the
schema, compiled methods and output port names: mutating that caller object later does not
change an existing operation. Declared fields include inherited and non-enumerable getters,
including <code>mask</code> and output port names, and are captured once at construction.
<code>naturalBreaksExactStorage</code> requires <code>naturalBreaksMode: 'exact'</code> on both forms even when
<code>methods</code> excludes natural breaks; omit the storage option otherwise. This dependency is
independent of device limits. Input vector contents and packed parameter values remain per-frame.</p>
</li>
<li>
<p>Per-frame settings are the CPU objects <code>GPUColumnQuantilesSettings</code>, <code>GPUClassBreaksSettings</code>,
<code>GPUColorScaleSettings</code>, and <code>GPUBivariateClassificationSettings</code>, packed by the matching
<code>getGPU&#x3C;Class>ParameterValues(settings, target?)</code>.</p>
</li>
<li>
<p><code>GPUColumnQuantilesOperation</code> and <code>CPUColumnQuantilesOperation</code> require a positive integer
<code>rowCount</code> equal to the resolved values length, even when <code>outputMask</code> is omitted. Both forms
snapshot the caller's props and output names at construction; later mutation does not change
the declared population or optional output selection. Both forms reject unknown keys in
<code>output</code> at construction and report the offending key and accepted ports.</p>
</li>
<li>
<p><code>GPUColumnQuantiles</code>, <code>GPUClassBreaks</code>, <code>GPUColorScale</code> and <code>GPUBivariateClassification</code> accept
packed or chunked row inputs and outputs with identical ordered chunk lengths. Controls,
domains, palettes, quantiles, breaks and per-class counts remain packed; reductions span all chunks.
<code>GPUClassBreaks</code> requires packed values and mask when its compiled <code>methods</code> includes
<code>maximum-breaks</code>, or <code>natural-breaks</code> with <code>naturalBreaksMode: 'exact'</code> or <code>'monotone'</code>, because
those methods sort all rows. The raw contributor's chunked defaults omit these incompatible
methods; packed defaults include them when capacity and natural settings permit. Explicit
incompatible methods reject. GPU operation lowering still requires packed values.</p>
</li>
</ul>
<h3 id="chunking-and-device-limits-by-route">Chunking and device limits by route</h3>
<p>A logical total is distinct from a physical binding size. “Chunkable” below means ordered packed chunks, not strided/interleaved rows. Unless an operator explicitly aligns different partitions, row inputs/outputs share the source chunk lengths. Controls, compact results, grouped results and status words remain single packed bindings where stated. Every actual aligned binding must fit maxStorageBufferBindingSize and its backing allocation must fit maxBufferSize; offset/alignment prefixes reduce capacity. At 128 MiB and zero alignment prefix: a 4-byte row fits 33,554,432 entries, an 8-byte row 16,777,216, a 12-byte row 11,184,810, and a 16-byte row 8,388,608. These are per-binding figures, not universal logical-total caps. Shared graph-chunk total is 4,294,967,295 rows; the command-node budget can reject excessive chunk counts sooner.</p>
<table>
<thead>
<tr>
<th>Producer and route</th>
<th>Chunkable source-row ports</th>
<th>Single-binding controls and outputs</th>
<th>Global/order scratch and logical-versus-binding limit</th>
</tr>
</thead>
<tbody>
<tr>
<td>GPUTimeWindowFilter, unsorted float/high-low or Int64</td>
<td>timestamps, timestampsLow, endTimestamps, endTimestampsLow; selection predicates/sourceIds/trackIds; outputMask/fadeWeights/clipFractions</td>
<td>window, compact output.rows/output.ids, status, trackVisibleCounts and draw counts</td>
<td>Compaction/visibility scratch is max(totalRows,2) uint32 words in one binding; default binding therefore bounds total to 33,554,432 before other bindings/outputs. Logical rows &#x3C;=4,294,967,295. Null words require an explicit selection validity mask.</td>
</tr>
<tr>
<td>GPUTimeWindowFilter, sorted float/high-low or Int64</td>
<td>None: timestamps/low/sourceIds must be packed</td>
<td>All row/compact outputs, window, range, order diagnostics, draw controls</td>
<td>Range scratch has two words. Both encodings search the two bounds in parallel with at most 32 midpoint steps per invocation. Float/high-low mode publishes the count in a separate constant-work pass. Int64 mode publishes from the search workgroup after a barrier. Input binding caps total packed float rows at 33,554,432 or word rows at 16,777,216 by default. Only all-valid instants; no predicates, trackIds or intervals. A proved valid slice must retain its source offset explicitly.</td>
</tr>
<tr>
<td>GPUTimeWordsRelative</td>
<td>timestamps, optional mask, output</td>
<td>Origin/context are captured host options; generated parameter words are packed</td>
<td>No full-column order scratch. Logical total &#x3C;=4,294,967,295; each uint32x2 timestamp chunk &#x3C;=16,777,216 at default binding. Zero mask writes NaN.</td>
</tr>
<tr>
<td>GPUCalendarBuckets</td>
<td>timestamps, mask, utcOffsets and every row-calendar output</td>
<td>parameters; timeZone.transitions/offsets; hourWeekdayCounts (168 uint32 cells)</td>
<td>Per-chunk row decode; matrix aggregates across chunks. No full-column order scratch. Logical total &#x3C;=4,294,967,295; timestamp chunks have the default 16,777,216-row 8-byte limit. Padded packed outputs use their source-row prefix.</td>
</tr>
<tr>
<td>GPUForestInference, row-major / feature-major</td>
<td>features, mask, predictions/validity; scores use outputCount scalars per row and leafIndices use treeCount scalars per row, with identical source-row boundaries</td>
<td>nodes, trees, leafValues, parameters; model shape host options</td>
<td>Work &#x3C;=5,000,000,000 per chunk: chunkRows<em>treeCount</em>(maximumDepth+outputCount+1). Packed mode applies that bound to the entire input. Total rowCount&#x3C;=4,294,967,295; featureCount&#x3C;=256, trees&#x3C;=1,024, depth&#x3C;=64, outputs&#x3C;=32, nodes&#x3C;=1,048,576. Each full scalar chunk and reusable per-batch scratch independently fits a binding. No global row sort.</td>
</tr>
<tr>
<td>GPUForestInference, raster-stack</td>
<td>mask and row outputs as above; packed raster band values/validity are borrowed in slices at those output row boundaries</td>
<td>Original raster band descriptors stay packed; model buffers/parameters stay packed</td>
<td>Same per-chunk work limit and total rowCount. At most 16 raster bands; complete feature vectors are built in reusable batch scratch. Bound band slices and rowCount*featureCount batch elements must fit the device; output chunking does not make the supplied raster band itself a GraphVectorView.</td>
</tr>
<tr>
<td>GPUPeriodIndex, fixed</td>
<td>timestamps, mask, output.periods</td>
<td>status.invalidCount; fixed origin/width/count are captured host options</td>
<td>No global row sort. Logical total &#x3C;=4,294,967,295, each word chunk &#x3C;=16,777,216 at default binding. Period count &#x3C;=4,294,967,293.</td>
</tr>
<tr>
<td>GPUPeriodIndex, calendar</td>
<td>columns.year/month/dayOfMonth/hour as required by unit, mask, output.periods</td>
<td>status.invalidCount; calendar origin/step/count host options</td>
<td>No global row sort. Logical total &#x3C;=4,294,967,295; scalar chunk binding limits apply. Period count &#x3C;=4,294,967,293. Origins use valid Gregorian civil dates.</td>
</tr>
<tr>
<td>GPUCellPeriodKeys</td>
<td>cells, periods, mask, output.keys</td>
<td>status.invalidCount; fill/layout/periodCount host options</td>
<td>No global order scratch. Logical total &#x3C;=4,294,967,295; cell/key chunks are 8 bytes per row (16,777,216 at default binding). periodCount &#x3C;=4,294,967,293. <code>layout</code> is required. For one period, <code>'zero-period-bit-identity'</code> uses zero period bits. Select <code>'legacy-one-bit'</code> explicitly for multiple periods or to match legacy keys.</td>
</tr>
<tr>
<td>GPUColumnQuantiles, float32 probabilities</td>
<td>values, mask, output.outputMask</td>
<td>parameters, quantiles, validCount, filterBounds</td>
<td>Logical total &#x3C;=16,777,216, including when a filter output is requested. Up to 64 quantiles. Radix selection spans chunks without gathering the full column.</td>
</tr>
<tr>
<td>GPUColumnQuantiles, rational probabilities</td>
<td>values, mask, output.outputMask</td>
<td>rationalProbabilities, parameters, quantiles, validCount, filterBounds</td>
<td>Logical total &#x3C;=2,147,483,647 with either, both or neither filter output. Up to 64 quantiles. A 128 MiB float32 binding holds 33,554,432 rows per chunk. Aligned binding and command-node budgets apply.</td>
</tr>
<tr>
<td>GPUClassBreaks, quantile-only</td>
<td>values and mask</td>
<td>parameters, breaks, classCount, classCounts</td>
<td>Compile <code>methods: ['quantile']</code>. Logical total &#x3C;=2,147,483,647 and maximumClassCount &#x3C;=64. Aligned binding and command-node budgets apply. Integer input conversion requires packed float32 scratch.</td>
</tr>
<tr>
<td>GPUClassBreaks, other chunk-compatible method sets</td>
<td>values and mask for approximate natural breaks, extrema, quantiles, class counts, standard deviation/head-tail</td>
<td>parameters, breaks, classCount, classCounts</td>
<td>Total &#x3C;=16,777,216 and maximumClassCount &#x3C;=64. Standard deviation and head/tail preserve global moment order with packed row scratch. Integer conversion uses packed float32 scratch. Approximate histogram and refinement reductions span chunks. For <code>methods: ['natural-breaks']</code> and <code>naturalBreaksMode: 'approximate'</code>, 18 classes and 659 nonempty chunks estimate 32,725 nodes. At 660 chunks, the estimate is 32,771 and the graph rejects. Equal interval alone at 660 one-row chunks estimates 5,384 nodes and is feasible.</td>
</tr>
<tr>
<td>GPUClassBreaks, maximum-breaks and exact/monotone natural breaks</td>
<td>None for the compiled global-sort routes, even if inactive this frame</td>
<td>All inputs, controls and outputs packed</td>
<td>Exact natural breaks accepts up to 1,024 total rows with <code>materialized</code>, 8,192 with <code>recompute</code>, or 16,384 with <code>divide-and-conquer</code>. The last route allows 128 classes when only natural breaks is compiled and 64 otherwise. Monotone accepts up to 262,144 rows. The general total is 16,777,216 when the smaller route limits do not apply.</td>
</tr>
<tr>
<td>GPUColorScale</td>
<td>values, mask, output.colors/classIndices</td>
<td>domain, classCount, palette, parameters, classCounts</td>
<td>Independent row chunks; optional class counts aggregate globally as uint32. Counted total &#x3C;=4,294,967,295; each scalar chunk separately fits a binding. Controls/class counts are never chunked.</td>
</tr>
<tr>
<td>GPUScalarScale</td>
<td>values, mask, output.values/validity</td>
<td>domain, range, parameters</td>
<td>Independent row chunks, no global order scratch. Shared logical chunk total &#x3C;=4,294,967,295; domain capacity 2..256; scalar bindings separately fit the device.</td>
</tr>
<tr>
<td>GPUBivariateClassification</td>
<td>valuesX, valuesY, alphaValues, mask, output.classIds/colors</td>
<td>breaksX/breaksY, palette, parameters, classCounts</td>
<td>Per-chunk row scratch, global class counts. Counted total &#x3C;=4,294,967,295; each axis maximumClassCount &#x3C;=16. Every chunk and its scratch separately fits one binding.</td>
</tr>
<tr>
<td>GPUColumnProfile</td>
<td>None</td>
<td>All numeric/category columns, mask, parameters and all profile outputs</td>
<td>Packed inputs; logical total &#x3C;=4,294,967,295 but every source and moments/category/histogram/HLL scratch binding fits the device. Up to 16 columns, 1,048,576 histogram bins, HLL precision 4..16, top category count 1..64; category counts &#x3C;=16,777,216 per category column, plus device total-category limit. Chunked Arrow ingress does not imply this fused panel accepts vectors.</td>
</tr>
<tr>
<td>GPUWideNumericScan</td>
<td>Resident GPUVector words (uint32x2 or uint32x4), matching resident validity chunks</td>
<td>output result words; captured phase/selection program</td>
<td>Scans every physical word chunk in phases, no packed full-column row sort. Logical total &#x3C;=4,294,967,295; 64-bit chunk &#x3C;=16,777,216 rows, 128-bit chunk &#x3C;=8,388,608 at default binding. Unlike the aligned-view checks elsewhere, this producer checks the entire backing buffer byteLength for every words chunk, every validity chunk and output, not only its live view. A one-row slice backed by 160 MiB still fails a 128 MiB device limit: use smaller backing allocations. This resident GPUVector contract differs from GraphVectorView props.</td>
</tr>
<tr>
<td>GPUGroupStatistics, counts/sums/means/extremes/moments</td>
<td>keys and key-aligned mask; each value column may have its own boundaries</td>
<td>All group-table outputs/status, percentile probabilities</td>
<td>Auto tiled scratch above the global packed-row threshold for these statistics; each fixed-width tile and moment summary still fits a binding. Total &#x3C;=2,147,483,648. Global group table remains capacity bounded: 16-byte/group shifted-power binding gives &#x3C;=8,388,608 groups by default. Float moments may differ in last bits between tiled/packed routes; integer products keep their documented identity.</td>
</tr>
<tr>
<td>GPUGroupStatistics, median/percentile/mode/unique-count/z-score or scratchMode packed</td>
<td>Input chunks are accepted as above</td>
<td>All grouped outputs, row-domain zScores, controls/status packed</td>
<td>Exact order routes gather values into one global packed sort binding. Z-scores also retain global row scratch. Per-binding/global scratch admission can therefore bound total rows despite chunked input; scalar binding default is 33,554,432 words. Probability-result total fits a separate packed binding (&#x3C;=33,554,432 float entries by default).</td>
</tr>
<tr>
<td>GPUKeyLookup, every lookup route</td>
<td>None</td>
<td>All left/right keys, masks/values, controls and outputs</td>
<td>Full right sort/scan and distinct-value order scratch stay packed. Logical left &#x3C;=4,294,967,295, right &#x3C;=2,147,483,648; every caller/scratch binding separately fits the device. Every lookup requires rightRows+1 scalar uniqueStart scratch words: rightRows&#x3C;=33,554,431 at 128 MiB even with scalar keys. Requesting sum or mean additionally requires 2*rightRows scalar sumWords: rightRows&#x3C;=16,777,216 for that scratch binding. A packed uint32x2 key source independently has the same default 16,777,216-row source-binding ceiling.</td>
</tr>
<tr>
<td>GPUTemporalReduction, float or Int64; sorted or unsorted</td>
<td>None</td>
<td>All cellIds/timestamps/values/mask/parameters, dense slot outputs and compact occupiedSlots/status</td>
<td>Logical total rows &#x3C;=4,294,967,295; logical cellCount*bucketCount &#x3C;=4,294,967,294. These are not binding promises. Word route needs 8 bytes per time-key slot: &#x3C;=16,777,216 total slots at 128 MiB, plus row scratch. Float route permits &#x3C;=1,048,576 buckets; scalar scratch default &#x3C;=33,554,432 words. Sorted scratch includes a two-word range header: rows+2 must fit separately.</td>
</tr>
<tr>
<td>GPUValueCube</td>
<td>None</td>
<td>All cells/periods/values/mask and dense outputs</td>
<td>Logical row total &#x3C;=4,294,967,295; logical cellCount*periodCount &#x3C;=4,294,967,294. Exact accumulation scratch uses 12 bytes/bin, so &#x3C;=11,184,810 total bins at default binding, independent of source-row binding limits.</td>
</tr>
<tr>
<td>GPUCubeLayoutTranspose</td>
<td>None</td>
<td>Entire source and destination cubes</td>
<td>No global order scratch. cellCount*periodCount &#x3C;=4,294,967,295 logically and both scalar bindings fit one device binding: &#x3C;=33,554,432 total cells by default.</td>
</tr>
<tr>
<td>GPUCompositeScore, ordinary / rank / PCA</td>
<td>None</td>
<td>Full row-major indicator matrix, mask, parameters and all outputs</td>
<td>indicatorCount &#x3C;=16; rowCount<em>indicatorCount &#x3C;=4,294,967,295 logically. Every matrix/output/scratch plane is packed. Rank additionally sorts per column and requires rowCount&#x3C;=2,147,483,648, with rowCount</em>indicatorCount rank words in one binding. Ordinary/PCA scratch planes also receive independent device checks.</td>
</tr>
<tr>
<td>GPUInequality, parallel / reference</td>
<td>None</td>
<td>Full values/zoneIds/weights/mask, parameters and all zone/Lorenz outputs</td>
<td>Global row sort/scratch remains packed in both modes; total rows&#x3C;=2,147,483,648 plus binding caps. Zone statistic binding caps zones at 3,050,402 by default; knot count 2..1,025 and total zoneCount*knotCount&#x3C;=33,554,432 by default. Parallel changes zone traversal, not input chunkability.</td>
</tr>
<tr>
<td>GPUVariableStandardization, every method</td>
<td>values, mask and output with matching chunk boundaries</td>
<td>Generated reduction controls and global summaries</td>
<td>Global row scratch remains one scalar binding: max(totalRows,2)*4 bytes, so default total &#x3C;=33,554,432 despite chunkable row ports. Logical total &#x3C;=4,294,967,295.</td>
</tr>
<tr>
<td>All thirteen pair-statistics producers (listed below), including simulation/fitting variants</td>
<td>None</td>
<td>All input rows or empirical bins, parameters, random controls, public outputs and statuses packed</td>
<td>Empirical gridded point routes use getGPUPairStatisticsMaximumRowCount: min(floor(bindingBytes/12),16,777,215), default 11,184,810 points. Fit routes consume packed bin/model tables and apply their own shape/iteration limits, not this point-row limit. Simulation/permutation batches and all search/sort/fit scratch must fit separately. These producers require packed inputs.</td>
</tr>
</tbody>
</table>
<p>The thirteen packed pair producers are GPUVariogram, GPUSpatialCorrelogram, GPURipley, GPURipleyDistanceFunctions, GPUPointPatternIndices, GPUCrossVariogram, GPUSpaceTimeVariogram, GPUMarkedPointStatistics, GPUSpaceTimeKFunction, GPUSpaceTimeDiggleTest, GPURipleyEnvelope, GPUVariogramModelFit and GPUCoregionalizationFit. Each producer retains its own overflow/status contract; there is no universal overflow word. The smaller marked-statistics brute-force route is capped at 16,384 rows; Ripley-envelope simulation count &#x3C;=199 and Diggle permutation count &#x3C;=999 do not relax packed point/scratch admission.</p>
<h3 id="gpubivariateclassification"><code>GPUBivariateClassification</code></h3>
<p>Classify two columns into an n by n grid and colour each row from a bivariate palette.</p>
<p><a href="/luma-contributors/fn/bivariate-classification">View Bivariate Classification (result)</a></p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUBivariateClassification */}</p>
<p><a href="/luma-contributors/fn/bivariate-classification">View Bivariate Classification (datum)</a></p>
<p><a href="/luma-contributors/fn/bivariate-classification">View Bivariate Classification (formula)</a></p>
<p><a href="/luma-contributors/fn/bivariate-classification">View Bivariate Classification (kernel)</a></p>
<p><a href="/luma-contributors/fn/bivariate-classification">View Bivariate Classification (graph)</a></p>
<p>{/* parameters: GPUBivariateClassification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpubivariateclassification-parameters"><code>GPUBivariateClassification</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUBivariateClassification</code>.</p>
<ul>
<li>Packer: <code>getGPUBivariateClassificationParameterValues(settings)</code>, writes <code>GPU_BIVARIATE_CLASSIFICATION_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUBivariateClassificationParameterValues</code>:</p>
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
<td><code>classCountX</code></td>
<td><code>number</code></td>
<td>Active classes along X, <code>1..maximumClassCount</code>; <code>breaksX</code> holds <code>classCountX + 1</code> edges.</td>
</tr>
<tr>
<td><code>classCountY</code></td>
<td><code>number</code></td>
<td>Active classes along Y, <code>1..maximumClassCount</code>; <code>breaksY</code> holds <code>classCountY + 1</code> edges.</td>
</tr>
<tr>
<td><code>noDataColor</code> (optional)</td>
<td><code>number</code></td>
<td>Packed <code>rgba8</code> colour (<code>r | g &#x3C;&#x3C; 8 | b &#x3C;&#x3C; 16 | a &#x3C;&#x3C; 24</code>) for no-data rows. Default <code>0</code>.</td>
</tr>
<tr>
<td><code>valueByAlpha</code> (optional)</td>
<td><code>GPUBivariateValueByAlpha</code></td>
<td>Enables value-by-alpha. Omit to leave the palette alpha unchanged.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuclassbreaks"><code>GPUClassBreaks</code></h3>
<p>Compute choropleth class edges and per-class counts from a float column, with a switchable method.</p>
<p><code>getGPUClassBreaksParameterValues</code> requires <code>standardDeviationInterval</code>, <code>headTailRatio</code> and <code>boxPlotHinge</code> to be finite when encoded as float32. It validates these settings before writing to the destination array.</p>
<p><a href="/luma-contributors/fn/class-breaks">View Class Breaks (result)</a></p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUClassBreaks */}</p>
<p><a href="/luma-contributors/fn/class-breaks">View Class Breaks (datum)</a></p>
<p><a href="/luma-contributors/fn/class-breaks">View Class Breaks (formula)</a></p>
<p><a href="/luma-contributors/fn/class-breaks">View Class Breaks (kernel)</a></p>
<p><a href="/luma-contributors/fn/class-breaks">View Class Breaks (graph)</a></p>
<h4 id="quantile-only-ranks">Quantile-only ranks</h4>
<p>For columns longer than 16,777,216 logical rows, compile <code>methods: ['quantile']</code>.
The route allows up to 2,147,483,647 logical rows across chunks and up to 64 classes.
Per-chunk bindings and the command-node budget apply, and integer conversion uses packed
float32 scratch. Other method sets are capped at 16,777,216 logical rows or a smaller
method-specific limit.</p>
<p>Through 16,777,216 finite, unmasked values, the GPU uses the existing float32 rank product
with the packed probability. For <code>n</code> valid values above that threshold, inner edge <code>i</code> of
<code>k</code> classes uses the integer quotient and remainder of <code>(n - 1) * i / k</code> when the probability matches
the packer's <code>fround(i / k)</code>. A different hand-written probability uses the exact ratio
represented by its binary32 value. The quotient selects the lower observation and the
remainder determines interpolation with the next observation. Repeated observations can
produce repeated edges.</p>
<p>Hand-written probabilities must be in <code>[0, 1]</code>, including either signed zero. An invalid
inner-edge probability in a nonconstant sample produces zero classes and NaN breaks.
Above the threshold, the CPU quantile-only route selects the same ranks and interpolates in
float64 before writing the float32 edge. The GPU interpolates in float32.</p>
<h4 id="tiled-exact-natural-breaks">Tiled exact natural breaks</h4>
<p>Set <code>naturalBreaksMode: 'exact'</code> and <code>naturalBreaksExactStorage: 'divide-and-conquer'</code> on
<code>GPUClassBreaks</code> or <code>GPUClassBreaksOperation</code> at construction. Pack <code>method: 'natural-breaks'</code>
and the requested <code>classCount</code> with <code>getGPUClassBreaksParameterValues</code> as usual. For example,
the following constructor options compile only natural breaks and reserve up to 128 classes.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUClassBreaksProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exactOptions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  methods: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'natural-breaks'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumClassCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  naturalBreaksMode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exact'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  naturalBreaksExactStorage: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'divide-and-conquer'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">satisfies</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  GPUClassBreaksProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'methods'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'maximumClassCount'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'naturalBreaksMode'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'naturalBreaksExactStorage'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span></code></pre>
<p>The route accepts 1–16,384 packed source rows, including masked and missing rows. Only a graph
that explicitly compiles natural breaks alone admits a capacity above 64. An explicit
<code>GPUClassBreaksOperation.rowCount</code> outside the enabled route's range is rejected at construction.
The planner reports <code>exact-divide-and-conquer</code> and the GPU contributor and operation report
<code>fisher-jenks-tiled-exhaustive-double-single</code> in provenance. <code>CPUClassBreaksOperation</code> uses a
float64 solver.</p>
<p>The storage option names the dyadic interval summaries. An interval cost merges a suffix and a
prefix by adding their sums of squared deviations and the squared difference of their means times
<code>leftCount * rightCount / (leftCount + rightCount)</code>. Each candidate score adds that cost to the
previous layer's score. A tile evaluates up to 256 consecutive splits, then a second pass reduces
the tile winners. The search compares normalized exponents and then double-single mantissas. It
finds the global minimum for that recurrence, breaking ties by the lowest last split and applying
the same rule recursively to its prefix. Close scores can produce different cuts under native
float64 or real arithmetic. The graph computes and publishes the result on the GPU.</p>
<p>Equal values, including signed zeros, stay together and every selected finite row contributes to
the objective. The produced class count is capped by the number of distinct selected finite values.
Interior edges are the inclusive lower observations of the upper classes. Masked rows and NaNs are
omitted. Unmasked infinities contribute to end-class counts and are excluded from the objective.</p>
<p>For <code>n</code> source rows, <code>d</code> distinct selected finite values and <code>k</code> produced classes, interval
summaries require <code>O(n log n)</code> work and storage and split evaluation takes up to <code>O(k d²)</code> work.
The solver reuses a tile-winner binding of up to 16 MiB across class layers. Device binding,
workgroup and command budgets still apply. Interactive performance at the combined row and class
limits has yet to be measured.</p>
<h4 id="tiled-exact-jenks-in-the-kepler-compute-example">Tiled exact Jenks in the Kepler compute example</h4>
<p>Open the example with <code>?jenksMethod=tiled-exact</code>, or set <code>jenksMethod: 'tiled-exact'</code> on
<code>NativeStyleRuntime</code>. For a resident Jenks color scale, the host reads the source or selection
in chunks and packs valid, finite Float32 observations in the column's units. The worker uses
<code>GPUClassBreaks</code> with only <code>natural-breaks</code> compiled, <code>naturalBreaksMode: 'exact'</code>, and
<code>naturalBreaksExactStorage: 'divide-and-conquer'</code>. A request can hold up to 16,384 packed values
and ask for 1–128 classes, subject to device limits and the session memory budget. Resident
Kepler palettes take 1–63 colors.</p>
<p>The worker returns strictly increasing interior thresholds. Each is the inclusive lower bound
of an upper class and can equal the maximum observation if it starts the final class. Equal
observations stay together, and the number of distinct values caps the number of classes. An
empty population returns zero thresholds. The resident style uses one palette color per
published interval and assigns values equal to a threshold to the upper interval.</p>
<p>The host takes the source ID, revision and Arrow columns from the typed dataset snapshot. The
returned controls carry the source, column, requested class count and selection revision when
applicable. Tiled controls identify the objective as
<code>fisher-jenks-tiled-exhaustive-double-single</code>. The search compares every eligible split and
prefers the lower last split on a score tie. Float64 scoring can produce different thresholds
when it rounds close scores differently.</p>
<p>The default <code>native</code> method uses Kepler's pinned seeded search, preserves its repeated
thresholds and uses its CPU fallback when browser workers are unavailable. Tiled exact needs
a dedicated module worker with WebGPU for nonempty requests. Worker creation or GPU execution
failures surface as errors.</p>
<p>The example-local <code>computeJenksBreaksInWorker</code> borrows and snapshots tiled inputs by default.
The native browser client transfers a whole <code>ArrayBuffer</code> by default. Set <code>transferValues: false</code>
to borrow or <code>transferValues: true</code> to offer ownership. Partial views and shared backing buffers
are copied, and the native CPU fallback snapshots its input. The style host transfers its own
freshly packed buffer.</p>
<p>Masked requests become eligible once the host acknowledges submission for the encoded scope.
The reader aligns values, validity and mask by logical row across different chunk boundaries,
decodes physical byte strides and checks the generation before and after each chunk read. It
discards stale results. Obsolete requests are invalidated even while replacement columns or
geometry are being prepared. Column-only editor lookup returns thresholds when the matching
derived requests have completed and agree on the controls.</p>
<p>The host reserves GPU scratch before dispatch for the planned class-breaks graph, sort and scan,
worker buffers and staging readback. On cooperative cancellation, the tiled worker waits for
submitted GPU work and destroys its resources before sending its terminal acknowledgement. The
host keeps the GPU reservation through that acknowledgement and retains borrowed source buffers
until pending reads settle. Native worker cancellation can terminate the worker immediately.</p>
<p>{/* parameters: GPUClassBreaks generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuclassbreaks-parameters"><code>GPUClassBreaks</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUClassBreaks</code>.</p>
<ul>
<li>Packer: <code>getGPUClassBreaksParameterValues(settings, maximumClassCount)</code>, writes <code>getGPUClassBreaksParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>maximumClassCount</code> (<code>number</code>): Compile-time class capacity of the contributor.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUClassBreaksParameterValues</code>:</p>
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
<td><code>method</code></td>
<td><code>GPUClassBreaksMethod</code></td>
<td>Classification method. It must be one of the contributor's compiled <code>methods</code>.</td>
</tr>
<tr>
<td><code>classCount</code> (optional)</td>
<td><code>number</code></td>
<td>Requested class count <code>k</code>. Ignored by <code>'box-plot'</code> (always 6) and <code>'custom'</code> (one less than the number of edges). For <code>'head-tail'</code> and <code>'maximum-breaks'</code> it is an upper bound: fewer classes are produced when the data runs out of heads or distinct gaps.</td>
</tr>
<tr>
<td><code>standardDeviationInterval</code> (optional)</td>
<td><code>number</code></td>
<td><code>'standard-deviation'</code>: width of one class in standard deviations. Default 1.</td>
</tr>
<tr>
<td><code>headTailRatio</code> (optional)</td>
<td><code>number</code></td>
<td><code>'head-tail'</code>: largest head fraction that keeps splitting. Default 0.4 (Jiang's 40% rule). Use 1 for mapclassify's rule, which splits until a head has a single distinct value.</td>
</tr>
<tr>
<td><code>boxPlotHinge</code> (optional)</td>
<td><code>number</code></td>
<td><code>'box-plot'</code>: whisker length in interquartile ranges. Default 1.5.</td>
</tr>
<tr>
<td><code>customEdges</code> (optional)</td>
<td><code>ArrayLike&#x3C;number></code></td>
<td><code>'custom'</code>: ascending class edges <code>e[0..k]</code>, at most <code>maximumClassCount + 1</code> of them.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuscalarscale"><code>GPUScalarScale</code></h3>
<p>Map prepared numeric columns to rendering attributes such as radius, width, and height using
replayable linear, signed square-root, same-sign logarithmic, native fixed, and categorical
point scales. The mapping preserves source chunks and runs without source readback.</p>
<p>The optional input row filter <code>mask</code> has one <code>uint32</code> entry per source row. Nonzero keeps the
row. A masked row, nonfinite input, unknown category, or unsupported log input writes <code>nullValue</code>
with <code>output.validity</code> set to zero when that output is supplied. Construction errors start with
the contributor ID and name the failed limit, as in <code>scalar-scale mask must hold exactly one entry per source row</code>.</p>
<p>Numeric mapping interpolates between range endpoints and can extrapolate beyond them. Large
transformed coordinates are rescaled by an exact power of two before forming the normalization
differences. This preserves adjacent large float32 linear endpoints and keeps spans such as
<code>[-2^127, 2^127]</code> usable. Construction captures the input and output view bindings. The contents
of those borrowed views can change between submissions.</p>
<p>Prepare scalar controls with matching formats and separate live counts from allocation:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareGPUScalarScaleControls} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> domain</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [[], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> controls</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGPUScalarScaleControls</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({scale: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'point'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, domain});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> domainAllocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(controls.minimumDomainCapacity); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// capacity 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  domainAllocation.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(controls.domain); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// upload only this live prefix</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maximumDomainCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> controls.minimumDomainCapacity; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GPUScalarScale allocation prop</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> domainCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> controls.counts.domainCount; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 0 or 1, already packed in parameters</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Domain view: format controls.formats.domain, length maximumDomainCount.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Range view: format controls.formats.range, length controls.counts.rangeCount (2).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Parameters: format controls.formats.parameters, length controls.counts.parameterCount (4).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Upload controls.range and controls.parameters; all three formats are 'float32'.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><code>minimumDomainCapacity</code> is at least two even for empty and singleton point domains. Use it as
<code>maximumDomainCount</code> for a minimal instance, retain <code>counts.domainCount</code> as the live count and
write the returned parameters unchanged. Allocating capacity two does not invent two categories.</p>
<p><a href="/luma-contributors/fn/scalar-scale">View Scalar Scale (result)</a></p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUScalarScale */}</p>
<p><a href="/luma-contributors/fn/scalar-scale">View Scalar Scale (datum)</a></p>
<p><a href="/luma-contributors/fn/scalar-scale">View Scalar Scale (formula)</a></p>
<p><a href="/luma-contributors/fn/scalar-scale">View Scalar Scale (kernel)</a></p>
<p><a href="/luma-contributors/fn/scalar-scale">View Scalar Scale (graph)</a></p>
<p>{/* parameters: GPUScalarScale generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuscalarscale-parameters"><code>GPUScalarScale</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUScalarScale</code>.</p>
<ul>
<li>Packer: <code>getGPUScalarScaleParameterValues(settings)</code>, writes <code>GPU_SCALAR_SCALE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUScalarScaleParameterValues</code>:</p>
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
<td><code>scale</code></td>
<td><code>'linear' | 'point' | 'sqrt' | 'log' | 'identity'</code></td>
<td>Selects linear, square-root, logarithmic, identity or point-domain mapping.</td>
</tr>
<tr>
<td><code>domainCount</code></td>
<td><code>number</code></td>
<td>Numeric modes require exactly two entries. Point accepts zero through the capacity.</td>
</tr>
<tr>
<td><code>nullValue</code> (optional)</td>
<td><code>number</code></td>
<td>A finite value written for nulls, unknown categories and invalid numerical results.</td>
</tr>
<tr>
<td><code>invert</code> (optional)</td>
<td><code>boolean</code></td>
<td>Reverse the GPU domain as the output range of the native fixed (identity) scale only.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpucolorscale"><code>GPUColorScale</code></h3>
<p>Map a float column to packed rgba8 colours and palette classes with a threshold, step or continuous scale.</p>
<p>Continuous domains may ascend or descend. <code>extrapolate: true</code> extends the first and last
palette segments, matching native RGB interpolation with saturated output bytes; class indices
remain clamped. <code>clamp: true</code> takes precedence. The existing default (<code>clamp: false</code>, no
extrapolation) continues to mark out-of-domain rows as no-data. Signed square-root and power
transforms preserve negative values. <code>symlog</code> evaluates <code>sign(x) * log(1 + |x|)</code> in float32, so
stops in very small or nearly equal domains (for example <code>[0, 2^-26]</code>) can round to the same
transformed value; every input then maps to the ramp midpoint. Use a linear scale for such
domains. Continuous and
quantize normalization rescale large finite coordinates by an exact power of two before
subtraction to keep the span and its reciprocal representable.</p>
<p><code>logMode: 'domain-sign'</code> selects <code>log(x)</code> for a positive domain or <code>-log(-x)</code> for a negative
domain. Use finite, nonzero, same-sign domain stops. Zero or wrong-sign inputs are no-data,
except that a constant valid domain maps every finite input to its midpoint. Native log and
extrapolation reject nonfinite input or normalized values; masks still represent nulls, with
transparent no-data by default. Omitting <code>logMode</code> preserves the existing positive <code>logFloor</code>
behavior. These options reuse the nine-word parameter buffer, so changing them needs no
recompilation. Float32 RGB interpolation can differ from a double-precision reference by one
byte per channel; subnormal arithmetic is outside that parity contract.</p>
<p><a href="/luma-contributors/fn/color-scale">View Color Scale (result)</a></p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUColorScale */}</p>
<p><a href="/luma-contributors/fn/color-scale">View Color Scale (datum)</a></p>
<p><a href="/luma-contributors/fn/color-scale">View Color Scale (formula)</a></p>
<p><a href="/luma-contributors/fn/color-scale">View Color Scale (kernel)</a></p>
<p><a href="/luma-contributors/fn/color-scale">View Color Scale (graph)</a></p>
<p>{/* parameters: GPUColorScale generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpucolorscale-parameters"><code>GPUColorScale</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUColorScale</code>.</p>
<ul>
<li>Packer: <code>getGPUColorScaleParameterValues(settings)</code>, writes <code>GPU_COLOR_SCALE_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
<li>Packer: <code>getGPUColorScaleParameterValues(settings)</code>, writes <code>GPU_COLOR_SCALE_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUColorScaleParameterValues(settings)</code> for <code>GPUColorScaleSettings</code>:</p>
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
<td><code>scale</code></td>
<td><code>'linear' | 'quantile' | 'sqrt' | 'pow' | 'log' | 'symlog' | 'quantize' | 'threshold' | 'ordinal'</code></td>
<td>Scale type.</td>
</tr>
<tr>
<td><code>domainCount</code></td>
<td><code>number</code></td>
<td>Number of active domain entries, <code>1..maximumDomainCount</code>. A resident <code>classCount</code> view supplies a class count <code>k</code> and takes precedence with <code>k + 1</code> edges.</td>
</tr>
<tr>
<td><code>paletteCount</code></td>
<td><code>number</code></td>
<td>Number of active palette entries, <code>1..maximumPaletteCount</code>.</td>
</tr>
<tr>
<td><code>interpolation</code> (optional)</td>
<td><code>GPUColorScaleInterpolation</code></td>
<td><code>'step'</code> picks <code>palette[class]</code> exactly; <code>'linear'</code> blends adjacent entries per channel. Default <code>'step'</code>.</td>
</tr>
<tr>
<td><code>clamp</code> (optional)</td>
<td><code>boolean</code></td>
<td>Clamp out-of-domain values to the first or last colour instead of no-data. Default <code>false</code>.</td>
</tr>
<tr>
<td><code>extrapolate</code> (optional)</td>
<td><code>boolean</code></td>
<td>Extrapolate continuous scales along the first/last palette segment, saturating color bytes. Default false; clamp true takes precedence. Ignored by discrete scales.</td>
</tr>
<tr>
<td><code>logMode</code> (optional)</td>
<td><code>'positive-floor' | 'domain-sign'</code></td>
<td>Log transform: legacy positive floor (default), or native same-sign positive/negative domain. Native mode ignores logFloor and requires finite nonzero same-sign domain stops.</td>
</tr>
<tr>
<td><code>noDataColor</code> (optional)</td>
<td><code>number</code></td>
<td>Packed <code>rgba8</code> colour (<code>r | g &#x3C;&#x3C; 8 | b &#x3C;&#x3C; 16 | a &#x3C;&#x3C; 24</code>) for no-data rows. Default <code>0</code>.</td>
</tr>
<tr>
<td><code>logFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Value that replaces <code>v &#x3C;= 0</code> (and non-positive domain entries) on the <code>log</code> scale, as kepler does with a small positive floor. <code>NaN</code> treats such rows as no-data. Default <code>1e-5</code>.</td>
</tr>
<tr>
<td><code>exponent</code> (optional)</td>
<td><code>number</code></td>
<td>Exponent of the <code>pow</code> scale. Default <code>1</code>.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUColorScaleParameterValues(settings)</code> for <code>GPUColorScaleResidentThresholdSettings</code>:</p>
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
<td><code>paletteCount</code></td>
<td><code>number</code></td>
<td>Number of active palette entries, <code>1..maximumPaletteCount</code>.</td>
</tr>
<tr>
<td><code>interpolation</code> (optional)</td>
<td><code>GPUColorScaleInterpolation</code></td>
<td><code>'step'</code> picks <code>palette[class]</code> exactly; <code>'linear'</code> blends adjacent entries per channel. Default <code>'step'</code>.</td>
</tr>
<tr>
<td><code>clamp</code> (optional)</td>
<td><code>boolean</code></td>
<td>Clamp out-of-domain values to the first or last colour instead of no-data. Default <code>false</code>.</td>
</tr>
<tr>
<td><code>extrapolate</code> (optional)</td>
<td><code>boolean</code></td>
<td>Extrapolate continuous scales along the first/last palette segment, saturating color bytes. Default false; clamp true takes precedence. Ignored by discrete scales.</td>
</tr>
<tr>
<td><code>logMode</code> (optional)</td>
<td><code>'positive-floor' | 'domain-sign'</code></td>
<td>Log transform: legacy positive floor (default), or native same-sign positive/negative domain. Native mode ignores logFloor and requires finite nonzero same-sign domain stops.</td>
</tr>
<tr>
<td><code>noDataColor</code> (optional)</td>
<td><code>number</code></td>
<td>Packed <code>rgba8</code> colour (<code>r | g &#x3C;&#x3C; 8 | b &#x3C;&#x3C; 16 | a &#x3C;&#x3C; 24</code>) for no-data rows. Default <code>0</code>.</td>
</tr>
<tr>
<td><code>logFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Value that replaces <code>v &#x3C;= 0</code> (and non-positive domain entries) on the <code>log</code> scale, as kepler does with a small positive floor. <code>NaN</code> treats such rows as no-data. Default <code>1e-5</code>.</td>
</tr>
<tr>
<td><code>exponent</code> (optional)</td>
<td><code>number</code></td>
<td>Exponent of the <code>pow</code> scale. Default <code>1</code>.</td>
</tr>
<tr>
<td><code>scale</code></td>
<td><code>'threshold'</code></td>
<td>Selects threshold lookup, which derives <code>k + 1</code> edges from a positive class count <code>k</code> in the GPU <code>classCount</code> view.</td>
</tr>
<tr>
<td><code>domainCount</code> (optional)</td>
<td><code>never</code></td>
<td>Forbidden for this settings branch.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpucolumnquantiles"><code>GPUColumnQuantiles</code></h3>
<p>Select exact quantiles of a float column and a percentile-range row mask, from column to quantile values.</p>
<p><a href="/luma-contributors/fn/column-quantiles">View Column Quantiles (result)</a></p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUColumnQuantiles */}</p>
<p><a href="/luma-contributors/fn/column-quantiles">View Column Quantiles (datum)</a></p>
<p><a href="/luma-contributors/fn/column-quantiles">View Column Quantiles (formula)</a></p>
<p><a href="/luma-contributors/fn/column-quantiles">View Column Quantiles (kernel)</a></p>
<p><a href="/luma-contributors/fn/column-quantiles">View Column Quantiles (graph)</a></p>
<h4 id="percentile-filter-ranks">Percentile filter ranks</h4>
<p>For <code>n > 0</code> finite, unmasked values in ascending order, <code>filterRange: [lower, upper]</code>
selects observations at ranks <code>floor(n * lower)</code> and <code>ceil(n * upper) - 1</code>. Both ranks
are clamped to <code>[0, n - 1]</code>. The observed values form <code>filterBounds</code>. The <code>outputMask</code>
includes every valid row between those values, including ties at either bound. With no
valid rows, the bounds are NaN and the mask is all zero. For <code>[0, 10, 20, 30]</code>, a lower
endpoint of 49% selects rank 1 and includes 10.</p>
<p>The endpoints come from the existing packed float32 <code>filterRange</code> controls and are
clamped to <code>[0, 1]</code>. NaN endpoints default to 0 for the lower bound and 1 for the upper
bound. With <code>rationalProbabilities</code>, both filter outputs are available through 2,147,483,647
logical rows, subject to binding and command-node limits. The GPU and CPU use exact
integer arithmetic on the packed binary32 endpoints above 16,777,216 valid rows. Through
that valid-count threshold the products round to float32, preserving the ordinary masks
and bounds. With float32 probabilities alone, GPU admission is capped at 16,777,216
logical rows. The float-only CPU route uses float64 products above the valid-count threshold.</p>
<p>{/* parameters: GPUColumnQuantiles generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpucolumnquantiles-parameters"><code>GPUColumnQuantiles</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUColumnQuantiles</code>.</p>
<ul>
<li>Packer: <code>getGPUColumnQuantilesParameterValues(settings)</code>, writes <code>getGPUColumnQuantilesParameterLength(...)</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUColumnQuantilesParameterValues</code>:</p>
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
<td><code>quantiles</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>Probabilities in <code>[0, 1]</code>; others (and NaN) produce a NaN quantile.</td>
</tr>
<tr>
<td><code>interpolation</code> (optional)</td>
<td><code>GPUColumnQuantileInterpolation</code></td>
<td>Defaults to <code>'linear'</code>.</td>
</tr>
<tr>
<td><code>filterRange</code> (optional)</td>
<td><code>[number, number]</code></td>
<td>Percentile filter as fractions <code>[lower, upper]</code> in <code>[0, 1]</code>. Defaults to <code>[0, 1]</code>.</td>
</tr>
<tr>
<td><code>quantileCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of probability slots. Defaults to <code>quantiles.length</code>. Unused slots become NaN.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpucolumnprofile"><code>GPUColumnProfile</code></h2>
<p>Columns and the optional mask must be packed views. The logical row limit is 4,294,967,295,
further limited by each storage binding. Counts are uint32; float32 statistical fields remain rounded.</p>
<p>Profile several columns at once: counts, nulls, extent, moments, histogram and distinct estimate.</p>
<p><a href="/luma-contributors/fn/column-profile">View Column Profile (result)</a></p>
<p>A dataset statistics panel (kepler.gl / Foursquare Studio field summaries) for several columns of
one table, recomputed on the GPU every frame so it follows filters and brushes without readback
of the rows.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUColumnProfile, getGPUColumnProfileParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vendorCodes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> domainParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> histograms</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hyperLogLogRegisters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topCategories</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topCategoryCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUColumnProfile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  columns: [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {values: fare}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32, numeric</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {values: vendorCodes, kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'category'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, categoryCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32 dictionary codes</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32, shared by every column</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: domainParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional histogram domains</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  histogramBinCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  hyperLogLogPrecision: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 2^12 registers per column</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topCategoryCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {statistics, counts, histograms, hyperLogLogRegisters, topCategories, topCategoryCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">domainParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUColumnProfileParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]])); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// NaN = auto</span></span></code></pre>
<ul>
<li><code>statistics</code> holds <code>GPU_COLUMN_PROFILE_STATISTIC_COUNT</code> (11) floats per column, indexed by
<code>GPU_COLUMN_PROFILE_STATISTIC</code>: count, nullCount, minimum, maximum, sum, mean, variance
(population), sampleVariance, standardDeviation, distinctEstimate, overflowCount. <code>counts</code>
holds the exact <code>uint32</code> count and null count per column.</li>
<li>NaN (numeric) or <code>0xffffffff</code> (category) rows are nulls. ±Infinity counts toward count, minimum
and maximum but is excluded from the moments. With no rows, the float statistics are NaN and the
distinct estimate is 0. Category columns report their smallest and largest code and NaN moments.</li>
<li>Moments are a fixed-order two-level Chan/Welford reduction (workgroup trees, then one
fixed-order merge), with no float atomics: bitwise identical across runs and stable for large
offsets (values near 1e6 with a spread of 100).
Very small and very large finite values use power-of-two units for the centered moments.
Standard deviation is computed before converting back to the original units, so it can
remain representable even when the published variance rounds to zero or infinity.</li>
<li>Histograms: equal-width bins over a per-frame <code>[minimum, maximum]</code> per column (a
<code>GPUColumnProfileDomain</code>: a pair or <code>{minimum, maximum}</code>), or the frame's finite minimum and
maximum when a bound is NaN; the last bin includes the maximum and values outside are not counted.
Bin assignment has the convention of the official <code>GPUHistogram</code>,
<code>min(floor((v - minimum) / (maximum - minimum) * bins), bins - 1)</code>, so a value on a bin edge is
in the upper bin for every bin count (-0.875 is in bin 5 of 30 over <code>[-3.5, 12.25]</code>). The bin
is decided by correctly rounded float32 products
(<code>k * range &#x3C;= (v - minimum) * bins &#x3C; (k + 1) * range</code>), not by one division, so it is identical
on every adapter. Category columns get per-code counts in their first bins.</li>
<li>Distinct count: HyperLogLog over a murmur3 <code>fmix32</code> hash of the value bits (<code>-0</code> folded to
<code>+0</code>) with <code>atomicMax</code> registers and linear-counting small-range correction. Registers are
exact, and the estimate is within about <code>1.04 / sqrt(2^p)</code> relative error.</li>
<li>Top categories: exact per-code counts with <code>uint32</code> atomics, then the top <code>topCategoryCount</code>
ordered by count (descending) and code (ascending). Codes at or above <code>categoryCount</code> are
counted in <code>overflowCount</code>.</li>
<li>At most 16 columns and 4,294,967,295 logical rows (within device limits), and at most <code>getGPUColumnProfileMaximumCategoryTotal(device)</code> (2^25 on a default device)
<code>categoryCount</code> summed over the category columns (one 4-byte slot per category in a 128 MiB binding).
Inputs must be single packed views. The per-column kernels read
the current column from a GPU cursor word, so the pipeline count does not grow with the column
count.</li>
</ul>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUColumnProfile */}</p>
<p><a href="/luma-contributors/fn/column-profile">View Column Profile (datum)</a></p>
<p><a href="/luma-contributors/fn/column-profile">View Column Profile (formula)</a></p>
<p><a href="/luma-contributors/fn/column-profile">View Column Profile (kernel)</a></p>
<p><a href="/luma-contributors/fn/column-profile">View Column Profile (graph)</a></p>
<p>{/* parameters: GPUColumnProfile generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucolumnprofile-parameters"><code>GPUColumnProfile</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUColumnProfile</code>.</p>
<ul>
<li>Packer: <code>getGPUColumnProfileParameterValues(domains, columnCount?)</code>, writes <code>getGPUColumnProfileParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>domains</code> (<code>readonly (GPUColumnProfileDomain | undefined)[]</code>): One entry per column, <code>undefined</code> for fully automatic.</li>
<li><code>columnCount</code> (<code>number</code>): Number of columns. Defaults to <code>domains.length</code>.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpugroupstatistics"><code>GPUGroupStatistics</code></h2>
<p>Reducible statistics use tiled scratch controlled by scratchTileSize. Compact tiled padded rows are
at most 4,294,967,295; packed output and exact order-statistic scratch remain device-binding
bounded.</p>
<p>Groups rows by a key and computes count, mean, variance and median of a value column per group, ascending by key.</p>
<p><a href="/luma-contributors/fn/group-statistics">View Group Statistics (result)</a></p>
<p>Groups rows by a 32- or 64-bit key and computes kepler-style statistics per group and value column on the GPU: count, sum, mean, minimum, maximum, variance, standard deviation, skewness, kurtosis, median, percentiles, mode, unique count and a per-row group z-score. Use it for "aggregate this column by that key" panels, choropleth values keyed by a region id or an H3 or Quadbin cell, and per-group outlier styling.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGroupStatistics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> keys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">"uint32x2"</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> "uint32"</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> variance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> median</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantiles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> modes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zScores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> groupKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">"uint32x2"</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> "uint32"</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> groupCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fractions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fractions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    keys, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32, or uint32x2 (low, high) words; all-ones is "no key"</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    columns: [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 per row; non-finite rows are excluded for this column only</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'variance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'median'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'percentiles'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mode'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zScore'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        output: {validCount, mean, variance, median, quantiles, modes, zScores}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    ],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    variance: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sample'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// or 'population'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    probabilities: fractions.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {keys: groupKeys, rowCount: groupCounts, status: {count, overflow, requiredCount}} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GPUGroupStatisticsOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">fractions.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<p>Canonical grouped input <code>probabilities</code> is in <strong>fractions [0,1]</strong> and output <code>quantiles</code> holds
values in the measure's units. Request the <code>'percentiles'</code> statistic and bind <code>output.quantiles</code>.
Network travel-time percentiles use <strong>percent (0,100]</strong>; raster percentiles use <strong>percent [0,100]</strong>: <code>.95 ↔ 95</code>.
For travel times <code>[5,90]</code>, the network nearest-rank 95th percentile is 90;
accidentally requesting <code>.95</code> percent yields 5, not the 95th percentile.</p>
<p>Keep <strong>key eligibility</strong> independent of each measure's validity. For one key repeated three times,
use a key mask <code>[1,1,1]</code>, x validity <code>[0,1,1]</code> and y validity <code>[1,0,1]</code>:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareArrowMeasureColumnsForGPUAnalytics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  x: arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  y: arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">())</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> measures</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareArrowMeasureColumnsForGPUAnalytics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(table, [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'x'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'y'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// measures['x'].chunks contains [NaN, 0, 2]; measures['y'].chunks contains [12, NaN, 4].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Each measure also returns its own source-aligned validity chunks.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// COUNT(*) = 3; COUNT(x) = 2; AVG(x) = (0+2)/2 = 1; AVG(y) = (12+4)/2 = 8.</span></span></code></pre>
<p>Upload these owned float chunks once and pass them as separate <code>columns[].values</code>; nulls become
NaN while real zeros remain zero. Do not intersect the validity masks: that would leave only the
last row. Float measures inherit source units; Float64 needs an explicit precision policy.</p>
<p><code>prepareArrowMeasureColumnsForGPUAnalytics</code> accepts Float16, Float32 and Float64 measures,
including dictionary columns of those float types with <code>extendedNumericTypes: true</code>. Integer
measures are unsupported. See <a href="/luma-contributors/docs/api/reused-analysis-preparation#numeric-dictionaries-and-fixed-size-vectors">numeric dictionary preparation</a>.
For lookup, use the same prepared chunks as aggregate columns: <code>count</code> without a column counts
three matching rows, <code>count</code> with x counts two, and separate means yield 1 and 8. A first-row
gather of x is still missing. Preserve that NaN (or gather its validity alongside it), and combine
<code>matched</code> with per-measure finite/valid flags before a downstream fit; <code>matched</code> alone says only
that the key exists.</p>
<ul>
<li>
<p>Output groups are ascending by key, capacity is <code>output.keys.length</code>, at most <code>getGPUGroupStatisticsMaximumGroupCount(device)</code> (2^23 on a default device; the 16-byte moment sums per group fit one 128 MiB binding) and, with <code>probabilities</code>, <code>capacity * P</code> at most <code>getGPUGroupStatisticsMaximumPercentileTotal(device)</code> (2^25 on a default device). When more groups exist, the smallest keys are kept, <code>status.overflow</code> is 1 and <code>status.requiredCount</code> is the unclamped number. Tail rows hold the all-ones key, count 0, sums 0 and NaN for every other float statistic.</p>
</li>
<li>
<p><code>output.rowCount</code> counts admitted rows (mask set, key valid). Each column uses <code>validCount</code> for its finite values. Zero to four columns; each column lists the statistics it needs (a compile-time set) and supplies exactly the matching output views: <code>validCount</code>, <code>fixedPointSum</code> (signed 64-bit fixed point, <code>uint32x2</code>, the sum of <code>roundHalfEven(value * sumScale)</code>, default scale 65536: each value is rounded to <code>1 / sumScale</code> first) and/or <code>sum</code> (the sum of the values themselves as float32, from a 96-bit fixed-point accumulator whose unit follows the largest value of the column; it does not depend on <code>sumScale</code>) for <code>sum</code>, <code>mean</code>, <code>minimum</code>, <code>maximum</code>, <code>variance</code>, <code>standardDeviation</code>, <code>skewness</code>, <code>kurtosis</code>, <code>median</code>, <code>quantiles</code> (<code>capacity * P</code>, group-major), <code>modes</code>, <code>uniqueCount</code>, and <code>zScores</code> (one row per source row).</p>
</li>
<li>
<p>Optional <code>columns[i].output.status.sumOverflow</code> is one <code>uint32</code> word and requires <code>fixedPointSum</code>. It reports
caller-scale row clamping or a final signed-64-bit total outside its range for retained groups,
independently of compact capacity overflow. The <code>fixedPointSum</code> words retain their clamp/wrap semantics;
float <code>sum</code> and <code>mean</code> are independent. Requesting the flag adds parallel guarded reductions.</p>
</li>
<li>
<p>Construction captures supported fields in the table and column output records and their
status records. When columns share a record with the same supported field list, construction
reuses the first values for alias checks and checks the live descriptors again without
rerunning the getters. Rejection names the field if a descriptor-visible change would leave a
GPU destination unbound. Unsupported accessor bodies stay unread.</p>
</li>
<li>
<p>Exactness: counts, the fixed-point <code>fixedPointSum</code> words, minimum, maximum, median, percentiles, mode and unique counts are bit-identical to a CPU reference. <code>sum</code> rounds the accumulated quantized integer total once to float32; shared-scale quantization can lose small values across keys (see below). <code>mean</code> divides the fixed-point total by the exact integer finite count before rounding to float32 (a few float32 units in the last place), independently of the published <code>sum</code>: values 1.0e-4, 1.2e-4, 1.4e-4 have mean 1.2e-4. When the sum is past the float32 range, <code>sum</code> is infinite but <code>mean</code> is taken from the exact accumulator and stays finite (four values of 1e38 have mean 1e38). A value keeps all its bits in the sum while its magnitude is at least <code>max * 2^(h - 71)</code>, where <code>max</code> is the largest value of the column in a kept group and <code>h</code> the bit length of the row count. Percentiles use the numpy <code>linear</code> rule (<code>h = (n - 1) p</code>, <code>lo + (hi - lo) * (h - floor h)</code> in f32) and the order-statistic policy shared with <code>GPUColumnQuantiles</code>, with <code>p</code> read per frame; a fraction that is NaN or outside [0, 1] gives NaN (it is no longer clamped). Mode is the longest run of equal values (ties: smallest value). <code>-0</code> is treated as <code>+0</code>; NaN and infinities are excluded.</p>
</li>
<li>
<p>Percentiles at <code>p = 0</code> and <code>p = 1</code> read the smallest and largest finite values by integer index,
including for groups above float32 integer precision. Interior probabilities use float32 ranks.</p>
</li>
<li>
<p>Shared-scale precision (also used by <a href="#gpukeylookup">key lookups</a> and <a href="#gpuvaluecube">value cubes</a>):
with row-count bit length <code>h</code> and maximum binary exponent <code>E</code>, the shared unit is
<code>2^(E + 1 + h - 95)</code>. Each term rounds to the nearest unit; the total error is at most
<code>n / 2</code> units before float32 publication. Values at least <code>maxMagnitude * 2^(h - 71)</code>
retain all 24 significand bits. This is a cross-key bound, not an exact-real-sum guarantee.
For left keys <code>[1]</code>, right keys <code>[1,2]</code>, values <code>[1,2**100]</code>, <code>h=2</code> gives unit 256:
the matched singleton 1 rounds to zero, even though the huge right key never matches.
Group and cube bins can suffer the same cross-key loss. When independent small-group accuracy
is required, set <code>scaleMode: 'per-group'</code> for group statistics or key lookups, or
<code>scaleMode: 'per-bin'</code> for value cubes. The default is <code>'shared'</code>. Local scales isolate
unrelated keys' maxima and derive headroom from each group's or bin's <strong>local finite count</strong>,
rather than the full column count; each route retains its quantization bound.
Means divide the accumulated integer total by a separate exact integer count, independently
of rounded <code>sum</code>; identical finite maxima have finite means even if <code>sum</code>
overflows. Empty means are NaN. Quantization loss still affects the mean.</p>
</li>
<li>
<p>Moments are corrected two-pass: <code>d = v - mean</code> is summed in a fixed order (a binary tree over sorted row blocks), so a second encode is bitwise identical. The signed first and third powers are scaled by a power of two chosen from each group's extremes before reduction and restored afterwards, preventing same-sign branches from overflowing before opposite signs cancel. Values with binary exponent at most 30 use no scaling. Even powers retain their float32 range limits. Each level merges only the group crossing each block midpoint; the work is O(rows), the depth is O(log rows), and a dominant group spreads across workgroups. The four power sums use separate scalar scratch bindings (16 bytes per input row in total); each binding must fit the device storage limit. The row count is also bounded by the published sort maximum of 2^31. <code>estimatedCommandNodeCount</code> includes the merge levels and conservative allowances for published sorts, scans and gathers, checked against the shared command-node budget. Central moments about the true mean come from the shifted power sums. Oracle specs require relative tolerances of 1e-6 for means, 2e-5 for variance, and 1e-4 for skewness, kurtosis and z-scores, with small absolute tolerances near zero. Skewness is Fisher-Pearson <code>g1</code>, kurtosis is excess <code>g2</code>; both are NaN for constant groups, a group whose variance is under 2^-19 of its shifted sum of squares is treated as constant (the shift mean is rounded to float32). Sample variance of one value is NaN; the z-score is <code>(v - mean) / sd</code> with the same corrected mean the variance uses, and is 0 when the deviation is 0 or a sample group has one value, NaN for masked, invalid-key, non-finite or capacity-dropped rows.</p>
</li>
<li>
<p>Dense mode: <code>keyCount</code> (compile-time) requires <code>uint32</code> keys in <code>[0, keyCount)</code>. <code>output.keys.length</code> and every per-group output hold exactly <code>keyCount</code> rows, and row <code>k</code> is key <code>k</code> (<code>output.keys[k] = k</code>, <code>output.status.count</code> and <code>status.requiredCount</code> are <code>keyCount</code>, <code>status.overflow</code> is 0). Keys with no rows keep a row: <code>rowCount</code>, <code>validCount</code>, <code>fixedPointSum</code>, <code>sum</code> and <code>uniqueCount</code> are 0, and NaN for mean, minimum, maximum, variance, standard deviation, skewness, kurtosis, median, percentiles and mode. Keys outside the range and the reserved all-ones key are skipped like masked rows and are not reported as overflow. It costs one binary search per key instead of a group scan, and suits region IDs or other small dense key spaces (the choropleth recipe uses it so empty polygons keep a row). The default compact table of occupied keys is unchanged.</p>
</li>
<li>
<p>Cost: one stable key sort (two 32-bit radix sorts for 64-bit keys); each column that asks for median, percentiles, mode or unique count adds a value sort plus a key re-sort. Chunked reducible inputs use fixed tile scratch; exact order statistics still require device-bound packed scratch. Approximate distinct counts (HyperLogLog) are not included.</p>
</li>
</ul>
<h3 id="reading-signed-sums">Reading signed sums</h3>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {decodeGPUGroupSum} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffff0000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">scaledInteger</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUGroupSum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(words, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65536</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// scaledInteger === -65536n; value === -1 (the source measure's units).</span></span></code></pre>
<p>Each <code>fixedPointSum</code> row is a signed two's-complement 64-bit integer in low/high word order.
Pass the producer's <code>sumScale</code>; the decoder rounds the <strong>exact integer/scale quotient once</strong>
to binary64, ties to even. This can differ from rounding the bigint to Number before dividing:
<code>scaledInteger = 36028797018963969n</code>, scale 3 gives <code>12009599006321324</code>, while
<code>Number(scaledInteger) / 3</code> gives <code>12009599006321322</code>. The bigint retains every integer bit.
The decoder accepts <code>Uint32Array</code>, byte-offset <code>Uint8Array</code> and <code>ArrayBuffer</code> readbacks and rejects
partial pairs or missing rows. Inspect the optional one-word <code>sumOverflow</code> companion before
using a clamped/wrapped total: the per-row scaled limit is <code>±(2**62 - 2**38)</code>
(<code>4611685743549480960n</code> in magnitude), separately from the final signed-64 total wrap.
For example, one <code>2**46</code> at scale 65536 clamps to <code>4611685743549480960n</code>, even though
its mathematical scaled value <code>2**62</code> fits signed int64. The final total wraps to signed 64 bits. This numeric loss is independent of compact capacity overflow.
Floating <code>sum</code> uses a separate adaptive accumulator and is not decoded with <code>sumScale</code>.
<a href="#gpukeylookup">Key lookup sums</a> and <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells">cell-table sums</a>
use the same signed low/high representation.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPUGroupStatistics */}</p>
<p><a href="/luma-contributors/fn/group-statistics">View Group Statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/group-statistics">View Group Statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/group-statistics">View Group Statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/group-statistics">View Group Statistics (graph)</a></p>
<h2 id="gpuminimumcountsuppression"><code>GPUMinimumCountSuppression</code></h2>
<p><code>GPUMinimumCountSuppression</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> gates a resident
aggregate column before publication. Supply packed <code>float32</code>, <code>uint32</code> or <code>uint32x2</code> <code>values</code>, a
<code>uint32</code> group row and stable person ID per contribution, and caller-owned outputs. A person counts
once per group, including when they contributed several records to that group. A nonzero <code>mask</code>
includes a contribution. Match the source aggregate's value or weight eligibility and mask out
rows outside the release domain. Supply <code>aggregateValidity</code> for per-value invalidity and
<code>geometryMask</code> for known geometric absence. Use <code>sourceStatus.count</code> for a compact live prefix.</p>
<p>The inclusive threshold is one mutable <code>uint32</code> word. The packer accepts integers from 1 through
4,294,967,295. A raw zero threshold or a malformed included contribution invalidates all present
rows. Malformed contributions include the reserved person ID <code>0xffffffff</code> and group indices
outside the live prefix. A zero validity word in <code>aggregateValidity</code> or a nonfinite <code>float32</code>
aggregate invalidates the corresponding present row.</p>
<table>
<thead>
<tr>
<th><code>output.rowStatus</code></th>
<th>Meaning</th>
<th><code>output.validity</code></th>
</tr>
</thead>
<tbody>
<tr>
<td>0, absent</td>
<td>Beyond the live prefix or geometry is absent</td>
<td>0</td>
</tr>
<tr>
<td>1, invalid</td>
<td>Invalid value, invalid threshold, malformed included contribution or insufficient source evidence</td>
<td>0</td>
</tr>
<tr>
<td>2, suppressed</td>
<td>Fewer distinct people than the threshold</td>
<td>0</td>
</tr>
<tr>
<td>3, published</td>
<td>Eligible value with at least the threshold, including genuine zero</td>
<td>1</td>
</tr>
</tbody>
</table>
<p>States 0 through 2 write zero payloads, which also request zero dots. Use <code>output.validity</code> to
select releasable values and <code>output.rowStatus</code> to explain unavailable values. <code>status.complete</code>
certifies evaluation against the supplied evidence for the whole, untruncated source table.
Deliberate suppression and individual value invalidity can occur in a complete evaluation.
<code>status.invalidCount</code> counts malformed included contribution rows once per row.</p>
<h3 id="flow-cell-and-dot-density-handoffs">Flow, cell and dot-density handoffs</h3>
<ul>
<li>For <code>GPUFlowAggregation</code>, gate <code>flowCounts</code> or <code>flowWeights</code> and map contributions to the
current submission's pair ranks. For packed pair IDs through 65,535 zones, build a published
<code>GPUHashIndex</code> over the producer's <code>ids</code> with rank values and query accepted contribution IDs
with <code>GPUHashIndexQuery</code>. Pass the resulting ranks to <code>groupRows</code> and combine the query's
found flags with source eligibility for <code>mask</code>. At larger zone counts, align against the
producer's origin and destination pair tuples.</li>
<li>For <code>GPUCellAggregation</code>, map accepted contributions to current cell table rows and gate
<code>rowCount</code>, <code>sum</code> or <code>fixedPointSum</code>. Supply the producer's compact count and loss evidence
as <code>sourceStatus</code>. Apply the same publication policy to each released value column.</li>
<li>For <code>GPUDotDensity</code>, provide float32 values in feature-major order
(<code>feature * categoryCount + category</code>). If the gating result uses flow ranks, query the
current rank index with each polygon slot's stable pair ID and <code>GPUGather</code> the gated weights
into polygon order. An out-of-range rank for a missing pair gathers zero. This keeps weights
aligned with their polygons when ranks change between submissions.</li>
</ul>
<p>The default <code>sourceOverflowPolicy: 'withhold'</code> treats final capacity loss as invalid. Use
<code>'retain-exact-rows'</code> for final top-K truncation when the source guarantees exact retained
aggregates. Supply <code>sourceStatus.count</code>, <code>overflow</code>, and <code>pairOverflow</code> or <code>candidateOverflow</code>,
and mask contributions to omitted groups. Truncation still sets <code>output.status.complete</code> to 0
and the optional <code>output.status.overflow</code> to 1. Pair-table, candidate or sum loss and any supplied
<code>sourceStatus.complete</code> other than 1 invalidate present rows under both policies.</p>
<h3 id="recording-a-submission">Recording a submission</h3>
<p>Import a dedicated one-word <code>uint32</code> <code>GPUParameterBuffer</code> from <code>@luma-contributors/analysis/analysis-core</code>
and pass its graph view as <code>parameters</code>. After compiling, call
<code>contributor.createRecordedSubmission(compiled, parameterBuffer)</code> once, then call the returned
function with <code>{minimumPersonCount, encodeOptions, record}</code> for each replay. Setup checks the
compiled parameter binding and compares the initializer's workload variant with the contributor's
<code>sourceOverflowPolicy</code>. The submission writes and records the same threshold snapshot. Its
computation record carries the contributor-scoped basis <code>distinct-contributing-persons-per-group</code>,
threshold and verified compiled overflow policy in its run identity. Coordinate the metadata for
other stages when one graph has multiple independently controlled thresholds. The low-level packer
returns <code>.values</code> and <code>.computationParameters</code> for callers managing their own encodes.</p>
<h3 id="limits">Limits</h3>
<p>The contributor accepts up to 16,777,216 contributions and 16,777,216 group rows. Each packed view
and transient must fit the device's storage binding limit. The largest shaders use eight storage
bindings per stage. Output ranges must be disjoint from the inputs and from one another. Views
bound together in a dispatch must also satisfy its aligned binding-range checks. Callers are
responsible for stable person identity, matched eligibility and current row mapping. Keep person
IDs, exact distinct counts, raw suppressed values and statistics derived from those raw values out
of releases. Compact ranks and marginal totals need a separate publication policy. This rule
implements primary threshold suppression. Seeded noise, sensitivity bounds, complementary
suppression and formal privacy accounting remain open.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>Two stable luma.gl <code>GPUSort</code> passes order included contributions by person and then by group. Each
run of equal <code>(groupRow, personId)</code> contributes one to its group's private count. The publication
pass combines that count with the threshold, source evidence and per-group validity and geometry.</p>
<p>{/* lens:GPUMinimumCountSuppression */}</p>
<p>{/* parameters: GPUMinimumCountSuppression generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuminimumcountsuppression-parameters"><code>GPUMinimumCountSuppression</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUMinimumCountSuppression</code>.</p>
<ul>
<li>Packer: <code>getGPUMinimumCountSuppressionParameters(minimumPersonCount, id?).values</code>, writes the <code>uint32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>minimumPersonCount</code> (<code>number</code>)</li>
<li><code>id</code> (<code>string</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuprogressiveaggregation"><code>GPUProgressiveAggregation</code></h2>
<p><code>GPUProgressiveAggregation</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> refines grouped
counts, sums, means and fixed-bin histograms from a uniform random permutation of the population
without replacement. Provide dense <code>uint32</code> keys and finite <code>float32</code> values in the declared range.
The caller supplies the permutation and declares <code>rowOrder: 'uniform-random'</code>.</p>
<p>Pack immutable <code>uint32</code> settings with
<code>getGPUProgressiveAggregationParameterValues({valueRange, confidence, binCount})</code>. Keep those
settings and the population, group and bin counts fixed for the stream. Initialize all state words
with zeros before the first batch. Add the contributor with <code>graph.add(new GPUProgressiveAggregation(...))</code>
and submit once per batch, in permutation order on one device queue. For equally sized batches,
reuse the compiled graph by writing the next keys, values and mutable <code>rowOffset</code> before submission.
Pack the offset with <code>getGPUProgressiveAggregationBatchParameterValues(rowOffset, batchRowCount, populationRowCount)</code>.
For a different batch size, import the same state buffers into a graph for that shape.</p>
<p>A zero-row batch republishes the current prefix, including when the empty input views start at the
end of their backing buffers. A nonempty batch at an unexpected offset or outside the population
also republishes the prefix without advancing it.</p>
<table>
<thead>
<tr>
<th>Views</th>
<th>Packed format and layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>keys</code>, <code>values</code></td>
<td>One <code>uint32</code> key and one <code>float32</code> value per batch row</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>The <code>uint32</code> bit pattern of the confidence term followed by <code>binCount + 1</code> ordered float32 edge keys</td>
</tr>
<tr>
<td><code>rowOffset</code></td>
<td>One mutable <code>uint32</code> offset into the permutation</td>
</tr>
<tr>
<td><code>state.progress</code></td>
<td>Two <code>uint32</code> words for the next row offset and cumulative rejected-row count</td>
</tr>
<tr>
<td><code>state.count</code>, <code>state.fixedPointSum</code></td>
<td>One observed <code>uint32</code> count and eight little-endian <code>uint32</code> sum words per group</td>
</tr>
<tr>
<td><code>state.histogram</code></td>
<td>One observed <code>uint32</code> count per group-by-bin cell</td>
</tr>
<tr>
<td><code>output.count</code>, <code>output.sum</code>, <code>output.mean</code> and their <code>*ErrorBound</code> fields</td>
<td>One <code>float32</code> per group for each field</td>
</tr>
<tr>
<td><code>output.histogram</code>, <code>output.histogramErrorBound</code></td>
<td>One <code>float32</code> per group-by-bin cell for each field</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One <code>uint32</code> per group, set to 1 when a mean is available</td>
</tr>
<tr>
<td><code>output.rowCount</code>, <code>output.coverage</code></td>
<td>One <code>uint32</code> accepted-row count and one <code>float32</code> accepted fraction</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>One <code>uint32</code> each for <code>complete</code>, <code>approximation</code> and <code>invalidCount</code></td>
</tr>
</tbody>
</table>
<p>Keep writable views disjoint from inputs and from one another. Each bin is indexed by
<code>group * binCount + bin</code>. Interior edges begin a new bin, and the last bin includes the maximum.
Edges interpolate the float32 endpoints and round once to float32. Equal endpoints require one bin.
The value range lies within ±2^64 and includes finite subnormals. Confidence is strictly between
0 and 1. A stream allows up to 16,777,216 rows, 1,048,576 groups, 256 bins per group and 4,194,304
group-by-bin cells. Each packed view must fit the device binding limit. A nonempty batch declares
up to ten command nodes and uses up to eight storage bindings per shader stage.</p>
<p>The contributor multiplies observed counts, sums and bin totals by <code>N / n</code>, where <code>N</code> is the
population size and <code>n</code> is the observed prefix size. It accumulates each group sum as a signed
256-bit integer in units of 2^-149. It scales the exact sum before rounding once to float32, with
ties to even. The mean divides that exact sum by the observed group count and rounds once.</p>
<p>The absolute error radii use <a href="https://arxiv.org/abs/1309.4029">Hoeffding–Serfling</a> with the
<code>1 - (n - 1) / N</code> finite-population factor. Counts and histogram bins use binary indicators. Sums
use zero-padded values, and means use the conditional sample within each observed group, with <code>N</code>
as an upper bound on group size. The per-claim failure probability is
<code>(1 - confidence) / (max(N, 1) * groupCount * (3 + binCount))</code>. The radii are capped using the
unseen rows and padded for float32 rounding and possible subnormal flush-to-zero in partial
arithmetic. Confidence holds simultaneously across groups, bins and prefixes, including stopping
based on earlier results. The mean guarantee applies at prefixes where the group has an observation.
An unseen group has <code>mean = NaN</code> and <code>validity = 0</code>. The declared value range supplies a deterministic
interval if that group has a population mean.</p>
<p><code>approximation</code> marks a usable partial result. When <code>complete</code> is set, all rows have been counted,
the radii are zero, counts and bin totals are exact, and sums and means are the full-population
results rounded to float32. Empty groups have an undefined mean. An empty population has coverage 1.
A rejected key, nonfinite value or out-of-range value increments sticky <code>invalidCount</code>, prevents
completion and sets estimates and radii to NaN. Coverage counts only accepted rows. Clear all state
to start again after an input error.</p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUProgressiveAggregation */}</p>
<p>{/* parameters: GPUProgressiveAggregation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuprogressiveaggregation-parameters"><code>GPUProgressiveAggregation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUProgressiveAggregation</code>.</p>
<ul>
<li>Packer: <code>getGPUProgressiveAggregationBatchParameterValues(rowOffset, batchRowCount, populationRowCount)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>rowOffset</code> (<code>number</code>)</li>
<li><code>batchRowCount</code> (<code>number</code>)</li>
<li><code>populationRowCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUProgressiveAggregationParameterValues(settings)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUProgressiveAggregationParameterValues</code>:</p>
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
<td><code>valueRange</code></td>
<td><code>readonly [number, number]</code></td>
<td>Inclusive finite float32 endpoints. Equal endpoints require a single bin.</td>
</tr>
<tr>
<td><code>confidence</code></td>
<td><code>number</code></td>
<td>Simultaneous confidence over all groups, statistics, bins and prefixes, strictly in (0, 1).</td>
</tr>
<tr>
<td><code>binCount</code></td>
<td><code>number</code></td>
<td>Number of fixed-width bins per group.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuensemblefold"><code>GPUEnsembleFold</code></h2>
<p><code>GPUEnsembleFold</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> summarizes an ensemble
one aligned scenario at a time. Each scenario supplies <code>cellCount</code> packed <code>float32</code> values and
an optional <code>uint32</code> mask. For each aligned raster, prepare packed physical <code>float32</code> values and an effective
<code>uint32</code> validity mask in the source raster’s row order. Keep a cell when its source validity
is nonzero or absent, its raw sample is finite and it differs from any declared nodata sentinel.
Test raw nodata before applying scale and offset. For raw float32 samples, round the sentinel
to float32 before comparing. Convert each retained <code>raw * (scale ?? 1) + (offset ?? 0)</code> to
float32. Set the mask to zero for missing cells and nonfinite calibrated results, and to one
for the remaining cells. Pass the prepared values as <code>values</code> and the effective mask as <code>mask</code>.
Use physical units for the histogram, moments and thresholds. Results retain the source row order
and raster affine association. For example, folding raw values 100 and −9999 from two one-cell
scenarios with scale 0.1, nodata −9999 and no source mask gives one valid sample, mean 10 and
exceedance probability 0 at threshold 45, with two accepted scenarios. Zero mask words
and nonfinite values are missing observations.</p>
<h3 id="state-and-submission-order">State and submission order</h3>
<p>Use the same <code>configuration</code> for reset, fold and finalize. The configuration defines
<code>cellCount</code>, <code>binCount</code> (1–64), <code>thresholdCount</code> (0–16) and <code>maximumIterations</code> (0–65,535 scenarios).
Size the packed <code>uint32</code> state views with <code>getGPUEnsembleFoldStateLengths(configuration)</code> and
import the same physical buffers into each phase graph. Use disjoint writable ranges and
separate buffers for inputs and written state. Allocate <code>state.parameters</code> in a different GPU
buffer from <code>state.moments</code>, <code>state.histogram</code>, <code>state.control</code>, and <code>state.exceedanceCounts</code>
when present. Fold binds the parameters read-only and the other state writable. Keep these
buffers separate even when importing disjoint slices or supplying bindings at encode time. The cell-major state includes seven moment
words, <code>binCount</code> histogram counters and <code>thresholdCount</code> exceedance counters per cell, plus
three control words and <code>8 + binCount + thresholdCount</code> captured parameter words.</p>
<p>Add each phase with <code>graph.add(new GPUEnsembleFold({phase, configuration, state, ...}))</code>.
Pack settings with <code>getGPUEnsembleFoldParameterValues(configuration, settings)</code> and pass a
caller-owned <code>uint32</code> <code>GPUParameterBuffer</code> using <code>importToGraph(resetGraph)</code> as the reset
<code>parameters</code>. Submit reset before the first fold. It clears the state and snapshots the
settings into <code>state.parameters</code>. Write a scenario's <code>values</code> and optional <code>mask</code> before
submitting fold. Submit finalize whenever results are needed. Keep submissions ordered on one
queue and let the contributor manage state contents. To start a new ensemble with the same
shape, write new settings and submit reset on the same compiled graphs.</p>
<h3 id="finalize-outputs">Finalize outputs</h3>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format</th>
<th>Length and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validCount</code>, <code>validity</code></td>
<td><code>uint32</code></td>
<td><code>cellCount</code> rows. Count of finite unmasked observations and a flag for nonzero count.</td>
</tr>
<tr>
<td><code>minimum</code>, <code>maximum</code></td>
<td><code>float32</code></td>
<td><code>cellCount</code> rows. Observed extrema with canonical positive zero.</td>
</tr>
<tr>
<td><code>mean</code>, <code>variance</code>, <code>standardDeviation</code></td>
<td><code>float32</code></td>
<td><code>cellCount</code> rows. Population variance divides by <code>validCount</code>.</td>
</tr>
<tr>
<td><code>exceedanceProbability</code></td>
<td><code>float32</code></td>
<td>Required when <code>thresholdCount > 0</code> and absent when <code>thresholdCount</code> is zero. Threshold-major maps with <code>cellCount</code> rows per threshold.</td>
</tr>
<tr>
<td><code>percentiles</code></td>
<td><code>float32</code></td>
<td>Optional query-major maps with <code>cellCount</code> rows per percentile.</td>
</tr>
<tr>
<td><code>status</code></td>
<td><code>uint32</code></td>
<td>One row per status field.</td>
</tr>
</tbody>
</table>
<p>All finite, unmasked values contribute to counts, extrema and exceedances. A threshold name
identifies a map by its array position. Exceedance compares the sample strictly against the
original caller-supplied number. The probability divides by the total accepted scenario count,
including all-nodata scenarios. Divide the exact exceedance counter by <code>validCount</code> for a
probability conditional on observing a value. Cells with no valid samples have <code>validity = 0</code>
and NaN float outputs.</p>
<p>The moment quantization unit is <code>2 ** momentUnitExponent</code> for an exponent from −62 to 48.
Moment coverage extends 32,767 units on either side of the float32 <code>momentOrigin</code> (default zero).
Any observation outside that range makes the mean, variance and standard deviation NaN for its
cell. The centered integer sum and unsigned 64-bit sum of squares are order-independent, and
variance subtracts the two terms of its numerator before conversion to float32. Mean and standard
deviation have quantization error at most 0.51 units plus float32 publication error. For true
population standard deviation σ and δ equal to 0.51 units, the variance quantization error is
at most 2σδ + δ².</p>
<p>Pack up to 16 queries, for example <code>getGPUEnsembleFoldPercentileValues([0, 0.5, 0.95, 1])</code>, and
import them into the finalize graph as <code>percentileParameters</code>. Those words may change on each
finalize replay. The histogram uses inclusive float32 endpoints. An interior edge belongs to
the higher bin, and the upper endpoint belongs to the last bin. Any observation outside the
histogram range makes every percentile NaN for that cell. Endpoint queries return exact extrema.
Other queries interpolate the centers of adjacent order statistics' bins in a normalized scale,
restore float32 bits including subnormals, and clamp to the observed extrema. The nominal bin
width must be at least the larger of <code>2 ** -126</code> and <code>2 ** -18</code> times the larger endpoint
magnitude. When the histogram covers the valid population, estimates are within one nominal bin
of the linear sample percentile over that population.</p>
<p>Finalize overwrites <code>status.iterationCount</code> with the accepted scenario count.
<code>status.iterationLimitReached = 1</code> records an attempted fold beyond capacity, which leaves the
aggregates untouched. <code>status.complete = 1</code> requires every fold to fit the budget, full moment
and histogram coverage, and decodable percentile words. A malformed query makes only its own
map NaN and can be repaired on a finalize replay. <code>status.approximation = 1</code> records quantized
moments and histogram estimates. Reset clears coverage and budget evidence.</p>
<p>The fold runs one lane per cell, searches at most 64 ordered bin starts and checks at most
16 thresholds. Each percentile result scans at most 64 counters. Persistent storage scales with
<code>cellCount * (binCount + thresholdCount)</code> and each allocation must fit the device storage binding
limit.</p>
<p>{/* lens:GPUEnsembleFold */}</p>
<p>{/* parameters: GPUEnsembleFold generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuensemblefold-parameters"><code>GPUEnsembleFold</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUEnsembleFold</code>.</p>
<ul>
<li>Packer: <code>getGPUEnsembleFoldParameterValues(configuration, settings)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>configuration</code> (<code>GPUEnsembleFoldConfiguration</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEnsembleFoldParameterValues</code>:</p>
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
<td><code>histogramRange</code></td>
<td><code>readonly [minimum: number, maximum: number]</code></td>
<td>Inclusive histogram range, with endpoints rounded to float32.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Moment quantization unit is 2^momentUnitExponent.</td>
</tr>
<tr>
<td><code>momentOrigin</code> (optional)</td>
<td><code>number</code></td>
<td>Float32 center of the moment coverage, default zero. Independent of the histogram.</td>
</tr>
<tr>
<td><code>thresholds</code> (optional)</td>
<td><code>readonly GPUEnsembleFoldThreshold[]</code></td>
<td>Exactly configuration.thresholdCount named predicates, in output order.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuensemblereliability"><code>GPUEnsembleReliability</code></h2>
<p><code>GPUEnsembleReliability</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> checks forecast
calibration against matched observations. Supply a packed <code>float32</code> ensemble indexed by
<code>member * cellCount + cell</code>, a packed <code>float32</code> observation per cell, and an optional packed
<code>uint32</code> mask with one row per cell. A nonzero mask value includes the cell.</p>
<p>Pack <code>{threshold, spreadBinWidth, significance, seed}</code> with
<code>getGPUEnsembleReliabilityParameterValues</code>. Use a <code>GPUParameterBuffer</code> with format <code>uint32</code>
and length <code>ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT</code>. The spread bin width must round to
a float32 in <code>[2 ** -64, 2 ** 50]</code>. Significance defaults to <code>0.05</code> and must round to a float32
in <code>[2 ** -20, 1)</code>. The uint32 seed defaults to zero.</p>
<p>Add the producer with <code>graph.add(new GPUEnsembleReliability(props))</code>. Keep writable binding
ranges disjoint and on buffers separate from the inputs. The graph owns scratch storage.
Counts and view shapes are fixed at construction. Rewrite the inputs and parameter words to
reuse the compiled graph.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Rows and interpretation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validity</code>, <code>mean</code>, <code>standardDeviation</code></td>
<td>One row per cell. Members have equal weight and the population variance divides by <code>memberCount</code>.</td>
</tr>
<tr>
<td><code>empiricalCRPS</code>, <code>gaussianCRPS</code></td>
<td>One row per cell. Continuous ranked probability scores for the empirical ensemble and its fitted normal distribution. A collapsed fit gives absolute error.</td>
</tr>
<tr>
<td><code>rankHistogram</code></td>
<td><code>memberCount + 1</code> exact uint32 counts, indexed by the observation's zero-based rank.</td>
</tr>
<tr>
<td><code>spreadSkill</code></td>
<td><code>spreadBinCount</code> rows per column. Each row holds <code>cellCount</code>, <code>rootMeanSquareSpread</code> and the ensemble-mean <code>rootMeanSquaredError</code>.</td>
</tr>
<tr>
<td><code>reliability</code></td>
<td><code>probabilityBinCount</code> rows per column. Each row holds <code>cellCount</code>, <code>meanProbability</code> and <code>observedFrequency</code> for strict threshold exceedance.</td>
</tr>
<tr>
<td><code>chiSquareStatistic</code>, <code>pValue</code></td>
<td>One float32 row each for the Pearson rank uniformity test and its upper-tail probability.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One uint32 row per field for <code>validCount</code>, <code>invalidCount</code>, <code>complete</code>, <code>approximation</code> and <code>verdict</code>.</td>
</tr>
</tbody>
</table>
<p>Signed zeros compare equal in rank calculation. When members tie with the observation, a
cell-indexed Philox draw selects uniformly among the possible positions. If all four candidates
are rejected, the cell is invalid. Spread bins are left-closed at the float32 edges
<code>f32(bin * spreadBinWidth)</code>, with an open-ended last bin. RMS spread is the square root of
the average cell population variance, with no finite-ensemble correction. The two RMS
calculations scale terms by per-bin maxima before squaring.</p>
<p>A member or observation equal to <code>threshold</code> contributes zero exceedances. Forecast
probabilities are assigned as exact ratios to left-closed equal-width bins, with 1 included
in the last bin. <code>getGPUEnsembleReliabilityProbabilityBins</code> returns the names and edges.</p>
<p>The Pearson test has <code>memberCount</code> degrees of freedom and requires at least five expected
observations per rank for a p-value. After rejection, centered linear and quadratic contrasts
use the same significance. A significant positive or negative quadratic contrast with an
insignificant linear contrast gives <code>underDispersed</code> or <code>overDispersed</code>, respectively. Other
rejections give <code>otherMiscalibration</code>. A failure to reject gives <code>calibrated</code>. These labels
assume independent verification cells. Spatial correlation affects nominal significance,
and conditional bias can also produce a U-shaped histogram.</p>
<p><code>validCount</code> is the common population of all diagnostics. With usable parameters,
<code>invalidCount</code> counts unmasked cells rejected because of unusable values or exhausted tie
candidates. Masked and invalid cells have zero validity and NaN diagnostics. Empty bins have
zero count and NaN means. <code>complete</code> certifies usable parameters and that every unmasked cell
entered the diagnostics. The verdict is <code>insufficientData</code> for an empty or sparse histogram,
or <code>invalidParameters</code> for malformed uploaded settings. Malformed settings yield zero counts
and NaN diagnostics. All outputs are rewritten on submission. Read the verdict code through
<code>ENSEMBLE_RELIABILITY_VERDICT</code>. The <code>approximation</code> flag is one for the numerical Gaussian
CRPS and chi-square approximations.</p>
<p>The limits are 2–128 members, 1–1,048,576 cells and 1–64 bins per diagram. Packed views must fit
the device's storage bindings. Forecast and observation magnitudes must be at most <code>2 ** 50</code>.
Empirical CRPS work grows quadratically with member count. Subnormal arithmetic can flush
on some GPUs, and a verdict near the significance cutoff can be sensitive to float32 rounding.</p>
<p>See the rank interpretation, rank contrasts, RMS spread and Gaussian score references.
<a href="https://doi.org/10.1175/1520-0493%282001%29129%3C0550%3AIORHFV%3E2.0.CO%3B2">Hamill (2001)</a>,
<a href="https://journals.ametsoc.org/view/journals/mwre/136/6/2007mwr2219.1.xml">Jolliffe and Primo (2008)</a>,
<a href="https://doi.org/10.1175/JHM-D-14-0008.1">Fortin et al. (2014)</a>,
<a href="https://sites.stat.washington.edu/raftery/Research/PDF/gneiting2005.pdf#page=3">Gneiting et al. (2005), equation 5</a>.</p>
<p>{/* lens:GPUEnsembleReliability */}</p>
<p>{/* parameters: GPUEnsembleReliability generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuensemblereliability-parameters"><code>GPUEnsembleReliability</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUEnsembleReliability</code>.</p>
<ul>
<li>Packer: <code>getGPUEnsembleReliabilityParameterValues(settings)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEnsembleReliabilityParameterValues</code>:</p>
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
<td><code>threshold</code></td>
<td><code>number</code></td>
<td>Strict exceedance: both members and the observation must be greater than this threshold.</td>
</tr>
<tr>
<td><code>spreadBinWidth</code></td>
<td><code>number</code></td>
<td>Positive width of each finite spread bin, in the units of ensemble values.</td>
</tr>
<tr>
<td><code>significance</code> (optional)</td>
<td><code>number</code></td>
<td>Significance of the uniformity test and the conditional rank contrasts. Default 0.05.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit seed of the cell-indexed tie-breaking stream. Default 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuspatialinteractionglm"><code>GPUSpatialInteractionGLM</code></h2>
<p>Fit a log-link count model to explicit origin–destination cells with <code>GPUSpatialInteractionGLM</code>
from <code>@luma-contributors/analysis/dataframe-analysis</code>. Add it with
<code>graph.add(new GPUSpatialInteractionGLM(props))</code>. Supply one count per independent cell and
pack covariates at <code>cell * covariateCount + column</code>. The fitted log mean is the intercept plus the
covariate dot product and optional per-cell <code>offset</code>. Use log exposure when cells represent
different exposures. Aggregate duplicate records when they represent the same cell.</p>
<p>The default family is <code>'poisson'</code> and uses zero dispersion. For <code>'negative-binomial'</code>, supply
fixed NB2 dispersion in <code>[1e-8, 1e6]</code>. Its variance is the mean plus dispersion times the
squared mean. Pack <code>[tolerance, dispersion]</code> with
<code>getGPUSpatialInteractionGLMParameterValues(family, {tolerance, dispersion})</code> into a two-element
<code>float32</code> parameter view. Update view contents to replay. Family, dimensions, view presence and
the scoring budget are set at construction.</p>
<table>
<thead>
<tr>
<th><code>pairState</code></th>
<th>Treatment</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Structural zero. Requires zero flow and predicts zero.</td>
</tr>
<tr>
<td>1</td>
<td>Observed. Zero counts participate in the fit. This is the default without <code>pairState</code>.</td>
</tr>
<tr>
<td>2</td>
<td>Missing. Excluded from the fit with a NaN prediction.</td>
</tr>
</tbody>
</table>
<p>Covariates and offsets are ignored for structural zeros and missing cells. Handles for all
ports belong to the same graph. Destinations need disjoint logical ranges and must be disjoint
from inputs. Coefficients and standard errors require disjoint aligned binding ranges, as do
validity and the status words co-bound for publication. Floating-point destinations may have
extra capacity. The contributor leaves unused tails untouched.</p>
<p>The contributor fits an intercept and 1–8 covariates to 1–1,048,576 packed cells, subject to
device binding limits. Observed counts must be integral in <code>[0, 2^24]</code>. Observed covariates must
be finite in <code>[-1024, 1024]</code>. Observed offsets and fitted log means must be finite in <code>[-60, 60]</code>.
A malformed row invalidates the fit and contributes to <code>invalidCount</code>. The observed design must
have full rank and positive total flow. The equilibrated Cholesky pivot ratio must be at least
<code>1e-6</code>. The initial slopes are zero, and the initial intercept is the log ratio of total flow to
total exposure, clamped to keep the initial log means in range.</p>
<p>Each Fisher-scoring round solves a dense expected-information system and damps the step to
bound changes in fitted log means and observed curvature. Convergence uses the largest
absolute <strong>undamped</strong> log-mean change, with tolerance in <code>[1e-7, 1e-3]</code> and default <code>1e-5</code>.
<code>maximumIterations</code> accepts 0–128 and defaults to 64.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>predictions</code></td>
<td>Expected counts in input cell order.</td>
</tr>
<tr>
<td><code>coefficients</code></td>
<td>Intercept followed by slopes in design column order.</td>
</tr>
<tr>
<td><code>coefficientStandardErrors</code></td>
<td>Square roots of the inverse final expected information’s diagonal, conditional on the supplied dispersion. NaN until convergence.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code>, set to 1 for a numerically usable fit, including a usable budget exit.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One <code>uint32</code> per field. <code>validCount</code> counts admitted observed cells. <code>invalidCount</code> counts malformed cells. <code>iterationCount</code> counts attempted rounds, including a failed solve. <code>converged</code> reports convergence. <code>iterationLimitReached</code> reports a usable budget exit without convergence.</td>
</tr>
</tbody>
</table>
<p>A usable budget exit publishes current means and coefficients. Invalid fits publish NaN
coefficients and standard errors. Model-based inference assumes independent cells and
conditions on the supplied dispersion.
For exact marginal balancing or legacy coefficient grid and interval calibration, use
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#calibrated-spatial-interaction">Calibrated spatial interaction</a>.</p>
<p>{/* lens:GPUSpatialInteractionGLM */}</p>
<p>{/* parameters: GPUSpatialInteractionGLM generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspatialinteractionglm-parameters"><code>GPUSpatialInteractionGLM</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUSpatialInteractionGLM</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialInteractionGLMParameterValues(family, {tolerance = 1e-5, dispersion = 0}?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>family</code> (<code>SpatialInteractionGLMFamily</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialInteractionGLMParameterValues</code>:</p>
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
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Largest undamped log-mean change for convergence, in [1e-7, 1e-3]. Default 1e-5.</td>
</tr>
<tr>
<td><code>dispersion</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed NB2 dispersion in Var(Y) = mean + dispersion * mean². Use zero for Poisson.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpukeylookup"><code>GPUKeyLookup</code></h2>
<p>Each left row looks up its key in the right table. When right keys repeat, gather takes the value
at the smallest matching right row index and aggregates use all matching right rows.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKeyLookup} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> leftKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [2, 9, 1, 2]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rightKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [2, 2, 1]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rightValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [10, 20, 30]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> gathered</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// four left rows</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sums</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// four left rows</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rightRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// four left rows</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matchCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// four left rows</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matchedLeftRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// capacity four</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one word</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one word</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKeyLookup</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  leftKeys, rightKeys,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compactMatchedLeftRows: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  gather: [{column: rightValues, output: gathered}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  aggregates: [{operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, column: rightValues, output: sums}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {rightRows, matchCounts, rows: {ids: matchedLeftRows, status: {count, overflow}}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission, key 2 gathers from row 0 (10) and sums rows 0 and 1 (10 + 20 = 30).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Key 9 has no match. Key 1 gathers and sums the single value 30 at right row 2.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rightRows = [0, 0xffffffff, 2, 0], matchCounts = [2, 0, 1, 2]</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// gathered = [10, NaN, 30, 10], sums = [30, NaN, 30, 30]</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// matchedLeftRows = [0, 2, 3, 0xffffffff], count = 3, overflow = 0</span></span></code></pre>
<p>Prepare cross-table categorical keys with one shared dictionary <strong>before uploading</strong>. Independent
encoders can assign code 0 to different labels. This lookup uses differently named fields:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareArrowKeyPairForGPUAnalytics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> leftTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">tableFromArrays</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({label: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'A'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'B'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rightTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">tableFromArrays</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({name: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'B'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'A'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], value: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pair</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareArrowKeyPairForGPUAnalytics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(leftTable, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'label'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rightTable, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'name'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// pair.left.chunks: [Uint32Array.of(0, 1)]</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// pair.right.chunks: [Uint32Array.of(1, 0)]</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload chunks as uint32 keys and validity as leftMask/rightMask.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Gathering right value by these keys yields left-aligned [10, 20].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Decode category code k with pair.dictionary?.values[k].</span></span></code></pre>
<p>Keep record-batch chunk boundaries and source-aligned validity. Integer keys instead use exact
<code>uint32x2</code> low/high words, with <code>pair.signed</code> recording signedness; both sides must agree.
The reserved 64-bit all-ones identifier is rejected: remap it before preparation. Do not narrow
identifiers to float32. Cross-table grouped keys likewise require compatible encodings; equal
integer codes prove equal labels only under the same dictionary.</p>
<p>Paired categorical equality uses an unordered shared codebook, even when left and right
dictionaries declare different ordinal orders. Each ordered source must still preserve its
labels and order across its own batches. For unordered source dictionaries, a valid index
decoding to a null label has eligibility zero. An observed ordered definition requires unique
string labels and rejects null labels before returning any mask. Schema-only ordered
dictionaries remain unobserved, whereas an observed empty dictionary is a real ordinal definition.
See <a href="/luma-contributors/docs/api/reused-analysis-preparation#preparearrowtableforgpuanalytics">Arrow preparation</a>.</p>
<p>Compact <code>rows.status</code> destinations, including optional <code>candidateOverflow</code>, are writable outputs:
they must not overlap other outputs or share buffers with input keys. A standalone exact lookup has
no candidate loss and writes zero there; final overflow reports only compact capacity. When the
right table may be incomplete, pass the producer handle as <code>rightTable</code> and its keys as
<code>rightKeys</code>. If you construct <code>rightTable</code> explicitly, pass the required <code>overflow</code> view and
retain any producer <code>candidateOverflow</code> and <code>complete</code> views. This requires
<code>output.status.complete</code>. It is 1 when the supplied loss flags and local compact overflow
are clear and any supplied producer certificate is 1. Requested table or compact
<code>candidateOverflow</code> forwards either upstream loss word. For example, a producer can report
<code>overflow = 0</code> and <code>candidateOverflow = 1</code> when it lost keys before writing the table.</p>
<p><code>count-distinct</code> counts distinct finite values among matching right rows; missing and nonfinite
values do not contribute. Right tables are bounded by 2,147,483,648 rows, subject to sort and device
limits. Left-row and output ordering remains unchanged.</p>
<p><a href="/luma-contributors/fn/key-join">View Key Lookup (result)</a></p>
<p>Keys are <code>uint32</code> or 64-bit <code>uint32x2</code> little-endian <code>(low, high)</code> words (the same
format on both sides). The all-ones key (<code>0xffffffff</code>, or both words all-ones) means "no key" and
never matches; masked rows (<code>mask == 0</code>) never match.</p>
<p>Valid right rows are sorted by key with a stable radix sort (one pass per key word), so equal keys
stay in right-row order. Segment heads and a scan produce the unique right keys with row ranges;
each left row binary-searches them on the unsigned <code>(high, low)</code> order.</p>
<ul>
<li><code>gather</code> copies a right column (<code>float32</code> or <code>uint32</code>, bit for bit) from the smallest matching
right row. Unmatched rows get NaN or <code>0xffffffff</code>.</li>
<li><code>aggregates</code> run over all matching right rows: <code>count</code>, <code>count-distinct</code>, <code>sum</code>, <code>mean</code>, <code>minimum</code>, <code>maximum</code>.
<code>sum</code> is the shared-scale quantized sum of the finite values in a 96-bit fixed-point accumulator whose unit
follows the largest value among the valid right rows, rounded once to float32. <code>mean</code> divides the
fixed-point total by the exact integer finite count before rounding to float32; it does not divide
the published rounded <code>sum</code>. A column of 1e-4 and a column of 1e6 are both right to float32. The
optional <code>sums</code> words are a separate 64-bit sum of <code>roundHalfEven(value * sumScale)</code> (default
65536): each value is rounded to <code>1 / sumScale</code> first, so a value below half a unit adds
nothing there. Extremes use ordered-key atomics. Non-finite values are excluded per aggregate.
Unmatched rows get 0 for <code>count</code> and <code>count-distinct</code>, and NaN otherwise.
Optional <code>aggregates[i].status.sumOverflow</code> is one <code>uint32</code> word, requires <code>sums</code>, and reports row clamping
or signed-64-bit total loss only for right keys contributing to valid, unmasked left matches.
Unmatched right keys cannot set it. It is independent of compact capacity overflow and the
float aggregate output; existing <code>sums</code> retain clamp/wrap semantics.</li>
<li><code>output.rightRows</code>, <code>matchCounts</code>, <code>matched</code> (usable as a crossfilter live mask) are left-aligned;
<code>rightMatched</code> is right-aligned (1 when some valid left row has the same key).</li>
<li><code>compactMatchedLeftRows</code> defaults to <code>false</code> and keeps one slot per left row in the aligned
outputs. With <code>true</code>, the same aligned outputs are available and the required <code>output.rows</code>
additionally lists each matched left row index once, in ascending order. <code>status.count</code> is
clamped to capacity, <code>status.overflow</code> flags insufficient capacity, and optional
<code>status.requiredCount</code> reports the full match count in left rows. Entries past <code>status.count</code>
are <code>0xffffffff</code>. Supply <code>output.rows</code> only when compaction is enabled.</li>
<li>With <code>rightTable</code>, <code>output.status.complete</code> is required. It is 1 when right-table
<code>overflow</code>, any supplied right-table <code>candidateOverflow</code>, and any local compact
<code>overflow</code> are all zero, and a supplied right-table <code>complete</code> is 1. An overflow-only
right table is supported. Both writable <code>candidateOverflow</code> fields report inherited
capacity loss only.</li>
<li>Writable status destinations are limited to <code>output.status.{complete,candidateOverflow}</code>,
<code>output.rows.status.{count,overflow,candidateOverflow,requiredCount}</code>, and
<code>aggregates[i].status.sumOverflow</code>. Each map rejects unsupported destinations.</li>
</ul>
<p>The shared-scale bound and unmatched <code>2**100</code> example under
<a href="#gpugroupstatistics">GPUGroupStatistics</a> apply to this lookup too. The numeric-loss flag
<code>sumOverflow</code> checks caller-scale signed sums only; it does not detect adaptive-scale rounding.
Use <a href="#reading-signed-sums">decodeGPUGroupSum</a> for aggregate <code>sums</code>, with the same <code>sumScale</code>.</p>
<p>For sparse event counts, a missing key means zero only if the period was fully observed <strong>and</strong>
the grouped right table is complete. Pass its keys and loss together to the lookup; a truncated
table can omit a real event key. In this example both gather routes share the same certification:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKeyLookup} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGather} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  keys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> leftKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rightRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one word</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Use distinct planes if comparing the two equivalent zero-fill routes in one graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plane</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> directPlane</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKeyLookup</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'event-count-lookup'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, leftKeys, rightKeys: table.keys, rightTable: table,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  gather: [{column: table.rowCount, output: directPlane, unmatchedValue: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {rightRows, status: {complete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGather</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'event-count-gather'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: table.rowCount, indices: rightRows, output: plane}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submit/readback, require complete[0] === 1 before interpreting either plane's misses as zero.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Observed keys [4,9], capacity 1 => retained [4], table overflow 1 => complete 0.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The zero for key 9 is unusable in this control: key 9 actually had an event.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Inherited-loss-only control: overflow 0, candidateOverflow 1 also gives complete 0.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// A supplied complete of 0 also withholds certification, even with both capacity flags clear.</span></span></code></pre>
<p>Missing observation coverage remains missing even when table completeness is 1. A zero-fill
value alone never certifies observation coverage or table completeness.</p>
<p>The lookup's gather defaults to <code>0xffffffff</code> for missing unsigned values. Set
<code>gather: [{column: table.rowCount, output: plane, unmatchedValue: 0}]</code> to fill them with zero.</p>
<h3 id="grouped-predictors-into-ols">Grouped predictors into OLS</h3>
<p>The function below gathers one predictor and two column planes in separate dispatches, then transposes
the planes into <code>predictors[row * 2 + column]</code>. All rows follow the left observations.
<code>zeroRows</code> is an immutable uint32 view filled with zeros, one per observation; gathering the
lookup's one-word completeness certificate through it broadcasts admission without a CPU readback. Allocate all
mask outputs in separate buffers. <code>measureValidity</code> is a left-row mask requiring both predictors
and the response to be usable; OLS also excludes nonfinite inputs.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUKeyLookup, GPUCubeLayoutTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGather, GPUMask} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUOrdinaryLeastSquares, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquaresOutput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addGroupedFits</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">leftKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">keys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">meansX</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    meansY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>}},</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  response</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  views</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">onePredictor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">columnPlanes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    predictors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">rightRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    matched</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    zeroRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">broadcastComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    eligible</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">measureValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    fitMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>},</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">one</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquaresOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">two</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquaresOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> response.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // columnPlanes is packed float32 with capacity 2 * rowCount, one contiguous plane per column.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstPlane</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(views.columnPlanes.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: rowCount, byteOffset: views.columnPlanes.byteOffset</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> secondPlane</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(views.columnPlanes.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: rowCount, byteOffset: views.columnPlanes.byteOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> rowCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUKeyLookup</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'predictor-lookup'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, leftKeys, rightKeys: table.keys, rightTable: table,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {rightRows: views.rightRows, matched: views.matched, status: {complete: views.complete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Adjacent planes can have overlapping aligned binding ranges. Separate dispatches preserve</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // the nonoverlapping logical slices, including an odd observation count such as five.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGather</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'first-predictor-plane'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: table.meansX, indices: views.rightRows, output: firstPlane</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGather</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'second-predictor-plane'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: table.meansY, indices: views.rightRows, output: secondPlane</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGather</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'one-predictor'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: table.meansX, indices: views.rightRows, output: views.onePredictor</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: views.columnPlanes, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCount: rowCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periodCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: views.predictors</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGather</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'broadcast-join-complete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: views.complete,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indices: views.zeroRows, output: views.broadcastComplete</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'complete-matches'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputs: [views.matched, views.broadcastComplete],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: views.eligible</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fit-validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputs: [views.eligible, views.measureValidity], output: views.fitMask</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquares</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'one-predictor-fit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, predictors: views.onePredictor, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    response, mask: views.fitMask, output: output.one</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquares</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'two-predictor-fit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, predictors: views.predictors, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    response, mask: views.fitMask, output: output.two</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {groupOverflow: table.status.overflow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    groupCandidateOverflow: table.status.candidateOverflow, complete: views.complete,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    one: output.one, two: output.two};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The mask implements <code>matched AND broadcast(complete)</code> plus measure validity.
Retain <code>groupOverflow</code>, <code>groupCandidateOverflow</code> and <code>complete</code> beside both fit statuses. In the truncated-table control
with source keys <code>[4,9]</code> but only key 4 retained, <strong>every</strong> fit-mask row is zero; a fit on the
retained subset must not be mistaken for a complete group-derived model. The same all-zero fit
mask is required with final overflow 0 and inherited candidate overflow 1, even if a retained key matches.</p>
<p>Pass the whole producer status in both workflows. Ordinary grouped tables supply final <code>overflow</code>
without <code>candidateOverflow</code>; producers carrying inherited loss may additionally supply that word.</p>
<p>All results are integer or fixed-point, independent of thread order, and bitwise reproducible.
Input contents (keys, masks, values) are per-frame and need no rebuild; view lengths, key format,
<code>compactMatchedLeftRows</code>, <code>sumScale</code> and the set of outputs are topology.</p>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPUKeyLookup */}</p>
<p><a href="/luma-contributors/fn/key-join">View Key Lookup (datum)</a></p>
<p><a href="/luma-contributors/fn/key-join">View Key Lookup (formula)</a></p>
<p><a href="/luma-contributors/fn/key-join">View Key Lookup (kernel)</a></p>
<p><a href="/luma-contributors/fn/key-join">View Key Lookup (graph)</a></p>
<h2 id="gpuasofjoin"><code>GPUAsOfJoin</code></h2>
<p><code>GPUAsOfJoin</code> adds a backward as-of lookup to a command graph. It writes one row per left input,
in left input order. It selects the last eligible right row whose time is at or before the left
time, within the same group when group IDs are supplied. The last eligible right input row wins
duplicate-time ties.</p>
<ul>
<li><code>leftTimestamps</code> and <code>rightTimestamps</code> are packed <code>float32</code> relative ticks or signed Int64
timestamps stored low word first in <code>uint32x2</code>. Both inputs share a unit and epoch, which can be
declared with <code>temporalContext</code>. Left rows can arrive in any order. Eligible right rows must be
nondecreasing by timestamp within each group, or across the right view without groups.
Groups can interleave.</li>
<li>Supply <code>leftGroupIds</code> and <code>rightGroupIds</code> together as packed <code>uint32</code>. The group ID
<code>0xffffffff</code> denotes missing. Nonfinite scalar times are missing. Optional <code>leftMask</code> and
<code>rightMask</code> are packed <code>uint32</code> views with zero for excluded rows, including null Int64 times.
Missing or masked right rows can occur anywhere.</li>
<li>Omit <code>parameters</code> for an unbounded lookup. Use <code>getGPUAsOfJoinParameterValues(tolerance)</code> with
a finite nonnegative number within the float32 range for a one-word <code>float32</code> parameter view.
For Int64 times, pass an unsigned bigint duration from zero through <code>2^64 - 1</code> for a
two-word <code>uint32</code> view. Tolerance uses the timestamp unit and is inclusive. The scalar route
compares the exact gap between encoded float32 values and treats both signs of zero equally.
The Int64 route compares the full unsigned gap, including gaps above <code>INT64_MAX</code>. A negative
or nonfinite scalar tolerance written directly to the parameter view makes every row a miss.</li>
<li><code>output.rightRows[i]</code> is the right input view's row index. <code>output.validity[i]</code> is 1 for a
match and 0 for a miss. Misses write <code>0xffffffff</code> to <code>rightRows</code> and optional <code>rightIds</code>.
Pair <code>leftSourceIds</code> with <code>output.leftIds</code> and <code>rightSourceIds</code> with <code>output.rightIds</code>
to carry opaque uint32 IDs. All left IDs are copied, and validity disambiguates a matched
right ID of <code>0xffffffff</code>.</li>
<li><code>output.status.count</code> is a one-row <code>uint32</code> view and receives the left row count, including
misses. An empty left input writes only the count. An empty right input writes misses and
copies left IDs when requested. Row outputs must have capacity for every left row. Extra
capacity stays untouched. Active inputs and outputs use separate physical buffers. Active
outputs sharing a physical buffer must use disjoint aligned bindings on one graph handle.</li>
</ul>
<p>View formats, lengths and optional bindings are fixed at construction. Input contents and
tolerance can change between submissions. The graph uses the published <code>GPUScan</code> to compact
eligible ungrouped right rows, or the published stable <code>GPUSort</code> to index grouped rows by group ID
with original right row indices as payloads. Preserve the right timestamp ordering on each
submission. Each left lookup uses at most three binary searches of up to 31 steps apiece.</p>
<p>Each side is capped at 2,147,483,616 rows before device buffer and storage binding limits.
The largest packed scratch binding is the larger of the right timestamps' packed byte length and
four bytes per left row. Each dispatch uses at most eight storage bindings. The contributor
writes caller-owned GPU outputs without readback.</p>
<p>{/* lens:GPUAsOfJoin */}</p>
<p>{/* parameters: GPUAsOfJoin generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuasofjoin-parameters"><code>GPUAsOfJoin</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUAsOfJoin</code>.</p>
<ul>
<li>Packer: <code>getGPUAsOfJoinParameterValues(tolerance)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>tolerance</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUAsOfJoinParameterValues(tolerance)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>tolerance</code> (<code>bigint</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUAsOfJoinParameterValues(tolerance)</code>, writes the <code>uint32 | float32</code> parameter view.
<ul>
<li><code>tolerance</code> (<code>number | bigint</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuintervaloverlapjoin"><code>GPUIntervalOverlapJoin</code></h2>
<p>Import <code>GPUIntervalOverlapJoin</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> and add
it with <code>graph.add(new GPUIntervalOverlapJoin(props))</code>. Both tables can be unsorted. For two
eligible intervals written as <code>[start, end)</code>, a pair exists when each starts strictly before
the other ends. Intervals that only touch at an endpoint produce no pair. Both endpoints are
required for eligibility.</p>
<ul>
<li>Supply <code>leftStarts</code>, <code>leftEnds</code>, <code>rightStarts</code> and <code>rightEnds</code> as single packed <code>uint32x2</code>
views with the low word first and a signed two's-complement high word. All endpoints share
one tick unit and epoch. Supply <code>temporalContext</code> to describe them when available. Use zero
in a side's optional packed <code>uint32</code> mask for filtered rows or missing endpoints.</li>
<li>Supply equally sized packed <code>uint32</code> <code>output.leftRows</code> and <code>output.rightRows</code> views.
They receive original zero-based table row indices. For opaque <code>uint32</code> identities, pair
<code>leftSourceIds</code> with capacity-matched <code>output.leftIds</code>, and <code>rightSourceIds</code> with
capacity-matched <code>output.rightIds</code>. Each identity route is optional.</li>
<li>Each pair belongs to the earlier-starting interval. The left side owns ties. Pairs from
left owners come first in original left row order, followed by right owners in original
right row order. Within an owner, pairs follow the opposite start time, with opposite
original row order breaking ties.</li>
</ul>
<p>Supply a one-row <code>uint32</code> view for each status field. The three row diagnostics count across
both tables. Those rows are excluded from the join.</p>
<table>
<thead>
<tr>
<th><code>output.status</code> field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of pairs written. Only this prefix of each pair output is current. The tail keeps its prior bytes.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Total eligible pair count, capped at <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when pair capacity is too small, otherwise zero.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when every eligible pair was written, including a complete empty result.</td>
</tr>
<tr>
<td><code>maskedCount</code></td>
<td>Rows with a zero mask, including caller-marked missing endpoints. Masking takes precedence over endpoint diagnostics.</td>
</tr>
<tr>
<td><code>emptyCount</code></td>
<td>Unmasked rows whose start equals their end.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Unmasked rows whose start is after their end.</td>
</tr>
</tbody>
</table>
<p>Zero pair capacity publishes counts and diagnostics without emitting pair rows. An empty side
still produces diagnostics and a complete empty result. Every supplied view belongs to the
target graph. Use separate input and output buffers. Writable outputs may share one graph
handle through disjoint aligned views. Storage binding limits apply to views the selected
execution path binds. Pair destinations and source-ID inputs stay unbound with zero capacity
or an empty side.</p>
<p>The construction ceilings are 16,777,215 rows per side and 1,073,741,823 pair slots, subject
to device buffer and storage binding limits. The join uses the opposite start index to count
matching pairs, with graph scratch proportional to the total input row count. Materialization
writes only the prefix that fits. The contributor publishes GPU-resident outputs.</p>
<h3 id="gpuintervaloverlapjoin-parameters"><code>GPUIntervalOverlapJoin</code> parameters</h3>
<ul>
<li>Per frame (no recompile) the contents of the endpoint, mask and source-ID views can change.</li>
<li>Compile-time props include the ID, temporal context, view layouts, row counts, pair capacity
and optional port presence. Construction captures the original views.</li>
<li>The join has no configuration packer. <code>getInt64TimeWords</code> converts <code>BigInt64Array</code> endpoint
data into input words.</li>
</ul>
<p>{/* lens:GPUIntervalOverlapJoin */}</p>
<h2 id="gpupartitionwindows"><code>GPUPartitionWindows</code></h2>
<p>Add <code>new GPUPartitionWindows(props)</code> to a command graph to compute rank, lag, lead and a
running total over a single unsorted table. All input columns use the original row order.
Every row participates, and each result is written to its original row index.</p>
<ul>
<li><code>partitionIds</code> is one packed <code>uint32</code> per row. The sentinel <code>0xffffffff</code> forms the SQL NULL
partition. Other IDs can be sparse.</li>
<li><code>timestamps</code> holds ascending sort keys as <code>float32</code> relative ticks or signed Int64 words in
<code>uint32x2</code>, low word first. The input can arrive in any order. Optional <code>temporalContext</code>
describes the common time axis and must match the encoding. Both signs of float32 zero
compare equal. Nonfinite float32 timestamps and rows with zero <code>timestampValidity</code> sort
last within the partition. All null timestamps in a partition are peers.</li>
<li><code>values</code> holds packed <code>float32</code> observations. NaN, either infinity and observations with
zero <code>observationValidity</code> are SQL NULL. Both optional validity inputs are packed <code>uint32</code>
views with one word per input row.</li>
<li><code>output.rank</code> is a one-based <code>uint32</code> rank with gaps. Peers share a rank based on timestamp
equality within their partition. For <code>output.lag</code>, <code>output.lead</code> and <code>output.sum</code>, timestamp
peers are ordered by ascending original row index.</li>
<li><code>output.lag</code> and <code>output.lead</code> count null observations toward the offset and write canonical
NaN for a null or missing neighbor. Both offsets default to one when <code>parameters</code> is omitted.
To change them per submission, write
<code>getGPUPartitionWindowParameterValues(lagOffset, leadOffset)</code> to the two-word <code>uint32</code> view.
Each offset is an unsigned 32-bit integer. Zero selects the current row.</li>
<li><code>output.sum</code> uses <code>ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW</code>. It skips null
observations and writes canonical NaN for an all-null prefix. Each exact prefix is rounded
once to binary32, ties to even. Overflow writes signed infinity, and later cancellation can
bring a later prefix back into range. Lag, lead and sum are packed <code>float32</code> outputs.</li>
<li><code>output.validity</code> stores packed <code>uint32x3</code> flags in lag, lead, sum order. Each flag is one for a
finite result and zero for a null or unrepresentable result. The one-word <code>output.status.count</code>
receives the original row count, including rows with null results. Extra row-output capacity
stays untouched.</li>
</ul>
<p>For a nonempty table, use separate active input and output buffers and disjoint, aligned
active output ranges. An empty submission binds and writes only the count. The count word's
logical bytes must be disjoint from every nonempty view, including spare output capacity and
the optional parameter words. Zero-length end-of-buffer views are allowed.</p>
<p>The encoding, context, view lengths, layouts and optional-view presence are fixed for a
contributor. Input contents and offsets can change between submissions. The published stable
<code>GPUSort</code> carries original row indices. Two published segmented <code>GPUScan</code> passes find offsets
within each partition and within each peer group for rank. The prefix tree merges adjacent
partial sums at doubling strides within each partition. The results stay in caller-owned
buffers without readback.</p>
<p>The operator supports up to 1,048,576 rows, subject to device buffer and storage binding
limits. The exact prefix uses up to two 44-byte-per-row scratch buffers and 20 merge
dispatches. A dispatch uses at most eight storage bindings. The running sum has the single
inclusive row frame described above. General <code>RANGE</code> frames and moving aggregates remain
open.</p>
<p>The DuckDB comparison fixture uses original tables and the explicit SQL row frame with
small values. The BigInt oracle specifies binary32 rounding, subnormals and recovery from
overflow. DuckDB uses its own floating-point accumulation.</p>
<p>{/* lens:GPUPartitionWindows */}</p>
<p>{/* parameters: GPUPartitionWindows generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupartitionwindows-parameters"><code>GPUPartitionWindows</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUPartitionWindows</code>.</p>
<ul>
<li>Packer: <code>getGPUPartitionWindowParameterValues(lagOffset?, leadOffset?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>lagOffset</code> (<code>unknown</code>)</li>
<li><code>leadOffset</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuembeddingmixture"><code>GPUEmbeddingMixture</code></h2>
<p>Import <code>GPUEmbeddingMixture</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>. It fits a
diagonal Gaussian mixture to packed embedding rows by float32 expectation–maximization (EM).
Each submission starts from the caller's supplied model and normalizes its initial weights.
The fit is local to that initialization. Layouts, view bindings and mask presence are fixed at
construction. The caller can rewrite all view contents between submissions.</p>
<p>For N rows, D dimensions and K components, supply <code>vectors</code> as N × D scalar float32 values in
row-major order and an optional N-word uint32 <code>mask</code>. Zero mask entries skip the row before
numeric validation. Supply K scalar float32 <code>initialWeights</code> and K × D scalar float32 values
each for <code>initialMeans</code> and <code>initialVariance</code>, with dimension as the inner index.
Usable vector values and initial means have magnitude at most 2^30. Initial variances
lie in [2^-32, 2^63]. Weights are zero or in [2^-120, 1], with at least one positive weight.</p>
<p>Pack <code>regularization</code> and <code>tolerance</code> with <code>getGPUEmbeddingMixtureParameterValues</code> into a
two-word float32 <code>GPUParameterBuffer</code> and bind it as <code>parameters</code>. Regularization is additive
in squared embedding units, in [2^-32, 2^60]. The absolute tolerance must be finite and
nonnegative. Zero disables early stopping.</p>
<p>Allocate the destinations and use <code>graph.add(new GPUEmbeddingMixture(props))</code>:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Scalar format</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>labels</code></td>
<td>uint32</td>
<td>N component indices in source order. Ties choose the lowest index.</td>
</tr>
<tr>
<td><code>responsibilities</code></td>
<td>float32</td>
<td>N × K posterior probabilities, indexed by row × K + component.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>float32</td>
<td>K fitted weights in initialization order.</td>
</tr>
<tr>
<td><code>means</code>, <code>variance</code></td>
<td>float32</td>
<td>K × D values each in component-major order.</td>
</tr>
<tr>
<td><code>logLikelihood</code></td>
<td>float32</td>
<td>One total natural log likelihood over usable rows under the published model.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>uint32</td>
<td>One word for the fitted model, including a finite budget-limited result.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>uint32</td>
<td>One word per field: <code>invalidCount</code>, <code>emptyComponentCount</code>, <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>.</td>
</tr>
</tbody>
</table>
<p>Use packed views, keep writable aligned binding ranges disjoint, and use separate physical
buffers for inputs and outputs. The graph writes its destinations without internal readback.</p>
<p>Each EM update uses the previous posteriors to fit weighted means and centered population
variances, then evaluates the updated model. Weighted sums and mean offsets carry rounding
corrections through the lane tree and across tiles, including the correction lost by subtracting
the anchor. Variance uses the anchor and weighted offset before rounding the published mean.
Component-relative scoring cancels common feature penalties before summing contrasts for
log-sum-exp. Float32 can still leave distinct densities unresolved in extreme tails.
Identical densities reduce to prior odds.</p>
<p>Convergence tests the absolute mean of per-row log-likelihood changes against a strict
tolerance, using a common per-row density reference. The published total is independently
rounded and may repeat across successive updates. A component with effective mass no greater
than 2^-24 retains its mean and variance and receives zero weight on update.
<code>emptyComponentCount</code> counts such components in the published evaluation. With
<code>maximumIterations: 0</code> the initial model is evaluated once. A valid unconverged budget exit
publishes the current model, likelihood and posteriors with <code>iterationLimitReached: 1</code>.</p>
<p>Masked rows and nonfinite or out-of-range unmasked rows receive label <code>0xffffffff</code> and zero
responsibilities. <code>invalidCount</code> counts rejected unmasked rows. Invalid initialization, invalid
settings or an empty usable set publish missing row outputs, NaN fitted parameters and
likelihood, and zero validity, iteration, convergence, budget-exit and empty-component words.</p>
<p><code>rowCount</code> is 1–65,536, <code>dimensions</code> 1–128, <code>componentCount</code> 1–16 and <code>maximumIterations</code>
0–64 (default 16). Their row, dimension and component product must be at most 16,777,216 per
sweep. The longest declaration has 648 command nodes. Caller views and scratch must fit device
buffer and binding limits. The reductions use 256 threads and the declaration requires eight
storage bindings per dispatch. Scratch resource IDs use the contributor prefix with numbered
suffixes for collisions. The contributor ID must be unique within the graph.</p>
<p>The standalone scikit-learn fixture compares one update with matched initial parameters and
regularization, aligning component IDs after reversing initialization. The published total
corresponds to summing <code>score_samples</code> over the usable rows.</p>
<p>{/* lens:GPUEmbeddingMixture */}</p>
<p>{/* parameters: GPUEmbeddingMixture generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuembeddingmixture-parameters"><code>GPUEmbeddingMixture</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUEmbeddingMixture</code>.</p>
<ul>
<li>Packer: <code>getGPUEmbeddingMixtureParameterValues({ regularization = 1e-6, tolerance = 1e-4 }?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEmbeddingMixtureParameterValues({   regularization = 1e-6,   tolerance = 1e-4 }?)</code>:</p>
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
<td><code>regularization</code> (optional)</td>
<td><code>number</code></td>
<td>Additive diagonal regularization, default 1e-6.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute change threshold on mean log likelihood, default 1e-4. Zero disables early stop.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvariogram-gpuspatialcorrelogram-gpuripley-gpuripleydistancefunctions-and-gpupointpatternindices"><code>GPUVariogram</code>, <code>GPUSpatialCorrelogram</code>, <code>GPURipley</code>, <code>GPURipleyDistanceFunctions</code>, and <code>GPUPointPatternIndices</code></h2>
<p>Every contributor here accepts at most <code>getGPUPairStatisticsMaximumRowCount(device)</code> (11,184,810 on a default device, never above 2^24 - 1) <code>positions</code>
rows: the cell-sorted points table holds 12 bytes per row and must fit one 128 MiB storage binding.</p>
<p>Pair statistics over planar points share one deterministic pair-histogram pass: rows are sorted
into a per-frame lattice whose cells are at least the per-frame <code>maximumDistance</code> wide, one thread
per included row visits the 3x3 cell neighbourhood, and each pair adds integer amounts into
per-workgroup shared-memory 64-bit accumulators that are then added into global 64-bit
accumulators. Float terms are fixed point (a bounded term such as a distance maps its maximum to
2^24; the variogram and correlogram unit comes from the typical term, see below, never from the
maximum), so every result is exact or has a documented fixed-point bound, independent of
scheduling, and bitwise reproducible. In <code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code> a 64-bit sum that
would wrap raises the optional <code>output.status.overflow</code> word (<code>readPairOverflow</code>) instead of wrapping
silently. Pair counts saturate at <code>0xffffffff</code>. <code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code> raise
<code>output.status.overflow</code> for a count at or above <code>0xffffffff</code>, including the exactly representable
boundary: their scalar writers inspect the already-clamped counts.
<code>GPUCrossVariogram</code>, <code>GPUSpaceTimeVariogram</code> and
<code>GPUMarkedPointStatistics</code> instead set status 3 in their per-bin <code>status</code> view. <code>GPURipley</code>,
<code>GPURipleyEnvelope</code>, <code>GPURipleyDistanceFunctions</code> and <code>GPUPointPatternIndices</code> publish no overflow
or saturation word. Every pair-statistics input and output is a single packed view; chunked vectors
are rejected.
When <code>maximumDistance</code> covers the extent the pass is a plain all-pairs loop. A row is included when
its mask is nonzero, its value (if any) finite and its position finite and inside the per-frame
<code>bounds</code>. Parameters (<code>[minX, minY, maxX, maxY, maximumDistance, ...]</code>) are per-frame, packed from a
<code>GPU&#x3C;Class>Settings</code> object (<code>GPUVariogramSettings</code>, <code>GPUSpatialCorrelogramSettings</code>,
<code>GPURipleySettings</code>, <code>GPURipleyDistanceFunctionsSettings</code>, <code>GPUPointPatternIndicesSettings</code>) by
<code>getGPU&#x3C;Class>ParameterValues(settings)</code>; bin counts and the set of outputs are compile-time. The
packers check each value after rounding to float32 (<code>Math.fround</code>), because that is what the
shaders read. They throw, with the class name first, when a finite value would overflow to
infinity or a positive distance, lag, bandwidth or guard width would round to 0. The space-time K
packer also throws when strictly ordered bounds or time-window edges would round to the same value:
bounds <code>[1e7, 0, 1e7 + 0.25, 1]</code> pack to a zero X extent. Recenter such coordinates on a local
origin. Every caller-owned output view goes in one <code>output</code> prop (<code>GPUVariogramOutput</code>,
<code>GPUSpatialCorrelogramOutput</code>, <code>GPURipleyOutput</code>, <code>GPURipleyEnvelopeOutput</code>,
<code>GPURipleyDistanceFunctionsOutput</code>, <code>GPUPointPatternIndicesOutput</code>); only <code>GPUVariogramOutput</code>
and <code>GPUSpatialCorrelogramOutput</code> carry the optional <code>overflow</code> status word.</p>
<p>When adding multiple variogram or correlogram instances to one graph, give each a distinct <code>id</code>.
Ordinary declarations prefer <code>&#x3C;id>-internal-statistics</code> and use the first free numbered
suffix when that ID is occupied.
For recorded lens declarations with kernel recording enabled, the matching graph and contributor
pairs <code>gpu-dataframe.variogram</code> / <code>variogram</code> and <code>gpu-dataframe.spatial-correlogram</code> /
<code>spatial-correlogram</code> request <code>&#x3C;id>-statistics</code> first. On a collision, they try
<code>&#x3C;id>-internal-statistics</code> and then its numbered suffixes starting at <code>-1</code>.</p>
<p>All five classes (and <code>GPURipleyEnvelope</code>) take an optional <code>spatialContext</code> and are planar only:
distances and window areas are Euclidean in the units of <code>positions</code>. Omitting it means native
planar coordinates; a <code>longitude-latitude</code> context throws at construction ("project positions to a
planar frame first"), because degrees give latitude-dependent distances, wrong areas and biased
indices. The resolved context is exposed as <code>spatialContext</code>. By default the window is the <code>bounds</code>
rectangle. <code>GPURipley</code>, <code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code> also accept a compile-time
<code>studyWindow</code> prepared by <code>GPUStudyWindowPreparation</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Add the preparation to the same graph before the consumer and use
<code>bounds: 'study-window'</code> (<code>GPUPairStatisticsBounds</code>) in the per-frame settings. The GPU copies the
parameters and replaces the bounds with the prepared polygon's bbox; the original buffer is unchanged.
The window and points must share a planar spatial context. Windows may contain holes and disjoint
components, but must be valid, without self-intersections or overlapping polygons; consider
<code>GPUGeometryValidity</code> before preparation. <code>studyWindow</code> exposes the resolved handle or <code>'rectangle'</code>.
Passing <code>bounds: 'study-window'</code> to a rectangle-mode operator produces NaN statistics; unusable polygon
windows exclude every row. For an irregular study area, using its bbox as the observation window
instead of the polygon overstates the area and can make a pattern look clustered.
<code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code> measure distance and reject <code>local-lambert-equal-area</code> frames.
Ripley statistics (including distance functions and envelopes) and point-pattern indices combine distance
and window area, so neither local frame is exact: use an azimuthal-equidistant frame only where its area
distortion is negligible, or use a projected CRS.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUVariogram, getGPUVariogramParameterValues, fitVariogramModelWithDiagnostics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> semivariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pairCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pairOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one word</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> semivarianceReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pairCountReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflowReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUVariogram</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, values, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], lagCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">24</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, directionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {semivariances, pairCounts, meanDistances, status: {overflow: pairOverflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUVariogramParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({bounds, maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sectorOffsetRadians: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After submission, read pairOverflow alongside the three bin arrays before fitting.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitCompleteVariogram</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">semivariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">pairCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflowReadback</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (overflowReadback.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> overflowReadback[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Empirical variogram is incomplete or its overflow readback is missing'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (distances.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> semivariances.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> distances.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> pairCounts.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      distances.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 24</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Read exactly all 96 empirical bins before fitting'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> bin </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; bin </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> pairCounts.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; bin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (pairCounts[bin] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">></span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isFinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(distances[bin]) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isFinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(semivariances[bin]))) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`Empirical bin \${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bin</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} has no finite distance or semivariance\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitVariogramModelWithDiagnostics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({distances, semivariances, pairCounts}, {model: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spherical'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitCompleteVariogram</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(distances, semivarianceReadback, pairCountReadback, overflowReadback);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> model</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.model; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// nugget, sill, range</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">atBoundary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">logRangeBracket</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">converged</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit;</span></span></code></pre>
<p><code>maximumDistance</code> is a distance cutoff for variograms. <code>GPUPointPatternIndices</code> instead uses
<code>indexCellSizeHint</code>, a positive hint in planar position units that changes search work, never
nearest distances. With points <code>(0,0)</code>, <code>(3,0)</code> inside bounds <code>[-1,-1,4,1]</code>, a hint of 1 still
gives nearest distances <code>[3,3]</code>; a variogram <code>maximumDistance: 1</code> excludes that pair entirely.
<code>sectorOffsetRadians</code> is an undirected sector <strong>edge</strong>, radians counterclockwise from +X modulo
pi. A 90-degree offset is <code>Math.PI / 2</code>. <code>analyticAlternative</code> accepts <code>'two-sided'</code>,
<code>'greater'</code> or <code>'lesser'</code>.</p>
<p>For ordinary <code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code>, IQR and moments now use the same
complete-case spatial population: caller mask nonzero, finite value, finite X/Y inside the
inclusive bounds and, when supplied, inside the polygon study window. Spatially excluded
outliers cannot change precision. An admitted isolated point still enters global scales even
when it contributes no lag pair. Space-time additionally requires both values and time to be
finite, as detailed below. Variogram edge ties compare float32/integer products consistently on
both lag axes. Fit models and weighting modes are validated before execution.</p>
<p>The public dataframe <code>fitVariogramModel</code> returns coefficients directly;
<code>fitVariogramModelWithDiagnostics</code> returns <code>.model</code> plus <code>atBoundary</code>, <code>logRangeBracket</code> and
<code>converged</code>. Read the fitted coefficients on <code>.model</code> when requesting diagnostics.</p>
<ul>
<li><code>GPUVariogram</code>: polygon windows filter rows only; no area or edge correction is applied.
Matheron semivariance, pair count, mean lag distance and Cressie-Hawkins robust
semivariance per lag and optional azimuth sector (<code>directionCount</code> equal sectors over <code>[0, pi)</code>
from a per-frame <code>sectorOffsetRadians</code>; a pair of coincident points has no direction and is counted
in sector 0). The robust estimator is
<code>(mean |z_i - z_j|^(1/2))^4 / (2 (0.457 + 0.494 / N + 0.045 / N^2))</code>, the Cressie and Hawkins
(1980) correction that scikit-gstat evaluates; the <code>0.045 / N^2</code> term lowers a one-pair bin by
4.7 % against the two-term form. Matheron precision: a term <code>(z_i - z_j)^2 / 2</code> is scaled by
<code>2^24 / u</code> and rounded to an integer, where <code>u</code> is the robust variance <code>(IQR / 1.349)^2</code> of the
included values (exact quartiles), clamped to at most the population variance, so the absolute
error of a bin mean is at most <code>u * 2^-25</code> (never more than <code>variance * 2^-25</code>, itself below the
former <code>(max - min)^2 * 2^-26</code>) plus f32 rounding of the term. The former unit
<code>2^24 / (0.5 * (max - min)^2)</code> rounded every typical term to 0 once one outlier or sentinel
stretched the range (-83% at an isolated outlier of 2e4 standard deviations on 4000 points,
-100% at 1e5) with no status. Terms above 256 <code>u</code> (a difference beyond 22 standard deviations)
are added exactly in a second 64-bit channel at <code>2^12</code> units, with relative error at most
<code>2^-21</code>; the worst-case relative error of <code>gamma</code> per bin is <code>max(u * 2^-25 / gamma, 5e-7 + 2^-24)</code>. Capacity is <code>2^40 u</code> for the first channel and <code>2^52 u</code> for the second. The optional
<code>overflow</code> output is 1 when a sum or clamped term (<code>2^51 u</code>) left its range, or a pair count
reaches <code>0xffffffff</code> (including that exact count). Larger counts saturate there; previously the
count wrapped modulo 2^32 and became the <code>N_h</code> weight of the fit.
The Cressie-Hawkins channel scales with <code>sqrt(max - min)</code>. The pass uses 4
channels per bin (5 with <code>robustSemivariances</code>), so <code>lagCount * directionCount</code> is at most 512
(409 with the robust channel). Model fitting is CPU post-processing: <code>fitVariogramModel</code> runs on
the CPU over the read-back bins (the <code>distances</code>, <code>semivariances</code> and <code>pairCounts</code> arrays must
have equal lengths, as must the four arrays of <code>fitSpaceTimeVariogramModel</code>; unequal lengths
throw, where they used to fit only the shortest prefix), fits spherical, exponential or Gaussian models
(practical-range convention) with Cressie, pair-count or uniform weights, and should be skipped
when <code>output.status.overflow</code> is 1. The Matheron and Cressie-Hawkins bins, pair counts and mean distances are
checked against scikit-gstat 1.0.24 (including an embedded 2e4 sentinel) by the committed
generator <code>test/oracles/dataframe-variogram.py</code>, with tolerances derived from the bounds above.</li>
<li><code>GPUSpatialCorrelogram</code>: polygon windows filter rows only; no area or edge correction is applied.
Global Moran's I per distance band (<code>'cumulative'</code> bands as PySAL
<code>DistanceBand</code> / ArcGIS Incremental Spatial Autocorrelation, or <code>'annulus'</code>), with <code>E[I]</code>,
normality or randomization variance (per-frame), z, p, unordered pair counts, and
<code>[firstPeakBand, maximumBand]</code>. Variances lost to f32 cancellation (for example a band holding
every pair) are NaN. Pair products use the same typical-term unit as the variogram, <code>2^24 / u</code>
with <code>u</code> the robust variance (the former <code>2^24 / max|c|^2</code> rounded every product to 0, so <code>I</code> was
0, once one outlier or sentinel dominated), so <code>|I|</code> errs by at most <code>2^-25 * u / variance</code> plus
<code>2^-21</code> of the contribution of products above 256 <code>u</code>, which are summed exactly in a second
channel. The optional <code>overflow</code> output is 1 when a product sum or clamped product left its
range, or a band pair count reaches <code>0xffffffff</code> (including that exact count; larger counts saturate).
Both this scalar and the variogram overflow scalar are rewritten on every encoding, including
writing zero when no arithmetic loss occurred and every count is below <code>0xffffffff</code>;
callers must inspect the flag independently of whether the neighboring numerical outputs are finite.
Tiny positive units use exponent-separated term scaling and matching decoding when <code>2^24 / u</code>
is not representable in float32. A bounded term therefore does not raise overflow merely because
an intermediate reciprocal would overflow; the existing variance floor and channel capacities
still apply. Adaptive units below the normal float32 range are stored as a scaled value and
binary exponent, so flushing subnormal storage cannot turn a usable column into a constant.
Randomization kurtosis scales centered values and their second moment by consistent binary
powers before forming the dimensionless fourth-moment ratio. This also keeps the reported
kurtosis, randomization variance and z-score invariant under small amplitude rescaling.</li>
<li><code>GPURipley</code>: K, L, L - r and an annulus pair-correlation estimate over <code>radiusCount</code> radii in a
rectangle or prepared polygon window, with <code>'none'</code>, <code>'border'</code> (reduced sample, spatstat <code>Kest</code>
border estimator
with <code>lambda = n / A</code>, so <code>K = A * numerator / (n * borderCount)</code>) or <code>'isotropic'</code> (Ripley 1977
weights capped at 100 like spatstat <code>edge.Ripley</code> <code>maxweight</code>) edge correction
switchable per frame. Border <code>K</code> changed from <code>lambda = (n - 1) / A</code> to <code>n / A</code> to match spatstat,
which lowers it by the factor <code>(n - 1) / n</code>. The isotropic rectangle formula is exact at every
radius (checked against brute-force circle sampling), so there is no radius guard; the practical
limits are variance and the weight cap, which biases <code>K</code> low once less than 1% of a circle is
inside, so keep <code>maximumDistance</code> well below the shorter window side (spatstat's default <code>rmax</code> is
a quarter of it). Polygon mode uses the polygon area, the distance to its boundary for border
correction, and an oriented-edge fan sum for the isotropic circle fraction. Interior circles use
weight 1 without an edge scan. The same weight cap of 100 applies. The pair correlation is an
unsmoothed annulus difference and is noisy.</li>
<li><code>GPURipleyEnvelope</code>: <code>studyWindow</code> defaults to <code>'rectangle'</code>; pass a valid, non-overlapping
polygon prepared by <code>GPUStudyWindowPreparation</code> in the same planar frame and pack
<code>bounds: 'study-window'</code> to use its bbox, inclusion rule and area. The observed pass and every
simulation must share this window. Monte Carlo CSR envelopes of K, L or <code>L - r</code> (<code>statistic</code>, default
<code>'l-minus-r'</code>), with <code>simulationCount</code> (at most 199) binomial CSR patterns of the observed
included count <code>n</code>, drawn with Philox from the per-frame <code>seed</code> (<code>getGPURipleyParameterValues({.., seed})</code>, a uint32 stored as a word) and measured by a full <code>GPURipley</code> pass each, with the same window,
radii and edge correction, without CPU readback. Outputs (<code>output</code>): <code>lower</code> / <code>upper</code> (pointwise: the
<code>rank</code>-th smallest / largest simulated value, spatstat <code>envelope(nrank)</code>, not simultaneous),
<code>globalLower</code> / <code>globalUpper</code> (Ripley 1981; Baddeley et al. 2014: <code>L(r) = r</code> plus or minus the
<code>rank</code>-th largest <code>max_r |L_j(r) - r|</code>, a simultaneous test of level <code>rank / (simulationCount + 1)</code>),
<code>theoretical</code>, and <code>statistics</code> <code>[n, validSimulationCount, observedMaximumDeviation, criticalMaximumDeviation, pValue, rank]</code> with the maximum absolute deviation (MAD) Monte Carlo
p-value <code>(1 + #{T_j >= T_obs}) / (s + 1)</code> when <code>observedK</code> (an input, the observed <code>GPURipley</code> <code>output.k</code>) is given.
Cost is <code>simulationCount + 1</code> times one K pass and about 25 graph nodes per simulation; the graph
aliases transient buffers across simulations. The simulation index is a GPU counter word, not an
override constant, so every simulation shares the same pipelines (an override still compiles one
pipeline per value). Radii where an estimate is NaN are skipped per
curve, so prefer <code>'isotropic'</code> or <code>'none'</code> for exact Monte Carlo validity. Cross-type K and
inhomogeneous K (Kinhom) are not implemented. Polygon simulations uniformly choose an equal-area
sampler cell, draw a point within it, and reject points outside boundary cells; each rejection
restarts from the cell draw. Philox uses <code>(row, simulationIndex, attempt, 0)</code>. Compile-time
<code>maximumAttempts</code> defaults to 32 and must be an integer in <code>[1, 256]</code>. Failed draws are masked;
optional <code>output.unplacedCount</code> is one uint32 word totaling failures across simulations, cleared
each encoding. An empty sampler or unusable window cannot place points. Undefined curves remain
NaN. Rectangle draws retain their original attempt-0 sequence. Using <code>'study-window'</code> bounds
without a polygon produces NaN statistics.
For a valid finite rectangle, uniform placement has no rejection and <code>unplacedCount</code> is zero,
including in the rectangle-only GPU and CPU operation forms. The GPU still writes that zero
to the caller-owned output on every encoding.
Both operation forms require the resolved position-row count to equal the declared <code>rowCount</code>;
a mismatch is rejected before computation. Both forms snapshot caller props at construction;
later mutation does not alter that row contract or deferred execution. Oversized <code>unplacedCount</code> views retain their trailing
caller data: only the first uint32 word is cleared and written.</li>
<li><code>GPURipleyDistanceFunctions</code>: the distance functions next to <code>GPURipley</code> (spatstat <code>Gest</code>, <code>Fest</code>,
<code>Jest</code>). <code>G</code> is the nearest-neighbour distance function of the events, <code>F</code> the empty-space function
over a <code>referenceGrid</code> lattice of reference locations, and <code>J = (1 - G) / (1 - F)</code> (below 1 is
clustered, above 1 regular). <code>parameters</code> (<code>getGPURipleyDistanceFunctionsParameterValues</code>, from a <code>GPURipleyDistanceFunctionsSettings</code>) hold <code>bounds</code>,
<code>maximumDistance</code> and <code>edgeCorrection</code> (<code>'border'</code>, the default, <code>'kaplan-meier'</code>, <code>'hanisch'</code> or
<code>'none'</code>, switchable per frame without recompiling); <code>gridSize</code>, <code>referenceGrid</code> and <code>radiusCount</code> are
compile-time. Outputs (<code>output.g</code>, <code>output.f</code>, <code>output.j</code>, <code>output.radii</code>; at least one of <code>g</code>, <code>f</code>, <code>j</code>) hold NaN where a value is undefined. Integer atomics
keep it bitwise reproducible; the F pass sums each workgroup's reference locations in workgroup
memory and adds one exact 64-bit partial per bin and workgroup. <code>'border'</code> is spatstat <code>rs</code>. <code>'kaplan-meier'</code> is spatstat <code>km</code>, with hazards
binned on the radius grid, exact including the censoring of points that have no neighbor within
<code>maximumDistance</code>. <code>'hanisch'</code> is spatstat <code>han</code> for G and Chiu-Stoyan style weights for F, with 14-bit
fixed-point weights (relative error about 1e-4); a point with no neighbor within <code>maximumDistance</code> but a
border distance of at least <code>maximumDistance</code> enters the denominator at <code>d = maximumDistance</code>. That is
too little weight when the point is uncensored (G too high) and too much when it is censored (G too low:
two such points beside one close pair give 0.44 where the Hanisch estimator is 1). The estimate is exact
when every point has a neighbor in range, so set <code>maximumDistance</code> to at least the largest
nearest-neighbor distance when it matters. The corrections are checked against an f64
oracle written from the spatstat definitions, not against spatstat itself. Alternatively, compile
<code>hanischSearch: 'exact'</code> for a rectangle to include uncensored nearest distances beyond the last
reported radius in the denominator, retaining the same 14-bit weights and area-ratio cap of 1024.
Its ring search can visit every included event per unresolved event or reference location;
polygon windows retain the capped search. K and L (<code>GPURipley</code>) have
no Kaplan-Meier or Hanisch option. The pass uses 8 channels per radius (a <code>radiusCount</code> of 256 still fits
the default 16 KB of workgroup memory exactly). F depends on the reference lattice, so keep it coprime with the
window so no reference location sits exactly on a radius. <code>studyWindow</code> accepts a valid polygon
prepared by <code>GPUStudyWindowPreparation</code> in the same planar frame (default <code>'rectangle'</code>). Pack
<code>bounds: 'study-window'</code>: the effective bbox sizes the search and reference lattices, while event
inclusion and border/Kaplan-Meier censoring use the polygon boundary, including holes. F counts
only reference cell centres inside the polygon. Polygon Hanisch estimates eroded area as
<code>A * insideReferencesWithBorderDistanceAtLeast(r) / insideReferenceCount</code>, using an integer
histogram with <code>4 * radiusCount</code> sub-slots and linear interpolation at each nearest distance.
This pass also runs for G-only output. Refine <code>referenceGrid</code> to improve the area estimate; the
weight cap remains 1024. An empty inside reference set gives NaN F and J. <code>'study-window'</code> bounds
in rectangle mode give NaN statistics; the existing rectangle shaders and draws are unchanged.</li>
<li>Rectangle Hanisch worked fixture: in <code>[0,10]²</code>, events (3,3),(3.5,3),(1.5,8),(8.5,8),
maximumDistance 1, the close pair has nearest distance .5 and weight 100/81 each. The other
two are truly censored, but default capped search assigns weight 100/64 each. Thus capped
G(1) = (2<em>100/81)/(2</em>100/81+2*100/64) = <strong>64/145 ≈ .4413793103448276</strong>; exact G(1) = <strong>1</strong>.
Use the following parameter array for both construction strategies, upload it to their
parameter buffer, and choose <code>hanischSearch: 'capped'</code> or rectangle-only <code>'exact'</code> on the
contributor. The default edge correction is border; changing the search alone is insufficient.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPURipleyDistanceFunctionsParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hanischParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURipleyDistanceFunctionsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  bounds: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, edgeCorrection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'hanisch'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<ul>
<li><code>GPUPointPatternIndices</code>: exact nearest neighbour per row (ring search, ties to the smallest row),
Clark-Evans <code>[n, observed, expected, R, standardError, z, pValue]</code>, and quadrat counts with
<code>[m, mean, variance, varianceToMeanRatio, chiSquare, degreesOfFreedom, pValue]</code>. The per-frame
<code>clarkEvansCorrection</code> defaults to <code>'donnelly'</code> (Donnelly 1978 edge correction for the rectangular
window: <code>expected = 0.5 sqrt(A / n) + (0.0514 + 0.041 / sqrt(n)) P / n</code>, variance
<code>0.0703 A / n^2 + 0.037 P sqrt(A / n^5)</code>, <code>P</code> the perimeter; spatstat uses 0.0412 for the second
constant). The plain infinite-plane index (<code>'none'</code>, <code>0.5 sqrt(A / n)</code>, <code>0.26136 sqrt(A) / n</code>,
pointpats / ArcGIS) overstates clustering in small or elongated windows and is no longer the
default. The per-frame <code>analyticAlternative</code> (default <code>'two-sided'</code>; <code>'greater'</code> tests for regularity in
Clark-Evans and for clustering in the quadrat chi-square, <code>'lesser'</code> the opposite) sets the tail
of both p-values. The quadrat p-value is the regularized incomplete gamma function at every
degree of freedom (float32 series or continued fraction; no normal approximation); assume
expected counts of about 5 or more per quadrat. <code>GPU_CLARK_EVANS_LENGTH</code> and
<code>GPU_QUADRAT_STATISTICS_LENGTH</code> are now 7.
Set compile-time <code>studyWindow</code> to a <code>GPUStudyWindowPreparation</code> added before this consumer in the
same graph and planar frame. Polygon windows must be valid (non-overlapping, non-self-intersecting);
holes and disjoint components are supported. Pack <code>bounds: 'study-window'</code> and explicitly choose
<code>clarkEvansCorrection: 'guard'</code> or <code>'none'</code>; <code>'donnelly'</code> and an omitted correction are rejected.
A polygon kernel given code 1 directly writes NaN expected distance, standard error, ratio, z and p.
Packing <code>'study-window'</code> without a polygon window leaves invalid bounds and undefined statistics.
For <code>'guard'</code> (also valid for rectangles), set a positive finite per-frame <code>guardDistance</code> (slot 7).
Only included points at least that far from every boundary contribute to the observed mean;
their neighbors still come from all included points. With <code>n_focus</code> focus points, the expectation
is <code>0.5 sqrt(A / n)</code> and standard error is <code>0.26136 sqrt(A / (n * n_focus))</code>. Row 0 still reports
all <code>n</code> included points; zero focus points give NaN statistics. Recommend
<code>guardDistance >= 2 / sqrt(lambda)</code>, where <code>lambda = n / A</code>.
Polygon quadrats use a compile-time <code>quadratSamples</code> by <code>quadratSamples</code> sub-cell-centre lattice
(default 16 per axis, positive integer, <code>quadratCount * quadratSamples² &#x3C;= 16777216</code>). Sampled
areas are rescaled to sum to the window area <code>A</code>. Zero-area quadrats are dropped; with
<code>e_q = n * a_q / A</code> and <code>df = m_eff - 1</code>, rows are
<code>[m_eff, n/m_eff, sum((c_q-e_q)²)/df, chiSquare/df, chiSquare, df, pValue]</code>, where
<code>chiSquare = sum((c_q-e_q)²/e_q)</code>. Equal areas preserve the existing rectangle formula exactly.
Optional <code>output.quadratAreas</code> has one float32 area per row-major quadrat (plain cell areas for
rectangles) and requires <code>quadratGrid</code>, just like counts and statistics. Lattice accuracy depends
on <code>quadratSamples</code>; increase it for narrow boundary features. If a quadrat with no area sample
holds points (a strip narrower than the lattice), rows 1 to 4 and 6 are NaN, since spatstat
<code>quadrat.test</code> counts every window point and that quadrat has no expected count; previously its
points stayed in <code>n</code> while the quadrat was dropped, so a strip holding 10 of 100 points read as
chi-square 1.0 (df 1) instead of about 182 (df 2). A point on an interior quadrat edge belongs to
the upper quadrat on every adapter (the index is decided by products, not by a quotient that can
compile as <code>a * (1 / b)</code>). Counts and fixed-order sums are deterministic.</li>
</ul>
<p>Measured on an Apple M3 Pro (headless Chromium), <code>GPUVariogram</code> with 32 lags including the cell
sort: 100k points with 54M pairs in range in 10 ms; 20k points all-pairs (200M pairs) in 12 ms.</p>
<h3 id="gpupointpatternindices"><code>GPUPointPatternIndices</code></h3>
<p>Tests whether points cluster or spread out, from nearest-neighbour distances and a quadrat chi-square over a fixed window.</p>
<p><a href="/luma-contributors/fn/point-pattern-indices">View Point Pattern Indices (result)</a></p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPUPointPatternIndices */}</p>
<p><a href="/luma-contributors/fn/point-pattern-indices">View Point Pattern Indices (datum)</a></p>
<p><a href="/luma-contributors/fn/point-pattern-indices">View Point Pattern Indices (formula)</a></p>
<p><a href="/luma-contributors/fn/point-pattern-indices">View Point Pattern Indices (kernel)</a></p>
<p><a href="/luma-contributors/fn/point-pattern-indices">View Point Pattern Indices (graph)</a></p>
<p>The shared point-neighbour grid uses exact integer cell keys and preserves input row order within
each cell. The walk and the quadrat counts use the same finite positions, inclusive study window
and optional nonzero mask. Each focus row is excluded from its own search. Coincident points on
distinct rows are eligible, and equal squared distances resolve to the smallest input row index.</p>
<p><code>indexCellSizeHint</code> controls cell size and search work. The walk expands through lattice rings and
stops when a conservative lower bound on squared distance to every unseen cell strictly exceeds
the current best squared distance. The initial ceiling can also prune in very wide windows. The
walk can visit the entire grid, and a single-cell lattice scans its complete accepted row span for
each focus row. The index has room for every eligible row, and candidate work can be quadratic in
a dense cell.</p>
<p>Window extents must be finite in float32. The search admits float32 squared distances up to
<code>3.0e38</code> inclusive and guards against overflow in candidate distance arithmetic. For an excluded
row or a row with no eligible neighbour within that ceiling, <code>nearestNeighborIds</code> contains
<code>GPU_NO_NEAREST_NEIGHBOR</code> (<code>0xffffffff</code>) and <code>nearestNeighborDistances</code> contains quiet NaN.
<code>clarkEvans[0]</code> still counts the full accepted population. When a focus row has a missing
distance, the observed mean, ratio, z-score and p-value are NaN. The expected distance and
standard error remain available when their window and population inputs are usable. With guard
correction, this rule applies to focus rows at least <code>guardDistance</code> from the boundary.</p>
<p>Supply at least one position and at most <code>getGPUPairStatisticsMaximumRowCount(device)</code> rows. The
row count and the product of <code>gridSize</code> are each below 2^24. The device must fit the 12-byte
sorted point record for every row in one storage binding. The quadrat grid supports up to 65,536
quadrats, with <code>quadratCount * quadratSamples² &#x3C;= 2^24</code>.</p>
<p>Use disjoint logical byte ranges for all caller-owned outputs and separate their buffers from
<code>positions</code>, <code>parameters</code> and <code>mask</code>. <code>nearestNeighborIds</code> and <code>nearestNeighborDistances</code> are
written in one dispatch and require disjoint aligned storage bindings. Give <code>quadratCounts</code> and
<code>quadratStatistics</code> separate buffers when supplying both, because the statistics dispatch reads the
counts while writing the summary. <code>nearestNeighborIds</code> and <code>quadratCounts</code> can use adjacent ranges
of one buffer because their writes occur in separate dispatches.</p>
<p>{/* parameters: GPUPointPatternIndices generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointpatternindices-parameters"><code>GPUPointPatternIndices</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUPointPatternIndices</code>.</p>
<ul>
<li>Packer: <code>getGPUPointPatternIndicesParameterValues(settings)</code>, writes <code>GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointPatternIndicesParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> window. Rows outside it, or with a non-finite coordinate, are excluded. Its area is the study area of the Clark-Evans index and the quadrats tile it. Use 'study-window' for a prepared polygon; writes NaN bounds until GPU window resolution.</td>
</tr>
<tr>
<td><code>indexCellSizeHint</code></td>
<td><code>number</code></td>
<td>Size hint in planar position units of the neighbor-search cells (cells are at least this wide). It changes search work, never distances. A value near the expected nearest-neighbor distance is fastest.</td>
</tr>
<tr>
<td><code>clarkEvansCorrection</code> (optional)</td>
<td><code>'none' | 'donnelly' | 'guard'</code></td>
<td>Clark-Evans edge correction. Defaults to <code>'donnelly'</code> (Donnelly 1978: expected mean distance <code>0.5 sqrt(A / n) + (0.0514 + 0.041 / sqrt(n)) P / n</code>, variance <code>0.0703 A / n^2 + 0.037 P sqrt(A / n^5)</code>, <code>P</code> the window perimeter), because the plain expectation is biased toward apparent clustering for windows with a large perimeter. <code>'none'</code> gives the classic <code>0.5 sqrt(A / n)</code> with standard error <code>0.26136 sqrt(A) / n</code> (pointpats, ArcGIS). Polygon windows require explicit 'guard' or 'none'. 'guard' uses all included neighbors but averages only the interior focus points.</td>
</tr>
<tr>
<td><code>guardDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Positive finite guard width (slot 7); required for 'guard'. Recommend >= 2 / sqrt(n / A).</td>
</tr>
<tr>
<td><code>analyticAlternative</code> (optional)</td>
<td><code>GPUAnalyticAlternative</code></td>
<td>Tail of the Clark-Evans z-test and the quadrat chi-square test. Defaults to <code>'two-sided'</code>. <code>'greater'</code> tests for a statistic above its complete-spatial-randomness expectation (Clark-Evans: regular; quadrat chi-square: clustered), <code>'lesser'</code> for one below it. The permutation-only tails <code>'folded'</code> and <code>'directed'</code> throw.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuripley"><code>GPURipley</code></h3>
<p>Estimates Ripley's K and L over radii from planar points with an edge correction, in a rectangular window (default) or a valid polygon window prepared with <code>GPUStudyWindowPreparation</code> and <code>bounds: 'study-window'</code>.</p>
<p><a href="/luma-contributors/fn/ripley-k">View Ripley's K and L (result)</a></p>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPURipley */}</p>
<p><a href="/luma-contributors/fn/ripley-k">View Ripley's K and L (datum)</a></p>
<p><a href="/luma-contributors/fn/ripley-k">View Ripley's K and L (formula)</a></p>
<p><a href="/luma-contributors/fn/ripley-k">View Ripley's K and L (kernel)</a></p>
<p><a href="/luma-contributors/fn/ripley-k">View Ripley's K and L (graph)</a></p>
<p>{/* parameters: GPURipley generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuripley-parameters"><code>GPURipley</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPURipley</code>.</p>
<ul>
<li>Packer: <code>getGPURipleyParameterValues(settings)</code>, writes <code>GPU_RIPLEY_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURipleyParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> observation window. Rows outside it, or with a non-finite coordinate, are excluded. Its area is the study area of the estimators. Use <code>'study-window'</code> with a compile-time polygon window; it writes NaN bounds slots.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Largest radius: radius <code>b</code> is <code>maximumDistance * (b + 1) / radiusCount</code>. Keep it well below the shorter window side (spatstat's default is a quarter): K is unbiased at any radius, but its variance grows and the isotropic weight cap biases it low once a circle is mostly outside.</td>
</tr>
<tr>
<td><code>edgeCorrection</code> (optional)</td>
<td><code>'none' | 'border' | 'isotropic'</code></td>
<td>Edge-correction mode. Defaults to <code>'isotropic'</code>.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Monte Carlo seed of <code>GPURipleyEnvelope</code>, a uint32. <code>GPURipley</code> ignores it. Defaults to 0. The same seed reproduces the same simulated patterns exactly.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuripleydistancefunctions"><code>GPURipleyDistanceFunctions</code></h3>
<p>Estimates the nearest-neighbour G, empty-space F and J functions over radii from planar points, border-corrected.</p>
<p><a href="/luma-contributors/fn/ripley-distance-functions">View G, F and J Functions (result)</a></p>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPURipleyDistanceFunctions */}</p>
<p><a href="/luma-contributors/fn/ripley-distance-functions">View G, F and J Functions (datum)</a></p>
<p><a href="/luma-contributors/fn/ripley-distance-functions">View G, F and J Functions (formula)</a></p>
<p><a href="/luma-contributors/fn/ripley-distance-functions">View G, F and J Functions (kernel)</a></p>
<p><a href="/luma-contributors/fn/ripley-distance-functions">View G, F and J Functions (graph)</a></p>
<p>{/* parameters: GPURipleyDistanceFunctions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuripleydistancefunctions-parameters"><code>GPURipleyDistanceFunctions</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPURipleyDistanceFunctions</code>.</p>
<ul>
<li>Packer: <code>getGPURipleyDistanceFunctionsParameterValues(settings)</code>, writes <code>GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURipleyDistanceFunctionsParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> observation window. Events outside it, or with a non-finite coordinate, are excluded. Use 'study-window' for a prepared polygon; its bbox supplies the reference lattice. Only reference centres inside the window count. Rectangle mode with these NaN bounds is undefined.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Largest radius: radius <code>b</code> is <code>maximumDistance * (b + 1) / radiusCount</code>.</td>
</tr>
<tr>
<td><code>edgeCorrection</code> (optional)</td>
<td><code>GPURipleyDistanceEdgeCorrection</code></td>
<td><code>'border'</code> (default) divides by the points farther from the window edge than <code>r</code>; <code>'kaplan-meier'</code> and <code>'hanisch'</code> use every point (see <code>GPURipleyDistanceFunctions</code>).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuripleyenvelope"><code>GPURipleyEnvelope</code></h3>
<p>Simulates complete spatial randomness with a fixed seed and returns pointwise and global envelopes of L - r with a Monte Carlo p-value.</p>
<p>If no simulated curve supplies a usable deviation, the valid simulation count is zero and
inference (<code>pValue</code> and unavailable critical/envelope values) is NaN. The observed deviation and
valid count remain readable; zero usable simulations do not establish a probability of 1.</p>
<p><a href="/luma-contributors/fn/ripley-envelope">View Ripley's Envelope (result)</a></p>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPURipleyEnvelope */}</p>
<p><a href="/luma-contributors/fn/ripley-envelope">View Ripley's Envelope (datum)</a></p>
<p><a href="/luma-contributors/fn/ripley-envelope">View Ripley's Envelope (formula)</a></p>
<p><a href="/luma-contributors/fn/ripley-envelope">View Ripley's Envelope (kernel)</a></p>
<p><a href="/luma-contributors/fn/ripley-envelope">View Ripley's Envelope (graph)</a></p>
<p>{/* parameters: GPURipleyEnvelope generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuripleyenvelope-parameters"><code>GPURipleyEnvelope</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPURipleyEnvelope</code>.</p>
<ul>
<li>Packer: <code>getGPURipleyParameterValues(settings)</code>, writes <code>GPU_RIPLEY_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURipleyParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> observation window. Rows outside it, or with a non-finite coordinate, are excluded. Its area is the study area of the estimators. Use <code>'study-window'</code> with a compile-time polygon window; it writes NaN bounds slots.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Largest radius: radius <code>b</code> is <code>maximumDistance * (b + 1) / radiusCount</code>. Keep it well below the shorter window side (spatstat's default is a quarter): K is unbiased at any radius, but its variance grows and the isotropic weight cap biases it low once a circle is mostly outside.</td>
</tr>
<tr>
<td><code>edgeCorrection</code> (optional)</td>
<td><code>'none' | 'border' | 'isotropic'</code></td>
<td>Edge-correction mode. Defaults to <code>'isotropic'</code>.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Monte Carlo seed of <code>GPURipleyEnvelope</code>, a uint32. <code>GPURipley</code> ignores it. Defaults to 0. The same seed reproduces the same simulated patterns exactly.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialcorrelogram"><code>GPUSpatialCorrelogram</code></h3>
<p>Computes Moran's I per cumulative distance band for a station value, with z-scores and p-values under randomization.</p>
<p><a href="/luma-contributors/fn/spatial-correlogram">View Spatial Correlogram (result)</a></p>
<h4 id="how-it-computes-15">How it computes</h4>
<p>{/* lens:GPUSpatialCorrelogram */}</p>
<p><a href="/luma-contributors/fn/spatial-correlogram">View Spatial Correlogram (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-correlogram">View Spatial Correlogram (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-correlogram">View Spatial Correlogram (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-correlogram">View Spatial Correlogram (graph)</a></p>
<p>{/* parameters: GPUSpatialCorrelogram generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialcorrelogram-parameters"><code>GPUSpatialCorrelogram</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUSpatialCorrelogram</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialCorrelogramParameterValues(settings)</code>, writes <code>GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialCorrelogramParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> extent. Rows outside it, or with a non-finite coordinate or value, are excluded. The extent also sizes the neighbor-search lattice. Use <code>'study-window'</code> with a compile-time polygon window; it writes NaN bounds slots.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Upper distance of the last band. Band <code>b</code> ends at <code>maximumDistance * (b + 1) / bandCount</code>.</td>
</tr>
<tr>
<td><code>varianceAssumption</code> (optional)</td>
<td><code>GPUSpatialCorrelogramVarianceAssumption</code></td>
<td>Variance assumption of the z-scores and p-values. Defaults to <code>'randomization'</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuvariogram"><code>GPUVariogram</code></h3>
<p>Computes the empirical semivariogram of a station value over distance lags, with pair counts and mean pair distances.</p>
<p><a href="/luma-contributors/fn/variogram">View Empirical Variogram (result)</a></p>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPUVariogram */}</p>
<p><a href="/luma-contributors/fn/variogram">View Empirical Variogram (datum)</a></p>
<p><a href="/luma-contributors/fn/variogram">View Empirical Variogram (formula)</a></p>
<p><a href="/luma-contributors/fn/variogram">View Empirical Variogram (kernel)</a></p>
<p><a href="/luma-contributors/fn/variogram">View Empirical Variogram (graph)</a></p>
<p>{/* parameters: GPUVariogram generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuvariogram-parameters"><code>GPUVariogram</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUVariogram</code>.</p>
<ul>
<li>Packer: <code>getGPUVariogramParameterValues(settings)</code>, writes <code>GPU_VARIOGRAM_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVariogramParameterValues</code>:</p>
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
<td><code>GPUPairStatisticsBounds</code></td>
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> extent. Rows outside it, or with a non-finite coordinate or value, are excluded. The extent also sizes the neighbor-search lattice. Use <code>'study-window'</code> with a compile-time polygon window; it writes NaN bounds slots.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Largest lag: pairs farther apart are ignored. Lag bins split <code>[0, maximumDistance]</code>.</td>
</tr>
<tr>
<td><code>sectorOffsetRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Start of the first direction sector, in radians counterclockwise from +x. Sector <code>s</code> holds pairs whose undirected direction (taken modulo pi) minus this offset, again modulo pi, lies in <code>[s * pi / directionCount, (s + 1) * pi / directionCount)</code>. Ignored when <code>directionCount</code> is 1. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpucompositescore"><code>GPUCompositeScore</code></h2>
<p>Scales indicator columns to [0, 1], flips higher-is-worse directions and combines them into one weighted score per row.</p>
<p><a href="/luma-contributors/fn/composite-score">View Composite Score (result)</a></p>
<p><code>GPUCompositeScore</code> builds a composite indicator per row from up to 16 indicator columns
(row-major <code>row * indicatorCount + column</code>), as CARTO's composite-indicator procedures and ArcGIS
index builders do: scale each column, flip "higher is worse" indicators, and combine them. Weights,
directions, the scaler and the aggregation live in a parameter buffer, so weight sliders recolor
every row without rebuilding the graph.</p>
<p>The packer accepts zero weights and finite nonzero weights with a float32 magnitude of at least
<code>2^-100</code>. Geometric-mean weights must be nonnegative. The <code>weights</code> and <code>directions</code> lengths must
be integers in <code>[0, 16]</code>, and <code>epsilon</code> must remain finite and strictly positive after packing.
Validation runs before the destination write and leaves a reusable target unchanged on refusal.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPU_COMPOSITE_SCORE_PARAMETER_LENGTH, GPUCompositeScore, getGPUCompositeScoreParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> indicators</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> score</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> columnStatistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> loadings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> principalComponentSummary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'composite-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_COMPOSITE_SCORE_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCompositeScore</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indicators, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rowCount * 4 float32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    indicatorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    enableRank: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    enablePrincipalComponent: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {score, columnStatistics, loadings, principalComponentSummary}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUCompositeScoreParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    scaler: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rank'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    aggregation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'weighted-sum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directions: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>
<p>A row is included when its mask is non-zero and every indicator is finite; excluded rows write
NaN and do not enter the statistics.</p>
</li>
<li>
<p>Scalers: <code>'min-max'</code> (<code>(x - min) / (max - min)</code>, 0 for a constant column), <code>'z-score'</code>
(population standard deviation, 0 for a constant column), <code>'rank'</code> (percentile rank
<code>r / (n - 1)</code> with tied ranks averaged, exact; needs <code>enableRank</code>). A negative direction flips the
scaled value (<code>1 - s</code>, or <code>-s</code> for z-scores).
Large finite min-max endpoints and their values are rescaled before subtraction to keep
the span and its reciprocal representable.</p>
</li>
<li>
<p>Aggregations: <code>'weighted-sum'</code> (<code>sum(w * s) / sum(|w|)</code>), <code>'weighted-geometric-mean'</code>
(<code>exp(sum(w * ln(s + epsilon)) / sum(w))</code>; pair it with min-max or rank; the packer refuses a
negative weight here, use a direction to flip an indicator),
<code>'principal-component'</code> (projection of direction-adjusted z-scores on the first eigenvector of
their correlation matrix; needs <code>enablePrincipalComponent</code>; weights are ignored).
Weighted aggregations rescale extreme weights by a common power of two before accumulating
their products and totals. A zero weight total gives NaN.</p>
</li>
<li>
<p>When the input has exactly two indicators and both are non-constant, the first component
has a closed form. It is <code>(1, 1) / sqrt(2)</code> with eigenvalue <code>1 + r</code> for a correlation
<code>r >= 0</code>, and <code>(1, -1) / sqrt(2)</code> with eigenvalue <code>1 - r</code> for <code>r &#x3C; 0</code>. For other input
shapes with at least one non-constant indicator, a cyclic Jacobi decomposition in one thread
separates close eigenvalues. The rotation order determines the leading eigenvector in a
repeated eigenspace. Up to four power steps refine that vector to reduce float32 rounding error.
The loadings are signed so that they sum to a positive value; when they sum to zero the first
loading that ties the largest magnitude is positive. <code>principalComponentSummary</code> holds
<code>[eigenvalue, explainedVarianceRatio, residual]</code>; the ratio divides by the number of
non-constant columns.</p>
</li>
<li>
<p>Outputs: <code>score</code> (required), <code>scaled</code>, <code>columnStatistics</code> (<code>[minimum, maximum, mean, standardDeviation]</code> per column),
<code>loadings</code>, <code>principalComponentSummary</code>.</p>
</li>
<li>
<p>Centering chooses a close same-sign endpoint as reference (endpoints within a factor of two;
minimum for close positive values,
maximum for close negative values), zero for a wide or sparse column, and the endpoint for a
constant column. It accumulates centered totals in <strong>96-bit fixed-point integers</strong>, divides by
the exact count, and retains the mean offset separately. Scores use the
separate center rather than the rounded public mean: <code>[10000000,10000001]</code> has population
deviation 0.5 and z-scores <code>[-1,1]</code>, although its public float32 mean rounds to 10000000.
For 65,535 zeros followed by 10,000,000, the mean is 152.587890625.</p>
</li>
<li>
<p>Determinism: min and max use u32 order-key atomics; means and centered (co)variances are
two-pass fixed-order sums over 256-row tiles, merged by one 256-lane workgroup per output
(strided tiles, then a fixed binary tree); ranks use one stable radix
sort per column plus a binary search per tie run. No float atomics.</p>
</li>
<li>
<p><code>compile-time</code>: row count, <code>indicatorCount</code>, <code>enableRank</code>, <code>enablePrincipalComponent</code>, the mask
and which outputs exist. <code>per frame</code>: scaler, aggregation, weights, directions, epsilon.</p>
</li>
</ul>
<h4 id="how-it-computes-17">How it computes</h4>
<p>{/* lens:GPUCompositeScore */}</p>
<p><a href="/luma-contributors/fn/composite-score">View Composite Score (datum)</a></p>
<p><a href="/luma-contributors/fn/composite-score">View Composite Score (formula)</a></p>
<p><a href="/luma-contributors/fn/composite-score">View Composite Score (kernel)</a></p>
<p><a href="/luma-contributors/fn/composite-score">View Composite Score (graph)</a></p>
<p>{/* parameters: GPUCompositeScore generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucompositescore-parameters"><code>GPUCompositeScore</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUCompositeScore</code>.</p>
<ul>
<li>Packer: <code>getGPUCompositeScoreParameterValues(settings)</code>, writes <code>GPU_COMPOSITE_SCORE_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUCompositeScoreParameterValues</code>:</p>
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
<td><code>scaler</code> (optional)</td>
<td><code>'min-max' | 'z-score' | 'rank'</code></td>
<td>Per-indicator scaler. Defaults to <code>'min-max'</code>.</td>
</tr>
<tr>
<td><code>aggregation</code> (optional)</td>
<td><code>'weighted-sum' | 'weighted-geometric-mean' | 'principal-component'</code></td>
<td>How scaled indicators combine into the score. Defaults to <code>'weighted-sum'</code>.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>One weight per indicator (at most 16). Missing trailing weights are 0. A negative weight penalizes an indicator in <code>'weighted-sum'</code>; <code>'weighted-geometric-mean'</code> refuses negative weights (a weighted geometric mean needs <code>w >= 0</code>): use <code>directions</code> to flip an indicator. A nonzero weight must be finite with a float32 magnitude of at least 2^-100.</td>
</tr>
<tr>
<td><code>directions</code> (optional)</td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>One direction per indicator: a negative value means "higher is worse" and flips the scaled value (<code>1 - s</code> for min-max and rank, <code>-s</code> for z-scores). Defaults to all <code>+1</code>.</td>
</tr>
<tr>
<td><code>epsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Positive shift added before the logarithm of the geometric mean. Defaults to <code>1e-6</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpucolumncorrelation"><code>GPUColumnCorrelation</code></h2>
<p>Compute a square Pearson correlation matrix with pairwise deletion. Each entry uses the
rows where both columns are finite and their optional mask cells are nonzero. The pair's
means and scatter are computed on that intersection. A constant on the intersection or
fewer than two common observations yields NaN and zero validity, with the actual pair count.
A defined diagonal is exactly one. Different pairs can use different row sets, so this
matrix can be indefinite. Use the complete-case covariance from <a href="#gpucolumnpca">GPUColumnPCA</a>
for a covariance eigensystem.</p>
<p>The fixed-order reduction uses power-of-two scaling. Normalized subnormal observations and
scatter terms can flush to zero on the device.</p>
<h3 id="gpucolumncorrelation-parameters"><code>GPUColumnCorrelation</code> parameters</h3>
<p>Import <code>GPUColumnCorrelation</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</p>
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
<td>Optional graph prefix. Defaults to <code>'column-correlation'</code>.</td>
</tr>
<tr>
<td><code>values</code></td>
<td>Packed <code>float32</code>, indexed by <code>row * columnCount + column</code>.</td>
</tr>
<tr>
<td><code>columnCount</code></td>
<td>From 1 to 16. The packed length determines the number of rows, from 0 to 1,048,576. Aligned storage bindings must fit the device.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional packed <code>uint32</code> view with the same shape as <code>values</code>. Zero excludes the cell.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Disjoint row-major square views of <code>columnCount²</code> entries in input column order. <code>correlation</code> is <code>float32</code>. <code>pairCounts</code> and <code>validity</code> are <code>uint32</code>.</td>
</tr>
</tbody>
</table>
<p>The view shapes and mask presence are fixed at construction. The view contents can change
on replay. For zero rows, the contributor fills correlations with NaN and both integer
matrices with zero. Empty input and mask views may be end-of-buffer slices owned by the
same command graph.</p>
<h2 id="gpucolumnpca"><code>GPUColumnPCA</code></h2>
<p>Fit principal components using sample covariance on rows where every value is finite and
every optional mask cell is nonzero. The symmetric covariance divides centered scatter by
<code>validCount - 1</code> and is positive semidefinite in exact arithmetic. The fit uses the original
column scales. The published mean and the score projection use the same signed fixed-point
totals of shifted, normalized values. Values below the fixed-point resolution can round
away. Subnormal precision is device-dependent.</p>
<p>Loadings are component-major. The first largest-magnitude loading sets each vector's sign
so that loading is positive. Repeated eigenvalues identify a subspace that can be compared
by its projector. A selection through a tie can choose any orthonormal directions in that
eigenspace. The contributor clips negative computed variances to zero.</p>
<h3 id="gpucolumnpca-parameters"><code>GPUColumnPCA</code> parameters</h3>
<p>Import <code>GPUColumnPCA</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</p>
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
<td>Optional graph prefix. Defaults to <code>'column-pca'</code>.</td>
</tr>
<tr>
<td><code>values</code></td>
<td>Packed <code>float32</code> observations in row-major order.</td>
</tr>
<tr>
<td><code>columnCount</code></td>
<td>From 1 to 16. The packed length determines the number of rows, from 0 to 1,048,576. Aligned storage bindings must fit the device.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional packed <code>uint32</code> view with the same shape as <code>values</code>. A zero in any column excludes the row.</td>
</tr>
<tr>
<td><code>componentCount</code></td>
<td>Number of leading components, from 1 to <code>columnCount</code>.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>Cyclic Jacobi sweep budget, from 0 to 32. Defaults to 24.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned views described below.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and shape</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>covariance</code>, <code>mean</code></td>
<td><code>float32</code>, with <code>columnCount²</code> row-major covariance entries and <code>columnCount</code> means.</td>
</tr>
<tr>
<td><code>eigenvalues</code>, <code>explainedVarianceRatio</code></td>
<td><code>float32</code>, with <code>componentCount</code> entries ordered by decreasing eigenvalue.</td>
</tr>
<tr>
<td><code>loadings</code></td>
<td><code>float32</code>, indexed by <code>component * columnCount + column</code>.</td>
</tr>
<tr>
<td><code>scores</code></td>
<td>Row-major <code>float32</code> of length <code>rowCount * componentCount</code>. For two, three or four components, a matching <code>float32x2</code>, <code>float32x3</code> or <code>float32x4</code> view of length <code>rowCount</code> is also accepted.</td>
</tr>
<tr>
<td><code>validity</code>, <code>sourceRows</code></td>
<td><code>uint32</code>, one entry per input row. A complete row in a usable fit has validity 1. <code>sourceRows[row] = row</code> even for excluded rows.</td>
</tr>
<tr>
<td><code>validCount</code></td>
<td>One <code>uint32</code> word counting complete rows, including on a fit failure.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One <code>uint32</code> view each for <code>validity</code>, <code>complete</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>iterationCount</code>.</td>
</tr>
</tbody>
</table>
<p>Inputs and outputs occupy disjoint storage. Aligned writable bindings are disjoint from
one another. Mask presence, layout and the sweep budget are fixed at construction. Supply
new observations or mask contents by updating the views before replay.</p>
<p><code>status.validity</code> reports a usable eigensystem. <code>complete</code> and <code>converged</code> require the full
set of eigenpairs to pass a relative residual check against the published covariance,
scaled per row and eigenpair. A finite uncertified iterate still publishes scores.
<code>iterationLimitReached</code> marks such an iterate when it used the full sweep budget. At
extreme variance ratios the shared solver can stop before the residual check passes.
Check <code>complete</code> before using scores downstream.</p>
<p>One complete row yields a mean and count. A failed fit yields NaN loadings, eigenvalues,
ratios and scores. The covariance remains available when at least two complete rows
contribute and the covariance fits float32. Selected eigenvalues must also fit float32
for a usable fit. A constant table with at least two complete rows yields a valid
zero-variance fit, with zero scores and ratios. For zero rows, the contributor fills fit
outputs with NaN and count and status words with zero. Empty input, mask and row-output
views may be end-of-buffer slices owned by the same graph.</p>
<p>With two components, use the packed <code>float32x2</code> score view directly as planar
<code>GPUSpatialKMeans.positions</code>. Excluded rows have NaN scores and become noise. For
regionalization, use <code>validity</code> to prepare eligible attribute and adjacency rows and
carry <code>sourceRows</code> to map the result back to the source table.</p>
<h2 id="gpuparetoranking"><code>GPUParetoRanking</code></h2>
<p>Rank candidate sites or scenario rows across objectives with separate minimize or maximize
directions. A row dominates another when it is at least as good on every objective and better on
at least one. Rank 0 is the non-dominated front. Successive ranks peel the non-dominated rows
from the remaining population. Equal objective vectors never dominate each other.</p>
<p>Supply a packed row-major <code>float32</code> view of 1–1024 rows and 1–16 objectives. A packed <code>uint32</code>
<code>mask</code> excludes rows with zero. Any nonfinite objective also excludes its row. Set
<code>weightVectorCount</code> to 1–64 and write the directions and nonnegative weights packed by
<code>getGPUParetoRankingParameterValues</code> to the <code>parameters</code> view. Its length is
<code>(weightVectorCount + 1) * objectiveCount</code> float32 words. Directions precede the vectors.
The objective, mask and parameter contents can change on replay. <code>maximumIterations</code> is a
construction-time budget from 0 to 1024 and defaults to the smaller of 64 and the row count.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUParetoRanking, getGPUParetoRankingParameterValues, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParetoRankingOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> objectives</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParetoRankingOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUParetoRankingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  directions: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'minimize'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'maximize'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights: [[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pareto-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParetoRanking</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  objectives, objectiveCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, weightVectorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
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
<td><code>rank</code></td>
<td><code>uint32</code> per row</td>
<td>Zero-based front index. <code>0xffffffff</code> marks excluded or unresolved rows.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code> per row</td>
<td>One for every eligible row, including unresolved rows.</td>
</tr>
<tr>
<td><code>dominanceCount</code></td>
<td><code>uint32</code> per row</td>
<td>Number of eligible rows that originally dominated this row. Excluded rows receive zero.</td>
</tr>
<tr>
<td><code>crowdingDistance</code></td>
<td><code>float32</code> per row</td>
<td>Sum of range-normalized neighboring gaps within the row's front. Excluded and unresolved rows, and rows with detected crowding underflow, receive NaN.</td>
</tr>
<tr>
<td><code>bestRows</code></td>
<td><code>uint32</code> per vector</td>
<td>Lowest index attaining the highest weighted score. <code>0xffffffff</code> marks a vector with no eligible winner or malformed raw weights.</td>
</tr>
<tr>
<td><code>bestFraction</code></td>
<td><code>float32</code> per row</td>
<td>Vectors won by the row divided by the full supplied vector count.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>One <code>uint32</code></td>
<td>Number of completed fronts.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>One <code>uint32</code></td>
<td>One when every eligible row has a rank, including an empty eligible set.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>One <code>uint32</code></td>
<td>One when the budget leaves eligible rows unresolved.</td>
</tr>
<tr>
<td><code>status.unresolvedCount</code></td>
<td>One <code>uint32</code></td>
<td>Eligible rows left unranked.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>One <code>uint32</code></td>
<td>Excluded rows.</td>
</tr>
</tbody>
</table>
<p>Use exact lengths for caller-owned views. Keep writable ranges disjoint after storage binding
alignment and their buffers disjoint from input buffers. Use separate buffers for <code>validity</code> and
<code>dominanceCount</code>, for <code>validity</code> and <code>rank</code> when peeling, and for <code>rank</code> and <code>crowdingDistance</code>.</p>
<p>A front of one or two rows gets infinite crowding. For larger fronts, each nonconstant objective
assigns infinity to its sorted endpoints. A constant objective contributes zero. Equal values
are ordered by row index. Finite distances sum the normalized gaps, so they equal pymoo crowding
multiplied by the objective count for the same ordering. See the <a href="https://www.pymoo.org/algorithms/moo/nsga2.html">NSGA-II description</a>
and <a href="https://github.com/anyoptimization/pymoo/blob/main/pymoo/util/nds/non_dominated_sorting.py">pymoo's non-dominated sorting</a>.</p>
<p>The weighted score maximizes the weighted sum after negating minimize objectives. The packer
preserves float32 weights, including subnormals. The GPU accumulates exact products in a signed
576-bit integer with units of 2⁻²⁹⁸, then breaks exact ties by the lowest row index. The caller
chooses any objective normalization. An all-zero weight vector selects the first eligible row.
Malformed raw weights produce a sentinel winner and still count in the fraction denominator.
A malformed raw direction excludes every row. Weight sensitivity covers all eligible rows even
when peeling stops early.</p>
<p>The GPU compares pairs in 8 × 8 tiles and recomputes outgoing edges as each front is removed.
Stable sorts group the objective order by front, and a parallel tournament selects each vector's
winner. Pair comparison work is quadratic in the row count. The largest contributor scratch
binding uses 72 bytes per row and vector, up to 4.5 MiB. Device and graph limits also apply.
The GPU reports NaN when a crowding sum is below 2⁻⁹⁷ and scaling or normalization reduces a
nonzero neighbor or contribution to zero or subnormal float32. The row retains its rank and validity.</p>
<p>Use <code>GPUParetoRankingOperation</code> and <code>CPUParetoRankingOperation</code> with
<code>ParetoRankingOperationProps</code> in a mixed <code>GPUGraph</code>. The two forms share named input, result and
status ports. Use the CPU form when inputs already reside on the CPU. The standalone
<code>computeParetoRankingOnCPU</code> accepts packed typed arrays directly and drops the GPU shape and
command-graph caps. It uses exact <code>BigInt</code> scores and float64 crowding with one rounding to
float32 at publication.</p>
<p>{/* lens:GPUParetoRanking */}</p>
<p>{/* parameters: GPUParetoRanking generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuparetoranking-parameters"><code>GPUParetoRanking</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUParetoRanking</code>.</p>
<ul>
<li>Packer: <code>getGPUParetoRankingParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUParetoRankingParameterValues</code>:</p>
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
<td><code>directions</code></td>
<td><code>readonly GPUParetoRankingDirection[]</code></td>
<td>One direction per objective, in input column order.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td><code>readonly ArrayLike&#x3C;number>[]</code></td>
<td>One nonnegative finite float32 weight per objective in every vector.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuareaadjustedaccuracy"><code>GPUAreaAdjustedAccuracy</code></h2>
<p>Estimates joint confusion-cell area proportions, reference class proportions and areas, and
overall accuracy from independently sampled strata. The design assumes simple random samples
of equal-area units within each stratum and negligible sampling fractions. Strata can be mapped
classes or other independent survey strata containing several mapped classes.</p>
<h3 id="gpuareaadjustedaccuracy-parameters"><code>GPUAreaAdjustedAccuracy</code> parameters</h3>
<p>Import <code>GPUAreaAdjustedAccuracy</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>.</p>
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
<td>Defaults to <code>area-adjusted-accuracy</code>.</td>
</tr>
<tr>
<td><code>strata</code></td>
<td><code>readonly GPUAreaAdjustedAccuracyStratum[]</code></td>
<td>One to 64 strata, each with the same ordered class dictionary and one square, packed <code>uint32</code> or <code>float32</code> count matrix. Reference classes index rows and mapped classes index columns. Supply one to 64 unique integer class labels in the inclusive range −2³¹ to 2³²−2.</td>
</tr>
<tr>
<td><code>mappedAreas</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>One packed area per stratum in a common caller-chosen unit. The sum is the study area. Positive values lie in [2⁻¹⁶, 2⁶⁴].</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUAreaAdjustedAccuracyOutput</code></td>
<td>Exact-length caller-owned GPU views listed below.</td>
</tr>
</tbody>
</table>
<p>Each matrix contains nonnegative integer counts with a total of at most 2²⁴. An unweighted
<code>GPUClassificationAgreement</code> over each independent sample can supply its <code>classOrder</code>,
<code>output.confusionMatrix</code> and <code>output.status</code>. A supplied <code>status.complete</code> must equal 1, a supplied
<code>status.invalidCount</code> must equal 0, and a supplied <code>status.validCount</code> must match the sum of the cells.
The caller is responsible for the sampling design and for checking that masks and missing-label
exclusions preserve it. Convert stratum area fractions to the desired area unit before upload by
multiplying by total study area.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUAreaAdjustedAccuracy,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAreaAdjustedAccuracyOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAreaAdjustedAccuracyStratum</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> strata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAreaAdjustedAccuracyStratum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mappedAreas</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAreaAdjustedAccuracyOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAreaAdjustedAccuracy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({strata, mappedAreas, output}));</span></span></code></pre>
<p>For stratum <code>h</code>, let <code>A_h</code> be the mapped area, <code>A</code> the study area and <code>n_h</code> the sample count.
Each joint cell sums <code>(A_h / A) * (cellCount_h / n_h)</code> over the sampled strata. Reference
row totals give class proportions and diagonal totals give overall accuracy. Multiplying
class proportions by <code>A</code> gives class areas. The operator uses compensated float32 sums for
total area and the area-weighted numerators.</p>
<p>For the indicator of reference class membership or exact agreement, the within-stratum
sample mean <code>p_h</code> gives an estimated variance of <code>p_h * (1 - p_h) / (n_h - 1)</code>. The operator
combines these variances with squared area weights and takes the square root for the standard
error. For overall accuracy the indicator uses the full diagonal count in each stratum.
The unclipped normal-approximation interval is <code>estimate ± 1.96 * standardError</code>. Bounds can go
outside the physical range. Finite population corrections, clustering and unequal-probability
selection remain open. <a href="https://doi.org/10.1016/j.rse.2014.02.015">Olofsson et al. (2014), equations 4–5 and 9–11 and section 5.2</a></p>
<p>For <code>K</code> classes, allocate these exact-length packed views. Every estimate vector is ordered
estimate, standard error, 95% lower bound, 95% upper bound.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Rows and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>areaProportions</code></td>
<td><code>float32</code></td>
<td>K² joint proportions, reference rows by mapped columns.</td>
</tr>
<tr>
<td><code>classProportions</code></td>
<td><code>float32x4</code></td>
<td>K estimate vectors in reference class order, as shares of study area.</td>
</tr>
<tr>
<td><code>classAreas</code></td>
<td><code>float32x4</code></td>
<td>K estimate vectors in reference class order, in the supplied area unit.</td>
</tr>
<tr>
<td><code>overallAccuracy</code></td>
<td><code>float32x4</code></td>
<td>One estimate vector for the share of study area with matching labels.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One word. Bit mask <code>1</code> marks point estimates and bit mask <code>2</code> marks uncertainty. See <code>GPU_AREA_ADJUSTED_ACCURACY_VALIDITY</code>.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td><code>uint32</code></td>
<td>One word. <code>1</code> certifies the full report including uncertainty.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td><code>uint32</code></td>
<td>One word with the number of unusable strata, counted once each.</td>
</tr>
<tr>
<td><code>status.inputIncomplete</code></td>
<td><code>uint32</code></td>
<td>One word. <code>1</code> if supplied source completeness or invalid-count evidence indicates loss.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td><code>uint32</code></td>
<td>One word. <code>1</code> when the normal-approximation intervals are available.</td>
</tr>
</tbody>
</table>
<p>A positive-area stratum with zero observations, a sampled zero-area stratum, inadmissible counts
or area, a supplied valid-count mismatch, or explicit upstream loss makes the stratum unusable.
One unusable stratum or zero total area withholds all estimates. A positive-area singleton leaves
point estimates available and withholds all uncertainty fields. Withheld components are NaN.</p>
<p>The contributor exposes a frozen copy of the indexed class order. Class order, view shapes and
evidence ports are fixed at construction. Counts, areas and evidence words can change on replay.
Use output buffers separate from input buffers and disjoint logical
output ranges. Outputs bound together in a dispatch also need disjoint aligned binding ranges.
At the shape caps, graph scratch is about 1.02 MiB and a dispatch uses at most seven storage bindings.</p>
<p>{/* lens:GPUAreaAdjustedAccuracy */}</p>
<h2 id="gpuinequality"><code>GPUInequality</code></h2>
<p>Parallel and reference routes support at most 2,147,483,648 rows, subject to sort and device
limits. <code>mode: 'reference'</code> preserves the serial oracle.</p>
<p>Parallel reductions are the default; mode reference retains the serial per-zone oracle. Lorenz knots
and output bindings retain their existing limits.</p>
<p>Computes weighted Gini and other inequality indices per zone from a value column, with Lorenz knots and a pooled summary.</p>
<p><a href="/luma-contributors/fn/inequality">View Inequality Indices (result)</a></p>
<p><code>GPUInequality</code> computes per-zone income inequality indices from a column of non-negative values: Gini, Theil T and L, Atkinson, Hoover, Palma, Lorenz curve knots, plus the between/within-zone decomposition of Theil T and pooled statistics.</p>
<p><code>GPUInequalityOperation</code> and <code>CPUInequalityOperation</code> capture the selected graph inputs, output destinations, zone count, and Lorenz knot count at construction. Both forms reject unknown keys in <code>output</code>. Select <code>output.gini</code> for Gini. The standalone CPU computation returns it as <code>weightedGini</code>.</p>
<p>Both execution modes preserve the Atkinson signal near <code>epsilon = 1</code>: for <code>0 &#x3C; abs(1 - epsilon) &#x3C;= 0.01</code>, centered positive-income terms and stable logarithmic divided differences avoid rounding the power mean to one before exponentiation. For <code>epsilon &#x3C; 1</code>, zero incomes contribute a separately accumulated population-weight correction. If a positive income-to-mean quotient underflows, the centered Atkinson term uses <code>log(income) - log(mean)</code> instead. Exactly one keeps the geometric-mean formula. In a positive-mean population, a positive-weight zero income gives Atkinson <strong>1</strong> at <code>epsilon >= 1</code>: the equally distributed equivalent income is zero. An all-zero population remains undefined. A zero-weight row is excluded and cannot trigger this boundary rule. Float32 Atkinson comparisons allow absolute error <code>5e-4</code>.
Both GPU modes use weight fractions in the centered and geometric-mean reductions for zones with
finite total weight above <code>2^112</code>. This avoids overflow in the weighted terms. The zone weight
and weighted-income totals still use float32, whose largest finite value is approximately
<code>3.4028235e38</code>.</p>
<p>Inputs: <code>values</code> (float32), <code>zoneIds</code> (uint32; <code>0xffffffff</code> or any id <code>>= zoneCount</code> skips the row), <code>zoneCount</code> (at most <code>getGPUInequalityMaximumZoneCount(device)</code>, 3,050,402 on a default device) and <code>lorenzKnotCount</code> (compile-time; <code>zoneCount * lorenzKnotCount</code> at most <code>getGPUInequalityMaximumLorenzKnotTotal(device)</code>, 2^25 on a default device), optional population <code>weights</code> (float32) and <code>mask</code> (uint32), and a <code>parameters</code> view written with <code>getGPUInequalityParameterValues({epsilon, palmaTopShare, palmaBottomShare})</code>. Changing the parameters never rebuilds or recompiles the graph. A row is included when its mask is non-zero, its zone is valid, its value is finite and non-negative and, with weights, its weight is finite and positive. With <code>w</code> the weight (1 without weights), <code>W = sum w</code>, <code>S = sum w x</code> and <code>mu = S / W</code>:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Definition</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gini</code></td>
<td><code>1 - sum (P_i - P_(i-1)) (L_i + L_(i-1))</code>, trapezoid area under the Lorenz curve of the value-sorted rows; equals <code>2 sum i x_(i) / (n S) - (n + 1) / n</code> for unit weights, <code>(n - 1) / n</code> for one holder of everything</td>
</tr>
<tr>
<td><code>theilT</code></td>
<td><code>(1 / W) sum w r ln r</code>, <code>r = x / mu</code>, <code>0 ln 0 = 0</code></td>
</tr>
<tr>
<td><code>theilL</code></td>
<td><code>-(1 / W) sum w ln r</code>; NaN when the zone contains a zero (zeros are never silently dropped)</td>
</tr>
<tr>
<td><code>atkinson</code></td>
<td><code>1 - ((1 / W) sum w r^(1 - e))^(1 / (1 - e))</code>, <code>1 - exp((1 / W) sum w ln r)</code> at <code>e = 1</code>; positive-weight zeros contribute normally for <code>e &#x3C; 1</code>, give 1 for <code>e >= 1</code> when <code>mu > 0</code>; all-zero populations give NaN; <code>e</code> in <code>[0, 32]</code> per frame</td>
</tr>
<tr>
<td><code>hoover</code></td>
<td><code>sum w abs(x - mu) / (2 S)</code></td>
</tr>
<tr>
<td><code>palma</code></td>
<td>Income share of the richest <code>palmaTopShare</code> divided by that of the poorest <code>palmaBottomShare</code>. Defaults are 0.1 and 0.4. A zero bottom income share gives NaN.</td>
</tr>
<tr>
<td><code>mean</code>, <code>counts</code></td>
<td>weighted mean, included row count per zone (<code>counts</code> is <code>uint32</code>)</td>
</tr>
<tr>
<td><code>lorenzKnots</code></td>
<td><code>L(k / (K - 1))</code>, row-major <code>zone * K + k</code>, <code>L(0) = 0</code>, <code>L(1) = 1</code></td>
</tr>
<tr>
<td><code>globalSummary</code></td>
<td>slots <code>GPU_INEQUALITY_GLOBAL_SUMMARY</code>: <code>TOTAL_THEIL_T</code>, <code>BETWEEN_THEIL_T</code>, <code>WITHIN_THEIL_T</code>, <code>GINI</code>, <code>COUNT</code>, <code>MEAN</code>, <code>TOTAL_WEIGHT</code>, <code>TOTAL_INCOME</code></td>
</tr>
<tr>
<td><code>getGPUInequalityParameterValues</code> accepts <code>epsilon</code> in <code>[0, 32]</code>. Explicit zero is supported, and</td>
<td></td>
</tr>
<tr>
<td>positive settings must remain positive in float32. Both Palma population shares must be numeric</td>
<td></td>
</tr>
<tr>
<td>and in <code>(0, 1]</code> before and after packing. Validation precedes the destination write.</td>
<td></td>
</tr>
</tbody>
</table>
<p>The two GPU routes and the CPU twin accumulate the Palma numerator directly from the richest end
of the distribution. This avoids cancellation at small top cuts and can change the lowest bits
of ordinary results. The parallel route uses two additional row-length float32 scratch planes
and bounded summaries when <code>output.palma</code> is requested.</p>
<p>The Lorenz curve is linear inside each row (a row's income spreads over its population share), so a Palma cut or knot inside a row takes a fractional share of that row. Empty zones, and zones with zero total income, report NaN for every index (zero-income zones keep <code>mean = 0</code>). The Theil decomposition is <code>between = sum_g s_g ln(s_g / p_g)</code> and <code>within = sum_g s_g T_g</code> with income share <code>s_g</code> and population share <code>p_g</code>; the pooled Theil T is computed independently from all included rows, so <code>total = between + within</code> is a real check.</p>
<p>The host <code>computeInequalityOnCPU</code> result exposes <code>weightedGini</code>; its deprecated <code>gini</code> property
is the same array. For sorted incomes it sums each adjacent gap times the population weight
on its left times the population weight on its right, then divides by <code>W * S</code>. The two population
sides are accumulated directly, avoiding subtraction of nearly equal Lorenz areas or a rounded
total-minus-prefix weight. This preserves tiny positive coefficients and yields exactly zero for
constant positive incomes. For <code>[0,1]</code> with weights <code>[1,2**58]</code>, Gini is <code>1/(2**58+1)</code>, published
as float32 <code>3.469446951953614e-18</code>. Both GPU modes also publish zone and pooled Gini through
adjacent-gap reductions with populations accumulated directly on each side. The reference route
replaces its intermediate area-complement value before publication. Read the CPU array as
<code>weightedGini</code>, the graph port as <code>output.gini</code>, and the pooled GPU slot at
<code>GPU_INEQUALITY_GLOBAL_SUMMARY.GINI</code>.</p>
<p>Both GPU modes scale adjacent incomes to a common binary exponent before subtracting, and sum
weighted-income products at a common exponent before forming the Gini quotient. Thus normal
inputs can retain a normal Gini even when their raw difference or weighted product would
underflow: unit weights with incomes <code>[2**-110, 2**-110*(1+2**-23)]</code> give approximately
<code>2.9802320611338473e-8</code>; incomes <code>[0,2**-80]</code> with weights <code>[2**-80,2**-80]</code> give <code>0.5</code>.
At epsilon 3 the latter positive-mean population gives Atkinson 1; an all-zero population
remains undefined.</p>
<p>Raw inequality, color-scale and bivariate output selections require at least one actual graph
view. <code>{}</code>, undefined-only selections and nested empty objects are not output views. Color
terminals are <code>colors</code>, <code>classIndices</code>, <code>classCounts</code>; bivariate terminals are <code>classIds</code>,
<code>colors</code>, <code>classCounts</code>. Named inequality operations use existing logical ports such as
<code>gini</code>, not the host-only <code>weightedGini</code>. Select at least one destination; every selected name
must be nonempty, unique and different from every input name, including optional weights/mask.
Both CPU and GPU inequality operation constructors reject empty selections, unsupported logical
ports (including <code>weightedGini</code>), empty optional input names, duplicate destinations and input/output
collisions before execution. They use the shared graph-name contract for selected destinations.</p>
<p>Algorithm and cost: rows are sorted by value, re-keyed by zone and stably sorted, so each zone
is a value-ordered segment. The default parallel route builds bounded 256-row Lorenz prefixes,
computes row-parallel terms and reduces them by segment. <code>mode: 'reference'</code> preserves the two
serial per-zone walks for indices other than Gini; a dominant zone serializes those walks.
Both modes publish zone and pooled Gini through parallel adjacent-gap reductions. The
parallel summation order can change the last float32 bits; sums and published statistics remain
float32. Gini uses bounded 256-row forward/reverse scan tiles and fixed-order segment reductions;
the other global fields use cooperative workgroup reductions.</p>
<p>Atkinson epsilon is in <code>[0,32]</code> before and after packing: explicit zero is legal, but a positive
value rounded to zero is rejected. Each Palma share remains in <code>(0,1]</code> after float32 packing.
Invalid settings leave reusable targets unchanged.</p>
<p>The fixed-station exposure example weights each zone's mean by its covered population to compute
a between-zone Gini. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#fixed-stations-to-population-exposure">Fixed stations to population exposure</a></p>
<h4 id="how-it-computes-18">How it computes</h4>
<p>{/* lens:GPUInequality */}</p>
<p><a href="/luma-contributors/fn/inequality">View Inequality Indices (datum)</a></p>
<p><a href="/luma-contributors/fn/inequality">View Inequality Indices (formula)</a></p>
<p><a href="/luma-contributors/fn/inequality">View Inequality Indices (kernel)</a></p>
<p><a href="/luma-contributors/fn/inequality">View Inequality Indices (graph)</a></p>
<p>{/* parameters: GPUInequality generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuinequality-parameters"><code>GPUInequality</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUInequality</code>.</p>
<ul>
<li>Packer: <code>getGPUInequalityParameterValues(settings?)</code>, writes <code>GPU_INEQUALITY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUInequalityParameterValues</code>:</p>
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
<td><code>epsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Atkinson inequality aversion, <code>0</code> to <code>GPU_INEQUALITY_MAXIMUM_EPSILON</code>. <code>1</code> selects the geometric-mean form. Defaults to 1.</td>
</tr>
<tr>
<td><code>palmaTopShare</code> (optional)</td>
<td><code>number</code></td>
<td>Population share of the Palma numerator, in <code>(0, 1]</code>. Defaults to 0.1.</td>
</tr>
<tr>
<td><code>palmaBottomShare</code> (optional)</td>
<td><code>number</code></td>
<td>Population share of the Palma denominator, in <code>(0, 1]</code>. Defaults to 0.4.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputemporalreduction"><code>GPUTemporalReduction</code></h2>
<p>All <code>occupiedSlots.status</code> destinations, including optional <code>candidateOverflow</code>, are writable
outputs and must not overlap other outputs or share buffers with inputs such as <code>cellIds</code>.</p>
<p>Reduce timestamped rows to per cell and time-bucket counts, extremes, first and last values.</p>
<p><a href="/luma-contributors/fn/temporal-reduction">View Temporal Reduction (result)</a></p>
<p>Reduces timestamped rows into one record per (cell, coarse time bucket) so a scrubbing view draws one feature per occupied slot instead of one per row. Bucket <code>b</code> covers <code>[origin + b * width, origin + (b + 1) * width)</code>; the slot is <code>cell * bucketCount + bucket</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTemporalReduction, getGPUTemporalReductionParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bucketParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bucketCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minimum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maximum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> first</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> last</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ids</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> origin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTemporalReduction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellIds, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32 per row, 0xffffffff skips</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 relative times, or uint32x2 Int64 words</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32 per row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: bucketParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [origin, width]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    bucketCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {validCount, minimum, maximum, first, last, occupiedSlots: {ids, status: {count, overflow}}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bucketParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTemporalReductionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(origin, width)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<ul>
<li>Outputs are dense columns of <code>cellCount * bucketCount</code> rows. Empty slots have <code>validCount</code> 0 and NaN for <code>minimum</code>, <code>maximum</code>, <code>first</code> and <code>last</code>. <code>occupiedSlots.ids</code> lists occupied slots in ascending order (<code>cell = Math.floor(id / bucketCount)</code>, <code>bucket = id % bucketCount</code>), clamped to its length with <code>overflow</code> set when more are occupied.
Decode a nontrivial occupied slot with integer division:</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slot</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bucketCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cell</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floor</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(slot </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> bucketCount); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 1</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bucket</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> slot </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">%</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> bucketCount; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 2</span></span></code></pre>
<p><code>GPUValueCube</code> uses the same rule with <code>periodCount</code>: <code>cell = Math.floor(slot / periodCount)</code>,
<code>period = slot % periodCount</code>. Ordinary division would produce a fractional array index.</p>
<ul>
<li><code>first</code> and <code>last</code> are the values at the earliest and latest timestamp in the slot; ties are broken by the lower row index.</li>
<li>Rows with a bucket outside <code>[0, bucketCount)</code>, a skipped cell, a zero mask, or a NaN value or time are dropped, not clamped.</li>
<li>Exact Int64 times: pass <code>uint32x2</code> words and write <code>getGPUTemporalReductionWordParameterValues(origin, width)</code> (integer origin, integer width in <code>[1, 2^64 - 1]</code>, so hourly buckets of nanosecond data use <code>3_600_000_000_000n</code>). Bucket assignment and the first and last time inside a bucket are exact integer arithmetic; the bucket index must still be below <code>bucketCount</code>.</li>
<li>Determinism: u32 atomics only, so results do not depend on thread order. In float mode bucket edges are defined by correctly rounded products (<code>fround(b * width) &#x3C;= fround(t - origin) &#x3C; fround((b + 1) * width)</code>), so assignment is identical on every adapter; at most 2^20 buckets.</li>
<li>Logical admission: <code>cellCount * bucketCount &#x3C;= 4,294,967,294</code> at construction. Separately, each slot binding must fit the device: <code>cellCount * bucketCount</code> is at most 33554432 slots with float32 times and 16777216 slots with <code>uint32x2</code> times on a default device (128 MiB bindings). Word mode keeps the in-bucket time of each slot as two 32-bit words (8 bytes per slot instead of 4), so its maximum is half the float one. Larger slot counts are refused at declaration.</li>
<li>Inputs must be single packed views; chunked vectors are not supported.</li>
<li><code>sorted: true</code> (default false, compile-time) declares <code>timestamps</code> non-decreasing and non-NaN. The rows with bucket in <code>[0, bucketCount)</code> are then one contiguous range found by two binary searches (same bucket rules as above: the correctly rounded <code>fround(t - origin) &#x3C; fround(bucketCount * width)</code> test in float mode, the exact quotient in word mode), and the classify, extreme and tie kernels are dispatched indirectly over just that range, with the first row read from a GPU word. A scrub costs O(range), not O(rows), and the result is bit-identical to the unsorted path on sorted input. It adds one <code>uint32</code> scratch column of <code>rows</code> entries. The order is not checked; unsorted input silently reduces the wrong rows.</li>
</ul>
<h4 id="how-it-computes-19">How it computes</h4>
<p>{/* lens:GPUTemporalReduction */}</p>
<p><a href="/luma-contributors/fn/temporal-reduction">View Temporal Reduction (datum)</a></p>
<p><a href="/luma-contributors/fn/temporal-reduction">View Temporal Reduction (formula)</a></p>
<p><a href="/luma-contributors/fn/temporal-reduction">View Temporal Reduction (kernel)</a></p>
<p><a href="/luma-contributors/fn/temporal-reduction">View Temporal Reduction (graph)</a></p>
<p>{/* parameters: GPUTemporalReduction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputemporalreduction-parameters"><code>GPUTemporalReduction</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUTemporalReduction</code>.</p>
<ul>
<li>Packer: <code>getGPUTemporalReductionParameterValues(origin, width)</code>, writes <code>GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>origin</code> (<code>number</code>): Start of bucket 0, in the unit of the timestamps.</li>
<li><code>width</code> (<code>number</code>): Bucket width, in the unit of the timestamps.</li>
</ul>
</li>
<li>Packer: <code>getGPUTemporalReductionWordParameterValues(origin, width)</code>, writes <code>GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li><code>origin</code> (<code>number | bigint</code>): Integer start of bucket 0, any signed 64-bit value.</li>
<li><code>width</code> (<code>number | bigint</code>): Integer bucket width in <code>[1, 2^64 - 1]</code>. A <code>number</code> must be a safe integer to be exact; pass a <code>bigint</code> beyond 2^53.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpucalendarbuckets"><code>GPUCalendarBuckets</code></h2>
<p>Decode epoch timestamps (second, millisecond, microsecond or nanosecond) into calendar columns and a weekday-by-hour count matrix.</p>
<p><a href="/luma-contributors/fn/calendar-buckets">View Calendar Buckets (result)</a></p>
<p>Decodes epoch timestamps (milliseconds by default, see <code>unit</code>) into calendar columns (year, month, day of month, hour, minute,
weekday, day of year, ISO week, ISO week-year, quarter) and an hour by weekday count matrix, so
time-of-day and weekday charts and calendar bucket keys need no per-row <code>Date</code> on the CPU. The
columns are plain <code>uint32</code> and <code>sint32</code> outputs for heatmaps and charts. They do not feed
<code>GPUTemporalReduction</code> (which buckets by fixed width) or <code>GPUCellAggregation</code> keys (which accept
Quadbin, H3 or S2 cells).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCalendarBuckets, getGPUCalendarBucketsParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hour</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weekday</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hourWeekdayCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'calendar'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCalendarBuckets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32x2'>, Int64 epoch words, e.g. from getInt64TimeWords</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    unit: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nanosecond'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the unit of the column; defaults to 'millisecond'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {hour, weekday, hourWeekdayCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUCalendarBucketsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">300</span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"> /* UTC-5 */</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"> /* Monday first */</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span></code></pre>
<ul>
<li><code>timestamps</code>: signed 64-bit two's complement epoch times as <code>uint32x2</code> <code>(low, high)</code> rows;
times before 1970 are fine. Optional <code>mask</code> (<code>uint32</code>, zero makes the row invalid).</li>
<li><code>unit</code> (optional, compile-time): <code>'second'</code>, <code>'millisecond'</code> (default), <code>'microsecond'</code> or
<code>'nanosecond'</code>, the <code>ArrowAnalyticsTimeUnit</code> of the column. Set it to the unit the Arrow upload kept
(a pandas <code>timestamp[ns]</code> column needs <code>'nanosecond'</code>); the wrong unit decodes to wrong dates
without an error. Rows are floored to whole milliseconds first (a negative sub-millisecond time
lands in the earlier millisecond), then decoded as before. Seconds beyond +-2^52 are invalid. The
<code>timeZone</code> transitions stay epoch milliseconds whatever the unit.</li>
<li>Host calendar display: <code>getTimestampCalendarMilliseconds(ticks, arrowUnit)</code> floors exact ticks to
the containing millisecond before conversion to Number, matching this decode and the day rendered by
<code>formatTimestampTicks</code>. Arrow units are <code>0</code> seconds, <code>1</code> milliseconds, <code>2</code> microseconds and <code>3</code>
nanoseconds: <code>-1n</code> in microseconds or nanoseconds returns <code>-1</code> millisecond (1969-12-31), while zero
and positive sub-millisecond ticks return <code>0</code>. <code>getTimestampPresentationMilliseconds</code> retains
truncation toward zero for numeric callers. Neither helper changes source ticks or exact export text.
The calendar helper accepts source instants only within Date's inclusive
<code>[-8640000000000000, 8640000000000000]</code> millisecond range and throws <code>RangeError</code> outside it,
before conversion to Number. Every millisecond in that range is exactly representable. The GPU
decoder supports a wider range; group those ticks into days in <code>bigint</code> first, using floor
division, rather than narrowing milliseconds. For microseconds, for example:
<code>day = ticks >= 0n ? ticks / 86400000000n : -((-ticks + 86399999999n) / 86400000000n)</code>.</li>
<li><code>parameters</code> (<code>sint32</code>, 2 elements, per frame, no rebuild): fixed UTC offset in minutes and the first
day of the week for <code>weekday</code> and the matrix (0 = Monday, the ISO default, to 6 = Sunday). ISO week
numbers always start on Monday.</li>
<li>Time zones: the per-frame offset is a fixed offset. Daylight saving time is supported by either
the optional per-row <code>utcOffsets</code> column (<code>sint32</code> minutes, within +-1440, precomputed per row on
the CPU) or the optional <code>timeZone</code> transition table, which needs no per-row CPU work. They are
mutually exclusive and both override the fixed offset.</li>
<li><code>timeZone: {transitions, offsets}</code>: <code>transitions</code> is a <code>uint32x2</code> view of strictly increasing Int64
epoch-millisecond instants (the format of <code>timestamps</code>), <code>offsets</code> a <code>sint32</code> view of UTC offsets in
seconds with <code>transitions.length + 1</code> elements. <code>offsets[0]</code> applies before the first transition
and <code>offsets[i + 1]</code> from transition <code>i</code> on. Each row binary-searches its instant (signed 64-bit
compare, about <code>log2(n)</code> steps) and uses that offset; seconds keep pre-standardization mean time
such as +00:19:32 exact. A table offset beyond +-86400 s makes the row invalid. The table length
is topology (a table of another length needs a new graph); its contents can change per frame.
<code>getGPUTimeZoneTransitionTable(zone, {start, end})</code> builds the table on the CPU once per zone
and range from <code>Intl.DateTimeFormat</code> (offset sampled daily and bisected to the millisecond; a
zone without a transition in the range gets one sentinel transition at the Int64 minimum;
an unknown zone throws). Instants outside the range use the offset at its start or end. The
helper is as exact as the ICU data in the runtime: Node 22 reproduces Python <code>zoneinfo</code> (tzdata
2026d) transition for transition for New_York, London, Lord_Howe, Kathmandu, Amsterdam and
Dublin over 1900 to 2040, including seconds offsets; it differs only where the databases are
different releases (Africa/Casablanca after 2026-09).</li>
<li>Outputs, each optional but at least one required (compile-time): <code>year</code> and <code>isoWeekYear</code>
(<code>sint32</code>), <code>month</code> (1-12), <code>dayOfMonth</code> (1-31), <code>hour</code>, <code>minute</code>, <code>weekday</code> (0-6),
<code>dayOfYear</code> (1-366), <code>isoWeek</code> (1-53), <code>quarter</code> (1-4) as <code>uint32</code>, and <code>hourWeekdayCounts</code>
(168 <code>uint32</code>, <code>weekday * 24 + hour</code>, cleared every encoding).</li>
<li>Invalid rows (masked, local day beyond +-1e9, Int64 overflow with the offset, per-row offset beyond
+-1440) write <code>0xffffffff</code> to <code>uint32</code> outputs and <code>-2^31</code> to <code>year</code> and <code>isoWeekYear</code>, and are not
counted in the matrix.</li>
<li>Exact integer arithmetic only (floor conversion of the unit to milliseconds, nibble-wise 64-bit division, Hinnant <code>civil_from_days</code>), identical on
every adapter. Outputs are split over several decode kernels to respect the 8 storage binding limit.</li>
</ul>
<h4 id="how-it-computes-20">How it computes</h4>
<p>{/* lens:GPUCalendarBuckets */}</p>
<p><a href="/luma-contributors/fn/calendar-buckets">View Calendar Buckets (datum)</a></p>
<p><a href="/luma-contributors/fn/calendar-buckets">View Calendar Buckets (formula)</a></p>
<p><a href="/luma-contributors/fn/calendar-buckets">View Calendar Buckets (kernel)</a></p>
<p><a href="/luma-contributors/fn/calendar-buckets">View Calendar Buckets (graph)</a></p>
<p>{/* parameters: GPUCalendarBuckets generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucalendarbuckets-parameters"><code>GPUCalendarBuckets</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUCalendarBuckets</code>.</p>
<ul>
<li>Packer: <code>getGPUCalendarBucketsParameterValues(utcOffsetMinutes, firstDayOfWeek?)</code>, writes <code>GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH</code> (2) <code>sint32</code> values.
<ul>
<li><code>utcOffsetMinutes</code> (<code>number</code>): Fixed offset east of UTC in minutes, an integer in <code>[-1440, 1440]</code>.</li>
<li><code>firstDayOfWeek</code> (<code>number</code>): First day of the week for the <code>weekday</code> output and the hour by weekday matrix: 0 = Monday (ISO, default) to 6 = Sunday. ISO week numbers always use Monday.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuperiodindex"><code>GPUPeriodIndex</code></h2>
<p>Turn calendar columns or Int64 word times into a <code>uint32</code> period per row: whole calendar steps from an origin, or a fixed width.</p>
<p>The period index is the adapter between <code>GPUCalendarBuckets</code> (or raw Int64 words) and a (cell, period) cube. It is the code that <code>addSpaceTimeHotSpotsRecipe</code> runs between its calendar decode and its cube, extracted so that other space-time pipelines share it and the recipe's slices are exactly these periods. It reads the temporal context of the times, never converts units, and writes one <code>uint32</code> per row with no readback.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCalendarBuckets, GPUPeriodIndex} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> temporalContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTemporalContext</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> year</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> month</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dayOfMonth</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periods</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fixedPeriods</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nanosecondContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTemporalContext</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> origin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Calendar axis: 52 weeks from Monday 2024-01-01, from the calendar columns of the same times.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCalendarBuckets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({temporalContext, timestamps, parameters, output: {year, month, dayOfMonth}})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPeriodIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'calendar-periods'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    temporalContext, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 'int64-words' counted from the Unix epoch</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    columns: {year, month, dayOfMonth},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periods: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'calendar'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      step: {calendarUnit: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'week'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      origin: {year: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, month: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, day: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      count: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">52</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {periods, status: {invalidCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fixed axis: 24 one-hour bins of nanosecond words from 2024-01-01T00:00:00Z.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPeriodIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fixed-periods'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    temporalContext: nanosecondContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periods: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fixed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3_600_000_000_000</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1_704_067_200_000_000_000</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, count: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">24</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {periods: fixedPeriods}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li><code>temporalContext</code>: resolved with <code>{encodings: ['int64-words'], unixEpoch: true}</code>, so Arrow uploads pass their own context. An unsupported encoding or an epoch other than the Unix epoch throws at construction. The <code>unit</code> is the unit of a fixed <code>width</code> and <code>origin</code>; a calendar axis only reads the decoded columns, whose unit <code>GPUCalendarBuckets</code> already handled.</li>
<li>Calendar axis: <code>step</code> is <code>{calendarUnit, interval?}</code> with <code>calendarUnit</code> one of <code>'year'</code>, <code>'quarter'</code>, <code>'month'</code>, <code>'week'</code>, <code>'day'</code> or <code>'hour'</code> and a positive integer <code>interval</code> (default 1). Period <code>floor((stepIndex(time) - stepIndex(origin)) / stepsPerPeriod)</code> holds a time, where <code>stepIndex</code> counts whole steps (<code>year</code>, <code>year * 4 + quarter - 1</code>, <code>year * 12 + month - 1</code>, days since 1970 for <code>'day'</code> and <code>'week'</code>, hours since 1970 for <code>'hour'</code>) and a week is 7 days anchored to the origin day. <code>origin</code> is <code>{year, month?, day?, hour?}</code> in the local calendar of <code>columns</code>, with the unset fields at the start of the step. <code>columns.year</code> is always read; <code>columns.month</code> for every step but <code>'year'</code>; <code>columns.dayOfMonth</code> for <code>'week'</code>, <code>'day'</code> and <code>'hour'</code>; <code>columns.hour</code> for <code>'hour'</code>. Days are numbered with Hinnant's <code>days_from_civil</code> in <code>i32</code> arithmetic, so leap days, quarter starts and years before 1970 are exact. The CPU twins <code>getGPUPeriodIndexCalendarPeriod</code>, <code>getGPUPeriodIndexStepIndex</code> and <code>getGPUPeriodIndexDaysFromCivil</code> return the same numbers.</li>
<li>Fixed axis: period <code>floor((time - origin) / width)</code> with <code>width</code> a positive integer below 2^63 (a <code>number</code> must be a safe integer; pass a <code>bigint</code> beyond 2^53) and <code>origin</code> signed Int64 ticks after the Unix epoch. The difference and the division run on the Int64 words, so they are exact for every time, including times before 1970 and beyond 2^53 ticks, and for widths past 32 bits.</li>
<li>Output <code>periods</code> holds one <code>uint32</code> per row: the period, <code>GPU_PERIOD_INDEX_OUT_OF_RANGE</code> (<code>0xfffffffe</code>) for a valid time before the origin or past the last period, or <code>GPU_PERIOD_INDEX_INVALID</code> (<code>0xffffffff</code>) for a masked row or a time the calendar decode rejected. Rows are skipped, never clamped.</li>
<li>Status: <code>output.status.invalidCount</code> (optional) is the number of skipped rows, those with <code>GPU_PERIOD_INDEX_OUT_OF_RANGE</code>. Masked and undecodable rows are not counted. It is cleared on every encoding and counted with an integer <code>atomicAdd</code>.
Only its first word is a result. <code>GPUPeriodIndex</code>, <code>GPUCellPeriodKeys</code> and <code>GPUValueCube</code> preserve
trailing caller data when an oversized invalid-count view is supplied.</li>
<li>Limits: <code>periods.count</code> is an integer in <code>[1, GPU_PERIOD_INDEX_MAXIMUM_COUNT]</code> (4294967293, the two sentinels are not periods). Each bound range must fit <code>device.limits.maxStorageBufferBindingSize</code> <strong>per chunk</strong>, including any prefix required for an aligned binding offset. At a 128 MiB binding limit with no prefix, a <code>uint32</code> output or calendar column holds up to 33,554,432 rows per chunk, and Int64 <code>timestamps</code> hold up to 16,777,216 rows per chunk. Larger totals are supported by chunking, up to 4,294,967,295 total rows and subject to the command-node budget.</li>
<li>Row inputs and <code>output.periods</code> accept packed views or chunked <code>GraphVectorView</code>s with matching ordered chunk lengths across every active column, the optional <code>mask</code> and the output. Each chunk is packed; mixing mismatched row partitions is rejected. Status views remain packed. An optional <code>mask</code> (<code>uint32</code>, zero writes the invalid sentinel) must have one row per input row.</li>
</ul>
<p>For example, the fixed-axis chunk fixture uses three rows partitioned as <code>[1, 2]</code>. Given caller-owned
GPU vectors <code>timestampVector</code>, <code>maskVector</code> and <code>periodVector</code> with those same ordered chunk lengths:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPeriodIndex} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> temporalContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTemporalContext</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestampVector</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maskVector</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodVector</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-data'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> origin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPeriodIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'periods'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    temporalContext, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// millisecond, Unix epoch, int64-words</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periods: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'fixed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, count: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timestamps: graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'chunked-times'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, timestampVector),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask: graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'chunked-mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maskVector),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      periods: graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'chunked-periods'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, periodVector),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {invalidCount} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one packed uint32 word</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>This declares <code>periods-clear-invalid-count</code>, <code>periods-periods-chunk-0</code> and
<code>periods-periods-chunk-1</code>. A combined timestamp length above one binding's row limit is accepted
when each bound chunk range fits the device limit.</p>
<p>Calendar hour multiplication, step differences and division use exact 64-bit words, so indices at
<code>2^31 - 1</code>, <code>2^31</code> and above remain usable up to <code>periods.count - 1</code>. Calendar origins must have a
whole-step index in <code>[-2^31, 2^31 - 1]</code>; steps per period (<code>interval</code>, times seven for weeks) must
be in <code>[1, 2^31 - 1]</code>. These construction-time origin and divisor limits do not cap row indices or
the unsigned period count. Row dates follow the supported <code>GPUCalendarBuckets</code> decoder range.</p>
<h3 id="gpuperiodindex-parameters"><code>GPUPeriodIndex</code> parameters</h3>
<ul>
<li>Per frame (no recompile): the contents of <code>columns</code>, <code>timestamps</code> and <code>mask</code>.</li>
<li>Compile-time (needs a new graph): the row count, <code>periods</code> (<code>kind</code>, <code>step</code>, <code>origin</code>, <code>width</code>, <code>count</code>), which calendar columns are present, and whether <code>mask</code> and <code>status.invalidCount</code> are present. The axis is compile-time because it fixes the size of the cube the periods index.</li>
<li>Packer: none.</li>
</ul>
<h2 id="gpucubelayouttranspose"><code>GPUCubeLayoutTranspose</code></h2>
<p>Move a dense (cell, period) cube between the cell-major and period-major layouts.</p>
<p>The space-time hot spot cube is cell-major (<code>cell * periodCount + period</code>); Markov chains, spatial panels and per-period maps are period-major (<code>period * cellCount + cell</code>). The transpose converts one into the other on the GPU for <code>uint32</code> counts or <code>float32</code> values.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCubeLayoutTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cube</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">"float32"</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> "uint32"</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodMajorCube</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">"float32"</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> "uint32"</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: cube, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'> or &#x3C;'float32'>, cellCount * periodCount values</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cell-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the layout of \`values\`; the output holds the other one</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periodCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: periodMajorCube </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// same format and length</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>Every value is copied bit for bit (counts, NaN payloads and signed zeros alike), and transposing back returns the original cube.</li>
<li>Limits: <code>cellCount * periodCount</code> is an integer at most 4294967295 and the cube must fit one storage binding, 33,554,432 values on a default device. Larger cubes are refused at declaration with the binding limit in the message.</li>
<li>The transpose is a scatter with one thread per element. <code>cellCount</code> and <code>periodCount</code> are overrides of the shader, so cubes of different shapes share one compiled module.</li>
</ul>
<h3 id="gpucubelayouttranspose-parameters"><code>GPUCubeLayoutTranspose</code> parameters</h3>
<ul>
<li>Per frame (no recompile): the contents of <code>values</code> and <code>output</code>.</li>
<li>Construction captures <code>from</code>, <code>cellCount</code>, <code>periodCount</code>, and the original <code>values</code> and
<code>output</code> views. Replacing a property on the caller's descriptor leaves those bindings and
dimensions fixed.</li>
<li>Packer: none.</li>
</ul>
<h2 id="gputimewordsrelative"><code>GPUTimeWordsRelative</code></h2>
<p>Convert Int64 word times to <code>float32</code> ticks after an origin on the GPU.</p>
<p>Several contributors read relative <code>float32</code> times (<code>GPUKnoxTest</code>, <code>GPUMantelTest</code>, <code>GPUSpaceTimeVariogram</code>, float-mode <code>GPUTemporalReduction</code>) while uploads keep exact Int64 words. This node connects them without a CPU pass.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTimeWordsRelative} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> temporalContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUTemporalContext</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timeValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> relativeTimes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> origin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> relative</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWordsRelative</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask: timeValidity, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Arrow validity: 0 writes NaN</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32x2'>, Int64 words</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  temporalContext, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 'int64-words', any unit and epoch</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  origin: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1_700_000_000_000</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ticks after the Unix epoch, in the context unit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: relativeTimes </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, one row per timestamp</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(relative);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">relative.outputTemporalContext; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// {...temporalContext, encoding: 'float32-relative', epoch: 1_700_000_000_000n}</span></span></code></pre>
<ul>
<li>The difference to the origin is taken on the words with the exact <code>timeWordsDifferenceToF32</code> kernel and only then rounded, so it is exact below 2^24 ticks and has a relative error below 2^-23 beyond, with the right sign for every pair of Int64 values.</li>
<li><code>origin</code> is an instant (signed Int64 ticks after the Unix epoch). When the input context counts from another epoch, the node subtracts that epoch first, so the result is always ticks after <code>origin</code>.</li>
<li><code>outputTemporalContext</code> is <code>{...temporalContext, encoding: 'float32-relative', epoch: origin}</code>: the unit, time zone and axis are the input's. Nothing is converted between units.</li>
<li>Limits: corresponding timestamp and output chunks must have aligned row lengths and each binding must fit. A 128 MiB binding holds 16,777,216 uint32x2 rows per chunk, not per column. Aligned chunks <code>[10_000_000, 9_000_000, 11_000_000]</code> therefore support 30 million total rows. Small status views, where present in downstream contributors, stay packed.</li>
</ul>
<p>Pass Arrow time validity through the converter's optional <code>mask</code>, aligned with timestamp and
output chunks. A zero mask writes NaN: <code>[0n,null,1n]</code> with mask <code>[1,0,1]</code> and origin 0 produces
<code>[0,NaN,1]</code>. Without this mask physical null words can look like valid epoch zero. Retain validity
for downstream consumers and compact missing rows (preserving source-row mapping) when a consumer
cannot accept them. Units are ticks of <code>temporalContext.unit</code>, with the stated epoch;
conversion changes the encoding, not the unit.</p>
<p>The fixed-station exposure example converts original observations and kriging queries with the same
Int64 origin to keep the second offsets aligned. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#fixed-stations-to-population-exposure">Fixed stations to population exposure</a></p>
<h3 id="gputimewordsrelative-parameters"><code>GPUTimeWordsRelative</code> parameters</h3>
<ul>
<li>Per frame (no recompile): the contents of <code>timestamps</code>, <code>mask</code> and <code>output</code>.</li>
<li>Compile-time (needs a new graph): the row count, mask presence, <code>origin</code> and <code>temporalContext</code> (the origin words are shader overrides, so graphs that differ only in origin share a module).</li>
<li>Packer: none.</li>
</ul>
<h2 id="gpuvaluecube"><code>GPUValueCube</code></h2>
<p>Dense (cell, period) cube of count, sum and mean of a value column.</p>
<p><code>GPUTemporalReduction</code> and the hot spot recipe bin counts, minima, maxima, first and last values but no sum or mean. <code>GPUValueCube</code> adds them in the cell-major layout <code>cell * periodCount + period</code> that <code>GPUEmergingHotSpots</code> reads, so <code>GPUTimeWindowFilter</code> (the <code>mask</code>), <code>GPUPeriodIndex</code> (the <code>periods</code>) and the cube chain to Gi*, trend, Markov chains and panels with no readback.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUValueCube} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodIndexOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> filterOutputMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUValueCube</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periodCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cells, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'>, cell index per row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periods: periodIndexOutput, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'> from GPUPeriodIndex</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask: filterOutputMask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, for example outputMask of GPUTimeWindowFilter</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      validCount, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'>, cellCount * periodCount rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      sum, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      mean, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, NaN where a bin is empty</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {invalidCount} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>Sums are deterministic and independent of thread order. Each value is quantized to the shared 96-bit fixed-point accumulator (<code>analysis-core/kernels/fixed-point-accumulator.ts</code>) and added with integer atomics; the exact integer is rounded once to float32. There are no float atomics. For <code>1e8 + 1 - 1e8</code> the shared unit retains the <code>1</code>; a float32 running sum loses it. This does not guarantee exact real sums over arbitrary dynamic ranges.</li>
<li>The unit is a power of two set by the largest magnitude among the rows that are binned and by the bit length of the row count. A value keeps all 24 significand bits while it is at least <code>max * 2^(h - 71)</code> (<code>h</code> the bit length of the row count; about 1e15 of dynamic range at a million rows); smaller values round to the nearest unit, so a sum of <code>n</code> terms is off by at most <code>n / 2</code> units before the final rounding. Because the unit follows the binned rows, the rounding of a bin can change when another set of rows is binned, for example another time window.</li>
<li><code>mean</code> divides the retained integer total by <code>validCount</code> before rounding to float32.
Empty means are NaN. The shared-scale bound and cross-bin
small-value loss described under <a href="#gpugroupstatistics">GPUGroupStatistics</a> apply here too;
set <code>scaleMode: 'per-bin'</code> when independent bin precision is required. Identical finite maxima retain finite means even when the independent sum overflows.</li>
<li>Not binned: masked rows (silent), rows whose period is <code>0xffffffff</code> (<code>GPU_PERIOD_INDEX_INVALID</code>, excluded upstream, silent), and rows with a cell or period out of range (including <code>GPU_PERIOD_INDEX_OUT_OF_RANGE</code>) or a non-finite value. The last group is counted in <code>status.invalidCount</code>.</li>
<li>Limits: <code>cellCount</code>, <code>periodCount</code> and their bin product at most 4,294,967,294; the logical input-row count is at most 4,294,967,295; the fixed-point words need 12 bytes per bin in one storage binding, so <code>cellCount * periodCount</code> is at most <code>getGPUValueCubeMaximumBinCount(device)</code>, 11,184,810 on a default device. Larger cubes are refused at declaration with the binding limit in the message. Inputs and outputs are single packed views.</li>
</ul>
<h3 id="gpuvaluecube-parameters"><code>GPUValueCube</code> parameters</h3>
<ul>
<li>Per frame (no recompile): the contents of <code>cells</code>, <code>periods</code>, <code>values</code> and <code>mask</code>.</li>
<li>Compile-time (needs a new graph): the row count, <code>cellCount</code>, <code>periodCount</code>, and which outputs and <code>mask</code> are present.</li>
<li>Packer: none.</li>
</ul>
<h2 id="gpucellperiodkeys"><code>GPUCellPeriodKeys</code></h2>
<p>Packs a 64-bit H3, S2 or Quadbin cell key and a period into one group key for <code>GPUGroupStatistics</code>.</p>
<p>A dense cube needs a cell index below <code>cellCount</code>; a DGGS has billions of possible cells. <code>GPUGroupStatistics</code> already groups by <code>uint32x2</code> keys and computes count, sum, mean, minimum, maximum, variance and percentiles in a capacity-bounded table sorted by key, so a sparse DGGS by period cube is one packing kernel away.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellPeriodKeys, GPUGroupStatistics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodIndexOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> packedKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> groupKeys</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">"uint32x2"</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> "uint32"</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> groupCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellPeriodKeys</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cells: cellKeys, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32x2'>, little-endian (low, high) words</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periods: periodIndexOutput, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'> from GPUPeriodIndex</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periodCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">365</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    layout: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'legacy-one-bit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// preserve persisted keys; see explicit identity below</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fill: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ones'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 'ones' for H3 and Quadbin, 'zeros' for S2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {keys: packedKeys, status: {invalidCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGroupStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    keys: packedKeys,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    columns: [{values, statistics: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], output: {validCount, sum, mean}}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {keys: groupKeys, rowCount: groupCounts, status: {count, overflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Which route builds a DGGS (cell, period) cube without readback? Two compose from the existing pieces: (a) this packing kernel and <code>GPUGroupStatistics</code> on the composite key, or (b) <code>GPUCellAggregation</code> once to get the distinct cells, <code>GPUKeyLookup</code> to map every row to its cell row, then <code>row * periodCount + period</code> as a key into <code>GPUValueCube</code> or <code>GPUGroupStatistics</code> in dense mode. Use (a) for DGGS cubes: it needs one sort and no cell-row lookup, its memory follows the number of occupied (cell, period) groups instead of <code>cellCount * periodCount</code>, and cells never need a table. Use (b), or <code>GPUValueCube</code> with a cell index you already have (a lattice, or a weights table), only when the consumer needs the dense cell-major cube, as <code>GPUEmergingHotSpots</code> and the layout transpose do.</p>
<ul>
<li>Packing: with legacy <code>b = max(1, ceil(log2(periodCount)))</code> period bits, the key is <code>(cellKey &#x26; ~(2^b - 1)) | period</code>. The period replaces the low <code>b</code> bits of the cell key, so the packed key sorts by cell and then period. A packed key is not a valid cell id: unpack group-table keys with <code>unpackGPUCellPeriodKeyChecked(key, periodCount, fill, layout)</code>.</li>
<li>Select the same explicit layout when packing and unpacking persisted keys.
<code>layout: 'legacy-one-bit'</code> preserves old keys, including <code>'ones'</code> cell <code>3n</code>, period 0,
count 1 stored as <code>2n</code> (cell <code>7n</code> is stored as <code>6n</code>).
<code>layout: 'zero-period-bit-identity'</code> is allowed only for one period and stores cell <code>3n</code>
unchanged as <code>3n</code>. Use the legacy layout to read old <code>2n</code> keys. The producer, bit-count helper,
packer and checked unpacker all require an explicit layout.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {packGPUCellPeriodKey, unpackGPUCellPeriodKeyChecked} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> legacyKey</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> packGPUCellPeriodKey</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ones'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'legacy-one-bit'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 2n</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> identityKey</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> packGPUCellPeriodKey</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ones'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zero-period-bit-identity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 3n</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> unpackGPUCellPeriodKeyChecked</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  0xffffffffffffffff</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zeros'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'legacy-one-bit'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// undefined: excluded row, never a group</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (decoded </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cellKey</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">period</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> decoded;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Consume a valid group only here.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// unpackGPUCellPeriodKeyChecked(3n, 3, 'zeros', 'legacy-one-bit') throws:</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// non-sentinel period 3 is outside 0..2; malformed data is different from an excluded row.</span></span></code></pre>
<ul>
<li>What happens to the key bits: the cell key stays 64 bits, nothing is truncated to 32. The <code>b</code> replaced bits must hold the <code>fill</code> pattern. At the resolution of the cells they do: unused H3 digits are 7 (<code>3 * (15 - resolution)</code> low bits, all ones), the Quadbin footer is all ones (<code>52 - 2 * zoom</code> bits), an S2 id has a lone sentinel one above <code>60 - 2 * level</code> zero bits. Within that many free bits the packing is lossless and injective. A cell with any other bits where the period goes (a finer cell) is not packed: its key becomes the reserved all-ones key, which <code>GPUGroupStatistics</code> skips, and it is counted in <code>status.invalidCount</code>; cells are never merged silently. A finer cell whose extra bits happen to equal the fill pattern is packed and unpacks to itself. <code>getGPUCellKeyFreeBits('h3' | 'quadbin' | 's2', resolution)</code> gives the free bits. 365 daily periods need 9 bits: H3 resolution 12 or coarser, Quadbin zoom 21 or coarser, S2 level 25 or coarser. Hourly periods over a year (8,760) need 14 bits: H3 resolution 10, Quadbin zoom 19, S2 level 23.</li>
<li>Rows are skipped silently when masked, when the cell is the all-ones "no cell" key, or when the period is <code>0xffffffff</code>. A period at or above <code>periodCount</code> is skipped and counted.</li>
<li>Limits: <code>periodCount</code> at most 4294967293 (32 period bits). Corresponding <code>cells</code>, <code>periods</code>, mask and output key chunks must have aligned row lengths, and each binding must fit the device. At 128 MiB a uint32x2 chunk holds 16,777,216 rows; this is not a total-column cap. Aligned chunks <code>[10_000_000, 9_000_000, 11_000_000]</code> admit 30 million rows. Keep optional <code>status.invalidCount</code> as one packed word. Downstream, <code>GPUGroupStatistics</code> keeps at most <code>getGPUGroupStatisticsMaximumGroupCount</code> (8,388,608 on a default device) distinct (cell, period) groups and keeps the smallest keys on overflow, and its column <code>fixedPointSum</code> words have resolution <code>1 / sumScale</code> (<code>sumScale</code> defaults to 65536). The column's <code>sum</code> and <code>mean</code> use a unit that follows the data, as <code>GPUValueCube</code> does.</li>
</ul>
<h3 id="gpucellperiodkeys-parameters"><code>GPUCellPeriodKeys</code> parameters</h3>
<ul>
<li>Per frame (no recompile): the contents of <code>cells</code>, <code>periods</code> and <code>mask</code>.</li>
<li>Compile-time (needs a new graph): the row count, <code>periodCount</code>, <code>fill</code>, <code>layout</code>, and whether <code>mask</code> and <code>status.invalidCount</code> are present.</li>
<li>Packer: none.</li>
</ul>
<h2 id="gpustationstacklagdifference"><code>GPUStationStackLagDifference</code></h2>
<p>Compute a lag and current-minus-lag difference in a dense float32 station-major stack.
Supply <code>stationCount</code>, <code>periodCount</code>, <code>values</code> and an optional aligned uint32 <code>mask</code>. Each dense
view has exactly <code>stationCount * periodCount</code> rows and fits one storage binding. The positive
dimensions have a logical product limit of <code>0xfffffffe</code>, subject to the device binding limit.</p>
<p>Write the lag in periods into the one-word uint32 <code>parameters</code> view. Gaps consume periods.
The packer accepts <code>1 &#x3C;= lag &#x3C;= periodCount</code>. A lag equal to the period count yields all missing
outputs. The output has dense <code>lag</code>, <code>difference</code> and <code>validity</code> columns. The lag may be usable
when the current sample is missing or when the exact difference exceeds the largest finite
float32 magnitude. In either case the difference is NaN and its validity is zero. Shapes and
mask presence are fixed. The lag and input contents can change between submissions.</p>
<p>{/* lens:GPUStationStackLagDifference */}</p>
<p>{/* parameters: GPUStationStackLagDifference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpustationstacklagdifference-parameters"><code>GPUStationStackLagDifference</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUStationStackLagDifference</code>.</p>
<ul>
<li>Packer: <code>getGPUStationStackLagParameterValues(lag, periodCount)</code>, writes <code>GPU_STATION_STACK_LAG_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>lag</code> (<code>number</code>)</li>
<li><code>periodCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpustationstacktorows"><code>GPUStationStackToRows</code></h2>
<p>Gather a packed dense float32 <code>values</code> column back onto the source table using <code>rowSlots</code> from
<a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#addstationstackrecipe"><code>addStationStackRecipe</code></a>. An optional uint32 <code>mask</code> must align with the dense result. A zero mask
word, out-of-range slot or nonfinite value publishes NaN and validity 0. Accepted duplicates read
the same result. Projection writes one float32 value and one uint32 validity flag per original
row, so missing periods never create new rows.</p>
<p>All views fit single storage bindings. Sizes and mask presence are construction-time choices.
The contents of the views can change between submissions. The projection uses the published
<code>GPUGather</code>.</p>
<p>{/* lens:GPUStationStackToRows */}</p>
<h2 id="related-pages">Related pages</h2>
<ul>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-dataframe">GPU Dataframe</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-dataframe-indexes-joins">Indexes and joins</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis">GPU Spatial Analysis contributors</a></li>
</ul>
<h2 id="gpucrossvariogram"><code>GPUCrossVariogram</code></h2>
<p>{/* lens:GPUCrossVariogram */}</p>
<p><a href="/luma-contributors/fn/cross-variogram">View Cross Variogram (graph)</a></p>
<p>This executable four-point projected example captures pair counts, estimator values and validity status. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">the estimator contracts</a> for bin edges, complete-case masks, normalization and traversal bounds.</p>
<p>The default <code>[256, 256]</code> index accepts the same row counts as an explicit <code>gridSize</code>;
<code>rows * lagCount * temporalLagCount</code> must fit the <code>2^24</code> partial-entry budget and the device's
storage binding limit. The former 16,384-row cap on the default has been removed.
If a bin's pair count exceeds <code>0xffffffff</code>, its count saturates at that value, status is 3,
and semivariance is NaN. An exact count of <code>0xffffffff</code> remains valid.</p>
<h2 id="gpuspacetimevariogram"><code>GPUSpaceTimeVariogram</code></h2>
<p>{/* lens:GPUSpaceTimeVariogram */}</p>
<p><a href="/luma-contributors/fn/space-time-variogram">View Space-Time Variogram (graph)</a></p>
<p>Empirical space-time semivariogram on the indexed pair histogram, the same traversal as <code>GPUVariogram</code>. Each unordered pair within <code>maximumDistance</code> and <code>maximumTimeLag</code> is counted once, in a spatial class and a temporal class. Class 0 of each axis is the exact zero lag, so the output holds <code>(lagCount + 1) * (temporalLagCount + 1)</code> bins, spatial-major (<code>spatialClass * (temporalLagCount + 1) + temporalClass</code>): the first row is the purely temporal variogram, the first column the purely spatial one, and bin 0 is coincident points at the same time. Positive lags use equal-width classes over <code>(0, maximum]</code>.</p>
<p>After readback, import <code>getGPUSpaceTimeVariogramBinLags</code>, <code>fitSpaceTimeVariogramModel</code> and
<code>evaluateSpaceTimeVariogramModel</code> alongside the producer from
<code>@luma-contributors/analysis/dataframe-analysis</code>. The spatial entry's existing aliases remain
available. Distances use position units, time lags use the
relative-time unit, semivariances use squared measure units and pair counts are dimensionless.
Keep the supplied space-time props, options and port mappings unchanged through graph declaration;
the current producer reads them in <code>getCommandNodes</code>. Buffer contents stay live.
Status is one word per bin; these codes are separate from the optional scalar overflow ports on
<code>GPUVariogram</code> and <code>GPUSpatialCorrelogram</code>.</p>
<p>For this space-time producer, both columns' IQRs and moments use the pair index's complete-case
population: caller mask nonzero, finite coordinates inside the inclusive bounds, both values
finite (secondValues defaults to values), and finite time. An isolated but admitted point still
contributes to global scales even without a pair within the lag limits. An outside point affects
neither scale nor moments. Ordinary variogram/correlogram also apply positional and polygon
complete-case filtering; this space-time route additionally requires both values and time.</p>
<p>Fit only after complete readbacks, using the same maximum lags as the parameter buffer:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSpaceTimeVariogram,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSpaceTimeVariogramBinLags,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  fitSpaceTimeVariogramModel,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  evaluateSpaceTimeVariogramModel,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpaceTimeVariogramProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitEmpiricalSpaceTime</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUSpaceTimeVariogramProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'secondValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">secondValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> never</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  limits</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">maximumDistance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">maximumTimeLag</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  submitAndRead</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;{</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    semivariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    pairCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Fit a single-column semivariogram: signed cross-semivariances are unsupported.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (props.secondValues </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Fit a single-column semivariogram: omit secondValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // The parameter buffer must contain these same maximum lag limits.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpaceTimeVariogram</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bins</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitAndRead</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> binCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (props.lagCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (props.temporalLagCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> name</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'semivariances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pairCounts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bins[name].</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> binCount) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} length must equal binCount \${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">binCount</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}, received \${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bins</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">[</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">].</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bins.status.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">some</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">code</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> code </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> code </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Empirical space-time bins contain arithmetic failure or loss'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> bin </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; bin </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> binCount; bin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (bins.pairCounts[bin] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">></span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        (bins.status[bin] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isFinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bins.semivariances[bin]))) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`Empirical bin \${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bin</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} has no usable semivariance\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lags</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUSpaceTimeVariogramBinLags</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    lagCount: props.lagCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    temporalLagCount: props.temporalLagCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumDistance: limits.maximumDistance,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumTimeLag: limits.maximumTimeLag</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitSpaceTimeVariogramModel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">lags, semivariances: bins.semivariances, pairCounts: bins.pairCounts},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'metric'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, weighting: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pairs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  );</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {fit, atMaximumSpatialLag: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">evaluateSpaceTimeVariogramModel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fit.model, limits.maximumDistance, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The callback submits the graph and reads exactly the live bin count from each output, excluding
allocation tails. Status 1 bins may be empty and are skipped when their count is zero; a
positive-count bin must have status 0 and finite semivariance. Reject failed or unknown statuses
before fitting. The fitter uses nonnegative nugget/sill and this workflow therefore omits
<code>secondValues</code>; signed cross-semivariances are not admitted. Inspect <code>fit.cycleCount</code>,
<code>fit.converged</code>, <code>fit.atBoundary</code> and <code>fit.residual</code> separately. A boundary solution can converge.</p>
<p>Props: <code>positions</code>, <code>values</code>, optional <code>secondValues</code> (signed cross-semivariance, default the Matheron semivariogram), <code>times</code>, optional <code>mask</code>, <code>parameters</code> written with <code>getGPUSpaceTimeVariogramParameterValues({bounds, maximumDistance, maximumTimeLag})</code>, <code>gridSize</code>, <code>lagCount</code>, <code>temporalLagCount</code> and <code>output: {semivariances, pairCounts, status}</code>. Status per bin is 0 defined, 1 empty or invalid parameters, 2 nonfinite arithmetic, 3 accumulation overflow or more than <code>0xffffffff</code> pairs in the bin. With status 3 for a saturated count, <code>pairCounts</code> holds <code>0xffffffff</code> and the semivariance is still written. An exact count of <code>0xffffffff</code> keeps status 0. Check for status 3 before using <code>pairCounts</code> as fitting weights. Both columns are centered on the complete-case rows only (mask set, both values and the time finite, position inside <code>bounds</code>). Rows excluded by that rule cannot move either center. Before this, one excluded row of 1e9 could round the retained float32 differences to 0.</p>
<p>Fixed-point terms use the geometric mean of the two adaptive column units (the single column's
unit when <code>secondValues</code> is absent). Scaled unit storage, reciprocal-free term encoding and
matching decoding preserve bounded estimates even when that unit is subnormal or its reciprocal
would overflow float32. The same variance floor and integer-channel limits as <code>GPUVariogram</code> apply.</p>
<p><code>times</code> must be relative to a CPU float64 origin. Raw Unix epoch seconds in float32 are spaced 128 s apart (milliseconds about 2 minutes), which merges every short lag into one. Subtract the origin with <code>getGPUSpaceTimeRelativeTimes</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> before upload; it also returns the remaining float32 resolution. Times closer than that resolution share the zero-lag class. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">the estimator contracts</a> for bin edges, complete-case masks and the validation status: the results match an in-repo brute-force reference, and a gstat <code>variogramST</code> fixture is still pending.</p>
<p>Breaking change: the parameter buffer is now eight values (bounds, then the two maximum lags), <code>gridSize</code> is required, the output has the extra zero-lag classes, and the limit is 409 bins instead of 16,384 rows by 128 bins.</p>
<p>{/* parameters: GPUSpaceTimeVariogram generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspacetimevariogram-parameters"><code>GPUSpaceTimeVariogram</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUSpaceTimeVariogram</code>.</p>
<ul>
<li>Packer: <code>getGPUSpaceTimeVariogramParameterValues(settings)</code>, writes <code>GPU_SPACE_TIME_VARIOGRAM_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpaceTimeVariogramParameterValues</code>:</p>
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
<td>Inclusive <code>[minX, minY, maxX, maxY]</code> extent; rows outside it are excluded.</td>
</tr>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Largest spatial lag, in the units of the positions.</td>
</tr>
<tr>
<td><code>maximumTimeLag</code></td>
<td><code>number</code></td>
<td>Largest time lag, in the unit of the relative <code>times</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpumarkedpointstatistics"><code>GPUMarkedPointStatistics</code></h2>
<p>{/* lens:GPUMarkedPointStatistics */}</p>
<p><a href="/luma-contributors/fn/marked-point-statistics">View Marked Point Statistics (graph)</a></p>
<p>This executable four-point projected example captures pair counts, estimator values and validity status. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">the estimator contracts</a> for bin edges, complete-case masks, normalization and traversal bounds.</p>
<p>Candidate search defaults to <code>searchStructure: 'grid'</code> with <code>gridSize: [256, 256]</code> maximum
dimensions. It accepts <code>rows * radiusCount * 3 &#x3C;= 2^24</code> float32 partials, subject to the device's
binding size. The explicit <code>searchStructure: 'brute-force'</code> reference is limited to 16,384 rows
and cannot take <code>gridSize</code>. Both use the same estimators and radius edges; indexed sums may differ
within float32 rounding tolerance. Finite radii whose square overflows use a single-cell fallback
with the finite-distance predicate. Broad neighborhoods can still require quadratic pair work.
Counts exceeding <code>0xffffffff</code> saturate, with status 3 and all four statistics NaN for that radius.
An exact count of <code>0xffffffff</code> remains valid.
Category means use a separate scaled sum for large marks, averaging before restoring the scale;
the unnormalized mark sum need not fit float32. Small marks remain unscaled.</p>
<h2 id="gpuvariogrammodelfit"><code>GPUVariogramModelFit</code></h2>
<p>The direct contributor and both variogram fit operations snapshot model order and options at
construction. The operations also capture input and output graph names. Caller edits to model
arrays or output maps cannot change the declared row counts, result keys or later GPU lowering.
The contributor preserves view/buffer identities and dynamic contents. Construct a new fit to
change its model list, options or bindings.</p>
<p>Both operation forms require three distinct output graph names, each different from every input
graph name. Collisions throw at construction with the operation ID and conflicting output port;
shared read-only input names are allowed. This prevents an output from erasing another result or
overwriting an input in the declared graph contract.</p>
<p>{/* lens:GPUVariogramModelFit */}</p>
<p><a href="/luma-contributors/fn/variogram-model-fit">View Variogram Model Fit (result)</a></p>
<p><a href="/luma-contributors/fn/variogram-model-fit">View Variogram Model Fit (graph)</a></p>
<p>This executable example uploads bins generated from an exponential model with nugget <code>0.2</code>, partial sill <code>1.5</code> and effective range <code>2.2</code>, then fits all three candidates on the GPU with pair weights. Model rows are spherical, exponential and Gaussian. Captured parameter rows contain nugget, partial sill, effective range and weighted residual; diagnostic rows contain usable bins, unweighted residual, residual AIC and final log-range bracket. Status 0 is an interior converged fit, 1 insufficient bins, 2 numerical failure and 3 a boundary/budget result. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion">the fitting contract</a> for identifiability, weighting and performance limitations.</p>
<p>The fitter also supports <code>matern-3/2</code> and <code>matern-5/2</code>. With <code>a = factor * h / range</code>, their normalized semivariogram shapes are <code>1 - (1 + a) exp(-a)</code> and <code>1 - (1 + a + a² / 3) exp(-a)</code>. The factors are <code>4.749031386012701</code> and <code>5.924462618951797</code>, respectively, giving correlation <code>exp(-3)</code> at the effective range. These definitions also apply to coregionalization below. CPU evaluation uses a positive exponential-remainder series through order 18 for <code>a &#x3C; 0.5</code>; GPU evaluation uses a bounded Taylor series for <code>a &#x3C; 0.1</code>. These evaluations preserve the quadratic leading term at tiny lag/range ratios. CPU exponential and Gaussian shapes use <code>expm1</code> for the same cancellation concern. The mathematical model and fitting objective are unchanged by these numerical evaluations.</p>
<h2 id="gpucoregionalizationfit"><code>GPUCoregionalizationFit</code></h2>
<p>{/* lens:GPUCoregionalizationFit */}</p>
<p><a href="/luma-contributors/lens/gpu-dataframe.coregionalization-fit">View coregionalization fit (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-dataframe.coregionalization-fit">View coregionalization fit (graph)</a></p>
<p>Fits a positive semidefinite linear model of coregionalization from complete direct/cross
semivariogram matrices on shared lag supports. The <a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit">coregionalization guide</a>
is the canonical reference for input layout, per-frame parameters, GPU bounds, output sizing,
budget/validity status, independent verification and supplying the fitted model to local kriging.</p>
<p>It covers <code>GPUCoregionalizationFit</code>, <code>GPUCoregionalizationFitOperation</code>,
<code>CPUCoregionalizationFitOperation</code>, <code>computeCoregionalizationFitOnCPU</code> and
<code>fitLinearModelOfCoregionalization</code>. Prefer the float64 CPU twin for small host-resident fits;
the graph compiler lowers the GPU operation directly with the same graph properties.</p>
<p>The lens example uses three hand-derived lag matrices from <code>B = [[2, -1], [-1, 3]]</code> and a unit-sill spherical structure of range 2. A fourth, unrelated matrix has zero pairs and is excluded. When run, the scenario uses an eight-sweep budget and records GPU matrices, factors, residual diagnostics and every named status port.</p>
<p>The parameter packer validates every indexed structure before writing a supplied target.
It rejects sparse structure arrays and preserves any unused trailing words.</p>
<h3 id="extended-coregionalization-fit">Extended coregionalization fit</h3>
<p>Set <code>layout: 'extended'</code> to fit up to eight variables and eight structures on GPU or up
to 32 variables and 64 structures on CPU. Pass the same layout as the fourth argument to
<code>getGPUCoregionalizationFitParameterValues</code> or <code>getCPUCoregionalizationFitParameterValues</code>.
See the <a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit#extended-layout">extended layout guide</a>
for sizing, numerical limits and a five-variable example.</p>
<p>{/* parameters: GPUCoregionalizationFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucoregionalizationfit-parameters"><code>GPUCoregionalizationFit</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUCoregionalizationFit</code>.</p>
<ul>
<li>Packer: <code>getGPUCoregionalizationFitParameterValues(structures, tolerance?, target?, layout?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>structures</code> (<code>readonly CoregionalizationStructure[]</code>)</li>
<li><code>tolerance</code> (<code>number</code>)</li>
<li><code>target</code> (<code>Float32Array</code>)</li>
<li><code>layout</code> (<code>CoregionalizationFitOptions['layout']</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuforestinference"><code>GPUForestInference</code></h2>
<p>{/* lens:GPUForestInference */}</p>
<p><a href="/luma-contributors/lens/gpu-dataframe.forest-inference">View forest inference (formula)</a></p>
<p>Apply an imported random forest or boosted model to resident feature rows or co-registered raster
bands. The synthetic raster-stack lens shows a tied classification leaf, the missing-feature branch,
and a masked padding row. See <a href="/luma-contributors/docs/api/forest-inference">Forest inference</a> for model import formats,
parameters, output scores and leaf indices, limits and validation.</p>
<h2 id="gpuforesttraining"><code>GPUForestTraining</code></h2>
<p>Use <code>GPUForestTraining</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> to fit a bagged
classification forest from caller-binned features. Supply exact-length packed views. The <code>uint32</code>
<code>featureBins</code> view holds <code>rowCount * featureCount</code> codes at <code>featureIndex * rowCount + rowIndex</code>.
The <code>uint32</code> <code>labels</code> view holds one class index in <code>[0, outputCount)</code> per source row.</p>
<p>Supply exactly one of these <code>uint32</code> bootstrap inputs.</p>
<ul>
<li><code>bootstrapRows</code> contains <code>treeCount * bootstrapRowCount</code> row indices in tree-major order.
Repeated rows contribute repeated counts. The indices can restrict each tree to a caller-selected
training subset.</li>
<li><code>parameters</code> holds two words from <code>getGPUForestTrainingParameterValues(seed, scenario)</code>.
Each tree samples the supplied population with replacement. The <code>forestBootstrap</code> Philox purpose
addresses words by draw index, tree index and retry block. Multiply-high rejection removes range
bias. Eight rejected words count as one rejected draw.</li>
</ul>
<p>At each active depth, the trainer uses dense integer histograms to count classes for every
node, feature and bin. It evaluates all features and every threshold after a declared bin.
Codes at or above <code>binCount</code>, including <code>0xffffffff</code>, enter the missing bucket. Every threshold
considers both directions for that bucket. The last threshold can separate present from missing rows.</p>
<p>Both children must contain draws and strictly improve weighted Gini impurity. For child draw counts
<code>L</code> and <code>R</code> and sums of squared class counts <code>S_L</code>, <code>S_R</code> and <code>S_P</code> (parent), the score is
<code>S_L / L + S_R / R</code>. A split must exceed <code>S_P / (L + R)</code>. Exact integer cross-products compare
scores. Ties choose the smallest feature index, then the smallest bin index, then missing-right.
Leaves hold empirical class probabilities. Inference averages the trees with equal weight.</p>
<p>For maximum depth <code>d</code>, <code>trainer.model</code> declares a classification model with identity transform
and <code>nodeCount = treeCount * (2 ** (d + 1) - 1)</code>. Each tree reserves a complete binary heap.
Children at local slots <code>2 * slot + 1</code> and <code>2 * slot + 2</code> are stored as global node indices.
Leaf IDs are local heap slots. Unused slots are unreachable leaves with zero values.</p>
<table>
<thead>
<tr>
<th>Caller-owned output</th>
<th>Exact format and size</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>nodes</code></td>
<td>Six <code>uint32</code> words per node slot.</td>
</tr>
<tr>
<td><code>trees</code></td>
<td>Four <code>uint32</code> words per tree.</td>
</tr>
<tr>
<td><code>leafValues</code></td>
<td><code>outputCount</code> <code>float32</code> probabilities per node slot, in class order.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>outputCount + 1</code> <code>float32</code> words for inference, with multiplier 1 and zero base scores.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One <code>uint32</code>, set to 1 when all requested draws and supplied boundaries were accepted.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>One <code>uint32</code> counting rejected draws and malformed boundary rows.</td>
</tr>
</tbody>
</table>
<p>Add <code>graph.add(trainer)</code> before <a href="/luma-contributors/docs/api/forest-inference">GPUForestInference</a> and pass it
<code>trainer.model</code> and the four model views. In the default bin-code route, supply query bin IDs
as <code>float32</code>. Encode missing values as <code>NaN</code> in both routes. For permutation importance, pass those same model views and shape to
<code>createForestPermutationImportancePredictor</code>, which expects feature-major query rows. To fit on a
particular fold, run training with the fold's explicit bootstrap indices before scoring.</p>
<p>A draw is rejected when its row index is out of range, its label is outside the class range, or its
seeded sampler exhausts the retries. Any rejected draw clears <code>complete</code> and sets its tree's
exclusive node end to the root. Inference rejects the empty tree range and publishes zero prediction
validity and NaN predictions and scores. The trainer still writes diagnostic nodes and leaf values.
Every submission resets model data, dispatch gates and status. Declared dimensions and view layouts
are fixed at construction. Replay can update bins, labels and the selected bootstrap input.</p>
<p>Use output buffers distinct from the inputs. Output views must have disjoint logical byte ranges.
Views written by the same dispatch also need disjoint aligned storage binding ranges. For example,
<code>output.trees</code> and <code>output.parameters</code> may be adjacent in one buffer because they are written in
separate dispatches. Import each shared writable buffer under one graph handle.</p>
<p>The individual limits are 1,048,576 rows, 32 features, 32 bins plus the missing bucket, 32 classes,
64 trees, 2,048 draws per tree and depth 0–8. Each dense level histogram must fit 4,194,304 <code>uint32</code>
words. Its length is <code>treeCount * 2 ** level * levelFeatureCount * (binCount + 1) * outputCount</code>,
where <code>levelFeatureCount</code> is <code>featureCount</code> at nonterminal levels and 1 at maximum depth. Device
storage and dispatch limits further constrain the combined shape.</p>
<p>To score raw features, supply <code>binEdges</code> in feature-major order with exactly
<code>binCount - 1</code> strictly increasing, finite float32 boundaries per feature. Use the
same lower-inclusive boundaries to build <code>featureBins</code>, including
<a href="/luma-contributors/docs/api/gpu-raster/training-samples"><code>GPURasterTrainingFold</code></a>. An interior split uses
strict less-than at that boundary. A split after the last bin uses +Infinity to
distinguish finite values from missing values. A malformed boundary clears fit
completeness and adds to <code>status.invalidCount</code>. Check fit completeness before
consuming the model. Without <code>binEdges</code>, inference continues to accept float32 bin
codes.</p>
<p>{/* lens:GPUForestTraining */}</p>
<p>{/* parameters: GPUForestTraining generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuforesttraining-parameters"><code>GPUForestTraining</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUForestTraining</code>.</p>
<ul>
<li>Packer: <code>getGPUForestTrainingParameterValues(seed, scenario?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>number</code>)</li>
<li><code>scenario</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuclassificationagreement"><code>GPUClassificationAgreement</code></h2>
<p>{/* lens:GPUClassificationAgreement */}</p>
<p>Import <code>GPUClassificationAgreement</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> and
add it with <code>graph.add(new GPUClassificationAgreement(props))</code>. Compare shared class identities
at matching row or cell positions. Use the same encoding for both inputs, including any class-index
mapping applied to a model's output. The report measures agreement in sample-weight units.
Design-based accuracy and area inference use <code>GPUAreaAdjustedAccuracy</code>.</p>
<h3 id="gpuclassificationagreement-parameters"><code>GPUClassificationAgreement</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>columns</code></td>
<td>Set <code>referenceLabels</code> and <code>predictedLabels</code>, each with a packed scalar <code>values</code> view and optional <code>uint32</code> <code>mask</code>. Both columns have the same row count.</td>
</tr>
<tr>
<td><code>rasterPair</code></td>
<td>Supply <code>referenceBand</code>, <code>predictedBand</code> and one shared <code>grid</code> for already co-registered bands. Use nonempty band IDs, identity calibration and packed row-major buffer storage. Convert texture-backed bands with luma.gl's <code>GPURasterTextureToBuffer</code> first.</td>
</tr>
<tr>
<td><code>classOrder</code></td>
<td>Supply 1–64 unique integers from −2,147,483,648 to 4,294,967,294. The contributor exposes the declared order as a frozen snapshot.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>An optional packed <code>uint32</code> view. Nonzero rows are eligible.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Optional packed <code>float32</code> sample weights. Positive weights are in [2⁻³², 2³²]. Omitting the view assigns unit weight.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned packed views described below.</td>
</tr>
</tbody>
</table>
<p>Choose exactly one of <code>columns</code> and <code>rasterPair</code>. Either path accepts <code>uint32</code>, <code>sint32</code> or
<code>float32</code> labels. Integer labels match by identity, including both encodings of zero. A class
unrepresentable in one input format is absent on that axis. The row cap is 16,777,216 and device
storage limits apply. Construction fixes class order, formats, view shapes and optional bindings.
Updated view contents are picked up on replay.</p>
<p>Each mask and raster validity view keeps a row when nonzero. Zero masks or validity, band
nodata, float NaN labels, <code>0xffffffff</code> in unsigned labels and zero weights exclude pairs.
Float band nodata may be NaN or round to a finite float32. An otherwise eligible pair with an
undeclared label or malformed nonzero weight increments <code>invalidCount</code> once and clears
<code>complete</code>. Accepted pairs still contribute to the report. <code>validCount</code> counts accepted
rows before summing their weights.</p>
<h3 id="outputs-and-status">Outputs and status</h3>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Length and layout for <em>K</em> classes</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>confusionMatrix</code></td>
<td><code>float32</code></td>
<td><em>K</em>² in row-major order, reference rows and prediction columns in <code>classOrder</code>.</td>
</tr>
<tr>
<td><code>support</code></td>
<td><code>float32</code></td>
<td><em>K</em> reference row sums in sample-weight units.</td>
</tr>
<tr>
<td><code>precision</code>, <code>recall</code>, <code>f1</code>, <code>intersectionOverUnion</code></td>
<td><code>float32</code></td>
<td><em>K</em> each, in <code>classOrder</code>.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td><em>K</em> words. Precision uses bit value 1, recall 2, F1 4 and IoU 8.</td>
</tr>
<tr>
<td><code>overallAccuracy</code>, <code>kappa</code></td>
<td><code>float32</code></td>
<td>One scalar each.</td>
</tr>
<tr>
<td><code>status.validCount</code>, <code>status.invalidCount</code>, <code>status.complete</code>, <code>status.code</code></td>
<td><code>uint32</code></td>
<td>One scalar each.</td>
</tr>
</tbody>
</table>
<p>Provide disjoint logical ranges for the outputs and separate buffers for inputs and outputs.
Outputs written in the same dispatch also need disjoint aligned binding ranges. Keep the class
scores and support in separate buffers from the confusion matrix they read.</p>
<p>Precision uses the prediction column total and recall uses the reference row total. If a score's
denominator is zero or nonfinite, its value is zero and its validity bit is clear. The global status
codes are <code>success</code> (0), <code>empty</code> (1) for no positive mass, <code>undefinedKappa</code> (2) for zero
expected disagreement and <code>nonFiniteWeightSum</code> (3) for a nonfinite aggregate. Empty input
publishes two zero global scores. Undefined kappa publishes zero kappa with the computed
accuracy. A detected nonfinite aggregate publishes NaN global scores and clears <code>complete</code>.
Zero denominators can occur in a complete result.</p>
<p>The unweighted path uses a histogram and publishes exact integer confusion entries and support
through the row cap. The weighted path sorts encoded pairs and reduces each matrix cell in
float32. Accepted mass is bounded by 2⁵⁶. Large weight differences can round away small
contributions. All scores use float32.</p>
<h3 id="asymmetric-example">Asymmetric example</h3>
<p>With class order <code>[17, 4, 92]</code>, reference labels <code>[17, 17, 17, 17, 4, 4, 4]</code> and predictions
<code>[17, 17, 4, 4, 17, 4, 4]</code>, the unweighted matrix rows are <code>[2, 2, 0]</code>, <code>[1, 2, 0]</code> and
<code>[0, 0, 0]</code>. Overall accuracy is 4/7 and kappa is 4/25. With weights
<code>[1, 2, 0.5, 1.5, 1, 1, 4]</code>, the rows are <code>[3, 2, 0]</code>, <code>[1, 5, 0]</code> and <code>[0, 0, 0]</code>,
giving accuracy 8/11 and kappa 26/59. Class 92 has zero support and a zero validity word in both
cases. For a scikit-learn comparison, pass the same <code>labels</code> order and <code>sample_weight</code>,
and request <code>zero_division=0</code> for undefined class scores.
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html">Confusion matrix</a>
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html">Cohen's kappa</a>
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html">Precision, recall and F1</a>
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html">Jaccard score</a></p>
<h2 id="gpupermutationimportance"><code>GPUPermutationImportance</code></h2>
<p>Measure a fitted model’s reliance on each feature with <code>GPUPermutationImportance</code> from
<code>@luma-contributors/analysis/dataframe-analysis</code>. Add the producer with
<code>graph.add(new GPUPermutationImportance(props))</code>. Use
<code>createLinearPermutationImportancePredictor</code> with one coefficient per feature and a scalar
intercept, or <code>createForestPermutationImportancePredictor</code> with imported model views.
<a href="/luma-contributors/docs/api/forest-inference">Forest inference and model import</a></p>
<p>A custom <code>GPUPermutationImportancePredictor</code> declares
<code>estimatedCommandNodeCount</code> as an upper bound per prediction and returns at least one node
from <code>getCommandNodes(graph, request)</code>. Each request supplies a unique ID, the dataset shape,
column-major features and a row-aligned prediction destination. Write every prediction row,
using NaN for unusable predictions. Keep the prediction function and model consistent
across the baseline and all repeats.</p>
<p>Supply exact-length packed views. <code>features</code> contains <code>rowCount * featureCount</code> float32
values at <code>featureIndex * rowCount + rowIndex</code>. <code>targets</code> holds one float32 per row, optional
<code>blockIds</code> holds one uint32 per row, and <code>parameters</code> holds <code>[seedLow, seedHigh]</code> as uint32.
Counts, metric, predictor topology and the presence of <code>blockIds</code> are fixed for a compiled graph.
Feature, target, seed, block ID and model buffer contents can change on replay.</p>
<p>Each trial replaces one feature column. The GPU assigns one 32-bit Philox key per row from
the seed, feature index and repeat index, then stably sorts by key. Key ties retain source
row order. With <code>blockIds</code>, the shuffled source rows and original destination rows are
each stably grouped by block, so every destination receives a value from the same block.
Singleton blocks and rows with ID <code>0xffffffff</code> stay fixed and still enter scoring.</p>
<p><code>mse</code> and <code>mae</code> average squared and absolute errors. <code>accuracy</code> reports classification
error (one minus accuracy). Class labels and predictions must be integer indices in
<code>[0, 16777215]</code> encoded as float32. For a forest, use indices in the imported model’s
<code>classes</code> order. Importance is permuted loss minus baseline loss. This matches
baseline minus permuted score for a higher-is-better scorer. The implementation uses
its own seeded permutation sequence. <a href="https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html">scikit-learn permutation importance</a></p>
<table>
<thead>
<tr>
<th>Caller-owned output</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>baselineScore</code></td>
<td>One float32 loss on unpermuted rows.</td>
</tr>
<tr>
<td><code>mean</code></td>
<td>One float32 mean loss increase per feature. Positive means worse predictions after shuffling.</td>
</tr>
<tr>
<td><code>standardDeviation</code></td>
<td>One float32 population standard deviation per feature, with divisor <code>repeatCount</code>.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One uint32 per feature, 1 when the baseline and every repeat for the feature are usable.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One uint32, 1 when the baseline and all feature results are usable.</td>
</tr>
</tbody>
</table>
<p>Nonfinite predictions or targets, invalid class indices and losses outside the supported
float32 range invalidate a score. An invalid baseline publishes NaN and clears every
validity flag. An invalid repeat publishes NaN for its feature’s statistics and clears
that feature’s flag. Regression uses scaled residuals. The signed fixed-point reduction
combines loss differences with float32 rounding corrections. Terms below the data-derived
fixed-point unit can round away. Near underflow, the producer reports invalid when the MSE
reduces to zero with a potentially underflowed square, as for 4,096 zero predictions
against targets of 2⁻⁶². Near overflow, conservative reduction can invalidate a representable
mean, as for seven zero predictions against targets equal to the largest finite float32
under MAE.</p>
<p>Use disjoint writable binding ranges and buffers separate from inputs. Import each shared
writable buffer under one graph handle. Use separate buffers for <code>status.complete</code> and
<code>validity</code>. The limits are 1,048,576 rows, 256 features, 64 repeats, and 16,777,216 permuted
row evaluations (<code>rowCount * featureCount * repeatCount</code>). A separate 32,768-node cap
includes the predictor and permutation passes. Device binding limits apply to packed
views and scratch.</p>
<p>{/* lens:GPUPermutationImportance */}</p>
<p>{/* parameters: GPUPermutationImportance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupermutationimportance-parameters"><code>GPUPermutationImportance</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUPermutationImportance</code>.</p>
<ul>
<li>Packer: <code>getGPUPermutationImportanceParameterValues(seed)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>readonly [number, number]</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuwidenumericscan"><code>GPUWideNumericScan</code></h2>
<p>Low-level word-phase execution shared by exact Int64/Decimal128 aggregates and Float32 narrowing
diagnostics. All rows run in parallel, with validity chunks matching the packed word chunks.
Construction captures the phase list, chunk layout and output binding. The captured input and
output buffers remain caller-owned and can be updated between submissions.
Each phase and chunk publishes its WGSL, bindings, and workgroup size for inspection before
compilation. The word and validity bindings are read-only storage. The caller initializes the
result and owns the bounded readback. The aggregate and diagnostic functions use this helper.
Precision, row limits, CPU references and the exact bigint integer-error representation are
described in the <a href="/luma-contributors/docs/api/reused-analysis-preparation">public preparation and profiling contracts</a>.</p>
<h2 id="gpusensitivityindices"><code>GPUSensitivityIndices</code></h2>
<p>Use <code>GPUSensitivityIndices</code> from <code>@luma-contributors/analysis/dataframe-analysis</code> to estimate
how independent uncertain parameters affect model responses. A response column can represent a
scalar metric or one cell on a fixed raster grid.</p>
<p>Create an independent uniform design with
<code>createGPUSensitivitySaltelliDesign({bounds, baseSampleCount, seed})</code>. The seeded Philox
design emits A, one hybrid AB per parameter, then B for each base sample. Hybrid i replaces
only parameter i of A with its value in B. For one-at-a-time screening, call
<code>createGPUSensitivityMorrisDesign({bounds, trajectoryCount, levelCount, delta, seed})</code>.
It samples a start, direction and parameter order for each trajectory. Use an even
<code>levelCount</code> from 2 to 65,536. The normalized step <code>delta</code> must be a positive lattice multiple
at most 1 and defaults to <code>levelCount / (2 * (levelCount - 1))</code>. The design rejects steps
that collapse to the same float64 coordinate. Both designs return sample-major float64
<code>values</code>. Morris also returns one signed <code>steps</code> code per trajectory and parameter. The
magnitude gives the one-based row within the trajectory at the end of the move and the sign
gives its direction.</p>
<p>Evaluate the model for every design row in order. For a GPU model with a per-frame parameter
buffer, <code>runGPUSensitivityDesign</code> compiles a caller-supplied adapter once. <code>setParameters</code>
writes the current sample, and <code>addNodes</code> records the model with outputs written to the
provided transient sample view. The runner copies each response to a caller-owned destination
and drains the queue between batches. The model topology and response layout stay fixed.
Set an explicit <code>maximumSampleCount</code> budget and choose a <code>batchSize</code> of 1–1,024.
A callback failure can leave a prefix written. With <code>GPUWeightedOverlay</code>, pack the sample
weights with <code>getGPUWeightedOverlayParameterValues</code> and keep the raster cell order.</p>
<p>Import the float32 model responses as <code>modelOutputs</code>, indexed by
<code>sampleIndex * columnCount + columnIndex</code>. Add the estimator with
<code>graph.add(new GPUSensitivityIndices(props))</code>, selecting <code>method: 'sobol'</code> or
<code>method: 'morris'</code>. Allocate each result view with <code>parameterCount * columnCount</code> rows in
parameter-major order, and give <code>output.status.complete</code> a one-row uint32 view. The method,
dimensions, resample count and view topology are fixed at construction. Rewrite the view
contents to replay the graph.</p>
<p>For Sobol, pack the two uint32 seed words with <code>getGPUSensitivitySobolParameterValues</code>.
<code>output.firstOrder</code> uses Saltelli's <code>mean(B * (AB - A)) / variance(concat(A, B))</code>, with B
centered by the mean of the full design including the hybrids. <code>output.totalOrder</code> uses
Jansen's <code>mean((A - AB)^2) / (2 * variance(concat(A, B)))</code>. The pooled variance divides by the
number of A and B rows. Both estimates are zero when pooled variance divided by full-column
population variance is at most <code>2^-52</code>. A nonfinite sample or constant full response column
clears validity for that column. Finite estimates can fall outside [0, 1].</p>
<p>Use <code>resampleCount: 0</code> for point estimates or 2–256 for intervals. Bootstrap resampling
draws aligned base rows with replacement across every parameter and response column. A finite
constant A/B draw contributes zero to the bootstrap estimates when the full column has usable
variance. <code>firstOrderConfidence</code> and <code>totalOrderConfidence</code> hold 95% half-widths equal to
1.9599639845 times the bootstrap sample standard deviation. Add and subtract each half-width
from its point estimate.
<code>confidenceValidity</code> reports usable intervals and clears when resampling is disabled. With
intervals enabled the completion certificate reduces interval validity and can use an aligned
disjoint range of the point validity buffer.</p>
<p>For Morris, supply <code>steps</code> from the design and pack the normalized <code>delta</code> with
<code>getGPUSensitivityMorrisParameterValues</code>. The elementary effect is the response difference
from the lower input level to the higher level divided by normalized delta. <code>mu</code> is the signed
mean, <code>muStar</code> is the mean absolute effect and <code>sigma</code> is the standard deviation with divisor
<code>trajectoryCount - 1</code>. For a linear response <code>y = coefficient * x + intercept</code>, <code>mu</code> is the
coefficient times the physical parameter range. The GPU verifies the absolute step codes in each
trajectory form a permutation. An invalid or duplicate step code clears all Morris validity
flags for that submission. Nonfinite responses invalidate the effects they enter.</p>
<p>Unusable statistics publish NaNs with zero validity. <code>status.complete</code> is 1 when all requested
statistics are usable. Fixed-order float32 reductions can invalidate Sobol estimates when full
column variance is zero, subnormal or nonfinite, or a varying A/B pool has zero, subnormal or
nonfinite variance. Rescale extreme responses before upload to keep differences and moments
representable. The analyzer supports up to 64 parameters, 262,144 base samples or trajectories,
262,144 parameter-column results, 16,777,216 packed matrix elements and 33,554,432 reduction
contributions, subject to device storage limits.</p>
<p>The estimators follow <a href="https://doi.org/10.1016/j.cpc.2009.09.018">Saltelli et al. (2010)</a>,
<a href="https://doi.org/10.1016/S0010-4655(98)00154-4">Jansen (1999)</a>, and
<a href="https://doi.org/10.1080/00401706.1991.10484804">Morris (1991)</a>.</p>
<p>{/* lens:GPUSensitivityIndices */}</p>
<p>{/* parameters: GPUSensitivityIndices generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusensitivityindices-parameters"><code>GPUSensitivityIndices</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>: <code>GPUSensitivityIndices</code>.</p>
<ul>
<li>Packer: <code>getGPUSensitivityMorrisParameterValues(delta)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>delta</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUSensitivitySobolParameterValues(seed)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>seed</code> (<code>GPUSensitivitySeed</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};