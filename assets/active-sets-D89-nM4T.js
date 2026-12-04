var e={slug:`api/analysis-core/active-sets`,title:`GPU active sets`,html:`<h1 id="gpu-active-sets">GPU active sets</h1>
<p>Use the active-set producers in <code>@luma-contributors/analysis/analysis-core</code> when a packed
mask or a changing frontier identifies the rows that need work.</p>
<h2 id="gpuactiveset"><code>GPUActiveSet</code></h2>
<p>Supply a packed <code>uint32</code> <code>mask</code>. Each nonzero word selects its zero-based source row.
<code>output.ids</code> receives the selected IDs in ascending source order up to its capacity. Read
only the prefix of length <code>output.status.count</code>. <code>overflow</code> is one if the destination dropped
a suffix. An optional <code>requiredCount</code> destination receives the total before clamping. Empty
masks and zero-capacity outputs still write every supplied status destination.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUActiveSet, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUActiveSetOutput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUActiveSetOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> activeSet</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUActiveSet</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({mask, output, workgroupSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(activeSet);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// When adding an indirect consumer, append its dispatch updater first.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dispatch</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> activeSet.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getDispatch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(dispatch.updateNode);</span></span></code></pre>
<p>Give the consumer <code>dispatch.condition</code> and declare <code>condition.buffer</code> as an indirect
resource. Build it for <code>output.ids.length</code> invocations with the same <code>workgroupSize</code> and
guard padded lanes with <code>output.status.count</code>. The graph owns the record and writes exactly
<code>ceil(count / workgroupSize)</code> workgroups. A count of zero issues zero workgroups.</p>
<p>Published <code>GPUVisibilityWorkflow</code> compacts directly into a destination at least as long
as the mask. A shorter destination uses scratch to preserve the same stable prefix and
overflow semantics. Mask length and ID capacity each range from 0 to 1,048,576. Indirect
workgroup size is a power of two from 2 to 256, defaults to 64 and must fit the device.
Indirect ID capacity must fit <code>workgroupSize * maxComputeWorkgroupsPerDimension</code>. Keep
the packed output and status views disjoint from the input and one another. Rewrite mask
contents between submissions.</p>
<p>Computation lens coverage is pending.</p>
<p>{/* lens:GPUActiveSet */}</p>
<h2 id="gpuactivesetpropagation"><code>GPUActiveSetPropagation</code></h2>
<p><code>grid.width</code> and <code>grid.height</code> describe a row-major index grid of up to 1,048,576 cells.
Both packed <code>uint32</code> masks have one word per cell. A nonzero <code>mask</code> makes a cell eligible
and a nonzero <code>seedMask</code> activates an eligible cell at round zero. An eligible cell
activates once two distinct orthogonal neighbors have activated. Newly activated cells
first contribute in the following round. The operation uses index adjacency.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUActiveSetPropagation,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUActiveSetPropagationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> views</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUActiveSetPropagationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'seedMask'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUActiveSetPropagation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: {width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">39</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">views,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dispatchMode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'adaptive'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Use <code>active-set</code> to expand the compact frontier, <code>whole-grid</code> to test every grid cell
during each live round, or <code>adaptive</code> to use whole-grid dispatch when the frontier covers
at least two-thirds of the grid. All modes produce identical arrivals for the same
inputs and budget. <code>active-set</code> is the default. The iteration budget is 0–1,024 rounds.
Its graph includes control dispatches for the full budget. Rewrite mask and seed contents
between submissions.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.arrivalIterations</code></td>
<td>One <code>uint32</code> word per cell. Seeds are 0, later arrivals are one-based, and blocked or unreached cells are <code>UNREACHED_ACTIVE_SET_ITERATION</code> (<code>0xffffffff</code>).</td>
</tr>
<tr>
<td><code>output.activeCounts</code></td>
<td>Optional packed frontier size per budgeted round, with zero after exhaustion.</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>Nonempty frontiers expanded.</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One when the frontier is empty at the end of execution.</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One when the budget ends with a nonempty frontier.</td>
</tr>
<tr>
<td><code>output.status.activeCellCount</code></td>
<td>Distinct frontier cells expanded across the completed rounds.</td>
</tr>
<tr>
<td><code>output.status.processedCellCount</code></td>
<td>Logical cell invocations, before workgroup padding.</td>
</tr>
<tr>
<td><code>output.status.wholeGridIterationCount</code></td>
<td>Rounds dispatched across the full grid.</td>
</tr>
</tbody>
</table>
<p>Each status destination is a separate one-row packed <code>uint32</code> view. A zero budget still
publishes seed arrivals. At the budget, a pending frontier sets <code>iterationLimitReached</code>
even when expanding it would discover no cells. Compare <code>processedCellCount</code> with
<code>grid.width * grid.height * iterationCount</code> to quantify avoided logical cell visits.
The comparison excludes setup, controller work, workgroup padding and memory contention.</p>
<p>Computation lens coverage is pending.</p>
<p>{/* lens:GPUActiveSetPropagation */}</p>
<h2 id="creategpuactivesetiterations"><code>createGPUActiveSetIterations</code></h2>
<p>Use this authoring helper to compose a bounded frontier on a packed <code>seedMask</code> and supply
custom WGSL through <code>expansion</code>. Add its nodes in order after any seed-mask initialization.
The helper owns seed compaction, alternating frontier storage, count resets, indirect dispatch
and status publication. The same row and iteration limits apply. Supply disjoint packed
output views and validate the external views when constructing a producer.</p>
<p>The WGSL body receives <code>activeRow</code> and one-based <code>nextIteration</code>. Call
<code>appendActiveSetRow(row)</code> to queue a row in the next frontier. Every appended row must stay
in the seed mask's row domain and occur at most once per round. To enable adaptive or
whole-grid dispatch, supply a <code>wholeGridPredicate</code> that identifies current frontier rows
while the expansion updates state. The generic <code>activeCellCount</code> is the number of
expanded frontier entries. A helper caller that reactivates rows can count a row more than once.</p>`};export{e as default};