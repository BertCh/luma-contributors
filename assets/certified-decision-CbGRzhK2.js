var e={slug:`api/analysis-core/certified-decision`,title:`Certified float32 decisions`,html:`<h1 id="certified-float32-decisions">Certified float32 decisions</h1>
<p>See the <a href="/luma-contributors/docs/api">API index</a> for the other analysis entry points.</p>
<h2 id="gpucertifieddecision"><code>GPUCertifiedDecision</code></h2>
<p>Use <code>GPUCertifiedDecision</code> to certify orientation, incircle or threshold signs on the GPU.
The output records a sign for every certified row and a stable list of source row IDs to
recheck on the CPU. The GPU uses float32 error bounds. Rounding can change which rows need
rechecking across backends.</p>
<p>Set <code>kind</code> and the view layouts when constructing the graph. Use
<code>getGPUCertifiedDecisionParameterValues(kind, values)</code> to pack the raw float32 words into a
<code>uint32</code> view. Rewrite the contents of <code>parameters</code> between runs. The spatial context is
compile-time and defaults to native planar coordinates.</p>
<table>
<thead>
<tr>
<th>Kind</th>
<th>Words per row</th>
<th>Layout</th>
<th>Positive sign</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>orientation</code></td>
<td>6</td>
<td>first x/y, second x/y, third x/y</td>
<td>Counterclockwise turn.</td>
</tr>
<tr>
<td><code>incircle</code></td>
<td>8</td>
<td>first x/y, second x/y, third x/y, query x/y</td>
<td>Inside the circle for counterclockwise vertices. Reversing vertex order flips the sign. A collinear triple has a signed determinant. The circle interpretation requires a noncollinear triple.</td>
</tr>
<tr>
<td><code>threshold</code></td>
<td>4</td>
<td>estimate, threshold, estimateError, thresholdError</td>
<td>The underlying estimate operand exceeds the underlying threshold operand.</td>
</tr>
</tbody>
</table>
<p>Project or subtract an origin before packing geometry, and retain the resulting original
coordinates for CPU rechecking. A <code>Float64Array</code> marks each inexact conversion to
float32, including overflow, with the raw quiet NaN word <code>0x7fc00000</code>. One marker defers the
whole row. A <code>Float32Array</code> provides a zero-copy word view and declares that its coordinates
are the source values. Callers preparing geometry words directly must mark inexact conversions.</p>
<p>Threshold rows use a <code>Float32Array</code>. Supply nonnegative float32 upper bounds on the absolute
error of both encoded estimates, including upstream estimation and conversion error. The row
<code>[2, 1, 0.25, 0.125]</code> encloses the operands in <code>[1.75, 2.25]</code> and <code>[0.875, 1.125]</code>, so the GPU
can certify a positive sign. Touching or overlapping intervals go to recheck.</p>
<p>Allocate one <code>sint32</code> decision per source row, a <code>uint32</code> ID view with the desired capacity and
five separate scalar <code>uint32</code> status views. Keep the input separate from outputs and the output
logical ranges disjoint. Aligned binding ranges must be disjoint within a dispatch. With an
empty batch the status-only dispatch binds all five scalars. Unbound zero-length views may
begin at the end of their graph buffer.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.decisions</code></td>
<td><code>-1</code> or <code>1</code> is certified. <code>2</code> (<code>CERTIFIED_DECISION_UNCERTAIN</code>) requests a recheck. Extra rows remain untouched.</td>
</tr>
<tr>
<td><code>output.uncertain.ids</code></td>
<td>Retained source row indices in ascending order. Read only the live prefix.</td>
</tr>
<tr>
<td><code>output.uncertain.status.count</code></td>
<td>Number of IDs in the live prefix.</td>
</tr>
<tr>
<td><code>output.uncertain.status.requiredCount</code></td>
<td>Total rows that need fallback.</td>
</tr>
<tr>
<td><code>output.uncertain.status.overflow</code></td>
<td>One when the destination capacity omitted at least one ID.</td>
</tr>
<tr>
<td><code>output.status.unresolvedCount</code></td>
<td>Total rows needing fallback, including omitted IDs.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One when every row already has a certified sign, including an empty batch.</td>
</tr>
</tbody>
</table>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUCertifiedDecision,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUParameterBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUCertifiedDecisionParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCertifiedDecisionOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCertifiedDecisionOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUCertifiedDecisionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'threshold'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'certified-threshold-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: words.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: words</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCertifiedDecision</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'threshold'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h3 id="cpu-recheck">CPU recheck</h3>
<p>After submission, read back <code>requiredCount</code>, <code>count</code> and the live ID prefix. Pass the ID
prefix, unclamped <code>requiredCount</code>, source row count and source-row callback to
<code>recheckCertifiedDecisionsOnCPU(ids, requiredCount, rowCount, recheck)</code>. For thresholds, call
<code>getCertifiedThresholdDecisionOnCPU</code> on the original operands. For geometry, call
<code>getCertifiedOrientationDecisionOnCPU</code> or <code>getCertifiedIncircleDecisionOnCPU</code> on the original
coordinates. The shared CPU predicates resolve cancellation with integer arithmetic. True
ties return zero. Nonfinite inputs remain unresolved.</p>
<p>Apply the sparse patches at the returned IDs in input order: <code>decisions[index]</code> patches
<code>ids[index]</code>. Recheck <code>status.uncertainCount</code> counts the retained rows resolved, including
ties, and <code>status.unresolvedCount</code> counts remaining rows, including omitted IDs. If the
compact ID list overflowed, increase its capacity and resubmit to get the omitted IDs.</p>
<h3 id="known-limits">Known limits</h3>
<ul>
<li>The maximum batch holds <code>MAXIMUM_CERTIFIED_DECISION_ROW_COUNT</code> (4,194,304) rows. Aligned
binding sizes must also fit the device limits.</li>
<li>The GPU admits zero or coordinate magnitudes in <code>[2^-8, 2^20]</code> for geometry. This keeps
determinant intermediates normal and finite. Out-of-range coordinates, inexact encodings,
and signs inside the computed error bound are deferred.</li>
<li>The GPU admits zero or magnitudes in <code>[2^-100, 2^100]</code> for threshold operands and radii.
Negative nonzero radii and nonfinite encodings are deferred. Supply original operands for
the host comparison.</li>
<li>The predicate stage has one invocation per row, followed by published stable compaction and
bounded output publication. The contributor declares at most 11 command nodes. Readback
and rechecking are explicit caller operations.</li>
</ul>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/dev-docs/findings.md#extended-precision-fp64">extended-precision findings</a>
describe the loss from narrowing large absolute coordinates before subtraction. A suitable
local frame can keep exact encodings within the GPU filter's envelope. The CPU fallback
uses the original coordinates in that frame for rows the float32 bound cannot certify.</p>
<h3 id="binding-free-wgsl">Binding-free WGSL</h3>
<p>Concatenate <code>CERTIFIED_DECISION_WGSL</code> with the kernel declarations.
<code>certifiedOrientationDecision(first, second, third)</code> and
<code>certifiedIncircleDecision(first, second, third, query)</code> take <code>vec2u</code> raw coordinate words.
<code>certifiedThresholdDecision(words)</code> takes a <code>vec4u</code> threshold row. All return the graph
contributor's signed codes. Preserve exceptional encodings and mark inexact geometry
conversions with a NaN word.</p>
<p>Computation lens coverage is pending.</p>
<p>{/* lens:GPUCertifiedDecision */}</p>
<p>{/* parameters: GPUCertifiedDecision generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucertifieddecision-parameters"><code>GPUCertifiedDecision</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUCertifiedDecision</code>.</p>
<ul>
<li>Packer: <code>getGPUCertifiedDecisionParameterValues(kind, values)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>kind</code> (<code>GPUCertifiedDecisionKind</code>)</li>
<li><code>values</code> (<code>Float32Array | Float64Array</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};