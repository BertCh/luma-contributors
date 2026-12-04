var e={slug:`api/analysis-core/fitting-kernels`,title:`Shared fitting kernels`,html:`<h1 id="shared-fitting-kernels">Shared fitting kernels</h1>
<p>See the <a href="/luma-contributors/docs/api">API index</a> for the other analysis entry points.</p>
<h2 id="overview">Overview</h2>
<p>Import these building blocks from <code>@luma-contributors/analysis/analysis-core</code>. The fitting kernels
operate on caller-supplied models and keep gradients and state on the GPU. The counter random stream
also provides a CPU sampler for replaying individual simulation draws.
The adaptive time step producer keeps a periodic advection field and its trial decisions on the GPU.</p>
<p>Compile-time shapes and loop bounds are validated at construction. Mutable values live in graph
views. The following limits are enforced; a device may impose a smaller binding limit.
Every binding is checked against the device at the start of <code>getCommandNodes</code>.</p>
<table>
<thead>
<tr>
<th>Subject</th>
<th>Condition / route</th>
<th>Enforced limit</th>
</tr>
</thead>
<tbody>
<tr>
<td>Total source <code>rowCount</code></td>
<td>Gradient sums, minibatch order and coordinate encoding; includes masked rows and all encoder chunks</td>
<td>2^24 = 16,777,216 (<code>GPU_FITTING_MAXIMUM_ROW_COUNT</code>)</td>
</tr>
<tr>
<td>Packed scalar fitting bindings</td>
<td>Gradient sums, minibatch order, Adam and encoder frequencies; each aligned binding range</td>
<td>128 MiB = 134,217,728 bytes, and the device storage-binding limit</td>
</tr>
<tr>
<td>Encoder row chunks</td>
<td>Coordinates, mask, features and validity; each aligned chunk binding range</td>
<td>Device <code>maxStorageBufferBindingSize</code>; no additional 128 MiB fitting cap; at most 2^32 − 1 scalar elements per chunk</td>
</tr>
<tr>
<td>Encoder total work</td>
<td>Fourier, across all source rows and chunks</td>
<td><code>rowCount * featureCount * dimensions &#x3C;= 5,000,000,000</code></td>
</tr>
<tr>
<td>Encoder total work</td>
<td>Spherical harmonics, across all source rows and chunks</td>
<td><code>rowCount * featureCount * (maximumDegree + 1) &#x3C;= 5,000,000,000</code></td>
</tr>
<tr>
<td>Gradient-sum / Adam parameters</td>
<td>Gradient sums <code>parameterCount</code>; Adam <code>gradients.length</code></td>
<td>1–100,000</td>
</tr>
<tr>
<td>Adam iteration budget</td>
<td>Each optimizer's <code>maximumIterations</code></td>
<td>1–10,000; <code>lossHistory</code> needs <code>maximumIterations + 1</code> floats</td>
</tr>
</tbody>
</table>
<p>Use minibatches to bound row-gradient and encoded-feature storage. These are planning bounds,
not throughput measurements on additional devices.</p>
<h2 id="gpufittinggradientsums"><code>GPUFittingGradientSums</code></h2>
<p>Takes <code>rowCount</code>, <code>parameterCount</code>, row-major scalar <code>gradients</code>, optional uint32 <code>mask</code>, and
<code>output.sums</code> (one float per parameter). A zero mask skips the row. Empty input writes zero sums.
Finite retained gradients are required; non-finite terms propagate. For a mean gradient, scale
contributions by the retained batch size in the derivative kernel. A loss can be reduced as a term.</p>
<p>One invocation sums one parameter over at most 256 rows. Separate dispatches merge adjacent tile
partials in a fixed binary tree, including odd final tiles. The node count is
<code>1 + ceil(log2(max(1, ceil(rowCount / 256))))</code> (at most 17). Padding invocations never access rows.
Results are repeatable on a device/compiler; floating-point reassociation and trig precision mean
there is no cross-device bit identity guarantee. No atomics or compensated-sum identity is used.</p>
<h2 id="gpuadamstep"><code>GPUAdamStep</code></h2>
<p>Implements <a href="https://arxiv.org/pdf/1412.6980">Kingma and Ba, Algorithm 1</a>:</p>
<p><code>first = beta1 * first + (1 - beta1) * gradient</code>,
<code>second = beta2 * second + (1 - beta2) * gradient²</code>,
<code>weight -= learningRate * (first / (1 - beta1^t)) / (sqrt(second / (1 - beta2^t)) + epsilon)</code>.</p>
<p>The second-moment contribution uses a significand/exponent decomposition for gradients above
2^63, so a compiler cannot square the unscaled gradient before its small multiplier. The corrected
square root likewise divides bounded significands, takes a square root in a bounded range, and
restores half the exponent difference. Integer bit operations separate these calculations from
the original magnitudes and prevent floating-point reassociation across the decomposition.
For a first gradient of 1e20, the stored moments and the roughly 1e20 denominator are representable,
while both an unscaled square and <code>second / secondCorrection</code> would require roughly 1e40.
The final update also multiplies/divides bounded significands, combines the learning rate,
first-moment correction and denominator exponents, and restores only the final update's scale.
This preserves representable updates when <code>learningRate * correctedFirst</code> would overflow or
underflow. Scale restoration uses integer float32 encoding, with nearest-even rounding at
subnormal boundaries; device flushing of subnormal arithmetic results can still apply.</p>
<p>Pass finite current gradients, a scalar current loss and <code>parameters</code> packed by
<code>getGPUAdamStepParameterValues</code> (a float32 <code>GPUParameterBuffer</code> can host it). The packer accepts
<code>learningRate</code>, <code>beta1</code>, <code>beta2</code>, <code>epsilon</code>, <code>tolerance</code> and <code>skipZeroGradient</code>. Defaults are
0.001, 0.9, 0.999, 1e-8, zero (convergence disabled) and false. Values can change without recompiling.
Changing betas during a fit uses the new beta raised to the global step count; keep them fixed for
standard Adam. Zero betas are supported. Epsilon must be at least 1e-30.</p>
<p>Bias correction keeps the gap <code>C(t) = 1 - beta^t</code> directly, starting from <code>C(1) = 1 - beta</code>.
It composes blocks using <code>C(2n) = C(n) * (2 - C(n))</code> and
<code>C(n+m) = C(n) + (1 - C(n)) * C(m)</code>, by the bits of t (at most 14 rounds for the budget).
The sum has nonnegative terms and never subtracts an approximate power from one;
<a href="https://www.w3.org/TR/WGSL/#floating-point-accuracy">WGSL pow accuracy</a> inherits the error of
<code>exp2(t * log2(beta))</code>, which that subtraction would amplify near one. Headless regressions
compare both the corrections and single-step weights to NumPy at the first step, binary block
boundaries and the 10,000-step budget, including the largest float32 beta below one.</p>
<p>The output owns persistent <code>weights</code>, <code>firstMoment</code>, <code>secondMoment</code>, <code>lossHistory</code>, and required
uint32 status scalars <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>, <code>invalidCount</code>.
Use separate buffers. Initialize moments and all status scalars to zero and supply initial weights.
The history has <code>maximumIterations + 1</code> floats (budget 1–10,000). Entries through the latest evaluated
iterate are valid; later entries have unspecified contents. Reset state explicitly to start a new fit.</p>
<p>Each call emits two nodes: record the loss and decide whether to step, then an indirect-gated update.
The caller evaluates the model and its derivatives between steps. Call once more after the final
update with its loss to record <code>lossHistory[iterationCount]</code>; no additional update is performed.
A complete fit composes evaluation and step nodes for the budget, followed by this final evaluation
and step. Return the current weights even at the limit. The last update sets <code>converged=0</code> and
<code>iterationLimitReached=1</code>; a plateau detected at the final evaluation sets converged instead.
The helper itself never unrolls a fit or reads status back to the CPU. A composing contributor must
budget its whole graph and gate its evaluation nodes too, keeping each run to tens of dispatches.</p>
<p>A positive tolerance stops before an update when
<code>abs(loss - previousLoss) &#x3C;= tolerance * max(1, abs(previousLoss))</code>. The implementation compares
a normalized relative change to tolerance, using a magnitude ratio and the losses' signs when
<code>abs(previousLoss) >= 1</code>. The ratio uses exponent/significand decomposition, so large opposite
losses cannot overflow the difference or tolerance product and falsely indicate convergence.
Same-sign losses use their finite difference before normalization, preserving small changes
between adjacent float32 values. For smaller previous losses the denominator is one and the
direct difference stays in range.
The current loss is recorded.
Finished calls preserve optimizer state. Invalid loss or packed parameters sets <code>invalidCount=1</code>
and skips the update. Gradients, weights and moments must be finite and second moments nonnegative;
they are not scanned by the control node. <code>skipZeroGradient</code> preserves weights and moments at zero
gradient, using the global bias-correction clock (not a sparse per-entry clock).</p>
<p>{/* parameters: GPUAdamStep generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuadamstep-parameters"><code>GPUAdamStep</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUAdamStep</code>.</p>
<ul>
<li>Packer: <code>getGPUAdamStepParameterValues(settings?)</code>, writes <code>GPU_ADAM_STEP_PARAMETER_LENGTH</code> (6) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAdamStepParameterValues</code>:</p>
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
<td><code>learningRate</code> (optional)</td>
<td><code>number</code></td>
<td>Positive multiplier on the bias-corrected weight update, defaulting to 0.001.</td>
</tr>
<tr>
<td><code>beta1</code> (optional)</td>
<td><code>number</code></td>
<td>First-moment decay coefficient in [0, 1), defaulting to 0.9.</td>
</tr>
<tr>
<td><code>beta2</code> (optional)</td>
<td><code>number</code></td>
<td>Second-moment decay coefficient in [0, 1), defaulting to 0.999.</td>
</tr>
<tr>
<td><code>epsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Stabilizer added to the square-root denominator, at least 1e-30 and defaulting to 1e-8.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative loss plateau threshold; zero disables early convergence.</td>
</tr>
<tr>
<td><code>skipZeroGradient</code> (optional)</td>
<td><code>boolean</code></td>
<td>True to skip weight and moment updates for exactly zero gradients, defaulting to false.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpufittingminibatchorder"><code>GPUFittingMinibatchOrder</code></h2>
<p>Takes <code>rowCount</code>, three uint32 <code>parameters</code> packed by
<code>getGPUFittingMinibatchOrderParameterValues([seedLow, seedHigh], epoch)</code>, and <code>output.order</code>.
<code>output.order</code> contains zero-based source row indices in <code>[0, rowCount)</code>, rather than external IDs.
A registered Philox 4x32-10 purpose generates one 32-bit key per original row; published stable
<code>GPUSort</code> sorts keys and original row IDs. Equal keys retain source order. Every row occurs exactly
once, even on collisions; finite-key ties introduce a small bias relative to an exactly uniform
permutation. Empty input is a no-op. Change the epoch for a different reproducible order. Slice
consecutive ranges of this permutation into minibatches in the model's GPU derivative kernel;
the final batch may be short. There is no row-sized CPU shuffling. The published sort has a
128-node conservative allowance, verified at the maximum row count by the node audit.</p>
<p>{/* parameters: GPUFittingMinibatchOrder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpufittingminibatchorder-parameters"><code>GPUFittingMinibatchOrder</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUFittingMinibatchOrder</code>.</p>
<ul>
<li>Packer: <code>getGPUFittingMinibatchOrderParameterValues(seed, epoch)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>readonly [number, number]</code>)</li>
<li><code>epoch</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpucounterrandomstream"><code>GPUCounterRandomStream</code></h2>
<p>Generate one <code>uint32</code>, <code>uniform</code>, <code>normal</code> and <code>exponential</code> sample per key row with
<code>graph.add(new GPUCounterRandomStream({keys, parameters, output, workgroupSize}))</code>. Pack each
<code>uint32x4</code> key row as <code>(scenario, cell, step, draw)</code>. Use
<code>getGPUCounterRandomStreamParameterValues(seed)</code> to fill a caller-owned one-word <code>uint32</code>
<code>GPUParameterBuffer</code>. All five address components accept integers from 0 through 2³² − 1.
Update the seed and key contents between submissions. Recompile when view layouts, row count or
workgroup size change.</p>
<p>Supply four packed result views of at least <code>keys.length</code> rows and two packed one-row <code>uint32</code>
status views. All views must belong to the target graph. Bound buffers require storage usage.
Writable buffers must be disjoint from input buffers, and aligned writable binding ranges must
be disjoint from one another. Only the first <code>keys.length</code> result rows are written. The key view
supports up to <code>MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT</code> (8,388,608) rows. Each aligned binding
must fit the device. <code>workgroupSize</code> defaults to 64 and accepts device-supported powers of two
from 2 through <code>MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE</code> (256).</p>
<p>After submission completes, <code>output.status.complete = 1</code> certifies that all requested rows were
written. <code>output.status.approximation = 1</code> marks the fixed-point distribution transforms on
nonempty batches. An empty batch writes only <code>complete = 1</code> and <code>approximation = 0</code>.</p>
<p>The CPU function <code>getCounterRandomSample(key)</code> returns all four samples. In shaders, include
<code>COUNTER_RANDOM_STREAM_WGSL</code>, construct <code>CounterRandomKey(seed, scenario, cell, step, draw)</code> and
call <code>counterRandomUint32</code>, <code>counterRandomUniform</code>, <code>counterRandomNormal</code> or
<code>counterRandomExponential</code>. This stream supplies Philox 4x32-10 with
<code>(cell, step, draw, 0x43525331)</code> as its counter and <code>(seed, scenario)</code> as its key.
<a href="https://random123.com/papers/random123sc11.pdf">Salmon et al., Parallel Random Numbers</a></p>
<p>The uniform float uses the top 24 bits of the first word, scaled into <code>[0, 1)</code>. The unit-rate
exponential uses the second word. The standard normal uses the last two words for the radius
and 24-bit angle of a Box–Muller draw. Both logarithms take 23-bit midpoint uniforms in
<code>[2⁻²⁴, 1 − 2⁻²⁴]</code>. This gives finite tails, with normal radius at most about 5.77 and exponential
at most about 16.64. CPU and GPU use the same fixed-point log and cosine polynomials, integer
square root, and round-to-nearest-even float32 conversion.</p>
<p>For paired comparisons with common random numbers, reuse the same <code>seed</code> and <code>scenario</code> across
modeled scenarios and keep stable <code>cell</code>, <code>step</code> and <code>draw</code> addresses for corresponding events.
Equal addresses replay regardless of execution order, batching or workgroup size. Assign each
event its own draw address so that skipping one event leaves later draws in place. Change the
<code>scenario</code> key to address a different stream.</p>
<p>Computation lens coverage is pending (GN-TWIN-05).</p>
<p>{/* lens:GPUCounterRandomStream */}</p>
<p>{/* parameters: GPUCounterRandomStream generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucounterrandomstream-parameters"><code>GPUCounterRandomStream</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUCounterRandomStream</code>.</p>
<ul>
<li>Packer: <code>getGPUCounterRandomStreamParameterValues(seed)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpumultilevelmontecarlo"><code>GPUMultilevelMonteCarlo</code></h2>
<p>Import <code>GPUMultilevelMonteCarlo</code> from <code>@luma-contributors/analysis/analysis-core</code>. It estimates
the expected scalar payoff of the finest supplied forward model. Pass the models in one trusted
WGSL function, indexed from coarsest to finest. Use the same random addresses for shared
stochastic inputs. For example, a coarse time grid can aggregate increments from the fine grid.
Keep each path's work bounded and preserve each model's marginal distribution when coupling.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">fn</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> evaluateMonteCarloModel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(level: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">u32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, key: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">MultilevelMonteCarloKey</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> f32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> draw </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> counterRandomUniform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">multilevelMonteCarloRandomKey</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0u</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0u</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> f32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(level) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> draw;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Use <code>multilevelMonteCarloRandomKey(key, step, draw)</code> with the shared Philox uint32, uniform,
normal and exponential samplers. The pilot and production phases for term <code>termIndex</code> use
scenarios <code>scenarioOffset + 2 * termIndex</code> and <code>scenarioOffset + 2 * termIndex + 1</code>.
The path's index within its phase is the counter's cell word. Use disjoint scenario ranges for
independent runs that share a seed. The WGSL signature and module are checked at graph compilation.</p>
<p>Pass <code>parameters</code> as a caller-owned <code>uint32</code> view of length <code>4 + levelCount</code>. Pack it with
<code>getGPUMultilevelMonteCarloParameterValues</code>. The seed is a uint32, and <code>scenarioOffset</code> defaults to
zero and can be at most <code>0xfffffff0</code>. Costs are per forward evaluation and must be within the
float32 bounds from 1e-12 to 1e12. <code>targetMSE</code> must be within the float32 bounds from 1e-20 to 1e20.
Optional packed <code>modelParameters</code> are read-only float32 scalars. In WGSL,
<code>readMultilevelMonteCarloModelParameter(parameterIndex)</code> returns NaN outside that view. Declare the
contributor with <code>graph.add(contributor)</code> and submit the compiled graph. Update the two parameter
buffers in place to replay with new settings.</p>
<p>The default <code>method: 'multilevel'</code> takes 1–8 models. Its terms are the coarsest payoff and each
adjacent fine-minus-coarse payoff. Each pair shares a random key, and its path cost is the sum of the
two evaluation costs. Pilot paths estimate the term variances. The continuous allocation uses
<code>clamp(scale * sqrt(variance / cost), 2, maximumSampleCount)</code> with a shared scale chosen to meet the
sampling MSE target when feasible. It rounds each count up. Positive-variance terms reach their
caps when the pilot estimates make the target unattainable. See <a href="https://people.maths.ox.ac.uk/~gilesm/files/OPRE_2008.pdf">Giles (2008), equation (12)</a>
for the allocation before imposing the sample bounds.</p>
<p>With <code>method: 'control-variate'</code>, supply exactly two models and set <code>coarseMean</code> to the exact
expectation of the coarse model. The first half of a pilot with at least four paths fits
<code>beta = Cov(fine, coarse) / Var(coarse)</code>. The remaining pilot paths estimate the variance of
<code>fine - beta * (coarse - coarseMean)</code> directly. A constant control in the fitting subset gives
beta zero. With two or three pilot paths, beta is zero and all pilot paths estimate the fine
variance. Fresh production pairs estimate the adjusted mean. Modeled cost includes both evaluations
for every attempted pair, including the small-pilot fallback.</p>
<p>Both sample budgets accept 2–262,144 paths per term. <code>output.mean</code>, <code>output.variance</code>,
<code>output.pilotVariance</code> and <code>output.sampleCount</code> have one row per term, with one term for control
variates. <code>sampleCount</code> counts attempted production paths, with two coupled evaluations counting
as one path. Both variance outputs use the sample divisor <code>N - 1</code>. The scalar <code>output.estimate</code>
sums the term means, keeping the high and low float32 parts through the telescoping sum. Published
means and the estimate are individually rounded to float32. Subnormal corrections can be lost,
and extreme finite payoffs can overflow the float32 moments.</p>
<p><code>output.estimatedMSE</code> is the sum of production term variances divided by their respective path
counts. It measures sampling error about the finest model expectation. Bias from model choice or
discretization is outside that estimate. <code>output.estimatedCost</code> includes pilot and production
evaluations in the supplied cost units. <code>output.controlCoefficient</code> is zero in multilevel mode.
A usable estimate sets <code>output.validity</code> and <code>output.status.approximation</code> to one. Check the
estimated MSE against the target because pilot noise and caps affect the achieved precision.</p>
<p>A nonfinite payoff or correction counts once per path in <code>output.status.invalidCount</code> and
invalidates the combined estimate. Invalid pilot results suppress production. Invalid settings
and moment failures also invalidate the combined estimate. The invalid-path counter counts payoff
or correction failures. Affected production terms, the combined estimate and estimated MSE publish
NaN, while attempted counts and usable diagnostics remain available. Invalid settings publish zero
counts and NaN cost. Output views may share one graph handle when their logical ranges are disjoint.
Views written by the same pass also need disjoint aligned storage-binding ranges.</p>
<p>Computation lens coverage is pending (GN-MF-01).</p>
<p>{/* lens:GPUMultilevelMonteCarlo */}</p>
<p>{/* parameters: GPUMultilevelMonteCarlo generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpumultilevelmontecarlo-parameters"><code>GPUMultilevelMonteCarlo</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUMultilevelMonteCarlo</code>.</p>
<ul>
<li>Packer: <code>getGPUMultilevelMonteCarloParameterValues(options)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMultilevelMonteCarloParameterValues</code>:</p>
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
<td>-</td>
</tr>
<tr>
<td><code>scenarioOffset</code> (optional)</td>
<td><code>number</code></td>
<td>First scenario address in the shared counter stream. Defaults to zero.</td>
</tr>
<tr>
<td><code>targetMSE</code></td>
<td><code>number</code></td>
<td>Requested sampling MSE relative to the expectation of the finest supplied model.</td>
</tr>
<tr>
<td><code>costs</code></td>
<td><code>readonly number[]</code></td>
<td>Positive costs of one forward evaluation, ordered from coarsest to finest.</td>
</tr>
<tr>
<td><code>coarseMean</code> (optional)</td>
<td><code>number</code></td>
<td>Exact expectation of the coarse model. Required for the control-variate method.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuadaptivetimestep"><code>GPUAdaptiveTimeStep</code></h2>
<p>Import <code>GPUAdaptiveTimeStep</code>, <code>GPUParameterBuffer</code> and <code>getGPUAdaptiveTimeStepParameterValues</code>
from <code>@luma-contributors/analysis/analysis-core</code>. Provide a packed <code>float32</code> scalar field on a
uniform periodic line. Positive <code>cellCrossingRate</code> moves values toward increasing cell indices.
Negative values move them toward decreasing indices. Use distinct physical buffers for every
port, including each status word and any replacement bindings used during encoding.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUAdaptiveTimeStep,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUParameterBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAdaptiveTimeStepParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUAdaptiveTimeStepOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> initialValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAdaptiveTimeStepOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> controls</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'advection-controls'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAdaptiveTimeStepParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCrossingRate: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumTimeStep: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    errorTolerance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.125</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// initialValues and output contain caller-owned graph views.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUAdaptiveTimeStep</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  initialValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: controls.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumSteps: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumRetries: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The initial duration is capped by <code>min(maximumTimeStep, courantFactor / abs(cellCrossingRate))</code>.
At zero rate the cap is <code>maximumTimeStep</code>. The first-order donor-cell stencil compares a full
step with two half steps. It computes the embedded error from the snapshot's second upwind
difference and the squared half-Courant number before rounding the candidate field. A GPU
maximum reduction gives one error per trial. Within tolerance, the GPU accepts the two-half-step
field and doubles the next proposal up to the cap. Otherwise it restores the snapshot and tries
half the duration if the budgets and float32 representation allow it.</p>
<p>The method is diffusive and uses a constant rate across the line. <code>errorTolerance</code> is absolute,
in field units, and applies locally to one trial. Nonfinite inputs or unusable packed controls
clear validity. At nonzero rate, a trial with a half-Courant number below the smallest positive
normal float32 counts as a rejection and stops the encoding. A duration below that minimum
also stops the encoding.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>initialValues</code></td>
<td>One packed <code>float32</code> view of 1–1,048,576 scalar cells.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>A packed four-word <code>float32</code> view. Rewrite its contents between encodings.</td>
</tr>
<tr>
<td><code>maximumSteps</code></td>
<td>1–256 requested physical steps. Also sizes <code>output.acceptedTimeSteps</code>.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>0–256 fixed trial slots per encoding, including rejected attempts.</td>
</tr>
<tr>
<td><code>maximumRetries</code></td>
<td>0–8 retries after a physical step's first failed error test. Defaults to 8.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Distinct caller-owned destinations for the accepted field, duration history and status.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>values</code></td>
<td>Source-sized <code>float32</code> field. Publishes the last accepted field, or the original when no step was accepted.</td>
</tr>
<tr>
<td><code>acceptedTimeSteps</code></td>
<td><code>float32</code> durations in seconds. The first <code>stepCount</code> entries are in acceptance order. The rest are zero.</td>
</tr>
<tr>
<td><code>status.stepCount</code>, <code>status.rejectionCount</code>, <code>status.iterationCount</code></td>
<td>Accepted steps, rejected trials and their sum for the encoding.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>One when all requested physical steps were accepted.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>One when the trial budget is exhausted before convergence.</td>
</tr>
<tr>
<td><code>status.retryLimitReached</code></td>
<td>One when a failed error test exhausts the retry budget. Both limit flags can be set on the same trial.</td>
</tr>
<tr>
<td><code>status.validity</code></td>
<td>Zero for unusable inputs or controls, a duration below the minimum, or a nonnormal half-Courant number at nonzero rate.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One for this numerical scheme.</td>
</tr>
</tbody>
</table>
<p>Each status field is a one-row <code>uint32</code> view. View shapes and budgets are fixed at construction.
Each encoding begins with the current input field and resets history and status. GPU gating skips
unused slots and still allows terminal rollback. The largest graph has 2,055 command nodes.
The caller submits the graph and can use the accepted field as input to a later encoding with a
distinct destination. Readback is optional after submission.</p>
<p>Computation lens coverage is pending (GN-ADAPT-02).</p>
<p>{/* lens:GPUAdaptiveTimeStep */}</p>
<p>{/* parameters: GPUAdaptiveTimeStep generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuadaptivetimestep-parameters"><code>GPUAdaptiveTimeStep</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUAdaptiveTimeStep</code>.</p>
<ul>
<li>Packer: <code>getGPUAdaptiveTimeStepParameterValues(settings)</code>, writes <code>GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAdaptiveTimeStepParameterValues</code>:</p>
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
<td><code>cellCrossingRate</code></td>
<td><code>number</code></td>
<td>Normal float32 signed velocity in cells per second, or zero. Positive moves toward increasing indices.</td>
</tr>
<tr>
<td><code>maximumTimeStep</code></td>
<td><code>number</code></td>
<td>Positive normal float32 cap on a proposed duration, in seconds.</td>
</tr>
<tr>
<td><code>courantFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Courant safety factor in [smallest positive normal float32, 1]. Defaults to 1.</td>
</tr>
<tr>
<td><code>errorTolerance</code></td>
<td><code>number</code></td>
<td>Finite nonnegative absolute local error tolerance, in the units of the input field.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpufittingcoordinateencoder"><code>GPUFittingCoordinateEncoder</code></h2>
<p>Takes scalar-packed <code>coordinates</code>, <code>rowCount</code>, optional <code>mask</code>, <code>spatialContext</code>, and
<code>output.features</code>/<code>output.validity</code>. Invalid/masked rows are zero-filled with validity zero. The
encoding, row count, widths and spatial context are compile-time; coordinates, masks and caller
frequency vectors are per-frame. Output is row-major, one scalar float per feature.</p>
<p>For <code>encoding: 'fourier'</code>, specify <code>dimensions</code> (2 or 3), <code>frequencyCount</code> (1–256) and caller-supplied
<code>frequencies</code> shaped <code>[frequencyCount, dimensions]</code>, in cycles per normalized coordinate unit.
The output interleaves <code>[cos(2π b·x), sin(2π b·x)]</code> per frequency, unit amplitude, as in
<a href="https://arxiv.org/pdf/2006.10739">Tancik et al., page 2</a>. Use a planar context and normalized local
coordinates (with an optional normalized third time/height component). No CRS transformation,
normalization or frequency sampling is implicit. A non-finite coordinate or phase, or absolute
phase above 8192 radians, invalidates the whole row.</p>
<p>For <code>encoding: 'spherical-harmonics'</code>, specify <code>maximumDegree</code> (0–39) and explicitly supply a
longitude/latitude context with metric <code>none</code> or <code>great-circle</code>. Coordinates are longitude then
latitude in <strong>degrees</strong>, in [-180,180] × [-90,90]. There are <code>(maximumDegree + 1)²</code> features.
The degree-39 limit supports 1600 basis values but does not imply compatibility with a pretrained
model's basis convention. No pretrained model is supplied.</p>
<p>The complex basis is <a href="https://dlmf.nist.gov/14.30.E1">DLMF 14.30.1</a>, including the Condon-Shortley
phase. For each degree l, write orders m=-l..l at index <code>l*l+l+m</code>:</p>
<table>
<thead>
<tr>
<th>Order</th>
<th>Real feature</th>
</tr>
</thead>
<tbody>
<tr>
<td>m &#x3C; 0</td>
<td>sqrt(2) Im(Y_l^abs(m))</td>
</tr>
<tr>
<td>m = 0</td>
<td>Y_l^0</td>
</tr>
<tr>
<td>m > 0</td>
<td>sqrt(2) Re(Y_l^m)</td>
</tr>
</tbody>
</table>
<p>The associated Legendre recurrence is <a href="https://dlmf.nist.gov/14.10.E3">DLMF 14.10.3</a>, with
normalization carried through each step to avoid factorial overflow. The diagonal follows
<a href="https://dlmf.nist.gov/14.7.E8">Rodrigues' formula</a>. Latitude uses <code>sin(latitude)</code> and <code>cos(latitude)</code>
to preserve polar offsets. Both poles and both representations of the antimeridian are covered.
The NumPy/SciPy fixture generator under <code>test/analysis-core/fitting</code> compares this convention to
<a href="https://docs.scipy.org/doc/scipy-1.15.1/reference/generated/scipy.special.sph_harm.html"><code>scipy.special.sph_harm</code></a>,
whose arguments are azimuth then colatitude in radians. Converting from another basis convention
is the caller's responsibility. GPU tolerances are stated in the headless specs.</p>
<h2 id="gpudensenetwork"><code>GPUDenseNetwork</code></h2>
<p>Evaluate a batch of feature rows or differentiate a small dense model with <code>GPUDenseNetwork</code>.
Supply <code>rowCount</code>, <code>inputWidth</code>, <code>layers</code>, packed <code>float32</code> inputs, model <code>parameters</code>, runtime
<code>controls</code> and caller-owned <code>output.predictions</code> and <code>output.status.complete</code>. The row count, layer
descriptors, backward mode and view layout are fixed when you construct the graph. Rewrite the
input, parameter or control bytes before replaying the graph with new values.</p>
<p>Each layer selects an output <code>width</code>, optional affine <code>layerNorm</code> and an <code>activation</code>. The default
activation is <code>identity</code>. The other choices are <code>relu</code>, <code>gelu</code> (tanh approximation), <code>sine</code>, <code>tanh</code>
and <code>sigmoid</code>. ReLU uses a zero derivative at zero. LayerNorm runs on the biased channels of each
row before activation and uses population variance. Separate passes store the biased channels
and their differences from the first channel before computing the mean and variance. The graph
uses luma.gl <code>GPUMatMul</code> and <code>GPUTranspose</code> for batch multiplication and backpropagation.</p>
<p>Call <code>getGPUDenseNetworkLayout(inputWidth, layers)</code> for the parameter count and layer offsets.
Each layer stores its weights in input-channel-major order, with element <code>(input, output)</code> at
<code>weightOffset + input * width + output</code>. Biases follow the weights. Layers with normalization
then store gamma followed by beta. Parameter gradients follow the same layout. Inputs,
predictions, targets, output adjoints and input gradients use packed batch-row-major storage.
Each view must match its declared shape. Use separate backing buffers for inputs and outputs,
and keep writable views from overlapping. Give the one-word <code>uint32</code> status its own buffer.</p>
<p>Pack <code>controls</code> with <code>getGPUDenseNetworkControlValues(layout, settings)</code>. It writes two float32
values per layer (<code>sineFrequencies</code> and <code>layerNormEpsilons</code>), followed by <code>huberDelta</code>. Sine
frequency defaults to 30 and accepts 1e-6 through 1e6. Epsilon defaults to 1e-5 and Huber delta
to 1. Both must be finite and at least 1e-30. The rounded float32 sine phase must be within
±128 radians. The shader reduces accepted phases to ±π in integer units of 2^-24 radians before
evaluating sine or cosine. An out-of-range phase clears <code>status.complete</code>.</p>
<p>Use <code>initializeGPUDenseNetworkParameters(layout, [seedLow, seedHigh], settings)</code> for deterministic
uniform Glorot, He or SIREN initialization. The default scheme chooses SIREN for sine, He for
ReLU and Glorot for other activations. SIREN uses a bound of <code>1 / inputWidth</code> for the first
layer and <code>sqrt(6 / inputWidth) / frequency</code> for subsequent layers. Supply the same layer
sine frequencies to the initializer and the control packer when you override them. Biases and
LayerNorm shifts start at zero. LayerNorm scales start at one.</p>
<table>
<thead>
<tr>
<th>Mode</th>
<th>Views</th>
</tr>
</thead>
<tbody>
<tr>
<td>Prediction</td>
<td>Omit <code>backward</code>.</td>
</tr>
<tr>
<td>External objective</td>
<td>Pass <code>backward.outputGradients</code> at the desired scale. The graph writes the vector–Jacobian product to <code>backward.parameterGradients</code> and <code>backward.inputGradients</code>.</td>
</tr>
<tr>
<td>Supervised loss</td>
<td>Pass <code>backward.targets</code>, <code>backward.loss</code> (<code>'mse'</code> or <code>'huber'</code>) and <code>backward.meanLoss</code>, plus both gradient outputs.</td>
</tr>
</tbody>
</table>
<p>MSE averages squared residuals across rows and output channels. Huber averages <code>0.5 * residual²</code>
up to delta and <code>delta * (abs(residual) - 0.5 * delta)</code> beyond delta. For opposite-sign tails,
Huber halves both magnitudes before adding them to preserve representable scaled loss when the
unscaled residual would overflow. Parameter gradients reduce within 256-row tiles and merge
adjacent partials in a fixed tree with odd tails carried forward. Gradient bits repeat on the
same device and compiler. CPU float64 and other WebGPU implementations can round differently.</p>
<p><code>status.complete</code> is one when inputs, parameters, predictions and requested gradients and loss
are finite and the active controls are valid. Check it before consuming results. An incomplete
supervised submission writes NaN to <code>backward.meanLoss</code>, which prevents <code>GPUAdamStep</code> from
advancing. To train, pass the mean loss and flat parameter gradient to <code>GPUAdamStep</code> and bind
its weights to the same model parameter view. Adam owns iteration status and loss history.
To reorder rows, gather paired inputs and targets using <code>GPUFittingMinibatchOrder</code>.</p>
<p>Supported shapes have 1–32 layers, 1–1,024 channels per layer and input, 1–16,777,216 rows and at
most 100,000 parameters. Each evaluation allows at most 5,000,000,000 multiply-accumulates.
The 256 MiB graph scratch cap sums logical transient sizes before lifetime reuse, including
the gradient and loss trees. Each binding is capped at 128 MiB or the lower device limit.
Reduce the batch size when the plan exceeds these bounds.</p>
<p>Embed <code>DENSE_NETWORK_LAYER_WGSL</code> once per shader to reuse the weight indexing, LayerNorm,
activation and derivative helpers. Pass a stored anchor-relative value and its relative mean to
<code>denseNetworkStandardize</code>. Include <code>getNaN</code> and <code>isFiniteValue</code> only once in the resulting shader.</p>
<p>Algorithm references include <a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>,
<a href="https://arxiv.org/abs/1606.08415">GELU</a> and <a href="https://arxiv.org/abs/2006.09661">SIREN</a>.
Computation lens coverage is pending.</p>
<h2 id="gpuensemblecmaes"><code>GPUEnsembleCMAES</code></h2>
<p>Import <code>GPUEnsembleCMAES</code> from <code>@luma-contributors/analysis/analysis-core</code>. Fit continuous
parameters by minimizing one scalar loss per candidate. The default <code>strategy: 'cma-es'</code> uses
positive-weight rank-one and rank-mu covariance updates and cumulative step-size adaptation.
<code>strategy: 'particle-swarm'</code> uses global-best particle swarm with independent per-component draws
and Clerc–Kennedy constriction. Both strategies search unconstrained coordinates. Rescale parameters
in the forward model when they have very different units.</p>
<p>Set <code>initialParameters</code> to the initial mean or swarm center, <code>initialStepSize</code> to the initial
search scale, <code>populationSize</code> to the candidates per generation, <code>maximumIterations</code> to the
generation budget and <code>seed</code> to a uint32 root seed. Each generation uploads candidate-major
float32 rows to <code>batch.parameters</code> and one common uint32 seed to <code>batch.seed</code>. Both buffers
require <code>STORAGE | COPY_DST</code>. The distinct <code>batch.scores</code> buffer requires <code>STORAGE | COPY_SRC</code>.</p>
<p>Set <code>maximumModelCommandNodes</code> to bound the nodes returned by <code>addModelNodes(context)</code>. Return
compute or copy nodes that read the supplied <code>parameters</code> and optional <code>seed</code> views and write one
float32 loss per candidate to the supplied <code>scores</code> view. The optimizer schedules the returned
nodes after clearing the score prefix to NaN. Failed lanes may leave NaN in place or write a
nonfinite score. Reset any model state that depends on the population and keep losses comparable
across generations. To use common random numbers, key corresponding draws in each candidate by
the shared seed and model-local coordinates and draw indices.</p>
<p><code>await optimizer.run()</code> starts a fresh search and reuses the compiled batch graph. Each generation
uses one submission and one readback of <code>4 * (populationSize + 1)</code> bytes, including a completion
token. A missing or stale token rejects the run and preserves the previous result. Keep borrowed
buffers and output arrays live and dedicated to one in-flight run. Destroy the optimizer and any
caller-compiled graphs before releasing borrowed buffers.</p>
<p><code>output.parameters</code> receives the exact float32 row of the best evaluated candidate and
<code>output.score</code> receives its loss. Ties select the lowest candidate index within a generation and
retain the incumbent across generations. CMA-ES adapts its latent float64 distribution using the
sampled steps. At very small step sizes, distinct latent samples can project to the same float32
row. With fewer than <code>floor(populationSize / 2)</code> finite scores in a generation, CMA-ES retains the
distribution and evolution paths.</p>
<p>The returned status reports <code>validity</code>, <code>iterationCount</code>, <code>invalidCount</code>, <code>converged</code>,
<code>iterationLimitReached</code>, <code>numericalFailure</code> and <code>approximation</code>. A finite incumbent sets
<code>validity</code>. <code>iterationCount</code> counts completed batches, and <code>invalidCount</code> counts nonfinite scores.
<code>converged</code> means an optional <code>targetScore</code> was met. A zero budget or an all-failed search publishes
NaN to the result prefix and score. Exhausting the generation budget sets <code>iterationLimitReached</code>,
including a zero budget. A host distribution breakdown, such as a covariance condition number
above 1e14, sets <code>numericalFailure</code>. The search also stops with this status before uploading a
population containing any parameter that projects to nonfinite float32. Any prior incumbent is
retained. The bounded search always reports approximation.</p>
<p>The hosted search accepts 1–100 parameters, 2–256 candidates and 0–4,096 generations. Aligned
storage bindings must fit the device. Each generation uses at most <code>2 + maximumModelCommandNodes</code>
nodes, capped at 32,768. Each attempted generation consumes a nonzero uint32 completion token
across runs on the same instance.</p>
<p>Use <code>computeEnsembleCMAESOnCPU</code> for CPU-resident models. Its synchronous callback receives the same
candidate layout and common seeds. Fixed seeds and model inputs reproduce the search on the same
runtime. Differences in score rounding near ties can change the subsequent search.</p>
<p>Algorithm references include <a href="https://arxiv.org/abs/1604.00772">Hansen, The CMA Evolution Strategy</a>,
Appendix A, and <a href="https://doi.org/10.1109/4235.985692">Clerc and Kennedy, The Particle Swarm</a>,
section IV.A.</p>
<p>{/* lens:GPUEnsembleCMAES */}</p>
<h2 id="gpuensemblecmaesbatch"><code>GPUEnsembleCMAESBatch</code></h2>
<p>Use <code>GPUEnsembleCMAESBatch</code> to score a single population in a command graph. Supply packed
<code>GraphDataView</code> ports for float32 <code>parameters</code>, uint32 <code>seed</code> and float32 <code>scores</code> with
<code>parameterCount</code>, <code>populationSize</code>, <code>maximumModelCommandNodes</code> and <code>addModelNodes</code>. The
producer checks aligned storage ranges before declaring nodes or invoking the adapter. It
clears the score prefix to NaN and declares at most <code>1 + maximumModelCommandNodes</code> nodes,
capped at 32,768. A direct <code>graph.add(optimizer)</code> also declares this single forward batch from
the optimizer’s borrowed buffers.</p>
<p>In a semantic <code>GPUGraph</code>, <code>GPUEnsembleCMAESBatchOperation</code> and
<code>CPUEnsembleCMAESBatchOperation</code> use the same named <code>parameters</code>, <code>seed</code> and <code>scores</code> ports.
Provide the appropriate GPU or CPU forward adapter. Each operation publishes one packed
score vector with NaN for omitted lanes. The graph owns submission and output readback.
<code>computeEnsembleCMAESBatchOnCPU</code> scores the same inputs directly with a synchronous adapter.</p>
<p><strong>Hosted-search operation-form exception.</strong> The host consumes the completed, verified score
readback before it can sample another population. The command-operation lowerer expands its
graph before submission, so the matched operation forms apply to the forward batch boundary.
The hosted CPU helper shares the result and status contract of <code>GPUEnsembleCMAES.run()</code>.</p>
<p>{/* lens:GPUEnsembleCMAESBatch */}</p>
<h2 id="gpuposeleastsquares"><code>GPUPoseLeastSquares</code></h2>
<p>Import <code>GPUPoseLeastSquares</code> from <code>@luma-contributors/analysis/analysis-core</code>. Add it to a
command graph with <code>graph.add(new GPUPoseLeastSquares(props))</code> to make one damped
reprojection attempt per independent calibrated pinhole camera.</p>
<p>Supply packed camera-frame <code>cameraPositions</code> (<code>float32x3</code>, x right, y down, z forward),
normalized pinhole <code>observations</code> (<code>float32x2</code>), and <code>mask</code> (<code>uint32</code>). Each view has
<code>batchCount * observationCount</code> rows, with the slots for each camera contiguous. A
nonzero mask retains the slot. Account for distortion and intrinsics when preparing the
observations. Every retained depth must exceed <code>minimumDepth</code> at the current pose
and under the trial transform. The optional <code>spatialContext</code> uses native planar units.</p>
<p>Supply one finite, nonnegative <code>damping</code> value per pose and a four-word <code>parameters</code> view
filled by <code>getGPUPoseLeastSquaresParameterValues</code>. The words are
<code>[huberScale, minimumDepth, minimumDamping, maximumDamping]</code> and default to
<code>[0, 1e-6, 0, 1e3]</code>. The damping bounds must be ordered and lie within [0, 1,000,000].
A zero Huber scale selects quadratic loss. A positive normal float32 scale applies one
Huber weight to the two-component reprojection residual. A raw subnormal scale gives
<code>INVALID_INPUT</code>. Shape, view layouts and spatial context are compile-time. Packed input
contents can change each frame.</p>
<p>The solver uses the equilibrated Cholesky factorization shared with DEM registration.
It checks the relative squared pivots of the undamped system against 1e-5, then solves
<code>(Jᵀ W J + damping · diag(Jᵀ W J)) step = −Jᵀ W residual</code> using clamped damping.
It evaluates fresh Huber costs over the original retained slots. The signed sum of
per-observation loss changes determines acceptance even when the published totals round
to the same float32 word. The GPU uses rounding-aware sums for totals and their change.
A strict decrease accepts the step and halves the damping down to the floor. A rejected
trial quadruples damping up to the ceiling, using 1e-6 to restart from zero. Rank
failures and exactly stationary rows keep the clamped damping.</p>
<p>Each observation loss is limited to 2^120 so 64 admitted terms fit in a float32 sum.
An oversized current loss gives <code>NUMERICAL_FAILURE</code>. An oversized trial loss gives
<code>TRIAL_INVALID</code>. The GPU also rejects residual components larger than 2^126 in
magnitude before evaluating the norm.</p>
<p>Provide caller-owned output views on distinct buffers, disjoint from the input buffers.
The <code>step</code> view holds six float32 words per pose, with a rotation vector in radians
followed by camera-frame translation. Unaccepted rows write a zero step. Apply an
accepted increment as <code>pointNext = Exp(rotationVector) * point + translation</code>, then
relinearize using the retained pose. The <code>diagnostics</code> view holds one
<code>float32x4</code> row per pose with current objective, trial objective, retained objective
and next damping. Missing objectives, unattempted trials and invalid trial objectives
are NaN. Invalid packed parameters or input damping leave next damping NaN. The
<code>flags</code> view holds one uint32 bitset per pose.</p>
<table>
<thead>
<tr>
<th>Flag</th>
<th align="right">Value</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>VALID</code></td>
<td align="right">1</td>
<td>The current linearization and solve were usable</td>
</tr>
<tr>
<td><code>ACCEPTED_STEP</code></td>
<td align="right">2</td>
<td>The trial reduced the objective</td>
</tr>
<tr>
<td><code>RANK_DEFICIENT</code></td>
<td align="right">4</td>
<td>The weighted undamped system failed the rank test</td>
</tr>
<tr>
<td><code>DAMPING_LIMIT_REACHED</code></td>
<td align="right">8</td>
<td>A rejected trial's next damping reached the configured maximum</td>
</tr>
<tr>
<td><code>INVALID_INPUT</code></td>
<td align="right">16</td>
<td>Parameters, damping, or an unmasked current point or observation were invalid</td>
</tr>
<tr>
<td><code>NUMERICAL_FAILURE</code></td>
<td align="right">32</td>
<td>The current objective, factorization or increment was unusable</td>
</tr>
<tr>
<td><code>TRIAL_INVALID</code></td>
<td align="right">64</td>
<td>A trial projection or the trial objective was unusable</td>
</tr>
<tr>
<td><code>STATIONARY</code></td>
<td align="right">128</td>
<td>The full-rank system had an exactly zero computed gradient</td>
</tr>
</tbody>
</table>
<p>The reference-tier GPU path handles up to 4,096 poses and 64 observation slots per
pose. The undamped rank check uses a 6 × 6 factorization. A positive damping value
requires a second factorization of the same size. The caller owns initialization,
damping feedback, relinearization and the outer stopping rule. In a semantic
<code>GPUGraph</code>, <code>GPUPoseLeastSquaresOperation</code> and <code>CPUPoseLeastSquaresOperation</code>
use the same five named inputs and three named outputs. For CPU-resident arrays,
call <code>computePoseLeastSquaresOnCPU</code>. The CPU forms accept larger shapes within
safe packed lengths and available typed-array storage. Both paths use the same
rank criterion. Float32 and float64 arithmetic can give different decisions near
rank and acceptance thresholds.</p>
<p>{/* lens:GPUPoseLeastSquares */}</p>
<p>{/* parameters: GPUPoseLeastSquares generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuposeleastsquares-parameters"><code>GPUPoseLeastSquares</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUPoseLeastSquares</code>.</p>
<ul>
<li>Packer: <code>getGPUPoseLeastSquaresParameterValues(parameters?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPoseLeastSquaresParameterValues</code>:</p>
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
<td><code>huberScale</code> (optional)</td>
<td><code>number</code></td>
<td>Huber transition radius in normalized image coordinates. Zero selects quadratic loss.</td>
</tr>
<tr>
<td><code>minimumDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Strict lower bound for positive camera depth, in camera position units.</td>
</tr>
<tr>
<td><code>minimumDamping</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>maximumDamping</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="inverse-problem-testing">Inverse-problem testing</h2>
<p>Import <code>TwinExperiment</code>, <code>FiniteDifferenceGradientCheck</code> and <code>AdjointDotProductCheck</code>
from <code>@luma-contributors/analysis/testing/inverse-problem</code>. Each takes its
options at construction and returns a host report from <code>await check.run()</code>.
Callbacks may be synchronous CPU functions or asynchronous GPU graph adapters.
Callbacks receive independent Float64Array inputs and own their graph,
submissions and readback. Run checks sequentially when their callbacks share
mutable GPU resources. Choose step sizes and tolerances for the adapter's
precision.</p>
<h3 id="twinexperiment"><code>TwinExperiment</code></h3>
<p>Supply <code>trueParameters</code>, a <code>forward</code> callback and an <code>invert</code> callback.
The inversion receives the observations after optional additive noise.
Supply <code>noise: {seed, sample}</code> with a uint32 seed and a sampler that returns
the same perturbation for the same seed and zero-based observation index.
The caller chooses the distribution and the inversion's work budget.</p>
<p>The report contains clean and noisy observations, recovered parameters,
Euclidean <code>recoveryError</code>, <code>relativeErrorPerParameter</code> and <code>status.passed</code>.
Recovery passes when the Euclidean error is within <code>recoveryTolerance</code>
and every parameter is within <code>parameterRelativeTolerance</code>. Relative
error divides the absolute difference by the greater of the truth
magnitude and <code>parameterScaleFloor</code>, which defaults to 1e-12.
Zero relative tolerance requires an exact match.
Parameter and observation vectors each contain 1 to 65,536 values.</p>
<h3 id="finitedifferencegradientcheck"><code>FiniteDifferenceGradientCheck</code></h3>
<p>Supply a scalar <code>objective</code>, a <code>gradient</code> callback and the <code>parameters</code>
at which to compare them. The check evaluates central differences from
<code>maximumStepSize</code> to <code>minimumStepSize</code> at <code>stepSizeCount</code> log-spaced sizes.
Each size is multiplied by the greater of one and the magnitude of the
perturbed parameter. Each coordinate must meet the sum of
<code>absoluteTolerance</code> and <code>relativeTolerance</code> times the greater of the supplied
gradient's magnitude and <code>gradientScaleFloor</code>.</p>
<p>Each step reports the largest relative component error, relative slope gap,
one-sided Taylor remainder, and observed orders for the central derivative
error and Taylor remainder. For smooth objectives the Taylor remainder
approaches second order before rounding dominates. The observed order is
null when either of the adjacent error magnitudes is zero or unavailable.
<code>bestRelativeError</code> and <code>bestStepSize</code> describe the best usable step and
prefer the finer step on ties. A pass requires the finest usable step and
its immediate predecessor to meet tolerance without persistent asymmetry.</p>
<p>Flat readbacks can make the result inconclusive. Use <code>assumeConstantObjective</code>
only on objectives known to be constant along a flat coordinate. Finer
unresolved stencils and material error growth can flag noise.
<code>status.complete</code> means every requested stencil was usable. When every
stencil is unusable, <code>status.validity</code> is false and both best-step fields
are null. Weighting that erases both one-sided slopes by underflow invalidates
that stencil. Scale the objective so those slope contributions are representable.</p>
<p>The sweep supports 1 to 64 parameters and 2 to 32 step sizes, with at most
4,097 objective calls and one gradient call.</p>
<h3 id="adjointdotproductcheck"><code>AdjointDotProductCheck</code></h3>
<p>Supply <code>applyJacobian</code> and <code>applyAdjoint</code> at the same linearization and
two nonzero probes, <code>parameterProbe</code> and <code>observationProbe</code>. Each probe
can contain up to 65,536 values. The check invokes each callback once and
compares the signed dot products <code>&#x3C;Jv, w></code> and <code>&#x3C;v, Jᵀw></code>. The tolerance is
<code>absoluteTolerance + relativeTolerance * max(abs(left), abs(right))</code>.
Products, sums and the tolerance comparison use exact arithmetic on the
float64 inputs. Reported dot products and errors are rounded to float64.</p>
<p>If a nonzero product falls below the normal float64 range, both dot
products and both error diagnostics are null, with <code>status.complete</code> and
<code>status.passed</code> false. Use scaled probes and repeat with several independent
pairs for broader coverage of the linearization.</p>
<h2 id="gpuscenarioensemble"><code>GPUScenarioEnsemble</code></h2>
<p><code>GPUScenarioEnsemble</code> from <code>@luma-contributors/analysis/analysis-core</code> runs a caller-supplied GPU
forward model over counterfactual parameters and mutable state. It reuses one fixed-layout
executable per containing command graph, binding the buffers for each batch during encoding.
An existing <a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuensemblefold"><code>GPUEnsembleFold</code></a> reduces the
resulting scalar observations per cell. The model defines the cell order, coordinate system,
units and convergence criteria. Use the same cell order for every scenario.</p>
<h3 id="model-adapter-and-batch-buffers">Model adapter and batch buffers</h3>
<table>
<thead>
<tr>
<th>Prop or port</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>scenarioCount</code>, <code>cellCount</code></td>
<td>Number of live scenarios and aligned scalar cells per scenario.</td>
</tr>
<tr>
<td><code>scenarioOffset</code>, <code>seed</code></td>
<td>First global scenario ID (default <code>0</code>) and a replayable uint32 seed buffer.</td>
</tr>
<tr>
<td><code>scenariosPerBatch</code></td>
<td>Fixed lane capacity, default <code>1</code>. The last batch may have fewer live lanes.</td>
</tr>
<tr>
<td><code>parameterCount</code>, <code>batches</code></td>
<td>Number of float32 parameters per lane and one buffer set per batch.</td>
</tr>
<tr>
<td><code>shared</code>, <code>stateLayout</code></td>
<td>Named shared read-only vectors and per-scenario strides for named mutable state.</td>
</tr>
<tr>
<td><code>addModelNodes</code>, <code>maximumModelCommandNodes</code></td>
<td>Adapter returning concrete compute or copy commands and its per-batch command budget.</td>
</tr>
<tr>
<td><code>fold</code></td>
<td>Replayable packed fold settings, optional percentile queries and named uint32 scratch buffers.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Scenario values, optional validity and named per-cell summaries with scalar status buffers.</td>
</tr>
</tbody>
</table>
<p>Allocate <code>ceil(scenarioCount / scenariosPerBatch)</code> batches. Each batch holds a full lane width
even at the tail. <code>context.batch[0]</code> is the first global scenario ID and <code>context.batch[1]</code> is
the live lane count. Guard inactive lanes. Index <code>context.output.values</code> and optional
<code>context.output.validity</code> by <code>lane * cellCount + cell</code> and add the generated storage offsets when
using <code>createWGSLKernelNode</code>. Nonzero validity keeps a cell. Parameters and each mutable state
view use the same lane-major layout with their own per-scenario strides. Initialize any scratch
the adapter reads on each invocation. Declare every resource access and write every live output.
The adapter returns its commands from <code>addModelNodes(context)</code>. The ensemble schedules them and
rejects writes to the batch descriptor, seed, parameters and shared inputs.</p>
<p>Embed <code>SCENARIO_ENSEMBLE_RANDOM_WGSL</code> once in the model shader. Pass
<code>scenarioEnsembleRandomKey(seed, firstScenario, lane, cell, step, draw)</code> to a counter sampler,
for example <code>counterRandomUint32</code>. Reuse the seed, scenario IDs and step and draw addresses to
replay samples across different batch widths. Use global cell IDs when tiling cells.</p>
<h3 id="fold-and-execution">Fold and execution</h3>
<p>Size scratch with <code>getGPUEnsembleFoldStateLengths</code> and pack inputs with
<code>getGPUEnsembleFoldParameterValues</code> and <code>getGPUEnsembleFoldPercentileValues</code> from
<code>@luma-contributors/analysis/dataframe-analysis</code>. Pass compatible <code>cellCount</code>, <code>binCount</code> and
<code>thresholdCount</code>, with <code>maximumIterations: scenarioCount</code>. Supply the exceedance scratch and
output when <code>thresholdCount</code> is positive. Supply both the percentile settings and the
percentile output to request queries. Every supplied buffer starts at byte zero. If either port
writes, use distinct physical buffers. Scenario <code>values</code> and <code>validity</code> require <code>STORAGE</code> and
<code>COPY_SRC</code>. Other ports require <code>STORAGE</code> and any copy usage the caller needs for uploads or
readback. Each scheduled phase checks its largest storage binding against the device limit.</p>
<p>Use <code>graph.add(ensemble)</code> to declare the model and fold in a caller-owned graph. For standalone
use, <code>submit()</code> compiles lazily and encodes all the batches and the fold in one command buffer.
Model state persists across replays. Upload fresh initial state when restarting a model. Seeds,
parameters, shared input values and fold queries can change between submissions. Discard an
encoder on encoding failure and retry with a fresh one. Destroy caller-compiled graphs before
the ensemble and destroy the borrowed buffers afterward.</p>
<p>For already-produced scenarios, add the commands from <code>ensemble.getSummaryCommandNodes(graph)</code>.
Import the shared buffers before adding the summary and reuse those views in adjacent nodes.
<code>graph.importGPUData</code> can also retrieve a view of an already imported buffer for a consumer.</p>
<h3 id="summary-and-limits">Summary and limits</h3>
<p>The summary resets on every run. <code>iterationCount</code> counts live scenarios, including all-missing
ones. An ensemble schedules exactly its fold budget, so <code>iterationLimitReached</code> stays zero on a
normal run. A cell with zero finite, valid observations has <code>validity = 0</code> and NaN statistics. Moments
include population variance and standard deviation. Strict exceedances (<code>value > threshold</code>)
are divided by all live scenarios, including missing observations at the cell. Exceedance and
percentile results are packed map-major. An observation outside the configured fixed-point or
histogram coverage clears <code>status.complete</code> and makes the affected moments or percentiles NaN.
<code>status.approximation</code> signals the approximate fold. The adapter reports any model status through
its own state or result values.</p>
<p>The fold supports up to 65,535 scenarios, 64 histogram bins, 16 thresholds and 16 percentile
queries. The command budget further limits the live scenario count. For a batch count of
<code>ceil(scenarioCount / scenariosPerBatch)</code> the bound is
<code>5 + 3 * scenarioCount + hasThresholds + hasPercentiles + batchCount * maximumModelCommandNodes &#x3C;= 32768</code>,
with each <code>has</code> flag equal to zero or one. <code>scenarioOffset + scenarioCount - 1</code> must fit uint32.
The adapter owns its numerical coverage, model stepping and dispatch splitting. The published
command graph's buffer rebinding supports one compiled forward executable across batches. The
semantic graph's <code>prepare()</code> would compile each invocation separately in the installed luma.gl.</p>
<p>Computation lens coverage is pending (GN-TWIN-01).</p>
<p>{/* lens:GPUScenarioEnsemble */}</p>`};export{e as default};