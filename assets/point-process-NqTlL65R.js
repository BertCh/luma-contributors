var e={slug:`api/gpu-spatial-analysis/point-process`,title:`Point process contributors`,html:`<h1 id="point-process-contributors">Point process contributors</h1>
<p>These contributors add bounded, GPU-resident point-process stages to <code>@luma-contributors/analysis/gpu-spatial-analysis</code>; <code>GPUNetworkKernelDensity</code> and <code>GPUNetworkInhomogeneousK</code> belong to <code>@luma-contributors/analysis/gpu-network</code>. They implement <code>GPUCommandNodeProducer</code>: add them to a <code>GPUCommandGraph</code>, compile and encode the graph, then explicitly read back only the results the application needs. Input and output buffers remain caller-owned. Inputs cannot overlap outputs. Every storage stage fits the eight-binding WebGPU minimum.</p>
<p><code>GPUOPTICS</code> accepts a <code>times</code> column for ST-OPTICS; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-clustering">Space-time clustering</a>.</p>
<p>Continuous and balanced sampling operation forms require resolved views to match their declared
<code>frameRowCount</code>, <code>legacySiteCount</code> and <code>rowCount</code>, respectively. Mismatches are refused before
building GPU contributors, matching CPU execution. Both sampling backends capture declared counts,
input/output names and allocations at construction, including inherited getters; later caller
changes cannot change the population or remove a declared legacy-site check. Envelope contributors and both operation forms
capture their settings and output maps at construction; reusing or editing the caller's props
does not change an existing instance.</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>New behavior</th>
<th>Bound and status</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUInhomogeneousPointPattern</code></td>
<td>Supplied or estimated intensity, polygon border, translation or isotropic K, and annular pair correlation with optional Epanechnikov smoothing for translation</td>
<td>4096 events, 256 radii. Status codes are 0 valid, 1 empty erosion, 2 invalid input, 3 overlap work exhausted, 4 unresolved edge correction, and 5 valid isotropic K with unrepresentable pair correlation.</td>
</tr>
<tr>
<td><code>GPUPointPatternEnvelope</code></td>
<td>Resident simulation curves with pointwise envelopes, maximum-deviation or DCLF tests, and global extreme-rank tests with optional extreme-rank-length refinement</td>
<td>4096 simulations and 4096 ordinates, subject to the extreme-rank comparison limit. Status 1 rejects invalid curves or inputs used by the selected statistic.</td>
</tr>
<tr>
<td><code>GPUNetworkKernelDensity</code></td>
<td>Branch-length quadrature-normalized shortest-path intensity</td>
<td>At most 65,536 queries, 65,536 events, and 16,777,216 distances. <code>output.validity</code> is 1 for a usable query and 0 for an invalid or suppressed query. An event with no positive quadrature support invalidates every query.</td>
</tr>
<tr>
<td><code>GPUNetworkInhomogeneousK</code></td>
<td>Supplied-intensity network K with optional Ang geometry correction and three normalization conventions</td>
<td>1024 events, 256 radii, explicit pair budget; per-radius invalidity bitmask</td>
</tr>
<tr>
<td><code>GPUOPTICS</code></td>
<td>Exact reachability ordering, core distances, predecessors and DBSCAN/xi extraction</td>
<td>4096 events with the exhaustive reachability step, 1,048,576 with <code>neighborIndex: 'grid'</code> (the default above 4096), where xi extraction is limited to 65,536; minimumSamples up to 256, explicit maximumIterations; visited count, completion flag and excluded-invalid-row count</td>
</tr>
<tr>
<td><a href="#gpupoissondisksample"><code>GPUPoissonDiskSample</code></a></td>
<td>Seeded points with a minimum separation in a rectangle or raster mask</td>
<td>Up to 1,048,576 sampling cells and output rows, with overflow, convergence and coverage status</td>
</tr>
<tr>
<td><a href="#gpupoissondisksampleelimination"><code>GPUPoissonDiskSampleElimination</code></a></td>
<td>Weighted elimination to a requested count over supplied planar candidates</td>
<td>Up to 128 GPU candidates, with retained source indices, overflow and exact-count status</td>
</tr>
<tr>
<td><code>GPUSpatialBalancedSample</code></td>
<td>Finite-point stratified equal/unequal probability selection and design weights</td>
<td>4096 frame rows, 256 strata; per-stratum selected count and status 0 success, 1 invalid design/frame, 2 random-draw exhaustion</td>
</tr>
</tbody>
</table>
<h2 id="intensity-and-polygon-corrections">Intensity and polygon corrections</h2>
<p>When a failed preparation is retried on a fresh graph that already has a producer, call
<code>window.setRetryViews(freshGraph, {positions, featureOffsets, polygonOffsets, ringOffsets})</code>
before <code>freshGraph.add(window)</code>, using that producer's actual fresh views. If the original
preparation supplied an output summary, also provide <code>output: {summary}</code> with its equivalent
fresh view. Each range must match the original persistent buffer, format, row count, byte
offset and stride. This matters when a DynamicBuffer and its backing Buffer, or different
usage descriptors, create distinct logical handles for the same allocation. The mapping is
captured. Transient producers and their preparation handles must be recreated instead.</p>
<p><code>GPUInhomogeneousPointPattern</code> consumes a <code>GPUStudyWindowPreparation</code> added to the same graph first. The window supports holes and disconnected components. Event positions use that window's planar coordinate frame. <code>GPUInhomogeneousPointPattern</code>, <code>GPUSpatialBalancedSample</code> and <code>GPUContinuousSpatialSample</code> also take an optional <code>spatialContext</code>; only the default planar context is supported and longitude-latitude is rejected with the standard message. Border K evaluates the neighbor sum of each (radius, event) pair in its own invocation, then adds the terms per radius in fixed event order, so results do not depend on scheduling. Finite events outside the polygon are excluded. Invalid or zero intensity for an included event invalidates inference; events are never removed merely because their estimated intensity is small.</p>
<p>Supply <code>suppliedIntensity</code> to use externally specified positive intensities. Otherwise set <code>bandwidth</code> to estimate intensity at event locations with the normalized two-dimensional Epanechnikov kernel:</p>
<pre><code>K_h(d) = 2 / (pi * h²) * max(0, 1 - d² / h²)
lambda(x) = sum_j K_h(|x - x_j|) / integral_window K_h(|x - u|) du
</code></pre>
<p>The denominator reuses the polygon-window kernel-mass integration. <code>selfContribution: 'exclude'</code> is the default; <code>'include'</code> explicitly restores the event's own contribution. A sparse leave-one-out neighborhood can have zero intensity, which produces invalid inference rather than an arbitrary intensity floor. Estimated intensity is a plug-in procedure; it is not an unbiased estimator with known intensity.</p>
<p>For radius <code>r</code>, let <code>E(r)</code> be included events strictly farther than <code>r</code> from any polygon boundary (<code>b_i > r</code>, matching spatstat border erosion). The reduced-sample estimator is:</p>
<pre><code>K(r) = sum_{i in E(r)} (1/lambda_i) * sum_{j != i, dij &#x3C;= r} (1/lambda_j)
       / sum_{i in E(r)} (1/lambda_i)
</code></pre>
<p>No eligible focus at a valid radius gives NaN and status 1. All edge corrections require positive, finite, strictly increasing radii. The GPU validates the whole sequence on each submission. A malformed sequence gives status 2 and NaN for both K and pair correlation at every ordinate. The default <code>edgeCorrection: 'border'</code> uses this reduced-sample estimator. When the top-level <code>pairCorrelation</code> option is omitted, the output of that name is the difference of consecutive K values divided by annulus area. Erosion can make this difference negative. A valid annulus with equal K values gives zero even when its area underflows float32.</p>
<p>Set <code>edgeCorrection: 'translation'</code> to use the overlap area <code>A(h) = area(W intersect (W + h))</code> of the prepared polygon with its translated copy:</p>
<pre><code>K_translation(r) = sum_{i != j, dij &#x3C;= r} 1 / (lambda_i * lambda_j * A(xj - xi))
</code></pre>
<p>There is no fitted-intensity renormalization, matching <code>Kinhom(..., renormalise=FALSE)</code>. Distinct coincident events contribute with <code>A(0)=area(W)</code>; only self rows are excluded. Outside and nonfinite positions remain excluded, while invalid intensity for any included event invalidates inference. Boundary membership follows the prepared window's deterministic point-in-polygon convention. Inclusive distance thresholds are tested separately from the upstream histogram's boundary-bin convention.</p>
<p>Select a smoothed estimator explicitly:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUInhomogeneousPointPattern,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUInhomogeneousPointPatternProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTranslationPattern</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUInhomogeneousPointPatternProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'positions'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'studyWindow'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'radii'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  Required</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUInhomogeneousPointPatternProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'suppliedIntensity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>>) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUInhomogeneousPointPattern</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    edgeCorrection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'translation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    pairCorrelation: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      kernel: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'epanechnikov'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bandwidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      divisor: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'radius'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, zeroCorrection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'none'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumPairCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumOverlapEdgePairs: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65536</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The pair kernel is <code>k_h(t)=0.75/h * max(0,1-(t/h)^2)</code>. Its <code>bandwidth</code> is the compact support half-width <code>h</code>, corresponding to <code>pcfinhom(h=h)</code> or standard deviation <code>bw=h/sqrt(5)</code>. This bandwidth is separate from the two-dimensional intensity bandwidth. The estimate sums <code>k_h(r-dij)/(2*pi*r*lambda_i*lambda_j*A(xj-xi))</code> over ordered distinct rows. <code>zeroCorrection: 'reflection'</code> adds <code>k_h(r+dij)</code>; <code>'none'</code> applies no origin correction. <code>divisor: 'distance'</code> replaces <code>r</code> in the denominator with <code>dij</code> and rejects coincident distinct events with status 2. Upstream's distance-divisor path instead warns and omits their nonfinite terms; this contributor deliberately reports the unsupported inference. Both options require translation correction. Supplied, self-included estimated and leave-one-out estimated intensities use exactly the same downstream estimator.</p>
<p>Overlap is computed entirely on the GPU by signed fan composition: intersect each oriented edge triangle with each translated edge triangle, then sum signed areas. This supports concavity, holes and disconnected components without CPU triangulation or an intermediate readback. Convex clipping uses eight local slots (a triangle intersection has at most six vertices), exact integer orientation and exact determinant-magnitude fallback when floating products cancel. Constructed intersection coordinates and areas remain f32. A streaming binary reduction keeps area summation depth logarithmic. Overlaps at or below <code>64*f32_epsilon*max(windowArea,sumAbsoluteTriangleAreas)</code>, uncertain predicates, unrepresentable metrics or a clipping-capacity failure return status 4 instead of a potentially enormous reciprocal weight.</p>
<p><code>maximumOverlapEdgePairs</code> defaults to 65536 and can be set from 1 through 1048576. It bounds nondegenerate triangle intersections per relevant pair; exhausted work returns status 3. Pairs beyond the largest radius plus the pcf half-width need no overlap calculation. Per-radius failures produce NaN for both K and pair correlation, so incomplete geometric work is never presented as an estimate. <code>maximumPairCount</code> optionally bounds the resident unordered-pair allocation; insufficient capacity throws during graph construction.</p>
<p>With <code>n</code> events, <code>R</code> radii and <code>E</code> polygon edges, worst-case work is <code>O(n²E²+n²R)</code>. Pair geometry is evaluated once and reused by parallel event/radius reductions. Resident scratch is approximately <code>8*n*(n-1)/2 + 12*n*R + 4*n</code> bytes, plus the prepared window. The largest pair buffer at 4096 events is 67,092,480 bytes; no out-of-core or subquadratic scaling is claimed. Re-encoding recomputes pairs from current GPU inputs. Native WebGPU verification includes 4096 events on a 64-by-64 lattice, four local radii and a 0.2-unit pcf half-width: 36.4 ms first execution and 7.6/9.6 ms warm encode/submit/queue-completion measurements on the verification host, with a 67,092,480-byte pair table. These are host wall-clock smoke measurements, not isolated GPU timestamps or worst-case dense-radius throughput. Updating every resident intensity from 1 to 2 recomputes K and pcf to one quarter of their previous values. A separate 104-edge, 25-hole fixture agrees with pinned Shapely 2.1.2 polygon intersections. Existing <code>GPURipley</code> continues to supply homogeneous polygon border/isotropic corrections.</p>
<h3 id="inhomogeneous-isotropic-k">Inhomogeneous isotropic K</h3>
<p>Set <code>edgeCorrection: 'isotropic'</code> to weight each ordered pair of distinct included events at
separation <code>d &#x3C;= r</code> by <code>1 / (area(W) * lambda_i * lambda_j * fraction(i, d))</code>. Here
<code>fraction(i, d)</code> is the share of the circumference centred on event <code>i</code> inside the study window.
The reverse direction can have a different fraction. Distinct coincident events use fraction one.
The estimator uses the supplied or estimated intensities directly. Event and window spatial
contexts must be compatible. Oriented edges represent concavities, holes and disconnected
components. Boundary membership follows the prepared window's infinitesimal
<code>(x - epsilon², y - epsilon)</code> rule.</p>
<p>The unordered-pair table stores each pair's first eligible radius and its combined weight. A
bounded search uses exact squared distances from the original coordinates at ambiguous radius
cutoffs. The arc integral uses rounded separations. At 4096 events the pair table uses 67,092,480
bytes. At 256 radii the partials use 12,582,912 additional bytes, plus event and window buffers.
The same <code>maximumPairCount</code> and storage binding limits apply. For <code>n</code> events, <code>E</code> edges and <code>R</code>
radii, worst-case work is <code>O(n² (E + R + log(R + 1)))</code>.</p>
<p>Float32 integration can lose precision at very small covered angles. An unresolved arc, a
nonpositive fraction, or a pair weight outside the positive float32 range gives status 4 and NaN
for K and pair correlation at affected radii. This includes subnormal weights flushed to zero.
Empty support, invalid included-event intensity, invalid radii and nonfinite totals give status 2.
A single valid event gives zero K at every valid radius.</p>
<p>Annular pair correlation divides the consecutive K increment by
<code>π * (r - previousRadius) * (r + previousRadius)</code>. Status 5 preserves valid K and reports NaN for
pair correlation when the quotient is unrepresentable or a nonzero increment produces a quotient
that flushes to zero. The next annulus can use that K value. Kernel smoothing and
<code>maximumOverlapEdgePairs</code> apply to translation correction.</p>
<p>The finite-window isotropic sum is evaluated at every supplied positive radius, including radii
at and above half the window diameter. The polygon route in <code>spatstat.explore::Kinhom</code> withholds
its isotropic result at that threshold. <a href="https://github.com/spatstat/spatstat.explore/blob/main/R/Kinhom.R#L335-L346">spatstat.explore implementation</a></p>
<h2 id="simulation-curves-and-global-tests">Simulation curves and global tests</h2>
<p>The graph-value forms are <code>GPUPointPatternEnvelopeOperation</code> and
<code>CPUPointPatternEnvelopeOperation</code>; <code>computePointPatternEnvelopeOnCPU</code> is the pure CPU twin.
All use the same statistic and exchangeability options. Direct GPU limits are 4096 ordinates
(<code>MAXIMUM_CURVE_ROW_COUNT</code>), 4096 simulations (<code>MAXIMUM_SIMULATION_COUNT</code>), and, for extreme rank,
16,777,216 ordinate/curve comparisons (<code>MAXIMUM_RANK_COMPARISON_COUNT</code>). CPU forms retain the
uint32 packed-vector limit instead of these GPU work caps. For <code>maximum-deviation</code> and
<code>integrated-squared-deviation</code>, the CPU uses exact dyadic arithmetic on the stored float32 inputs
to decide exceedances and reports the statistic as float32.
Observed, reference, bounds and simulations use the curve's units; weights supply the quadrature
measure, so the integrated statistic has squared curve units times weight units. Maximum
deviation retains curve units; ranks, p-values and all counts are dimensionless.</p>
<p><code>GPUPointPatternEnvelope</code> consumes an observed curve and a replicate-major simulation table. Maximum deviation (the default) additionally requires a fixed <code>reference</code>; integrated squared deviation additionally requires positive <code>integrationWeights</code>. Extreme rank needs neither optional vector; complete legacy input bags remain accepted. Weights are ignored in maximum-deviation mode, including zero weights. <code>simulationCount</code> may be omitted: the simulation length must then be an exact multiple of the nonempty observed length, with at least two simulations. An explicit count must match that quotient. Simulation generation is an upstream graph stage. Existing <code>GPURipleyEnvelope</code> already generates conditional CSR patterns and provides pointwise/global maximum-deviation inference; this contributor generalizes inference to other resident curves and adds integrated squared deviation.</p>
<p>The required <code>nullModel</code> and <code>fittedParameters</code> properties preserve the simulation contract. Parameter treatment is <code>'none'</code>, <code>'fixed-external'</code>, or <code>'refit-each-replicate'</code>. For the last case, the upstream simulation graph must actually repeat its fitting procedure. Merely setting metadata cannot establish exchangeability or calibrate a fitted model. The reference curve must be fixed independently of the tested observed realization.</p>
<p><code>lower</code> and <code>upper</code> are the requested pointwise order statistics. The separate global statistic is either the maximum absolute deviation or <code>sum(weight * (curve-reference)²)</code>, the DCLF form. Its conservative p-value is <code>(1 + number of simulated statistics >= observed)/(simulationCount + 1)</code>, including ties. The reported resolution is <code>1/(simulationCount + 1)</code>. Both CPU and GPU integrated comparisons use exact dyadic integer products and sums of the supplied float32 inputs: observed <code>[1, 2^-13]</code> or <code>[1, 2^-27]</code> versus nineteen <code>[1, 0]</code> simulations, zero reference and unit weights has zero exceedances and <code>p=1/20</code>, even though the displayed observed statistic rounds to <code>1</code>. The latter exact statistic is <code>1 + 2^-54</code>, whose residual would also be lost in a single binary64 total. The same comparison retains squared-product residuals (observed <code>[1+2^-13,1-2^-13]</code> versus <code>[1,1]</code>) and normal addends below <code>2^-103</code> (observed <code>[2^-40,2^-53]</code> versus <code>[2^-40,0]</code>); both have zero exceedances with nineteen identical simulations. Displayed statistics remain float32. The GPU exact comparator repeats the observed statistic per curve and uses 28 integer words per invocation; it preserves the stated 4096-ordinate/4096-simulation GPU bounds, without claiming a performance improvement. Pointwise envelopes are not simultaneous bands. Any nonfinite curve, a nonfinite reference in a deviation test, or nonpositive/nonfinite weights in the integrated test invalidates the complete test; failed simulations are not selectively dropped.</p>
<p>With <code>statistic: 'extreme-rank'</code>, ranks include the observed curve and all simulations. Each ordinate uses two-sided midranks, and each curve's statistic is its smallest ordinate rank. Smaller ranks are more extreme. <code>statistics</code> reports <code>[observedExtremeRank, conservativePValue, resolution, simulationCount]</code>; optional <code>pValueInterval</code> reports <code>[fraction strictly more extreme, fraction at least as extreme]</code>, retaining tie uncertainty. <code>significanceLevel</code> (default 0.05) chooses the largest attainable midrank whose strictly rejected fraction is at most the supplied level, including half-integer cutoffs and equality at an attainable fraction. For observed <code>0</code> and simulations <code>1…47</code> plus another <code>47</code>, level <code>1/49</code> gives bounds <code>[1,47]</code>; the immediately smaller level retains <code>0</code>. <code>lower</code>/<code>upper</code> span only curves whose extreme midrank meets that critical rank: entire rejected tie groups, including a rejected observation, are excluded from the bounds. This mode does not read the reference or quadrature weights; they may be omitted. Its explicit work bound is <code>(simulationCount+1)^2 * ordinateCount &#x3C;= 16777216</code>; no curve or ordinate is truncated. Nonfinite curves invalidate inference. SciPy midrank fixtures include ties, half-integer cutoffs and identical curves; the fixture records separate rank-regeneration versions.</p>
<p>The CPU integrated statistic is rounded directly from its exact dyadic sum to float32,
with ties to even. It does not first round through binary64: for example,
<code>1 + 2^-24 + 2^-62</code> rounds above <code>1</code>, while the exact midpoint <code>1 + 2^-24</code> rounds to <code>1</code>.
The pure CPU entry also captures inherited and non-enumerable inference options before
resolving defaults, matching the named operation forms.</p>
<p>Use <code>decodeGPUPointPatternEnvelopeStatistics(readback)</code> and
<code>decodeGPUPointPatternEnvelopeStatus(readback)</code> for named fields from typed arrays or buffer
readback bytes. The status decoder reports <code>complete</code> and <code>invalidInput</code>.</p>
<p>Extreme-rank inference assigns one invocation per curve to compare its rank with the others.
Published <code>GPUReduction</code> stages sum the tail/invalid flags and select the largest admissible
midrank; the final statistics/status publication does constant work. The existing quadratic
comparison limit still applies. This path adds reduction nodes and scratch to the command graph.</p>
<h3 id="extreme-rank-length-refinement">Extreme-rank-length refinement</h3>
<p>Set <code>statistic: 'extreme-rank'</code> and <code>rankTieBreaker: 'extreme-rank-length'</code> on the contributor,
either operation form or the pure CPU function. Each ordinate contributes one two-sided midrank
per curve. Sort each curve's ranks in ascending order and compare the complete vectors
lexicographically. At the first difference, the smaller rank makes the curve more extreme.
Identical vectors remain tied. Omit <code>rankTieBreaker</code> to use the default minimum-midrank test.
<a href="https://arxiv.org/html/1307.0239#S6.SS1">Myllymäki et al., section 6.1</a></p>
<p>The optional <code>pValueInterval</code> holds the strictly more extreme and at-least-as-extreme fractions
under this ordering, with the observed curve included in the denominator. <code>statistics[1]</code> holds
the inclusive fraction and <code>statistics[0]</code> displays the observed curve's minimum midrank. The
simultaneous envelope spans curves whose inclusive fraction exceeds <code>significanceLevel</code>, retaining
an entire tie group whenever rejecting it would exceed the rejection budget. The extreme-rank
level must lie in <code>(0, 1)</code> and defaults to <code>0.05</code>. Both operation forms validate it at construction.
Nonfinite ordinates invalidate the whole test. The GPU comparison cap and the CPU packed length
bound above apply to the refinement as well. <a href="https://www.jstatsoft.org/article/view/v111i03">GET, appendix A.2</a></p>
<h2 id="network-intensity">Network intensity</h2>
<p><code>GPUNetworkKernelDensity</code> consumes a query-major table of shortest-path distances from each query to every event. Use resident network cost-matrix products with <strong>arc-length</strong> costs. Time, toll and resistance costs are not length. <code>+Infinity</code> is disconnected support; NaN, negative infinity and negative distances are invalid.</p>
<p>Each query has a nonnegative <code>quadratureLengths</code> value representing the arc length of that part of the network. Include all branches in this quadrature. Zero-weight queries can evaluate intensity at additional event locations. For each event, the contributor integrates its triangular kernel over these lengths and divides that event's kernel contribution by the integral. Thus the length-weighted density integral equals event count to f32 error when no self exclusions are requested. Terminals, junctions and disconnected components are accounted for through the actual represented edge length. This is a normalized radial shortest-path kernel, not an equal-split diffusion/heat kernel. Accuracy depends on supplied quadrature resolution; no analytic continuous-network integration is claimed.</p>
<p><code>excludedEventIds</code> enables leave-one-out evaluation: each query carries the event ID to exclude, or <code>0xffffffff</code> for none. Such exclusions change the integral and remove the event-count conservation guarantee. A source event with no positive quadrature support invalidates results explicitly. Use <code>output.validity</code> to select usable intensity rows and optional <code>output.status.invalidCount</code> to count rows whose validity is zero. Request <code>output.status.complete</code> to retain incumbent estimates with a routing-completeness certificate. Omit <code>output.status</code> when neither diagnostic is needed. Use <code>GPUNetworkInhomogeneousK</code> for the separate intensity-reweighted second-order statistic described below; density itself is not a K statistic.</p>
<h2 id="inhomogeneous-network-k">Inhomogeneous network K</h2>
<p><code>GPUNetworkInhomogeneousK</code> estimates <code>sum_{i != j, dij &#x3C;= r} e(i,j)/(lambda_i*lambda_j)/D</code>. Its default <code>correction: 'ang'</code> uses reciprocal metric-sphere cardinality: count distinct network locations at distance <code>dij</code> from the source event. Locations within <code>1e-5 * dij</code> of each other along the network count as one, so a crossing that close to an edge end is that node; the distance table holds rounded float32 sums, and an exact comparison would count the edge into the destination a second time. <code>'none'</code> assigns unit pair correction. Default <code>D</code> is total undirected network length. <code>'inverse-intensity'</code> uses <code>sum(1/lambda_i)</code>, and <code>'inverse-intensity-squared'</code> uses <code>sum(1/lambda_i)^2/networkLength</code>, matching the two normalization powers in <a href="https://spatstat.r-universe.dev/spatstat.linnet/doc/manual.html#linearKinhom">spatstat's linearKinhom contract</a>. These are distinct from the existing homogeneous spaghetti <code>GlobalAutoK</code> denominator convention.</p>
<p>The supplied <code>nodeDistances</code> table contains complete event-to-node shortest-path distances in <strong>arc-length units</strong>; resident <code>GPUNetworkCostMatrix</code> results can supply this table. <code>+Infinity</code> denotes disconnected nodes. A maximum-radius-truncated routing table is not a complete distance table and must not be used. Routing must be completed before this consumer runs. <code>intensity</code> is a positive finite value per event, supplied externally or produced by an upstream intensity stage with an explicit self-contribution policy. No intensity fitting occurs inside the K contributor.</p>
<p>Each submission checks the entire distance table for NaN and negative values, including negative infinity. Each event must also have zero distance to its own node. Malformed entries set status bit 4 even for nodes without events and for a single-event input.</p>
<p>Events are represented by <code>eventNodeIds</code>. Interior events must first split their containing edge and become graph nodes; the graph must be noded at intersections, with one positive-length undirected edge per geometric segment. Contract zero-length edges upstream. The implementation sums the provided lengths exactly once for network-length normalization. It counts each vertex at the requested distance once, then finds interior metric-sphere crossings on each edge. This treats branches, cycles and disconnected components directly rather than substituting Euclidean distance or a smoothed shell derivative. Topology/metric tables must refer to the same graph; graph consistency is caller-owned. Values use f32 arithmetic, so poorly conditioned distance ties near wavefront intersections require rescaling or a higher-precision preparation.</p>
<p>Distinct coincident events contribute at radius zero; a row never pairs with itself. Disconnected pairs contribute zero. Radii use inclusive <code>&#x3C;=</code> thresholds. <code>numerator</code> preserves the weighted ordered-pair sum, and <code>normalization</code> returns <code>[networkLength, inverseIntensitySum, effectiveDenominator]</code>. Bit 8 marks an undefined geometric shell. The other per-radius status bits are 1 for invalid event ID or intensity, 2 for edge topology or length, 4 for the distance table, 16 for an invalid radius, and 32 for nonfinite arithmetic. Flagged K and numerator outputs are NaN. The normalization fields remain diagnostic values. A resident intensity update recomputes all results on the next encoding.</p>
<p>An explicit <code>maximumPairCount</code> budget bounds the quadratic scratch allocation and construction rejects shapes that exceed it. The contributor allows at most 1024 events and 256 radii. For each ordered pair, Ang visits every node and edge and scans earlier edges to deduplicate merge candidates. Worst-case Ang preparation costs O(events² * (nodes + edges²)). The radius reduction costs O(events² * radii).</p>
<p>The uncorrected reciprocal intensity product <code>1 / (lambda_i * lambda_j)</code> must fit finite float32 before Ang divides it by the shell count. Overflow at that step sets bit 32 even if the corrected weight would fit.</p>
<p>Independent fixtures use NetworkX 3.5 shortest paths and enumerate quarter-length network locations whose metric spheres are exact for the selected integral graphs. They cover a three-way junction plus disconnected component, a cycle with a branch, coincident events, both correction modes and all three normalization conventions.</p>
<h2 id="optics-ordering">OPTICS ordering</h2>
<p>The graph-value forms are <code>GPUOPTICSOperation</code> and <code>CPUOPTICSOperation</code>;
<code>computeOPTICSOnCPU</code> is the pure CPU twin. The operation forms use the same named metric,
ordering and extraction contracts below.</p>
<p>For planar searches with <code>maximumDistance</code> above 2^63 in position units, the core-neighbor and
grid frontier searches scale coordinates and the radius by a power of two so the radius can be
squared in float32. Core and reachability distances are reported in the input position units.</p>
<p><code>GPUOPTICS</code> defaults to planar Euclidean distances in the input coordinate units. Set
<code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'meters'}</code>
for longitude/latitude degrees and spherical distances in meters; declared <code>kilometers</code> and an
explicit <code>sphereRadius</code> are also supported. The default sphere is the IUGG mean Earth radius.
Both core-distance selection and frontier updates use this same metric. The all-pairs search
handles neighbors across the antimeridian without an index seam. Geographic coordinates outside
<code>[-180, 180] × [-90, 90]</code> and nonfinite coordinates are excluded. Absolute Float32 longitude/latitude
retains roughly meter-scale quantization at Earth scale; this is spherical, not ellipsoidal,
distance. Existing planar inputs and defaults are unchanged.</p>
<p><code>GPUOPTICS</code> uses self-inclusive <code>minimumSamples</code> as in scikit-learn. It computes exact core distances inside <code>maximumDistance</code>, then performs bounded resident frontier expansion. The minimum reachability wins, with input row as deterministic tie-breaker. Distances, reachability and predecessors are indexed by input row; <code>ordering</code> is visit-rank to input row. Roots/unreachable rows have infinite reachability and predecessor <code>0xffffffff</code>. Invalid coordinates are excluded and counted.</p>
<p><code>extractionDistance</code> chooses DBSCAN extraction from the completed order and must not exceed <code>maximumDistance</code>. Noise is <code>0xffffffff</code>. If <code>maximumIterations</code> is exhausted, unvisited ordering slots remain sentinel and <strong>all extracted labels remain noise</strong>; the completion flag distinguishes this from a completed all-noise result. Set <code>extractionMethod: 'xi'</code> for steep-region hierarchy extraction, with <code>xi</code> (default 0.05), <code>minimumClusterSize</code> (default minimumSamples), and <code>predecessorCorrection</code> (default true). <code>extractionDistance</code> is then unused. Optional <code>clusterIntervals</code> has exactly <code>n</code> uint32-pair rows containing inclusive ordering-rank intervals; <code>clusterSummary</code> contains <code>[intervalCount, overflow]</code>. Nested intervals appear after contained intervals, and labels select disjoint innermost clusters. Unused intervals are sentinel pairs. Overflow invalidates labels instead of returning a truncated hierarchy. This WGSL extraction adapts scikit-learn 1.7.2 under its retained BSD 3-Clause notice; direct pinned fixtures validate the hierarchy with both predecessor settings and two xi values.</p>
<p>With <code>orderingMethod: 'sequential'</code> (default), frontier visits use a 256-lane cooperative minimum reduction and distributed neighbor update. <code>frontierBatchSize</code> (default 256, maximum 256) bounds work per dispatch; the graph declares every batch needed by <code>maximumIterations</code>. Thus the default completes all 4096 supported events without readback or a CPU numerical fallback. Core distances come from a <code>GPUNeighborSearch</code> k-nearest self join capped at <code>maximumDistance</code> (and the time window, with <code>times</code>), which lists the <code>minimumSamples - 1</code> nearest other rows; the row itself is the first sample. Frontier work remains O(n²), so the index does not change the total cost at this size: 4096 clustered rows took 27.4 ms against 27.9 ms before. Initialization uses a cooperative reduction, DBSCAN extraction uses a parallel prefix scan, and xi predecessor correction uses an inverse-order map for constant-time interval membership. Graph scratch is O(n · minimumSamples); no dense pair matrix is constructed. It is a small-frame correctness path, with no unmeasured performance claim over indexed CPU OPTICS.</p>
<p><code>neighborIndex</code> (compile-time) chooses the reachability step. <code>'brute-force'</code> is the frontier above, at most <code>GPU_OPTICS_BRUTE_FORCE_MAXIMUM_ROWS</code> (4096) rows. <code>'grid'</code> runs a <code>GPUNeighborSearch</code> radius self join once (radius and time window widened by 1e-4, so the candidate list is a superset), relaxes only those candidates with the same distance and time tests, and selects each next row from a seed list of the unvisited rows with finite reachability, or as the lowest unvisited row when that list is empty, so the ordering, reachability, predecessors and labels equal the exhaustive step's (checked on planar, space-time, great-circle, partial and xi scenes). On the default sequential path, work per visit is the seed-list length plus the visited row's neighbor count, not the row count; visits stay sequential in one workgroup, so it remains a reference-tier operator, at most <code>GPU_OPTICS_GRID_MAXIMUM_ROWS</code> (1,048,576) rows. <code>'auto'</code> (default) uses the exhaustive step up to 4096 rows and the grid above it. <code>neighborCapacity</code> (default <code>rows * min(rows - 1, 64)</code>) holds the radius list; when it is too small, the optional <code>output.ports.status.candidateOverflow</code> is 1, the ordering is not computed, and the optional <code>iterationCount</code> and <code>converged</code> ports both report 0. Xi extraction keeps its own reference-tier limit of 65,536 rows (<code>GPU_OPTICS_XI_MAXIMUM_ROWS</code>). Initialization and overflow cleanup run per row; a sequential extraction state persists between dispatches of at most 64 ordering ranks. Each gated extraction dispatch is followed by a separate scalar gate update, keeping writable storage separate from its indirect argument usage. Steep-area extension, predecessor correction and interval labeling still perform bounded serial scans, so xi remains reference-tier and pathological hierarchies can be expensive. Independent fixtures test ordering, distances, predecessors, labels and exhaustion.</p>
<p><code>orderingMethod: 'parallel'</code> requires the grid path (select <code>neighborIndex: 'grid'</code> explicitly below 4097 rows). Each visit reduces the nonnegative float32 reachability bit patterns with published <code>GPUReduction</code>, marks matching rows, reduces their input indices, commits that row, and relaxes its radius candidates across workgroups. The unsigned key is lossless, with infinity below the invalid/visited sentinel; exact ties, including disconnected roots, choose the lowest input index. Only strict reachability improvement replaces a predecessor. The two reductions preserve the sequential frontier's exact float32 ordering and predecessors. Visits still depend on previous visits and use dispatch boundaries, with GPU gates disabling finished frontier work. The scalar commit dispatch owns and updates the gate, so it runs without an indirect condition and returns immediately when the gate is disabled. This distributes frontier work; it does not make independent visits possible.</p>
<p>The parallel path is opt-in because it declares up to nine command nodes per visit (up to 592,128 for a full 65,536-row xi graph, including the fixed allowance). Its named command budget covers that bounded graph; construction validates it and specs check actual counts at the reduction boundaries. Reduction scratch is reused across visits. <code>frontierBatchSize</code> affects only the sequential path. No performance advantage is claimed without adapter measurements; graph compilation and encoding may dominate. For small CPU-resident collections prefer <code>CPUOPTICSOperation</code> / <code>computeOPTICSOnCPU</code>, which compute in float64. The CPU route ignores GPU dispatch and neighbor-storage capacities but honors an explicit <code>maximumIterations</code> visit budget, defaulting to the input row count.</p>
<p>Optional one-row uint32 ports under <code>output.ports.status</code> expose <code>iterationCount</code> (visited rows), <code>converged</code> (1 when all valid rows were visited), <code>invalidCount</code> (excluded rows with invalid positions or times), and <code>iterationLimitReached</code> (1 when the visit budget ran out). Candidate overflow leaves the ordering uncomputed, sets <code>candidateOverflow</code>, and leaves <code>iterationLimitReached</code> zero. An exhausted visit budget preserves the partial ordering and reachability. Extraction labels stay noise and xi intervals stay empty. The CPU twin returns the same named status arrays directly and suppresses both DBSCAN labels and xi extraction while incomplete. CPU candidate overflow is zero because its neighbor search is exhaustive. CPU and GPU operations retain their construction settings through deferred execution and lowering.</p>
<p>Lens receipts mark branch-inapplicable settings as disabled and non-sweepable: DBSCAN does not use <code>xi</code> or <code>minimumClusterSize</code>, Xi does not use <code>extractionDistance</code>, and a supplied-intensity example does not use bandwidth estimation. Deviation envelopes do not use <code>significanceLevel</code>; extreme-rank envelopes use it instead of the pointwise <code>rank</code> setting.</p>
<p>The independent 4,104-row fixture records its NumPy/scikit-learn versions and is reproducible with <code>modules/analysis/test/gpu-spatial-analysis/spatial-clustering/optics-parallel-fixtures.py</code>. Integer coordinates make ties exact in float32 and float64: scikit-learn chooses the lowest unprocessed input index at equal reachability and keeps the predecessor on equal candidate distances. Both predecessor-correction modes, duplicate points, disconnected components, padded workgroups and xi batch boundaries are covered. Non-integer distances near rounding ties can differ from scikit-learn's float64 values; equality to the sequential GPU path is the exact ordering contract.</p>
<h2 id="spatial-probability-sampling">Spatial probability sampling</h2>
<p>The graph-value forms are <code>GPUSpatialBalancedSampleOperation</code> and
<code>CPUSpatialBalancedSampleOperation</code>; <code>computeSpatialBalancedSampleOnCPU</code> is the pure CPU twin.
They share allocation, bounds and random-stream options with the direct contributor.</p>
<p><code>GPUSpatialBalancedSample</code> accepts a complete finite frame with unique <code>frameIds</code>, positions, explicit enclosing bounds and optional strata. Every stratum has a positive requested sample size. Invalid/out-of-bounds positions and unknown strata invalidate results; the implementation never repairs the frame by silently omitting rows.</p>
<p>Sixteen quadtree levels receive independently randomized child rotations. Morton collisions break ties by input row. For equal probabilities, a uniform integer circular shift selects <code>n</code> distinct approximately equally spaced ranks from <code>N</code> rows, so <strong>every row has exactly <code>n/N</code> inclusion probability for any spatial order</strong>. Returned design weights are <code>N/n</code>.</p>
<p>For unequal inclusion probabilities, supply positive integer <code>inclusionTickets</code>. Within each stratum, total tickets must be at most <code>2^24</code>, divisible by sample size, and each row's tickets must not exceed <code>step = totalTickets/sampleCount</code>. A uniform integer start in <code>[0, step)</code> selects <code>start + j*step</code> along cumulative ticket mass in spatial order. Every row then has exact inclusion probability <code>tickets/step</code>; <code>tickets == step</code> is a certainty unit. The at-most-step constraint prevents selecting the same row twice. Outputs retain original frame IDs and reciprocal design weights. Returned f32 representations of those exact rational design quantities have ordinary rounding error.</p>
<p><code>GPUSpatialBalancedSample</code> uses a stable GPU sort by (stratum, quadtree code), with ties broken by row index. When both <code>strata</code> and <code>inclusionTickets</code> are omitted, selection reads the chosen ranks directly from the sorted permutation. The other routes build a segmented prefix sum of tickets. Philox4x32-10 uses the registered <code>spatialBalancedSampling</code> purpose, seed and replicate; <code>provenance</code> records replay identity. Optional resident <code>parameters</code> words <code>[seed, replicate]</code> override constructor defaults and can change between encodings without recompilation; provenance records whether this resident source is active. Supply either resident <code>parameters</code> or a scalar <code>seed</code> (with optional <code>replicate</code>); when both are supplied, resident words are effective. <code>provenance.seed</code> remains the constructor hint (zero if omitted), inactive when <code>parameterSource</code> is <code>resident-view</code>; <code>effectiveSeedSource</code> explicitly names <code>resident-parameters</code>. Record each encoding's uploaded words with <code>getReplayParameters(uploadedWords)</code>; the returned copy remains valid after the upload array changes. This method refuses to invent resident words from an inactive scalar hint. Counter word three stays zero to preserve separation from counter-purpose streams. Bounded rejection sampling avoids modulo bias and fails explicitly after 128 rejected draws. Node tests enumerate all starts for equal and unequal designs, check uniqueness and exact inclusion frequencies, and compare spatial-rank coverage against simple random sampling. GPU tests exercise strata, repeatability, certainty units and invalid frames, then run 256 resident-parameter survey replicates to check empirical inclusion, Horvitz–Thompson total recovery, and geographic quadrant imbalance against the exact simple-random-sampling expectation. They also re-encode with changed frame-ID contents.</p>
<p>Use <code>decodeGPUSpatialBalancedSampleStatus(readback, allocationRow)</code> to read selected <code>count</code>,
<code>complete</code>, <code>invalidInput</code> and random-draw <code>iterationLimitReached</code> for one allocation row.</p>
<p>The finite-frame design uses hierarchical systematic selection. Its reserve order adapts the
base-four traversal used by spsurvey GRTS. The separate <code>GPUContinuousSpatialSample</code> below
supplies continuous line and area frames, legacy exclusions, minimum spacing and independent
replacement waves. <a href="https://usepa.github.io/spsurvey/articles/technical.html#reverse-hierarchical-ordering">spsurvey reverse hierarchical ordering</a></p>
<h3 id="ordered-reserves-and-response-dependent-sampling">Ordered reserves and response-dependent sampling</h3>
<p>Pass <code>replacement.oversampleCounts</code> in allocation order. When their sum is positive, bind
<code>output.oversampleFrameIds</code> with exactly that many rows. Each stratum draws a pool of
<code>sampleCount + oversampleCount</code> sites. Apply the ticket divisibility and maximum ticket mass
rules to the combined count. Construction limits the GPU frame to 4,096 rows and 256 strata.
Each stratum's pool must fit its frame. Draw and role selection each have a 128-attempt GPU limit.</p>
<p>Within a stratum with reserves, rotate the pool's ascending hierarchy order by an independent
uniform phase. Reverse the base-four digits of the padded ranks and keep each scaled rank's
first visit. The first <code>sampleCount</code> sites are the planned base sites. The following sites form
the ordered reserve segment. To apply field availability, bind <code>replacement.mask</code> with one
<code>uint32</code> per frame row. A nonzero word makes the site available. Keep available base sites in
order, then fill the remaining slots with available reserves in their published order. The
reserve output keeps its original contents, including unavailable or used reserves.</p>
<p>Each selected segment has <code>sampleCount</code> slots. Optional <code>output.sourceRows</code> maps selected
sites back to the input frame. The two-word status records the selected count followed by code
0 for full, 1 for invalid input, 2 for random-draw exhaustion or 3 for response shortfall.
<code>decodeGPUSpatialBalancedSampleStatus</code> reports a shortfall with <code>complete: false</code>. Valid sites
form a prefix. Missing IDs and source rows are <code>0xffffffff</code>. Missing probabilities and weights
are NaN. Invalid draws clear reserve IDs. Response shortfalls preserve the ordered reserve list.</p>
<p>Without a missing planned base site, <code>output.inclusionProbabilities</code> gives the nominal base
probability, <code>sampleCount / stratumFrameCount</code> for equal selection or
<code>siteTickets * sampleCount / stratumTicketTotal</code> with tickets. <code>output.designWeights</code> gives
its reciprocal. The separate optional <code>output.poolInclusionProbabilities</code> and
<code>output.poolDesignWeights</code> describe the combined draw for live output rows. If any planned
base site is unavailable, the sampler publishes NaN for the base probabilities and weights of the
entire realized stratum. Supply independently justified realized-sample inclusion probabilities
when estimating variance after response-dependent selection.</p>
<p>The named graph operations accept reserve counts and an optional named mask. For the standalone
CPU function, pass <code>replacement.oversampleCounts</code> in options and <code>mask</code> in the input arrays.</p>
<h2 id="gpuspatialsamplelocalvariance"><code>GPUSpatialSampleLocalVariance</code></h2>
<p>Estimate the design variance of a Horvitz–Thompson total from the observed sites in one finite
planar stratum. Supply packed <code>positions</code>, matching finite response <code>values</code> and the realized
sample's <code>inclusionProbabilities</code>. Probabilities must be positive normal float32 values at most
one. For an ordinary probability sample, use its design probabilities. After response-dependent
replacement, supply analysis probabilities appropriate to the realized design. For independent
strata, estimate the variance separately for each stratum and sum the estimates.</p>
<p>Each neighborhood starts with its center and the three nearest sampled sites. The native
planar Euclidean metric uses the same units on both axes. Distance ties at the working precision
break by input row after the center. Union forward and reverse membership. Apply a linear
distance-rank taper divided by the neighbor's inclusion probability, normalize each row, and
make the least-squares correction that gives unit row and column sums on the same support.
Sum the weighted squared deviations of <code>response / inclusionProbability</code> from each local mean.
The result uses signed corrected weights and has no additional Bessel divisor. <a href="https://doi.org/10.1002/env.606">Stevens and Olsen (2003)</a></p>
<p>Bind one float32 word for <code>output.variance</code> and one uint32 word each for <code>output.validity</code>
and <code>output.status.invalidCount</code>. The GPU supports 1–32 sites. A census returns zero and a
noncensus needs at least four sites. Each unusable position, response or probability row counts
once, including weighted-response overflow. Invalid input, insufficient sites, a failed weight
solve, a nonfinite result or a materially negative estimate yields NaN variance and zero
validity. Negative roundoff within 64 float32 epsilons of the sum of absolute contrast terms
clamps to zero. Small positive estimates can underflow to zero on GPU.</p>
<p>Graph replay can change input contents while retaining the view layout. The named forms are
<code>GPUSpatialSampleLocalVarianceOperation</code> and <code>CPUSpatialSampleLocalVarianceOperation</code>.
<code>computeSpatialSampleLocalVarianceOnCPU</code> accepts host-resident arrays and uses float64
intermediates. The CPU forms support larger strata with cubic dense-solve cost.</p>
<p>{/* lens:GPUSpatialSampleLocalVariance */}</p>
<p>For variable-size finite designs, bind <code>parameters</code> as one resident <code>uint32</code> word containing the
size of the target stratum. In the named graph forms, pass the graph value name of that word.
Use a caller-owned <code>GPUParameterBuffer</code> to update it on replay without changing the exact observed
row count. If every observed probability is one, a full census returns zero and a certainty-only
subset yields unavailable variance. A population word smaller than the observed row count also
yields unavailable variance. Without the word, the default treats all-one probabilities as a census.
The standalone CPU function accepts <code>populationCount</code> as its fifth argument.</p>
<p>{/* parameters: GPUSpatialSampleLocalVariance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspatialsamplelocalvariance-parameters"><code>GPUSpatialSampleLocalVariance</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialSampleLocalVariance</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialSampleLocalVarianceParameterValues(populationCount, id?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>populationCount</code> (<code>number</code>)</li>
<li><code>id</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="bounded-performance-evidence">Bounded performance evidence</h2>
<p>The opt-in <code>point-process-benchmark.spec.ts</code> exercises 32, 256 and 4096-row frames for OPTICS and probability sampling. It reports upload, graph construction, compilation, first execution, median warm execution, changed-input upload/execution and optional readback separately. GPU execution measurements are wall-clock encoding plus submission and queue completion, not hardware timestamps. Declared scratch-byte bounds exclude caller inputs/outputs and allocator overhead.</p>
<p>All 32/256/4096-row OPTICS cases now complete their ordering. Every reported run asserts the visited count, completion flag, uniqueness of the entire ordering, and all core/reachability values against the independent full CPU calculation after the input update. Dyadic coordinate perturbations avoid artificial cross-precision tie changes in this benchmark. The separate exhausted-frontier test still checks explicit partial-work behavior. Probability sampling completes every configured sample.</p>
<p>The following measurements predate the maximum-heap core selection and scan-based extraction; they are retained as historical evidence, not timings of the current implementation. The complete-ordering measurement record reports milliseconds on one AppleMetal WebGPU device; each warm GPU value is the median of three executions.</p>
<table>
<thead>
<tr>
<th>Operation</th>
<th align="right">Frame rows</th>
<th>Completed work</th>
<th align="right">Warm GPU</th>
<th align="right">Changed-input GPU</th>
<th align="right">Full JS f64 OPTICS reference</th>
</tr>
</thead>
<tbody>
<tr>
<td>OPTICS</td>
<td align="right">32</td>
<td>32 visits</td>
<td align="right">0.8</td>
<td align="right">1.2</td>
<td align="right">0.2</td>
</tr>
<tr>
<td>Probability sampling</td>
<td align="right">32</td>
<td>8 selected</td>
<td align="right">0.6</td>
<td align="right">0.6</td>
<td align="right">—</td>
</tr>
<tr>
<td>OPTICS</td>
<td align="right">256</td>
<td>256 visits</td>
<td align="right">4.0</td>
<td align="right">4.1</td>
<td align="right">3.6</td>
</tr>
<tr>
<td>Probability sampling</td>
<td align="right">256</td>
<td>64 selected</td>
<td align="right">5.2</td>
<td align="right">2.6</td>
<td align="right">—</td>
</tr>
<tr>
<td>OPTICS</td>
<td align="right">4096</td>
<td>4096 visits</td>
<td align="right">24.6</td>
<td align="right">24.7</td>
<td align="right">347.0</td>
</tr>
<tr>
<td>Probability sampling</td>
<td align="right">4096</td>
<td>128 selected</td>
<td align="right">34.6</td>
<td align="right">34.5</td>
<td align="right">—</td>
</tr>
</tbody>
</table>
<p>Cooperative GPU OPTICS shows a benefit over this exhaustive JavaScript reference at 256/4096 rows, while the 32-row case remains slower. This is not a comparison against indexed scikit-learn. Sampling has no optimized CPU/spsurvey timing comparator. The fixture is a deterministic grid with dyadic perturbations with minimumSamples 2; these measurements do not establish throughput for other minimumSamples settings, clustered frames or adapters. The earlier partial-frontier record is historical and is not used as complete-ordering evidence.</p>
<h2 id="independent-reference-contracts">Independent reference contracts</h2>
<p><code>generate-spatstat-fixtures.R</code> runs pinned R 4.4.3, spatstat.explore 3.8.2 and spatstat.linnet 3.5.3. Rectangle and polygon-hole fixtures compare <code>Kinhom(correction='border', renormalise=FALSE)</code> directly, including erosion-boundary equality. Epanechnikov density uses <code>sigma=bandwidth/sqrt(6)</code>, self inclusion and a 1024-pixel edge integral; the GPU analytic window mass agrees within 0.3%, reflecting reference grid integration error. Annular pair correlation remains available as the explicitly defined finite difference. <code>generate-translation-pcf.R</code> additionally executes direct <code>Kinhom</code> and <code>pcfinhom</code> translation estimates on rectangle, hole, concave and disconnected windows for supplied/self-included/leave-one-out intensity. Direct polygon references use a 1024-pixel set-covariance grid and a fine K radius grid; exact <code>edge.Trans(exact=TRUE)</code> polygon clipping plus explicit kernel sums provide a separately labelled composed reference. Radius/distance divisors and none/reflection correction are checked. Supplied-intensity exact sums use 0.03% relative tolerance; estimated-input comparisons allow 1.2% because the upstream intensity edge integral is rasterized. Direct rasterized estimates allow 2%; the compact-support formula itself is evaluated without histogram smoothing on the GPU.</p>
<p>DCLF fixtures call <code>dclf.test</code> on supplied binomial-CSR K curves using a common pooled reference and <code>leaveout=0</code>; the GPU receives that reference explicitly. The integration weights reproduce spatstat's interval-length times mean convention. This validates numerical inference, without treating the supplied example as a general fitted-model calibration guarantee.</p>
<p>Branch, cycle and disconnected network fixtures directly compare <code>linearKinhom</code> for Ang/none and all three normalization choices. Spatstat's histogram bin endpoint convention can differ at a pair distance; reference thresholds avoid those equalities, while separate exact-metric fixtures enforce this API's inclusive <code>&#x3C;=</code> convention. KDE fixtures use spatstat shortest paths and independent R adaptive integration over each continuous edge, then check 64-subinterval midpoint quadrature and event-mass conservation. This radial normalization is a separately specified kernel contract; it does not claim parity with spatstat's equal-split diffusion estimator.</p>
<p>Exhaustive start enumeration verifies first-order inclusion for the finite-frame equal and
integer-ticket designs. GPU checks cover geographic balance and weighted total recovery. The
reserve fixtures exercise hierarchy ties, response shortfalls, replay and nominal base versus
pool probabilities. Independent projection fixtures check the local variance estimate for
realized finite strata. The continuous random-shift design below provides independent complete
replacement waves.</p>
<h2 id="executable-point-process-examples">Executable point-process examples</h2>
<p>These small synthetic runs capture the GPU graph and read back each result. The supplied curves illustrate envelope arithmetic; they do not establish a scientific null model.</p>
<h3 id="gpuinhomogeneouspointpattern"><code>GPUInhomogeneousPointPattern</code></h3>
<p>Estimates intensity-reweighted K and pair correlation inside a prepared planar study window. <a href="#intensity-and-polygon-corrections">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUInhomogeneousPointPattern */}</p>
<p><a href="/luma-contributors/fn/inhomogeneous-point-pattern">View Inhomogeneous point pattern (result)</a></p>
<p><a href="/luma-contributors/fn/inhomogeneous-point-pattern">View Inhomogeneous point pattern (graph)</a></p>
<h3 id="gpupointpatternenvelope"><code>GPUPointPatternEnvelope</code></h3>
<p>Tests supplied resident curves against an explicitly declared simulation null. <a href="#simulation-curves-and-global-tests">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUPointPatternEnvelope */}</p>
<p><a href="/luma-contributors/fn/point-pattern-envelope">View Point pattern envelope (result)</a></p>
<p><a href="/luma-contributors/fn/point-pattern-envelope">View Point pattern envelope (graph)</a></p>
<h3 id="gpuspatialbalancedsample"><code>GPUSpatialBalancedSample</code></h3>
<p>Selects a finite-frame stratified probability sample and reports design weights. <a href="#spatial-probability-sampling">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUSpatialBalancedSample */}</p>
<p><a href="/luma-contributors/fn/spatial-balanced-sample">View Spatially balanced sample (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-balanced-sample">View Spatially balanced sample (graph)</a></p>
<h3 id="gpuoptics"><code>GPUOPTICS</code></h3>
<p>Orders observations by reachability and extracts DBSCAN or xi clusters within declared work bounds. <a href="#optics-ordering">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUOPTICS */}</p>
<p><a href="/luma-contributors/fn/optics-clustering">View OPTICS ordering (result)</a></p>
<p><a href="/luma-contributors/fn/optics-clustering">View OPTICS ordering (graph)</a></p>
<h2 id="continuous-line-and-area-survey-frames">Continuous line and area survey frames</h2>
<p>The graph-value forms are <code>GPUContinuousSpatialSampleOperation</code> and
<code>CPUContinuousSpatialSampleOperation</code>; <code>computeContinuousSpatialSampleOnCPU</code> is the pure CPU twin.
Spacing and positions use the planar frame's coordinate units; design weights use length units
for lines and square units for areas. Seeds, replicates, capacities, provenance and status counts
are dimensionless. CPU forms enumerate all candidates and drop the GPU-only work caps.</p>
<p><code>GPUContinuousSpatialSample</code> generates positions inside a continuous frame using a randomly translated lattice. It samples positions along line segments or inside triangle unions; the input vertices are not a discrete list of candidate sites. This is an explicit systematic probability design, not spsurvey GRTS distributional parity or a fixed-size design.</p>
<p>For <code>frame.type: 'line'</code>, <code>positions</code> defines a connected polyline. Omit <code>frame.bounds</code> for line frames. The direct and graph forms reject it during input validation. One uniform phase in <code>[0, spacing)</code> selects all distances <code>phase + k × spacing</code> below its total arc length. Segment interpolation returns continuous xy positions. The minimum separation is <strong>arc length along this polyline</strong>, not Euclidean distance between folded portions of the path. Repeated zero-length segments contribute no frame length. A zero-length whole frame is invalid.</p>
<p>For <code>frame.type: 'area'</code>, every three <code>positions</code> rows define a nondegenerate triangle. Their union is the area frame; disconnected pieces and holes are represented by the supplied triangles. Overlapping triangles do not duplicate sites, and provenance chooses the first containing triangle. Two independent phase coordinates uniformly translate a square lattice with the requested <code>spacing</code>. Only points inside the triangle union and the enclosing caller-supplied <code>bounds</code> are retained. Sites within each wave are at least <code>spacing</code> apart in Euclidean distance, to float32 coordinate precision. Input coordinates are planar and retain their units; geographic longitude/latitude must be projected first.</p>
<h3 id="probabilities-weights-and-legacy-sites">Probabilities, weights and legacy sites</h3>
<p>A continuous point has zero pointwise inclusion probability. The useful design quantity is <strong>first-order sampling intensity</strong>: <code>1 / spacing</code> per unit arc length for lines and <code>1 / spacing²</code> per unit area. The class exposes this as <code>samplingIntensity</code>; <code>designWeights</code> stores its reciprocal at every random site. Under ideal uniform continuous phase,</p>
<p><code>E[sum(weight × f(site))] = integral over the eligible frame of f</code>.</p>
<p>This follows by integrating a translated lattice over one fundamental interval or square. No independence between sites within a wave is assumed. The implementation uses Philox4x32-10 with 24-bit uniform phases and float32 geometry, so the continuum identity is the design model, with finite-precision quantization in its numerical realization. Coordinates too coarse for the requested spacing (<code>max(abs(coordinate)) × 2^-20 > spacing</code>) invalidate the wave. The implementation does not claim exact real-arithmetic predicates.</p>
<p><code>frame.legacySites</code> contains cumulative arc-length distances for lines or xy coordinates for areas. Sites must lie in the frame and satisfy the same mutual spacing metric. They are copied first with provenance role <code>2</code> and weight zero: they are fixed auxiliary sites, not random continuous-frame contributions. Random sites closer than <code>spacing</code> to a legacy site are excluded. Thus the eligible frame is the original frame <strong>minus fixed legacy exclusion intervals/disks</strong>; the intensity and integral identity hold on that eligible frame. These weights cannot recover arbitrary integrals over the excluded neighborhoods, and the fixed legacy values must not be given random-site weights.</p>
<h3 id="replacement-waves-and-completion">Replacement waves and completion</h3>
<p><code>waves</code> returns one primary design followed by complete, independently randomized replacement designs of the same eligible frame. Every wave retains its own minimum spacing and known weights. The combined pool need not satisfy minimum spacing across waves. A complete replacement wave can replace a whole design; averaging <code>R</code> complete waves uses each returned weight divided by <code>R</code>. Arbitrary selective substitution, informative nonresponse and taking a response-dependent prefix do not preserve these weights. Such follow-up policies require their own design analysis.</p>
<p><code>provenance</code> has four uint32 components per output slot: source segment/triangle (or legacy row ID), stream replicate, lattice-candidate ordinal, and role (<code>0</code> primary random, <code>1</code> replacement random, <code>2</code> fixed legacy). Constructor <code>seed</code> and <code>replicate</code>, or resident <code>parameters: [seed, firstReplicate]</code>, replay the same phase. A scalar seed is required only without resident parameters. Both supplied sources remain accepted, with resident words effective; provenance identifies <code>parameterSource</code> and <code>effectiveSeedSource</code>. Save <code>getReplayParameters(uploadedWords)</code> with the record for replay. Each wave increments the replicate; overflow is invalid. Unwritten provenance is sentinel and unwritten positions/weights are zero.</p>
<p>The fixed-stride <code>status</code> row per wave is <code>[written, requiredSoFar, randomAcceptedSoFar, flags]</code>. Bit <code>1</code> means invalid geometry, legacy sites, parameters or numerical scale; bit <code>2</code> means output capacity exhaustion; bit <code>4</code> means candidate-work budget exhaustion, which only a line frame can report: an area frame's lattice of <code>(ceil(width / spacing) + 1) × (ceil(height / spacing) + 1)</code> cells is known from <code>bounds</code> and <code>spacing</code>, and construction throws, naming the required count, when <code>maximumCandidates</code> (default 65536) is smaller. When bit <code>4</code> is clear, the required count is exact even if storage overflowed. <strong>Do not use partial waves for weighted estimates.</strong> Re-encode with adequate capacity/work budget. <code>maximumCandidates</code> counts examined candidates, including those outside the frame or excluded by legacy sites.</p>
<p>Use <code>decodeGPUContinuousSpatialSampleStatus(readback, waveRow)</code> for named counts and flags,
and <code>decodeGPUContinuousSpatialSampleProvenance(readback, slotRow)</code> for source row, replicate,
candidate ordinal and role code. Decoders accept typed arrays, <code>Uint8Array</code> byte slices and
<code>ArrayBuffer</code>, and reject missing words or partial elements.</p>
<p>Bounds are 4096 input vertices (1365 area triangles), 256 legacy sites, 4096 waves, 65536 output slots per wave and 1048576 examined candidates per wave; combinations also obey device binding limits. Each wave runs serially in one invocation, so construction also bounds the work of one wave at 2^24 = 16,777,216 inner iterations: <code>(candidates + legacy sites) × (frame primitives + legacy sites × c + 1) + frame rows + capacity</code> must not exceed it, where candidates is the area lattice cell count or a line's <code>maximumCandidates</code>, primitives are triangles or segments, and <code>c</code> is 1 for area legacy sites and the segment count for line legacy sites (each is located along the polyline). For example, the default 65536 candidates admit a line of about 250 segments without legacy sites; a longer line needs a smaller <code>maximumCandidates</code>. The 2^24 budget is the one used by the other bounded serial reference kernels. There are no transient numerical buffers or hidden CPU sampling. The grid is a probability design, not a claim of accelerated geometry indexing.</p>
<p>Native GPU tests exercise 4096 independent triangle phases against analytic area, first moments and strip probabilities; 2048 legacy-excluded square phases against <code>1 - πr²</code>; overlapping triangles, continuous polyline support, replacement provenance/replay, changed inputs, capacity exhaustion and candidate-work exhaustion. These are distributional and numerical checks of the declared design, not identical draws or parity with spsurvey.</p>
<h3 id="gpucontinuousspatialsample"><code>GPUContinuousSpatialSample</code></h3>
<p>This executable example draws a primary and an independent replacement design in a unit-square triangle frame. All eight captured random sites have weight <code>0.25</code>, and both status rows report four complete sites.</p>
<p>{/* lens:GPUContinuousSpatialSample */}</p>
<p><a href="/luma-contributors/fn/continuous-spatial-sample">View Continuous spatial sample (result)</a></p>
<p><a href="/luma-contributors/fn/continuous-spatial-sample">View Continuous spatial sample (graph)</a></p>
<h2 id="gpucontinuoussurveyresponse"><code>GPUContinuousSurveyResponse</code></h2>
<p>Connect the four-word <code>provenance</code> and <code>status</code> outputs of <code>GPUContinuousSpatialSample</code> directly
to <code>provenance</code> and <code>waveStatus</code>. Supply a dense <code>strata</code> ID and a <code>uint32</code> response <code>mask</code> for
each wave slot. A nonzero mask marks a responding random site. Each stratum's quota is the
number of its primary random sites. The contributor keeps responding primary rows in their original
order, then fills shortfalls from earlier reserve waves and earlier slots first. It keeps primary
legacy rows in place regardless of the mask and excludes them from the random quotas.</p>
<p><code>sourceRows</code> indexes the original positions, design weights and provenance by linear wave slot.
Gather by that index to retain the original bits. Sites drawn from different waves may be closer
than the sampler's within-wave spacing.</p>
<h3 id="shape-parameters">Shape parameters</h3>
<table>
<thead>
<tr>
<th>Property</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>waves</code></td>
<td>Number of sampler waves including the primary.</td>
</tr>
<tr>
<td><code>capacity</code></td>
<td>Fixed input stride in slots per wave. The GPU allows at most 1024 slots across all waves.</td>
</tr>
<tr>
<td><code>stratumCount</code></td>
<td>Number of dense IDs. The GPU supports 1–64 strata.</td>
</tr>
<tr>
<td><code>output.sourceRows.length</code></td>
<td>Length of each output column, from 1 through <code>capacity</code>. The named graph forms take this length as <code>outputCapacity</code>.</td>
</tr>
</tbody>
</table>
<p>The named forms are <code>GPUContinuousSurveyResponseOperation</code> and <code>CPUContinuousSurveyResponseOperation</code>.
<code>computeContinuousSurveyResponseOnCPU</code> accepts typed input arrays and a shape. CPU selection uses
maps and sets, with uint32 limits on indices and counts.</p>
<h3 id="finite-inclusion-probabilities-and-completion">Finite inclusion probabilities and completion</h3>
<p>For a finite design, repeat each unit's stable <code>frameIds</code> value within its stratum and its actual
marginal inclusion probability at every occurrence. Reserve <code>0xffffffff</code> for a missing ID.
Primary random units must be distinct within each stratum. Reserve occurrences of units already
selected in that stratum are skipped. Supplying <code>inclusionProbabilities</code> requires <code>frameIds</code>.
Probabilities must be positive normal float32 values at most one. Use NaN for an unknown
probability. Account for the actual response policy and reserve budget, including exhaustion.
The sampler's first-order intensity and inverse-intensity weights describe the original waves.
Finite point probabilities require a separately specified finite design.</p>
<p>Outputs occupy a compact prefix. Unwritten rows and legacy strata use <code>0xffffffff</code> and
unwritten, legacy and unavailable probabilities use NaN. Each status destination is one <code>uint32</code>.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of stored rows.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Number of accepted sites and primary legacy rows before output truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Output capacity truncated the selection. This withholds finite probabilities.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Random quota slots still empty after the usable wave prefix.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>A flagged or malformed wave, invalid live role, stratum or finite ID, or duplicate random primary unit.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>All supplied waves are usable, all quotas are filled and output capacity is sufficient. Check probability availability separately.</td>
</tr>
</tbody>
</table>
<p>An unusable primary clears rows and counts. An unusable reserve stops the scan and retains
selection through the preceding usable waves. When this leaves any quota outstanding, the
probability column is withheld. If quotas were already filled, the selected rows and their
supplied probabilities remain available, and <code>inputIncomplete</code> is still set.</p>
<p>For <a href="#gpuspatialsamplelocalvariance">finite-stratum local variance</a>, gather the exact observed
random rows of one stratum using <code>sourceRows</code>, with matching positions, values and final
probabilities. A noncensus calculation requires at least four usable sites and supports up to
32 sites on the GPU. Define the finite target population so each unit has positive inclusion
probability. Permanently nonresponding units cannot be recovered by Horvitz–Thompson weighting.
For exhausted draws from usable waves, check the realized stratum size and estimator validity
and use marginals that account for exhaustion.</p>
<p><code>validity = 1</code> certifies a finite local-neighborhood estimate for the current draw. In the
four-phase-pair finite example, setting each eligible first-stratum response to its marginal
inclusion probability gives four equally likely Horvitz–Thompson totals <code>[3, 4, 4, 4]</code>. Their
exact design variance is <code>3/16</code>. The three four-site draws each have constant weighted responses
and a local estimate of zero. Local variance is unavailable on the three-site draw. Unbiasedness
under response-dependent substitution and continuous-frame GRTS design variance equivalence
remain open.</p>
<p>{/* lens:GPUContinuousSurveyResponse */}</p>
<h2 id="gpupoissondisksample"><code>GPUPoissonDiskSample</code></h2>
<p>Generate continuous points at least <code>radius</code> apart with <code>GPUPoissonDiskSample</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Distances use native Euclidean units in
a shared planar frame. A local Lambert equal-area frame is supported when the coordinates
are already projected. Pass <code>{kind: 'rectangle', bounds: [minX, minY, maxX, maxY]}</code> or
<code>{kind: 'raster', grid, mask}</code>. Raster grids use area pixels and axis-aligned affines, with
signed column and row scales. When supplied, CRS metadata must identify planar linear units
compatible with the spatial context. An explicit metre declaration requires a verified
metre scale for both horizontal axes. Supply projected or engineering CRS metadata with that
scale, or a metre spatial frame for an otherwise unlabelled affine. Use a packed
<code>uint32</code> buffer band with unit scale and
zero offset. A pixel is enabled when its mask word is nonzero, differs from the optional
no-data word, and has nonzero validity if the band supplies a validity view.</p>
<p>Sampling uses cells near <code>radius / √2</code>, subdividing raster pixels along their affine axes.
The GPU permutes the order of up to 25 spatial phases per round, tries seeded darts, and uses
probe candidates to fill gaps. Each cell holds at most one accepted point. The GPU stops
when every enabled cell is covered at probe resolution or the round budget runs out.
<code>attemptsPerRound</code> accepts 1–32 and defaults to 8. <code>maximumIterations</code> accepts 0–16 and defaults
to 16. A zero budget publishes initial diagnostics without sampling. Radius must encode to
float32 in [2⁻⁵⁰, 2⁵⁰]. Domain endpoints must lie within 4096
radii of the origin. Rectangle extents must be at least <code>radius / 256</code> and raster pixel
dimensions at least <code>radius / 3</code>. The sampling grid and each output are capped at 1,048,576 rows.</p>
<p>Add the sampler with <code>graph.add(sampler)</code>. Supply equal-length packed <code>float32x2</code>
<code>output.positions</code> and <code>uint32</code> <code>output.ids</code> views. IDs are ascending row-major indices in
<code>sampler.gridSize</code>. Its axes follow the domain. Only the first <code>output.status.count</code> rows
are written, and minimum separation holds for any published prefix. Capacity zero queries
the number of samples without writing points.</p>
<p>A fixed seed and inputs replay the same sample on the same compiled graph and device.
The seed defaults to 0. To change it between encodings, write
<code>getGPUPoissonDiskSampleParameterValues(seed)</code> to a one-row <code>uint32</code> parameter buffer and
pass its view as <code>parameters</code>. This view takes precedence over the scalar seed. Mask and
validity contents are also read at each encoding. To move or rescale a raster while keeping
its CRS, dimensions and subdivisions, write
<code>getGPUPoissonDiskSampleRasterParameterValues(grid, radius, constructionGrid)</code> to the
six-row <code>float32</code> <code>rasterParameters</code> view. Invalid resident geometry yields an empty output
with convergence and completeness cleared. Radius, budget, view layouts and optional
binding presence are fixed when building the graph.</p>
<p>Each status field is a separate one-row <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Published sample count, clamped to output capacity.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Exact number of accepted samples before truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>The required count exceeds output capacity.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Enabled cells with at least one uncovered probe.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Rounds executed on the GPU.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>All enabled cells are covered at probe resolution.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>The budget ran out with unresolved cells.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>The sampler converged and published all accepted samples.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One, because the coverage certificate includes a tolerance.</td>
</tr>
</tbody>
</table>
<p>When <code>complete = 1</code>, every eligible location is within <code>POISSON_COVERAGE_FACTOR * radius</code>
of a published point. The factor is 1.0703125 and accounts for spacing between probes and
float32 rounding. An all-excluded mask converges in zero rounds. A zero-round budget on a
nonempty domain returns no samples and reports the initial unresolved cell count.</p>
<p>{/* lens:GPUPoissonDiskSample */}</p>
<h3 id="gpupoissondisksampleoperation"><code>GPUPoissonDiskSampleOperation</code></h3>
<p>For a named-value <code>GPUGraph</code>, provide the same settings and a <code>capacity</code>. Bind raster mask
values and optional validity, resident seed and resident raster geometry by graph value
name as applicable. Name the two compact output vectors and each of the nine status
destinations. The form lowers to <code>GPUPoissonDiskSample</code> with the same sampling contract.</p>
<p>{/* parameters: GPUPoissonDiskSample generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupoissondisksample-parameters"><code>GPUPoissonDiskSample</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPoissonDiskSample</code>.</p>
<ul>
<li>Packer: <code>getGPUPoissonDiskSampleParameterValues(seed)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>seed</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUPoissonDiskSampleRasterParameterValues(grid, radius, template?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>radius</code> (<code>number</code>)</li>
<li><code>template</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpupoissondisksampleelimination"><code>GPUPoissonDiskSampleElimination</code></h2>
<p>Pass one packed <code>float32x2</code> <code>candidatePositions</code> view in a native Euclidean plane,
the represented <code>domainArea</code> in squared native units, and the requested <code>sampleCount</code>.
Use a local equal-area plane for geographic sampling. Rows with a nonfinite coordinate
are excluded. Supply caller-owned <code>output.ids</code> and <code>output.positions</code> views of equal
capacity and nine named, single-row <code>uint32</code> views under <code>output.status</code>.</p>
<p>For a positive request <code>N</code> from <code>M</code> eligible candidates with <code>M > N</code>, the distance
cutoff is <code>D = 2 * sqrt(A / (2 * sqrt(3) * N))</code>, where <code>A</code> is the domain area. A pair's
weight is <code>(1 - clamp(distance / D, 0.65 * (1 - (N / M)^1.5), 1))^8</code>. Each round removes
the candidate with the highest sum of surviving pair weights and subtracts its
contribution from every surviving score. Ties remove the largest seeded Philox
priority, then the largest source row index. The GPU sums evaluated binary32 pair
weights exactly. Distance and eighth-power evaluation can merge near ties or round
weights near the cutoff to zero. The greedy spacing objective depends on the cloud
and requested count. See Cem Yuksel, <a href="https://www.cemyuksel.com/research/sampleelimination/sampleelimination.pdf">Sample Elimination for Generating Poisson Disk
Sample Sets</a>,
Computer Graphics Forum 34(2), 2015, equations 1–2 and 4–5.</p>
<p>The reference GPU route supports 0–128 candidate rows, requested samples and
weighted removals. The dense pair matrix uses at most 64 KiB and the scores at most
2.5 KiB. Each compact output supports a capacity of 0–1,048,576 rows, subject to device
binding limits. The encoded area ranges from <code>2^-100</code> through <code>2^100</code>.</p>
<p>The default budget is the maximum removable surplus implied by the input shape.
A zero request with a usable area gives an empty sample with zero removals.
An insufficient cloud publishes its eligible rows. A budget-limited run publishes
its remaining survivors. An invalid resident area publishes an empty result with
both <code>complete</code> and <code>converged</code> cleared.</p>
<p>The contributor writes the original row IDs and x/y coordinates in ascending input
order. Only <code>[0, count)</code> in each compact output is written. The application can use
the following status fields to consume the result without an internal readback.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Published row count after clipping to capacity</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Internal survivor count before clipping</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Capacity clipped the internal count</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>The requested cardinality was computed and published</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Absolute difference between internal and requested counts</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of weighted removals</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>The internal count reached the request with a usable area</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>A surplus remains after the applicable removal budget</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for the greedy spacing objective</td>
</tr>
</tbody>
</table>
<p>The views, requested count, capacities and iteration budget are fixed at construction.
Candidate coordinates can change each submission. Write the optional <code>parameters</code>
view to change the seed and area between runs. The two words hold the uint32 seed
and the bit pattern of the float32 area, in that order. The default seed is zero.</p>
<p>{/* lens:GPUPoissonDiskSampleElimination */}</p>
<h3 id="gpupoissondisksampleeliminationoperation-and-cpupoissondisksampleeliminationoperation"><code>GPUPoissonDiskSampleEliminationOperation</code> and <code>CPUPoissonDiskSampleEliminationOperation</code></h3>
<p>For a named-value <code>GPUGraph</code>, bind <code>candidatePositions</code>, optional <code>parameters</code>, both
compact outputs, and all nine scalar status destinations by graph value name. Set
<code>capacity</code> to size both compact outputs. Both constructors validate the planar
context, default area and seed, requested count, and removal budget against their
respective limits.</p>
<p>The CPU form and <code>computePoissonDiskSampleEliminationOnCPU</code> support up to 2,048
candidates, requested samples and removals, with a dense pair matrix of at most
32 MiB. Use the helper for packed host candidates. Its returned capacity-sized arrays
have zeroed tails after <code>status.count</code>. The CPU sums its evaluated float64 pair weights
exactly and can select different rows from the GPU at near ties and near the cutoff.</p>
<p>{/* parameters: GPUPoissonDiskSampleElimination generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupoissondisksampleelimination-parameters"><code>GPUPoissonDiskSampleElimination</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUPoissonDiskSampleElimination</code>.</p>
<ul>
<li>Packer: <code>getGPUPoissonDiskSampleEliminationParameterValues(domainArea, seed?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>domainArea</code> (<code>number</code>)</li>
<li><code>seed</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};