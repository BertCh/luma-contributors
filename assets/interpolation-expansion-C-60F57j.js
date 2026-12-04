var e={slug:`api/gpu-spatial-analysis/interpolation-expansion`,title:`Interpolation and simulation`,html:`<h1 id="interpolation-and-simulation">Interpolation and simulation</h1>
<p><a id="bounded-gpu-interpolation-and-simulation"></a></p>
<p>These contributors keep observations, fitting, prediction and simulation on the GPU. All graph views are packed, caller-owned, and belong to the target graph. Capacities specialize a graph. <code>GPULocalKriging</code> reads covariance parameters from a runtime buffer or prepares them from a <a href="#extended-co-kriging-and-resident-fits">resident fit</a>. Input buffer contents can change between encodings. Outputs must have distinct buffers and must not alias inputs. Coordinates are native planar coordinates; project longitude/latitude before using these APIs.</p>
<p>The <a href="#gpuglobalkriging-indexed-global-covariance-kriging">global kriging port contract</a> allows
disjoint output views to share a buffer across publication passes.</p>
<p>Constructors capture compile-time options, including nested covariance, loading arrays, contexts and output routing. Mutating the original options after construction does not change graph declaration. Graph views retain their identity and buffer contents remain live; use runtime parameter buffers or the documented setters for per-frame updates. The graph operation forms also capture options before deferred lowering.</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Contract</th>
<th>Explicit capacity</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUVariogramModelFit</code></td>
<td>Spherical, exponential, Gaussian and Matérn 3/2 and 5/2 empirical-bin fitting, pair/unweighted/Cressie weights</td>
<td>5 model candidates, 3–1024 ladder points, 0–64 refinement iterations</td>
</tr>
<tr>
<td><code>addRegressionKrigingRecipe</code></td>
<td>OLS trend with a fitted variogram and local simple kriging of the training residuals</td>
<td>1–15 predictors, 1–512 lag bins and 1–32 neighbors</td>
</tr>
<tr>
<td><code>GPULocalKriging</code></td>
<td>Simple, ordinary, universal/custom drift, external drift and multivariate LMC co-kriging with spherical, exponential, Gaussian or Matérn (smoothness 1/2, 3/2, 5/2) covariance. Extended co-kriging can use a resident fit.</td>
<td>32 private or 48 tiled neighbors, 8 drift columns and 64 weighted quadrature points. Standard co-kriging supports 2–4 variables and 1–4 PSD structures. Extended co-kriging supports 2–8 variables and 1–8 PSD structures.</td>
</tr>
<tr>
<td><code>GPUSpaceTimeKriging</code></td>
<td>Local simple or ordinary space-time kriging, five covariance families, metric/octant/staged neighbor search, per-frame parameters</td>
<td>32 retained neighbors, 8 per octant, 64 staged candidates; O(queries · samples) scan</td>
</tr>
<tr>
<td><code>GPULocalRBF</code></td>
<td>Eight SciPy kernels, scalar/per-sample smoothing, resident fixed-width or CSR neighborhoods</td>
<td>32 nearest observations, polynomial degree −1 through 2 subject to kernel constraints</td>
</tr>
<tr>
<td><code>GPUGlobalRBF</code></td>
<td>One planar radial-basis fit with Gaussian, inverse multiquadric or inverse quadratic kernels and optional smoothing</td>
<td>1024 allocated observations and 128 PCG iterations</td>
</tr>
<tr>
<td><code>GPUGlobalKriging</code></td>
<td>Indexed planar spherical covariance kriging with separate observation error and a supplied or fitted constant mean</td>
<td>2,048 samples, 4,096 queries, 131,072 directed candidates per relation and 128 PCG iterations per solve</td>
</tr>
<tr>
<td><code>GPUConditionalGaussianSimulation</code></td>
<td>Exact joint conditional Gaussian realizations with known mean</td>
<td>4096 observation and query rows combined; dense factor and realization batch must fit device storage bindings</td>
</tr>
<tr>
<td><code>GPUNaturalNeighbor</code></td>
<td>Sibson stolen-Voronoi-area interpolation</td>
<td>64 local sites and 64 polygon vertices; indexed Delaunay cavities over up to 2²⁴ sites</td>
</tr>
<tr>
<td><code>GPUTINGrid</code></td>
<td>Barycentric gridding over live planar Delaunay triangles with a hull validity mask</td>
<td>1,048,576 point rows, 65,536 triangle slots and 4,194,304 raster cells, subject to device binding limits</td>
</tr>
</tbody>
</table>
<p><code>GPUVariogramModelFit</code> is exported from <code>@luma-contributors/analysis/dataframe-analysis</code>; the prediction contributors are exported from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Capacities are explicit and audited against core WebGPU binding and shader-memory limits. Indexed natural-neighbor interpolation consumes resident Delaunay topology and containing-triangle seeds; it does not silently construct a CPU index.</p>
<h2 id="resident-variogram-fitting">Resident variogram fitting</h2>
<p>Provide equal-length <code>distances: float32</code>, <code>semivariances: float32</code>, and <code>pairCounts: uint32</code> graph views. Outputs contain one row per requested model, in the same order:</p>
<ul>
<li><code>parameters: float32x4</code>: nugget, partial sill, effective range, weighted squared residual.</li>
<li><code>diagnostics: float32x4</code>: usable bin count, unweighted squared residual, Gaussian residual AIC with three parameters, final log-range bracket width.</li>
<li><code>status: uint32</code>: 0 interior converged fit, 1 insufficient usable bins, 2 nonfinite fit, 3 boundary optimum or exhausted refinement.</li>
</ul>
<p>The range search uses <code>[minimumLag / 10, maximumLag * 3]</code>. Every fixed range solves nonnegative nugget/sill least squares, comparing both boundary fits. Cressie weighting starts from pair weights and refits three times with <code>pairCount / fittedSemivariance²</code>; the f32 denominator floor is <code>1e-20</code>. Invalid/nonpositive lag or empty bins are skipped. At least two distinct positive lags are needed. AIC compares the same empirical bins and is an unweighted residual diagnostic, not a spatial likelihood. Status 3 returns a candidate without claiming an identified interior range. The existing <code>fitVariogramModel</code> remains an explicitly CPU-side helper. Request final-pass diagnostics explicitly:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {fitVariogramModelWithDiagnostics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> fitVariogramModelWithDiagnostics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  distances: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], semivariances: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], pairCounts: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {model: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exponential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// fit.model is the candidate; convergence requires an interior, sufficiently narrow bracket.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">fit.atBoundary </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.logRangeBracket </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1e-5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p><code>fitVariogramModelWithDiagnostics</code> returns <code>model</code>, <code>logRangeBracket</code>, <code>atBoundary</code> and
<code>converged</code>. These diagnostics describe the final weighting pass.</p>
<p>Explicit <code>rangeSteps</code> (3–1024) and <code>maximumIterations</code> (0–64) bind the GPU contributor, both
operation forms and the CPU helpers for every weighting pass. The ladder defaults to 200 points;
omitted refinement budgets retain GPU 32 and CPU 60 steps. Zero performs no refinement steps,
while still evaluating the ladder and the initial two interior candidates. Both operation forms
publish the actual final log-range bracket and status 3 for an endpoint ladder optimum or a bracket
wider than <code>1e-5</code>; finite candidates remain available. GPU can stop once the bracket is at most
<code>1e-5</code>, while CPU uses float64 refinements up to its budget.</p>
<p>Range candidates execute in parallel. Refinement uses one 64-lane workgroup per model to reduce bin statistics and residuals, with ordered golden-section steps and Cressie rounds. Floating accumulation order differs from the CPU helper and the earlier serial refinement; compare numerical tolerances and statuses rather than bit identity. The refinement adds fixed workgroup storage without increasing the candidate-search buffer or combining input batches.</p>
<h2 id="addregressionkrigingrecipe"><code>addRegressionKrigingRecipe</code></h2>
<p>{/* lens:addRegressionKrigingRecipe */}</p>
<p>Import <code>addRegressionKrigingRecipe</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. It fits
ordinary least squares with an intercept, fits a variogram of the training residuals and adds a
local simple-kriging correction with residual mean zero to each query's trend prediction. The
reported variance is latent residual point prediction error variance in squared response units.
It treats the fitted coefficients and covariance as fixed and excludes uncertainty from estimating
either of them.</p>
<p>The point-kriging contributors use <code>positions</code>, <code>observations</code>, <code>queries</code>, <code>covariance</code>
and <code>output.values</code>. Indicator and regression kriging take one float32 observation per
sample. Global kriging takes two words per sample, the value and its observation-error
variance. Local kriging uses four observation words with variable and validity fields and
takes query-major <code>supports</code> to cover both individual points and weighted quadrature.
A TIN uses triangle geometry and evaluates cell centers on an affine grid.</p>
<p>Supply packed <code>float32x2</code> <code>positions</code> and <code>queries</code> in the same distance-compatible planar frame.
Supply <code>predictors</code> and <code>queryPredictors</code> as row-major <code>float32</code> views in the same column order,
with no intercept column, and <code>observations</code> as one <code>float32</code> per sample. A zero in the optional
<code>uint32</code> <code>mask</code> or a nonfinite sample position, predictor or response excludes that sample.
Query rows use the fitted OLS centers and contribute no training observations. Supply 1–15
predictors, at least <code>predictorCount + 2</code> declared samples and at least one query. Combined
row count must be below 2²⁴, with lower limits possible from device storage bindings and
the child stages.</p>
<h3 id="parameters">Parameters</h3>
<p>Pack the resident <code>covariance</code> fitting settings with the
<a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuvariogram-parameters"><code>GPUVariogram</code> parameter packer</a>.
Its bounds and cutoff select calibration pairs. The local solve retains the nearest usable
residuals from all samples, including samples outside the calibration window. Lag distances
and covariance ranges use the coordinate unit.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Values and default</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gridSize</code></td>
<td>Required empirical grid capacity as <code>[columns, rows]</code>.</td>
</tr>
<tr>
<td><code>lagCount</code></td>
<td>Required 1–512 omnidirectional Matheron bins.</td>
</tr>
<tr>
<td><code>model</code></td>
<td>One of <code>'spherical'</code>, <code>'exponential'</code>, <code>'gaussian'</code>, <code>'matern-3/2'</code> or <code>'matern-5/2'</code>. Defaults to <code>'spherical'</code>.</td>
</tr>
<tr>
<td><code>weighting</code></td>
<td><code>'pairs'</code>, <code>'none'</code> or <code>'cressie'</code> for the model fit. Defaults to <code>'pairs'</code>.</td>
</tr>
<tr>
<td><code>rangeSteps</code></td>
<td>3–1024 candidate effective ranges. Defaults to 200.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>0–64 refinement iterations per fitting round. Defaults to 32.</td>
</tr>
<tr>
<td><code>neighborCount</code></td>
<td>1–32 retained samples per query. Defaults to 16.</td>
</tr>
</tbody>
</table>
<h3 id="outputs-and-diagnostics">Outputs and diagnostics</h3>
<p>On each submission, <code>output.values</code> and <code>output.variance</code> write one <code>float32</code> per query.
The <code>uint32</code> <code>output.validity</code> is 1 for finite predictions with finite nonnegative variance
and 0 on failure, when both floats are NaN. Extra destination rows stay untouched.
For a usable query at a noiseless sample site with exactly matching packed predictors, the
recipe can publish the sample response with zero variance. It requires a unique eligible site
row or a one-neighbor solve, which breaks coincident ties by lowest sample row. A failed model
handoff or solve still invalidates that query.</p>
<p>The optional <code>output.fittedVariogram</code> receives the raw fitter row
<code>[nugget, partialSill, effectiveRange, weightedResidual]</code>. The optional <code>output.status.code</code>
receives <code>GPU_REGRESSION_KRIGING_STATUS</code>. Code 0 accepts the covariance or a zero residual process,
1 indicates OLS failure, 2 indicates empirical overflow and 3 indicates an unusable covariance.
The handoff accepts raw fit code 3 (boundary or refinement budget) when the result supplies a
finite model with normal positive float32 total sill and a finite positive range. The raw OLS
and fit codes, the empirical overflow flag and the residual-model code and approximation flag
remain available in <code>result.status.stages</code>.</p>
<p>After a successful OLS fit and empirical accumulation, exactly zero stored residuals select the
zero residual process. If the covariance is unusable and there is one predictor, the recipe can
also certify that all included original predictor and response pairs lie on the exact line
defined by two distinct predictors. This
roundoff path requires normal or zero float32 inputs within the integer orientation predicate's
200-bit exponent span. It sets the residual-model stage's <code>status.approximation</code> when it drops
nonzero stored residuals. With multiple predictors the zero-process path requires exactly zero
stored residuals. A usable positive covariance takes precedence over the roundoff fallback.</p>
<p>Use graph views disjoint from input buffers. The fitted variogram and handoff code require
separate physical buffers. The handoff code also needs a separate buffer from each final
prediction, variance and validity view. Intermediate views and diagnostics without a caller
destination are graph-owned. Rewrite input view contents between submissions. Shape, spatial
context and fitting or neighborhood option changes require a new graph.</p>
<p>The Meuse fixture reuses the showcase extract collected by Ruud van Rijn and Mathieu Rikken
and compiled by Edzer Pebesma.</p>
<h2 id="kriging-modes-and-support">Kriging modes and support</h2>
<p>The construction option <code>solver</code> defaults to <code>'private'</code> for up to 32 neighbors. Use <code>'tiled'</code>
for up to 48 neighbors. The tiled route uses one workgroup per query and reuses one pipeline
across query batches. The largest system with 48 neighbors and eight drift columns uses
13,024 workgroup bytes, including per-variable rounding. It allows up to eight effective
storage bindings, including the covariance parameters unless packed with the observations.
Both solvers use the same symmetric scaling and pivot tests. Tiled elimination applies row
swaps and updates to the RHS in workgroup memory, so floating-point results can differ in
their last digits. Output shapes, candidate ordering and per-query diagnostics apply to both.</p>
<p>Supply sample <code>positions: float32x2</code> and <code>observations: float32x4</code> rows <code>[value, measurementErrorVariance, variableIndex, validity]</code>. Float validity includes an observation exactly when <code>validity > 0</code>: zero, negative values and NaN omit it. This is distinct from integer masks used by raster IDW/kriging, where any nonzero integer includes a sample. Nonfinite positions/value/error, negative errors, or missing sample drift are omitted. A query with no usable neighbors is invalid. <code>supports</code> stores query-major quadrature points. <code>float32x2</code> uses equal weights; <code>float32x4</code> stores <code>[x, y, weight, reserved]</code>. Nonnegative weights are normalized per query; negative, nonfinite, or zero-total weights invalidate that query. <code>supportCount</code> defaults to one and is at most 64.</p>
<p>By default, neighborhoods use distance from the weighted support centroid, breaking equal-distance
ties by original row order. The grid and solve compute the centroid as float32 sums of
<code>point * weight</code> divided by the accumulated weight, without rescaling. Weighted coordinates
or weight totals outside the normal float32 range can move or lose the centroid. The
finite-radius rule below covers coincident support points with a finite centroid.</p>
<p>Candidates come from caller <code>neighborhoods</code> (fixed rows or CSR) when supplied. Otherwise <code>sampleIndex</code> (compile-time) chooses: <code>'brute-force'</code> scans every sample from each query (rejected above <code>GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK</code>, 2³² sample-query tests); <code>'grid'</code> writes the support centroids and a mask of the usable samples, then a <code>GPUNeighborSearch</code> kNN grid lists the <code>neighborCount + max(neighborCount, 8)</code> nearest usable samples by float32 <code>dx² + dy²</code>, ordinarily around each centroid. The kernel ranks the candidates exactly as the scan does, by <code>distance()</code> with ties to the lower row; when a query's candidate list is full and its farthest candidate is within 1e-6 (relative) of the retained boundary, a tie may continue past the list and that query rescans every sample, so the grid keeps exactly the scan's neighbors even on float32 near-ties. If the raw sample extent would overflow float32, the solver also scans every sample. Queries run in chunks whose candidate rows, together with a copy of the sample positions, fit one storage binding; the grid kernel therefore binds as many storage buffers as the scan. With the default <code>'auto'</code>, the constructor first checks whether there are at most <code>GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT</code> (4,096) samples and at most 2³² sample-query tests. When both conditions hold it scans. Otherwise it selects the grid if there is at least one sample and one query, the sorted targets fit the device’s storage binding limit at 12 bytes per sample, and a separate binding can hold the packed sample positions plus at least one query’s candidate rows. If the grid fails those checks, <code>'auto'</code> falls back to a scan and rejects total sample-query work above 2³². An explicit <code>'grid'</code> requires at least one sample and one query and checks the grid’s storage bindings when its nodes are built. Every choice retains the same neighbors in the same order, so results do not depend on it. Optional <code>spatialContext</code> declares the coordinate space; only native planar coordinates are accepted.</p>
<p><code>searchRadius</code> is measured in native coordinate units. A finite value must round to a positive
finite float32. For a single positive-weight quadrature point, or several positive-weight points
at the same represented coordinates, the finite-radius solve compares admission at the weighted
centroid and at the common position when the centroid is finite and the two centers differ.
If any usable candidate changes admission, the solve uses the common position for the entire
query's radius checks, distance ordering and built-in affine drift. If admissions agree, the
weighted centroid remains the center for ordering and drift. At <code>Math.fround(0.7)</code>, a support
with weight 13 or coincident supports with weights 3 and 4 can retain an exact sample with a
radius of <code>1e-8</code> even when the weighted centroid rounds one float32 step away. The coincidence
check excludes finite zero-weight rows. Malformed rows still invalidate the query. The covariance
uses the original quadrature points and normalized weights, and caller-supplied drift still uses
the supplied values.</p>
<p>For these coincident supports with a finite centroid, a radius below <code>2^-62</code> after rounding to
float32 uses scaled planar distance comparisons for admission and ordering. Exact coordinate
matches have zero separation. Scaling keeps nonzero subnormal separations distinct from exact
matches. Float32 weighted-centroid range and covariance limits still apply.</p>
<p>For coincident supports with a finite search radius, the grid finds candidates around the common
position. When admission has yet to differ and the centers differ, a full list must certify
clearance beyond the radius plus a bound on the center displacement. Otherwise, an omitted sample
can change admission even outside the retained neighbors. The solver rescans ambiguous queries
and full lists at the scaled comparison radii. A wide radius over tightly clustered samples can
require an exhaustive pass, and a change of center can require a second ranking pass.</p>
<table>
<thead>
<tr>
<th>Mode</th>
<th>Mean/design contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>simple</code></td>
<td>Known scalar <code>means[0]</code>, default zero; solves the covariance system without an unbiasedness constraint.</td>
</tr>
<tr>
<td><code>ordinary</code></td>
<td>Unknown constant mean with one unbiasedness constraint.</td>
</tr>
<tr>
<td><code>universal</code></td>
<td>Defaults to an unknown affine trend <code>[1, x, y]</code> with locally centered/scaled coordinates. Supplying <code>sampleDrift</code> and <code>queryDrift</code> selects an arbitrary caller-defined design with 1–8 columns; rank-deficient designs fail explicitly.</td>
</tr>
<tr>
<td><code>external-drift</code></td>
<td>Caller supplies 1–8 columns in <code>sampleDrift</code> and support-averaged <code>queryDrift</code>. Flat <code>float32</code> stores row-major <code>driftCount</code> columns; <code>float32x4</code> remains available for up to 4 columns. Include an intercept explicitly. The caller computes support-averaged drift using the same quadrature weights; missing query drift invalidates prediction.</td>
</tr>
<tr>
<td><code>co-kriging</code></td>
<td>Select <code>targetVariable</code>. <code>layout: 'standard'</code> supports 2–4 variables and 1–4 structures. <code>layout: 'extended'</code> supports 2–8 variables and 1–8 structures. <code>coKrigingMean: 'known'</code> uses supplied means. <code>'ordinary'</code> imposes a separate unknown intercept per variable. <code>coregionalizationModels</code> supplies each structure's covariance and square row-major loading factors, so <code>C_ab(h)=Σ_s (L_s L_sᵀ)_ab C_s(h)</code> is PSD. The original 2×2 <code>coregionalization</code> shortcut remains supported. With <code>'ordinary'</code>, each absent secondary variable drops out of the local system. The system needs at least as many retained samples as kept constraints, so one target sample alone predicts its value. Without a target sample, the query reports status 1 when it retains fewer samples than kept constraints and status 2 otherwise.</td>
</tr>
</tbody>
</table>
<p>Supplied covariance values use the layout from <code>getGPULocalKrigingParameterValues</code>. Pass a caller-owned <code>parameters</code> view and write its <code>GPUParameterBuffer</code> between frames, or keep the convenience <code>covariance</code>, <code>coregionalization</code> and <code>coregionalizationModels</code> props as initial values and call <code>setCovariance(settings)</code> to change them. Model family, nugget, sill, range and loadings change without recompiling; variable and structure counts stay fixed. Submit preceding encodings before updating parameters. Each compiled graph owns its convenience parameter upload buffer and releases it on destruction; the contributor needs no separate cleanup. On devices where adding the runtime buffer would exceed the storage-binding limit, the convenience path appends parameters to a transient copy of the observation table, preserving the existing drift/weights configurations. That copy must fit one storage binding. Initialized zero-loading co-kriging models use normalization scale 1, keeping zero process variance distinct from an unwritten parameter buffer. With known means and positive observation error, such a model predicts the target mean with latent variance zero; an unwritten all-zero buffer still reports status 1.</p>
<p>The local kriging, RBF, space-time kriging and Vecchia kernels use the analysis-core LU factorization and substitution. The prediction adapter retains four sequential symmetric Ruiz passes and the existing pivot thresholds, so conditioning remains comparable to earlier results within float32 tolerance.</p>
<p>Each covariance structure has a supplied spherical/exponential/Gaussian/Matérn effective range and partial sill. <code>model: 'matern'</code> needs <code>smoothness</code> 1/2, 3/2 or 5/2 and uses the closed form with the argument <code>a = factor * h / range</code>, where <code>factor</code> is 3 at 1/2 (the exponential model), 4.749031386012701 at 3/2 and 5.924462618951797 at 5/2, so the correlation at <code>h = range</code> is <code>exp(-3)</code>, like the exponential and Gaussian models. For <code>a &#x3C; 0.1</code> the correlation is evaluated by a Taylor series, because the f32 product <code>(1 + a) exp(-a)</code> can round above 1 and blurs the small <code>1 - correlation</code> that separates near-duplicate rows. To use GSTools <code>Matern</code>, set <code>len_scale = sqrt(nu) * range / factor</code>. Process nugget applies at coincident positions. Measurement error is added only to observation covariance diagonals; it is never added to latent prediction variance. Positive errors smooth sample hits. After a successful known-mean solve with one retained neighbor, a noiseless target observation with solved weight one at the only positive-weight support point returns the observed value directly. When the known mean is more than 2¹⁶ times larger in magnitude than the coincident observation, where centering can erase the observation, this also applies with additional retained neighbors and when several positive-weight support points all coincide with it. Duplicate observations with zero error can make the conditioning matrix singular and are reported; this API never silently adds jitter or merges them.</p>
<p>For block prediction, sample-to-block covariance sums weighted support covariances, and block variance uses the double weighted sum over every support pair. This includes the process-nugget contribution of repeated quadrature sites. The quadrature count is explicit provenance; it is a discrete weighted approximation to the intended support, not an exact polygon integral.</p>
<p><code>output.values: float32x4</code> is <code>[prediction, latent variance, pivot ratio, retained neighbor count]</code>. <code>status</code> is 0 on success, 1 for missing/invalid data and 2 for deficient rank or unreliable variance. A query with no usable sample in its neighbourhood is status 1 with NaN by default (<code>emptyNeighborhood: 'insufficient'</code>). With <code>emptyNeighborhood: 'prior'</code> (compile-time, mode <code>simple</code> only, since only a known mean has a prior prediction) it reports status 0 with the known mean, the prior point or block variance, pivot ratio 1 and retained count 0, the simple kriging predictor of an empty neighbourhood; <code>GPUVecchiaLogLikelihood</code> uses it for sites whose conditioning rows are all excluded. Decreasing CSR offsets or offsets beyond the logical neighbor view produce status 1 with a NaN prediction and variance, including when the prior policy is enabled. Optional <code>weights</code> contains query-major neighbor weights in <code>(distance, row)</code> order, padded with zeros to <code>neighborCount</code>. Partial-pivot elimination of the equilibrated system rejects pivots below <code>1e-6</code> of the initial matrix scale and pivot ratios below <code>KRIGING_PIVOT_RATIO_TOLERANCE</code> (<code>1e-4</code>, the limit <code>GPUKriging</code> uses, measured at 5% weight error for a ratio of 3e-5; <code>GPULocalKriging</code> and <code>GPULocalRBF</code> used <code>1e-5</code> before and accepted such systems with status 0, now status 2); normalized negative variance within <code>1e-4</code> of the prior variance is clamped to zero. Outputs at failed queries contain NaN predictions. Weights are only valid with successful status. These f32 conditioning guards deliberately reject some solvable f64 systems.</p>
<h3 id="reusing-resident-search-neighborhoods">Reusing resident search neighborhoods</h3>
<p>Both <code>GPULocalKriging</code> and <code>GPULocalRBF</code> accept <code>neighborhoodWeights: {offsets, neighbors, status?}</code>.
Pass the resident search output intact so producer <code>overflow</code> and <code>candidateOverflow</code> remain live:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPULocalKriging, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULocalKrigingProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNeighborSearch</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalKrigingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> observations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalKrigingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'observations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> queries</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalKrigingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'supports'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalKrigingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictionStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPULocalKrigingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> search</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNeighborSearch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULocalKriging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, observations, supports: queries, mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ordinary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  covariance: {model: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exponential'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, range: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sill: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  neighborhoodWeights: search.outputWeights,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values: predictions, status: predictionStatus}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p><code>offsets</code> is packed uint32 with query count + 1 rows; <code>neighbors</code> contains uint32 sample-row indices.
Optional <code>status.overflow</code> and <code>status.candidateOverflow</code> are uint32 scalars. <code>GPULocalKriging</code>
and <code>GPULocalRBF</code> both reject a supplied <code>complete</code> view at construction in
<code>neighborhoodWeights.status</code> or <code>neighborhoodStatus</code>, even when <code>candidateOverflow</code> is also supplied.
Use a neighborhood producer that reports loss through the supported flags. A nonzero producer
loss suppresses predictions to NaN, clears optional weights and writes query status <strong>3</strong>. This is
separate from status 1 (invalid/insufficient data) and status 2 (singular/unreliable solve).
Choosing a smaller complete neighborhood intentionally still reports numerical success. When the
producer recovers on a later frame, the same graph writes ordinary predictions again.
The legacy <code>neighborhoods</code>/<code>neighborhoodOffsets</code> spelling remains supported; attach
<code>neighborhoodStatus: search.outputWeights.status</code> to preserve loss on that route. If the legacy
and wrapper views are both supplied, their identities must agree. Tail rows beyond the query
count are unspecified. <code>decodeGPULocalKrigingStatus</code> and <code>decodeGPULocalRBFStatus</code> decode one query
word from uint32 or byte readback, including an optional row argument.</p>
<p>Covariance packers publish only their selected record prefix, preserving following arena records.
A rejected update leaves the entire destination unchanged. Co-kriging requires each float32
<code>L Lᵀ</code> coefficient and normalization scale to be finite; zero-loading covariances remain legal.</p>
<h3 id="extended-co-kriging-and-resident-fits">Extended co-kriging and resident fits</h3>
<p>Set <code>mode: 'co-kriging'</code> and <code>layout: 'extended'</code> for up to eight variables and eight
structures. Ordinary co-kriging can use up to eight mean constraints. Both solvers accept
up to 64 quadrature points per support. The default private solve accepts 32 neighbors and
reads extended coefficients from storage. The tiled solve accepts 48 neighbors.</p>
<p>For a supplied model, pass <code>coregionalizationModels</code> with the covariance and square loading
factors for each structure, or write a <code>parameters</code> view using
<code>getGPULocalKrigingParameterValues({layout: 'extended', variableCount, coregionalizationModels})</code>.
With a caller-owned packed view, set <code>variableCount</code> and <code>covarianceStructureCount</code> to match
its shape. With convenience models, <code>setCovariance</code> updates values between submissions and
preserves the layout and counts. Each extended structure requires a positive finite float32
range and a positive finite float32 sum of nugget and sill. The convenience packer rejects
violations. The extended packed reader reports status 1 for an unusable range, an unusable
total sill or a fractional model code. Keep total sill representable in float32 for standard
models as well.</p>
<p>For a <a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit#extended-layout">resident GPU fit</a>, add the
fit before the predictor in the same command graph and pass <code>coregionalizationFit: fit.props</code>
as the sole covariance source. The predictor takes its counts from the fit unless explicitly
set, in which case they must agree. One GPU command per submission reads the fit's
<code>[tolerance, modelCode, nugget, sill, range, …]</code> parameter prefix and fitted matrices packed by
structure and row. It prepares a prediction parameter block shared by all query chunks. The
binding layout may require a second command to pack observations with the parameters. All
buffers remain subject to device binding limits.</p>
<p>Prediction uses fits with <code>validity = 1</code>, <code>converged = 1</code> and <code>iterationLimitReached = 0</code>.
An invalid, unconverged or exhausted fit gives status 1, NaN prediction and variance, and zero
weights. An unreliable local solve gives status 2. Candidate loss still takes precedence with
status 3. Fit and prediction can replay with updated buffer contents.</p>
<p>The standard layout retains its parameter offsets and default private solver. The extended
layout uses the same offset formulas. At eight variables and eight structures the fit uses
33 parameter words and 512 matrix words. Prediction uses a four-word header, 32 structure words
and 512 coefficient words.</p>
<h3 id="gpulocalkrigingoperation"><code>GPULocalKrigingOperation</code></h3>
<p>Import <code>GPULocalKrigingOperation</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Name the packed graph values for <code>positions</code> (<code>float32x2</code>), <code>observations</code> (<code>float32x4</code>) and
<code>supports</code> (<code>float32x2</code> or <code>float32x4</code>). Set <code>queryCount</code> to declare the output row count and
provide exactly <code>queryCount * supportCount</code> support rows. Each named value resolves to one
packed chunk. Optional named inputs include <code>parameters</code>, drift views and candidate views.
For resident CSR candidates, name <code>neighborhoods</code> and <code>neighborhoodOffsets</code> and optionally
<code>neighborhoodStatus.overflow</code> and <code>neighborhoodStatus.candidateOverflow</code>. A supplied
<code>neighborhoodStatus.complete</code> graph name is rejected at construction.</p>
<p>Name <code>output.values</code> for <code>queryCount</code> <code>float32x4</code> rows carrying prediction, latent variance,
pivot ratio and retained neighbor count. Name <code>output.status</code> for one <code>uint32</code> code per query.
Optional <code>output.weights</code> uses <code>queryCount * neighborCount</code> <code>float32</code> rows in query-major
order, with neighbors ranked by distance and source row.</p>
<p>To compose GPU graph forms, pass the <code>CoregionalizationFitOperationProps</code> object as the
predictor's <code>coregionalizationFit</code> and set the predictor's <code>layout: 'extended'</code>. Add the fit
operation before the prediction operation. Destroy the compiled graph before destroying its
operations.</p>
<h3 id="conditioning-of-smooth-covariances">Conditioning of smooth covariances</h3>
<p>The pivot-ratio limit above is the only conditioning rule. No nugget floor is applied; a Matérn 3/2, 5/2 or Gaussian system with a small or zero nugget either passes the limit or reports status 2 with its pivot ratio in <code>values.z</code>. A floor was not added because it would silently change the requested model at every query, while this API never adds jitter, and it would change existing Gaussian results; the 1e-3-of-sill floor that the float32 Vecchia experiment recommends concerns the likelihood, not the prediction solve. Measured once on headless Chromium WebGPU over random 16- and 32-point neighborhoods (sill 1, range 0.6 of the scene), every system accepted at nugget 0 predicted within 1.6e-3 of the double-precision solve and within 2.5e-5 in variance; Matérn 3/2 and 5/2 systems had prediction errors of at most 1.4e-5 and 1.5e-4, and status 2 occurred for Gaussian and for one Matérn 5/2 query. Treat status 2 as a failed site in a likelihood or cross-validation sweep; do not skip it.</p>
<h2 id="space-time-kriging">Space-time kriging</h2>
<p><code>GPUSpaceTimeKriging</code> takes sample <code>positions</code> with relative float32 <code>times</code>, the observation rows of <code>GPULocalKriging</code>, query <code>queries</code> with <code>queryTimes</code>, and a per-frame <code>parameters</code> buffer from <code>getGPUSpaceTimeKrigingParameterValues</code>. <code>temporalContext</code> declares the time columns and is resolved with <code>float32-relative</code> (the output context of <code>GPUTimeWordsRelative</code>); <code>queryTemporalContext</code> defaults to it and must have the same unit and epoch, checked by <code>assertCompatibleGPUTemporalContexts</code>. Compile-time: the sample and query counts, the mode (<code>simple</code> or <code>ordinary</code>), <code>neighborCount</code>, and <code>neighborSearch</code> with its capacities. Everything in the buffer, including the model, changes without a recompile.</p>
<p>Covariance models (<code>SpaceTimeVariogramModel</code>) use the gstat 2.1-6 <code>vgmST</code> definitions, with <code>h</code> the spatial lag and <code>u</code> the time lag:</p>
<table>
<thead>
<tr>
<th>Model</th>
<th>Covariance</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>separable</code></td>
<td><code>sill · cs(h) · ct(u)</code>, on structures standardized to nugget + sill = 1</td>
</tr>
<tr>
<td><code>product-sum</code></td>
<td><code>k Cs(h) Ct(u) + Cs(h) + Ct(u)</code></td>
</tr>
<tr>
<td><code>metric</code></td>
<td><code>Cj(sqrt(h² + (anisotropy · u)²))</code></td>
</tr>
<tr>
<td><code>sum-metric</code></td>
<td><code>Cs(h) + Ct(u) + Cj(sqrt(h² + (anisotropy · u)²))</code></td>
</tr>
<tr>
<td><code>gneiting</code></td>
<td><code>sill ψ^-τ exp(-c h^(2γ) ψ^(-βγ)) + nugget at (0,0)</code>, <code>ψ = a u^(2α) + 1</code>, <code>c = 3 / spatialRange^(2γ)</code>, <code>a = (exp(3/τ) - 1) / temporalRange^(2α)</code>, with <code>β ∈ [0,1]</code>, <code>τ ≥ β</code></td>
</tr>
</tbody>
</table>
<p>Each structure has the families and effective-range convention of the spatial model, and a nugget that applies at its own zero lag: <code>Cs</code> at <code>h = 0</code>, <code>Ct</code> at <code>u = 0</code>, <code>Cj</code> at zero joint lag. <code>anisotropy</code> is spatial units per unit of time (gstat <code>stAni</code>). Gneiting is not a gstat model; the definition is Gneiting (2002).</p>
<p>Neighbor search semantics (gstat documents staged and octant search as not yet available, so these are this library's):</p>
<table>
<thead>
<tr>
<th><code>neighborSearch</code></th>
<th>Semantics</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'metric'</code></td>
<td>The <code>neighborCount</code> samples nearest in the metric <code>sqrt(h² + (searchAnisotropy · u)²)</code>.</td>
</tr>
<tr>
<td><code>'octant'</code></td>
<td>Per quadrant of the sample offset from the query and per side in time (sample time before the query is the past, otherwise the future), the <code>neighborsPerOctant</code> nearest in the metric; then the <code>neighborCount</code> nearest of those. A sample exactly at the query goes to the positive-offset quadrant.</td>
</tr>
<tr>
<td><code>'staged'</code></td>
<td>The <code>stagedCandidateCount</code> samples nearest in the metric, then the <code>neighborCount</code> of those with the largest model covariance to the query, ties going to the nearer candidate.</td>
</tr>
</tbody>
</table>
<p>Exact metric ties resolve to the lower sample row. <code>searchRadius</code> and <code>maximumTimeLag</code> exclude samples before the search. <code>searchAnisotropy</code> defaults to the anisotropy of a metric or sum-metric model and is required otherwise. The kernel keeps the conditioning rule of <code>GPULocalKriging</code>: status 2 below <code>KRIGING_PIVOT_RATIO_TOLERANCE</code>, no nugget floor. <code>output.values</code> and <code>status</code> match <code>GPULocalKriging</code>. <code>sampleIndex</code> (compile time, default <code>'auto'</code>) scans every sample for every query (cost queries × samples) up to 4,096 samples and then builds a per-frame metric grid with identical neighbors, including distance ties; <code>'brute-force'</code> always scans and is limited to 1,048,576 samples, <code>'grid'</code> always indexes (up to 1,073,741,808 samples, <code>GPU_SPACE_TIME_KRIGING_INDEX_MAXIMUM_SAMPLE_COUNT</code>, subject to device bindings and at least 8 storage bindings per stage). Coincident samples, wide ties, restrictive filters or unfilled octant quotas can make a grid query visit the whole index. There is no caller-resident neighbor index input.</p>
<p>The indexed route's algorithmic sample ceiling does not guarantee that the packed sample bindings
fit a device. For one query, one retained neighbor and the ordinary indexed solve, the 16-byte
observation plane fits <strong>8,388,608 samples</strong> in a 128 MiB storage binding at zero offset, or
<strong>8,388,607 samples</strong> after a 16-byte prefix. Other bindings and scratch must also fit. Query
chunking splits queries and their outputs; it does not split the packed samples. The 4,096-sample
auto threshold, 1,048,576-sample forced-scan ceiling and eight-storage-binding indexed requirement
still apply.</p>
<p><code>fitSpaceTimeVariogramModel</code> fits a model to the bins of <code>GPUSpaceTimeVariogram</code> on the CPU, reading back at most 409 bins, like <code>fitVariogramModel</code>. Use <code>getGPUSpaceTimeVariogramBinLags</code> for the representative lags (zero for class 0 of an axis, class midpoints otherwise). Nonlinear parameters (ranges, anisotropy, nugget fractions of the separable and product-sum structures, Gneiting <code>β</code>) use the ladder and golden-section search of <code>fitVariogramModel</code> in coordinate cycles, and the remaining sills and nuggets are exact non-negative weighted least squares. The spatial and temporal margins start the ranges. <code>maximumCycles</code> is an integer in <code>[1, 24]</code> (default 24), applied separately to each weighting pass.
The returned <code>cycleCount</code> is the actual number of completed coordinate cycles in the final pass,
not the sum over passes. <code>converged</code> reports that the final pass met the relative residual-improvement
criterion (<code>1e-9</code>); it can be true even at a boundary. <code>atBoundary</code> independently reports a nonlinear
parameter at the edge of its ladder. Gneiting <code>α</code>, <code>γ</code> and <code>τ</code> are fixed options, defaulting to 0.5, 0.5 and 1. gstat <code>variogramST</code> and <code>krigeST</code> fixtures are pending because R is not installed in this environment; covariances and predictions are verified against independent binary64 solves, and GSTools (metric models only, its one space-time family) covers the metric family.</p>
<p>{/* lens:GPUSpaceTimeKriging */}</p>
<h2 id="gpulocalrbf-local-radial-basis-interpolation">GPULocalRBF: local radial-basis interpolation</h2>
<p>The construction option <code>sampleIndex</code> defaults to <code>'auto'</code>. With no supplied neighborhoods it
scans up to 4,096 samples and uses a shared GPU grid above that threshold. <code>'brute-force'</code>
forces a scan. <code>'grid'</code> requests the index for nonempty unsupplied workloads. Nonfinite
positions or values, and negative or nonfinite per-sample smoothing, exclude a sample before
indexing. The grid handles queries in tiles of up to 1,024 and retains rows in WGSL Euclidean
distance and original sample-row order. Uncertified extents or ties at the selection boundary
trigger an exact per-query scan. Both unsupplied routes cap the product of sample and query
counts at 2³² across all query chunks. Supplied fixed-width and CSR candidate routes retain
their existing layout and status semantics. Explicit <code>'grid'</code> requires omitting supplied candidates.</p>
<p><code>GPULocalRBF</code> accepts scalar values, sample positions and query positions. Nonfinite samples are omitted. <code>epsilon</code> multiplies radial distance; <code>smoothing</code> adds a nonnegative kernel diagonal; optional <code>sampleSmoothing</code> supplies one diagonal per sample and replaces the scalar. Kernels are thin-plate-spline, cubic, Gaussian, linear, quintic, multiquadric, inverse-multiquadric and inverse-quadratic. Polynomial degree is −1, 0, 1, 2: thin-plate/cubic require at least 1; quintic requires 2; linear/multiquadric require at least 0. Gaussian and inverse kernels default to −1; set degree 0 to match SciPy's default constant polynomial.</p>
<p>Use <code>neighborhoodWeights: search.outputWeights</code> to retain search completeness. Optional legacy
<code>neighborhoods</code> restricts candidate indices. Fixed rows use <code>neighborhoodCapacity</code> slots and
<code>0xffffffff</code> padding. For CSR, pass <code>neighborhoodOffsets</code> with nondecreasing offsets within the
logical neighbor view. Each row contains distinct sample indices. The kernel orders candidates by
distance and original row index and retains at most 32. The augmented indefinite system uses
partial-pivot elimination with centered and scaled polynomial coordinates. Zero-smoothing
duplicate data and rank-deficient polynomial designs fail explicitly. Outside-hull extrapolation
is allowed within the local model defined by <code>searchRadius</code> and <code>neighborCount</code>. Per-query scratch
is bounded. The solve uses no global quadratic matrix.</p>
<p><code>output.values</code> is <code>[prediction, pivot ratio, retained count, 0]</code>. Status 0 indicates success.
Status 1 covers invalid input, including invalid CSR offsets or parameter words, and insufficient
neighbors. Status 2 indicates a singular or numerically unreliable solve. Status 3 indicates
incomplete supplied candidates. Each supplied <code>overflow</code> or <code>candidateOverflow</code> view must contain
at least one packed <code>uint32</code> row. Only the first row carries the loss flag. A nonzero flag takes
precedence and publishes status 3 with NaNs in all four value words.</p>
<p>Inverse-multiquadric evaluates the square of <code>epsilon * distance</code> in float32. If a scaled separation
is nonfinite or reaches 2⁶⁴ during matrix assembly or query evaluation, the scalar and replay paths
both publish status 4 and <code>[NaN, 0, 0, 0]</code>. For status 4, <code>decodeGPULocalRBFStatus</code> returns
<code>radialRangeExceeded: 1</code> and <code>singular: 0</code>. Status 2 retains <code>singular: 1</code>.</p>
<p><strong>Runtime settings.</strong> Allocate a caller-owned <code>GPUParameterBuffer</code> from
<code>@luma-contributors/analysis/analysis-core</code> with <code>format: 'float32'</code> and
<code>length: GPU_LOCAL_RBF_PARAMETER_LENGTH</code>. Initialize it with
<code>parameterBuffer.write(getGPULocalRBFParameterValues({epsilon, smoothing, searchRadius}))</code> and
pass <code>parameterBuffer.importToGraph(graph)</code> as <code>parameters</code>. The packer, length constant and
<code>GPULocalRBFSettings</code> type are exported by <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Choose either the packed view or the scalar <code>epsilon</code>, <code>smoothing</code> and <code>searchRadius</code> props at
construction. Write updated words between submissions to the same compiled graph. Kernel,
polynomial degree, sample index, capacities and view shapes are chosen at construction. Destroy
the compiled graph before destroying the parameter buffer.</p>
<p>The view contains exactly three packed float32 rows in <code>[epsilon, smoothing, searchRadius]</code> order.
Epsilon defaults to 1 and smoothing defaults to 0. An omitted or infinite radius packs the same
finite unbounded-search sentinel as the scalar path. The radius is inclusive in native planar
units. The packer requires epsilon and any explicit finite radius to lie in the positive float32
range, from 2⁻¹⁴⁹ through the largest finite float32. It rejects <code>null</code> for the radius. Smoothing
must lie between zero and the largest finite float32. Subnormal settings are accepted at upload
and can flush to zero during device arithmetic. A <code>sampleSmoothing</code> view supplies the diagonal
per sample. The packed smoothing word still has to be valid. The <code>parameters</code> view adds one storage
binding. Combining it with CSR candidates and <code>sampleSmoothing</code> requires nine storage bindings.</p>
<p>Raw invalid words, including zero epsilon or radius and a raw infinite radius, publish status 1
and <code>[NaN, 0, 0, 0]</code> unless candidate loss takes precedence. Clearing the loss flag while the
settings are invalid restores that invalid-input result on the next submission. A later valid
upload lets the same graph attempt the solve with the new settings.</p>
<p>{/* parameters: GPULocalRBF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulocalrbf-parameters"><code>GPULocalRBF</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalRBF</code>.</p>
<ul>
<li>Packer: <code>getGPULocalRBFParameterValues(settings?)</code>, writes <code>GPU_LOCAL_RBF_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULocalRBFParameterValues</code>:</p>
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
<td>Positive multiplier of radial distance. Defaults to 1.</td>
</tr>
<tr>
<td><code>smoothing</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative diagonal regularizer. Defaults to 0. Per-sample smoothing takes precedence.</td>
</tr>
<tr>
<td><code>searchRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Positive radius in native planar units. Omit it or supply Infinity for an unbounded search.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuglobalrbf-global-radial-basis-interpolation">GPUGlobalRBF: global radial-basis interpolation</h2>
<p>Use <code>graph.add(new GPUGlobalRBF(props))</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to fit one planar scalar model. The GPU
assembles the dense kernel matrix in CSR form and uses the published <code>GPUJacobiPCG</code> to solve
<code>(K + smoothing I) coefficients = values</code>. Every submission starts with zero coefficients.
Queries evaluate the fitted basis sum. Gaussian, inverse multiquadric and inverse quadratic
multiply Euclidean distance by <code>epsilon</code> and use a polynomial-free model.</p>
<p>Pass packed <code>positions</code> and <code>queries</code> as <code>float32x2</code> graph views. <code>values</code> (<code>float32</code>) and the
optional <code>mask</code> (<code>uint32</code>) match the sample count. A zero mask or a nonfinite position or
observation excludes that sample. Caller-owned <code>output.values</code> (<code>float32</code>) and <code>output.validity</code>
(<code>uint32</code>) cover the query count. The operation leaves any extra rows untouched. A nonfinite
query or an unavailable prediction writes NaN and validity zero.</p>
<p>Pack <code>[epsilon, smoothing]</code> using <code>getGPUGlobalRBFParameterValues</code> and pass the imported
<code>GPUParameterBuffer</code> view as <code>parameters</code>. Buffer contents may change per submission.
<code>epsilon</code> defaults to 1 and must be at least 2⁻¹²⁶. <code>smoothing</code> is nonnegative and defaults
to zero. Unregularized interpolation needs distinct usable sites and a well-conditioned
float32 system. Positive smoothing adds diagonal regularization. The kernel defaults to
Gaussian. The kernel, row counts, port layout, <code>maximumIterations</code> (1–128, default 64)
and <code>toleranceSquared</code> (default 1e-12) are set at construction.</p>
<p>All four <code>output.status</code> views are one-row <code>uint32</code>.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>code</code></td>
<td>0 for a usable fit, including iteration exhaustion. 1 for no usable samples. 2 for invalid live parameters. 3 for solver breakdown or a nonfinite residual.</td>
</tr>
<tr>
<td><code>complete</code>, <code>converged</code></td>
<td>For code 0, both are 1 if PCG's recursively updated squared residual met the stopping threshold. A residual independently recomputed from stored coefficients can differ.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>1 for a usable fit that exhausted its budget. Predictions use the last iterate.</td>
</tr>
</tbody>
</table>
<p>Nonzero codes clear all three flags and withhold predictions. Query validity is independent of
convergence. With an inverse kernel, a basis term that rounds to zero against any usable center
invalidates that query, even if multiplying the exact term by its coefficient could yield a
representable result. Inverse-kernel entries of the training matrix can round to zero at extreme
separations. Fit status refers to the assembled float32 system.</p>
<p>The fit accepts 1–1,024 allocated sample rows and uses quadratic scratch, including up to 4 MiB
each for CSR values and column indices. Prediction evaluates up to one basis per sample per query.
Device storage binding limits apply to the input, output and scratch views.</p>
<p>{/* lens:GPUGlobalRBF */}</p>
<p>{/* parameters: GPUGlobalRBF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuglobalrbf-parameters"><code>GPUGlobalRBF</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGlobalRBF</code>.</p>
<ul>
<li>Packer: <code>getGPUGlobalRBFParameterValues(options?, id?)</code>, writes <code>GPU_GLOBAL_RBF_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>id</code> (<code>string</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGlobalRBFParameterValues</code>:</p>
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
<td>Multiplier of native planar separation. Default 1.</td>
</tr>
<tr>
<td><code>smoothing</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative diagonal regularizer for every usable sample. Default 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuglobalkriging-indexed-global-covariance-kriging">GPUGlobalKriging: indexed global covariance kriging</h2>
<p>Use <code>graph.add(new GPUGlobalKriging(props))</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to predict latent point values at independent
planar queries with a supplied or fitted constant mean.</p>
<table>
<thead>
<tr>
<th>Port or setting</th>
<th>Packed format and size</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x2</code>, 1–2,048 sample rows</td>
</tr>
<tr>
<td><code>observations</code></td>
<td><code>float32x2</code>, one <code>[value, independent observation-error variance]</code> per sample</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional <code>uint32</code>, one per sample. Nonzero includes the row if its inputs are finite and its error variance is nonnegative.</td>
</tr>
<tr>
<td><code>queries</code></td>
<td><code>float32x2</code>, 0–4,096 native planar points</td>
</tr>
<tr>
<td><code>meanMode</code></td>
<td>Optional constructor setting. <code>'known'</code> is the default. <code>'ordinary'</code> fits an unknown constant mean.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Optional <code>float32</code> view with exactly eight words from <code>getGPUGlobalKrigingParameterValues</code>. Supply this view alone or supply <code>covariance</code> and, in known mode, optional <code>mean</code>.</td>
</tr>
<tr>
<td><code>output.values</code>, <code>output.validity</code></td>
<td><code>float32</code> and <code>uint32</code>. Both cover the query count. The contributor writes the query-length prefix.</td>
</tr>
<tr>
<td><code>output.residualSquared</code></td>
<td>One <code>float32</code> with the audited squared residual, or NaN on failure</td>
</tr>
<tr>
<td><code>output.mean</code></td>
<td>Optional one-row <code>float32</code> fitted mean in ordinary mode, including usable last iterates. The view receives NaN on failure.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>One <code>uint32</code> row each for <code>code</code>, <code>complete</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>candidateOverflow</code></td>
</tr>
</tbody>
</table>
<p>Allocate output buffers separately from input buffers. Publication passes can write logically
disjoint views that share a buffer. Output views used in the same pass also need disjoint aligned
binding ranges. All views belong to the target graph. A zero-query submission can use empty
query, prediction and validity views at the ends of their backing buffers.</p>
<p>For Euclidean distance <code>h</code> and range <code>r</code>, the spherical covariance is
<code>sill * (1 - h/r)^2 * (1 + h/(2r))</code> for <code>h &#x3C; r</code> and zero at and beyond <code>r</code>.
The process nugget contributes covariance at coincident coordinates, including between distinct
observations. Independent observation error contributes only to the corresponding training
diagonal.</p>
<p>Grid radius joins build the training and prediction support. A small float32 radius margin
keeps borderline candidates eligible for covariance evaluation. Omitted entries have zero
covariance in the supported model. <code>samplePairCapacity</code> and <code>queryPairCapacity</code> each accept
1–131,072 directed candidates. The training diagonal has separate slots. A cutoff candidate can
take a slot even when its covariance is zero. Either relation overflowing sets <code>candidateOverflow</code>
and withholds the fit. Device dispatch and binding limits apply.</p>
<p>Included sample coordinates must lie in <code>[-2^60, 2^60]</code> per axis. The covariance range lies
in <code>[2^-32, 2^60]</code> in native planar units. Sill and nugget are nonnegative and their float32 sum
must be normal and finite. Nugget defaults to zero. Use a caller-owned
<code>GPUParameterBuffer&#x3C;'float32'></code> to update covariance and, in known mode, the supplied mean
between submissions. Positions, observations, queries and mask contents can also change.
The mode, port shapes and presence, spatial context, capacities, iteration count and tolerance
are fixed at construction.</p>
<p><code>maximumIterations</code> accepts 1–128 per solve and defaults to 64. <code>toleranceSquared</code> is an
absolute squared residual budget and defaults to <code>1e-12</code>. The constructor rejects budgets that
round to float32 values in <code>[2^63, 1e21)</code> because the installed PCG encoder emits these values
as out-of-range WGSL integer literals. After a usable fit, finite queries outside support return
the route’s constant mean. Nonfinite queries and nonfinite predictions write NaN and validity 0.</p>
<h3 id="known-mean">Known mean</h3>
<p>The supplied mean <code>m</code> defaults to zero. The solver uses <code>GPUJacobiPCG</code> to solve <code>A α = y - m</code>
over admitted samples and predicts <code>m + C(query, samples) α</code>. With complete support,
<code>complete</code> and <code>converged</code> are 1 when the recursive residual and the independently recomputed
float32 <code>||y - m - Aα||²</code> both meet the budget. <code>output.residualSquared</code> reports the recomputed
value for a usable fit. An exhausted recursive solve (code 0) or a failed residual verification
(code 5) can publish the last iterate.</p>
<h3 id="ordinary-mean">Ordinary mean</h3>
<p>Set <code>meanMode: 'ordinary'</code> and omit the scalar <code>mean</code> prop. Supply <code>covariance</code> or use the existing
eight-word packed <code>parameters</code> view, whose mean word is ignored in this mode. Supply
<code>output.mean</code> to receive the fitted constant even when <code>queries.length</code> is zero.</p>
<p>Let <code>A</code> be the indexed training covariance with independent observation errors on its diagonal,
<code>y</code> the admitted observations and <code>u</code> the indicator of those same samples. The reference <code>r</code>
is the admitted value with the smallest absolute magnitude, with a preference for the nonnegative
value on ties. Published <code>GPUJacobiPCG</code> solves <code>A x = y - r u</code> and <code>A v = u</code>. Each solve has its
own iteration and residual budget. The mean correction is <code>d = (uᵀ x) / (uᵀ v)</code>, the fitted mean is
<code>m = r + d</code> and the prediction is <code>m + C(query, samples) (x - d v)</code>.</p>
<p>For a usable result, <code>output.residualSquared</code> is the maximum of the two independently recomputed
squared solve residuals and the assembled fit residual. The assembled residual adds the sum of
squared differences between admitted observations and rounded training predictions to
<code>(sum(x - d v) / (uᵀ v))²</code>, using the actual adjusted coefficients. <code>complete</code> and <code>converged</code>
are 1 only when support is complete, both recursive residuals meet the budget and all three
audits pass. For a usable fit or a denominator refusal, <code>iterationLimitReached</code> is 1 when either
recursive solve exhausts its budget.</p>
<h3 id="fit-status">Fit status</h3>
<table>
<thead>
<tr>
<th>Code</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>In ordinary mode both solves and the assembled fit passed. In known mode a finite solve can publish the last iterate after exhaustion, with <code>iterationLimitReached</code> set.</td>
</tr>
<tr>
<td>1</td>
<td>No usable observations.</td>
</tr>
<tr>
<td>2</td>
<td>Invalid model buffer, included coordinate outside the numeric domain or nonrepresentable centered value or diagonal.</td>
</tr>
<tr>
<td>3</td>
<td>PCG breakdown or invalid residual. Duplicate noiseless observations can cause breakdown. In ordinary mode a nonfinite mean or adjusted coefficient also triggers this code.</td>
</tr>
<tr>
<td>4</td>
<td>Capacity loss in the indexed support.</td>
</tr>
<tr>
<td>5</td>
<td>Known mode only. The recursive residual met the budget and the recomputed residual exceeded it. The last iterate is available with the convergence and <code>iterationLimitReached</code> flags cleared.</td>
</tr>
<tr>
<td>6</td>
<td>Known mode only. Float32 centering absorbs a nonzero observation or introduces a detected error larger than <code>2^-20</code> times its magnitude.</td>
</tr>
<tr>
<td>7</td>
<td>Positive observation-error variance rounds away from the float32 training diagonal. This code takes precedence over centering loss.</td>
</tr>
<tr>
<td>8</td>
<td>Ordinary mode only. The mean denominator <code>uᵀ v</code> is nonpositive or nonfinite. A large tolerance can leave the indicator solve at its initial zero vector.</td>
</tr>
<tr>
<td>9</td>
<td>Ordinary mode only. A usable last iterate is published when a recursive residual or an audit exceeds the budget.</td>
</tr>
<tr>
<td>10</td>
<td>Ordinary mode only. Detected precision loss in centering, the numerator or the assembled fit.</td>
</tr>
</tbody>
</table>
<p>Codes 1–4, 6–8 and 10 write NaN for predictions, residual and any fitted mean, with prediction
validity 0. The independent <code>candidateOverflow</code> flag can report capacity loss alongside a separate
input refusal. The outputs describe latent point predictions. Predictive uncertainty and other
covariance models remain open.</p>
<p>In ordinary mode, centering reports code 10 for a nonfinite contrast, absorption of either nonzero
operand, or detected error larger than <code>2^-20</code> times the smaller operand’s magnitude. A nonfinite
numerator or magnitude sum also reports code 10. If the numerator magnitude is at most <code>2^-20</code>
times the sum of absolute observation-solution coefficients and that threshold divided by <code>uᵀ v</code>
exceeds <code>sqrt(toleranceSquared)</code>, a GPU-gated signed 96-bit fixed-point sum checks for exact zero.
The fit uses a zero numerator if the integer sum is zero and every term is exactly representable
in the selected unit. The constrained audit still applies. Code 10 also reports an over-budget
assembled residual when both recursive solves met tolerance and both audited solve residuals are zero.</p>
<p>{/* lens:GPUGlobalKriging */}</p>
<p>{/* parameters: GPUGlobalKriging generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuglobalkriging-parameters"><code>GPUGlobalKriging</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGlobalKriging</code>.</p>
<ul>
<li>Packer: <code>getGPUGlobalKrigingParameterValues({covariance, mean = 0}, id?)</code>, writes <code>GPU_GLOBAL_KRIGING_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>id</code> (<code>string</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGlobalKrigingParameterValues</code>:</p>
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
<td><code>covariance</code></td>
<td><code>GPUGlobalKrigingCovariance</code></td>
<td>-</td>
</tr>
<tr>
<td><code>mean</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuconditionalgaussiansimulation-conditional-gaussian-simulation">GPUConditionalGaussianSimulation: conditional Gaussian simulation</h2>
<p><code>GPUConditionalGaussianSimulation</code> uses the same covariance and observation row format, ignoring the variable-index lane, and rejects <code>model: 'matern'</code>: its dense Cholesky has no pivot ratio check, and Matérn is validated only for local kriging. It conditions a joint Gaussian field with a supplied known <code>mean</code>. Up to 128 observations and 128 query sites retain the four-node cooperative path. Larger domains use 16-row blocked Cholesky: a small diagonal factor, parallel panel solves, and 16×16 tiled trailing updates synchronize through GPU dispatch boundaries. Blocked forward solves and parallel query moments prepare a shared conditional factor, then tiled multiplication generates all realizations. There is no CPU solve or readback. By default each encoding repeats preparation. The supported capacity is 4096 observation and query rows combined, counting masked input slots. The factor requires <code>4 * (2 + N² + 5N)</code> bytes for combined capacity <code>N</code> (about 64 MiB at 4096), and blocked draws add <code>4 * queryCount * replicateCount</code> bytes of temporary normal samples. Both must fit an individual device storage binding. Use smaller explicit replicate batches to reduce draw storage; the joint site domain must remain intact. This is still a dense cubic-work, quadratic-storage method, not a large-raster approximation. Query covariance may be semidefinite, so exact observed query sites can have zero variance. Singular observation covariance fails; masks may omit all observations, producing an unconditional joint field.</p>
<p><code>values</code> is replicate-major. <code>moments: float32x2</code> holds each query's conditional mean and variance. <code>status</code> has one row per replicate: 0 success, 1 invalid input, 2 numerical failure. <code>seed</code> and <code>replicateOffset</code> identify independent Philox streams, so explicit batches preserve replicate identities. Box–Muller uses f32 transcendental functions: compare reproducibility on the same backend and distributional moments across implementations. Blocking preserves the covariance model and observation-error handling, without silently adding jitter; changed floating-point evaluation order need not reproduce older draw bits. Exact-hit and repeated query sites retain semidefinite support. Splitting query sites into separate calls creates separate joint fields and does not preserve cross-call covariance. Conditioning, loading factors and random normals remain GPU-resident.</p>
<h3 id="gpuconditionalgaussiansimulationoperation-and-cpuconditionalgaussiansimulationoperation">GPUConditionalGaussianSimulationOperation and CPUConditionalGaussianSimulationOperation</h3>
<p><code>GPUConditionalGaussianSimulationOperation</code> names graph values in place of the producer's views;
<code>observationCount</code> and <code>queryCount</code> declare their exact lengths. Both CPU execution and GPU lowering reject resolved input lengths that disagree with these counts, preserving the advertised replicate stride. Inputs are <code>positions: float32x2</code>,
<code>observations: float32x4</code>, and <code>queries: float32x2</code>. Outputs name <code>values: float32</code>
(query count times replicate count, replicate-major), <code>moments: float32x2</code> (one per query), and
<code>status: uint32</code> (one per replicate), with the conventions above. The graph compiler lowers the
GPU form directly. <code>CPUConditionalGaussianSimulationOperation</code> uses the same
ports; <code>computeConditionalGaussianSimulationOnCPU</code> accepts typed arrays directly. The CPU twin's
binary64 conditioning and random-number arithmetic can give different draw bits; compare moments
and statuses. See <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation forms and CPU twins</a>.</p>
<h3 id="reusing-preparation">Reusing preparation</h3>
<p>For repeated draw batches, construct <code>GPUConditionalGaussianSimulation</code> with <code>reusePreparation: true</code>. Add the producer to one graph, compile it, and reuse the compiled graph across submissions. After submitting a batch, call <code>simulation.setDrawParameters({replicateOffset: nextOffset, replicateCount: nextCount})</code> before encoding the next one. Both operation forms prepare the simulation on each run.</p>
<p>The constructor's <code>replicateCount</code> becomes the maximum mutable batch size. The producer owns persistent factor, moment, control and validity buffers: 17,980 bytes at 32+32 or 268,348 bytes at 128+128, excluding caller inputs and outputs. The blocked path uses GPU-written indirect dispatch gates to skip factor and moment workgroups when their retained generations are current. It can be added to one graph once. Destroy compiled graphs before calling the producer's <code>destroy()</code>; input and output buffers remain caller-owned.</p>
<table>
<thead>
<tr>
<th>Update</th>
<th>Required operation</th>
</tr>
</thead>
<tbody>
<tr>
<td>Seed or replicate range</td>
<td><code>setDrawParameters({seed?, replicateOffset?, replicateCount?})</code>; factor and moments are reused</td>
</tr>
<tr>
<td>Observation values</td>
<td>Write the observation buffer, then call <code>invalidateObservations()</code>; validation and conditional moments refresh</td>
</tr>
<tr>
<td>Known mean</td>
<td><code>setMean(mean)</code>; the mean must be finite in f32 and conditional moments refresh</td>
</tr>
<tr>
<td>Positions, queries, validity flags or measurement errors</td>
<td>Write inputs, then call <code>invalidatePreparation()</code></td>
</tr>
<tr>
<td>Compile-time covariance (<code>covariance</code>) or view shapes</td>
<td>Create a new producer and graph specialization</td>
</tr>
</tbody>
</table>
<p>Simulation covariance is captured at construction: changing it requires a new simulation and graph. <code>invalidatePreparation()</code> refreshes geometry and errors using that captured covariance; mutable covariance buffers belong to local kriging, described at that operation above.</p>
<p>Input writes do not trigger automatic invalidation. Observation invalidation also checks compacted geometry and error variances and rebuilds if they differ, but callers should use full invalidation for geometry changes. Failed validation never draws from stale moments; invalid inputs and recovery retain the default status contract. Reuse validity is committed by GPU execution, so discarding an encoded command buffer does not mark unbuilt state valid.</p>
<p>The setters enqueue buffer writes. Submit preceding encodings before changing their controls, just as with other mutable input buffers; encoding alone does not snapshot parameter values. Application code still owns command encoding, submission and completion. <code>replicateCount</code> must be at least one and at most the constructor capacity, and the last replicate identity must fit uint32. Rows beyond the active batch prefix are cleared to NaN with status 1. Only the active prefix belongs to the requested batch; moments remain one row per query.</p>
<p>If node generation fails (for example, a retained allocation fails), newly acquired buffers are released and preparation statistics remain unpublished. After node generation returns, the public graph API can still reject insertion (for example, a duplicate node ID) and does not notify the producer. In that case its retained buffers and statistics remain owned until you call <code>producer.destroy()</code>. On <strong>any</strong> failed <code>graph.add(producer)</code>, call <code>producer.destroy()</code> and discard the failed graph before rebuilding the graph, imports and producer. Imported IDs and partially inserted nodes cannot be rolled back by this contributor.</p>
<p>After node generation, <code>preparationStatistics</code> exposes a <code>uint32x2</code> view containing actual GPU factorization and moment-solve attempt counts. It is undefined before node generation and after destruction; its presence does not certify that graph insertion succeeded. Counts are diagnostic, accumulate across executions and use uint32 arithmetic; they are not timing measurements or cache-validity tokens.</p>
<h2 id="gpunaturalneighbor-natural-neighbors">GPUNaturalNeighbor: natural neighbors</h2>
<p><code>GPUNaturalNeighbor</code> computes actual Sibson coordinates: it builds the inserted query's Voronoi cell, intersects it with each original sample Voronoi cell, and normalizes the stolen areas. A nearest-triangle method does not provide the same interpolation. Without a topology input, the direct path scans a bounded local site set. With <code>triangles: uint32</code>, each six-word triangle stores <code>[a,b,c,neighborAB,neighborBC,neighborCA]</code>, using <code>0xffffffff</code> at hull edges. <code>queryTriangles</code> supplies a containing triangle per query, or <code>0xffffffff</code> for outside-hull invalidity. The GPU traverses intersected circumcircles and gathers a bounded cavity (<code>maximumNeighborCount</code>, default 32, maximum 64; at most 4× that many inspected triangles), then computes the same stolen areas. Input triangles must be a valid Delaunay triangulation with unique sites and reciprocal adjacency. Site count may reach 2²⁴, subject to GPU buffer limits; no global pair scan occurs in indexed mode. Topology construction and seed location remain explicit caller operations.</p>
<p>Successful <code>output.values</code> is <code>[prediction, inserted cell area, weight sum, contributing count]</code>. Optional query-major <code>weights</code> is scalar in original sample order for the direct path. Indexed mode uses <code>float32x2</code> rows <code>[sampleIndex, weight]</code> in cavity discovery order, with <code>maximumNeighborCount</code> slots per query; unused rows are <code>[-1,0]</code>. The 2²⁴ site cap preserves exact integer indices in these f32 diagnostic rows. Weights are nonnegative, sum to one and reproduce affine fields within f32 geometry tolerances. Sample hits reproduce the sample; multiple samples exactly at the query average. The direct path reports duplicate sites elsewhere or globally collinear samples as status 2; indexed mode requires duplicate-free Delaunay topology. Hull-edge queries use the limiting interpolation between the closest bracketing edge samples; outside-hull queries return status 1. Exhausted cavity, traversal, or polygon capacity returns status 3 without a successful partial estimate. Geometry uses query-centered coordinates scaled by the maximum sample distance, with explicit f32 tolerances; extremely thin configurations may be rejected rather than assigned unreliable weights.</p>
<h2 id="gputingrid">GPUTINGrid</h2>
<p>Import <code>GPUTINGrid</code> and <code>getGPUTINGridParameterValues</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Add the <code>GPUDelaunayTessellation</code> producer
before the gridder on the same command graph. Pass its ungrouped <code>triangulation</code> output,
the original packed <code>positions: float32x2</code> and one packed <code>values: float32</code> scalar per original
point row. The tessellator's first row owns each coincident site. The gridder reads only the
live triangle prefix in <code>triangulation.status.count</code>. It requires <code>count</code>, <code>requiredCount</code>,
<code>overflow</code> and at least one of <code>invalidCount</code>, <code>converged</code> or an equivalent producer's
<code>complete</code> certificate. Any supplied loss fields also participate in source certification.</p>
<p>Keep grid metadata and source positions in the same original planar frame.
<code>getGPUTINGridParameterValues(grid)</code> packs the affine into a caller-owned eight-word
<code>float32</code> parameter view. Area pixels sample at half-cell offsets on both axes. Point pixels
sample at integer pixel coordinates. The affine controls row direction, rotation and shear.
Grid dimensions, pixel interpretation, view identities and status port presence are fixed at
construction. The graph can replay with updated positions, scalars, live topology, status and
packed affine. If the affine changes, supply matching raster metadata to downstream consumers.</p>
<p>The GPU builds a Morton-ordered BVH over usable counter-clockwise triangles. Adjacent float32
coordinates enclose inexact affine centers for BVH pruning. At the leaf, edge determinants use
the exact packed float32 affine terms before positive areas narrow to float32 for barycentric
weights. Exact zero includes hull and shared-edge cells. Exact vertex hits copy the source value.
Other cells interpolate from vertices with positive weights. Coordinates and packed affine
coefficients must be normal float32 or zero. The affine edge accumulator supports a 180-bit
product exponent span. Unsupported spans, positive areas outside the normal float32 range or
height normalization that would scale a participating nonzero value below that range can leave
cells unresolved.</p>
<p>Provide exact-length row-major <code>output.values: float32</code> and <code>output.validity: uint32</code>, plus four
distinct scalar uint32 status buffers. Keep these six destinations in separate buffers, disjoint
from the inputs. An uncovered or unresolved cell has NaN and validity zero. <code>invalidCount</code> counts
unusable live triangles, including out-of-range indices, clockwise or degenerate faces,
unsupported coordinates or determinants, and nonfinite source scalars. A rejected face can leave
a hole. <code>unresolvedCount</code> counts cells with unresolved classification or interpolation. An
invalid replay affine marks every cell unresolved. <code>inputIncomplete</code>
reports upstream loss and withholds the dependent samples. A certified empty TIN and ordinary
hull exterior can have <code>complete = 1</code>. Check <code>complete</code> before consuming the whole band.</p>
<p><code>gridder.band</code> borrows values and validity as a <code>GPURasterBufferBand&#x3C;'float32'></code> for contour and
point-cloud surface workflows. The gridder accepts at most 1,048,576 point rows, 65,536 triangle
slots and 4,194,304 raster cells. At the cell cap the 16-byte candidate allocation uses 64 MiB.
A cell can visit at most 131,071 BVH nodes. Device buffer and binding limits still apply.
Constrained breaklines and large-domain paging remain open.</p>
<h3 id="gputingridoperation"><code>GPUTINGridOperation</code></h3>
<p>Import <code>GPUTINGridOperation</code> from the same entry point. <code>TinGridOperationProps</code> names the same
input and output graph values. The operation binds <code>triangulation.status.complete</code> internally as
<code>sourceComplete</code>, leaving the output <code>complete</code> port distinct. The operation accepts ungrouped
descriptors only and uses caller-supplied grid metadata.</p>
<p>The fixtures cover an analytic plane and a piecewise linear crease on an unambiguous TIN, shared
edges, duplicate sites, hull exterior and unusable triangles. The standalone SciPy oracle uses
<code>LinearNDInterpolator</code> after deduplicating in original row order and checking the topology.</p>
<p>{/* lens:GPUTINGrid */}</p>
<p>{/* parameters: GPUTINGrid generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputingrid-parameters"><code>GPUTINGrid</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTINGrid</code>.</p>
<ul>
<li>Packer: <code>getGPUTINGridParameterValues(grid)</code>, writes <code>GPU_TIN_GRID_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTINGridParameterValues</code>:</p>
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
<td><code>width</code></td>
<td><code>number</code></td>
<td>Number of pixel columns.</td>
</tr>
<tr>
<td><code>height</code></td>
<td><code>number</code></td>
<td>Number of pixel rows.</td>
</tr>
<tr>
<td><code>affine</code></td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td><code>[a, b, c, d, e, f]</code> in grid world units; no CRS transformation is implied.</td>
</tr>
<tr>
<td><code>pixelInterpretation</code></td>
<td><code>'area' | 'point'</code></td>
<td>Area pixels use corner coordinates; point pixels use center coordinates.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="vecchia-likelihood-and-fisher-operation-forms">Vecchia likelihood and Fisher operation forms</h2>
<p><code>GPUVecchiaLogLikelihoodOperation</code>, <code>GPUVecchiaSpaceTimeLogLikelihoodOperation</code>, and
<code>GPUVecchiaFisherScoringOperation</code> are the graph operation forms of the correspondingly named
producers. Each names <code>positions: float32x2</code>, <code>observations: float32x4</code>, CSR
<code>neighborhoodOffsets: uint32</code> / <code>neighborhoods: uint32</code>, and runtime <code>parameters: float32</code> inputs;
<code>rowCount</code> and <code>neighborCount</code> specialize the graph. The space-time form also names <code>times: float32</code>
and declares <code>temporalContext</code>. Float observation validity uses the strictly positive comparison
above. The graph compiler lowers these GPU forms directly.</p>
<p>The spatial and space-time likelihood forms name <code>conditionals: float32x4</code>
(prediction, latent variance, pivot ratio, retained count), <code>conditionalStatus: uint32</code>,
<code>siteTerms: float32</code>, <code>siteStatus: uint32</code>, <code>logLikelihood: float32</code> (high/low pair), and
<code>status: uint32</code> (failed, excluded, used site counts). The Fisher form names <code>siteTerms: float32</code>
(ten cells per site: likelihood, three log-parameter scores, six upper-triangular information cells),
<code>siteStatus: uint32</code>, <code>totals: float32</code> (twenty high/low words), and the same three count words in
<code>status</code>. Decode totals with <code>getVecchiaLogLikelihoodResult</code> or <code>getVecchiaFisherEvaluation</code>.
<code>CPUVecchiaLogLikelihoodOperation</code>, <code>CPUVecchiaSpaceTimeLogLikelihoodOperation</code>, and
<code>CPUVecchiaFisherScoringOperation</code> expose the same named ports on CPU. Their direct helpers are
<code>computeVecchiaLogLikelihoodOnCPU</code>, <code>computeVecchiaSpaceTimeLogLikelihoodOnCPU</code>, and
<code>computeVecchiaFisherScoringOnCPU</code>. CPU twins currently consume all usable CSR slots; GPU Fisher and GPU space-time likelihood
retain the first <code>neighborCount</code> usable CSR entries, skipping padding, out-of-range IDs and unusable observations without consuming capacity. GPU spatial likelihood retains the nearest
<code>neighborCount</code> usable entries. Keep supplied rows within capacity for parity. See the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood">Vecchia reference</a> for covariance packing, conditioning and status details,
and <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation forms and CPU twins</a> for graph lowering.</p>
<p><code>fitVecchiaCovarianceFisherScoring</code> returns <code>stopReason</code>: <code>converged</code>, <code>iteration-limit</code>,
<code>initial-failure</code>, or <code>line-search-stall</code>. The existing booleans keep their meanings. <code>iterationCount</code>
and <code>history.length</code> count accepted steps; immediate convergence and a first-step stall have empty
history. A stall preserves the last accepted covariance and likelihood. Disabling <code>fitNugget</code>, or
starting at zero, fixes the requested nugget, while the effective nugget still respects the model's
floor. At a sill-dependent Matérn floor its score and information carry into the sill direction. An estimated nugget pinned to that floor follows it for both upward and downward sill proposals. At a fixed positive nugget equal to the floor, convergence checks the feasible one-sided directions separately. Zero-score, zero-information coordinates such as range in a marginal-only fit stay fixed; an unusable information solve retains <code>stopReason: 'line-search-stall'</code> and reports
<code>stallReason: 'direction-failure'</code> without attempting a line search or evaluating a nonfinite
proposal. An attempted line search with no acceptable step instead reports
<code>stallReason: 'line-search-rejected'</code>. Both retain the last usable covariance and likelihood,
including the initial fit when no step was accepted.</p>
<p><code>maximizeVecchiaLogLikelihood</code> caps objective callbacks at <code>maximumEvaluations</code>, a positive safe
integer that defaults to 200. A budget of 1 evaluates only the starting point. The convergence
check runs after a complete simplex even when its final evaluation uses the last callback. If the
budget runs out before convergence, the fit returns the best completed evaluation and sets
<code>iterationLimitReached</code>.</p>
<p><code>buildVecchiaConditioningSets</code>, <code>buildVecchiaPredictionNeighborhoods</code>, and
<code>getVecchiaMaxMinOrdering</code> use scaled comparisons when squared distances fall outside the normal
float64 range. Space-time conditioning includes the scaled time difference in the same metric.
At equal distance, conditioning prefers the earlier row in the supplied Vecchia order.
Prediction and max-min ordering prefer the lower input row ID.</p>
<h2 id="verification-and-limits">Verification and limits</h2>
<p>The original numerical suite <code>interpolation-coverage.spec.ts</code> uses pinned NumPy covariance-system fixtures, SciPy <code>RBFInterpolator</code>, Shapely/GEOS Voronoi intersection areas, analytic conditional moments and a 4096-replicate ensemble covariance check. <code>test/oracles/interpolation-coverage.py</code> regenerates independent fixtures with NumPy 2.2.6, SciPy 1.15.3 and Shapely 2.1.2. Tests also cover rank failure, hull edges, exact hits, outside-hull invalidity, forced geometric capacity, and all existing variogram weighting conventions. Node tests parse all mode kernels and enforce the default eight-storage-binding budget.</p>
<p>A native Apple WebGPU/Metal 3 run on October 23, 2026 validated ten small/bounded larger benchmark cases with unchanged and changed input buffers. At the larger shapes, warm encode/submit/queue-completion medians were 0.9 ms for 16-neighbor kriging over 128 queries with 16 support points, 0.7 ms for 16-neighbor RBF over 128 queries, 2.9 ms for 32-sample Sibson over 128 queries, and 3.9 ms for 128 conditional realizations of 16 sites given 16 observations. The original serial three-model variogram fit used 52.1 ms at 256 bins (51.8–117.4 ms over five samples). These historical results predate cooperative fitting and simulation factorization.</p>
<p>The <a href="https://github.com/visgl/luma.gl/blob/master/modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/interpolation-performance-README.md">benchmark procedure and measured phases</a> and raw measurement artifact separate host compile, upload, first execution, warm samples, result readback, updates, caller storage and graph transient bytes. These are device-specific observations, not latency guarantees or GPU-only timestamps. The device exposed expanded limits; a separate static audit passed the default eight-binding and shader-memory budgets at maximum supported options. Original run source identifiers were omitted; extraction-time hashes carry an explicit provenance limitation.</p>
<p>These earlier measurements cover the first bounded implementation. The expanded indexed and shared-factor paths are measured below. No general throughput advantage is asserted. Applications should measure their own graph preparation, upload, execution and optional readback before choosing these contributors for a workload.</p>
<h2 id="direct-reference-parity-and-expanded-scaling">Direct reference parity and expanded scaling</h2>
<p><code>interpolation-advanced.spec.ts</code> adds pinned GSTools 1.7.0 and PyKrige 1.7.3 mode-by-mode prediction/variance fixtures, SciPy 1.15.3 eight-kernel quadratic RBF fixtures, CGAL 6.0.1 natural-neighbor coordinates and linear interpolation, and gstat 2.1-6 weighted block and three-variable/two-structure LMC predictions. The committed <code>test/oracles/interpolation-advanced.py</code>, <code>interpolation-cgal.cpp</code>, and <code>interpolation-gstat.R</code> regenerate these references. CGAL and R dependencies are offline reference tools, not bundled runtime dependencies. GSTools effective ranges are converted explicitly (<code>len_scale = range/3</code> for exponential); gstat Gaussian uses <code>range/√3</code>. Arbitrary eight-column designs also use independent NumPy constrained solves.</p>
<p>The simulation comparison checks GSTools conditional means/variances and marginal conditioned-field moments, and gstat sequential conditional simulation for full joint covariance. GSTools 1.7 <code>CondSRF</code> pointwise rescales an unconditional random field by kriging variance, which generally gives a different off-diagonal covariance from exact joint Gaussian conditioning; this implementation does not claim joint distribution equality with that approximation. Seeded sequences are checked for this backend, while independent-library ensembles are compared statistically.</p>
<p>Expanded benchmarks include resident grid/CSR RBF at 1,024 and 16,384 samples, indexed Sibson at 1,024/16,384/65,536 sites, and shared-factor simulation at 32+32 and 128+128 observations/sites. They measure compile, upload, first/warm/updated execution, readback and transient storage separately. A repeated-fit comparison measures resident fitting against actual empirical-bin readback, CPU fitting, parameter upload and queue completion at 20/256 bins. These are observed workload comparisons, not a general GPU speedup claim.</p>
<p>On the same native Apple WebGPU/Metal device, the October 23 expanded run recorded these historical warm encode/submit/queue-completion medians (five samples, output readback excluded):</p>
<table>
<thead>
<tr>
<th>Workload</th>
<th>Shape</th>
<th align="right">Median</th>
<th align="right">Graph transient bytes</th>
</tr>
</thead>
<tbody>
<tr>
<td>Indexed Sibson</td>
<td>1,024 / 16,384 / 65,536 sites, 128 queries</td>
<td align="right">0.3 / 0.3 / 0.4 ms</td>
<td align="right">0</td>
</tr>
<tr>
<td>Resident grid + CSR RBF</td>
<td>1,024 / 16,384 sites, 128 queries, 32 neighbors</td>
<td align="right">5.6 / 6.9 ms</td>
<td align="right">76,356 / 420,424</td>
</tr>
<tr>
<td>Joint simulation</td>
<td>32+32 / 128+128 observations+queries, 128 realizations</td>
<td align="right">5.1 / 146.2 ms</td>
<td align="right">17,672 / 267,272</td>
</tr>
<tr>
<td>Three-model resident fit</td>
<td>20 / 256 bins</td>
<td align="right">4.3 / 51.3 ms</td>
<td align="right">0</td>
</tr>
<tr>
<td>Actual CPU fit round trip</td>
<td>Same bins, including readback and parameter reupload</td>
<td align="right">1.3 / 3.2 ms</td>
<td align="right">Caller buffers only</td>
</tr>
</tbody>
</table>
<p>At that checkpoint, the CPU fit round trip was faster than the serial GPU fit. Later cooperative refinement records 0.7 ms warm at 256 bins in three sessions and 0.7 ms for changed-input GPU execution versus 2.3–2.5 ms CPU round trips; small fits have no consistent comparator winner. Cooperative simulation factorization records 8.1 ms at 128+128 across three sessions. The refinement and simulation reports with source hashes, first-use variability and validation are in git history; their conclusions are in <code>dev-docs/findings.md#measurements</code>. These results precede preparation reuse. A later reuse comparison measures complete sequences: 100 large draw batches take 92.55 ms retained versus 816.70 ms forced, including first preparation and per-batch completion. Each batch has 128 replicates and overwrites the same output buffer; per-batch readback and output retention are excluded. Value updates improve 2.66 times, geometry updates show no gain, and single-batch reuse has no demonstrated benefit. Indexed Sibson timings exclude topology construction and seed location; RBF timings include GPU grid construction and neighbor search. The full expanded record includes first execution, phase timings, every warm sample, changed-input validation, device metadata and capture-time source hashes. GPU timestamps were not enabled.</p>
<p>The blocked dense path adds full conditional-covariance checks at 129+129 and 128+384 rows, including repeated query sites, noiseless observation hits, masked counts crossing block boundaries, and an unconditional field. Retained lifecycle tests cover both algorithms, including discarded encodings and smaller active replicate batches. The optional <code>conditional-simulation-reuse-benchmark.spec.ts</code> also includes 256+256 and 512+512 domains; enable it with <code>VITE_SIMULATION_REUSE_BENCHMARK=true</code> and select workloads using the shared benchmark filter. These added sizes have no published timing claim; the historical measurements above cover the cooperative path.</p>
<h2 id="great-circle-raster-neighborhoods">Great-circle raster neighborhoods</h2>
<p><code>GPUInverseDistanceWeighting</code> and <code>GPUKriging</code> accept <code>longitudeSearch: 'wrapped'</code> with a
great-circle spatial context and index-bound longitudes within <code>[-180, 180]</code> (checked at
construction). Wrapped searches reduce per-frame query longitudes to a canonical turn before
constructing candidate boxes, including multi-turn placements and inclusive ±180° endpoints.
This construction option searches both intersecting longitude
intervals across ±180° and all longitudes for a cap reaching a pole. Each represented index cell
is visited once, even when the widened intervals overlap in a coarse index. The default
<code>longitudeSearch: 'clipped'</code> preserves the clipped candidate-box route; bounded searches on that
route can omit samples across the seam. Distances and radius tests remain spherical on both routes.</p>
<h2 id="raster-idw-settings-and-focal-outputs">Raster IDW settings and focal outputs</h2>
<p>Use <code>idw.getParameterValues(settings, grid)</code> before uploading IDW settings. This checks grid
width/height against construction and rejects positive <code>neighborCount</code> on a radius-only instance
(<code>maximumNeighborCount: 0</code>) or a request above the allocated capacity. The free packer remains
available for callers managing the encoded layout. Negative/NaN radii and negative power retain
the documented GPU nodata behavior (NaN cells, zero counts); valid finite settings that overflow
or lose their usable positive domain in float32 are rejected. For values 10 and 100 at distances 1 and 2,
nearest-one gives 10, while radius-only power-two IDW gives <code>(10 + 100/4) / (1 + 1/4) = 28</code>.
<code>searchRadius</code> uses position units (meters for a great-circle context); counts are sample counts,
and <code>power</code> is dimensionless. The clipped and wrapped longitude routes keep their existing rules.</p>
<p>Corner-derived IDW, raster-kriging and density packers reject float32 corners whose direction or finite nonzero per-cell step is lost.
For projected coordinates such as x = 5,000,000 with a 0.125-unit cell, subtract a common tile
origin from grid, positions and index bounds before packing. Positive covariance ranges must
remain positive and finite in float32; modified-Shepard radii must also remain finite.</p>
<p><code>GPUFocalStatistics</code> requires one terminal output at minimum. Minimal selections are
<code>output: {mean}</code>, <code>{sum}</code>, <code>{min}</code>, <code>{max}</code>, <code>{range}</code>, <code>{standardDeviation}</code>, or <code>{counts}</code>.
Each float output is in the input value unit; counts is a uint32 valid-cell count. Radius and
<code>maximumRadius</code> use cells. Windows clip at physical edges and skip invalid neighbors by default:
for <code>[1, NaN, 3]</code> and radius 1, means are <code>[1, 2, 3]</code> and counts <code>[1, 2, 1]</code>. The missing center
is filled unless <code>propagateCenterNoData</code> is enabled.</p>`};export{e as default};