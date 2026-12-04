var e={slug:`api/gpu-spatial-analysis/operators-regression`,title:`GPU Spatial Analysis: Regression`,html:`<h1 id="regression">Regression</h1>
<p>Accuracy figures on this page describe the recorded fixtures and device, under their stated
conditioning and scale. They are not guarantees for every GPU. Newly added numerical regression
cases require the queued native-device qualification before extending those claims.</p>
<h3 id="gpuordinaryleastsquares"><code>GPUOrdinaryLeastSquares</code></h3>
<p>Fits a linear model of one response on predictor columns by least squares and reports coefficients, standard errors, t statistics and diagnostics.</p>
<p><a href="/luma-contributors/fn/ordinary-least-squares">View Ordinary least squares (result)</a></p>
<p>Ordinary least squares with an intercept and a full regression report, in one prebuilt graph:
coefficients, standard errors, t statistics, R2, adjusted R2, sigma squared, log-likelihood, AIC,
BIC, optional per-row residual and fitted columns, the Jarque-Bera normality test, the
Koenker-Bassett and Breusch-Pagan heteroskedasticity tests, and collinearity and precision
diagnostics (Belsley condition number, correlation condition number, maximum VIF, precision
warning). <code>getGPUOrdinaryLeastSquaresModelResult(readback, {predictorNames})</code> turns the read-back
arrays into the shared <code>GPURegressionModelResult</code> (coefficient table with Student t p-values on
<code>n - p</code> degrees of freedom, <code>sigmaSquared = RSS / (n - p)</code> and <code>sigmaSquaredMaximumLikelihood = RSS / n</code>,
R2, log-likelihood, AIC and BIC equal to spreg, conditioning, and the tests <code>jarqueBera</code>,
<code>breuschPagan</code>, <code>koenkerBassett</code>).
When coefficient buffers have spare capacity, pass <code>{predictorCount, predictorNames}</code> to the
decoder. It reads only the active <code>predictorCount + 1</code> intercept-first entries and validates that
all three coefficient arrays hold that prefix; unused capacity does not add model parameters.
The decoder captures each array reference once before validation and reads that same reference
throughout decoding, including accessor-backed readbacks. Each coefficient p-value uses its reported statistic.</p>
<p>Import <code>GPUOrdinaryLeastSquaresReadbackInput</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to type the reader's input. Its <code>status</code> accepts
a <code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUOrdinaryLeastSquares, getGPUOrdinaryLeastSquaresParameterValues, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquaresProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// owns every view in inputs</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquaresProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">mask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">coefficients</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">standardErrors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">tStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">residuals</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">fitted</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ridgeBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ols-ridge'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">ridgeBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUOrdinaryLeastSquaresParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({ridgeLambda: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquares</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    predictors, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'>, row-major row * predictorCount + column</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    response, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32'></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional GraphDataView&#x3C;'uint32'>; zero excludes the row</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: ridgeBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional: getGPUOrdinaryLeastSquaresParameterValues({ridgeLambda})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// compile-time, 1 to 15 (16-wide Cholesky); the intercept is added internally</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {coefficients, standardErrors, tStatistics, summary, status: {code: status}, residuals, fitted}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>Supply <code>predictorCount</code> predictor columns <strong>without</strong> a constant column. The intercept is added
internally; an explicit all-ones column is singular. <code>predictors.length</code> is exactly
<code>response.length * predictorCount</code>, and a supplied mask has exactly <code>response.length</code> uint32
entries. All are single packed views. Coefficient outputs accept capacity at least
<code>predictorCount + 1</code>; summary at least 22, status at least one, and each requested row output
at least <code>response.length</code>. Unwritten capacity tails are unspecified.</li>
<li>The direct constructor may omit <code>predictorCount</code>: it infers the exact integer ratio
<code>predictors.length / response.length</code> for nonempty response rows, still within 1–15.
Named operations require an explicit count. Length alone cannot distinguish row-major
interleaving from concatenated columns: use <code>GPUOrdinaryLeastSquares.createDesign</code> when
starting with separate columns. It preserves the single-column view identity; multiple
equal-length columns are gathered/transposed on the supplied graph in coefficient order.</li>
<li>Rows with any non-finite predictor or response value, or a zero mask, are excluded.</li>
<li><code>coefficients</code>, <code>standardErrors</code>, <code>tStatistics</code>: <code>predictorCount + 1</code> floats, intercept first.</li>
<li><code>summary</code> (22 floats, <code>GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH</code>), indexed by
<code>GPU_ORDINARY_LEAST_SQUARES_SUMMARY_*</code>: row count, R2, adjusted R2, sigma squared, log-likelihood,
AIC, BIC, Jarque-Bera, its p-value, Koenker-Bassett, its p-value, RSS, TSS, skewness, kurtosis,
ridge lambda, Breusch-Pagan, its p-value, <code>CONDITION_NUMBER</code>, <code>CORRELATION_CONDITION_NUMBER</code>,
<code>MAXIMUM_VARIANCE_INFLATION_FACTOR</code>, <code>PRECISION_WARNING</code>. The slots 9 and 10 used to be called
<code>BREUSCH_PAGAN</code>; they were always the Koenker-Bassett statistic, and <code>BREUSCH_PAGAN</code> now names the
classic test in slots 16 and 17.</li>
<li>The predictor count is capped at 15 (16 coefficients with the intercept) by the 16-wide
function-local Cholesky factorization of the solve; a larger design needs a tiled solver.</li>
<li><code>status.code</code> (uint32): 0 ok, 1 singular or ill-conditioned (a predictor within <code>1 - 1e-6</code> of the span
of the others, or constant), 2 too few rows (<code>n &#x3C;= predictorCount + 1</code>). A failed fit leaves every
statistic and per-row column NaN (the row count is still written).</li>
<li><code>residuals</code> and <code>fitted</code> are optional per-row columns (NaN for excluded rows).</li>
<li>Optional <code>predictions</code> has one value per input row, including masked rows and rows with a missing
response, provided their predictors are finite. It uses the fit's training-only centers, slopes
and mean correction; a failed fit or nonfinite predictors produce NaN. The operation form and
CPU twin expose the same output. Raw float32 intercepts can lose response-level information at
large predictor origins, so use these centered predictions for held-out evaluation.
The OLS GPU operation and CPU twin capture all graph names and optional output presence at
construction, including the nested status name. Reusing or editing the caller's props/output
map cannot rename a declared prediction or disable its writer; construct a new operation to
change ports. Input graph values remain per-run data.
The direct <code>GPUOrdinaryLeastSquares</code> contributor also captures its design width, input views,
optional outputs and nested status view at construction; buffer contents remain per-frame data.
Both named operation forms require positive <code>rowCount</code> at construction and a resolved response
of exactly that length. Mismatches are rejected before fitting, even when row outputs are omitted.
For separately stored predictors, this adapter creates the required observation-row layout.
All views and outputs below belong to the supplied graph; no buffer is read back:</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUOrdinaryLeastSquares, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquaresProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstColumn</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> secondColumn</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> response</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquaresProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquares.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDesign</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, [firstColumn, secondColumn]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// If the rows are joined-table observations, keep the join's completeness evidence.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> joinedTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquares.addJoinedTableFit>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> composition</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquares.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addJoinedTableFit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph, {predictors, response, output}, joinedTable</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Retain composition.status beside the fit; composition.mask is its training-row mask.</span></span></code></pre>
<p><code>addJoinedTableFit</code> combines <code>joinedTable.matched</code>, the required one-word <code>status.complete</code>,
optional <code>status.candidateOverflow</code> and an optional caller mask in left observation-row order.
Incomplete joins exclude all training rows rather than fitting a retained subset. It adds the
fit to that same graph and returns <code>{fit, mask, status}</code>; retain the returned join status with
the regression outputs. For an ordinary complete table, use
<code>graph.add(new GPUOrdinaryLeastSquares({predictors, response, output}))</code> instead.</p>
<ul>
<li>Conditioning never changes <code>status</code>: a warning is not a failure and the fit is still reported.
<code>CONDITION_NUMBER</code> is the Belsley number (spreg <code>OLS.mulColli</code>): <code>sqrt(lambdaMax / lambdaMin)</code> of the
raw <code>[1, X]</code> Gram matrix scaled to unit diagonal (rebuilt from the centered moments and means; values
above about 30 mean harmful collinearity; ridge is not included). <code>CORRELATION_CONDITION_NUMBER</code> is
<code>lambdaMax / lambdaMin</code> of the predictor correlation matrix the float32 Cholesky factors (with the
ridge penalty), and <code>MAXIMUM_VARIANCE_INFLATION_FACTOR</code> the largest diagonal of its inverse. Float32
coefficients lose about <code>correlationConditionNumber * 6e-8</code> relative accuracy, so
<code>PRECISION_WARNING</code> is 1 when the correlation condition number exceeds 1e4
(<code>GPU_REGRESSION_PRECISION_CONDITION_LIMIT</code>, about three of seven digits lost). Eigenvalues come from a
cyclic Jacobi routine in float32, so the condition numbers are indicative for very ill-conditioned
designs (the GPU specs allow 2e-2 to 1e-1 relative against the float64 oracle and spreg). They match spreg <code>mulColli</code> and <code>diagnostics.vif</code> (max
over the predictor columns, computed on the centered design) in the float64 oracle.</li>
<li>The optional ridge penalty <code>lambda >= 0</code> is added to the centered normal matrix of the
predictors (never the intercept) and changes between frames without rebuilding the graph. Ridge
slope standard errors are <code>sqrt(diag(sigma2 * (X'X + lambda I)^-1))</code>, where <code>X</code> is the
centered predictor design. The matrix inside the diagonal is the approximate slope covariance;
the intercept is unpenalized and its variance also accounts for predictor means. These errors
ignore shrinkage bias and are not the ridge sandwich covariance. The reader reports the applied
positive penalty as <code>regularization: {kind: 'ridge', lambda}</code> and
<code>inferenceMethod: 'ridge-approximate'</code>. Its reported t statistics and Student t p-values retain
that approximate inference interpretation; unpenalized fits use <code>ordinary-student-t</code>. Likelihood and information
criteria use the fitted residuals and the ordinary parameter count; they do not correct for
shrinkage or substitute an effective ridge degrees of freedom. The parameter packer and shader
treat nonpositive/nonfinite lambda as zero. A positive finite host request must stay positive
and finite when packed as float32, otherwise the packer rejects it. The final scaled-residual
likelihood writer evaluates <code>log(sum((residual/scale)^2)/n) + 2*log(scale)</code> for nonzero residuals:
positive residual variance is not floored, including below <code>2^-126</code> or when raw squares
underflow. Only an exact zero-residual fit uses the finite log-variance fallback
<code>log(1.17549435e-38)</code> (approximately <code>log(2^-126)</code>), unlike GTWR's exact-fit infinities.
This fallback does not change published residual variance or RSS.</li>
</ul>
<p>Numerics: no float atomics. Per-tile partial sums (one invocation per tile of consecutive rows, in
row order) are merged in a fixed pairwise order (a float Kahan compensation is folded to a plain
sum by the shader compiler of at least one supported GPU). Each tile first selects a complete
training-row origin and sums differences from it. The merge shifts those partials to the first
nonempty tile's origin before averaging; empty tiles contribute zero. Above 4,096 tiles, bounded
group metadata passes retain that same first usable global origin and exact uint32 counts, followed
by group sums about the global origin and a pairwise merge over groups. Main and Breusch–Pagan
means, moments and residual sums all use bounded merges. Metadata adds two uint32 words per group;
floating group buffers are included in allocation preflight. These extra nodes appear only above
4,096 tiles. This preserves small
variances when many nearly equal predictors have a large coordinate origin. Means first, then centered
cross-products about those means; the solve runs on the correlation-scaled normal matrix with a
single-invocation Cholesky. The residual sum of squares comes from the residual pass, not from
<code>Syy - b'Sxy</code>, so it stays accurate when R2 is close to 1. A float32 mean misses the true mean of
its column by up to a float32 step; the moment pass also sums the deviations of every column from
its stored mean, and that remainder is carried through the cross-products, the intercept and the
residuals, so the residuals sum to zero and the residual sum of squares matches float64 also when
the response mean is thousands of residual deviations (residuals of 0.002 around 10,000: within
1e-4, where a float32 mean alone gave 4% to 20% too much). Results are bitwise reproducible for a
given <code>tileRowCount</code> (default <code>max(64, ceil(rows / 4096))</code>).
Mean corrections are divided by the row count before multiplication, with the quotient fixed by
an integer bit cast, so an overflowing product of deviation sums cannot erase a finite variance.
Fitted values and held-out predictions also fix the combined centered contribution and mean
correction with an integer bit cast before adding the response mean. This prevents Metal fast
math from adding small correction terms to a large mean separately and rounding them away.
For diagnostics, a residual reduction records the largest absolute residual, then two additional
tile/merge nodes accumulate moments of <code>e / max(abs(e))</code>. The auxiliary regression uses the
centered response <code>(abs(e) - scale) / scale * (abs(e) / scale + 1)</code>, with the first difference
fixed against arithmetic regrouping. It equals <code>e² / scale² - 1</code> and preserves small squared-magnitude
differences that separately dividing and squaring near one can erase. Raw residuals and RSS retain
their original units. Standardized skewness, kurtosis,
Jarque–Bera, Koenker–Bassett and classic Breusch–Pagan avoid raw fourth-power overflow/underflow
when their underlying residuals and RSS are representable in float32.</p>
<p>AIC and BIC count <code>predictorCount + 1</code> parameters (GeoDa convention); the log-likelihood is
Gaussian with <code>sigma2 = RSS / n</code>. Each estimator on this page counts as its reference library does:
OLS the intercept and predictors (<code>p</code>), <code>GPUSpatialLagMaximumLikelihood</code> <code>p + 1</code> (it adds <code>rho</code>),
<code>GPUSpatialErrorMaximumLikelihood</code> <code>p</code> (not <code>lambda</code>), and the GWR family <code>tr(S) + 1</code> (the error
variance). Put the models on one count before comparing criteria: each uncounted parameter adds 2
to AIC and <code>ln(n)</code> to the Schwarz criterion. Jarque-Bera is <code>n/6 (S^2 + (K - 3)^2 / 4)</code> with p-value
<code>exp(-JB / 2)</code>. Both heteroskedasticity tests use the auxiliary regression of <code>e^2</code> on <code>[1, X]</code> with
<code>R2_aux</code>, and a chi-square p-value on <code>predictorCount</code> degrees of freedom computed by the regularized
upper incomplete gamma with a fixed iteration cap. Koenker-Bassett (studentized, valid without
normality) is <code>n R2_aux</code>; the classic Breusch-Pagan (assumes normal errors) is
<code>0.5 R2_aux (sum e^4 / s2^2 - n) = 0.5 R2_aux n (kurtosis - 1)</code> with <code>s2 = RSS / n</code>, which is spreg
<code>breusch_pagan</code> with <code>z = [1, X]</code>. Both match spreg 1.9.1 (<code>breusch_pagan</code>, <code>koenker_bassett</code> with
<code>z = reg.x</code>; spreg's default <code>z</code> is the squared design). With skewed errors they differ several
times over, and Jarque-Bera rejecting normality is the cue to read Koenker-Bassett instead.
Classic BP is evaluated directly from the auxiliary explained sum of squares divided by
<code>2 * (RSS/n)^2</code>. For positive constant squared residuals it is 0 with p-value 1; studentized KB
remains NaN because the auxiliary response has zero variance. An exact zero-residual fit leaves
both tests undefined.
The GPU gates BP on its positive normalized squared sum. A nonzero fit can therefore retain its
dimensionless BP result even when individual raw squares underflow to zero; an exact fit still
leaves BP undefined. This does not reconstruct underflowed raw RSS values.
<code>getChiSquareSurvival(value, degreesOfFreedom)</code> is the float64 CPU mirror; its tail is 1 at
nonpositive values, 0 at positive infinity and NaN for NaN input. Degrees of freedom must be a
positive integer. The GPU auxiliary-test tail uses the same boundary conventions.
The host uses converged series/continued fractions with a shape-dependent budget, a stable
Stirling prefactor, and a uniform incomplete-gamma expansion for shapes at least <code>1e8</code>.
It throws on host-budget exhaustion rather than returning a partial probability. The GPU retains
its 200-iteration budget for its at-most-15 degrees of freedom.
<code>getStudentTTwoSidedPValue</code> / <code>getStudentTSurvival</code> (float64 regularized incomplete beta, pinned to
<code>scipy.stats.t.sf</code>) back the model-result p-values.
Student-t evaluation forms the small complementary beta argument directly near zero and retains
log arguments for huge finite statistics, preserving representable tails even when <code>t*t</code> overflows.
For degrees of freedom at least <code>1e10</code>, it integrates the normal-density expansion through
<code>df^-2</code>, avoiding branch selection or tail loss from a beta argument rounded to one.
The CPU singular-value helper transposes wide matrices, skips stagnant rotations and bounds
Jacobi sweeps by <code>max(32, 4 * min(rows, columns))</code>; its range contains only actual singular values.
It obtains column norms with <code>hypot</code> and computes rotations from unit-column products and
scaled norm ratios, preserving small singular values whose squared column norms underflow.</p>
<p>The shared model result derives global corrected AIC as <code>AIC + 2 k (k + 1) / (n - k - 1)</code>,
where <code>k</code> is the information-criterion parameter count. It returns <code>null</code> when <code>n &#x3C;= k + 1</code>
or the model has no likelihood. Estimator-specific corrected-AIC overrides are preserved.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUOrdinaryLeastSquares */}</p>
<p><a href="/luma-contributors/fn/ordinary-least-squares">View Ordinary least squares (formula)</a></p>
<p><a href="/luma-contributors/fn/ordinary-least-squares">View Ordinary least squares (kernel)</a></p>
<p><a href="/luma-contributors/fn/ordinary-least-squares">View Ordinary least squares (graph)</a></p>
<p>{/* parameters: GPUOrdinaryLeastSquares generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuordinaryleastsquares-parameters"><code>GPUOrdinaryLeastSquares</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUOrdinaryLeastSquares</code>.</p>
<ul>
<li>Packer: <code>getGPUOrdinaryLeastSquaresParameterValues(settings?)</code>, writes <code>GPU_ORDINARY_LEAST_SQUARES_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUOrdinaryLeastSquaresParameterValues</code>:</p>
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
<td><code>ridgeLambda</code> (optional)</td>
<td><code>number</code></td>
<td>Ridge penalty in squared predictor units, added as <code>lambda * I</code> to the centered normal matrix of the predictors (never to the intercept). A value that is not finite and positive means no penalty. Positive finite requests must remain normal and finite in float32 (at least 2^-126); smaller penalties cannot be applied reliably on Metal. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugeographicallyweightedregression"><code>GPUGeographicallyWeightedRegression</code></h3>
<p>The catalog CPU fallback centers each local weighted system and scales predictor columns
before solving; coefficients, standard errors and hat diagnostics are transformed back to
the caller's coordinates. A large predictor offset alone does not make a local fit singular.</p>
<p>Fits a separate weighted regression at every location and writes local coefficients, standard errors, t values and fit statistics, choosing the bandwidth by AICc.</p>
<p><a href="/luma-contributors/fn/geographically-weighted-regression">View Geographically weighted regression (result)</a></p>
<p>Pass optional <code>spatialContext</code> to <code>getGPUGeographicallyWeightedRegressionParameterValues(settings)</code> to warn on short fixed <code>bandwidths</code>; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<p>Geographically weighted regression with AICc bandwidth selection (Fotheringham, Brunsdon and
Charlton 2002; mgwr, ArcGIS GWR). For every included row <code>i</code> it fits a weighted least squares
<code>y ~ 1 + x</code> over all included rows <code>j</code> with weights <code>K(d_ij / h)</code> and writes local coefficients,
local standard errors, t values and a significance mask, local R-squared, fitted values, residuals and
the hat-matrix diagonal.</p>
<p>The contributor captures construction options and output maps at construction. Mutating those
caller objects later does not alter validated shader shapes or bindings; changing input buffer
contents continues to update the next encoding.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGeographicallyWeightedRegression, getGPUGeographicallyWeightedRegressionParameterLength, getGPUGeographicallyWeightedRegressionParameterValues, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeographicallyWeightedRegressionProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicallyWeightedRegressionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">coefficients</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">standardErrors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">tValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">significant</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">selectedBandwidth</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gwr-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUGeographicallyWeightedRegressionParameterLength</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeographicallyWeightedRegression</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x2'>, planar (or lon/lat degrees with spatialContext)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    predictors, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// row-major row * predictorCount + column</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    response,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumBandwidthCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {coefficients, standardErrors, tValues, significant, selectedBandwidth, summary}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUGeographicallyWeightedRegressionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {kernel: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gaussian'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bandwidthMode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'adaptive'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bandwidths: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">40</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">60</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">80</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]},</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">    16</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li>
<p>Kernels: <code>'gaussian'</code> <code>exp(-0.5 (d/h)^2)</code> (unbounded unless <code>gaussianCutoff</code> is set) and <code>'bisquare'</code>
<code>(1 - (d/h)^2)^2</code> for <code>d &#x3C; h</code>.</p>
</li>
<li>
<p>Bandwidths: <code>'fixed'</code> (ladder values are distances) or <code>'adaptive'</code> (ladder values are neighbour
counts <code>k</code>, <code>h</code> is 1.00001 times the distance to the k-th nearest included row, the row itself
counted as in mgwr; <code>k</code> in <code>[2, maximumNeighborCount]</code>, at most 128).</p>
</li>
<li>
<p>Bandwidth ladder: up to <code>maximumBandwidthCount</code> (at most 32) candidates in the parameter buffer.
Each candidate's AICc, <code>n ln(RSS/n) + n ln(2 pi) + n (n + tr S) / (n - 2 - tr S)</code>, is evaluated on
the GPU and the outputs are written at the selected bandwidth. A ladder of one value is a fixed
bandwidth. Candidates with a non-positive bandwidth, invalid <code>k</code> or <code>n - 2 - tr S &#x3C;= 0</code> score NaN.</p>
</li>
<li>
<p>Singular locations (changed): a location whose local system is singular (for example a rare dummy
that is constant in its neighbourhood) makes only that row NaN (coefficients, standard errors,
fitted value, residual, hat; <code>localStatus</code> 1). It no longer voids the whole candidate. A candidate's
<code>n</code>, RSS, <code>tr S</code> and AICc are taken over its non-singular rows, and <code>bandwidthSingularRowCounts</code>
reports the count per candidate. Selection: among the candidates with the fewest singular rows the
lowest AICc wins (ties to the lowest index), so a bandwidth with singular rows is chosen only when
every valid candidate has some. This is a deliberate deviation from mgwr, which raises on a singular
local system.</p>
</li>
<li>
<p><code>localStatus</code> 1 (<code>SINGULAR</code>) also covers an ill-conditioned local design. The local normal equations
are scaled to unit diagonal (a correlation matrix, on the design centred at the focus), and a Cholesky
pivot below <code>GPU_ORDINARY_LEAST_SQUARES_PIVOT_TOLERANCE</code> (1e-3, the OLS limit) is singular, so a
local predictor within about <code>1 - 1e-6</code> of the span of the earlier columns (variance inflation factor
above 1e6) is rejected exactly where <code>GPUOrdinaryLeastSquares</code> reports status 1. Before this test only
a non-positive pivot failed and a nearly collinear design returned coefficients with status 0. The
same test applies to the generalized GWR information matrix and the nonstationarity test refits.
Well-conditioned fits are unchanged.</p>
</li>
<li>
<p>Refinement (new, default on; <code>refinement: false</code> keeps the fixed ladder, a number from 1 to 4 sets
the pass count, default 2): after the caller ladder, a GPU kernel writes a new ladder that zooms
around the best candidate between its nearest evaluated neighbours (it never extrapolates beyond the
caller's range), the same kernels evaluate it, and the overall best wins. Adaptive ladders hold
integers: when the integers inside the bracket number at most <code>maximumBandwidthCount</code> all of them
are tried, so the result is the exact integer optimum of the bracket; a wider bracket is sampled at
equal spacing and the next pass narrows it. Fixed ladders are <code>maximumBandwidthCount</code> equally spaced
distances per pass. Each pass costs up to one more ladder evaluation, so the default is about three
times the work of the bare ladder; shorten the ladder rather than turning refinement off when cost
matters. <code>selectedBandwidth</code> is <code>[candidate index, value]</code>; indices from <code>maximumBandwidthCount</code> up
are refined candidates, and <code>candidateTable</code> lists every candidate of every pass. Every pass reads its
ladder through a GPU pass cursor, so N and N + 1 passes compile the same pipelines. On the
144-row test scene (adaptive bisquare) mgwr's golden section with its default bounds <code>[40 + 2 p, n]</code>
stops at <code>k = 47</code>, while its exhaustive integer AICc optimum, which the refinement finds from a
five-value ladder, is <code>k = 26</code> (and mgwr's golden section with bounds widened to 6..144 agrees).
The AICc curve in <code>k</code> is not unimodal there (local minimum near 30), which is why a bracket that
fits the ladder is enumerated rather than searched.</p>
</li>
<li>
<p>Golden-section search (new, opt-in <code>bandwidthSearch: 'golden-section'</code>; the default <code>'ladder'</code> is
unchanged): mgwr's <code>Sel_BW(...).search('golden_section')</code> as a fixed-depth loop on the GPU, about
12 to 20 candidate evaluations instead of a ladder of up to 32 per pass, no read-back. The first two
<code>bandwidths</code> values of the parameters are the bounds <code>[minimum, maximum]</code>; a value of 0 or less
takes mgwr's default for that bound, so <code>[0, 0]</code> is mgwr's default search, and a single value is a
fixed, unselected bandwidth. Defaults are computed on the GPU from the included rows: adaptive
<code>[min(40 + 2 (predictorCount + 1), n), n]</code> with <code>n</code> capped at <code>maximumNeighborCount</code>. Capping the
default lower bound as well keeps small scenes inside their feasible neighbor counts. Fixed bounds are
<code>[min_dist / 2, 2 max_dist]</code> with <code>min_dist</code> the smallest positive row-to-row distance and
<code>max_dist</code> the largest pairwise distance (exact without a grid index; with one, the largest
distance from a row to a corner of the grid extent, an upper bound that costs at most an
iteration or two). The interior points are mgwr's <code>a + 0.38197 (c - a)</code> and <code>c - 0.38197 (c - a)</code>,
rounded half to even to integers for adaptive bandwidths. Iteration 1 evaluates both points, every
later iteration compares the two scores, shrinks the bracket and evaluates the one new interior
point with the same candidate kernels (the other is reused). The search stops when the two
interior AICc values differ by at most <code>max(1e-6, 4e-6 |AICc|)</code>, mgwr's <code>1e-6</code> with a float32 noise
floor (the AICc sums <code>n</code> float32 terms; <code>1e-6</code> alone never fires at AICc values of hundreds), or
after <code>maximumSearchIterations</code> (default 30, at most 64, compile-time). The selected bandwidth is
the winner of the last comparison, as mgwr returns it; fewest singular rows first, then the lower
AICc, an invalid score loses to a valid one and two invalid scores stop the search. The iteration
index is a GPU cursor and the loop is gated by an indirect dispatch that the one-thread iteration
kernel zeroes on convergence, so N and N + 1 iterations compile the same pipelines and converged
iterations launch nothing. <code>candidateTable</code> then has <code>maximumSearchIterations + 1</code> rows in
evaluation order (rows 0 and 1 are the first interior points, row <code>i + 1</code> the point of iteration
<code>i</code>; unreached rows are NaN), <code>selectedBandwidth[0]</code> is the table row of the selection,
<code>bandwidthScores</code> and <code>bandwidthSingularRowCounts</code> hold its first <code>maximumBandwidthCount</code> rows, and
the optional <code>searchState</code> output reports the bracket, iteration count and whether the tolerance
(not the cap) stopped it (<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_SEARCH_STATE</code>). <code>refinement</code> is
ignored. Needs <code>maximumBandwidthCount >= 2</code> and <code>maximumNeighborCount >= 2</code>. Pinned to mgwr 2.2.1
on the 144-row scene (bisquare and Gaussian, adaptive and fixed): the adaptive <code>k</code> is mgwr's exactly,
fixed bandwidths agree within the AICc-flatness tolerance of the float32 search, and the float64 CPU
mirror of the state machine reproduces mgwr's evaluated bandwidths in order. mgwr rounds its fixed
answer to two decimals; this contributor returns the unrounded value.</p>
</li>
<li>
<p>Gaussian cutoff (new, <code>gaussianCutoff</code> in bandwidth multiples, compile-time, default exact
unbounded Gaussian): the weight of a row farther than <code>gaussianCutoff * h</code> is exactly 0 (fixed and
adaptive), and the Gaussian kernel then uses the grid index like bisquare, <code>O(n * neighbours)</code>
instead of <code>O(n^2)</code> (mgwr has no cutoff). The omitted weight of a row is at most <code>exp(-c^2 / 2)</code> of
the self weight: 1.1e-2 at <code>c = 3</code>, 3.4e-4 at 4, 3.7e-6 at 5, 1.5e-8 at 6. For a locally uniform
density the omitted share of the weight sum is that value and of the weighted second moment
<code>(1 + c^2 / 2) exp(-c^2 / 2)</code> (3.0e-3 at 4, 5.0e-5 at 5, 2.8e-7 at 6), which bounds the relative
effect on the local sums up to the local conditioning; on the test scene the coefficient error stays
below 20 times that share. Recommended: 5 (<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_RECOMMENDED_GAUSSIAN_CUTOFF</code>),
where the effect is below the float32 accumulation error of the fits; use 4 when 3e-3 is acceptable
and 6 only to match the exact Gaussian to float32. The cutoff does not change the bisquare kernel.</p>
</li>
<li>
<p>Local inference (new): <code>standardErrors</code>, <code>tValues</code> and <code>significant</code> (all laid out like
<code>coefficients</code>) are mgwr <code>bse</code>, <code>tvalues</code> and <code>filter_tvals != 0</code>. <code>bse = sqrt(diag(C C') sigma2)</code>
with <code>C C' = (X'WX)^-1 X'W^2 X (X'WX)^-1</code> (one more weighted Gram matrix in the same neighbourhood
pass) and <code>sigma2 = RSS / (n - tr S)</code> (mgwr <code>sigma2_v1</code>). The summary carries <code>ENP = tr S</code>,
<code>SIGMA_SQUARED</code>, <code>LOG_LIKELIHOOD</code>, the Da Silva-Fotheringham adjusted alpha <code>alpha * k / tr S</code>
(<code>ADJUSTED_ALPHA</code>, <code>k</code> design columns, <code>alpha</code> 0.05 unless the per-frame <code>significanceLevel</code> says
otherwise) and the critical value <code>t.ppf(1 - adjusted / 2, n - 1)</code> (<code>CRITICAL_T</code>). The Student t
quantile is inverted on the GPU (continued-fraction incomplete beta with a bisection; the float64
CPU mirror <code>getStudentTCriticalValue</code> is pinned to <code>scipy.stats.t.ppf</code> to 1e-9 and the GPU summary is
checked against mgwr), because the mask needs it there.
<code>significant</code> is 1 where <code>|t| > CRITICAL_T</code>. The bandwidth is selected on the observed data and the
inference is conditional on it, as in mgwr. Pinned to mgwr 2.2.1 (fixed and adaptive, planar and
spherical); adaptive fits agree to about 5e-4 because mgwr scales the k-th neighbour distance by
1.0000001 and this contributor by 1.00001.</p>
</li>
<li>
<p><code>getGPUGeographicallyWeightedRegressionModelResult({summary, selectedBandwidth})</code> returns the shared
<code>GPURegressionModelResult</code> (<code>kind: 'geographically-weighted-regression'</code>, empty <code>coefficients</code>,
<code>parameterCount = tr S</code>, <code>rowCount = n</code>, <code>sigmaSquared = RSS / (n - tr S)</code>, <code>logLikelihood</code>,
<code>akaikeInformationCriterion</code> <code>= -2 llf + 2 (tr S + 1)</code> and <code>correctedAkaikeInformationCriterion</code>
(mgwr <code>llf</code>, <code>aic</code>, <code>aicc</code>), <code>rSquared</code>) plus <code>effectiveParameterCount</code>, <code>singularRowCount</code>,
<code>includedRowCount</code>, <code>adjustedAlpha</code>, <code>criticalT</code> and <code>selectedBandwidth</code>.</p>
</li>
<li>
<p><code>spatialContext</code> (new): omitted is planar. It measures distance, so <code>local-lambert-equal-area</code> frames throw. <code>{coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'meters'}</code> makes <code>positions</code> <code>(longitude, latitude)</code> degrees and every
distance (kernels, fixed bandwidths, the adaptive k-th neighbour) a haversine distance on a sphere of
<code>sphereRadius</code> (default the mean Earth radius 6,371,008.8 m); bandwidths are then metres. Rows with a
latitude outside [-90, 90] are excluded. The grid index is planar-only and is not built for a
great-circle context, so every location scans every included row and the 65,536-row scan limit
applies; the cell walk is not made exact for longitude wrap-around. mgwr <code>spherical=True</code> uses a
6371.0 km radius and kilometres, so pass <code>sphereRadius: 6371000</code> and metres to match it.</p>
</li>
<li>
<p>Predictors: 1 to 11 (12 design columns; it was 7). No kernel binds more than eight storage buffers,
because the per-row results (including standard errors) share one row-state buffer; the limit is
per-thread private memory (<code>2 P^2 + 6 P</code> floats in the fit). The 11-predictor shader has not been run
on every adapter: lower <code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_PREDICTOR_COUNT</code> if one
rejects it.</p>
</li>
<li>
<p>Outputs: <code>coefficients</code> (<code>row * (predictorCount + 1) + column</code>, column 0 intercept), optional
<code>standardErrors</code>, <code>tValues</code>, <code>significant</code>, <code>localR2</code> (<code>1 - sum_j w_ij (y_j - x_j' beta_i)^2 / sum_j w_ij (y_j - ybar_i)^2</code>: the residuals are those of local model <code>i</code> at its neighbours <code>j</code>, not each neighbour's own
GWR residual, so a package that uses the latter gives different values), <code>fitted</code>, <code>residuals</code>, <code>hatDiagonal</code>,
<code>localStatus</code> (0 ok, 1 singular, 2 excluded), <code>bandwidthScores</code> (AICc of the caller ladder),
<code>bandwidthSingularRowCounts</code>, <code>candidateTable</code>, <code>selectedBandwidth</code> (<code>[index, value]</code>),
<code>localConditionNumber</code> and <code>summary</code> (<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_SUMMARY</code>: RSS, <code>tr S</code>,
AICc, global R-squared, n, has-valid-candidate flag, singular rows, sigma2, adjusted alpha, critical
t, log-likelihood, included rows; 12 floats, it was 6).
Local and global R-squared are NaN for a constant response, including nonzero constants. Response
moments use differences from a retained response before averaging. Parallel variance reductions
choose a nonempty tile as their response-moment anchor. Candidate <code>OBSERVATION_COUNT</code> counts
successful fits; invalid-bandwidth and singular rows remain in <code>INCLUDED_ROW_COUNT</code> but
do not enter fitted statistics. An adaptive count above the available rows therefore reports
zero fitted observations and NaN AICc.</p>
</li>
<li>
<p><code>localConditionNumber</code> is the mgwr <code>local_collinearity</code> local condition number: the singular-value
ratio of the kernel-weighted, column-normalized design (above 30 flags collinearity). It is pinned to
mgwr 2.2.1 (bisquare and gaussian, fixed and adaptive). The weighted design rows are folded into a
triangular factor by Givens rotations and its singular values come from one-sided Jacobi (the
helpers of <code>GPULocalCollinearity</code>), so the two classes report the same number to about
<code>float32 epsilon * condition</code>, also for a predictor with a large mean. The former Gram-matrix
route was 17% off for a predictor of 1500 +- 3 and meaningless for a projected northing.</p>
</li>
<li>
<p>Rows with a zero mask or a non-finite position, predictor or response are excluded as
calibration locations and as neighbours.</p>
</li>
<li>
<p>Numerics: the design is centred on the focal row and Jacobi-equilibrated before the shared
Cholesky solve, so large coordinates or badly scaled predictors stay well conditioned in f32.
A predictor that is constant over a neighbourhood makes that location singular.
Construction also captures nested spatial-context metadata, including the sphere radius.
The shared Student-t evaluator keeps extreme representable tails in log space and brackets
critical values across the floating-point exponent range. Degrees of freedom remain capped
at 200,000: the resulting approximation is about 1.2e-5 at a two-sided tail of 0.05 and grows
toward more extreme tails; it is not an error bounded by float32 rounding.
Direct tails at large degrees of freedom use a stable normal-tail evaluation after inverting
the third-order t-quantile expansion; NaN t inputs propagate NaN.</p>
</li>
<li>
<p>Cost: one thread per location scanning every row per candidate: <code>O(n^2 * ladder * p^2)</code>, at most
65536 rows without the grid index (see <code>indexGridSize</code> below) (about 80 ms for 4096 rows and 8 candidates on the
test adapter). Reductions use fixed-order 256-row tiles, so results are bitwise reproducible.
Above 1,048,576 rows, candidate tiles compensate the RSS and hat-trace sums before the global
reduction. Single-predictor fits on this route also retain low words in the local normal moments
before publishing float32 scores and fit outputs.</p>
</li>
<li>
<p>Grid index: <code>indexGridSize</code> (default: automatic from 1024 rows; <code>false</code> disables) bins rows into a uniform grid so
each location scans nearby cells only. The scan limit is 65,536 rows; indexed execution supports
up to 16,777,216 rows subject to device buffer and scratch limits. Explicit exact Gaussian support
is limited to 1,048,576 rows. These are the
<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_ROW_COUNT</code>,
<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_INDEXED_ROW_COUNT</code>, and
<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_DENSE_INDEXED_ROW_COUNT</code> limits respectively. The
<code>'bisquare'</code> fixed-bandwidth fits sum in cell order (about 1e-5 relative to the earlier row-order sums, still
deterministic). Gaussian kernels use the grid only with a <code>gaussianCutoff</code>.</p>
</li>
</ul>
<p>Decode <code>localStatus</code> with <code>decodeGPUGeographicallyWeightedRegressionStatus</code> and compare codes with
<code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS</code>. It reports each local weighted least squares
fit. A successful local fit does not establish bandwidth-search convergence: the golden-section
<code>searchState</code> reports that separately. MGWR has different row codes and a separate decoder for
the coupled backfit outcome; GWR code 1 means singular, while MGWR code 1 means excluded.
The parameter packer requires every supplied bandwidth to remain finite in float32 and an explicit
<code>significanceLevel</code> to remain strictly between 0 and 1 in float32. It rejects values that round to
0 or 1, and leaves a supplied target unchanged on validation failure. Only an omitted level encodes
the default sentinel 0. Bandwidths follow the <code>ArrayLike</code> indexed contract: the validated length
is read once, exactly that many indexed values are copied before any target write, and an attached
iterator cannot change the count or overwrite spare target capacity.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUGeographicallyWeightedRegression */}</p>
<p><a href="/luma-contributors/fn/geographically-weighted-regression">View Geographically weighted regression (datum)</a></p>
<p><a href="/luma-contributors/fn/geographically-weighted-regression">View Geographically weighted regression (formula)</a></p>
<p><a href="/luma-contributors/fn/geographically-weighted-regression">View Geographically weighted regression (kernel)</a></p>
<p><a href="/luma-contributors/fn/geographically-weighted-regression">View Geographically weighted regression (graph)</a></p>
<p>{/* parameters: GPUGeographicallyWeightedRegression generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeographicallyweightedregression-parameters"><code>GPUGeographicallyWeightedRegression</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeographicallyWeightedRegression</code>.</p>
<ul>
<li>Packer: <code>getGPUGeographicallyWeightedRegressionParameterValues(settings, maximumBandwidthCount?)</code>, writes <code>getGPUGeographicallyWeightedRegressionParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>maximumBandwidthCount</code> (<code>number</code>): Ladder capacity of the contributor (its <code>maximumBandwidthCount</code>).</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeographicallyWeightedRegressionParameterValues</code>:</p>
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
<td><code>kernel</code> (optional)</td>
<td><code>'gaussian' | 'bisquare'</code></td>
<td>Weight kernel. Defaults to <code>'bisquare'</code>.</td>
</tr>
<tr>
<td><code>bandwidthMode</code> (optional)</td>
<td><code>'fixed' | 'adaptive'</code></td>
<td>Meaning of the ladder values. Defaults to <code>'fixed'</code>.</td>
</tr>
<tr>
<td><code>bandwidths</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>Candidate bandwidths: distances (<code>'fixed'</code>) or neighbour counts <code>k</code> (<code>'adaptive'</code>, rounded to integers). One value is a fixed bandwidth; several are searched by AICc (and refined, see <code>refinementPassCount</code>). With <code>bandwidthSearch: 'golden-section'</code> the first two values are the search bounds <code>[minimum, maximum]</code> (a value of 0 or less takes mgwr's default for that bound); further values are ignored.</td>
</tr>
<tr>
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided significance level of the adjusted alpha and critical t value. Its float32 representation must be in (0, 1). Defaults to 0.05. Per frame.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugeographicallyweightedregressionnonstationaritytest"><code>GPUGeographicallyWeightedRegressionNonstationarityTest</code></h3>
<p>Tests whether each GWR coefficient varies across space more than permuted data would, with a Monte Carlo pseudo p-value per coefficient.</p>
<p><a href="/luma-contributors/fn/gwr-nonstationarity-test">View GWR nonstationarity test (result)</a></p>
<p>Monte Carlo test of coefficient non-stationarity (mgwr <code>spatial_variability</code>, GWR4). It permutes the
observations among the locations with the Philox-keyed swap-or-not shuffle of <code>GPUGlobalPermutationTest</code>
(the earlier Feistel bijection was non-uniform on small row counts), refits
at the selected bandwidth and compares the standard deviation of each local coefficient with the observed
one. The pseudo p-value is <code>(g + 1) / (P + 1)</code>. Outputs are <code>table</code> (six floats per coefficient), <code>summary</code>
(<code>GPU_GWR_NONSTATIONARITY_SUMMARY</code>, <code>GPU_GWR_NONSTATIONARITY_TABLE</code>, <code>GPU_GWR_NONSTATIONARITY_TABLE_STRIDE</code>)
and an optional <code>standardDeviations</code> (the reference distribution). The per-permutation standard deviations
match mgwr 2.2.1 to 3e-15 (CPU oracle) and 2e-3 (GPU). The bandwidth stays at the value the regression
selected (mgwr re-selects it for every permutation), and that value was selected on the observed data, so
the test is conditional on that selected bandwidth. <code>selectedBandwidth</code> is read from slot 1 (the selected value),
so it also works when the regression refined its bandwidth beyond the caller ladder. It is planar-only
(a great-circle <code>spatialContext</code> throws, with a hint to project first) and takes 1 to 7 predictors even
though the regression accepts 11. The cost is <code>O(P * n^2 * p^2)</code> with a full scan (no grid index).</p>
<p>A coefficient's observed spread and every requested permuted spread must be finite before its
pseudo p-value, exceedance count or simulated z score is published. If any is undefined, those
three fields are NaN. An undefined simulation is never treated as a non-exceedance. The simulated
mean and population standard deviation remain diagnostic summaries of the finite draws;
<code>summary.failedFitCount</code> sums failed local refits exactly and rounds the total once to the nearest
float32 value, with ties to even. For example, eight included locations
with five wholly failed permutations report 40 failed refits and NaN inference, rather than
an apparently significant <code>1 / 6</code> p-value. Clearing the failure on a later encoding restores
the usual add-one inference. A per-frame permutation count outside <code>[1, maximumPermutations]</code>
also gives NaN inference and NaN <code>summary.permutationCount</code>; it cannot certify a clamped test.
No simulated draws run for an invalid request: the observed distribution row remains available,
all simulated rows are cleared to NaN, and simulated mean/SD are NaN. Simulated moments are
centered on the first finite draw, so identical nonzero draws give SD zero and z NaN.</p>
<p>Observed and permuted spreads use power-of-two scaling when deviations risk overflow or
underflow. Extreme coefficients are scaled before subtraction, and tile merges carry one scale
word per column for both spread moments. The simulated mean, standard deviation and z score
then use ordinary float32 arithmetic: at extreme spread scales they can overflow or underflow
(SD Infinity or 0, z 0 or NaN), and the z numerator uses the rounded simulated mean, so two
adjacent simulated spreads <code>[1, 1 + 2^-23]</code> give z <code>0</code> and <code>2</code> rather than <code>-1</code> and <code>1</code> (roadmap
FIX-GWR-FINISH-SCALE). An observed coefficient
anchor with magnitude at least <code>2^24</code> can erase small differences between permuted estimates.
For that column, each draw centers on its first compacted location's refitted coefficient,
or on zero if that location cannot be fit. The merges preserve the serial order through
4,096 tiles.
Above that, they use the hierarchical pairwise order described below for row-tile reductions. The
per-batch partial budget and device binding limits can bind before the <code>2^24</code> tile limit.
Batch sizing budgets four commands per batch above 4,096 tiles (including the group pass),
and retains the historical three-command sizing through 4,096. For example, 262,143 permutations
at 4,097 one-row tiles and one predictor use 35 runs per batch and a 32,040-command upper estimate.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUGeographicallyWeightedRegressionNonstationarityTest */}</p>
<p><a href="/luma-contributors/fn/gwr-nonstationarity-test">View GWR nonstationarity test (formula)</a></p>
<p><a href="/luma-contributors/fn/gwr-nonstationarity-test">View GWR nonstationarity test (kernel)</a></p>
<p><a href="/luma-contributors/fn/gwr-nonstationarity-test">View GWR nonstationarity test (graph)</a></p>
<p>{/* parameters: GPUGeographicallyWeightedRegressionNonstationarityTest generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeographicallyweightedregressionnonstationaritytest-parameters"><code>GPUGeographicallyWeightedRegressionNonstationarityTest</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGeographicallyWeightedRegressionNonstationarityTest</code>.</p>
<ul>
<li>Packer: <code>getGPUGeographicallyWeightedRegressionParameterValues(settings, maximumBandwidthCount?)</code>, writes <code>getGPUGeographicallyWeightedRegressionParameterLength(...)</code> <code>float32</code> values.
<ul>
<li>Input port: <code>bandwidthParameters</code>.</li>
<li><code>maximumBandwidthCount</code> (<code>number</code>): Ladder capacity of the contributor (its <code>maximumBandwidthCount</code>).</li>
</ul>
</li>
<li>Packer: <code>getGPUPermutationParameterValues(settings, {maximumPermutations})</code>, writes <code>GPU_PERMUTATION_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>seed</code>, <code>permutationCount</code>; other settings in the shared layout are ignored.</li>
<li><code>options</code> (<code>{maximumPermutations?: number}</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeographicallyWeightedRegressionParameterValues</code>:</p>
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
<td><code>kernel</code> (optional)</td>
<td><code>'gaussian' | 'bisquare'</code></td>
<td>Weight kernel. Defaults to <code>'bisquare'</code>.</td>
</tr>
<tr>
<td><code>bandwidthMode</code> (optional)</td>
<td><code>'fixed' | 'adaptive'</code></td>
<td>Meaning of the ladder values. Defaults to <code>'fixed'</code>.</td>
</tr>
<tr>
<td><code>bandwidths</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>Candidate bandwidths: distances (<code>'fixed'</code>) or neighbour counts <code>k</code> (<code>'adaptive'</code>, rounded to integers). One value is a fixed bandwidth; several are searched by AICc (and refined, see <code>refinementPassCount</code>). With <code>bandwidthSearch: 'golden-section'</code> the first two values are the search bounds <code>[minimum, maximum]</code> (a value of 0 or less takes mgwr's default for that bound); further values are ignored.</td>
</tr>
<tr>
<td><code>significanceLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided significance level of the adjusted alpha and critical t value. Its float32 representation must be in (0, 1). Defaults to 0.05. Per frame.</td>
</tr>
</tbody>
</table>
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
<td>Integer number of permutations in <code>[1, maximumPermutations]</code>. Pass the contributor’s <code>maximumPermutations</code> to the packer to check this bound before uploading. For an invalid raw-buffer count, the test withholds inference and writes NaN to <code>summary.permutationCount</code>. The optional <code>output.status.approximation</code> is 1 for truncated Gaussian refits and 0 for bisquare or exact Gaussian refits.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="reading-regression-status-words">Reading regression status words</h3>
<p>Import the model-specific <code>...StatusFields</code> decoder with its producer from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Each accepts one numeric word and returns
<code>{code, name, ok, excluded, failed, converged}</code>; unknown words never imply success.
<code>converged: null</code> means that this vocabulary does not encode iterative convergence. Existing
string-returning decoders remain available. Read a uint32 port as uint32 before passing its word.</p>
<table>
<thead>
<tr>
<th>Decoder</th>
<th>Output scope and interpretation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>decodeGPUOrdinaryLeastSquaresStatusFields</code></td>
<td><code>output.status.code</code>, one model: 0 ok, 1 singular/ill-conditioned, 2 too few rows.</td>
</tr>
<tr>
<td><code>decodeGPUGeographicallyWeightedRegressionStatusFields</code></td>
<td><code>output.localStatus</code>, one focal row: 0 ok, 1 singular (including invalid bandwidth), 2 excluded. Selection/search state is separate.</td>
</tr>
<tr>
<td><code>decodeGPUGeographicallyTemporallyWeightedRegressionStatusFields</code></td>
<td>Dense/indexed GTWR <code>output.localStatus</code>, same row vocabulary; independent of the summary reader status.</td>
</tr>
<tr>
<td><code>decodeGPUMultiscaleGeographicallyTemporallyWeightedRegressionStatusFields</code></td>
<td>MGTWR <code>output.localStatus</code>, same row vocabulary. Row 0 does not certify backfit convergence: inspect <code>scores</code> and the separate bandwidth-search status.</td>
</tr>
<tr>
<td><code>decodeGPUMultiscaleGeographicallyWeightedRegressionStatusFields</code></td>
<td>MGWR <code>output.status.codes</code>, per result row: 0 converged, 1 excluded, 2 singular, 3 iteration limit with retained finite last estimate, 4 numerical failure. Component search exhaustion is a separate port.</td>
</tr>
<tr>
<td><code>decodeGPUGeneralizedGeographicallyWeightedRegressionStatusFields</code></td>
<td>GGWR <code>output.status.codes</code>, per result row: 0 converged, 1 excluded, 2 singular, 3 retained unfinished iterate, 4 numerical failure, 5 constant boundary response, 6 witnessed complete/quasi separation.</td>
</tr>
<tr>
<td><code>decodeGPUMultiscaleGeographicallyWeightedRegressionInferenceStatusFields</code></td>
<td><code>inference.output.status</code>, one inference result, independent of row success: 0 ok, 1 unsuccessful fit, 2 invalid inference.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialLagMaximumLikelihoodStatusFields</code> / <code>decodeGPUSpatialErrorMaximumLikelihoodStatusFields</code></td>
<td>Each model's <code>output.status.code</code>: 0 ok, 1 singular, 2 too few rows, 3 unusable fit. Code 3 combines nonfinite/incomplete inputs, invalid moments/intervals and (for lag ML) rejected optima; it cannot diagnose a unique cause. Inspect named summary/boundary/convergence fields.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialErrorGMStatusFields</code> / <code>decodeGPUSpatialTwoStageLeastSquaresStatusFields</code></td>
<td>Each model's <code>output.status.code</code>; GM code 3 also covers zero OLS residuals, while 2SLS code 1 combines singular and early nonfinite solves.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialRegressionDiagnosticsStatusFields</code></td>
<td>Diagnostics <code>output.status.code</code>, independently of fit: 0 ok, 1 singular, 2 too few rows, 3 degenerate/incomplete weights, 4 invalid residual variance/input.</td>
</tr>
<tr>
<td><code>decodeGPUInstrumentalVariablesCovarianceStatusFields</code></td>
<td>IV <code>output.status.code</code>, independently of fit success: 0 ok, 1 singular projection, 2 insufficient rows, 3 nonfinite input <strong>or computed covariance result</strong>, 4 invalid HAC kernel, 5 invalid leverage, 6 invalid clusters, 7 failed PSD certificate.</td>
</tr>
<tr>
<td><code>decodeGPURestrictedRegimeRegressionStatusFields</code></td>
<td>Restricted fit <code>output.status</code>, independently of <code>output.robust.status</code>: 0 ok, 1 insufficient rows, 2 restricted singular/nonfinite result, 3 unrestricted singular/nonfinite result. Codes 2/3 can follow successful solves when residual sums become nonfinite.</td>
</tr>
<tr>
<td><code>decodeGPUSeeminglyUnrelatedRegressionStatusFields</code></td>
<td>SUR system <code>output.status</code>: 0 ok, 1 insufficient rows, 2 singular design, 3 singular error covariance, 4 not converged with retained usable estimate (<code>failed: false</code>), 5 invalid parameters.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialSeeminglyUnrelatedRegressionStatusFields</code></td>
<td>Spatial SUR <code>spatial.output.status</code>, one word per equation: error-GM 0–3 plus 4 inadmissible weights; distinct from the SUR system status.</td>
</tr>
<tr>
<td><code>decodeGPUProbitRegressionStatusFields</code></td>
<td>Probit <code>output.status</code>: 0 passed both accepted/full-step convergence checks, 1 insufficient rows, 2 singular, 3 retained unfinished iterate, 4 certified separation/boundary or invalid nonbinary response. <code>tolerance</code> must be positive and at most <code>MAXIMUM_PROBIT_TOLERANCE</code> (1e-2). The per-coefficient accepted- and full-step certificate uses the smaller of the requested tolerance and 1e-5.</td>
</tr>
<tr>
<td><code>decodeGPUProbitSpatialDiagnosticsStatusFields</code></td>
<td>Probit <code>spatialDiagnostics.output.status</code>: 0 ok, 1 unsuccessful model, 2 invalid/incomplete weights, 3 degenerate test.</td>
</tr>
<tr>
<td><code>decodeGPUProbitSpatialLagStatusFields</code></td>
<td>Probit <code>spatialLag.output.status</code>: 0 ok, 1 model not converged, 2 singular first stage, 3 singular second stage, 4 rho out of range, 5 invalid weights.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialPanelRegressionStatusFields</code> / <code>decodeGPUSpatialPanelErrorMaximumLikelihoodStatusFields</code></td>
<td>Each panel model's <code>output.status.code</code>, using its underlying 2SLS/error-ML vocabulary; panel 2SLS code 2 also includes nonpositive residual degrees of freedom.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialPanelErrorDiagnosticsStatusFields</code></td>
<td>Panel-error <code>diagnostics.status</code>: 0 ok, 1 unsuccessful/incomplete pooled fit, 2 degenerate tests.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialPanelLagMaximumLikelihoodStatusFields</code></td>
<td>Panel-lag <code>output.status</code>: 0 converged, 1 invalid/incomplete inputs, 2 singular/invalid variance, 3 unfinished or lower-bound phi. Check boundary bits and covariance availability; code 3 is not a general retained-estimate certificate.</td>
</tr>
<tr>
<td><code>decodeGPUSpatialPanelHausmanStatusFields</code></td>
<td><code>hausman.status</code>: 0 ok, 1 unsuccessful fit, 2 invalid covariance difference.</td>
</tr>
</tbody>
</table>
<p>A retained iteration-limit estimate is not a converged fit. MGWR/GGWR and probit code 3, and
SUR system code 4, are explicitly separate from failed/excluded rows. ML code 3 instead marks
an unusable model; finite residuals retained on a rejection do not establish model success.
See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics">coverage contracts</a> for the separate covariance, probit and SUR
ports, and <a href="/luma-contributors/docs/api/gpu-spatial-analysis/panel-fixed-effects">panel fixed effects</a> for the panel 2SLS result domain.
SUR publishes its optional completed-fit count in <code>output.iteration.status.iterationCount</code>.
Probit's two optional spatial stages read <code>weights.status.overflow</code> and
<code>weights.status.complete</code>. Overflow or a zero completeness certificate suppresses that stage's
spatial results while the ordinary probit fit remains available.</p>
<p>Read each inference status independently. HAC kernel loss can leave 2SLS point coefficients,
structural residuals and classical summary diagnostics usable while its covariance status is 4
and robust SE/z/p columns are NaN. Restricted-regime robust status 0 additionally requires
an identified restricted fit with positive residual degrees of freedom, a valid complete kernel
when HAC is selected, and resolved positive-definite covariance for every tested contrast.
Its separate robust codes 1/2/3 mean unavailable restricted fit, invalid/incomplete kernel,
or invalid covariance/contrast rank, respectively; nonzero codes suppress all robust results.
The unrestricted comparison can fail without suppressing usable restricted robust inference.
Classical status 1 retains precedence when the unrestricted sample has insufficient residual
degrees of freedom, including when the attempted restricted solve also fails; robust status
then independently reports whether that restricted fit is usable.</p>
<p>Restricted-regime HAC compares <code>requiredCount</code> with the terminal CSR offset and allocation
capacity; a supplied <code>status.count</code> must equal that terminal offset. Zero <code>complete</code>, overflow,
candidate loss, nonzero <code>unresolvedCount</code> or an unconverged kernel suppresses robust inference
with status 2; clearing loss restores it. <code>uncertainCount</code> counts fallback-resolved
classifications and alone does not suppress inference. Unresolved contrast pivots, rank-one
joint contrasts or exact-fit residual roundoff report robust status 3, covariance NaN and
Wald rows <code>[NaN,0,NaN]</code>. Identified small-residual and dense-kernel contrasts remain usable.
CPU certification uses order-independent response medians and a conditioned predictor basis
when intercepts vary; predictor medians and row-position maps are computed once. GPU
certification projects signed influences into the contrast basis before taking absolute values;
tile error applies after CSR cancellation. Optional robust inference stores <code>2*k+3</code> float32
score words per original response row for <code>k</code> restricted coefficients, including masked rows.
That binding can limit row count alongside the predictor binding and total 2^24-row limit.
Panel-error diagnostic status is likewise separate from the ML fit: code 1 suppresses pooled
tests after entity-weight loss, and code 2 suppresses degenerate tests, including exact pooled
zero RSS or unresolved projected spatial-fit information. A usable ML fit alone does not certify
these tests. Positive <code>complete</code> certificates have inverse polarity to overflow flags; an
absent optional certificate never supplies evidence that missing candidates were complete.</p>
<h3 id="gpuspatialregressiondiagnostics"><code>GPUSpatialRegressionDiagnostics</code></h3>
<p>Tests an ordinary least squares fit for spatial dependence with LM-lag, LM-error, robust, SARMA and residual Moran's I tests.</p>
<p><a href="/luma-contributors/fn/spatial-regression-diagnostics">View Spatial regression diagnostics (result)</a></p>
<p>Maximum: <code>rows * (predictorCount + 3)</code> is at most <code>getGPUSpatialRegressionDiagnosticsMaximumRowTableValueCount(device)</code> (2^25 on a default device); the per-tile moment table is at most <code>getGPUSpatialRegressionDiagnosticsMaximumTileMomentCount(device)</code> values.</p>
<p>Spatial diagnostics for an OLS fit (spreg <code>LMtests</code> and <code>MoranRes</code>): LM-lag, LM-error, robust LM-lag,
robust LM-error, LM-SARMA, and Moran's I of the residuals (mean, variance, z, two-sided normal p).</p>
<ul>
<li>Props: <code>weights</code> (a square <code>GPUSpatialWeights</code>; any sparsity pattern is accepted, directed kNN included,
and row-standardized weights work; <code>W'</code> is formed with <code>GPUSpatialWeightsTranspose</code>),
<code>predictors</code> (row-major <code>n x k</code>, no intercept), <code>response</code>, <code>residuals</code> (OLS residuals with intercept,
for example <code>GPUOrdinaryLeastSquares</code> <code>output.residuals</code>), <code>predictorCount</code> (1 to 15), optional <code>mask</code>,
<code>restandardizeRows</code>, <code>tileRowCount</code> and <code>output: {tests, summary, status: {code}}</code>.</li>
<li>Masked and missing fits: a row is analyzed when its <code>mask</code> entry is not zero and its response, residual
and predictors are finite; pass the OLS <code>mask</code> and the NaN residuals of excluded rows do the rest. Excluded
rows are removed from the whole analysis: <code>n</code>, <code>S0</code>, <code>T</code>, every Gram matrix and every <code>W</code>-product run over
the fitted rows, and links from fitted rows to excluded rows are dropped. That is <code>libpysal.weights.w_subset</code>
on the fitted ids. With <code>restandardizeRows: true</code> each fitted row's remaining weights are rescaled to sum
to 1 (<code>w_subset</code> then <code>transform = 'r'</code>; use it after masking row-standardized weights); the default
keeps the surviving weights as given. Rows left with no fitted neighbor keep an all-zero row. Results
match spreg 1.9.1 <code>OLS(..., spat_diag=True, moran=True)</code> on the fitted subset in both modes.</li>
<li><code>tests</code> (18 f32): six rows of <code>[statistic, df, p]</code>: LM_LAG, LM_ERROR, ROBUST_LM_LAG, ROBUST_LM_ERROR
(df 1), LM_SARMA (df 2) and MORAN_RESIDUALS (the statistic is z, the df slot is 0, p is two-sided). The
row index constants are <code>GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_*</code>.</li>
<li><code>summary</code> (13 f32): <code>n</code> (analyzed rows), <code>sigma2 = e'e / n</code>, <code>T = tr(W'W + WW)</code>, <code>J</code>, <code>S0</code>, Moran <code>I</code>,
<code>E[I]</code>, <code>Var[I]</code>, <code>z</code>, <code>p</code>, <code>e'We</code>, <code>e'Wy</code> and <code>EXCLUDED_ROW_COUNT</code> (<code>..._SUMMARY_*</code>). The excluded
count is a summary slot, not a status port, because <code>status.code</code> is this operator's single result code; it is
also written when the status is not 0. Before this change a masked fit reported status 4 for the whole
result.</li>
<li>The spatial regression recipe publishes one <code>uint32</code> solver <code>code</code> and one
<code>status.invalidCount</code> for each of its OLS and diagnostics stages. The OLS count comes from the
number of rows outside its complete cases. The diagnostics count also reflects any rows with
unusable OLS residuals. Optional GWR publishes one <code>rowCodes</code> value per observation.</li>
<li><code>status.code</code>: 0 ok, 1 singular, 2 too few analyzed rows (<code>n &#x3C;= predictorCount + 2</code>, also a failed OLS fit; OLS
itself fits <code>n = predictorCount + 2</code> rows, so on exactly that many rows the fit succeeds and the diagnostics do not),
3 incomplete weights (<code>weights.status.overflow</code> or <code>candidateOverflow</code>) or degenerate weights,
4 non-finite moments or exactly zero residuals. Incomplete weights suppress every test statistic
and p-value, and the recipe returns specification decision 4 (undetermined). Both operation forms
accept the optional weights status inputs and recover when the flags clear. Failed tests have NaN
statistics and p-values; degrees of freedom and analyzed/excluded row counts remain defined.
Conditioning slots are not reported here (see the OLS fit).
The direct GPU contributor also treats a supplied <code>weights.status.complete = 0</code> or
<code>requiredCount</code> above the retained terminal offset, supplied <code>count</code> or capacity as loss
with code 3, even beside clear overflow flags. A missing optional certificate is not a
supplied completeness guarantee. Captured certificate contents are reread each submission.</li>
</ul>
<p>Diagnostics and both operation forms capture the declared input and output maps, including nested
weights/status fields and inherited getters, at construction. Mutating the caller's maps later
cannot remove a loss input or redirect the validated output; buffer contents remain per-run data.</p>
<p>Sums are fixed-order tile sums with a pairwise merge on centered columns, and the solve is a unit-diagonal
scaled Cholesky, so there are no atomics and no readback. Moran's variance and <code>J</code> are f32 with
cancellation (about 1e-2 relative on the variance and z). The statistics match spreg 1.9.1 (<code>OLS</code> with
<code>spat_diag</code> and <code>moran</code>) on a lattice, a symmetrized kNN scene and two directed row-standardized kNN scenes
(<code>k = 3</code>, 60 and 90 rows, asymmetric patterns) to 2e-3 relative. Earlier versions accumulated <code>W'Z</code> over each
row's own neighbors only, which biased the Moran variance for asymmetric patterns; that is fixed.</p>
<p>The fitted-lag contribution to <code>J</code> is accumulated as a squared projection-residual norm rather
than a difference of squared norms. Both its right-hand side and residual pass subtract the same
observed fitted-lag origin before projection, retaining variation under a large response offset.
When the original Moran trace expression is within 64 machine epsilons of cancellation, both
forms reevaluate variance as <code>2(n/S0)^2 ||MSM - tr(MS)M/d||²_F / [d(d+2)]</code>, where
<code>S=(W+W')/2</code>, <code>M</code> removes the design and <code>d=n-p</code>. An observed complete-graph component is removed
before projection to preserve tiny perturbations. Exact degeneracy gives variance zero and NaN
z/p; a small positive variance retains inference. This fallback costs <code>O(n² p)</code> work (plus sparse
weight lookups) and <code>O(np+p²)</code> GPU storage, and runs only for cancellation-sized trace results.</p>
<p>The 16-row <code>spatial-regression-diagnostics-audit.oracle.py</code> cases use dense annihilator matrices
for all six tests and every summary slot, with masked rows, repeated predictor rows, islands,
both remaining-weight conventions, shifted predictors and response rescaling. Node and headless
audit specs compare against the same committed independent values.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUOrdinaryLeastSquares, GPUSpatialRegressionDiagnostics, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUOrdinaryLeastSquaresProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialRegressionDiagnosticsProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquaresProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">residuals</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUOrdinaryLeastSquaresProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'residuals'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>}};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> diagnostics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialRegressionDiagnosticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">mask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">coefficients</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">standardErrors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">tStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">residuals</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">olsSummary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> olsCode</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> diagnostics;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">tests</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> diagnostics.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> code</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> diagnostics.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUOrdinaryLeastSquares</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({predictors, response, mask, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coefficients, standardErrors, tStatistics, summary: olsSummary, residuals, status: {code: olsCode}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialRegressionDiagnostics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, predictors, response, residuals, mask, restandardizeRows: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {tests, summary, status: {code}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUSpatialRegressionDiagnostics */}</p>
<p><a href="/luma-contributors/fn/spatial-regression-diagnostics">View Spatial regression diagnostics (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-regression-diagnostics">View Spatial regression diagnostics (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-regression-diagnostics">View Spatial regression diagnostics (graph)</a></p>
<h3 id="weight-completeness-in-spatial-model-fits">Weight completeness in spatial model fits</h3>
<p><code>GPUSpatialErrorGM</code>, <code>GPUSpatialTwoStageLeastSquares</code>, <code>GPUSpatialWeightsTraces</code>,
<code>GPUSpatialLagMaximumLikelihood</code> and <code>GPUSpatialErrorMaximumLikelihood</code> read the supplied
weights' <code>status.overflow</code> and <code>status.candidateOverflow</code> on every submission. A supplied
<code>status.complete</code> is a positive certificate: zero means loss even when both overflow flags
are clear; nonzero does not override another loss signal. A missing certificate supplies no
evidence of completeness and is not required. For chunked weights the direct GPU contributors
read both the root status and each chunk's status. If any loss word is nonzero or a supplied
certificate is zero,
all dependent float outputs are NaN; fitted models also publish <code>status.code = 3</code> (unusable,
non-finite/suppressed result) and clear <code>status.converged</code> when present. Traces suppress
<code>infinityNorm</code>, powers, sums, standard errors and Gram traces; <code>approximation</code> retains its
sampling meaning. A later clean submission recomputes usable outputs on the same graph.
Count-only status is also honored: <code>requiredCount > count</code> or a requirement above the terminal
CSR offset proves loss, even when spare allocated slots exist. Chunk-root retained count is the
saturating sum of child terminal offsets; each child is also checked separately. Aggregate
capacity and retained sums saturate at <code>0xffffffff</code>, the largest uint32 requirement. Counts alone never certify intermediate
candidate completeness; any supplied loss flags are still checked.
Suppression writes only the documented logical entries in each output view. Spare caller
capacity beyond those entries is preserved, including trailing table, summary, residual and
trace values; scalar status outputs write only their first word.
Only the status fields declared by each contributor are captured or written: traces expose
<code>approximation</code>, GM and 2SLS expose <code>code</code>, and likelihood fits expose <code>code</code> and optional
<code>converged</code>. Additional fields on a wider caller status map are ignored.
Trace status always has the declared named-map shape, including when the caller's map happens
to expose a <code>buffer</code> property; scalar-view handling is reserved for ports that declare it.
Both likelihood contributors require any <code>powerTraceStandardErrors</code> destination to be packed
float32 with at least <code>maximumPower</code> entries. Invalid destinations are rejected at construction,
so a corrected destination can be declared on the same graph with the same contributor ID.</p>
<p>The GPU named operation forms and CPU twins currently require a complete CSR without a
<code>weights.status</code> map. They reject status-bearing weights explicitly, including chunk statuses,
because those forms have no loss-flag input ports. Use the direct GPU contributors to consume
producer ports with per-submission loss flags. Do not remove the flags from a possibly incomplete port.
When importing weights into another graph, import the producer's status buffers along with the
CSR arrays. If a different producer does not write a previously used loss flag, clear that flag
before each submission of the replacement producer, including reuse of a cached graph.
The spatial-regression recipe uses the separate diagnostics contributor, which already handles
its own weights loss flags.
Diagnostics and residual Moran also honor retained-count loss: diagnostics return code 3,
the recipe reports decision 4 (undetermined), and spatial statistics are unavailable. Named
GPU/CPU diagnostics accept <code>weights.status.count</code> and <code>weights.status.requiredCount</code> graph names.</p>
<p>These five contributors capture declared props (including inherited getters), nested output/status
maps, weights maps and chunk boundaries at construction. Later edits to those maps do not move
validated bindings; GPU buffer contents remain per-frame inputs.</p>
<p>The five regression lens scenarios capture both <code>weightsOverflow</code> and the contiguity producer's
<code>weightsCandidateOverflow</code>. The readback-to-record boundary refuses either loss word even when
the other is zero, so an incomplete adjacency cannot become a recorded result.</p>
<h3 id="gpuspatialtwostageleastsquares"><code>GPUSpatialTwoStageLeastSquares</code></h3>
<p>Estimates a spatial lag model by two-stage least squares, instrumenting the lagged response with neighbouring predictors, and tests the residuals.</p>
<p><a href="/luma-contributors/fn/spatial-two-stage-least-squares">View Spatial 2SLS (result)</a></p>
<p>The spatial lag model <code>y = rho W y + X b + e</code> by two-stage least squares (spreg <code>GM_Lag</code> with <code>w_lags = 1</code>),
with instruments <code>[1, X, WX]</code>. Props: <code>weights</code>, <code>predictors</code>, <code>response</code>, <code>predictorCount</code> (1 to 8 with
<code>instrumentOrder: 1</code>, 1 to 5 with <code>instrumentOrder: 2</code>: the constant is centered out, so the solve factors <code>(order + 1) k</code>
instrument columns in a 16-wide Cholesky; the order-2 cap was previously 8 in the check but failed when building the
graph), optional <code>tileRowCount</code>, <code>instrumentOrder</code>, <code>robust</code> and <code>output: {table, summary, status: {code}, residuals?}</code>.
Construction permits <code>tileCount = ceil(rows / tileRowCount) &#x3C;= 2^24</code>, subject to device binding limits.
Above 4,096 tiles the sum and norm merges use the hierarchical order below.
<code>GPUSpatialTwoStageLeastSquaresOperation</code> applies this check when lowered to its GPU contributor.
The CPU twin ignores GPU tiling. In <code>computeSpatialWeightsTracesOnCPU</code>, a CSR with
<code>offsets</code>, <code>neighbors</code> and <code>weights</code> is one numerical matrix even when it also carries
recursive loss metadata in <code>chunks</code>. Loss evidence at the root and in metadata children
is still checked. Numerical chunked input instead supplies <code>rowCount</code> and contiguous
<code>{rowStart, rowCount, weights}</code> chunks covering every row; only this numerical chunked
layout rejects Gram traces.</p>
<p>The named CPU trace operation refuses completeness certificate ports, including flat overflow
and count aliases; use the pure function with concrete certificates or the GPU contributor with
GPU status views.
No kernel binds more than 8 storage buffers.
<code>robust: {method: 'HC0' | 'HC1' | 'HC2' | 'HC3' | 'CLUSTER' | 'HAC', kernel?, clusters?, clusterCount?, output: {covariance, status: {code}}}</code> replaces the standard errors, z
statistics and p-values of <code>table</code> by those of a heteroskedasticity-consistent, one-way clustered CR1 or spatial HAC covariance
(<code>GPUInstrumentalVariablesCovariance</code>; HAC needs <code>kernel</code>, a symmetric positive semidefinite weights CSR with a unit
diagonal, distinct from the model weights) and writes the full <code>(k + 2) x (k + 2)</code> covariance and its own status.
The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/instrumental-variables-covariance">instrumental-variable covariance guide</a> defines the
HC corrections, projected-design leverage, cluster-key limits, PSD certificate and every solver
status for the direct contributor and both operation forms.
The HAC kernel's <code>status.overflow</code> and <code>status.candidateOverflow</code> suppress only robust inference
with covariance code 4; point estimates and classical diagnostics remain available. Both named
operation forms accept loss graph-value names under <code>robust.kernel.status</code> and recover when the
flags clear on a later run. The pure CPU function accepts the corresponding arrays at the same path.
Count-proven HAC loss has the same covariance code 4 and preserves the point fit. Named forms
also accept <code>robust.kernel.status.count</code> and <code>robust.kernel.status.requiredCount</code>. The pure CPU
function compares the requirement with retained CSR slots.
The direct GPU HAC path also consumes a supplied <code>robust.kernel.status.complete</code>: zero
suppresses covariance with code 4 even if the overflow flags are clear and counts fit.
The model's coefficients, structural residuals and classical summary remain usable; the robust
covariance and table SE/z/p columns become NaN. Clearing kernel loss restores inference on a
later submission without changing the point fit. Use only the status input names declared by
the selected operation form; a direct GPU kernel's nested certificate is a separate port.
The point estimates and the <code>summary</code> diagnostics keep their classical definitions. The displayed
lens and its classical formula retain the default without <code>robust</code>. Its recorded <code>robust.method</code>
choice is <code>none</code>, explicitly distinguishing classical covariance from the optional robust methods.
<code>instrumentOrder: 2</code> (compile-time, default 1) adds <code>W^2 X</code> (spreg <code>w_lags=2</code>, instruments <code>[1, X, WX, W^2 X]</code>), evaluated per row from the two-hop neighborhood with no extra buffers; it is pinned to spreg
1.9.1 <code>GM_Lag(w_lags=2)</code> on three scenes.</p>
<ul>
<li><code>table</code>: <code>(k + 2) x 4</code> f32 rows of <code>[coefficient, se, z, two-sided normal p]</code> in spreg order: the
intercept, then <code>X</code>, then <code>rho</code> last.</li>
<li><code>summary</code> (16, <code>GPU_SPATIAL_TWO_STAGE_LEAST_SQUARES_SUMMARY_*</code>): <code>n</code>, <code>sigma2 = u'u / n</code> (spreg <code>sig2n</code>, the <code>GM_Lag</code>
default), <code>u'u</code>, the pseudo R2 (squared correlation of <code>y</code> and <code>y - u</code>), Moran's <code>I</code> of <code>u</code>, the
Anselin-Kelejian statistic and its p-value (slots 0 to 6). The statistic follows spreg <code>akTest(case='gen')</code>; any
sparsity pattern is accepted (<code>W'u</code> comes from <code>GPUSpatialWeightsTranspose</code>), and it matches spreg 1.9.1 on
directed kNN scenes. The total weight <code>S0</code> cancels from the statistic, which is computed as
<code>(u'Wu / sigma2)^2 / (T + 4 a / sigma2)</code>: for signed weights whose total is zero the statistic is defined
(0.95057 on an eight-row scene with weights of +1 and -1, as the cancelled formula on spreg's fit; it was
NaN), while Moran's <code>I</code>, which divides by <code>S0</code>, is NaN. Diagnostics (slots 7 to 15; none changes <code>status</code>):
<ul>
<li>Conditioning of the second stage: the Belsley condition number of the raw <code>[1, PZ]</code> Gram matrix (<code>Z = [X, Wy]</code>,
<code>P</code> the projection on the instruments), the correlation condition number of <code>Z'PZ</code> and its largest variance
inflation factor, the correlation condition number of the instrument system <code>H'H</code> (the instrument-projection
system), and a precision warning (1.0) when either correlation condition number exceeds 1e4 (float32
normal equations may have lost three of seven digits). Computed by the Jacobi eigenvalue routine of
<code>spatial-regression-solve</code>.</li>
<li>First-stage strength: the classical joint F statistic and the partial R2 of the excluded instruments (<code>WX</code>, and
<code>W^2 X</code> for order 2) in the regression of <code>Wy</code> on <code>[1, X, WX, ...]</code>; <code>F = ((ESS_full - ESS_restricted) / (m - k)) / (RSS_full / (n - m - 1))</code>, partial R2 <code>= (ESS_full - ESS_restricted) / (TSS - ESS_restricted)</code>. The usual
weak-instrument rule of thumb is <code>F &#x3C; 10</code>. Both are the non-robust (homoskedastic) forms and are pinned to a numpy
computation of the same definitions. F is NaN when the first-stage denominator has no
residual degrees of freedom (<code>n &#x3C;= m + 1</code>); the point fit and partial R2 can remain valid.</li>
<li>Admissibility of <code>rho</code>: <code>||W||_inf</code> (largest absolute row sum) and a flag that is 1.0 when <code>|rho| ||W||_inf >= 1</code>,
that is when <code>I - rho W</code> is not guaranteed invertible and the reduced form and impacts are unreliable
(<code>(-1, 1)</code> for a row-standardized <code>W</code>; sufficient, not necessary, for other <code>W</code>). It is a flag, not a failure:
2SLS is unconstrained, the estimate is still reported, and the reader decides what a boundary or explosive <code>rho</code>
means for the model.</li>
</ul>
</li>
<li><code>status.code</code>: 0 ok, 1 singular or ill-conditioned (including non-finite inputs, and a predictor that is constant
at float32 resolution, as for the other estimators), 2 too few rows, 3 non-finite sums or results suppressed for incomplete weights.</li>
<li><code>residuals</code>: the structural residuals <code>u = y - Z delta</code>, which can be passed to later diagnostics. They are
formed on the centered columns and sum to zero: the part of each mean that float32 cannot hold is carried
through the fit, and the moments are corrected to moments about the true means.
A late failure can retain finite GPU residuals, including a saturated fit with code 2; check
the point-fit code before passing them to downstream diagnostics. Spare output capacity is
allowed; robust covariance consumes only the active row prefix and preserves its view offset.
The explorer and showcase write separate map display buffers under the same submission's
fit code: failed fits display no residuals. Showcase tooltips use the code read with each result
and suppress failed-fit residuals; a later successful submission restores both displays.</li>
<li>The lag of the response is formed about the response mean, <code>W y = W (y - c) + c s_i</code>, with the row sums <code>s_i</code>
of the float32 weights carried exactly (rows without neighbours included); a sum of <code>w * y</code> over the raw
response is rounded to a float32 step of the response, which cost up to 4.2% of <code>sigma2</code> and 45% of the
Anselin-Kelejian statistic for residuals of 0.002 to 0.004 around 10,000.</li>
<li>One step of iterative refinement follows the solve (three more nodes). The float32 solve lands a few float32
steps of <code>rho</code> from the estimate. Where the lag differs between rows by the response mean (rows without
neighbours, row sums that differ) the two-stage <code>rho</code> is not at the minimum of <code>u'u</code>, and three and five such
steps were 3% and 0.8% of <code>sigma2</code> (the float32 value nearest to the estimate would have cost 0.07% and
0.03%: it was the solve, not the resolution of <code>rho</code>). The refinement forms the residuals at the float32
coefficients without the rounding of their products, sums <code>H'u</code> and solves the same system for the
correction. The correction is kept beside the float32 coefficients: <code>residuals</code>, <code>sigma2</code>, the standard
errors and the Anselin-Kelejian statistic are those of the corrected estimate, and <code>table</code> holds the float32
nearest to it.</li>
<li>Measured on the test GPU against spreg <code>GM_Lag</code> and a centered float64 solve, for residuals of 0.002 to
0.004 around 10,000:
<ul>
<li>rows that share a row sum, exactly or up to the rounding of the weights (ring at 0.5, six neighbours at
float32 1/6, binary weights with row sum 2, row sums of 1 and 1.0000000298, <code>rho</code> 0.2 to 0.8, and a second
predictor near 4,096): <code>sigma2</code> within 2.8e-6, the Anselin-Kelejian statistic within 2.4e-4, <code>rho</code> within
6e-4 standard errors;</li>
<li>row sums that differ with such a response: three rows without neighbours, <code>sigma2</code> within 9.2e-6 and the
statistic within 9.1e-6; row sums of 2 and 3, 9.5e-7 and 4.9e-7;</li>
<li>slopes two hundred times the residual deviation over the predictor range: <code>sigma2</code> within 1.6e-4, because
the fitted values are rounded to about 1% of a residual.
<code>W X</code> (the instruments) is still summed from the raw predictors.</li>
</ul>
</li>
</ul>
<p>The coefficients, standard errors, <code>sigma2</code>, pseudo R2 and Anselin-Kelejian statistic match spreg on a
144-row scene within 5e-3 (coefficients) to 2e-2 (z, AK). The default standard errors are the classical
<code>sigma2 (Z'PZ)^-1</code>; the <code>robust</code> prop gives HC0/HC1/HC2/HC3, clustered CR1 or spatial HAC ones.
<code>GM_Combo</code> and maximum-likelihood models are not provided here. For the spatial error model see
<a href="#gpuspatialerrorgm"><code>GPUSpatialErrorGM</code></a>.</p>
<p>The 12-row <code>spatial-two-stage-least-squares-audit.oracle.py</code> fixtures independently form the dense
SVD instrument projector, classical and robust covariance matrices, first-stage strength and
Anselin-Kelejian diagnostics. Both instrument orders include repeated predictor rows, an island,
response rescaling and shifted predictors. Node and headless audit specs compare every output
against these literals.</p>
<p><code>getGPUSpatialTwoStageLeastSquaresModelResult(readback, {predictorCount?, predictorNames?})</code> turns the read-back <code>table</code>, <code>summary</code>
and <code>status</code> into the shared <code>GPURegressionModelResult</code>: rows <code>CONSTANT</code>, the predictors and <code>W_y</code> (role
<code>'spatial-lag'</code>), z statistics with float64 normal p-values, <code>sigmaSquaredMaximumLikelihood = u'u / n</code> (the scale
of the standard errors, <code>standardErrorSigmaSquared: 'maximum-likelihood'</code>), <code>pseudoRSquared</code>, no likelihood,
<code>tests.anselinKelejian</code> and conditioning (the correlation condition number is the larger of the second-stage
and instrument values, so <code>illConditioned</code> equals the precision warning).
For a robust table, also supply <code>readback.robust: {method, status}</code> (present on the pure CPU result).
The decoder labels its errors <code>'robust'</code> and returns a separate <code>covarianceInference</code> method and
status. The point-fit <code>status.ok</code> remains independent of covariance success or failure.</p>
<p>Import <code>GPUSpatialTwoStageLeastSquaresReadbackInput</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to type the reader's input. Both <code>status</code> and
<code>robust.status</code> accept a <code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code>.
<code>getGPUSpatialTwoStageLeastSquaresDiagnostics(summary)</code> returns the first-stage F, partial R2, <code>||W||_inf</code> and the
<code>rho</code> admissibility flag. The flag is <code>false</code> for a measured 0, <code>true</code> for a measured 1, and
<code>null</code> when unavailable (including the NaN summary of an incomplete-weight fit with code 3).
Pass the fitted <code>predictorCount</code> when the read-back table has spare capacity; only the active
<code>(predictorCount + 2) * 4</code> prefix is decoded. Omit it only for an exact-length table. Predictor
names label columns and do not determine the fitted count.</p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUSpatialTwoStageLeastSquares */}</p>
<p><a href="/luma-contributors/fn/spatial-two-stage-least-squares">View Spatial 2SLS (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-two-stage-least-squares">View Spatial 2SLS (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-two-stage-least-squares">View Spatial 2SLS (graph)</a></p>
<h3 id="gpuspatialweightstraces"><code>GPUSpatialWeightsTraces</code></h3>
<p>Computes the traces and sums of powers of a weights matrix, the inputs of spatial log-determinants and impacts.</p>
<p><a href="/luma-contributors/fn/spatial-weights-traces">View Weights traces (result)</a></p>
<p>Powers of a spatial weights matrix: <code>powerTraces[q-1] = tr((W/s)^q)</code> and <code>powerSums[q-1] = 1' (W/s)^q 1</code> with normalization scale <code>s = output.infinityNorm</code>. <code>infinityNorm</code> is the scale used to form powers:
it retains the largest float32 absolute row sum when that sum is positive and finite, and uses 1
when the computed norm is zero or nonfinite. With a positive finite norm, the series runs in
<code>rho * s</code> with bounded normalized powers. Powers cover
<code>q = 1..Q</code>. These are the inputs of the spatial-lag log-determinant <code>ln|I - rho W| = -sum_q rho^q tr(W^q) / q</code>
and of the impact multipliers (see <code>GPUSpatialLagImpacts</code>).
For example, one <code>3.2e38</code> edge per row gives a GPU scale near <code>3.19999998e38</code>. At a scale of
2¹²⁶ or greater, the GPU’s division path rescales both operands to keep the reciprocal normal.</p>
<p>For optional cubic and quartic Gram probe moments, the GPU checks the exponents of live nonzero
weights and the row norm. It keeps the original scalar calculation when the operands are normal
and the exponent bounds, including headroom for edge, row and probe reductions, fall within
<code>[-114, 123]</code>. All-zero weights also take the scalar route. Otherwise it uses raw weights and
carries separate exponents through the reductions. For <code>x = Wz</code>, the protected probe terms are
<code>x'(Wx)</code> and <code>||W'x||²</code>. The significands and published results have float32 precision. Final
results can still overflow at publication, and the other two Gram moments use raw float32 products.</p>
<p>Props: <code>weights</code> (any square CSR: asymmetric,
not standardized, self-loops allowed), <code>maximumPower</code> (<code>Q</code>, compile-time, 1 to 256), optional <code>mode</code>,
<code>probeCount</code>, <code>parameters</code> (per-frame <code>[seed]</code>, <code>getGPUSpatialWeightsTracesParameterValues({seed})</code>; omitted means seed 0),
<code>includeGramTraces</code>, <code>tileRowCount</code>, <code>probeBatchSize</code> and
<code>output: {powerTraces, powerSums, gramTraces?, status?: {approximation?}, infinityNorm?}</code> (float32 views of at least <code>Q</code>, <code>Q</code>, 4 values
and a uint32 scalar).
Construction permits at most <code>REGRESSION_TILE_MAXIMUM_TILE_COUNT</code> (<code>2^24</code>) tiles, in both exact and stochastic modes,
subject to device binding limits. Above 4,096 tiles sum and maximum partials use hierarchical merges.
For whole weights the count is <code>ceil(rows / tileRowCount)</code>; for chunked weights it is the sum of
<code>ceil(chunk.rowCount / tileRowCount)</code> over chunks. The default whole-CSR layout targets 1024 tiles;
explicit one-row tiles and chunk boundaries can exceed that target without hitting a 4,096-tile ceiling.
<code>GPUSpatialWeightsTracesOperation</code> applies the same check during lowering, including chunked inputs.
The CPU twin ignores GPU tiling. In <code>computeSpatialWeightsTracesOnCPU</code>, a CSR with
<code>offsets</code>, <code>neighbors</code> and <code>weights</code> is one numerical matrix even when it also carries
recursive loss metadata in <code>chunks</code>. Loss evidence at the root and in metadata children
is still checked. Numerical chunked input instead supplies <code>rowCount</code> and contiguous
<code>{rowStart, rowCount, weights}</code> chunks covering every row; only this numerical chunked
layout rejects Gram traces.</p>
<p>The named CPU trace operation refuses completeness certificate ports, including flat overflow
and count aliases; use the pure function with concrete certificates or the GPU contributor with
GPU status views.
The contributor captures chunk boundaries and nested weight-view references at construction;
later edits to the caller's chunk array or port maps do not change the validated dispatch layout.
GPU buffer contents remain per-frame inputs.</p>
<ul>
<li><code>mode: 'exact'</code> runs one unit-vector chain <code>v_q = W v_{q-1}</code> per row and sums the diagonal entries
<code>v_q[i]</code>: exact up to float32 rounding. With mode omitted, it is selected for at most 4,096
total rows (<code>GPU_SPATIAL_WEIGHTS_TRACES_AUTO_EXACT_MAXIMUM_ROWS</code>); above that the default is
stochastic. Explicit <code>mode: 'exact'</code> accepts at most 16,384 total rows
(<code>GPU_SPATIAL_WEIGHTS_TRACES_EXACT_MAXIMUM_ROWS</code>), subject to the command and device limits.
The work is <code>rows * Q * nnz</code>, which at 4096 rows,
<code>Q = 256</code> and 8 neighbors is about 3e10 multiply-adds in about 520 dispatches, while 16384 rows (the limit
of an explicit <code>'exact'</code>) already costs 8200 dispatches and 5e11 multiply-adds.
<code>GPUSpatialWeightsTraces.getExecutionPlan(props, device.limits)</code> checks the selected route,
chunk-local tiles, probe scratch, command schedule and device bindings before construction.</li>
<li><code>mode: 'stochastic'</code> is Hutchinson estimation with <code>probeCount</code> (default 64) Rademacher probes from Philox
(counter <code>(probe, row / 4, 0, 'PROB')</code>, key <code>(seed, 'TRAC')</code>, the seed read on the GPU, so changing it never
recompiles; a seeded run is reproducible and
the test-only CPU reference in <code>modules/analysis/test/reference</code> replays the same probes). The standard error of <code>tr(A)</code> is at most
<code>sqrt(2 / probeCount) ||A||_F</code>. <code>output.status.approximation</code> is 1 (it is 0 in exact mode).</li>
<li><code>powerSums</code> is always exact: one chain from the ones vector.</li>
<li><code>gramTraces</code> (when <code>includeGramTraces</code>, 4 values) are <code>[tr(W'W), tr(W'W W), tr((W'W)^2), sum_i c_i^2]</code> with
<code>c_i = sum_l w_li^2</code>: the moments of the Kelejian-Prucha and Anselin-Kelejian variance formulas. <code>tr(W'W)</code> and
<code>sum c_i^2</code> are exact sums (the column sums use <code>GPUSpatialWeightsTranspose</code>); the other two are
<code>E[(Wz)'(WWz)]</code> and <code>E[||W'(Wz)||^2]</code> over the same probes, exact in exact mode.</li>
</ul>
<p>Probes run in batches whose two ping-pong vectors stay within 64 MiB. Every dot product is a fixed-order tile
sum with a pairwise merge, so there are no float atomics and results are bit-identical across batch sizes and
runs. The shaders do not depend on the power, the batch or the probe index: per-power and per-batch tables
are 64-element aligned sub-views and a GPU batch table holds each batch's first probe and probe count, so
the pipeline count does not grow with <code>maximumPower</code> or the number of batches. A <code>W</code> with spectral radius above 1 grows as <code>radius^q</code> and can overflow float32 for large <code>Q</code>.</p>
<p>Row-tile merge order (also used by error GM, 2SLS and both likelihood estimators): through 4,096
tiles, existing nodes, IDs and summation order are unchanged. Above 4,096, consecutive groups of
at most 4,096 tiles reduce independently, in tile order. Each sum uses a binary-counter cascade:
merge equal-size blocks as each tile arrives, then fold leftover blocks from smallest to largest.
Apply that same cascade to the group totals in group order. Maximum slots use maxima at both levels.
The additional binding holds <code>ceil(tileCount / 4096) * termCount</code> float32 words, included in allocation
preflight. Two levels support <code>REGRESSION_TILE_MAXIMUM_TILE_COUNT = 4096^2 = 2^24</code> tiles, so the tile
limit does not bind before the float32 row-count limit, including one row per tile. Device buffer
limits and each contributor's other work limits still apply. Results are reproducible for a fixed layout.
<code>estimatedCommandNodeCount</code> on weights traces, error GM and both likelihood contributors includes chunk
dispatches, probe batches, group passes and nested fit/trace work. Construction rejects estimates
above the shared 32,768-command budget before declaring resources. Reduce powers or probe counts,
increase <code>probeBatchSize</code> where available, or combine small CSR chunks to reduce command count.
The two-level tile limit does not grant an exception to this separate budget.</p>
<p>CPU float64 helpers: <code>getSpatialLogDeterminantFromTraces(rho, powerTraces, infinityNorm)</code>, <code>getSpatialMultiplierTraceFromTraces(rho, powerTraces, n, infinityNorm)</code> (<code>= tr((I - rho W)^-1) = n + sum_q rho^q tr(W^q)</code>),
<code>getSpatialMultiplierTotalFromPowerSums(rho, powerSums, n, infinityNorm)</code> and the truncation bounds
<code>getSpatialLogDeterminantTruncationBound(rho, Q, n, infinityNorm)</code> and
<code>getSpatialMultiplierTruncationBound(rho, Q, n, infinityNorm)</code>. Pass the traces' published normalization scale
<code>infinityNorm</code> (including the all-zero fallback 1) for raw weights. A spectral radius alone cannot bound total multipliers
on directed weights (a directed path has radius zero but nonzero omitted powers). Internal WGSL
generators evaluate the log determinant and multipliers using Horner's rule over an f32 storage
binding. The series require <code>|rho| * spectralRadius(W) &#x3C; 1</code> (<code>|rho| &#x3C; 1</code> for a row-standardized <code>W</code>)
and are truncated. With <code>t = |rho| * infinityNorm &#x3C; 1</code>, the log-determinant
error is below <code>n t^(Q+1) / ((Q+1)(1 - t))</code> and the multiplier error below <code>n t^(Q+1) / (1 - t)</code>.
Choose <code>Q</code> from <code>t^Q</code> (<code>Q = 30</code> is accurate to 1e-9 at <code>t = 0.5</code> but needs about 300 terms at <code>t = 0.9</code>).</p>
<p>The traces match <code>np.trace(np.linalg.matrix_power(W, q))</code> for <code>q = 1..12</code> on a row-standardized lattice, a
binary lattice and two directed kNN scenes (numpy 2.5.4), and the log-determinant series matches
<code>np.linalg.slogdet</code> within the stated bound.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeightsTraces, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeightsTracesProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsTracesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerTraces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerSums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">infinityNorm</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsTraces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, maximumPower: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {powerTraces, powerSums, infinityNorm}   </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// exact for &#x3C;= 4096 rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsTraces */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-traces">View Weights traces (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-traces">View Weights traces (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-traces">View Weights traces (graph)</a></p>
<p>{/* parameters: GPUSpatialWeightsTraces generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialweightstraces-parameters"><code>GPUSpatialWeightsTraces</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialWeightsTraces</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialWeightsTracesParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_WEIGHTS_TRACES_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialWeightsTracesParameterValues</code>:</p>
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
<td>Philox seed of the stochastic probes, an integer in <code>[0, 2^32)</code>. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatiallagimpacts"><code>GPUSpatialLagImpacts</code></h3>
<p>Turns spatial lag coefficients and weights traces into average direct, indirect and total effects of each predictor.</p>
<p><a href="/luma-contributors/fn/spatial-lag-impacts">View Spatial lag impacts (result)</a></p>
<p>Average direct, indirect and total impacts of the predictors of a spatial lag model (LeSage and Pace 2009).
<code>direct = b_k tr((I - rho W)^-1) / n</code>, <code>total = b_k 1'(I - rho W)^-1 1 / n</code> and
<code>indirect = total - direct</code>. The GPU evaluates the truncated direct and total series
<code>n + sum_{q&#x3C;=Q} rho^q tr(W^q)</code> and <code>n + sum_{q&#x3C;=Q} rho^q 1'W^q 1</code> in one dispatch.
Supply <code>coefficients</code> and <code>coefficientStride</code> (stride 4 for the <code>GPUSpatialTwoStageLeastSquares</code>
table), <code>rhoIndex</code> (<code>predictorCount + 1</code> for 2SLS), <code>predictorCount</code>, <code>rowCount</code>, <code>maximumPower</code>
(1–256 on GPU), and <code>traces: {powerTraces, powerSums, infinityNorm}</code> from <code>GPUSpatialWeightsTraces</code>.
<code>firstPredictorIndex</code> defaults to 1 to exclude the intercept. <code>output.impacts</code> holds
<code>predictorCount * 3</code> caller-owned float32 values in <code>[direct, indirect, total]</code> order per predictor.
The optional <code>status</code> is a packed uint32 fit-status view with at least one word. Only word zero is read.</p>
<p><strong>Runtime <code>rhoBound</code>.</strong> Pass <code>parameters</code> as a packed <code>GraphDataView&#x3C;'float32'></code> with exactly one
word. Allocate a caller-owned <code>GPUParameterBuffer</code> from <code>@luma-contributors/analysis/analysis-core</code>
with <code>format: 'float32'</code> and <code>length: GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH</code>. Pack the word with
<code>getGPUSpatialLagImpactsParameterValues({rhoBound})</code>. Both names are exported from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Call <code>parameterBuffer.importToGraph(graph)</code>
once and use <code>parameterBuffer.write(...)</code> between submissions to the same compiled graph.
The named <code>GPUSpatialLagImpactsOperation</code> and <code>CPUSpatialLagImpactsOperation</code> accept the graph-value
name in <code>parameters</code>. <code>computeSpatialLagImpactsOnCPU</code> accepts the packed array in <code>input.parameters</code>.
Supply either <code>parameters</code> or the construction-time scalar <code>rhoBound</code>. The packer and scalar both
default to 1 and require a positive finite float32 encoding, including positive subnormals.</p>
<p>Both bound forms use the strict test <code>abs(rho) * infinityNorm &#x3C; rhoBound</code> on the exact product
of the stored float32 words. A nonzero first fit status word, invalid packed bound, nonfinite rho,
nonfinite or negative norm, or a scaled magnitude at or above the bound yields NaN impacts.
The geometric Neumann tail guarantee requires scaled magnitude below 1 for raw and row-standardized
weights alike. A larger bound can admit scaled magnitudes at or above 1. The rounding checks cover
those finite polynomials when their intermediates and error estimate remain representable.</p>
<p><strong>Arithmetic at extreme scales.</strong> The GPU starts with Horner evaluation of the full multipliers
and ordinary float32 multiplication followed by division by the row count. If a product can
overflow, it carries the exponent through multiplication and row averaging. At zero dependence
this overflow-protected path returns the exact coefficient word for both full impacts, including
the largest finite coefficient. The ordinary path retains the rounding of its multiply and divide.</p>
<p>When cancellation, overflow or scaled dependence near the convergence boundary threatens accuracy,
the GPU checks subtraction against an independent zero-constant series with coefficients
<code>powerSums[q] - powerTraces[q]</code>. Residual-based refinement accounts for rounding in scaled rho,
Horner steps and publication. It can also refine small direct and total impacts near the boundary.
It replaces a finite ordinary word when the error estimate puts the original outside the relative
tolerance of <code>3e-6</code> and certifies the replacement. This estimate covers evaluation of the supplied
coefficients. Sampling error and the omitted series tail have separate bounds.</p>
<p>When the full Horner multipliers are finite and the direct and total impacts would overflow
float32 with the same sign, the GPU aligns their signed significands to the larger carried
exponent and subtracts before publishing the direct and total impacts. The independent series
can publish exact zero when the scaled dependence and every Horner step are certified exact.
It can publish signed infinity when the carried estimate meets the relative error tolerance
and its lower magnitude bound reaches <code>2^128</code>. If neither check certifies a result, the
aligned difference remains subject to the finite-result refinement described above.</p>
<p>The indirect impact can be NaN if the full Horner multipliers overflow before exponent
carrying. Subnormal indirect impacts may publish as zero on the GPU. The CPU twin evaluates
in float64, retains representable subnormals when rounding to float32 on output and accepts
series lengths beyond 256.</p>
<p>The contributor and both operation forms capture scalar options and the trace/output port maps
at construction. Later edits to those caller objects do not change the validated series length,
coefficient layout or output destination. GPU buffer contents remain per-frame inputs.</p>
<p>The direct impact matches spreg 1.9.1 <code>GM_Lag(..., spat_impacts='full')</code>, and so does the total for a
row-standardized <code>W</code> (spreg uses <code>1 / (1 - rho)</code>, which is exact only there; this node uses the exact
<code>1'W^q1</code> sums, so it is also right for other weights). spreg's <code>'simple'</code> method fixes the direct multiplier at 1
and is not reproduced; its <code>'power'</code> method stops after the first term below tolerance, which is wrong on
bipartite lattices where odd traces vanish. Standard errors of the impacts (simulation of <code>(rho, b)</code> from the
coefficient covariance) are not provided: the 2SLS contributor does not output the covariance matrix.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialTwoStageLeastSquares, GPUSpatialWeightsTraces, GPUSpatialLagImpacts, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialTwoStageLeastSquaresProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialLagImpactsProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialTwoStageLeastSquaresProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> downstream</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagImpactsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">rowCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerTraces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerSums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">infinityNorm</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream.traces;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">impacts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream.output;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialTwoStageLeastSquares</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, predictors, response, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {table, summary, status: {code: status}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsTraces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights, maximumPower: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {powerTraces, powerSums, infinityNorm}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagImpacts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coefficients: table, coefficientStride: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rhoIndex: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount, maximumPower: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, traces: {powerTraces, powerSums, infinityNorm}, status, output: {impacts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUSpatialLagImpacts */}</p>
<p><a href="/luma-contributors/fn/spatial-lag-impacts">View Spatial lag impacts (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag-impacts">View Spatial lag impacts (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag-impacts">View Spatial lag impacts (graph)</a></p>
<p>{/* parameters: GPUSpatialLagImpacts generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatiallagimpacts-parameters"><code>GPUSpatialLagImpacts</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialLagImpacts</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialLagImpactsParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialLagImpactsParameterValues</code>:</p>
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
<td><code>rhoBound</code> (optional)</td>
<td><code>number</code></td>
<td>Exclusive upper bound on abs(rho) * infinityNorm, default 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialerrorgm"><code>GPUSpatialErrorGM</code></h3>
<p>Estimates a spatial error model by generalized moments, then a feasible GLS regression on spatially filtered variables.</p>
<p><a href="/luma-contributors/fn/spatial-error-gm">View Spatial error model (GM) (result)</a></p>
<p>The spatial error model <code>y = X b + u</code>, <code>u = lambda W u + e</code> by generalized moments. Props: <code>weights</code> (any square
CSR; no symmetry or standardization needed), <code>predictors</code>, <code>response</code>, <code>predictorCount</code> (1 to 15, the OLS limit and
the 16-wide Cholesky; no kernel binds more than 8 storage buffers, so the previous cap of 8 was not needed),
<code>estimator</code>, optional <code>tileRowCount</code>, <code>traceMode</code>, <code>traceProbeCount</code>, <code>traceParameters</code> (per-frame seed, as <code>GPUSpatialWeightsTraces</code> <code>parameters</code>) and
<code>output: {table, summary, status: {code}, residuals?}</code>.
For either estimator, construction permits at most <code>2^24</code> tiles, subject to device binding limits:
<code>ceil(rows / tileRowCount)</code> for whole weights, or the sum of <code>ceil(chunk.rowCount / tileRowCount)</code>
over chunks. Above 4,096 tiles the sum and maximum merges use the hierarchical order above.
CPU twins do not use tile merges and retain their existing row limits.
<code>GPUSpatialErrorGMOperation</code> applies the whole-CSR tile-count check during lowering.
The contributor captures chunk boundaries and nested weight-view references at construction,
so later edits to the caller's chunk layout cannot change the validated tile count.</p>
<p><strong>Default change.</strong> <code>estimator</code> is <code>'homoskedastic'</code> by default (spreg 1.9.1 <code>GM_Error_Hom</code>, <code>A1 = 'hom_sc'</code>,
one iteration: Drukker, Egger and Prucha 2013, Anselin 2011), which gives <code>lambda</code> a standard error, z and p-value.
The previous behavior is <code>estimator: 'kelejian-prucha'</code> (spreg <code>GM_Error</code>, Kelejian and Prucha 1998 and 1999), whose
<code>lambda</code> row keeps NaN for se, z and p; in both cases the standard errors of the betas condition on the
estimated <code>lambda</code>.</p>
<ul>
<li>Steps (both): OLS of <code>y</code> on <code>[1, X]</code> gives <code>u</code>; moments of <code>u</code> give <code>lambda</code>, minimized globally on a 1024-interval
grid with bisection of every bracketed minimum (spreg runs a local L-BFGS-B from zero; the two agree whenever the
objective has a single basin); OLS of <code>y - lambda W y</code> on the filtered <code>[1, X]</code> (the constant is filtered too, as
<code>get_spFilter</code> does) gives the coefficients.</li>
<li><code>lambda</code> bound: <code>0.99 / ||W||_inf</code> with <code>||W||_inf</code> the largest absolute row sum, computed on the GPU. It equals
spreg's fixed 0.99 for a row-standardized <code>W</code> and keeps <code>I - lambda W</code> invertible for any <code>W</code>; a fixed 0.99
admitted explosive <code>lambda</code> for raw weights. A solution on the bound is flagged
(<code>..._SUMMARY_LAMBDA_AT_BOUND</code>) and <code>..._SUMMARY_LAMBDA_BOUND</code> reports the bound.</li>
<li><code>homoskedastic</code> replicates spreg step for step: (a) <code>lambda1</code> minimizes the unweighted
<code>|G [l, l^2]' - g|^2</code> of the moments <code>u'A1u</code>, <code>u'A2u</code> with <code>A1 = (W'W - (t/n) I) / (1 + (t/n)^2)</code>, <code>t = tr(W'W)</code>,
<code>A2 = (W + W') / 2</code>; (b) the FGLS betas at <code>lambda1</code> are the reported betas and give <code>u1 = y - X b1</code>; (c) the
moments are recomputed on <code>u1</code> and <code>psi</code>, the variance of the moments (from <code>sigma2</code>, <code>mu3</code>, <code>mu4</code> of
<code>u1 - lambda1 W u1</code> and the traces <code>tr W</code>, <code>tr W^2</code>, <code>tr W'W</code>, <code>tr W'WW</code>, <code>tr (W'W)^2</code>, <code>sum_i c_i^2</code> of
<a href="#gpuspatialweightstraces"><code>GPUSpatialWeightsTraces</code></a>), weights the second minimization
<code>(G p - g)' psi^-1 (G p - g)</code> giving <code>lambda</code>; (d) <code>Var(b) = sigma2 (Xs'Xs)^-1</code> with <code>Xs</code> and <code>u_s</code> filtered at
<code>lambda</code> (<code>sigma2 = u_s'u_s / n</code>) and <code>Var(lambda) = (j' psi^-1 j)^-1 / n</code>, <code>j = G [1, 2 lambda]'</code>. The
closed forms replace spreg's <code>n x n</code> <code>A1</code>, <code>A2</code> and are verified against spreg's own <code>psi</code>, <code>G</code>, <code>lambda</code> and
standard errors (the betas-<code>lambda</code> covariance of spreg is not formed; it changes no reported number).
Pinned to spreg on a row-standardized lattice, an asymmetric kNN scene and a non-row-standardized (binary) lattice.</li>
<li>Traces are exact up to 4096 rows and Hutchinson estimates above (<code>traceMode</code> overrides). With stochastic traces
the weighted second-step <code>lambda</code>, its standard error and the betas' standard errors are approximate and
<code>..._SUMMARY_APPROXIMATION</code> is 1.0. Reported betas and residuals come from the exact first step and are unaffected.</li>
<li><code>table</code>: <code>(k + 2) x 4</code> f32 rows of <code>[coefficient, se, z, two-sided normal p]</code>: the intercept, <code>X</code>, then
<code>lambda</code> last.</li>
<li><code>summary</code> (13, <code>GPU_SPATIAL_ERROR_GM_SUMMARY_*</code>): <code>n</code>, <code>lambda</code>, <code>sigma2 = e'e / n</code> (spreg <code>sig2n</code>), pseudo R2,
the residual sum of squares <code>u'u</code> and the moment objective at the solution, then conditioning of the final
filtered regression (Belsley condition number of the raw filtered <code>[1, X]</code>, correlation condition number of the
factored Gram matrix, largest predictor variance inflation factor, and a precision warning above a correlation
condition number of 1e4 that never changes <code>status</code>), the <code>lambda</code> bound, the approximation flag and the
at-bound flag.</li>
<li><code>status.code</code>: 0 ok, 1 singular (OLS or filtered fit), 2 too few rows (<code>n &#x3C;= k + 2</code>),
3 non-finite or unidentified moments (including <code>W</code> without links).
An exactly affine response has zero innovations and cannot identify lambda; the CPU twin
certifies this relation on the original input values and returns code 3. The GPU proposes
coefficients from at most 256 interpolation rows (falling back to OLS coefficients), plus
a common-denominator rational proposal. Continued fractions use at most 24 steps, denominators
up to 65536 per slope and a common denominator up to <code>2^24</code>; the intercept numerator is formed
from an original row. Independent integer checks on <strong>every</strong> original row verify either one
complete dyadic relation or one complete common-denominator relation, including <code>7y=x</code>.
No residual-size threshold suppresses a genuine one-ULP departure. This sufficient GPU
certificate requires finite normal nonzero product operands and a product-exponent span of
at most 200; unsupported or undiscovered relations leave ordinary GM in effect. The CPU
exact-rank certificate is broader.
Homoskedastic GPU covariance
inversion scales its 2x2 moment matrix before taking determinants, preserving response-scale
equivariance when the covariance entries fit float32.
Pseudo R² normalizes covariance by the two standard deviations before squaring. Runtime
integer bit barriers preserve both divisions against shader-compiler reassociation, avoiding
overflow when the correlation is finite but the products of sums of squares exceed float32.</li>
<li><code>residuals</code>: <code>u = y - X b</code>, formed in the centered model as <code>(y - ybar) - a0 - (x - xbar) b</code>, so they and the
filtered residuals behind <code>sigma2</code> keep their accuracy when the response mean is far above them (residuals of
0.002 to 0.004 around 10,000 match spreg in float64 within 1e-4 in <code>sigma2</code> and <code>u'u</code>).
A later report failure can retain finite residuals from the first filtered fit; check <code>status.code</code> before use.</li>
</ul>
<p><code>getGPUSpatialErrorGMModelResult(readback, {predictorCount?, predictorNames?})</code> turns the read-back <code>table</code>, <code>summary</code> and <code>status</code>
into the shared <code>GPURegressionModelResult</code>: rows <code>CONSTANT</code>, the predictors and <code>lambda</code> (role <code>'spatial-error'</code>),
z statistics with float64 normal p-values, <code>sigmaSquaredMaximumLikelihood = e'e / n</code> (and
<code>residualSumOfSquares = n sigma2</code> of the filtered residuals, the scale of the standard errors), <code>pseudoRSquared</code>,
no likelihood and the conditioning above.
Pass the fitted <code>predictorCount</code> for a table with spare capacity; padding after the active
<code>(predictorCount + 2) * 4</code> values is ignored. Omitting the count requires an exact-length table.</p>
<p>Import <code>GPUSpatialErrorGMReadbackInput</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code> to type the reader's input. Its <code>status</code> accepts
a <code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code>.</p>
<p>Accumulations use the fixed-order tile and pairwise-merge scheme of <code>GPUOrdinaryLeastSquares</code>, so results are
deterministic. The spec matches spreg on a 10x10 lattice and an asymmetric kNN scene (<code>k = 4</code>, 80 rows):
<code>lambda</code> and the coefficients within 5e-3, standard errors within 1e-2 and z within 2e-2 (relative), for both
estimators. The <code>GM_Error_Het</code> variant and the Kelejian-Prucha weighted estimator are not provided.</p>
<p>The 12-row <code>spatial-error-gm-audit.oracle.py</code> fixtures independently form dense quadratic moments,
use SciPy scalar minimization and NumPy SVD fits, and include repeated predictor rows, an island,
shifted/rescaled inputs and seeded stochastic traces. Node and headless audit specs compare the
complete table, summary, residuals and status against the same literals.
The homoskedastic estimator requires whole weights because its Gram traces need a whole-CSR
transpose; use whole weights or <code>estimator: 'kelejian-prucha'</code> for chunked input.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialErrorGM, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialErrorGMProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialErrorGMProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialErrorGM</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights, predictors, response, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {table, summary, status: {code: status}}}));</span></span></code></pre>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPUSpatialErrorGM */}</p>
<p><a href="/luma-contributors/fn/spatial-error-gm">View Spatial error model (GM) (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-error-gm">View Spatial error model (GM) (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-error-gm">View Spatial error model (GM) (graph)</a></p>
<h3 id="gpuspatiallagmaximumlikelihood"><code>GPUSpatialLagMaximumLikelihood</code></h3>
<p>Estimates a spatial lag model by maximum likelihood, searching rho on the concentrated likelihood with a trace-series log-determinant.</p>
<p><a href="/luma-contributors/fn/spatial-lag-maximum-likelihood">View Spatial lag model (ML) (result)</a></p>
<p>Maximum-likelihood estimator of the spatial lag model <code>y = rho W y + X b + e</code> (spreg 1.9.1 <code>ML_Lag</code>, <code>method='full'</code>),
with the exact log-determinant replaced by a truncated trace series. Nothing is read back. Props: <code>weights</code> (any
square CSR), <code>predictors</code>, <code>response</code>, <code>predictorCount</code> (1 to 14), <code>maximumPower</code> (series length <code>Q</code>, 2 to 256,
default 128), <code>traceMode</code>, <code>traceProbeCount</code>, <code>traceParameters</code> (per-frame seed), optional <code>tileRowCount</code> and
<code>output: {table, summary, status: {code, converged?}, residuals?, powerTraces?, powerSums?, infinityNorm?}</code>. Provide <code>powerTraces</code>,
<code>powerSums</code> and <code>infinityNorm</code> together to share the traces with a downstream <a href="#gpuspatiallagimpacts"><code>GPUSpatialLagImpacts</code></a>.
The bundled trace contributor uses the <a href="#gpuspatialweightstraces">standalone normalization and power calculation</a>.
Its <code>infinityNorm</code> retains the maximum absolute row sum computed in float32 when positive and finite.
A zero or nonfinite computed norm gives scale 1.
Main moment tiles default to <code>max(64, ceil(rowCount / 4096))</code> rows. Lag main moments span global
rows; its CSR norm stages preserve chunk boundaries. Error-ML main moments and norm stages
both preserve chunk boundaries, so their tile count sums <code>ceil(chunk.rowCount / tileRowCount)</code>
over nonempty chunks. The main width's 4,096 target is not a rejection at 4,097 tiles.
Main and nested merges use bounded groups of at most 4,096 partials, accepting at most
16,777,216 (<code>4096^2</code>) tiles, subject to bindings and the independent 32,768-command budget.
The likelihood contributor resolves its nested trace layout at construction, starting with
<code>max(32, ceil(rowCount / 1024))</code> rows per tile independently of the main width and doubling it if chunk boundaries produce more than 4096 tiles.
Historical width choices are retained when the nonempty-chunk count can fit one level.
If that count already exceeds 4096, the initial width is kept (widening cannot remove a chunk),
and the trace child uses hierarchical merges up to <code>REGRESSION_TILE_MAXIMUM_TILE_COUNT</code> (<code>2^24</code>)
tiles. The row, binding and command-graph work limits still apply. The captured layout is used
for both allocation planning and the trace child;
weights port maps and chunk boundaries are also captured, while GPU contents remain per-frame inputs.
The GPU operation form supports whole CSR and applies its tile checks when lowered. Use the
contributor directly for chunked CSR; mixed-executor operations require packed input vectors.
CPU twins do not use trace tiling and retain their float64 reduction order.</p>
<ul>
<li>Steps: the OLS residuals <code>e0</code>, <code>e1</code> of <code>y</code> and of the lag of <code>y</code> on <code>[1, X]</code> (two <code>GPUOrdinaryLeastSquares</code>
compositions) give the concentrated likelihood <code>-n/2 ln(s2(rho)) + ln|I - rho W|</code>,
<code>s2 = (e0 - rho e1)'(e0 - rho e1) / n</code>. The lag is formed about the response mean,
<code>W y = W (y - ybar) + ybar s_i</code>, with the row sums <code>s_i</code> of the float32 weights carried exactly (rows without
neighbours included), because a sum of <code>w * y</code> over the raw response is rounded to a float32 step of the
response. The search evaluates <code>u'u</code> as <code>S + e1'e1 (rho - rho*)^2</code>, with <code>S</code> the sum of squares of
<code>e0 - rho0 e1</code> at <code>rho0 = e0'e1 / e1'e1</code> summed per row and <code>rho*</code> its minimizer, not as
<code>e0'e0 - 2 rho e0'e1 + rho^2 e1'e1</code>: where the model fits well (<code>u'u</code> below 1e-7 of <code>e0'e0</code>) that difference
of three float32 sums is rounding, and the search then failed (status 3) or returned a wrong <code>rho</code> with
status 0. The log-determinant is <code>-sum_{q&#x3C;=Q} rho^q tr(W^q) / q</code> from
<a href="#gpuspatialweightstraces"><code>GPUSpatialWeightsTraces</code></a> (exact traces up to 4096 rows, Hutchinson above).
<code>rho</code> is the global maximum on <code>[-B, B]</code>: one kernel evaluates the analytic derivative on 1025 grid points,
bisects (32 steps) every positive-to-non-positive sign change on the derivative, and keeps the best candidate
(an end point counts when the derivative points outward). It is deterministic and has no iteration budget.
<code>b = b0 - rho b1</code>, <code>s2 = u'u / n</code>.</li>
<li>Variance: spreg's information matrix of <code>(b, rho, s2)</code> with <code>tr1 = tr(W A)</code> and <code>tr2 = tr((W A)^2)</code> as series in
<code>rho</code> of the power traces, and <code>tr3 = tr((W A)' W A)</code>, <code>A = (I - rho W)^-1</code>, from a second probe pass at the
estimated <code>rho</code> (Horner <code>u &#x3C;- z + rho W u</code> per probe, exact unit probes up to 4096 rows, Rademacher above; the
probes of <code>GPUSpatialWeightsTraces</code>). The <code>s2</code> row is eliminated by its Schur complement, the matrix is built on
centered predictors and on <code>W A X b</code> about its mean (two more nodes; for a response with a large mean the raw
column cancels against the intercept in float32, which gave standard errors of <code>rho</code> and of the intercept a
half to a third of spreg's, or NaN), unit-scaled and factored with the shared Cholesky, and the intercept
variance is mapped back to the uncentered model. A positive definite failure leaves the standard errors NaN
(<code>..._SUMMARY_VARIANCE_DEFINED</code> 0) without changing <code>status</code>. The coefficient block equals spreg's <code>vm</code>.</li>
<li>Search interval and truncation. <code>B = min(0.99, seriesLimit) / ||W||_inf</code> with <code>||W||_inf</code> the largest absolute row
sum computed on the GPU (0.99 for a row-standardized <code>W</code>; keeps <code>I - rho W</code> invertible for any <code>W</code>, whereas spreg's
fixed <code>(-1, 1)</code> admits explosive <code>rho</code> for raw weights). The series omits a tail below
<code>n s^(Q+1) / ((Q+1) (1 - s))</code>, <code>s = |rho| ||W||_inf</code> (worst case, <code>|tr(W^q)| &#x3C;= n s^q</code>;
<code>getSpatialLogDeterminantTruncationBound</code>), and omitting it biases the likelihood toward large positive <code>rho</code>, so
the interval also stops at the <code>seriesLimit</code> where the worst-case tail reaches <code>1e-5 n</code>
(<code>getSpatialMaximumLikelihoodSeriesLimit</code>: about 0.93 for <code>Q = 128</code>, 0.96 for <code>Q = 256</code>). Beyond it the fit is a
boundary solution (<code>..._SUMMARY_AT_BOUNDARY</code>, <code>..._SERIES_LIMITED</code>, <code>converged</code> 0); raise <code>maximumPower</code> when
<code>rho</code> is near the bound. The default <code>Q = 128</code> keeps the worst-case truncation below <code>1e-7 n</code> log-likelihood units
at <code>|rho| &#x3C;= 0.9</code> (below <code>1e-6 |LL|</code>) at the cost of about <code>Q (1 + probe batches)</code> dispatches; the probe pass costs
<code>rows x Q x nnz</code> multiply-adds in exact mode. <code>..._SUMMARY_TRUNCATION_BOUND</code> reports the remainder at the estimate.</li>
<li>Approximation. Above 4096 rows the traces and the <code>tr3</code> pass are Hutchinson estimates (<code>..._SUMMARY_APPROXIMATION</code>
1.0): <code>rho</code> itself then carries stochastic error (about 1e-3 with 256 probes on a 144-row lattice), unlike
<code>GPUSpatialErrorGM</code> where only the standard error of <code>lambda</code> is approximate.</li>
<li><code>table</code>: <code>(k + 2) x 4</code> f32 rows of <code>[coefficient, se, z, two-sided normal p]</code>: the intercept, <code>X</code>, then <code>rho</code> last
(spreg <code>W_y</code>). It is the layout <code>GPUSpatialLagImpacts</code> reads (<code>coefficientStride: 4</code>, <code>rhoIndex: predictorCount + 1</code>).</li>
<li><code>summary</code> (22, <code>GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_*</code>): <code>n</code>, <code>rho</code>, <code>sigma2 = u'u / n</code>, full log-likelihood
<code>-n/2 ln s2 + ln|I - rho W| - n/2 (ln 2 pi + 1)</code> (spreg <code>logll</code>), AIC and Schwarz with spreg's <code>k = predictorCount + 2</code>
(<code>rho</code> counted), <code>pr2</code> (squared correlation of <code>y</code> and <code>y - u</code>), <code>pr2_e</code> (of <code>y</code> and <code>(I - rho W)^-1 X b</code>), <code>u'u</code>,
conditioning of the design (Belsley number, correlation condition number, largest VIF, precision warning above
1e4; never changes <code>status</code>), the bound, the approximation, converged, at-boundary and series-limited flags, the
truncation bound, variance-defined, the number of local maxima found on the grid (more than 1 is multimodal) and
<code>ln|I - rho W|</code>.</li>
<li><code>status.code</code>: 0 ok, 1 singular design, 2 too few rows (<code>n &#x3C;= k + 2</code>), 3 non-finite predictor, response or weight, no
admissible interval, a residual sum of squares that reaches zero inside the search interval, or an interior
<code>rho</code> that fails the first-order condition: with <code>u'u</code> and <code>u'e1</code> summed per row from the published
residuals and <code>t = u'e1 / u'u</code>, the derivative <code>g = n t - tr(W A)</code> of the concentrated log-likelihood and its
curvature <code>c = n (e1'e1 / u'u - 2 t^2) + tr((W A)^2)</code> must satisfy <code>|g| &#x3C;= sqrt(0.25 c) + 4 c step</code>, that
is, <code>rho</code> is within half a standard error plus four float32 steps of <code>rho</code> of a stationary point. Only
ratios of the sums are formed, so a response multiplied by 1e-10, 1 or 1e10 gives the same status and the
same <code>rho</code> to 6e-8 (the products of two sums of the earlier form overflowed at 1e10 and rejected a correct
fit). The four steps are the float32 resolution of <code>rho</code> and of the sums: without them the float32 nearest
to the maximum failed the test when the standard error of <code>rho</code> is below one step (a 64-row scene with a
standard error of 4.6e-9; <code>rho</code> is now returned within two steps, but <code>s2</code> is 33 times the float64 value
there, the standard errors 5.7 times and the log-likelihood 111 low, and no output flags it. The cause is
the coefficients: the residuals are <code>e0 - rho e1</code> of two float32 OLS fits, each with its own rounded slope,
and 91% of the published residual sum of squares lies in the span of <code>[1, x]</code> (the published slope is one
float32 step from the float64 slope). The float32 floor of the residual arithmetic is 1.04 to 1.65 times,
and the published residuals with their component in the span of <code>[1, x]</code> removed give 2.9 times; the kernel
does not refine the coefficients as the two-stage kernel does). The check catches a search that ended away from a stationary point: a <code>rho</code>
moved by 1e-4 on a high-fit scene, or by one standard error on an ordinary one, is status 3, and one moved
by a fifth of a standard error is accepted. It shares the trace series with the search and cannot tell a
local maximum from the global one. On stationarity rejection, both the GPU estimator and the CPU twin
publish status 3 and <code>status.converged = 0</code> when that port is requested. Every coefficient and inference
value in <code>table</code> and every field in <code>summary</code> other than the row count are NaN. The rejected
candidate's <code>residuals</code> and the defined weights-trace diagnostics are retained.
<code>status.converged</code> (optional) is 1 for an interior maximum. A stationary maximum
exactly at either endpoint is a boundary candidate and reports <code>converged = 0</code>.
Stationary endpoint minima do not increment the local-maximum count; a flat profile keeps
one lower-bound candidate. A zero endpoint derivative does not replace an isolated interior maximum.
After a stationary lower-endpoint minimum, the first scan cell starts with its inward
derivative sign, retaining a maximum inside that cell before the next grid point.</li>
</ul>
<p>The upper endpoint's inward derivative is checked independently of the penultimate grid
derivative, so a stationary upper maximum in the last cell remains a candidate without
counting an already bracketed boundary twice.
Two degenerate cases have a likelihood and are fitted as spreg <code>ML_Lag</code> fits them: a minimum of <code>u'u</code> that
is zero but lies outside the search interval (<code>u'u = e1'e1 (rho - rho*)^2</code> is positive on the interval), and
<code>e1'e1 = 0</code> (the lag column lies in the span of <code>[1, X]</code>, <code>u'u</code> is constant and the estimate is the maximum
of the log-determinant). Both were status 3.</p>
<ul>
<li><code>residuals</code>: <code>u = y - rho W y - X b</code>, as <code>e0 - rho e1</code> of the two OLS fits, whose residuals sum to zero (see
the OLS numerics above). The mean of the squared residuals at the final <code>rho</code> gives <code>s2</code>.
For varying <code>W y</code>, all rows use the same centered lag calculation. Measured on the test GPU against the float64 maximum of the concentrated likelihood
(the estimator of spreg <code>ML_Lag</code>, whose own search is within 5e-7 of it in <code>rho</code>), for residuals of 0.002 to
0.004 around a response mean of 10,000:
<ul>
<li>rows that share a row sum, exactly or up to the rounding of the weights (ring at 0.5, six neighbours at
float32 1/6, binary weights with row sum 2, row sums of 1 and 1.0000000298, <code>rho</code> 0.2 to 0.8): <code>s2</code> within
1.1e-5 and the log-likelihood within 0.004 (before the lag was formed about the mean: up to 4.2% and 12.5);</li>
<li>three rows without neighbours, <code>u'u</code> at 2e-10 of <code>e0'e0</code>: <code>s2</code> within 4e-5 and <code>rho</code> within 0.12 standard
errors, a float32 step of <code>rho</code> (before: <code>s2</code> 2,800 times too large with status 0);</li>
<li>slopes two hundred times the residual deviation over the predictor range (<code>u'u</code> at 3e-9 of <code>e0'e0</code>): <code>s2</code>
within 3.4e-4 and <code>rho</code> within 0.04 standard errors on 24 scenes, because the fitted values are rounded to
1% to 3% of a residual (before: 14 of the 24 were status 3 and 3 were wrong with status 0);</li>
<li>row sums that differ by more than rounding with such a response (row sums 2 and 3): the lag differs
between rows by the response mean and the lag column is rounded to a float32 step of that; <code>s2</code> within
2.5e-4.</li>
</ul>
</li>
</ul>
<p>Exact log-determinant (opt-in): for ordinary lag ML, <code>logDeterminant: 'exact'</code> with
<code>eigenvalues</code> (the <code>rowCount</code> eigenvalues of <code>W</code> as float32, in a buffer disjoint from all outputs) replaces the truncated trace series of
<code>ln|I - rho W|</code>, <code>tr1</code> and <code>tr2</code> by <code>sum ln|1 - rho lambda|</code>, <code>sum lambda / (1 - rho lambda)</code> and its square sum, so there is
no truncation error and no series limit on the search interval (<code>..._SUMMARY_TRUNCATION_BOUND</code> is 0). It needs
<code>W</code> similar to a symmetric matrix (symmetric pattern and <code>w_ij d_i = w_ji d_j</code>, for example row-standardized
symmetric contiguity or distance weights) and at most <code>GPU_SPATIAL_EXACT_LOG_DETERMINANT_MAXIMUM_ROW_COUNT</code> (1024)
rows, because <code>getSpatialWeightsEigenvalues(offsets, neighbors, weights, rowCount)</code> runs a dense CPU symmetric
eigen-decomposition (about <code>4/3 n^3</code> operations). The third trace of the variance still comes from the probe pass.
Direct lag/error estimators retain one eigenvalue per response row. Panel-error forms infer
a repeated entity spectrum from N supplied values and apply repetition privately; there is
no public repetition-count option.
The helper rejects nonpositive or nonfinite recovered similarity scales and checks reversibility with tolerance
1e-4 relative to each transformed pair's magnitude, without an absolute floor; rescaling the weights does not
relax that check. Scale recovery uses exponent-scaled products when an intermediate overflows or underflows,
so a positive finite final similarity scale survives. The standalone <code>getSpatialExactLogDeterminant(rho, eigenvalues)</code> accepts negative factors
and returns the log absolute determinant (<code>rho = 2</code>, eigenvalues <code>[1, -1]</code> gives <code>log(3)</code>). A zero factor
returns <code>-Infinity</code>. Products throughout the unit-product cancellation region are checked using their multiplication residual before declaring
singularity; finite overflowing products contribute the operands' log magnitudes. True singularity takes priority
regardless of spectrum order. The CPU helper uses <code>log1p</code> for positive factors to preserve small terms; the GPU uses
a short series near zero for the same purpose.
The default stays <code>'series'</code>.</p>
<p>The panel-error wrapper additionally accepts a short entity spectrum: for <code>N</code> entities and
<code>T</code> periods, supply either <code>N</code> values (<code>N &#x3C;= 1,024</code> on GPU) or the expanded <code>N*T</code> spectrum
(<code>N*T &#x3C;= 1,024</code> on GPU). Its nested error-ML estimator repeats the short spectrum's determinant
and both trace derivatives <code>T</code> times; it does not read a short view as <code>N*T</code> values.
Equivalent representations preserve the panel-error outputs up to reduction rounding, subject
to the panel's independent total-row, design and device limits. CPU panel-error forms accept
both lengths without the GPU spectrum cap. See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">panel-error contract</a>
for its full Gaussian likelihood; panel-lag retains its distinct likelihood normalization.</p>
<p><code>getGPUSpatialPanelErrorMaximumLikelihoodModelResult</code> requires and returns the fitted <code>effects</code>.
It reports <code>absorbedEffectCount</code> as <code>N</code> for <code>'unit'</code>, <code>T</code> for <code>'time'</code> and <code>N + T - 1</code> for <code>'twoWay'</code>.
<code>parameterCount</code> adds the predictors and lambda. A successful fit must publish a balanced row
count of at least two periods. When the producer withholds the count after failure, the reader
preserves the fit status, the <code>NaN</code> row count and the unavailable fit statistics. For time and
two-way fits with a withheld row count, supply <code>periodCount</code> to recover <code>absorbedEffectCount</code> and
<code>parameterCount</code>. Without it, both counts are <code>NaN</code>. All three information criteria are <code>null</code>.</p>
<p><code>getGPUSpatialLagMaximumLikelihoodModelResult(readback, {predictorCount?, predictorNames?})</code> builds the shared
<code>GPURegressionModelResult</code> (<code>kind: 'spatial-lag-maximum-likelihood'</code>, rows <code>CONSTANT</code>, predictors and <code>W_y</code> with role
<code>'spatial-lag'</code>, z statistics with float64 normal p-values, <code>standardErrorSigmaSquared: 'maximum-likelihood'</code>,
<code>logLikelihood</code>, and AIC and Schwarz equal to spreg's); <code>getGPUSpatialMaximumLikelihoodDiagnostics(summary)</code> returns
the flags and <code>pr2_e</code>. Its boolean diagnostics (<code>approximation</code>, <code>converged</code>, <code>atBoundary</code>,
<code>seriesLimited</code>, <code>varianceDefined</code>) return <code>null</code> when the summary flag is unavailable,
including code-3 loss suppression; measured 0 and 1 remain <code>false</code> and <code>true</code>.
At most 14 predictors: the <code>(predictorCount + 2)</code>-wide information matrix must fit the
16-wide Cholesky. Inputs must be finite.
For a capacity-sized table, pass the fitted <code>predictorCount</code> to decode only its active
<code>(predictorCount + 2) * 4</code> values and compute criteria with the fitted parameter count. Omitting
it requires an exact-length table.</p>
<p>Verified against spreg <code>ML_Lag(method='full', spat_impacts='full')</code> on a 12x12 lattice, a binary (raw) lattice, a
six-predictor lattice and two kNN scenes by a float64 mirror (<code>rho</code> to 4e-8, coefficients 3e-7, standard errors 1e-7,
z, log-likelihood, AIC, Schwarz, <code>pr2</code>, <code>pr2_e</code>, conditioning and <code>tr1</code>, <code>tr2</code>, <code>tr3</code>); the GPU spec checks the float32
output against the same pins at 2e-3 (<code>rho</code>, coefficients) and 1e-2 (standard errors), and chains the fit into
<code>GPUSpatialLagImpacts</code>. spreg's total multiplier <code>1 / (1 - rho)</code> is exact only for a row-standardized <code>W</code>; for other
weights the impacts here use the exact <code>1'W^q 1</code> sums.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialLagMaximumLikelihood, GPUSpatialLagImpacts, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialLagMaximumLikelihoodProps, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialLagImpactsProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagMaximumLikelihoodProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> downstream</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagImpactsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> fit.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">rowCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerTraces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">powerSums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">infinityNorm</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream.traces;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">impacts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> downstream.output;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagMaximumLikelihood</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights, predictors, response, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {table, summary, status: {code: status}, powerTraces, powerSums, infinityNorm}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLagImpacts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({coefficients: table, coefficientStride: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rhoIndex: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount, maximumPower: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">128</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, traces: {powerTraces, powerSums, infinityNorm}, status, output: {impacts}}));</span></span></code></pre>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPUSpatialLagMaximumLikelihood */}</p>
<p><a href="/luma-contributors/fn/spatial-lag-maximum-likelihood">View Spatial lag model (ML) (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag-maximum-likelihood">View Spatial lag model (ML) (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag-maximum-likelihood">View Spatial lag model (ML) (graph)</a></p>
<h3 id="gpuspatialerrormaximumlikelihood"><code>GPUSpatialErrorMaximumLikelihood</code></h3>
<p>Estimates a spatial error model by maximum likelihood, searching lambda on the concentrated likelihood with a trace-series log-determinant.</p>
<p><a href="/luma-contributors/fn/spatial-error-maximum-likelihood">View Spatial error model (ML) (result)</a></p>
<p>Maximum-likelihood estimator of the spatial error model <code>y = X b + u</code>, <code>u = lambda W u + e</code> (spreg 1.9.1
<code>ML_Error</code>, <code>method='full'</code>), with the same truncated-series log-determinant, search and approximation rules as
<code>GPUSpatialLagMaximumLikelihood</code>. Props: <code>weights</code>, <code>predictors</code>, <code>response</code>, <code>predictorCount</code> (1 to 15),
<code>maximumPower</code>, <code>traceMode</code>, <code>traceProbeCount</code>, <code>traceParameters</code> (per-frame seed), optional <code>tileRowCount</code> and
<code>output: {table, summary, status: {code, converged?}, residuals?}</code>.
Nested trace layout resolution and the <code>2^24</code> hierarchical tile limit follow
<code>GPUSpatialLagMaximumLikelihood</code>, including captured weights metadata and allocation layout.</p>
<ul>
<li>Steps: a first tile pass fits OLS on the centered columns and gives <code>e0 = (y - mean) - (X - mean) b0</code>. With
<code>Z = [1, X - mean, e0]</code>, three tile passes (fixed pairwise merge) accumulate once
<code>G0 = Z'Z</code>, <code>G1 + G1' = Z'WZ + (Z'WZ)'</code> and <code>G2 = (WZ)'(WZ)</code>. Using <code>e0</code> for the response leaves the minimum over
the coefficients unchanged (the filtered regression estimates <code>b - b0</code>) and keeps <code>ee(lambda)</code> accurate in float32
when <code>R2</code> is close to 1: with the raw response <code>yy - 2 b'r + b'Ab</code> cancels to <code>1 - R2</code> of its terms. The Gram matrix of the filtered columns
<code>Z - lambda W Z</code> (the filtered constant <code>1 - lambda sum_j w_ij</code> is column 0, as in spreg) is then exactly
<code>G0 - lambda (G1 + G1') + lambda^2 G2</code>, so scanning <code>lambda</code> needs no pass over the rows. Each grid point solves
one unit-scaled Cholesky system for <code>ee(lambda)</code>, and the derivative follows from the envelope theorem
(<code>ee' = yy' - 2 b'r' + b'A'b</code>); the search is the one of the lag model on <code>-n/2 ln(ee / n) + ln|I - lambda W|</code>.</li>
<li>Variance: <code>Var(b) = s2 (Xs'Xs)^-1</code> (centered form mapped back to the uncentered intercept) and
<code>Var(lambda) = 1 / (tr2 + tr3 - 2 tr1^2 / n)</code>, the Schur complement of spreg's 2 x 2 information matrix of
<code>(lambda, s2)</code>, with the traces of <code>W (I - lambda W)^-1</code> (<code>tr3</code> from the probe pass at the estimated <code>lambda</code>). As in
spreg the coefficient standard errors condition on <code>lambda</code>.</li>
<li><code>table</code>: <code>(k + 2) x 4</code> rows, <code>lambda</code> last. <code>summary</code>: the 22 slots of the lag model; <code>sigma2 = e'e / n</code> of the
filtered residuals, <code>pr2</code> of <code>y</code> and <code>X b</code>, <code>pr2_e</code> NaN, <code>u'u</code> of <code>u = y - X b</code>, and the conditioning of the final
filtered regression (Belsley number of the raw <code>[c, X - lambda W X]</code>, correlation condition number and largest
predictor VIF of the unit-scaled filtered system). AIC and Schwarz use spreg's <code>k = predictorCount + 1</code>: spreg's
<code>ML_Error</code> does not count <code>lambda</code> (<code>k = x.shape[1]</code>), unlike <code>ML_Lag</code>, which counts <code>rho</code>.</li>
<li><code>status.code</code> as the lag model (the cap is 15 predictors, the OLS and Cholesky limit).</li>
</ul>
<p>Pseudo R2 is the squared correlation of <code>y</code> and <code>X b</code>. It is evaluated as a product of ratios
of directly accumulated centered fitted-value moments, preserving weak predictions and response-scale invariance when the individual moments fit
float32 even if their products would overflow or underflow. Constant predictions have undefined
correlation and report NaN.
The shader removes residual means from its deviation moments as well, preserving correlation
when predictor translation makes its mean round to a neighboring binary32 value. The CPU lag
fit certifies exactly zero predictor/response covariance from original dyadic observations,
before rounding means such as <code>-2/7</code>; this preserves the constant-fit NaN convention.</p>
<p>The CPU lag fit also certifies constant original <code>W*y</code> before centering and preserves its
zero slope contribution through prediction. The GPU certifies equality of original row-product
sums with integer accumulators, including cancellation and equal nonzero lags, and preserves a
certified constant through fitting and prediction. Constant predictions retain NaN in summary
slot 6 even with varying row sums. The witness uses a separate buffer, retaining the prior
row-sum binding ceiling.</p>
<p>For the likelihood models, summary slot 18 is a truncation bound: with tail extrapolation it
is the plain-series remainder bound plus the absolute applied tail correction. The tail model
remains a heuristic; its correction cannot reduce this bound. With exact retained traces this
bounds the reported log-determinant's truncation error. With stochastic traces, sampling error
in the retained terms is separate and can exceed slot 18; <code>powerTraceStandardErrors</code> describe
that uncertainty and do not provide a deterministic bound on a realized sampling error.</p>
<p>With <code>logDeterminant: 'exact'</code>, positive residual variance and actual scalar-identity weights <code>W = c I</code>, the concentrated
likelihood is constant: filtering scales the residual variance by <code>(1 - c lambda)^2</code>, exactly
cancelling the log-determinant. Lambda and the innovation variance cannot be identified separately.
Both forms choose the lower search bound, report one boundary candidate and <code>converged = 0</code>,
retain the coefficients and their inference, and publish NaN for the lambda standard error,
z statistic and p-value with the variance-defined summary flag set to 0. This holds for every <code>maximumPower</code>,
including odd lengths; a positive truncated inverse-series variance is not evidence of identifiability.
The certificate checks the CSR itself, including chunks, rather than trusting rounded-equal
eigenvalues. Finite-series mode continues to fit its requested approximate likelihood.</p>
<p>For the lag model the same scalar certificate chooses one lower-bound candidate with
<code>converged = 0</code> and variance-defined flag 0. Beta and rho are jointly unidentified: all their
standard errors, z statistics and p-values are NaN, while point estimates remain available.</p>
<p>For a certified scalar profile the GPU solves the unfiltered Gram and computes coefficient
inference from the unfiltered residual variance. Only the reported innovation variance is
rescaled by <code>(1-c lambda)^2</code>. This avoids cancellation between nearly equal Gram matrices when
negative scalar weights make the lower-bound filter scale 0.01; coefficient p-values retain the
same unfiltered-model definition.</p>
<p>An exactly affine response has zero residual variance and no finite Gaussian ML maximum. The CPU
operation certifies this with exact integer rank arithmetic and returns code 3. GPU float32 OLS can
create a small positive residual on such data; this rejection path still requires GPU qualification.
Use <code>CPUSpatialErrorMaximumLikelihoodOperation</code> when exact perfect-fit classification is required.</p>
<p><code>getGPUSpatialErrorMaximumLikelihoodModelResult(readback, {predictorCount?, predictorNames?})</code> builds the shared model result
(<code>kind: 'spatial-error-maximum-likelihood'</code>, <code>lambda</code> role <code>'spatial-error'</code>, <code>residualSumOfSquares = n sigma2</code> of the
filtered residuals, AIC and Schwarz equal to spreg's). Verified against <code>ML_Error(method='full')</code> on a
row-standardized lattice, an asymmetric kNN scene and a binary lattice (float64 mirror to 1e-7; GPU spec at 2e-3 and
1e-2, not yet measured).
Pass the fitted <code>predictorCount</code> for a table with spare capacity; padding after the active
<code>(predictorCount + 2) * 4</code> values is ignored. Omitting it requires an exact-length table.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialErrorMaximumLikelihood, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialErrorMaximumLikelihoodProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: allocate/upload these views in the caller's graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialErrorMaximumLikelihoodProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">predictors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">response</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">summary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status.code;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialErrorMaximumLikelihood</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights, predictors, response, predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {table, summary, status: {code: status}}}));</span></span></code></pre>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUSpatialErrorMaximumLikelihood */}</p>
<p><a href="/luma-contributors/fn/spatial-error-maximum-likelihood">View Spatial error model (ML) (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-error-maximum-likelihood">View Spatial error model (ML) (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-error-maximum-likelihood">View Spatial error model (ML) (graph)</a></p>
<h3 id="gpugeographicallytemporallyweightedregression"><code>GPUGeographicallyTemporallyWeightedRegression</code></h3>
<p>Geographically and temporally weighted regression (GTWR; Huang, Wu and Barry 2010) at a fixed or adaptive bandwidth. Every row is fitted by weighted least squares with kernel weights on the space-time distance <code>sqrt(ds^2 + tau dt^2)</code>, where <code>ds</code> is the planar distance, <code>dt</code> the difference of the times in ticks and <code>tau</code> the time scale (the <code>tau</code> of the Python package mgtwr, whose <code>GTWRKernel</code> and <code>GTWR.fit</code> are the oracle). The kernel is Gaussian <code>exp(-z^2 / 2)</code> or bisquare <code>(1 - z^2)^2</code> with <code>z = d / h</code>, chosen at compile time. <code>bandwidth</code> and <code>timeScale</code> are per-frame (<code>getGPUGTWRParameterValues</code>), so a caller can move through the <code>(bandwidth, timeScale)</code> plane without recompiling. With <code>adaptive: true</code>, bandwidth is an integer count of usable neighbours, including the focal observation and zero-distance ties, from 1 to 128. The local bandwidth is the kth space-time distance multiplied by <code>1.0000001</code> (mgtwr convention). A count greater than the usable population, a noninteger count, or a zero kth distance reports <code>SINGULAR</code>. Masked padding never enters the neighbour list.</p>
<p>Set <code>bandwidthSearch: {parameters, maximumIterations}</code> to select both bandwidth and time scale on the GPU. Pack the six per-frame values with <code>getGPUGTWRBandwidthSearchParameterValues({bandwidthBounds: [minimum, maximum], timeScaleBounds: [minimumScale, maximumScale], absoluteTolerance: 1e-3, relativeTolerance: 1e-3})</code>. The outer golden-section search minimizes the time-scale profile; each profile evaluation runs an inner golden-section bandwidth search. Each scalar search evaluates both endpoints and up to <code>maximumIterations</code> interior pairs (default 8, maximum 32). Adaptive bandwidth bounds must be integers in [1, 128]; time-scale bounds may include zero. Equal bounds fix an axis. This is a bounded reference algorithm: the profile is assumed unimodal, and nonsmooth adaptive objectives may have other minima. It does not promise an exhaustive global optimum.</p>
<p><code>output.selectedParameters</code> optionally receives the winning <code>[bandwidth, timeScale]</code> pair. <code>output.status</code> accepts the canonical <code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code> uint32 ports. The count is outer time-scale comparisons; convergence requires the outer interval and the winning inner interval to meet <code>width &#x3C;= max(absoluteTolerance, relativeTolerance * max(abs(lower), abs(upper)))</code> (at least one neighbour for the adaptive inner interval). Adaptive interior comparisons use distinct counts whenever possible; the final interval of at most three counts is also considered resolved once every count in it has been evaluated. Limit flags include the winning inner search. Candidates with singular rows or nonfinite AICc cannot win by dropping observations; exact score ties choose the smaller time scale, then the smaller bandwidth. At the limit, the best finite evaluated model is fitted and published. If no finite candidate exists, selected settings are NaN and included rows report <code>SINGULAR</code>; no convergence is claimed. Invalid raw GPU bounds follow the same path. Per-frame settings and bounds do not recompile; row counts, kernel, adaptive mode and budgets are compile-time. <code>estimatedCommandNodeCount</code> includes the nested search and construction rejects combinations above 32,768 commands. Finished searches gate their later fit dispatches on the GPU.</p>
<p><code>times</code> are float32 ticks after the origin of a <code>temporalContext</code> that declares <code>float32-relative</code> encoding with an origin epoch; the unit is whatever the context declares, and <code>timeScale</code> converts one tick into spatial units squared per tick squared. The local system is solved in coordinates centered on the focal row with the diagonally equilibrated Cholesky factorization shared with the GWR family, so a rank-deficient or ill-conditioned local design reports <code>SINGULAR</code> for that row (NaN coefficients, fitted value and hat) instead of an unstable fit; <code>EXCLUDED</code> marks a masked row or one with a non-finite value. <code>summary</code> has the layout of <code>GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_SUMMARY</code> over the non-singular rows: residual sum of squares, trace of the hat matrix, AICc (the formula of <code>GPUGeographicallyWeightedRegression</code>, mgwr <code>aicc</code>: <code>-2 llf + 2 n (tr S + 1) / (n - tr S - 2)</code>, NaN when <code>n - tr S - 2 &#x3C;= 0</code>, so a GWR and a GTWR fit are comparable and a degenerate bandwidth cannot win a profile search; mgtwr's own <code>aicc</code>, <code>-2 llf + 2 (tr S + 1) (n - 1) / (n - tr S - 1)</code>, is smaller by <code>2 n (k + 1) / (n - k - 2) - 2 (k + 1) (n - 1) / (n - k - 1)</code> with <code>k = tr S</code>: 2.15 at <code>n = 200</code>, <code>k = 60</code>), R squared, observation count, singular row count, sigma squared, log-likelihood and included row count.</p>
<p>Use <code>getGPUGeographicallyTemporallyWeightedRegressionModelResult({summary})</code> for either dense
or indexed readback, including historical summaries. The reader accepts numeric float32
elements, an <code>ArrayBuffer</code>, or a logical <code>Uint8Array</code> byte slice (including a Node <code>Buffer</code>),
preserving its byte offset and length even when unaligned:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUGeographicallyTemporallyWeightedRegressionModelResult} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readGTWRSummary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">summaryBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ArrayBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUGeographicallyTemporallyWeightedRegressionModelResult</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({summary: summaryBytes});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>For an <code>ArrayBuffer</code> read, first construct <code>new Uint8Array(buffer, logicalByteOffset, logicalByteLength)</code>.
The reader validates whole float32 byte lengths and the minimum 12-element (48-byte) summary.
For <code>n=4</code>, <code>RSS=16</code> and <code>tr(S)=2</code>, the decoded row count is 4, status is 0 and Gaussian
log-likelihood is approximately <code>-8.448342855</code>; AICc is <code>null</code> because its correction denominator
is zero. Slot 5 (<code>HAS_VALID_CANDIDATE</code>) is unpublished
(NaN); the GWR reader instead interprets that slot as a bandwidth-selection certificate and must
not be used for GTWR. The GTWR reader's summary <code>status.code</code> is 0 when <code>rowCount > 0</code> usable
rows remain, otherwise 1. It does not certify every local fit or search convergence.
<code>singularRowCount</code> counts included rows whose local solve failed; <code>includedRowCount</code> includes
those rows, whereas <code>rowCount</code> counts only usable rows. Excluded rows are outside both counts;
count excluded rows separately from per-row <code>localStatus</code>, rather than treating singular rows
as excluded or interpreting allocation capacity as an observation count.</p>
<p>An unavailable AICc (<code>n - tr(S) - 2 &#x3C;= 0</code>) becomes <code>null</code> without discarding a finite published
likelihood. True zero-RSS fits publish <code>+Infinity</code> log-likelihood and, when that correction
denominator is positive, <code>-Infinity</code> AICc. These infinities are retained by the reader. GTWR
computes residuals and fit statistics from the centered solve before fitted responses are rounded
back to the original response magnitude: a rounded fitted value equal to an observation does not
certify zero RSS. Original-space intercepts retain a compensated correction while predictor and
response origins cancel. This differs from GWR's floored finite candidate-selection objective.</p>
<p>The fit is float32 and planar with a native metric (<code>spatialContext</code>, default planar/native;
other coordinate spaces are rejected), with at most 11 predictors. The reference route,
<code>searchStructure: 'brute-force'</code>, visits all training rows for each focal fit
(<code>O(rows^2 x predictors^2)</code>) and accepts at most 32,768 rows (<code>GPU_GTWR_MAXIMUM_ROW_COUNT</code>).
The grid route accepts at most 16,777,216 rows (<code>GPU_GTWR_MAXIMUM_INDEXED_ROW_COUNT</code>), subject
to device bindings and scratch allocations. It requires compact support (bisquare, or Gaussian
with a positive finite float32 <code>gaussianCutoff</code>) and no <code>bandwidthSearch</code>. The default is grid
when these conditions hold, otherwise brute force. An explicit ineligible grid request is rejected.
<code>gaussianCutoff</code> is in bandwidth multiples: weights are zero when space-time distance exceeds
<code>gaussianCutoff * bandwidth</code> on either route. It deliberately changes Gaussian support; omitting
it retains untruncated Gaussian reference fits. Grid candidate traversal uses spatial bounds
and tests the full space-time distance. Bandwidth/time-scale search retains the reference route's
32,768-row bound and its separate 32,768-command budget. <code>gtwr-bandwidth-search.spec.ts</code> compares adaptive fits and search AICc with independent NumPy fits and exhaustive grids, including ties, padding, purely spatial bounds, singular/empty candidates and iteration limits. <code>gtwr-mgtwr.spec.ts</code> compares coefficients, fitted values, residuals, hat diagonals and summary statistics with mgtwr 2.0.5 output for four configurations (Gaussian and bisquare, time scale 0, 1.5, 2 and 8) and checks time-shift invariance, a larger time scale changing the fit, rank-deficient designs and masked rows. mgtwr declares no licence, so it is executed as an oracle (<code>test/oracles/gtwr-mgtwr-oracle.py</code>) and no code is copied.</p>
<p>The small independent <code>temporal-gwr-audit.oracle.py</code> fixture uses weighted QR to check every
fit, hat, residual, summary and search-status output with tied distances and masked rows.
Dense and indexed GTWR accumulate response differences from a local response anchor, then restore
the anchor after the centered solve; a large response intercept does not erase a small slope.
The exact <code>y=1000000+x</code> regression checks slope 1 and zero residuals directly.
It also checks changed units: scaling space by <code>a</code> and time ticks by <code>b</code> requires bandwidth
<code>a*h</code> and time scale <code>tau*a²/b²</code> for the same fit. Adaptive neighbor counts stay unchanged.
GTWR scales extreme coordinates before subtraction when needed and normalizes distances before
squaring when their squared lengths can underflow or overflow. It carries the scale through
bandwidth normalization when needed. Adaptive selection can use a kth distance outside the
native float32 range. The grid also scales extreme bin extents to keep their
reciprocals representable. It visits the full axis when its support bound could overflow, then
checks the kernel weight for each candidate.
Node specs interpret emitted WGSL; the headless companion checks dense and indexed fits against
the same literals.
GTWR and multiscale GTWR capture compile-time props, context metadata, nested output/status
records and search budgets at construction. Mutating the caller's original props does not add
sweeps or change validated ports; the captured GPU views still read their current buffer contents.</p>
<p>{/* lens:GPUGeographicallyTemporallyWeightedRegression */}</p>
<h3 id="gpumultiscalegeographicallytemporallyweightedregression"><code>GPUMultiscaleGeographicallyTemporallyWeightedRegression</code></h3>
<p>Multiscale GTWR by backfitting, following mgtwr <code>multi_bws</code>. A GTWR fit at the initial <code>(bandwidth, timeScale)</code> starts the components <code>beta_j x_j</code> (the intercept is component 0). Each iteration visits the components in order and smooths the partial residual <code>beta_j x_j + err</code> with a one-covariate local regression at that component's own bandwidth and time scale, <code>beta_ij = sum_l w_il x_lj r_l / sum_l w_il x_lj^2</code>, updating <code>err</code> before the next component (Gauss-Seidel order). <code>iterationCount</code> (1 to 32) is compile-time and every iteration runs; <code>output.scores</code> holds mgtwr's convergence score <code>sqrt(sum (XB_new - XB_old)^2 / n / sum (sum_j XB_new)^2)</code> for each iteration, so a caller sees where mgtwr would have stopped. Without <code>bandwidthSearch</code>, bandwidths are supplied by the caller (<code>getGPUMGTWRParameterValues</code>). With it, the initial GTWR fit and every component's partial-residual, no-intercept local regression select their bandwidth and time scale using the nested profile search above. Component AICc uses the partial response, residual sum of squares and smoother trace <code>sum_i x_ij^2 / sum_l w_il x_lj^2</code>. <code>adaptive</code> also applies to every component. The search bounds are shared by the initial and component searches. <code>output.selectedParameters</code> has the same <code>2 + 2 (predictorCount + 1)</code> layout as the input parameters, holding the initial pair and the last pair for each component. <code>output.status</code> sums outer comparisons over all searches, ANDs convergence and ORs limit flags. Backfitting itself still executes its fixed iteration count and publishes its score history. Command-budget validation includes every search, so larger combinations of backfit and search budgets are refused at construction. A row whose initial local fit is singular starts from zero components, and a component smoother whose weighted <code>x^2</code> sum is not positive leaves a NaN coefficient (status <code>SINGULAR</code>) and contributes nothing.</p>
<p>The spec compares the final coefficients, residuals and the whole score history with <code>mgtwr.function.multi_bws</code> run with fixed per-component bandwidths and time scales for two configurations that converge in five iterations.
The separate <code>temporal-gwr-audit.oracle.py</code> uses a simultaneous component block solve on a
balanced two-site fixture. It checks every output independently, including a nonzero first
convergence score, the zero second score, selected parameter pairs, singleton-search status
aggregation, masked rows and space/time/predictor rescaling.
Initialization, component smoothing, and component bandwidth search share GTWR's scaled
distance calculation for coordinate differences and squared lengths near the float32 limits.
Multiscale GTWR refuses <code>gaussianCutoff</code> to keep the exact Gaussian/bisquare kernel in initialization
and every component, and refuses <code>searchStructure</code> because component smoothing uses bounded
exhaustive traversal. Omit those props for multiscale fitting; use
<code>GPUGeographicallyTemporallyWeightedRegression</code> for truncated or indexed single-scale fits.</p>
<p>See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">local variability and regression extensions</a> for the expanded
statistics, fixed, finite-grid or golden-section-selected multiscale fits, generalized local models, pooled panels and regimes.</p>
<p>{/* lens:GPUMultiscaleGeographicallyTemporallyWeightedRegression */}</p>
<h2 id="mgwr-bandwidth-selection-and-limits">MGWR bandwidth selection and limits</h2>
<p><code>GPUMultiscaleGeographicallyWeightedRegression</code> and its GPU/CPU operation forms accept
<code>bandwidthSelection: {criterion: 'AICc', searchMethod: 'golden-section', maximumSearchIterations: 30}</code>.
<code>bandwidthCandidates</code> then holds two positive finite distance bounds per component, in
<code>[interceptLower, interceptUpper, predictor0Lower, predictor0Upper, ...]</code> order, with
<code>bandwidthCandidateCount: 2</code>. Equal bounds select a fixed bandwidth; reversed or invalid bounds
invalidate the fit. The existing finite-grid mode remains the default, as does the
<code>'leave-one-out'</code> criterion. Candidate/bound values can change per frame.</p>
<p>Each backfit component selects its bandwidth from the scalar regression on its current partial
response, following <a href="https://github.com/pysal/mgwr/blob/master/mgwr/search.py">PySAL mgwr multi_bw</a>.
For AICc, include the focal observation and compute
<code>n log(max(RSS / n, 1e-30)) + n log(2π) + n (n + tr(H_j)) / (n - tr(H_j) - 2)</code>.
<code>H_j</code> is that scalar partial-response smoother, and <code>n</code> counts complete, unmasked rows.
The GPU accumulates power-of-two-scaled residual squares and recovers <code>RSS / n</code> using that
included count, so an overflowing intermediate RSS does not reject a representable variance.
A nonpositive denominator or any failed local fit rejects the candidate. Grid ties select the
first candidate; golden-section ties keep the lower interior point. Golden-section shares GWR's
<code>delta = 0.38197</code> and score tolerance <code>max(1e-6, 4e-6 max(abs(scores)))</code>, with at most 64 search
iterations. MGWR also evaluates the upper endpoint and keeps it if it is better than the
interior winner. A feasible endpoint keeps an initially infeasible interior bracket searchable.
If the search budget is exhausted, it returns the better of that endpoint and the last interior
winner. The
contributor retains OLS initialization (zero with full inference), its relative-contribution
backfit stopping rule, and unrounded distance bandwidths; it does not reproduce PySAL's initial
single-bandwidth GWR fit, SOC stopping rule, or two-decimal bandwidth rounding.</p>
<p>For the <strong>full MGWR model</strong>, the trace is <code>tr(S) = sum_j tr(R_j)</code>, where <code>R_j</code> is the coupled
component response operator propagated through the backfit, conditional on the selected bandwidth
history (Li and Fotheringham, 2020, <a href="https://doi.org/10.1080/13658816.2020.1720692"><em>Computational improvements to multi-scale geographically
weighted regression</em></a>). This is the trace in
<code>inference.output.summary[0]</code>, and each <code>tr(R_j)</code> is in <code>effectiveParameters</code>. Summing independent
scalar <code>H_j</code> traces would give a different full-model effective parameter count. Standard errors
remain conditional on bandwidth history. Optional <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#bandwidth-confidence-intervals">bandwidth confidence intervals</a>
describe the last sweep's evaluated AICc candidates. Coefficient uncertainty from bandwidth
reselection remains outside the inference calculation.
To estimate marginal coefficient intervals across caller-supplied response refits, use the separate
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#coefficient-intervals-from-bandwidth-reselection"><code>coefficientConfidenceInterval</code> option</a>.</p>
<p>At extreme float32 magnitudes, GPU full inference accumulates residual squares exactly from
the stored response and fitted values and rounds the variance once, with ties to even.
It preserves representable subnormal variances. Scaling the smoother-derivative squares
also preserves finite standard errors when an intermediate square would overflow.
At and above the float32 round-to-nearest overflow midpoint (<code>2^128 - 2^103</code>), the residual
variance in <code>inference.output.summary[2]</code> is infinity, inference status is 2, and standard
errors and effective parameters are NaN.</p>
<p>Planar bisquare and explicitly truncated Gaussian fits automatically use the shared GWR grid from
1,024 rows. The square dimensions are <code>ceil(sqrt(rows / 8))</code>, capped at 1,024 per axis.
<code>indexGridSize: false</code> forces the dense path. Untruncated Gaussian and great-circle
fits retain the dense fallback, including an explicit grid with an untruncated Gaussian kernel.
Limits are 65,536 dense rows and 1,048,576 indexed rows, subject to bindings; 24 centered
predictors (<code>p</code>), hence 25 design columns including the intercept; 128 backfit sweeps;
32 finite-grid candidates per component; and the shared 32,768 command-node budget.
The convergence reduction has at most 256 partial groups; this is neither a predictor nor a
candidate capacity. The
selection score buffer needs <code>rows * candidateWidth * 16</code> bytes in one storage binding
(<code>candidateWidth = 3</code> for golden-section: two interior points and the upper endpoint), checked against the device limit. Full inference retains
both <code>n &#x3C;= 128</code> and <code>n^3 * (p + 1) * maximumIterations &#x3C;= 268435456</code>,
where <code>n = response.length</code> and <code>p = predictorCount</code>. The CPU twin uses float64 internally. Both backends honor
<code>maximumIterations</code> (default 32); finite unfinished fits publish coefficients and predictions with
status 3, while inference remains unavailable until convergence. The CPU accepts budgets above
the GPU's 128-sweep cap. Near-tied scores can produce different bandwidths within float32 error.
Float32 coefficient or prediction overflow produces numerical-failure code 4 and NaN outputs.
The optional <code>output.status.componentSearchIterationLimitReached</code> has one flag per design
column; it reports any exhausted golden-section search independently of backfit convergence,
accumulates across sweeps, and resets each execution. Both operation constructors snapshot their
sweep budgets. The website labels finite limit estimates separately from exclusions and failures.</p>
<p>The independent <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/spatial-regression/multiscale-bandwidth-selection-fixtures.py">NumPy fixture generator</a>
records the initialization and stopping differences and checks scalar selection plus coupled traces.</p>
<p>MGWR construction uses exact logical lengths, unlike the capacity-prefix OLS/GWR outputs.
The GPU contributor captures the settings and view bindings at construction, including the
grid dimensions and the nested output and inference ports. Every lowering uses those bindings.
The contributor rejects overlapping logical ranges among the writable outputs, including
inference outputs supplied through inherited properties.
For <code>n = response.length</code> and <code>p = predictorCount</code>, inputs are packed row-major predictors
(<code>n * p</code>), <code>n</code> positions/responses and an optional <code>n</code>-row mask. <code>parameters</code> has capacity
<strong>at least <code>p + 2</code></strong>: tolerance followed by <code>p + 1</code> component bandwidths. When supplied,
<code>bandwidthCandidates</code> has exactly <code>(p + 1) * bandwidthCandidateCount</code> float32 entries;
golden-section uses two bounds per component and <code>bandwidthCandidateCount: 2</code>.</p>
<table>
<thead>
<tr>
<th>MGWR output port</th>
<th align="right">Exact logical element count</th>
<th>Element type</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.coefficients</code></td>
<td align="right"><code>n * (p + 1)</code></td>
<td>float32, row-major, intercept first</td>
</tr>
<tr>
<td><code>output.fitted</code></td>
<td align="right"><code>n</code></td>
<td>float32</td>
</tr>
<tr>
<td><code>output.status.codes</code></td>
<td align="right"><code>n</code></td>
<td>uint32, primary result rows</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td align="right"><code>1</code></td>
<td>uint32, completed sweeps</td>
</tr>
<tr>
<td><code>output.selectedBandwidths</code> (optional)</td>
<td align="right"><code>p + 1</code></td>
<td>float32</td>
</tr>
<tr>
<td><code>output.partialResponses</code> (optional)</td>
<td align="right"><code>n * (p + 1)</code></td>
<td>float32, row-major, intercept first</td>
</tr>
<tr>
<td><code>output.conditionalStandardErrors</code> (optional)</td>
<td align="right"><code>n * (p + 1)</code></td>
<td>float32; requires exactly one float32 <code>noiseVariance</code></td>
</tr>
<tr>
<td><code>output.status.componentSearchIterationLimitReached</code> (optional)</td>
<td align="right"><code>p + 1</code></td>
<td>uint32</td>
</tr>
<tr>
<td><code>inference.output.standardErrors</code></td>
<td align="right"><code>n * (p + 1)</code></td>
<td>float32</td>
</tr>
<tr>
<td><code>inference.output.effectiveParameters</code></td>
<td align="right"><code>p + 1</code></td>
<td>float32</td>
</tr>
<tr>
<td><code>inference.output.summary</code></td>
<td align="right"><code>4</code></td>
<td>float32</td>
</tr>
<tr>
<td><code>inference.output.status</code></td>
<td align="right"><code>1</code></td>
<td>uint32</td>
</tr>
<tr>
<td><code>bandwidthConfidenceInterval.output.bounds</code> (optional)</td>
<td align="right"><code>p + 1</code></td>
<td>float32x2, lower and upper distance bounds</td>
</tr>
<tr>
<td><code>bandwidthConfidenceInterval.output.validity</code> (optional)</td>
<td align="right"><code>p + 1</code></td>
<td>uint32, one flag per design column</td>
</tr>
</tbody>
</table>
<p>The full-inference ports apply only when <code>inference</code> is requested, under both guards above.
<code>conditionalStandardErrors</code> is the separate fixed-noise conditional route; requesting it alone
does not request the coupled full-inference response operators.</p>
<p>Planar finite-support GGWR automatically builds a grid above 65,536 rows when <code>indexGridSize</code> is
omitted. <code>indexGridSize: false</code> forces dense traversal, with a cap of 65,536 rows. An explicit
grid with fixed, untruncated Gaussian support accepts at most 1,048,576 rows, subject to bindings.
This is an input/allocation bound: each focal fit and each IRLS iteration still visits every
training row, so neighborhood traversal is quadratic even with that explicit grid. Bisquare and
Gaussian with a cutoff use finite-support cell traversal and accept up to 16,777,216 indexed
rows, subject to bindings. GGWR local inference uses its selected fit route's row and
device-binding limits.</p>
<p>These GGWR fit capacities do not enlarge bandwidth-selection work limits. AICc grid and golden
searches using dense or untruncated Gaussian traversal are capped at <strong>4,096 total input slots</strong>
(<code>GENERALIZED_GWR_MAXIMUM_SEARCH_ROWS</code>), even with an explicit grid. Finite-support indexed
selection retains its 16,777,216-row bound subject to bindings and command budget. See
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/adaptive-generalized-gwr#aicc-golden-section-bandwidth-selection">AICc bandwidth-selection limits</a>.</p>
<h3 id="partial-responses-for-prediction">Partial responses for prediction</h3>
<p>Request <code>output.partialResponses</code> to retain the inputs to the last completed update of
each component. Allocate one row-major float32 value per observation and design column,
with the intercept first. Excluded rows and failed fits write NaN. A finite
iteration-limit result retains its last sweep's partial responses and can still predict.
Pass this view, <code>output.selectedBandwidths</code> and <code>output.status.codes</code> into
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpulocalregressionprediction"><code>GPULocalRegressionPrediction</code></a>
along with the original training inputs and the new query inputs.</p>
<p>The named CPU and GPU MGWR operations expose the same optional <code>partialResponses</code> port.
The typed-array CPU fit accepts <code>computePartialResponses: true</code> to return the equivalent
array.</p>
<h2 id="gpulocalregressionprediction"><code>GPULocalRegressionPrediction</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Add the fit and then the
prediction producer to the same command graph. Pass the original training positions and
predictors, separate query positions and predictors, and the fit's spatial context and
resolved Gaussian cutoff when applicable. Both predictor matrices use row-major float32
values in the same column order with an implicit intercept. Positions are packed
<code>float32x2</code>. GWR and MGWR support planar Euclidean and great-circle distances. A supplied
great-circle radius must remain positive and finite in float32.</p>
<ul>
<li>For <code>model.kind: 'gwr'</code>, supply <code>response</code>, the training <code>mask</code> if used, the original
<code>parameters</code> buffer, and the fit's <code>output.selectedBandwidth</code> two-value view. Each
query gets a fresh centered weighted regression over eligible training rows. Adaptive
bandwidth uses the k-th retained training distance. The Gaussian kernel normalizes
weights relative to the nearest eligible training observation and honors a supplied cutoff.</li>
<li>For <code>model.kind: 'mgwr'</code>, match the fit's <code>kernel</code>. Supply <code>selectedBandwidths</code>,
<code>partialResponses</code> and <code>codes</code> from the fit. Prediction solves a scalar weighted
regression for each component from its captured partial response, then combines the
coefficients with the query predictors. Excluded training rows are skipped.</li>
</ul>
<p>Allocate <code>output.predictions</code> and <code>output.validity</code> for one float32 value and one uint32
flag per query. An invalid query or unsolved component writes NaN and validity 0.
Optional one-word uint32 <code>output.status.approximation</code> reports truncated Gaussian support.
Optional <code>output.status.iterationLimitReached</code> reports a finite MGWR iteration-limit fit
and is zero for GWR and GTWR.</p>
<p>The GPU route is bounded to 4,096 training rows, 65,536 query rows and 8,388,608
training/query pairs, subject to storage-binding limits. GWR supports 1–11 predictors and
adaptive counts from 2 to the configured maximum of at most 128. MGWR supports 1–24
predictors with distance bandwidths per component.</p>
<p><code>GPULocalRegressionPredictionOperation</code> and <code>CPULocalRegressionPredictionOperation</code>
use named resources and share the same port names, formats and lengths.
<code>computeLocalRegressionPredictionOnCPU</code> accepts typed arrays. The CPU forms use
float64 distances and accumulation with weighted QR for GWR and GTWR. The GPU dispatch row and
pair limits do not apply to the CPU forms.</p>
<h3 id="gtwr-prediction">GTWR prediction</h3>
<p>Set <code>model.kind</code> to <code>'gtwr'</code> and supply the fit's training <code>response</code>, optional <code>mask</code> and
<code>times</code>, plus a separate <code>queryTimes</code> view. Each time view holds one packed float32 tick
per position. Both views use the same tick unit and signed Int64 bigint origin in a shared
<code>model.temporalContext</code> with <code>encoding: 'float32-relative'</code>. Positions use planar native
coordinates. Set <code>model.kernel</code> (<code>'gaussian'</code> by default, or <code>'bisquare'</code>),
<code>model.adaptive</code> (false by default), and top-level <code>gaussianCutoff</code> to match the fit.</p>
<p>Pass the fit's parameter view, packed with <code>getGPUGTWRParameterValues</code>, as <code>model.parameters</code>.
For a searched fit, use its <code>output.selectedParameters</code> view and inspect its search status
before consuming the selected values. Prediction reads the first two words
<code>[bandwidth, timeScale]</code> and uses those settings directly. The times, settings and other
view contents can change between submissions of the same compiled graph.</p>
<p>Each query gets a new intercept-inclusive weighted least squares fit using the
space-time distance <code>sqrt(dx^2 + dy^2 + timeScale * dt^2)</code>. <code>timeScale</code> is finite and
nonnegative, in squared spatial units per squared tick. Zero gives spatial-only distance
and still requires finite timestamps. A training row at the query's position and a
different time has positive distance when the time scale is positive. A training row
coincident in space and time is eligible at distance zero. The query itself contributes
no observation. Masked rows and rows with non-finite coordinates, times, predictors or
responses are excluded before distance ranking.</p>
<p>The first parameter word holds a positive finite fixed distance or, in adaptive mode,
an integer count from 1 to 128. Adaptive prediction uses the kth eligible training
distance multiplied by <code>1.0000001</code>, the same bandwidth convention as dense and indexed
GTWR fitting. Invalid settings, a missing or zero kth distance, an invalid query
timestamp, and a deficient local design yield NaN and validity 0. GTWR accepts 1–11
predictors, excluding the intercept, on both CPU and GPU.</p>
<p>Gaussian prediction uses weights relative to the closest eligible training row so a
common underflowing factor cancels. A configured Gaussian cutoff still uses absolute
distance in bandwidth units. The optional single-word <code>output.status.approximation</code> is
1 for Gaussian prediction with a cutoff and 0 otherwise. In both named graph operations,
<code>times</code> and <code>queryTimes</code> are input port names and the standard prediction outputs apply.</p>
<p>The GPU uses the supported response range to center its solve and compensates the
float32 Gram sums before factorization. The CPU's float64 weighted QR can differ near
rank thresholds, support boundaries and relative-weight underflow. Both forms center
predictors at the first nearest eligible row. Predictor contrasts smaller than the
spacing of the centered values can be rounded away. At centered magnitudes in
<code>[2^60, 2^61)</code>, the spacing is <code>2^37</code> for float32 on the GPU and <code>2^8</code> for float64 on
the CPU.</p>
<p>{/* lens:GPULocalRegressionPrediction */}</p>
<h2 id="gpuspatiallaggedregression"><code>GPUSpatialLaggedRegression</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply finite row-major
<code>predictors</code>, the <code>response</code> and validated square whole or chunked CSR <code>weights</code>.
The lag stage applies the supplied weights without normalization. It writes the
lag of every input predictor to <code>output.laggedPredictors</code>, and the original predictors
followed by selected lagged columns to <code>output.design</code>. Set <code>laggedPredictorColumns</code> to
unique zero-based indices in coefficient order. Omission selects every column.</p>
<table>
<thead>
<tr>
<th><code>model.kind</code></th>
<th>Estimator</th>
<th>Dependence coefficient</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>slx</code></td>
<td>Ordinary least squares on the augmented design. The optional OLS mask filters fitting rows after computing the lag.</td>
<td>—</td>
</tr>
<tr>
<td><code>durbin</code></td>
<td>Spatial lag maximum likelihood on the augmented design with an endogenous response lag.</td>
<td><code>rho</code>, after the lagged predictor coefficients.</td>
</tr>
<tr>
<td><code>sdem</code></td>
<td>Spatial error maximum likelihood on the augmented design.</td>
<td><code>lambda</code>, after the lagged predictor coefficients.</td>
</tr>
</tbody>
</table>
<p>All three estimators add one implicit intercept. The original and selected lagged
predictors together occupy at most 15 columns for SLX and SDEM or 14 for Durbin.
Pass the selected estimator's output views as <code>model.output</code>. SLX supports scalar
<code>status.code</code>. The maximum-likelihood variants can also write scalar <code>status.converged</code>.
Incoming weight overflow and candidate overflow invalidate dependent results.
The lag stage rejects input completion certificates. Durbin-specific impacts require
a separate analysis.
Pass the published Durbin fit and its weight moments to
<a href="#gpuspatialdurbinimpacts"><code>GPUSpatialDurbinImpacts</code></a> to compute those effects.</p>
<p>{/* lens:GPUSpatialLaggedRegression */}</p>
<h2 id="gpuglobalpoissonglm"><code>GPUGlobalPoissonGLM</code></h2>
<p>Fits one Poisson count model with expected counts <code>exp(offset + intercept + predictors · slopes)</code>.
Supply <code>offset[row] = log(exposure[row])</code> for positive exposure. Omit the offset for unit exposure.
The response is a packed float32 vector of integral counts from 0 through <code>2^24</code>. Supply predictors
in row-major order with finite entries in <code>[-1024, 1024]</code> and offsets in <code>[-20, 20]</code>.
<code>predictorCount</code> excludes the implicit intercept. Omit <code>predictors</code> for an intercept-only model.</p>
<p>A zero uint32 <code>mask</code> entry excludes its row before inspecting the input values. The fit omits
unmasked malformed rows as well and counts those in <code>status.invalidCount</code>. <code>status.validCount</code>
counts admitted observations. <code>output.fittedMeans</code> preserves input order with NaN for excluded
rows, and <code>output.coefficients</code> starts with the intercept. Subtract the admitted fitted means from
the observed counts for response residuals. Use the published coefficients with held-out
predictors and log exposures to compute held-out predictions.</p>
<p>The GPU accepts 1–1,048,576 rows, 0–8 predictors and 0–128 coefficient updates, subject to device
storage and dispatch limits. <code>output.coefficients</code> and <code>output.fittedMeans</code> are packed float32 views
with at least <code>predictorCount + 1</code> elements and <code>response.length</code> elements, respectively. The
fit-wide <code>output.validity</code> and each <code>output.status</code> field require exactly one packed uint32 row.
Output ranges must be disjoint, including their aligned binding ranges, and outputs cannot share
input buffers. The GPU writes only the result prefixes and leaves trailing numeric capacity intact.</p>
<p>Use a caller-owned <code>GPUParameterBuffer</code> or packed scalar view for the per-frame tolerance. The
supported range is <code>[1e-7, 1e-3]</code> at float32 precision and the default is <code>1e-5</code>. The default
<code>maximumIterations</code> is 64. View contents may change between submissions. Row and column counts,
the iteration budget and optional bindings are fixed when declaring the graph.</p>
<p>The fit initializes the intercept to <code>log(sum(response)) - log(sum(exp(offset)))</code> on admitted rows
and starts slopes at zero. Fisher scoring solves the Poisson IRLS equations for each coefficient
increment. Damping limits the change in any admitted log mean to one. A completed update meets
the tolerance when the largest absolute undamped change of an admitted log mean is at most the
tolerance. <code>iterationCount</code> counts completed updates. A usable iterate at budget exhaustion,
including at zero updates, has <code>validity = 1</code>, <code>converged = 0</code> and <code>iterationLimitReached = 1</code>.</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Name</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td><code>OK</code></td>
<td>The current iterate is usable, including when the budget is exhausted.</td>
</tr>
<tr>
<td>1</td>
<td><code>NO_USABLE_ROWS</code></td>
<td>All rows are masked or invalid.</td>
</tr>
<tr>
<td>2</td>
<td><code>ZERO_RESPONSE</code></td>
<td>Admitted counts sum to zero, so the intercept has no finite maximum.</td>
</tr>
<tr>
<td>3</td>
<td><code>RANK_DEFICIENT</code></td>
<td>Too few usable rows or a deficient weighted design.</td>
</tr>
<tr>
<td>4</td>
<td><code>NUMERICAL_FAILURE</code></td>
<td>Nonfinite arithmetic or a log mean outside <code>[-60, 60]</code>.</td>
</tr>
<tr>
<td>5</td>
<td><code>INVALID_PARAMETERS</code></td>
<td>Tolerance is nonfinite or outside its bounds.</td>
</tr>
<tr>
<td>6</td>
<td><code>COEFFICIENT_PRECISION_LOSS</code></td>
<td>Rounding the CPU coefficients for publication changes an admitted log mean by more than tolerance or moves it outside <code>[-60, 60]</code>.</td>
</tr>
<tr>
<td>7</td>
<td><code>INFORMATION_UNDERFLOW</code></td>
<td>A nonzero GPU column has a weighted sum of squares below the smallest normal float32 value, <code>2^-126</code>.</td>
</tr>
</tbody>
</table>
<p>After parameter validation, the fit checks for no usable rows, too few usable rows for the
coefficient count and a zero response total, in that order. It also checks rank at the final
coefficients, including at zero budget. The GPU rejects an equilibrated information pivot ratio
below <code>1e-6</code>, checking information underflow before equilibration. An all-zero GPU column reports
rank deficiency. The GPU uses fixed-order reductions without a cross-device bitwise guarantee.
An unusable fit writes NaN coefficients and fitted means, and zero flags for validity, convergence
and budget exhaustion. General Poisson separation diagnostics remain outside this fit.</p>
<p>Use <code>GPUGlobalPoissonGLMOperation</code> for a GPU graph stage or <code>CPUGlobalPoissonGLMOperation</code>
for binary64 arithmetic on the same named float32 and uint32 graph ports. The latter reads back
GPU-resident inputs. Use <code>computeGlobalPoissonGLMOnCPU(input, options, id?)</code> for typed arrays.
The CPU accepts up to 64 predictors, with packed lengths and iteration counts bounded by uint32
and subject to available memory. It uses a streaming QR factor of the weighted design after
centering and scaling predictors, with a singular-value ratio cutoff of
<code>max(64, validCount) * Number.EPSILON</code>. Rank decisions and iteration counts can differ between
backends. The CPU checks that its published float32 coefficients reproduce admitted log means
within tolerance and evaluates successful fitted means from the published coefficients.</p>
<p>{/* lens:GPUGlobalPoissonGLM */}</p>
<p>{/* parameters: GPUGlobalPoissonGLM generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuglobalpoissonglm-parameters"><code>GPUGlobalPoissonGLM</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUGlobalPoissonGLM</code>.</p>
<ul>
<li>Packer: <code>getGPUGlobalPoissonGLMParameterValues(tolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>tolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuspatialdurbinimpacts"><code>GPUSpatialDurbinImpacts</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Add this contributor after
<a href="#gpuspatiallaggedregression"><code>GPUSpatialLaggedRegression</code></a> with <code>model.kind: 'durbin'</code>. Allocate
<code>powerTraces</code>, <code>powerSums</code> and <code>infinityNorm</code> together in the fit's <code>model.output</code>, then pass that
object as <code>fit</code>. Use the original predictor count, the weights row count and the same lagged
column selection and order as in the fit.</p>
<p>The fit table has four float32 values per row. The contributor reads the first value in each
row, in order <code>[intercept, beta..., theta..., rho]</code>. The <code>beta</code> rows follow the original design
and the <code>theta</code> rows follow the selected lagged columns. An unselected predictor has <code>theta = 0</code>.
The input moments are <code>tr((W / s)^q)</code> and <code>1ᵀ(W / s)^q 1</code> for powers <code>q = 1..maximumPower</code>,
with <code>s</code> supplied by <code>infinityNorm</code>.</p>
<p>For each original predictor the marginal-effect matrix is <code>(I − rho W)⁻¹(beta I + theta W)</code>
(LeSage and Pace, 2009). Direct is its mean diagonal, indirect its mean off-diagonal row sum,
and total its mean row sum. The float32 series retains terms through <code>W^maximumPower</code>. At
<code>rho = 0</code> it reduces to <code>beta I + theta W</code>. Predictors with a zero lagged coefficient use the
<a href="#gpuspatiallagimpacts"><code>GPUSpatialLagImpacts</code></a> result.</p>
<p>Admission requires solver code 0 and <code>abs(rho) * infinityNorm &#x3C; 1</code>. An optional
<code>fit.status.converged</code> describes stationarity, so a successful constrained optimum can publish
impacts. Failed admission writes NaN. Nonfinite <code>beta</code> or <code>theta</code> invalidates its predictor row.
For nonzero <code>theta</code>, the kernel recovers a rounding residual before taking the zero-coefficient
shortcut and refines direct or total effects when they nearly cancel. If <code>rho * beta + theta</code>
evaluates to a nonfinite float32, the kernel writes a NaN row even when the exact scaled effects
would be finite. Truncation, float32 arithmetic and sampling error from stochastic traces limit
accuracy. With exact moments, the omitted matrix has infinity norm at most
<code>abs(rho * beta + theta) * s * abs(rho * s)^maximumPower / (1 − abs(rho * s))</code>.</p>
<h3 id="gpuspatialdurbinimpacts-parameters"><code>GPUSpatialDurbinImpacts</code> parameters</h3>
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
<td><code>id</code></td>
<td><code>string</code> (optional)</td>
<td>Node and scratch prefix. Defaults to <code>spatial-durbin-impacts</code>.</td>
</tr>
<tr>
<td><code>fit</code></td>
<td><code>GPUSpatialDurbinImpactsProps['fit']</code></td>
<td>Durbin ML table, <code>status.code</code>, optional <code>status.converged</code>, and all three weight moment views.</td>
</tr>
<tr>
<td><code>predictorCount</code></td>
<td><code>number</code></td>
<td>1–13 original columns. The original and selected lagged columns together occupy at most 14 columns before the intercept.</td>
</tr>
<tr>
<td><code>laggedPredictorColumns</code></td>
<td><code>readonly number[]</code> (optional)</td>
<td>At least one unique zero-based original column index, in fit order. Omit when the fit lagged all original columns in order.</td>
</tr>
<tr>
<td><code>rowCount</code></td>
<td><code>number</code></td>
<td>Number of rows of the weights that supplied the moments, from 1 to 4,294,967,295.</td>
</tr>
<tr>
<td><code>maximumPower</code></td>
<td><code>number</code></td>
<td>1–256. Use the full series or a prefix of the moments that the fit actually wrote.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUSpatialDurbinImpactsOutput</code></td>
<td>Caller-owned <code>impacts</code> holds at least <code>3 * predictorCount</code> float32 values as <code>[direct, indirect, total]</code> in original predictor order. An optional one-word uint32 <code>status.approximation</code> receives 1 on each submission.</td>
</tr>
</tbody>
</table>
<p>The outputs can share a buffer at disjoint aligned binding ranges. Inputs and outputs must be
disjoint. Fit and moment contents can change between submissions of the same compiled graph.
Rebuild the graph when the counts, column selection, power budget or bound views change.</p>
<p>{/* lens:GPUSpatialDurbinImpacts */}</p>
<h2 id="gpudynamicspatialpanelregression"><code>GPUDynamicSpatialPanelRegression</code></h2>
<p>Fits a balanced, equally spaced spatial panel with entity fixed effects and one temporal lag.
First differencing removes the entity effects. The fitted equation is
<code>Δy(t) = temporalCoefficient × Δy(t−1) + spatialCoefficient × WΔy(t) + ΔX(t)β + Δerror(t)</code>.
The first equation for each entity uses periods 2, 1 and 0, in zero-based period order.
The same entity CSR applies at every period. Its supplied weights keep their original scale, and
islands have zero spatial lag.</p>
<p>Supply every instrument column explicitly, including columns needed to identify any optional
predictors. Instrument row <code>period * entityCount + entity</code> aligns with that period's equation
for the entity. Instrument rows for periods 0 and 1 are ignored. For example, put <code>y(t−2)</code> on
row <code>(t, entity)</code> if the model assumptions support lag-two levels as instruments. The fit uses
ordinary 2SLS projection weights <code>(ZᵀZ)⁻¹</code>. The caller establishes instrument exogeneity.
See <a href="https://doi.org/10.2307/2297968">Arellano and Bond (1991), section 2</a>.</p>
<p>GPU equation assembly feeds two bounded, serial, column-pivoted Householder QR factorizations.
The first transforms the response and regressors into instrument space. The second solves the
projected system. Both compare squared pivots with <code>1e-4</code> in the original unit-column scale.
Consumed response, predictor, instrument and weight magnitudes must be at most 65,536. GPU
column scaling uses a norm floor of <code>2^-32</code>.</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Meaning</th>
<th><code>rowCount</code></th>
</tr>
</thead>
<tbody>
<tr>
<td>0 <code>OK</code></td>
<td>All coefficients are usable and validity is one</td>
<td><code>entityCount * (periodCount - 2)</code></td>
</tr>
<tr>
<td>1 <code>INSUFFICIENT_PERIODS</code></td>
<td>Fewer than three periods</td>
<td>0</td>
</tr>
<tr>
<td>2 <code>RANK_DEFICIENT_INSTRUMENTS</code></td>
<td>Fewer equations than instrument columns, or the instrument matrix fails the rank check</td>
<td>Equation count</td>
</tr>
<tr>
<td>3 <code>UNDERIDENTIFIED</code></td>
<td>Projected regressors fail the rank or relevance check</td>
<td>Equation count</td>
</tr>
<tr>
<td>4 <code>INVALID_INPUT</code></td>
<td>Malformed CSR or nonfinite consumed input data</td>
<td>0</td>
</tr>
<tr>
<td>5 <code>INPUT_INCOMPLETE</code></td>
<td>Supplied CSR completeness or loss evidence suppresses the fit before other fit diagnostics</td>
<td>0</td>
</tr>
<tr>
<td>6 <code>NUMERICAL_FAILURE</code></td>
<td>A consumed input is outside the GPU magnitude range or the numeric solve fails</td>
<td>Equation count</td>
</tr>
</tbody>
</table>
<p>All failures publish NaN coefficients and zero validity. The optional <code>weights.status</code> accepts
<code>complete</code>, <code>count</code>, <code>requiredCount</code>, <code>overflow</code>, <code>candidateOverflow</code> and <code>invalidCount</code>.
A supplied <code>count</code> must match the terminal CSR offset even when <code>requiredCount</code> is absent.
A zero <code>complete</code>, a <code>requiredCount</code> greater than the retained count, or a nonzero
<code>overflow</code>, <code>candidateOverflow</code> or <code>invalidCount</code> suppresses the fit. CSR offsets start at zero
and are nondecreasing. Each row has strictly increasing in-range neighbor IDs, excludes
self-edges and uses nonnegative weights. The terminal offset delimits the used edges, and trailing
capacity is ignored. A CSR with zero retained edges may be supplied with zero or greater allocated
capacity. Its zero spatial regressor leaves the fit underidentified when the instrument matrix
passes its rank check.</p>
<p>Use <code>GPUDynamicSpatialPanelRegressionOperation</code> for named GPU graph inputs and
<code>CPUDynamicSpatialPanelRegressionOperation</code> for the same named ports on CPU. Use
<code>computeDynamicSpatialPanelRegressionOnCPU(input, options, id?)</code> for packed host arrays.
The packed CPU function and both graph forms reject unsupported supplied weights status fields,
including producer stopping evidence such as <code>iterationLimitReached</code>. The CPU fit uses float64
Householder projection and a squared smallest singular-value check in the original unit-column
scale, so rank decisions near the cutoff can differ. It accepts column counts, row counts,
edge capacities, periods and input magnitudes beyond the GPU bounds, subject to representable
buffer and count sizes. It publishes coefficients as float32.</p>
<p>Time clustering, grouped cluster labels, small-sample corrections, system GMM, automatic
instrument selection, unbalanced panels and higher lag orders remain open.</p>
<p>{/* lens:GPUDynamicSpatialPanelRegression */}</p>
<h3 id="gpudynamicspatialpanelregression-parameters"><code>GPUDynamicSpatialPanelRegression</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Dimensions, view identities and
optional bindings are fixed at construction. View contents can change between submissions.</p>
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
<td><code>periodCount</code></td>
<td><code>number</code></td>
<td>1–16 periods on GPU. A fit requires at least three.</td>
</tr>
<tr>
<td><code>predictorCount</code></td>
<td><code>number</code></td>
<td>0–4 predictor columns on GPU.</td>
</tr>
<tr>
<td><code>instrumentCount</code></td>
<td><code>number</code></td>
<td>From <code>predictorCount + 2</code> to 8 columns on GPU.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td><code>GPUSpatialWeights</code></td>
<td>One packed, time-invariant entity CSR with at most 2,048 allocated slots on GPU. Its offset view length minus one defines <code>entityCount</code>.</td>
</tr>
<tr>
<td><code>response</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>One packed level per observation, indexed by period then entity. The GPU accepts at most 512 level rows.</td>
</tr>
<tr>
<td><code>predictors</code> (conditional)</td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>Packed predictor levels ordered by period, entity and column. Required exactly when <code>predictorCount</code> is positive.</td>
</tr>
<tr>
<td><code>instruments</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>Explicit equation-aligned instrument matrix ordered by period, entity and column. Allocate a row for each level observation, including the two ignored periods.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUDynamicSpatialPanelRegressionOutput</code></td>
<td>Exactly <code>predictorCount + 2</code> float32 coefficients in temporal lag, spatial lag, predictor order. Supply separate one-element uint32 views for <code>rowCount</code>, <code>status.code</code> and <code>status.validity</code>.</td>
</tr>
<tr>
<td><code>output.clusteredCovariance</code> (optional)</td>
<td><code>{matrix: GraphDataView&#x3C;'float32'>; validity: GPUStatusScalar}</code></td>
<td>Packed row-major float32 CR0 matrix of exactly <code>(predictorCount + 2) ** 2</code> entries and a separate one-element uint32 validity view.</td>
</tr>
</tbody>
</table>
<h3 id="entity-clustered-covariance">Entity-clustered covariance</h3>
<p>Supply <code>output.clusteredCovariance</code> to request CR0 with one cluster per entity. Both matrix axes
follow coefficient order <code>[temporal lag, spatial lag, ...predictors]</code>. The named CPU and GPU
graph forms take graph value names for <code>output.clusteredCovariance.matrix</code> and
<code>output.clusteredCovariance.validity</code>. With packed host arrays, set <code>clusteredCovariance: true</code>
in <code>computeDynamicSpatialPanelRegressionOnCPU</code> options to receive <code>covariance</code> and
<code>covarianceValidity</code>. The CPU matrix length must fit in a uint32. The array results are present
only when covariance is requested.</p>
<p>Write <code>D</code> for the first-differenced design, including both lag regressors, and <code>y</code> for the
differenced response on the fit's usable equations. The covariance uses the projected design
<code>D̂ = Z(ZᵀZ)⁻¹ZᵀD</code> and structural residuals <code>u = y − Dβ̂</code>. For each entity <code>g</code>, sum
<code>D̂ᵢ uᵢ</code> across its usable periods to get <code>s_g</code>. With <code>B = (D̂ᵀD̂)⁻¹</code>, CR0 is
<code>B (Σ_g s_g s_gᵀ) B</code> without a degrees-of-freedom adjustment. The caller establishes
instrument exogeneity and whether independence across entities is a reasonable inference
assumption.</p>
<p>A usable covariance has validity one and can be singular. A failed fit or unusable covariance
publishes an all-NaN matrix with covariance validity zero. Covariance calculation failures
leave the fit outputs intact. The CPU computes in float64 and requires finite covariance
entries after rounding to float32.</p>
<p>GPU covariance adds two float32 scratch values per coefficient per equation for the original
and projected regressors. The full equation scratch is at most 49 KiB under the GPU dimensions
above and must fit the device's storage binding limit. The fit dispatch uses up to eight
storage bindings and retains the existing command budget.</p>
<p>The GPU uses float32 QR and score accumulation. For each coefficient, it propagates
<code>abs(y) + Σ abs(D_j β̂_j)</code> through the absolute projected regressors and sandwich bread, sums
the resulting error scale across entities, and multiplies by <code>2^-19</code>. Covariance is withheld
if this positive roundoff scale reaches the largest absolute entity influence in the same
normalized units. Each absolute entity influence in original coefficient units must also
be at most <code>2^63 / sqrt(entityCount)</code>. The shader checks this cap before rescaling and
forming outer products to leave headroom for the full covariance sum. These guards can
withhold a representable float32 matrix.</p>
<p>With covariance requested, the GPU continues checking an equation after a finite range
failure and gives a detected <code>INVALID_INPUT</code> precedence. With covariance omitted, each GPU
equation reports its first failing check. In either mode an equation reporting
<code>INVALID_INPUT</code> causes zero rows and that fit code. In the absence of an invalid-input
report, a finite range failure publishes <code>NUMERICAL_FAILURE</code> with the eligible equation
count. The CPU fit reports nonfinite consumed input as <code>INVALID_INPUT</code> in either mode.</p>
<h2 id="gpuspatialpanelerrorrandomeffectsmaximumlikelihood"><code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihood</code></h2>
<p>Fits a balanced spatial-error panel with independent unit random intercepts. Supply packed
period-major responses and predictors, a time-invariant entity CSR, and a three-word parameter
view filled by <code>getGPUSpatialPanelErrorRandomEffectsParameterValues</code>. Predictor values for a
row are contiguous. The fit supports 2–16 entities, 2–16 periods, 1–7 predictors, and 1–8
search rounds. Each round evaluates a 17 × 17 likelihood grid.</p>
<p>The caller owns the coefficient, summary, and status views. Coefficients start with the
intercept. <code>GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY</code> names the six summary slots, which hold
lambda, the variance ratio, innovation variance, random-intercept variance, log likelihood,
and boundary flags. The spatial interval is symmetric about zero and uses the requested
scaled-lambda bound divided by the largest weight row sum. Either parameter bound can be set
to zero to fix that parameter. <code>converged</code> reports grid resolution, and
<code>iterationLimitReached</code> identifies a usable fit that exhausted its budget.</p>
<p>Optional outputs include marginal residuals and a coefficient covariance matrix clustered by
entity or time. For a column <code>v</code>, whitening applies <code>A = I - lambda W</code> to its time deviations
and <code>chol(I + T * ratio * A A')^-1 A</code> to its entity means. Cluster scores use the products of
whitened design and residual rows. The lower Cholesky factor uses input entity order, which can
affect the clustered covariance. CR0 conditions on the fitted covariance parameters.</p>
<p>The fit centers predictors and response before profiling, and restores the intercept and
its covariance to caller units. Centered magnitudes above <code>1e17</code> return <code>NUMERICAL_FAILURE</code>.
Detected loss in the supplied CSR returns <code>INCOMPLETE_WEIGHTS</code>. Failed fits publish NaN float
outputs and clear covariance validity.</p>
<p>Use <code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation</code> for named GPU graph values.
Prefer <code>CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation</code> or
<code>computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU</code> for CPU-resident panels.
Both operations accept the same named graph ports. The CPU fit uses float64 profile arithmetic.</p>
<p>The model uses <code>A = I - lambda W</code> and <code>y_t = X_t beta + mu + A^-1 epsilon_t</code>. Independent
unit intercepts have variance <code>ratio * innovationVariance</code>. The search bounds default to 0.9
for <code>maximumScaledLambda</code> and 32 for <code>maximumVarianceRatio</code>. The default grid-spacing
<code>tolerance</code> is 0.001 in scaled lambda and <code>log(1 + periodCount * ratio)</code>. Grid resolution
can be finer than parameter accuracy on a flat float32 likelihood. The cluster scores must
be independent across groups for CR0 inference, and the matrix can be singular with few
contributing groups. The fit needs more observations than coefficients. The <code>boundary</code> summary
uses bits 1 for a spatial endpoint, 2 for a zero ratio and 4 for the upper ratio bound. An
invalid frame CSR or parameter gives code 1, a numerical failure gives code 2 and incomplete
weights give code 3.</p>
<p>{/* lens:GPUSpatialPanelErrorRandomEffectsMaximumLikelihood */}</p>
<p>{/* parameters: GPUSpatialPanelErrorRandomEffectsMaximumLikelihood generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspatialpanelerrorrandomeffectsmaximumlikelihood-parameters"><code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihood</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihood</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialPanelErrorRandomEffectsParameterValues(options?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialPanelErrorRandomEffectsParameterValues</code>:</p>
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
<td><code>maximumScaledLambda</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum |lambda| times the largest weight row sum. Zero fixes lambda to zero. Default 0.9.</td>
</tr>
<tr>
<td><code>maximumVarianceRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Upper bound on random-effect variance / innovation variance. Zero fixes it to zero. Default 32.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum grid spacing on both the scaled-lambda and log(1 + T * ratio) axes. Default 0.001.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};