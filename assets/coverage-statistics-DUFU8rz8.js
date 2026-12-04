var e={slug:`api/gpu-spatial-analysis/coverage-statistics`,title:`Bounded statistical estimation and validation`,html:`<h1 id="bounded-statistical-estimation-and-validation">Bounded statistical estimation and validation</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>These contributors extend the existing spatial statistics and regression graph with explicit
numerical, missingness and convergence contracts. All computation is recorded in the caller's
GPU graph. They neither submit work nor read buffers back, and have no CPU fallback. Inputs and
outputs are caller-owned packed views; the graph owns transient workspace. Each generated kernel
stays within the default eight-storage-buffer limit.</p>
<p>The supported modes below are <strong>bounded subsets</strong> of the ST01–ST11 backlog. They do not establish
complete PySAL, mgwr, blockCV or spint parity. Exact capacity counts, converged numerical estimates,
Monte Carlo inference, exact leave-one-out model selection and bounded continuous profile optimization are different guarantees.</p>
<table>
<thead>
<tr>
<th>Backlog</th>
<th>API</th>
<th>Delivered contract</th>
<th>Remaining scope</th>
</tr>
</thead>
<tbody>
<tr>
<td>ST01</td>
<td><code>GPUInstrumentalVariablesCovariance</code>; <code>GPUSpatialTwoStageLeastSquares.robust</code></td>
<td>HC0/HC1/HC2/HC3, one-way clustered CR1 and spatial-HAC IV covariance; robust SE/z/p table and returned-covariance PSD certification</td>
<td>Entire HAC-kernel PSD certification and multi-way clustering</td>
</tr>
<tr>
<td>ST02</td>
<td><code>GPURestrictedRegimeRegression</code></td>
<td>Common/varying intercept and slopes; pooled covariance and Chow F; optional HC0/HC1 or spatial-HAC covariance and coefficient/joint Wald chi-square tails</td>
<td>—</td>
</tr>
<tr>
<td>ST03</td>
<td><code>GPUSpatialPanelErrorMaximumLikelihood</code></td>
<td>Balanced unit, time and two-way fixed-effects spatial-error Gaussian ML; CPU and GPU operation forms; pooled LM error and robust LM lag/error tests; optional entity- or time-clustered slope CR0</td>
<td>Larger GPU period-effect designs, Hausman tests, multiway clustering and other serial-dependence inference</td>
</tr>
<tr>
<td>ST04</td>
<td><code>GPUSeeminglyUnrelatedRegression</code></td>
<td>One-step or iterated feasible SUR and fixed-GM spatial-error SUR, joint error covariance and full system coefficient covariance</td>
<td>small-sample inference</td>
</tr>
<tr>
<td>ST05</td>
<td><code>GPUProbitRegression</code></td>
<td>Binary probit, expected-information errors, average marginal effects and three spatial residual tests; optional weighted one-step latent spatial-lag linearization with HC0 errors</td>
<td>Constrained spatial maximum likelihood and strong-dependence bias correction</td>
</tr>
<tr>
<td>ST06</td>
<td><code>GPULocalCollinearity</code>; <code>GPUGeneralizedGeographicallyWeightedRegression</code>; <code>GPUMultiscaleGeographicallyWeightedRegression</code></td>
<td>Weighted collinearity diagnostics, exact GLM LOO bandwidth search, MGWR finite-grid/golden-section LOO or AICc selection, last-sweep AICc-weight bandwidth intervals, bandwidth-conditioned coefficient inference and <a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#coefficient-intervals-from-bandwidth-reselection">coefficient intervals from 2–32 caller-supplied response refits</a></td>
<td>MGWR adaptive-neighbor selection, automatic resampling and production-scale coverage and performance studies</td>
</tr>
<tr>
<td>ST07</td>
<td><code>GPUMultivariateLocalGearyPermutationTest</code></td>
<td>Joint-vector conditional randomization, replay, equal-tail or esda minimum-tail p-values and optional Bonferroni adjustment</td>
<td>Exact upstream classification-label parity and additional correction families</td>
</tr>
<tr>
<td>ST08</td>
<td><code>GPURankMarkov</code>, <code>GPUSparseRankMarkov</code></td>
<td>Full-rank and geographic-rank transitions, average ties in full-rank mode, interior interpolation, absolute-rank mobility, tiled dense diagnostics and observed counts in CSR</td>
<td>Sparse stationary solver and CSR diagnostics</td>
</tr>
<tr>
<td>ST09</td>
<td><code>GPUFuzzyContiguity</code>, <code>GPUIslandAttachment</code></td>
<td>Planar filled-polygon separation and nearest original-island attachment with added-edge provenance. Island attachment accepts planar or longitude/latitude representatives.</td>
<td>Geographic polygon contiguity, spherical topology repair and GEOS robust-predicate parity</td>
</tr>
<tr>
<td>ST10</td>
<td><code>GPUSpatialCrossValidation</code>, <code>GPUSpatialCrossValidatedOLS</code>, <code>GPUNestedInterpolationValidation</code></td>
<td>Block/group/environmental folds, buffers, bounded NNDM/kNNDM, training-only OLS and nested covariance/RBF selection with held-out metrics</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced">Explicit design, optimizer and capacity contracts</a></td>
</tr>
<tr>
<td>ST11</td>
<td><code>GPUSpatialInteraction</code>; <a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuspatialinteractionglm"><code>GPUSpatialInteractionGLM</code></a></td>
<td>Four constraint modes with grid or continuous bounded profile calibration, IPF, deviance and marginal residuals. The GLM fits multiple covariates with Poisson or fixed-dispersion NB2 and reports Fisher standard errors.</td>
<td>Mixed-graph GLM operation and CPU twin.</td>
</tr>
</tbody>
</table>
<h2 id="iv-covariance-and-robust-spatial-2sls">IV covariance and robust spatial 2SLS</h2>
<p><code>GPUInstrumentalVariablesCovariance</code> takes structural design <code>Z</code>, instrument design <code>H</code> and
structural residuals from the same fitted IV model. Both designs omit the implicit intercept.
The coefficient count is 1–15; the instrument count is between the coefficient count and 16;
there are at most 2^24 observations (float32 counts), and fewer when the design, instrument or
score rows exceed the device's storage binding size. All estimation rows must be finite. There is
no silent complete-case change after a model has already been fitted.
For <code>n</code> estimation rows, <code>design</code> is <code>n * coefficientCount</code>, <code>instruments</code> is
<code>n * instrumentCount</code>, and <code>residuals</code>/optional <code>clusters</code> have <code>n</code> entries. Inputs are packed
row-major float32 designs and residuals (uint32 cluster keys). <code>output.covariance</code> has
<code>(coefficientCount + 1)^2</code> float32 values, and <code>output.status.code</code> is one uint32 word.</p>
<p>Every row sum (column means, the centered moments <code>H'H</code>, <code>H'Z</code>, <code>diag(Z'Z)</code> and the meat matrix)
is a row-tile reduction merged in a fixed pairwise order, so results are reproducible; one
invocation solves the small projection system. The HAC kernel is applied over its CSR neighbors,
one invocation per row (<code>O(nnz · p)</code>), never over all pairs.</p>
<p>The covariance uses the projected-design influence matrix, not an OLS sandwich applied to
endogenous regressors. Columns are centered and norm-scaled before both Cholesky solves. The
intercept influence is recovered with its cross terms, so the output includes the full
<code>(coefficientCount + 1)²</code> covariance in intercept-first row-major order.</p>
<ul>
<li><code>HC0</code> uses squared residual scores without a finite-sample multiplier.</li>
<li><code>HC1</code> multiplies HC0 by <code>n / (n - p)</code>, where <code>p</code> includes the intercept.</li>
<li><code>HC2</code> and <code>HC3</code> divide residuals by <code>sqrt(1-h)</code> and <code>1-h</code>, respectively, using projected-design
leverage including the intercept. A denominator at most 1e-6 or leverage below -1e-6 is invalid.</li>
<li><code>CLUSTER</code> requires dense <code>uint32</code> <code>clusters</code> and <code>clusterCount</code> capacity; only occupied groups
count in the CR1 multiplier <code>G/(G-1) * (n-1)/(n-p)</code>. At least two groups must be occupied.</li>
<li><code>HAC</code> takes a separate spatial kernel, without a finite-sample multiplier. It must be symmetric,
nonnegative, positive semidefinite and have unit diagonal. Bounds, finite weights, symmetry
and diagonal are checked on GPU. Positive semidefiniteness is a caller precondition.</li>
</ul>
<p>The returned covariance is certified PSD to relative tolerance 1e-5 with a shifted Cholesky
test; zero and rank-deficient covariance are accepted. This does not certify the entire HAC kernel.
Covariance status is <code>0</code> success, <code>1</code> singular projection, <code>2</code> insufficient observations,
<code>3</code> nonfinite inputs/results, <code>4</code> invalid HAC kernel, <code>5</code> invalid leverage, <code>6</code> invalid clusters
and <code>7</code> a failed PSD certificate. Failed covariance entries are NaN.</p>
<p>For spatial 2SLS, set <code>robust: {method, kernel?, clusters?, clusterCount?, output: {covariance, status: {code}}}</code>.
The coefficient table's SE, z and p-value columns use the robust covariance. The estimator
publishes point estimates and classical Anselin–Kelejian diagnostics with their own status.
For HAC, the direct GPU contributor and both named operation forms accept the optional positive
certificate <code>robust.kernel.status.complete</code>. A zero certificate, a nonzero <code>overflow</code> or
<code>candidateOverflow</code>, or recorded count loss gives covariance code 4 and NaN robust covariance and
table SE/z/p columns. Point coefficients, structural residuals and classical summary diagnostics
remain usable. A nonzero certificate still requires the other supplied loss checks to pass. The
graph reads the kernel views on each submission, so restoring complete contents restores robust
inference on the same graph.</p>
<h2 id="regimes-panels-and-sur">Regimes, panels and SUR</h2>
<p>SUR, including spatial SUR, supports 16,777,216 aligned observation rows per equation with tiled
reductions, subject to bindings. Panel-error ML accepts at most 16,777,216 (<code>2^24</code>) total panel
rows and <code>periodCount</code> in <code>[2, 16,777,216]</code>, with <code>entityCount * periodCount &#x3C;= 16,777,216</code>.
These are different from <code>GPUSpatialPanelRegression</code> (pooled/unit 2SLS): 2–1,024 periods and
at most 16,777,215 (<code>2^24 - 1</code>) total rows. Repeated edge allocations and device storage bindings
can impose smaller bounds on either panel model. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/panel-fixed-effects">panel fixed effects</a>
and the separate <a href="#gpuspatialpanellagmaximumlikelihood">panel-lag ML routes</a>.</p>
<p><code>GPURestrictedRegimeRegression.common</code> includes the intercept followed by each predictor.
A true entry estimates one shared coefficient; a false entry estimates one coefficient per regime.
Output order is source-column-major, with regime order inside each varying column.
With <code>n</code> response rows and <code>p = predictorCount</code>, supply <code>n * p</code> row-major predictors and <code>n</code>
uint32 regime IDs, with 1–7 predictors and 2–8 regimes. <code>common</code> has <code>p + 1</code> booleans.
If <code>k</code> counts shared columns once and varying columns <code>regimeCount</code> times, outputs contain
<code>k</code> float32 coefficients, <code>k*k</code> covariance values, <code>n</code> fitted values, three Chow values and
one uint32 status word. Optional stability has <code>(p + 2) * 3</code> float32 values.
The unrestricted model is limited to 16 coefficients; its complete cases are exactly those of the
restricted model. Covariance uses the restricted model's pooled <code>SSE / (completeRowCount - k)</code> estimate,
where <code>k</code> is the restricted coefficient count defined above and <code>completeRowCount</code> counts the
shared complete estimation rows.
The Chow output contains <code>[F, numeratorDegrees, denominatorDegrees]</code>. Optional <code>stability</code> contains <code>[Wald chi-square, degrees, upper-tail p]</code> for each source coefficient and then jointly. It tests equality of the varying regime coefficients, matching <code>spreg.Chow</code>; common columns are <code>[NaN, 0, NaN]</code>. This is a different hypothesis from the nested-model F test.
Empty or singular regimes are explicit, and a singular unrestricted fit does not erase a valid
restricted coefficient estimate. The joint test assumes independent homoskedastic normal errors.
Optional <code>robust: {type: 'white', smallSample?: boolean}</code> adds HC0 covariance
<code>B X' diag(e²) X B</code>, where <code>B = (X'X)^-1</code>, using the restricted model's residuals.
<code>smallSample: true</code> selects HC1, multiplying by <code>n / (n - k)</code> for the complete-case count <code>n</code>
and restricted parameter count <code>k</code>. Alternatively, <code>robust: {type: 'hac', kernelWeights}</code>
uses Kelejian–Prucha covariance <code>B X' diag(e) K diag(e) X B</code>, as in <code>spreg</code> spatial HAC.
Supply <code>output.robust</code> together with <code>robust</code>: <code>covariance</code> has the raw-design layout of the
classical covariance; <code>chow</code> is <code>[joint Wald chi-square, degrees, upper-tail p]</code> for equality
of all varying coefficients; <code>stability</code> has the same per-column and joint rows as classical
stability. The existing <code>output.chow</code> remains the nested-model F test. Neither robust test
uses an F distribution. Omitting <code>robust</code> preserves the existing results and command graph.
Robust inference requires an identified restricted model and positive restricted residual degrees
of freedom (<code>n > k</code>); it does not require the unrestricted comparison to fit. Classical status
can therefore be <code>3</code> (unrestricted singular/nonfinite result) or <code>1</code> (no unrestricted residual degrees) while
robust status is zero. Classical restricted codes 2/3 also cover nonfinite restricted/unrestricted
computed residual sums, including after successful solves; neither code proves singularity alone.
Classical outputs keep their existing status-dependent availability.</p>
<p>For <code>robust: {type: 'white'}</code>, the <code>GPURestrictedRegimeRegression</code> constructor and
<code>computeRestrictedRegimeRegressionOnCPU</code> each read <code>robust.smallSample</code> once, including inherited
and non-enumerable properties. <code>false</code> or <code>undefined</code> selects HC0. The GPU constructor binds the
four caller-owned views from its first read of <code>output.robust</code>.</p>
<p>HAC kernels must be square on the original response row space, with sorted unique CSR neighbors,
finite nonnegative weights, exact symmetry and unit diagonal, including masked rows. Build a
fixed-bandwidth kernel with self weights using the spatial-weights contributors, or upload one.
Row-normalized kernels and metadata declaring asymmetry or no self weights are refused at
construction; use an unstandardized symmetric kernel with self weights. GPU validation checks
CSR values, symmetry and the diagonal. Masked/incomplete observations have zero scores in both
kernel dimensions; weights are never renormalized, and an island retains its diagonal term.
Supplied nonzero <code>overflow</code>, <code>candidateOverflow</code>, <code>iterationLimitReached</code>, <code>invalidInput</code>, <code>invalidCount</code>,
<code>uncertainCount</code> or <code>approximation</code>, or a supplied <code>converged = 0</code> or <code>complete = 0</code>, suppresses
robust inference. <code>requiredCount</code> above the terminal CSR offset, supplied <code>count</code> or allocated
neighbor capacity also suppresses inference, even without an overflow port; equality is accepted
only when all those bounds hold. A supplied <code>count</code> below the retained terminal offset is
inconsistent and invalid. Spare allocation cannot hide missing kernel edges. Every supplied kernel
status port must contain exactly one uint32 value in the CPU and GPU forms. Explicit <code>undefined</code>
optional status entries are omitted by the operation forms.</p>
<p>Restricted-regime HAC checks declared names under <code>robust.kernelWeights.status</code> before and after
reading the supported fields once. That check applies to contributor views, named graph resource
ports and CPU status arrays. A descriptor-visible addition, removal or clearing that would lose a
status binding rejects with the field path. Unknown declared names reject, and the retired
<code>iterationLimit</code> name is probed once so a Proxy that supplies it without declaring it also rejects.</p>
<p><code>output.robust.status</code> uses the exported <code>RESTRICTED_REGIME_ROBUST_*</code> constants:
<code>OK = 0</code>; <code>FIT_UNAVAILABLE = 1</code> for a failed restricted fit or no restricted residual degrees;
<code>INVALID_KERNEL = 2</code> for an
incomplete or invalid kernel; <code>INVALID_COVARIANCE = 3</code> for a nonfinite covariance or a tested
contrast covariance that is not positive definite, including a singular contrast covariance.
A usable robust test requires finite covariance and a numerically positive-definite covariance
of <strong>every tested contrast</strong>, with information above the uncertainty from both residual formation
and score accumulation. Positive marginal variances alone do not establish joint rank. Both forms
check the full contrast factorization, including its remaining Schur pivots, against propagated
uncertainty. An all-ones HAC kernel has zero meat by the OLS normal equations; a two-block
kernel can have rank-one meat and positive marginal variances while still invalidating a
two-degree joint test. Exact-fit residual rounding is likewise insufficient information for
HC0 or identity HAC. These paths report robust status 3 rather than a significant Wald result;
small representable nonzero residuals remain eligible when their information is resolved.
Nonzero status suppresses every robust float result (test rows become <code>[NaN, 0, NaN]</code>), while
classical outputs retain their meaning. Common-column and no-varying-column joint tests are
<code>[NaN, 0, NaN]</code> even with status zero. Residuals and contrasts use the shifted basis; covariance
is transformed to raw coefficients. Shifting a common-slope predictor leaves the tests unchanged.
Shifting a varying-slope predictor under a common intercept changes the model; under varying
intercepts it preserves slope tests and the joint test, but changes the intercept-only hypothesis.
The CPU twin and graph operation accept the same estimator; CPU calls supply kernel arrays,
operations supply graph names, and contributors supply <code>GPUSpatialWeights</code> views.
Joint intercept/slope contrast rows are rebased before covariance factorization in both forms.
Output views must have disjoint logical ranges. Disjoint aligned prefixes may be shared across
separate dispatches, such as fitted values and robust Chow, but prediction cannot bind the same
physical buffer read-only for coefficients and writable for fitted values.</p>
<p>Rows (at most 2^24, and within the device's binding size for the predictors) are reduced in
parallel: per-regime means and centered moments come from a stable regime sort and one workgroup
per regime, one invocation solves both nested systems, and the residual sums of squares are
row-tile sums merged in a fixed pairwise order.
Robust scores and their residual-error bounds additionally require a single binding of
<code>response.length * (2*k + 3)</code> float32 words (<code>response.length * (2*k + 3) * 4</code> bytes),
including masked original rows; the device's
storage binding limit can therefore reduce the row limit when robust inference is requested.</p>
<p>For 37 original rows and three restricted coefficients this score binding needs 1,332 bytes;
a 1,331-byte storage-binding limit rejects it. The complete-case count <code>n</code> determines degrees
of freedom and HC1 correction, rather than allocation.
The sandwich reduction uses the same fixed row tiles, visiting HAC neighbors in CSR order.
The legacy <code>fitted</code> port evaluates raw float32 coefficients; large predictor/intercept terms can
lose precision through cancellation. The shifted residual and inference paths avoid that loss.</p>
<p>Both systems are solved in a shifted basis, never from raw cross-products, so a predictor with a
large mean (a year, an elevation, a projected northing) costs no precision. With a varying
intercept the predictors and the response are centered on their regime means; with a common
intercept the response and the common-slope predictors are centered on their pooled means. A
varying slope under a common intercept is not invariant to a shift, so when such a predictor has a
mean larger than its spread the fit changes basis instead: <code>x - mean</code> takes the place of the
constant and the raw columns <code>x 1[g]</code> stay (<code>1 = (sum_g x 1[g] - (x - mean)) / mean</code>), which spans
the same model with a conditioning that does not depend on the size of the mean. The published
coefficients and covariance are those of the raw design. Regime means are float32, so the sums of
the deviations from them are carried through the moments and every difference of a value and its
shift is fixed before it meets a small term (the shader compiler of the test GPU otherwise
regroups <code>(y - mean) - fit</code> as <code>y - (mean + fit)</code>): a response whose mean is far above its
residuals keeps its Chow statistic. The Chow numerator is the direct sum of
squared differences of the two fits (equal to <code>SSE_restricted - SSE_unrestricted</code>), and each Wald
contrast is formed from differences of shifts before it meets the coefficients. A system is
singular (status 2 restricted, 3 unrestricted) when a Cholesky pivot of the unit-diagonal normal
matrix is below <code>1e-3</code>, the limit of <code>GPUOrdinaryLeastSquares</code>; <code>GPUSpatialRegimeRegression</code>,
<code>GPUSeeminglyUnrelatedRegression</code>, <code>GPUProbitRegression</code> and
<code>GPUSpatialPanelLagMaximumLikelihood</code> apply the same limit.</p>
<p><code>GPUSpatialPanelErrorMaximumLikelihood</code> takes the existing spatial-error ML arguments plus
<code>periodCount</code> and <code>effects: 'unit' | 'time' | 'twoWay' | 'random'</code> (default <code>'unit'</code>). Data are balanced
and period-major; the supplied weights describe only the entity axis. Unit effects remove each
entity's mean over periods. Time effects remove each period's mean over entities. Two-way effects
use <code>value - entityMean - periodMean + grandMean</code>. <code>I_T ⊗ W</code> supplies the repeated spatial determinant.
The objective and variance divisor use <code>NT = N*T</code>. The published full Gaussian likelihood is
<code>logL = -NT/2 * (log(2*pi*sigma2) + 1) + T * log|I - lambda W|</code>.
The recorded spreg panel-error <code>logll</code> instead equals <code>logL - NT/2 * log(NT)</code> (an offset
of approximately −92.90882426 at <code>NT=48</code>); do not silently compare these two normalizations.
This panel-error convention is distinct from <a href="#gpuspatialpanellagmaximumlikelihood">panel-lag ML</a>,
which retains that additional normalization.</p>
<p><code>getGPUSpatialPanelErrorMaximumLikelihoodModelResult(readback, {entityCount, effects, predictorCount?, periodCount?})</code>
requires the fitted <code>effects</code> mode and returns it with <code>absorbedEffectCount</code>. The count is <code>N</code> for
<code>'unit'</code>, <code>T</code> for <code>'time'</code> and <code>N + T - 1</code> for <code>'twoWay'</code>. The reader uses
<code>parameterCount = absorbedEffectCount + predictorCount + 1</code> (including lambda), residual degrees
of freedom <code>NT - parameterCount</code> and filtered RSS <code>NT * sigma2</code>. It preserves the absorbed <code>NaN</code>
intercept and the published likelihood, and returns <code>null</code> for AIC, Schwarz and AICc. A published
row count must describe a balanced panel with at least two periods and agree with any supplied
<code>periodCount</code>. When a failed fit withholds the row count, the reader preserves the status and <code>NaN</code>
row count. It uses the optional <code>periodCount</code> for time and two-way effects in that case. Without it,
both <code>absorbedEffectCount</code> and <code>parameterCount</code> are <code>NaN</code> for those modes.</p>
<p>The estimator inherits the bounded trace-series search, boundary and approximation diagnostics.
The absorbed intercept table row and
information criteria are NaN. A predictor in the absorbed effect space is singular (fit status 1).
For time/two-way effects the filtered regression also profiles period contrasts: cross-entity
centering and a general spatial matrix do not commute. Omitting these contrasts gives the wrong
likelihood on asymmetric weights or panels with islands. The bounded 16-column solve requires
<code>predictorCount + periodCount - 1 &#x3C;= 15</code> in these modes; unit effects retain the total-row period
limit. Slopes and lambda keep their original table positions; period intercepts are absorbed and
not returned. Residuals are structural residuals after profiling the selected effects. Conditioning
slots describe the complete filtered design, including the period contrasts in time/two-way mode.
Pseudo R squared uses the within-transformed response and its fitted values. Any nonfinite
observation (including an entire period with no complete rows) gives fit status 3; missing panels
are unsupported. Fit status 2 means too few rows. A boundary fit retains status 0 but sets
<code>summary[16] = 1</code>, <code>summary[15] = 0</code> and optional <code>status.converged = 0</code>; its lambda standard error
does not describe an interior maximum. These conventions apply to every fixed-effects mode.</p>
<p>For larger period-effect designs, use <code>computeSpatialPanelErrorMaximumLikelihoodOnCPU</code> or
<code>CPUSpatialPanelErrorMaximumLikelihoodOperation</code> with the same <code>effects</code>, <code>periodCount</code> and
<code>predictorCount</code>. Both CPU forms are checked against dense Gaussian ML on a 4-entity, 16-period
asymmetric graph with an island, including every table, summary, residual and diagnostic output.
The CPU solve explicitly stores the period contrasts; its memory and factorization work grow
with the period count. Removing the GPU guard alone is insufficient: the shared filtered
likelihood solve still accepts at most 16 columns, including the implicit intercept.</p>
<p><code>effects: 'random'</code> is deliberately refused. For <strong>independent</strong> unit effects with
<code>A = I - lambda W</code> and <code>phi = sigma_e / sqrt(T sigma_u² + sigma_e²)</code>, within contrasts have
covariance <code>sigma_e² A⁻¹ A⁻ᵀ</code>, while the normalized between contrast has covariance
<code>sigma_e² [A⁻¹ A⁻ᵀ + (phi⁻² - 1) I]</code>. Its likelihood needs the extra determinant
<code>log|I + (phi⁻² - 1) A Aᵀ|</code> and its corresponding GLS inverse, beyond <code>T log|A|</code>.
The existing bounded powers of W cannot supply that determinant for general asymmetric W.
Scalar quasi-demeaning as in the panel-lag random model would instead spatially filter the unit
effects, fitting a different covariance. Use a dense independent-unit random spatial-error ML
estimator for this mode; no approximation or random-effects result is published here.
For example, the two 3×3 nilpotent graphs with links <code>1→2</code> and <code>1→2→3</code> have infinity norm 1
and every power trace zero. At <code>lambda = 0.4</code>, <code>phi = 0.5</code>, their extra log-determinants are
respectively <code>4.188441885601216</code> and <code>4.2205424637463995</code>. Thus even identical normalized
power traces and infinity norm cannot determine the independent-unit likelihood. All four
forms refuse <code>effects: 'random'</code> with the reason and the dense-estimator alternative; the GPU
operation validates this when lowering constructs its contributor.</p>
<p><code>GPUSpatialPanelErrorMaximumLikelihoodOperation</code> and <code>CPUSpatialPanelErrorMaximumLikelihoodOperation</code>
share named ports, including optional diagnostics, residuals, convergence, trace errors and weights
loss flags. They add <code>entityCount</code>. With <code>logDeterminant: 'exact'</code>, both forms accept either
the <code>N</code> eigenvalues of the entity weights <code>W</code>, or the <code>N*T</code> eigenvalues of the expanded
block-diagonal panel graph (each entity eigenvalue repeated <code>T</code> times). GPU execution limits
the <strong>supplied spectrum</strong> to 1,024 values: the entity representation permits <code>N &#x3C;= 1,024</code>
even when <code>N*T > 1,024</code>; the expanded representation requires <code>N*T &#x3C;= 1,024</code>.
Both remain subject to the total-panel-row, design, command and device-binding limits above.
The CPU exact route accepts both lengths without imposing the GPU spectrum cap.
For the entity representation the nested error-ML estimator multiplies the log determinant,
<code>sum eigenvalue / (1 - lambda * eigenvalue)</code> and
<code>sum (eigenvalue / (1 - lambda * eigenvalue))^2</code> by <code>T</code>. Thus both the determinant and its
first two parameter derivatives describe the expanded graph. Equivalent entity and expanded
spectra produce equivalent tables, likelihood summaries, structural residuals and diagnostics,
up to floating-point reduction order. The panel-error Gaussian likelihood normalization above
is unchanged; <a href="#gpuspatialpanellagmaximumlikelihood">panel-lag ML</a> keeps its separate normalization.
<code>computeSpatialPanelErrorMaximumLikelihoodOnCPU</code> accepts typed arrays and returns every port.
Completeness is evaluated on the original entity CSR, before period expansion: a nonzero loss
flag or a <code>requiredCount</code> above its retained terminal offset, supplied <code>count</code>, or capacity
suppresses the fit with code 3 and pooled diagnostics with code 1. Expanding four retained
entity edges over two periods does not make a five-edge requirement complete. Named GPU/CPU
forms accept <code>weights.status.count</code> and <code>weights.status.requiredCount</code>; clearing loss recomputes
the fit and tests. Count formats and ownership are checked before panel resources are declared,
so correcting a foreign count view permits the same-ID retry on the original graph.
The direct GPU panel contributors also capture a supplied entity <code>weights.status.complete</code>:
zero suppresses the fit and pooled diagnostics with those same codes, even beside clear
overflow flags. The guard is folded before expansion and reused by the pooled tests; no
certificate is inferred when this optional port is absent. Restoring it to nonzero permits
recomputation only when the other loss/count checks are also clear.
Its float64 QR drops GPU dimensional caps; it keeps the bounded trace-series objective and
1024-interval stationary-point search. It is a small reference fit, not an exhaustive global search.
Optional <code>diagnostics.tests</code> returns statistic/p-value pairs for pooled-panel LM error, robust LM lag and robust LM error. These fit pooled OLS on the original panel and use its residual variance, spatial lags and projected spatial fitted values, matching spreg 1.8.3. That variance is <code>RSS / (n - p)</code> (spreg <code>ols.sig2</code>, <code>n = N*T</code>, <code>p = predictorCount + 1</code>), where the cross-section LM tests of <code>GPUSpatialRegressionDiagnostics</code> use <code>RSS / n</code> (spreg <code>LMtests</code>): on the same residuals and block-diagonal weights a panel LM error is <code>((n - p) / n)^2</code> times the cross-section one, so compare each with its own reference and not with the other. Diagnostic status is 0 valid, 1 failed/incomplete pooled fit, or 2 degenerate/nonfinite test information. The robust tests require positive spatial fitted-value information beyond the weight trace. They are specification tests, not clustered uncertainty for the FE estimator.</p>
<p>These diagnostic codes are exported as <code>GPU_PANEL_ERROR_DIAGNOSTIC_STATUS_OK</code>,
<code>GPU_PANEL_ERROR_DIAGNOSTIC_STATUS_INCOMPLETE</code> and <code>GPU_PANEL_ERROR_DIAGNOSTIC_STATUS_DEGENERATE</code>.
Both forms remove the constant component of the projection input and treat a projected
spatial-fit residual norm at most <code>1e-6</code> of that centered lagged-fit norm
as numerical rank zero, returning diagnostic status 2 and six NaNs. Positive projection
roundoff alone is insufficient to identify the robust tests.
The pooled regression is formed on stably centered data. Its spatial fitted vector retains
<code>mean(y)*(W1-(W1)[0])</code>, so a varying row-sum contribution remains signal. A common response
shift cannot change the rank decision when <code>W1</code> is constant. Exact pooled normal-score zeros
also reject a fit made entirely of rounding error without imposing a small-slope cutoff.
Both <code>weights.status.overflow</code> and <code>weights.status.candidateOverflow</code> suppress all pooled tests
with diagnostic status 1, alongside suppression of the ML fit with fit status 3.
An exactly affine pooled response has <code>RSS = 0</code>: all three LM statistics are undefined and
the diagnostic status is 2 with all six test values NaN. The CPU forms certify this on the
original float32 observations using exact arithmetic; positive QR rounding noise cannot turn
an exact pooled fit into valid test information. This does not impose a small-variance cutoff.
The GPU also checks the original input bits for an affine witness <code>y = a + b*x_j</code>, including
constant responses. A certified witness invalidates a rounding-created successful ML fit with
fit status 3, convergence 0, NaN table/residuals and a summary containing only the panel row count.
Successful pooled tests become diagnostic status 2 with six NaNs. Existing incomplete/singular
statuses retain precedence. This reuses the exact integer collinearity predicate: normal/zero
float32 coordinates must fit its 200-bit product-exponent span; an unsupported or uncertified
case continues through the existing numerical fit. The CPU Gram certificate covers more general
multivariate/effect-space exact fits. Seeded power-trace standard errors remain meaningful on a
zero-variance fit failure and are retained by both forms. Small positive variances are not rejected.
An additional GPU certificate compares exact within-entity differences (within-period differences
for time effects) against a common slope. It can reject an absorbed-shift exact ML fit while
leaving its valid pooled diagnostics intact. This is a sufficient single-column certificate;
the CPU checks full predictor rank with exact balanced-panel contrasts before testing exact fits.
Pooled robust tests retain projected information separately from the weight trace and use the
direct residual/projected-fit score, avoiding cancellation at small fitted slopes.
LM error divides its residual-lag score by the variance before squaring, preserving response-unit
invariance without overflowing two factors that should cancel. No diagnostic status 0 is
published unless all three statistics and probabilities are finite.
The GPU reduces the six pooled LM sums in bounded row tiles.
CPU stochastic trace errors are also retained for missing-response and singular-design failures;
incomplete weights still suppress them. Exact scalar-identity weights select the negative-boundary
flat-profile tie, one candidate, convergence 0 and undefined lambda inference. Exactly orthogonal
CPU predictions have zero slopes and undefined pseudo R² when fitted values are constant.</p>
<p>For <strong>fixed-effects clustered slope covariance</strong>, set
<code>output.clusteredCovariance = {axis, matrix, validity, clusterIds?}</code> on
<code>GPUSpatialPanelErrorMaximumLikelihood</code>. Choose <code>'entity'</code> or <code>'time'</code> independently of the
fixed-effects mode. Supply a packed float32 <code>matrix</code> of exactly <code>predictorCount ** 2</code> words
in row-major predictor order and a packed one-word uint32 <code>validity</code> view. The matrix covers
slopes alone and conditions on the fitted lambda. The coefficient table retains its ordinary
standard errors.</p>
<p>By default, each entity or each period forms its own cluster. Optional packed uint32
<code>clusterIds</code> contains one label per member of the chosen axis. Every label must be below
that axis length. Labels can repeat or leave gaps, grouping whole entities or periods into
unequal cluster sizes. The observations still form a complete balanced panel. The axis and
port presence are fixed when constructing the graph. Label values can change per submission.</p>
<p>At fitted lambda, apply <code>F = I - lambda W</code> within each period. With profiled design <code>D</code>
including nuisance columns and structural residual <code>u</code>, each cluster score sums the row
products <code>(FD)_row * (Fu)_row</code>. Multiplying each score by the slope rows of the inverse
filtered Gram gives a slope influence vector. The covariance sums the outer products of
those vectors. CR0 uses no degrees-of-freedom or finite-cluster correction.</p>
<p>Validity is <code>1</code> for a finite covariance from a usable fit, which can include a boundary fit.
A failed fit, an out-of-range label or a numerical failure writes <code>0</code> and a NaN matrix.</p>
<p>On GPU, the ordinary path multiplies each cluster score by the slope rows of the inverse
filtered Gram <code>G = (FD)ᵀ(FD)</code>. Before unscaling the inverse, the GPU checks the exponents
of both divisions. If either reaches the highest float32 exponent bin or above, the GPU
uses the equilibrated factor to solve against each cluster score. With
<code>S = diag(sqrt(G[j,j]))</code> and cluster score <code>s</code>, solve <code>(S⁻¹ G S⁻¹) z = S⁻¹ s</code>. Divide the
solved slope entries by their diagonal scales in <code>S</code> before forming the outer product.</p>
<p>The scaled route requires diagonal entries of the normalized Cholesky factor of at least
<code>1e-3</code>. For a nonzero raw row score product, both operands must be normal float32 values
and their unbiased binary exponents must sum to a value in <code>[-126, 98]</code>. The scaled score
components must have absolute value at most <code>2^60</code>. Each slope influence must have absolute
value at most <code>2^(63 - ceil(log2(clusterCount)/2))</code>, where <code>clusterCount</code> is the selected axis
length, including when labels group axis members. These conservative guards can withhold a
covariance that would fit in float32. Filtered inputs, Gram and score accumulations, and
dense-solve intermediates still need usable float32 values.</p>
<p>The GPU uses a private profile residual to retain the filtered fit correction before
applying <code>F</code>. The public residual uses the fit coefficients.</p>
<p>GPU panels support up to 16,777,216 rows and 15 predictors, subject to device bindings and
the graph command budget. Time and two-way effects also require
<code>predictorCount + periodCount - 1 &#x3C;= 15</code>. The filtered-row scratch uses
<code>predictorCount + 2</code> float32 words per row for unit effects, with <code>periodCount - 1</code> more
words per row for time and two-way effects.</p>
<p>The GPU and CPU graph operations accept the same <code>output.clusteredCovariance</code> object with
graph value names in place of views. The CPU array function takes <code>options.clusterAxis</code> and
optional <code>input.clusterIds</code> and returns <code>covariance</code> and <code>covarianceValidity</code> when requested.
The CPU uses the float64 QR inverse root and unrounded residuals, then publishes the matrix
as float32.</p>
<p><code>GPUSeeminglyUnrelatedRegression</code> requires 2–4 equations with the same predictor count but
potentially different predictor values. Data are equation-major, then row-major; observation IDs
must be aligned explicitly. Any nonfinite value in any equation excludes that observation from all
equations. The total number of coefficients, including each intercept, is at most 16.
Equation OLS residuals estimate a <strong>joint</strong> cross-equation covariance with divisor <code>n</code>, followed
by one full feasible-GLS solve. The output covariance is the conditional GLS information inverse
using that first-stage error covariance. Singular design and singular error covariance have
separate status codes. Omitting <code>iteration</code> retains this one-step result.
Residual covariance terms preserve the usual float32 product/divisor order when the product is
finite. If an individual product overflows, the GPU fixes one residual divided by <code>n</code> before
multiplication, so a representable covariance is not rejected solely for that intermediate
overflow. Truly nonfinite or singular covariance still reports status 3.
Computed residuals at their arithmetic error floor are treated as zero before covariance
factorization: the bound is <code>8 * width * epsilon * (abs(centered response) + sum(abs(fitted terms)))</code>,
where <code>width = predictorCount + 1</code>,
using float32 epsilon on GPU and float64 epsilon on CPU. It scales with the response and fit;
there is no absolute small-variance cutoff. An exactly fitted equation is singular status 3
before any GLS solve (count zero), including with an iteration budget.</p>
<p>Optional <code>iteration: {maximumIterations, tolerance?}</code> repeats joint residual covariance (divisor
complete-case <code>n</code>) and GLS on a fixed command graph, with no host readback. The budget includes
the first GLS fit and is 1–256 on the GPU; the CPU twin obeys the requested budget without that
graph-size cap. The default tolerance is <code>1e-5</code>. Optional root <code>parameters</code> is a one-element
float32 tolerance view, packed with <code>getGPUSeeminglyUnrelatedRegressionParameterValues</code> and
written via <code>GPUParameterBuffer.write</code> between encodings; it overrides <code>iteration.tolerance</code>
without recompiling. Named operations accept its graph-value name and CPU inputs accept its
Float32Array. Omitted views upload the convenience setting through the same runtime layout,
so changing that convenience value does not change WGSL. GPU tolerance must round to a finite normal
positive float32 (at least <code>2^-126</code>, approximately <code>1.17549435e-38</code>); smaller values are refused
at construction because rounding or subnormal flushing can turn the stopping threshold into
zero. CPU convenience tolerance accepts every positive finite JavaScript number (including
<code>1e40</code>) and compares in float64. Shared parameter views retain the GPU layout/validity rule.
An invalid runtime parameter reports <code>GPU_SUR_STATUS_INVALID_PARAMETERS</code> (5), count zero and
NaN numeric fit outputs. The parameter length is <code>GPU_SUR_PARAMETER_LENGTH</code> (1).
Every round's four kernels use separate GPU-written indirect arguments; finished rounds dispatch
no solve or tile work. Bounded prelude batches reset those arguments once per frame.
Convergence requires
<code>max_j(abs(new[j]-old[j])/max(1,abs(old[j]))) &#x3C; tolerance</code>, initially comparing against equation
OLS coefficients. These coefficients are compared in original predictor coordinates for ordinary SUR and in
original filtered predictor coordinates for spatial SUR, with the response anchored at its first
value in the spatial comparison. Centering used by the numerical solve does not redefine the
stopping criterion. If initial residuals are supplied (including internally in spatial mode),
round 1 only consumes that seed: convergence requires at least one subsequent GLS fit using
residuals from the fitted coefficients. A one-round seeded budget therefore reports status 4;
refreshing to singular covariance reports status 3 and retains count 1.
A nonspatial fixed point solves the Gaussian ML equations; convergence does not
certify a global optimum. Optional uint32 <code>output.iteration.status.iterationCount</code> (length 1) counts completed GLS
fits and is available in one-step mode too. Joint <code>output.status</code> is 0 successful one-step or
converged iteration, 1 insufficient complete rows, 2 singular design, 3 singular residual
covariance, 4 budget exhausted, or 5 invalid runtime parameters. Status 4 retains the last coefficients and residuals.
<code>residualCovariance</code> is the covariance <strong>used by</strong> the last completed GLS round, and <code>covariance</code>
is its conditional GLS information inverse; they are not recomputed from the last residuals.
If an iterated round encounters a singular covariance, status 3 replaces the fit with NaN numeric
outputs; the count retains the number of earlier successful rounds. Legacy one-step status 3
continues to retain the singular residual covariance for diagnosis.</p>
<p>Optional <code>spatial</code> selects the <code>spreg.SURerrorGM</code> convention: equation OLS residuals estimate Kelejian–Prucha spatial-error parameters; filtering transforms responses, designs and original OLS residuals before the joint GLS solve. The intercept and full covariance are transformed back to original units, and reported residuals are structural residuals. This selected mode requires complete aligned rows and nonnegative row-standardized zero-diagonal weights without islands; it rejects a mask or caller-supplied <code>initialResiduals</code>. The shared weights are checked once with bounded row tiles, and the resulting admissibility flag applies to every equation. Each equation has its own parameter and GM status; status 4 denotes inadmissible weights. Nonspatial <code>initialResiduals</code> allows an explicit first-stage residual covariance, with the same common complete-case mask.</p>
<p>With both <code>spatial</code> and <code>iteration</code>, GM parameters remain at their first-stage values while GLS
iterates on the filtered system. Only the first round uses the filtered original OLS residuals;
later rounds use residuals from the current filtered system coefficients. This is conditional
iterated FGLS with fixed GM parameters, rather than joint maximum likelihood for spatial lambda.
An invalid first-stage parameter suppresses every row of its filtered equation, including
islands with no neighbor terms. The joint fit then reports status 1 with NaN numeric outputs;
equation statuses retain the GM failure or invalid-weight reason.
The direct GPU contributor consumes both spatial weight <code>overflow</code> and <code>candidateOverflow</code>:
either flag makes every equation inadmissible (equation status 4, joint status 1). CPU and named
operation forms refuse any <code>spatial.weights.status</code> object because they cannot consume these
ports; use the direct GPU contributor for status-bearing weights.
Rows within the accepted <code>1e-5</code> row-sum tolerance are normalized consistently before GM moments
and every filter. Responses are shifted by their first observation before OLS, GM and filtering, then that
origin is restored to the structural intercept. This keeps the filtered intercept constant and
preserves slope/covariance invariance under a constant response shift; structural residuals use
the shifted fit on GPU to avoid cancellation against a large published intercept.
The GPU first stage retains the low words of the lagged residual moments. It projects the two
variance moments before the lambda search, where their small difference can affect a covariance
transformed through a large predictor origin.</p>
<h2 id="gpuspatialsyntheticcontrol"><code>GPUSpatialSyntheticControl</code></h2>
<p>Import <code>GPUSpatialSyntheticControl</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and
use <code>graph.add(new GPUSpatialSyntheticControl(props))</code> for caller-owned GPU views. Use
<code>GPUSpatialSyntheticControlOperation</code> or <code>CPUSpatialSyntheticControlOperation</code> with the same
named graph values in a logical GPUGraph. The pure CPU entry points are
<code>computeSpatialSyntheticControlOnCPU</code> and <code>computeSpatialDifferenceInDifferencesOnCPU</code>.
They return the estimand, assumptions and uncertainty method in <code>inference</code>. Contributor
and operation instances expose the same metadata. After named graph readback,
<code>readSpatialCausalResult(props, rows)</code> attaches that metadata to the packed results and status.</p>
<p>Supply a complete unit-major <code>float32</code> panel at <code>outcomes[unit * periodCount + period]</code> and
one <code>float32</code> parameter row. <code>preTreatmentPeriodCount</code> is the zero-based first post-treatment
period and leaves at least one period in each window. Views have exact lengths. Output views
use distinct buffers disjoint from the inputs. The view layout, counts, method, boundary,
treated row and iteration budget are fixed at construction. View contents can change on replay.
Both methods accept 2–128 periods on GPU. The CPU forms retain uint32 layout bounds and the
caller’s iteration budget.</p>
<h3 id="synthetic-control-and-in-space-placebos">Synthetic control and in-space placebos</h3>
<p>Omit <code>method</code> or set it to <code>'synthetic-control'</code>. Supply <code>treatedUnitRow</code> in
<code>[0, unitCount)</code>. GPU fitting accepts 3–24 units and <code>maximumIterations</code> from 0 to 256,
default 128. Pack the relative duality-gap tolerance with
<code>getGPUSpatialSyntheticControlParameterValues(tolerance)</code>, default <code>1e-6</code>, valid range
<code>[1e-7, 1e-2]</code> in float32. Projected gradient minimizes equally weighted pre-treatment
squared error over nonnegative donor weights that sum to one. It starts at uniform weights
and tests the current simplex gap against the requested fraction of the starting gap.</p>
<p>Each assignment excludes its own pseudo-treated unit and uses the common intervention
boundary. The actual treated unit can appear in a placebo donor pool, so its post-treatment
path can affect placebo errors under alternatives. <code>pValue</code> is the inclusive fraction of
assignments with a post/pre RMSPE ratio at least as large as the observed assignment,
including that assignment. The GPU compares exact cross-products of the stored float32
errors. <code>placeboStatistics</code> stores the bounded score <code>postRMSPE / (postRMSPE + preRMSPE)</code>.
Both errors zero give score zero. Zero pre-RMSPE with positive post-RMSPE ranks above finite
ratios. Interpret the rank under exchangeable assignment and the sharp null. A causal
counterfactual also requires stable donor relationships, adequate pre-treatment fit, no
anticipation or donor interference, and no concurrent shocks specific to the treated unit.
The placebo ranking is assignment-level uncertainty. Pointwise confidence intervals are outside this method. See
<a href="https://doi.org/10.1198/jasa.2009.ap08746">Abadie, Diamond and Hainmueller (2010)</a>.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Packed layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>weights</code></td>
<td>One <code>float32</code> per unit. The treated row is zero.</td>
</tr>
<tr>
<td><code>counterfactual</code>, <code>effects</code></td>
<td>One <code>float32</code> each per period. Effects are observed minus synthetic, including pre-treatment diagnostics.</td>
</tr>
<tr>
<td><code>fitErrors</code></td>
<td>One <code>float32x2</code> per assignment, pre/post RMSPE in that order.</td>
</tr>
<tr>
<td><code>placeboStatistics</code>, <code>validity</code></td>
<td>One <code>float32</code> score and one <code>uint32</code> validity word per assignment.</td>
</tr>
<tr>
<td><code>pValue</code></td>
<td>One <code>float32</code>, NaN while any assignment is unresolved.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One <code>uint32</code> each for <code>complete</code>, <code>converged</code>, <code>iterationCount</code>, <code>iterationLimitReached</code> and <code>unresolvedCount</code>.</td>
</tr>
</tbody>
</table>
<p>The iteration words describe the observed fit. An iteration-limited fit can retain
<code>validity = 1</code> and remains provisional. A nonfinite panel cell invalidates all assignments.
On GPU, a nonzero donor contrast divided by the largest pre-treatment outcome magnitude
must have magnitude at least 2⁻⁶³. Assignments below that bound are invalid. Every invalid
or unconverged assignment contributes to <code>unresolvedCount</code> and clears <code>complete</code>.</p>
<h3 id="spillover-difference-in-differences">Spillover difference-in-differences</h3>
<p>Set <code>method: 'difference-in-differences'</code>. GPU fitting accepts 4–256 units. Supply one
<code>uint32</code> treatment word (0 or 1) and one <code>uint32</code> cluster ID per unit, with IDs in
<code>[0, unitCount)</code>. Provide complete square CSR with ascending unique neighbors, finite
nonnegative weights, no self edges and space for 1 to <code>unitCount * (unitCount - 1)</code> neighbors.
For uploaded GPU weights, pass the <code>outputWeights</code> of <code>GPUSpatialWeightsValidation</code> to carry
invalid-row evidence. Exposure uses <code>GPUSpatialLag</code> on treatment with the weights as supplied,
with zero exposure on islands. Pack the minimum normalized within-treatment-group RMS exposure
with <code>getGPUSpatialDifferenceInDifferencesParameterValues(relativeRankTolerance)</code>, default
<code>1e-6</code>, valid range <code>[1e-7, 1e-2]</code> in float32.</p>
<p>Regress each unit's mean post-minus-pre change on an intercept, own treatment and exposure.
The intercept is the change at zero treatment and exposure. Within-group exposure variation
identifies the spillover slope separately from the direct effect. Identification assumes
parallel untreated and unexposed trends, no anticipation, and a common additive linear
spillover response represented by the supplied weights. Interpreting the direct coefficient
causally also requires a common effect across units and exposure levels. Cluster inference
requires independent clusters and adequate support. See
<a href="https://www.kylebutts.com/files/Spillover.pdf">Butts, Difference-in-Differences with Spatial Spillovers</a>.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Packed layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>exposure</code></td>
<td>One <code>float32</code> per unit.</td>
</tr>
<tr>
<td><code>coefficients</code>, <code>standardErrors</code></td>
<td>Three <code>float32</code> rows each, in baseline/direct/spillover order.</td>
</tr>
<tr>
<td><code>validity</code>, <code>clusterCount</code></td>
<td>One <code>uint32</code> each for usable coefficients and occupied clusters.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One <code>uint32</code> each for <code>complete</code>, <code>invalidCount</code> and <code>inputIncomplete</code>.</td>
</tr>
</tbody>
</table>
<p>CR1 uses the correction G/(G−1) × (N−1)/(N−3), with G occupied clusters and N units.
Reference degrees of freedom are G−1. Fewer than two clusters or unrepresentable standard
errors can leave valid coefficients with missing uncertainty and <code>complete = 0</code>. Every
panel row is required for fitting. Supplied weight loss or failed weight validation sets
<code>inputIncomplete</code> and suppresses exposure and model outputs.</p>
<p>{/* lens:GPUSpatialSyntheticControl */}</p>
<p>{/* parameters: GPUSpatialSyntheticControl generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspatialsyntheticcontrol-parameters"><code>GPUSpatialSyntheticControl</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialSyntheticControl</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialDifferenceInDifferencesParameterValues(relativeRankTolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>relativeRankTolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPUSpatialSyntheticControlParameterValues(tolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>tolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuspatialinterferencesensitivity"><code>GPUSpatialInterferenceSensitivity</code></h2>
<p>Import <code>GPUSpatialInterferenceSensitivity</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>
and use <code>graph.add(new GPUSpatialInterferenceSensitivity(props))</code>. Each element of <code>configurations</code>
supplies square CSR <code>spatialWeights</code> and its own <code>output</code> views. The configurations share a
complete unit-major outcome panel, binary treatment, cluster IDs, a common intervention boundary
and a rank tolerance. Fits are reported in caller order. Read-only inputs may be shared. Every
output needs a distinct buffer across the full run, separate from all inputs.</p>
<p>This reference GPU contributor accepts 1–16 configurations, 4–256 units and 2–128 ordinal periods.
Set <code>preTreatmentPeriodCount</code> from 1 through <code>periodCount - 1</code>. Each CSR mapping has 1 through
<code>unitCount * (unitCount - 1)</code> neighbor slots. The maximum of 16 fits schedules 128 command nodes.
The panel shape, intervention boundary, configuration order and view bindings are fixed at
construction. Update their buffer contents before later submissions. GPU forms perform no internal
readback.</p>
<p>Each mapping uses raw exposure <code>W * treatment</code>. To vary interference strength, scale the weights.
Uniform positive scaling changes the units of the spillover slope and preserves baseline and
direct effects in exact arithmetic. Setting every weight to zero removes the exposure variation
required for the joint fit. A fit can still identify effects with every control exposed if pooled
within-treatment-group exposure variation clears the rank tolerance and both treatment levels are
present. The modelling and cluster assumptions in the preceding spillover DiD section apply to
each configuration.</p>
<p>Pack <code>parameters</code> with <code>getGPUSpatialDifferenceInDifferencesParameterValues</code>. The shared
one-row <code>float32</code> relative rank tolerance defaults to <code>1e-6</code> and accepts <code>[1e-7, 1e-2]</code>.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>exposure</code></td>
<td>One <code>float32</code> per unit. Disconnected units have zero exposure.</td>
</tr>
<tr>
<td><code>coefficients</code>, <code>standardErrors</code></td>
<td>Three <code>float32</code> rows each in baseline trend, direct effect and spillover slope order.</td>
</tr>
<tr>
<td><code>supportCounts</code></td>
<td>One <code>uint32x4</code> row in order untreated at zero exposure, untreated at positive exposure, treated at zero exposure and treated at positive exposure. Four zeros indicate incomplete weight evidence or unusable treatment or exposure. These design counts can be available even when outcomes, cluster labels or rank parameters invalidate the fit.</td>
</tr>
<tr>
<td><code>validity</code>, <code>clusterCount</code></td>
<td>One <code>uint32</code> each for coefficient validity and occupied cluster count. Check <code>validity</code> separately from the design counts.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>A <code>uint32</code> scalar view for each field. <code>inputIncomplete</code> marks invalid or incomplete weight evidence. <code>invalidCount</code> counts invalid panel rows. <code>complete</code> certifies finite coefficients and CR1 standard errors. An identified fit with one cluster can retain coefficients with NaN standard errors and <code>complete = 0</code>.</td>
</tr>
</tbody>
</table>
<p><code>GPUSpatialInterferenceSensitivityOperation</code> and <code>CPUSpatialInterferenceSensitivityOperation</code>
accept graph-value names via <code>SpatialInterferenceSensitivityOperationProps</code>. For host-resident
rows, use <code>computeSpatialInterferenceSensitivityOnCPU</code>. Its configurations supply CSR arrays
and optional <code>inputIncomplete</code> flags. Both CPU entry points accept a nonempty configuration
array within the uint32 layout bounds and fit in float64. The host evaluator returns the DiD
arrays and a four-word <code>supportCounts</code> array per configuration. Support uses published float32
exposure, so GPU and CPU counts can differ near float32 underflow or overflow. Host CSR shape
errors identify the failing configuration and property.</p>
<p>{/* lens:GPUSpatialInterferenceSensitivity */}</p>
<p>{/* parameters: GPUSpatialInterferenceSensitivity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuspatialinterferencesensitivity-parameters"><code>GPUSpatialInterferenceSensitivity</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialInterferenceSensitivity</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialDifferenceInDifferencesParameterValues(relativeRankTolerance?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>relativeRankTolerance</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="probit-and-local-collinearity">Probit and local collinearity</h2>
<p><code>GPUProbitRegression</code> uses centered/scaled predictors, Fisher scoring and monotone likelihood
backtracking. It accepts 1–11 predictors and at most 2^24 rows (fewer when the predictors, or
the diagnostic residual rows, exceed the device's binding size). Each iteration is a row-tile
pass for the score and information, a one-invocation solve, one row-tile pass that evaluates all
24 halved line-search steps, and a one-invocation step choice; iterations are unrolled
(<code>estimatedCommandNodeCount</code>, about <code>6 · maximumIterations</code>) and gated on the GPU once the fit
stops. Complete cases are selected
jointly; included responses must be exactly 0 or 1. The expected-information SEs are model based.
Marginal effects average the normal density over estimation rows, then multiply by each slope;
they are not effects evaluated at the means.</p>
<p>For <code>n</code> rows and <code>p</code> predictor columns, inputs have <code>n * p</code> packed row-major float32 predictor
values, <code>n</code> responses and an optional <code>n</code>-word uint32 mask; the intercept is implicit. Outputs
have <code>p + 1</code> float32 coefficients and standard errors, <code>n</code> fitted probabilities, <code>p</code> marginal
effects, four summary values and one uint32 status word.
Its summary is <code>[completeRows, logLikelihood, deviance, iterations]</code>. Status <code>0</code> means converged,
<code>1</code> insufficient data, <code>2</code> singular information, <code>3</code> not converged and <code>4</code> nonbinary data (a complete response whose stored float32 bits are not +0, -0 or exactly 1.0,
so a subnormal value is nonbinary in both forms) or
separated data. Three invariants hold:</p>
<ul>
<li>Status 0 requires both the accepted step and the full, unshortened Fisher-scoring direction
to satisfy <code>abs(step[j]) &#x3C;= toleranceEffective * (1 + abs(candidate[j]))</code> for <strong>every</strong>
coefficient <code>j</code>, using the same candidate coefficient for the accepted and full directions
in the centered/scaled fit coordinates. A large coefficient cannot relax another coefficient's
threshold. No tested direction may have been certified as
separating or left undecided. A tiny backtracked step alone cannot certify convergence.</li>
<li>Status 4 for binary data means separated, and only with a certificate: a direction of the
coefficients that provably moves no row towards the wrong side and some row towards the right
side. Data that are not separated are never status 4.</li>
<li>Everything else that is not status 1 or 2 is status 3, with the last iterate written (and NaN
standard errors): iterations or line-search steps exhausted, a step pinned by the bound on
misclassified rows, a linear predictor that overflowed, or a small step on data that float32
could not tell from separated. An ordinary well-conditioned fit is never status 3 at the
default settings. Separated data whose certificate the search does not find are status 3 (or 2,
when the information matrix of the runaway fit loses rank first), never 0.</li>
</ul>
<p>Status 3 writes the iterate however large its linear predictors are: 2,001 rows that converge in 7
steps, stopped after 3 with a correctly classified row beyond a linear predictor of 16, are status
3 with their iterate. Every other failure writes NaN coefficients. All-zero/all-one outcomes are
status 4.</p>
<p>The GPU class, GPU operation and CPU forms accept positive finite <code>tolerance</code> up to
<code>MAXIMUM_PROBIT_TOLERANCE</code> (1e-2) and default to 1e-5. On CPU,
<code>toleranceEffective = min(tolerance, 1e-5)</code>. GPU execution rounds the resolved value to float32
and floors it at the smallest normal float32.
<code>toleranceEffective = max(Math.fround(min(tolerance, 1e-5)), 2^-126)</code>, avoiding a zero or
flushed-subnormal threshold. Requests in <code>[1e-5, 1e-2]</code> share the default certificate. Smaller
requests tighten it subject to the GPU floor. Each route uses
its effective threshold for both accepted and full steps, independently of separation tests.</p>
<p><strong>Runtime convergence tolerance.</strong> The preceding precision rules apply to the scalar <code>tolerance</code>
prop. The direct <code>GPUProbitRegression</code> contributor also accepts <code>parameters</code>, a packed
<code>GraphDataView&#x3C;'float32'></code> of length one belonging to the same graph. Its value takes precedence
over the scalar, which still undergoes validation if supplied. <code>maximumIterations</code> bounds GPU
Fisher updates to 1–256 and defaults to 64.</p>
<p>Allocate a caller-owned <code>GPUParameterBuffer</code> from <code>@luma-contributors/analysis/analysis-core</code>
with <code>format: 'float32'</code> and <code>length: GPU_PROBIT_REGRESSION_PARAMETER_LENGTH</code>. Initialize it with
<code>parameterBuffer.write(getGPUProbitRegressionParameterValues({tolerance}))</code> and pass
<code>parameterBuffer.importToGraph(graph)</code> as <code>parameters</code>. The packer and length constant are
exported by <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. To change tolerance, submit the
previous encoding, write a newly packed threshold, and submit again using the same compiled graph.
Destroy the compiled graph before destroying the parameter buffer.</p>
<p><code>GPUProbitRegressionOperation</code> and <code>CPUProbitRegressionOperation</code> take the name of a one-row
float32 graph value, for example <code>parameters: 'fit-settings'</code>. Supply the packer's word as that
value. The packer accepts finite requests in <code>(0, 1e-2]</code>, defaults to <code>1e-5</code>, and returns
<code>max(Math.fround(min(tolerance, 1e-5)), 2 ** -126)</code> as one float32 word. Both CPU and GPU
parameter routes clamp raw finite words to <code>[2 ** -126, Math.fround(1e-5)]</code> and use the floor for
nonfinite words. The resulting threshold applies to the accepted and full Fisher steps for each
coefficient. The float64 CPU scalar path uses <code>min(tolerance, 1e-5)</code> when the port is omitted.</p>
<p><code>fitted</code>, <code>marginalEffects</code> and the diagnostic residuals are computed from the centered, scaled
design of the fit and its estimate, not from the published raw coefficients: the raw intercept is
<code>a - sum mean_j b_j</code> in float32, which for a predictor near 2^24 with a spread of five float32
steps is rounded to a step of 0.5. Rebuilt from the raw coefficients such a fit had fitted
probabilities of 0.185, 0.421, 0.691 where statsmodels has 0.136, 0.345, 0.618, and a marginal
effect 2.7% low; they now agree to 1e-7. The slopes were right throughout.</p>
<p>The likelihood of a row is <code>log Phi(s eta)</code> (<code>s = +1</code> for a response of 1, <code>-1</code> for 0), with <code>Phi</code>
evaluated through <code>erfc</code> so that its lower tail keeps relative accuracy down to the smallest normal
f32; the score and the information weight are ratios of the density to the two tail probabilities,
and no <code>1 - p</code> is formed. A row whose probability is within float32 rounding of 0 or 1 therefore
still pulls the fit as the likelihood requires. (<code>fitted</code> and the spatial diagnostics use
probabilities floored at <code>1e-7</code>.)</p>
<ul>
<li>A row on the right side of the fit is not bounded: once its probability rounds to 1 it adds
nothing to the likelihood. 2,000 rows from a latent index <code>0.2 + 2x</code> plus one correctly classified
row at <code>x = 9</code> (a linear predictor of 18.9 at the maximum) return the maximum of the other rows,
slope 2.072, with status 0, as statsmodels <code>Probit</code> does. So does a fit whose maximum has a largest
linear predictor of 12.06.</li>
<li>A row on the wrong side leaves the float32 range of <code>Phi</code> near 13, so the line search accepts no
step that takes such a row beyond ±12. A fit is pinned when that bound, not the likelihood,
shortened the accepted step and the shortened step is below the effective tolerance while the full Fisher
step is not: status 3 with the pinned iterate (it was status 4 with NaN coefficients; the data
are not separated). The same 2,000 rows plus a response of 0 at <code>x = 9</code> are such a fit (the
float64 maximum is a slope of 1.447 with that row at 13.2; the iterate has a slope of 1.314 with
that row at 12); a response of 0 at <code>x = 4</code> is not (slope 1.862, that row at 7.7, returned with
status 0).</li>
<li>The same full-step check applies when likelihood backtracking, rather than the ±12 bound,
shortened the step: a small accepted move with a large full direction remains status 3.</li>
<li>Separated data have no finite maximum: some direction of the coefficients moves every row to the
right side or leaves it where it is. The fit certifies separation by exhibiting such a direction,
not by the size of a linear predictor, and a direction counts only when the sign of every row's
move is known. There is no tolerance: a move towards the wrong side disqualifies a direction
however small it is, and a row whose sign float32 cannot decide is not counted as standing still.
Three kinds of direction are tested, each reduced over the rows with maxima of flags, which are
exact whatever the row count:
<ul>
<li>A column that separates at its lowest or highest value: the rows above the lowest value of a
column (or below its highest) all have the same response. Raw values are compared, which is
exact, and the test does not depend on the fit. An indicator of a group of rows that all have
a response of 1 is certified this way at any <code>maximumIterations</code> and any <code>tolerance</code>: one or
three rows of 600, an indicator among eleven predictors, every second row, one row of
100,000, three of 200,000, five of 400,000, five and twenty of 1,000,000.</li>
<li>A single-column threshold from the Fisher direction. With its rounding taken out (a column
whose largest contribution to any row is below 1e-4 of the largest contribution of any column
is dropped; the intercept is set so that the rows at an end of the kept columns do not move
when their move is below that level), a direction with one column left is
<code>sign · (x - value)</code>. Rows are compared with <code>value</code>, and in the next pass with the two data
values next to it, so a column that separates at an interior value where both responses occur
is certified one iteration after the direction points there: quasi-complete separation, and a
three-valued predictor whose rows with both responses are at its middle value (100,002 rows;
status 3 at the defaults before, status 2 with 128 iterations and status 0 with a tolerance
of 1e-3).</li>
<li>The Fisher direction itself, for separation by a combination of columns. The move of a row
takes its sign from the float32 value only when that is beyond the evaluation error bound,
<code>(predictorCount + 5) 2^-23</code> of the sum of the magnitudes of the row's terms; a row all of
whose terms are exactly zero stands still; any other row is undecided and the direction is
not a certificate. Complete separation by two predictors is certified this way. Quasi-complete
separation by a combination of columns, whose tied rows have moves that cancel to rounding, is
not: 606 such rows ended as status 2 at the defaults and status 3 with 8 or 16 iterations.
A certificate is kept once found, and a certified fit is status 4 however it ends: iterations
exhausted, a singular information matrix (without a certificate that is status 2), a failed line
search, an overflowing linear predictor, or a step below <code>tolerance</code>. statsmodels <code>Probit</code> does
not converge on any of these scenes, and a linear program over directions (SciPy <code>linprog</code>)
finds a separating direction on each.</li>
</ul>
</li>
<li>What the certificates need. A column that separates at an end of its range: nothing. Complete
separation by one predictor: a budget of two iterations; by two predictors: seven;
quasi-complete separation at an interior value: five (measured). With a smaller
<code>maximumIterations</code> those are status 3. The <code>tolerance</code> no longer matters for an indicator (one
row of 600 at a tolerance of 1e-2 was status 0 with a coefficient of 3.94 and a standard error
of 5.39; it is status 4).</li>
<li>Data that are not separated are never status 4. 1,000 rows <code>(x = -1, y = 0)</code>, 2,000 rows
<code>(1, 1)</code> and the rows <code>(-1e-5, 1)</code> and <code>(1e-5, 0)</code> have a finite maximum at a slope of 6.02; the
first Fisher direction moves the two central rows towards the wrong side by 1.5e-5 of their own
terms, which a tolerance of 1e-3 took for separation (status 4 at every budget). They now
converge in 23 steps to the statsmodels maximum (slope within 2e-6 standard errors), and are
status 3 with their iterate when the budget is smaller. 60 samples of 25 to 69 rows with one to
four predictors that a linear program and statsmodels agree are not separated are all status 0,
as are an indicator group with both outcomes at 600, 20,000 and 100,000 rows and two rare-event
fits.</li>
<li>A candidate direction that moves no row towards the wrong side as far as float32 can tell but
leaves some row undecided is remembered, and a later step below <code>tolerance</code> is then status 3,
not 0. No scene of the specs needs this guard.</li>
</ul>
<p>Optional <code>spatialDiagnostics</code> uses the fitted probit probability and generalized/standardized residuals to report <code>[Pinkse chi-square, p, Kelejian–Prucha z, two-sided p, Pinkse–Slade chi-square, p]</code>. Weights must have a sorted zero-diagonal CSR starting at offset zero, with finite nonnegative weights, including rows excluded by the mask; the induced common complete-case graph is used without renormalization. Diagnostic status is 0 valid, 1 failed/no-case model, 2 invalid/incomplete weights, 3 zero test information. Nonzero loss, invalidity, uncertainty or approximation flags in <code>weights.status</code>, or a zero <code>complete</code> or <code>converged</code> word, suppress the tests. A <code>requiredCount</code> exceeding the accessible CSR span, written <code>count</code> or allocated edge capacity also proves loss. Status views contain exactly one uint32 value; <code>iterationCount</code> is metadata. These residual tests do not estimate a spatial-lag coefficient.</p>
<p>The diagnostic definitions are explicit. Write <code>e = y-p</code>, <code>v = p(1-p)</code>, <code>g = phi(X beta)</code>,
<code>a = g e/v</code>, <code>s = e/sqrt(v)</code>, <code>J = mean(g²/v)</code> and <code>T = tr(W'W + WW)</code>.
Pinkse is <code>(a'Wa/J)²/T</code>, Pinkse–Slade is <code>(s'Ws)²/T</code>; both use chi-square(1) upper tails.
Kelejian–Prucha is the signed normal statistic <code>e'We / sqrt(sum_ij (wij² + wij wji) vi vj)</code>
with a two-sided p-value. The diagnostic probabilities are clamped to <code>[1e-7, 1-1e-7]</code>.</p>
<h3 id="optional-latent-spatial-lag-probit">Optional latent spatial-lag probit</h3>
<p>Supply <code>spatialLag: {weights, output: {coefficients, standardErrors, status}}</code> to estimate
<code>y* = rho W y* + X beta + e</code>, <code>y = 1[y* > 0]</code>. Both coefficient vectors have
<code>predictorCount + 2</code> float32 values: intercept, predictor slopes, rho. The ordinary <code>output</code>
continues to report the independent probit. <code>GPUProbitRegressionOperation</code>,
<code>CPUProbitRegressionOperation</code> and <code>computeProbitRegressionOnCPU</code> accept the corresponding option.
Named operations accept <code>weights.status</code> fields as graph-value names. The pure CPU input accepts
the same fields as one-element uint32 arrays. A zero <code>complete</code> word, a nonzero <code>overflow</code> word,
or a <code>requiredCount</code> exceeding the accessible CSR span, supplied <code>count</code> or allocated capacity
suppresses the affected spatial stage.</p>
<p>The implemented Klier–McMillen-style probability-residual variant fits an ordinary probit
<code>beta0</code>, then forms <code>eta = X beta0</code>, <code>p = Phi(eta)</code>, <code>g = phi(eta)</code>, <code>u = y-p</code>.
The derivatives at <code>rho = 0</code> are <code>G_beta = g X</code> and <code>G_rho = g W eta</code>.
The error variance has zero derivative at zero for zero-diagonal W. The first-order equation is
<code>u + G_beta beta0 = [G_beta, G_rho] [beta, rho] + error</code>.
Multiply its target and gradient columns by <code>1/sqrt(p(1-p))</code> (using the fitted-probability clamp).
Project these weighted gradients onto <strong>unweighted</strong> instruments <code>[X, WX, W²X]</code>, including
the intercept in X and its lags W1 and W²1. Retain each lagged intercept when it carries
independent information (masks and islands can make its row sums vary). Construct the spatial
blocks from the centered/scaled ordinary design and center every completed nonconstant
instrument column before accumulating Gram moments; retain the ordinary intercept. These
changes preserve the full instrument span and avoid dropping independent columns solely due
to a large predictor origin. Regress the weighted target on projected gradients <code>H</code> in one
step. No further spatial iterations run.</p>
<p>Drop redundant instrument columns in declared order at a relative Cholesky factor pivot of
<code>1e-3</code> (squared pivot ratio <code>1e-6</code>); require at least as many retained columns as coefficients.
The second stage uses the same pivot limit. Errors use the HC0 sandwich
<code>(H'H)^-1 H'diag(r²)H (H'H)^-1</code>, where <code>r</code> is the weighted <strong>structural</strong> residual,
<code>weightedTarget - weightedGradient * estimate</code>, without a finite-sample correction.
The fit uses centered/scaled gradients and transforms beta and its covariance back to raw units.
Instruments preserve the span of raw X, WX and W²X. Masks and nonfinite observations remove both
the focus row and its neighbor contributions, without renormalizing W even when its metadata
declares a row transform. Islands remain in the ordinary and spatial fits, with zero spatial
products. A zero W cannot identify rho. An incomplete weights status suppresses the spatial fit.
Before normalizing the rho gradient column, require W eta to exceed the propagated rounding
floor of the ordinary fit on at least one row. The GPU floor in eta is
<code>(predictorCount + 8) * 2^-23 * [1 + sum_j |design_j| (1 + |beta0_j|)]</code>; the CPU uses
<code>64 * Number.EPSILON</code> for the leading factor. Propagate this floor through W, so rescaling
W does not turn ordinary-fit roundoff into identified dependence. Failure gives spatial status 3.
The CPU rounds all spatial coefficients/errors to float32 before classifying finiteness and
the rho boundary: a published rho equal to ±1 has status 4; a float32 overflow suppresses both
vectors with status 3. Empty edge arrays are supported: all-island diagnostics have status 3
and the spatial estimate has status 2. Writable ranges across all three output maps must be
disjoint. The contributor's copied configuration and nested port maps are frozen.</p>
<p><code>GPU_PROBIT_SPATIAL_LAG_STATUS</code> names the scalar status codes:</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Name</th>
<th>Result</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td><code>OK</code></td>
<td>Estimate and errors published</td>
</tr>
<tr>
<td>1</td>
<td><code>MODEL_NOT_CONVERGED</code></td>
<td>Ordinary fit status is nonzero; spatial outputs NaN</td>
</tr>
<tr>
<td>2</td>
<td><code>SINGULAR_FIRST_STAGE</code></td>
<td>Insufficient independent instruments or failed projection; NaN</td>
</tr>
<tr>
<td>3</td>
<td><code>SINGULAR_SECOND_STAGE</code></td>
<td>Projected gradients singular or numerical result nonfinite; NaN</td>
</tr>
<tr>
<td>4</td>
<td><code>RHO_OUT_OF_RANGE</code></td>
<td><code>abs(rho) >= 1</code>; unconstrained estimate and errors published</td>
</tr>
<tr>
<td>5</td>
<td><code>INVALID_WEIGHTS</code></td>
<td>Malformed CSR (including excluded focus rows), negative/nonfinite weights or incomplete input status; NaN</td>
</tr>
</tbody>
</table>
<p>All existing GPU row/predictor/iteration limits apply. The optional design table additionally
requires <code>(4 * predictorCount + 6) * rowCount * 4</code> bytes in one storage binding; first-stage tile
partials require <code>(3k+3)(4k+5)+1</code> float32 words per tile for <code>k = predictorCount</code>. The CPU twin
does not impose GPU shape limits and keeps the explicit ordinary-fit iteration budget.</p>
<p>This is a local linearization about <code>rho = 0</code>, intended for small to moderate dependence;
strong dependence can produce substantial bias and estimates outside the stable interval.
The committed independent SciPy/NumPy oracle also simulates 2,000 rows for 50 seeds, normal
predictors/slopes <code>[0.8,-0.45]</code>, intercept 0.25, standard-normal errors and four equally weighted
ring neighbors. At true rho 0.2 the mean estimate is <strong>0.21738</strong>, sample SD <strong>0.06593</strong>, range
<strong>[0.07631,0.34502]</strong>. At true rho 0.6 it is <strong>0.85474</strong>, SD <strong>0.08858</strong>, range
<strong>[0.64587,1.04845]</strong>. This specified probability-residual/unweighted-instrument variant shows
upward bias in that experiment; it does not establish a general bias towards zero or numerical
equivalence to <code>McSpatial::spprobit</code>. The oracle records the exact weighting and commands.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/spatial-regression/probit-spatial-lag-simulation.json">seed-level simulation report</a>
retains all 50 estimates at each rho, seeds 0–49, library versions and model settings.
The Monte Carlo standard errors of the two reported means are <strong>0.00932</strong> and <strong>0.01253</strong>.
All 50 estimates at rho 0.6 exceed 0.6 (the smallest is 0.64587), so the proposed
bias-towards-zero description is contradicted on this experiment. The measured direction is
specific to this variant and design; it is not a universal directional-bias theorem.
Regenerate the complete report with:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">OPENBLAS_NUM_THREADS</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">1</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> /usr/bin/python3</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> modules/analysis/test/gpu-spatial-analysis/spatial-regression/probit-spatial-lag.oracle.py</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> --simulation</span></span></code></pre>
<p>The independent mathematical oracle and named CPU-operation callback are checked without a
device on the 20- and 60-row fixtures, including every estimate, error, fitted row, effect,
diagnostic and status. The separate headless spec covers GPU execution of those same fixtures;
a passing CPU callback or WGSL audit does not qualify its hardware results.</p>
<p><a id="local-collinearity-contract"></a></p>
<p><code>GPULocalCollinearity</code> uses supplied local estimation weights, including diagonal weights if the
fit uses the focal observation. For <code>n</code> weight rows and <code>p</code> predictor columns, supply exactly
<code>n * p</code> row-major float32 predictors and an optional <code>n</code>-word uint32 mask; <code>p</code> is 1–12.
Outputs are <code>n * p</code> float32 VIFs, <code>n</code> float32 correlation condition numbers and <code>n</code> uint32
statuses. The paired optional design outputs have <code>n</code> condition numbers and <code>n * (p + 1)</code>
variance proportions. Row count and CSR capacity remain subject to weight indexing and device
bindings. Every predictor uses the same complete neighbors. VIFs are the
diagonal of the inverse weighted correlation matrix; the condition index is the square root of
its maximum/minimum eigenvalue ratio. The intercept is excluded from this correlation calculation. Paired optional <code>designConditionNumbers</code> and <code>varianceDecomposition</code> reproduce mgwr's intercept-inclusive column-normalized design convention: multiply each design row by normalized spatial weight, not its square root, and report the variance proportion associated with the smallest singular value. A bounded one-sided Jacobi singular-value solver returns status 3 on exhaustion; status 1 means insufficient complete neighbors and 2 singular/nonfinite correlation or design. A smallest singular value at most <code>1e-7</code> of the largest is numerically singular, an explicit f32 conditioning limit.</p>
<p>Predictor means use differences from a complete neighbor before averaging, so translating identical
columns preserves singular status 2, capped correlation condition number, and NaN VIFs.
If supplied weights report <code>overflow</code> or <code>candidateOverflow</code>, or <code>requiredCount</code> exceeds <code>count</code>
or neighbor capacity or the retained terminal CSR offset, every local collinearity diagnostic
is NaN and every row has status 1.
This applies to root and per-chunk metadata. Restoring complete counts and clearing the flags
restores normal computation on the next encoding. All output ranges must be disjoint, including
<code>conditionNumbers</code> and <code>designConditionNumbers</code> written by different dispatches. Construction captures the predictor count,
weights descriptors and output maps; buffer contents remain per-frame inputs.
The direct GPU path also captures optional root/per-chunk <code>status.complete</code> certificates.
A supplied zero suppresses every float diagnostic and sets every row status to 1, even
beside clear overflow flags. Absent certificates supply no completeness guarantee.
The supplied certificate's contents remain per-submission inputs and can recover on a later run.</p>
<p><code>GPUGeneralizedGeographicallyWeightedRegression.inference</code> returns local scale-one Poisson/logistic standard errors and diagonal influence. The covariance is <code>A^-1 X' V W² X A^-1</code>, with <code>A = X' V W X</code>; it matches mgwr GLM local uncertainty and does not assume that spatial weights are frequency weights. Prediction-only queries have zero diagonal influence because their responses are excluded from training. Failed fits retain NaN inference, including Poisson queries outside the <code>[-30, 30]</code> linear-predictor limit (status 4).</p>
<p><code>bandwidthSelection</code> supplies 2–32 positive candidate bandwidths and outputs their exact leave-one-out mean deviance, the selected bandwidth and status (0 selected, 1 no valid candidate). Adaptive candidates must be integer neighbor counts within <code>maximumNeighborCount</code>. Each inner fit excludes its own focus, including from adaptive neighbor selection. Every eligible training row must converge for a candidate to be valid; ties choose the first candidate. The logistic deviance of a row is taken from its leave-one-out linear predictor, <code>2 log(1 + exp(-eta))</code> for a response of 1 and <code>2 log(1 + exp(eta))</code> for 0, so a confident prediction scores finitely (the float32 fitted mean is exactly 1 from <code>eta</code> of about 17 and cannot carry it). This is the default <code>criterion: 'loo-deviance'</code>. Optional <code>criterion: 'aicc'</code> uses in-sample fits and the mgwr Poisson/Binomial deviance/influence correction. <code>method: 'golden-section'</code> searches bounded fixed or adaptive AICc bandwidths with GPU gates and named convergence/budget status; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/adaptive-generalized-gwr">Adaptive generalized GWR</a>. The pinned oracle executes mgwr local GLM solves with the self weight removed to verify the exact candidate scores.</p>
<p>For nested spatial evaluation, supply one outer fold's <strong>training mask</strong> and set <code>predictExcluded: true</code>. Bandwidth selection, centering/solves and inference use only training rows, while finite held-out predictor/position queries receive predictions without reading their responses. The direct test changes held-out counts from zero to 100,000 and verifies unchanged candidate scores, selected bandwidth, coefficients and predictions. Apply this graph separately to each fold; score held-out responses afterward. Finite query offsets remain caller inputs.</p>
<h2 id="joint-randomization-and-rank-dynamics">Joint randomization and rank dynamics</h2>
<p><code>GPUMultivariateLocalGearyPermutationTest</code> preserves the existing <code>GPUMultivariateLocalGeary</code>
statistic API and adds a separate inference producer. It supports at most 256 observations,
16 variables and 4096 permutations (<code>permutationCount</code>, fixed when compiling the graph). A common complete-case mask applies to all variables;
population standardization is performed once. Active local weights are row-standardized.
The focal vector is fixed while distinct <strong>whole neighbor vectors</strong> are sampled without replacement.
Independent column permutations would destroy the cross-variable dependence and are not used.</p>
<p>The conservative equal-tail Monte Carlo p-value is
<code>min(1, 2 * min((lower + 1)/(P + 1), (upper + 1)/(P + 1)))</code>, counting ties in both tails.
<code>tail: 'esda-min-tail'</code> instead computes <code>(min(upper, P-upper)+1)/(P+1)</code>, where <code>upper</code> counts simulated values greater than or equal to the observed value. This reproduces esda's undoubled, tie-asymmetric tail convention; equal-tail remains the default.
Optional Bonferroni adjustment uses all included rows, including islands, as the family.
Classes are 0 nonsignificant, 1 significant similarity, 2 significant dissimilarity and
<code>0xffffffff</code> unknown. Constant variables invalidate the joint statistic; islands are unknown.
Optional simulations expose every row/replicate draw for replay. Seed words and the shared
Philox conditional-permutation purpose determine the stream.</p>
<p><code>GPURankMarkov</code> consumes a period-major <code>float32</code> panel. For <code>n</code> locations, the observation
for location <code>row</code> in period <code>t</code> is at <code>t * n + row</code>. A zero <code>mask</code> word excludes the location.
Full rank follows a location through rank states. Geographic rank follows the occupant of each
fixed rank through location states. The default ordinal tie rule follows giddy 2.3.6.</p>
<ul>
<li><code>tieOrder: 'giddy'</code> (default) assigns better ranks to later original rows when values tie.
<code>'row-id'</code> assigns better ranks to earlier rows. With <code>'average'</code>, each tied location receives
the mean of the zero-based descending ranks occupied by its group. This option requires
<code>mode: 'full-rank'</code>, the default, because geographic rank needs one occupant per position.
<code>output.ranks</code> stores twice the mean as an exact <code>uint32</code> state ID. For example, a tie at ranks
0 and 1 produces state 1 for both locations, which decodes to rank 0.5. Check for the exclusion
sentinel <code>0xffffffff</code> before dividing an average-mode state by two.</li>
<li><code>missingPanel: 'complete-case'</code> (default) excludes every row containing NaN or infinity.
<code>'interpolate'</code> fills interior gaps linearly between the nearest finite observations of the
same row on an equally spaced period axis. A row with a nonfinite first or last observation,
or a zero <code>mask</code> value, is excluded from every period. Each excluded row contributes
<code>periodCount - 1</code> to <code>output.ignored</code> when supplied. Values and mask contents can change
on each submission. The tie and missing-panel policies are fixed at construction.</li>
</ul>
<p>Interpolation forms the distance-weighted numerator before dividing by the period gap. The CPU
uses float64 arithmetic, and the GPU uses float32 with power-of-two scaling for large endpoints.
Both store interpolated values in float32, and rounding can affect the order near ties. Portable
GPU rank ordering requires zero or normal float32 values, including after interpolation. A GPU
may treat subnormal values (nonzero magnitudes below 2⁻¹²⁶) as zero. The CPU preserves them.</p>
<p>For <code>n</code> input rows the transition state count <code>K</code> is <code>n</code> with ordinal ties and <code>2 * n - 1</code> with
average ties. <code>output.counts</code> and <code>output.probabilities</code> use <code>K * K</code> cells in row-major order,
with index <code>from * K + to</code>. <code>output.rowTotals</code> and <code>output.steadyStates</code> use <code>K</code> states. The
state space includes the unused states when rows are excluded. Empty count and probability
rows stay zero. Diagnostics include the empty rows. <code>output.mobility</code> averages absolute rank
movement over the included locations for each adjacent period pair, in rank units for both tie
policies. It returns NaN below two included rows.</p>
<p><code>rankingMethod: 'auto'</code> chooses pairwise ranking through 64 input rows and sorted ranking above
that. Explicit <code>'pairwise'</code> retains the 64-row bound. Sorted ranking allows up to 65,535 states
(65,535 rows for ordinal ties or 32,768 for average ties). Both routes allow at most 65,536 periods
and 2,147,483,648 panel values, subject to device binding and allocation limits.</p>
<p>Rank Markov uses the reference diagnostic path through 64 transition states and tiles the state
axis above 64. For example, 33 rows with average ties use 65 states and can combine pairwise
ranking with tiled diagnostics. <code>output.stateSparsity</code> stores two counts in order: origin states
with one through four outgoing transitions and origin states with zero outgoing transitions.
<code>output.steadyStates</code> stores a stationary probability per state. A solved chain assigns zero to
wholly unused states. A chain that is reducible after removing unused states, a chain with an
entered state that is never left, or a numerical failure writes NaNs and <code>converged = 0</code>. An
empty chain writes NaNs and <code>converged = 1</code>. Request <code>output.status.converged</code> with
<code>output.steadyStates</code>. The tiled solver treats an effective escape probability below the minimum
normal float32 value (2⁻¹²⁶) as a numerical failure. Use separate physical buffers for the tiled
transition and diagnostic destinations, including counts, probabilities, row totals and ignored
transitions. Rank Markov has one unconditional chain, so <code>output.homogeneity</code> is unavailable.
Standalone <code>GPUTransitionDiagnostics</code> and conditional Markov retain their own limits.</p>
<p>The tiled steady-state solve uses a dense scratch binding of <code>4 * K * K</code> bytes in addition to
the dense transition output bindings and performs cubic work in <code>K</code>. The plan reserves
<code>16 + 5 * (K - 1)</code> diagnostic command nodes within the shared 32,768-node contributor budget.
Sparsity alone reserves 16 diagnostic nodes and needs only the tiled totals and sparsity scratch.
Pass the actual device limits to check the aligned bindings and total command estimate before
constructing the contributor.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURankMarkov, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURankMarkovProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURankMarkovProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURankMarkov.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props, device.limits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">plan.feasible) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Rank Markov route or bindings exceed the reported constraints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contributor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURankMarkov</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props);</span></span></code></pre>
<p>The plan reports <code>route</code>, <code>feasible</code>, <code>constraints</code>, <code>bindings</code>, <code>estimatedCommandNodeCount</code> and
<code>deviceChecked</code>. Omitting device limits leaves <code>deviceChecked</code> false. With device limits, the
plan checks each reported binding against the smaller of <code>maxStorageBufferBindingSize</code> and
<code>maxBufferSize</code>. The planner and contributor read each named construction field and output
destination once before validating it.</p>
<p><code>GPURankMarkovOperation</code> and <code>CPURankMarkovOperation</code> expose the same policies through named
graph vectors. Specify integer <code>rowCount</code> and <code>periodCount</code>. The CPU operation reads the original
<code>output</code> map once, honors inherited and non-enumerable <code>tieOrder</code> and <code>missingPanel</code> fields, and
computes stationary probabilities using its float64 solver. The CPU forms use sorted ranking and
retain the 65,535-state dense-square bound. Panel sizes and total transition opportunities must
fit uint32.</p>
<h2 id="weights-and-spatial-evaluation">Weights and spatial evaluation</h2>
<p><a id="fuzzy-contiguity-contract"></a></p>
<p><code>GPUFuzzyContiguity</code> uses the existing feature→polygon→ring→vertex layout, with a packed
<code>float32x2</code> position view. Polygon distance combines segment distances with even-odd filled-part
containment, preserving holes and multipart features. Rings close implicitly. <code>tolerance</code> is the
maximum separation, equivalent geometrically to intersecting exact round buffers of half that
radius; it does not build approximated buffer polygons or use grid snapping.
Feature IDs/offsets permit at most 4,294,967,294 features; two-word position indexing permits
at most 2,147,483,647 vertices. Packed geometry, pair scratch, BVH dispatches and actual device
storage bindings impose smaller feasible limits. Required pairs and CSR prefixes saturate at
<code>0xffffffff</code>; overflow remains visible. Outputs are sorted binary CSR, one uint32 <code>featureStatus</code>
per feature, and one uint32 <code>added</code> per retained neighbor slot. Candidate pairs come from a BVH over
feature bounds expanded by the tolerance, and only candidates run the exact distance test, so no
feature-pair workspace is stored. The BVH leaves are sorted along a Morton curve of the bound
centers, so the search cost does not depend on the input order (16,384 shuffled squares take about
5 ms on the headless test GPU, against 110 ms with leaves in source order); the emitted pairs are
radix-sorted by row and neighbor, so each row stays ascending. The query box widening scales with
both the coordinates and the tolerance, so a pair the distance test accepts is found from both
features and the CSR stays symmetric. Feature status distinguishes valid, empty and malformed/nonfinite input. Simple valid
rings are required; self intersections and near-degenerate f32 predicates are not repaired.
Edges are binary and ordered, with <code>added = 1</code> only for strictly positive separation.
Output overflow reports final CSR capacity loss. The required neighbor count is exact while
it fits uint32; once the true requirement exceeds <code>0xffffffff</code>, the published <code>requiredCount</code> is a lower bound
saturated at <code>0xffffffff</code>, rather than the exact requirement.</p>
<p><a id="island-attachment-contract"></a></p>
<p><code>GPUIslandAttachment</code> selects the nearest other usable representative for each <strong>original empty
CSR row</strong>, with ties going to the lowest row ID. Selection uses the original graph, so islands
can attach to each other. Reciprocal insertion is the default and deduplicates mutual links. Set
<code>reciprocal: false</code> for directed insertion. Rows with stored zero-weight edges count as nonempty.
Original weights are preserved and added edges have weight 1.</p>
<p>Supply sorted-unique CSR and one caller-selected packed <code>float32x2</code> representative per row.
Omit <code>spatialContext</code> for native planar distance. Planar comparisons scale coordinate differences
to avoid overflow or underflow in squared distances. <code>outputWeights.spatialContext</code> publishes the
context used for the search. The caller supplies polygon representatives and CSR topology. Weights
are returned raw.</p>
<p><strong>Geographic representatives.</strong> Set
<code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code>. Pack longitude
then latitude in degrees, with inclusive ranges <code>[-180, 180]</code> and <code>[-90, 90]</code>. Nonfinite or
out-of-range representatives are excluded as both queries and candidates. Use a NaN coordinate
for an unusable polygon. Its original CSR edges are preserved.</p>
<p>The search ranks the float32 central angle of the shorter great-circle arc on a sphere using the
same angle calculation as <code>GPUGeodesicPairs</code>. Radius and units do not enter the ranking. Near ties
can differ from float64. Below roughly <code>1e-19</code> radians, squared components can underflow or flush
to zero, so distinct separations can tie at zero.</p>
<p><strong>Search routes and limits.</strong> <code>nearestSearch: 'auto'</code> scans through 4,096 rows and uses the grid
above that. Explicit <code>'scan'</code> accepts at most 65,535 rows for either metric. In the planar grid,
the scan comparison ranks up to 16 candidates from <code>GPUNeighborSearch</code>. Large coordinates or close
ties can prevent the candidate list from proving the answer. Those islands use a cooperative scan
with up to 65,536 representatives per batch and 256 comparisons per lane. The planar grid requires
<code>rows * 16 &#x3C;= 4294967295</code>. Its schedule reserves
<code>4096 + 3 * ceil(rows / 65536) * ceil(rows / 16777215)</code> command nodes.</p>
<p>The geographic grid checks up to nine periodic cells and up to 32 representatives per cell.
Crowded cells and unproven results use the cooperative scan. Each cooperative dispatch handles up
to 128 queries and 8,192 representatives, plus one carried winner per query. Geographic scan
reserves <code>4096 + 3 * ceil(rows / 128) * ceil(rows / 8192)</code> nodes. Geographic grid adds
<code>ceil(rows / 2048)</code> nodes for grid seeds. The planner adds one node when input
<code>status.requiredCount</code> is supplied. The 32,768-node budget admits at most 100,663,290 planar grid
rows or 98,304 geographic grid rows before device limits. The uint32 CSR row-domain bound is
4,294,967,294. All routes also require <code>inputEdgeCapacity + rows * (reciprocal ? 2 : 1) &#x3C;= 4294967295</code>
and must fit device buffer and storage binding limits.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUIslandAttachment, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIslandAttachmentProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUIslandAttachmentProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIslandAttachment.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props, device.limits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">plan.feasible) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Island attachment exceeds the reported route constraints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contributor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUIslandAttachment</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props);</span></span></code></pre>
<p>The plan's <code>constraints</code> report numeric admission checks. <code>deviceChecked</code> is false when device
limits are omitted. Graph ownership, alias checks and runtime data remain subject to validation.
Degenerate grid inputs can require exhaustive batched fallback.</p>
<p><strong>Outputs and status.</strong> <code>output.attachment</code> stores one uint32 nearest row per input row and
<code>0xffffffff</code> when there is no new attachment. <code>output.added</code> is 1 for each retained added link
and 0 for each retained original link. Truncated CSR stays sorted and unique. Symmetry is declared
only when the input declares symmetry, reciprocal insertion is enabled and the output can hold
the worst-case edge count.</p>
<p>Optional <code>output.status.count</code> is the retained link count. <code>requiredCount</code> is the required output
link count and <code>overflow</code> reports final destination capacity loss. Optional <code>uncertainCount</code> counts
grid queries resolved by fallback and is zero on scan. Input loss flags feed
<code>outputWeights.status.candidateOverflow</code>. With or without an input <code>overflow</code> view, a live
<code>weights.status.requiredCount</code> above the terminal input offset also sets <code>candidateOverflow</code>.
The contributor uses a graph-owned word for inherited loss when the caller omits that destination.</p>
<p>When the input supplies <code>weights.status.complete</code>, the graph-owned <code>outputWeights.status.complete</code>
is 1 only if that certificate is positive and both output loss words are clear. Optional
<code>output.status.inputIncomplete</code> is 1 when the supplied input certificate is zero and 0 otherwise.
Unresolved and stopping evidence (<code>unresolvedCount</code>, <code>converged</code>, <code>iterationLimitReached</code>) is
refused. Supported caller status destinations are <code>count</code>, <code>requiredCount</code>, <code>overflow</code>,
<code>candidateOverflow</code>, <code>uncertainCount</code> and <code>inputIncomplete</code>.</p>
<p><code>spatialContext</code>, <code>nearestSearch</code> and <code>reciprocal</code> are compile-time settings. Input and output
view identities are captured at construction. The graph reads current input contents and rewrites
status on each submission, including when a previously incomplete input recovers.</p>
<p><strong>Added-link distances.</strong> Supply a caller-owned, packed <code>GraphDataView&#x3C;'float32'></code> in
<code>output.addedDistances</code> with the same length as <code>output.neighbors</code>. For a slot in
<code>[output.offsets[source], output.offsets[source + 1])</code>, <code>source</code> is the source row ID and
<code>output.neighbors[slot]</code> is the destination row ID. Read through the terminal CSR offset
or optional <code>output.status.count</code>. Under truncation, the distances follow the retained
sorted CSR prefix. Unused capacity is unspecified.</p>
<p>An added link carries the winning candidate's Euclidean length in native planar units or
its spherical central angle multiplied by the resolved radius. The default geographic
length is in meters using the mean Earth radius. Set <code>units: 'kilometers'</code> for kilometers.
A radius of 1 yields values numerically equal to angles in radians. Geographic evidence
inherits the float32 ranking precision, including tiny angles that round to zero. The
resolved radius must round to a positive normal float32 whose product with float32 π
fits in float32. Planar lengths use the winning half-displacement. Subnormal components
can flush to zero, so a nonzero separation of <code>2^-126</code> along one axis can publish zero.
Planar lengths that overflow float32 carry NaN.</p>
<p>Reciprocal added links use the originating island's winning value in both directions.
When reciprocal insertion deduplicates a mutual attachment, both added directions use
the lower row's winning value. Copied links carry NaN even if the input supplies distances
or a reciprocal insertion reaches the same slot. Use <code>output.added</code> to distinguish copied
slots from added slots, including added slots whose length is zero or NaN. Read provenance
from the caller's output view and use <code>outputWeights</code> for ordinary CSR composition.
For a distance-based transform, supply a separate complete <code>distances</code> column on the
transform's weights input.</p>
<p>The planner includes the distance output binding, four scratch bytes per input row and
one extra CSR emit command. Keep the distance view in a separate physical buffer from
<code>weights.offsets</code>, <code>weights.neighbors</code>, <code>output.offsets</code> and <code>output.attachment</code>, which
the distance dispatch reads. Other input and output views, including status words, can
share the distance buffer through disjoint logical byte ranges on the same graph handle.</p>
<p><a id="spatial-cross-validation-contract"></a></p>
<p><code>GPUSpatialCrossValidation</code> deals explicit blocks to folds in a seeded random order. Every block
that holds a finite unmasked row draws one Philox word keyed by the uint32 seed and the block ID;
the blocks are ranked by that word (ties by block ID) and the block of rank <code>r</code> goes to fold
<code>r % foldCount</code>. Fold sizes therefore differ by at most one block (not one row), no fold is empty
when there are at least <code>foldCount</code> such blocks, and a different seed gives a different order.
With fewer blocks than folds the empty folds remain visible in <code>status</code>. The fold of a block depends
on the seed and on the set of blocks that hold a usable row: masking rows without emptying a block
changes nothing, masking whole blocks re-deals the rest (ranking masked blocks too would leave folds
empty), so <code>GPUNestedInterpolationValidation</code> deals its inner folds anew for each outer fold. Every finite unmasked position
appears in exactly one test fold. A training point is excluded when its planar distance from any
held-out point is less than or equal to <code>bufferDistance</code>. Distance zero also excludes duplicate
positions in different blocks. Invalid coordinates enter neither training nor testing.
The baseline performs exact all-pairs checks and is not an indexed large-domain performance claim.
For <code>n</code> rows and <code>f</code> folds, <code>positions</code>, <code>blocks</code>, optional <code>mask</code> and <code>output.folds</code> each have
exactly <code>n</code> entries; training/testing are uint32 masks of exactly <code>f * n</code> entries in fold-major
order. <code>output.counts</code> has <code>3 * f</code> uint32 words (training/test/buffered-out counts per fold), and
<code>output.status</code> has <code>f</code> words (bit1 empty training, bit2 empty test). The block route accepts
1–65,536 rows and 2–64 folds; storage bindings may lower these bounds. Optional design routes
have the smaller <a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced">design-specific limits</a>. <code>bufferDistance</code>
is a nonnegative distance in the positions' native planar units, at most <code>1e18</code>.</p>
<p><a id="cross-validated-ols-contract"></a></p>
<p><code>GPUSpatialCrossValidatedOLS</code> composes those masks with a separate OLS fit for each fold. OLS
centering and all estimation statistics use training rows only. It predicts held-out rows using
that fold's centered slopes and mean correction, preserving precision at large predictor origins,
and reports <code>[scoredRows, missingTestRows, MSE, MAE, bias, R²]</code>.
Bias is prediction minus observation. Metric status has bit 1 for no scored rows, bit 2 for
missing outcomes/predictions, bit 4 for undefined R² with constant test outcomes, and
bit 8 for nonfinite metric arithmetic. Bit 8 suppresses MSE, MAE, bias and R² to NaN while
retaining scored/missing counts. Changing held-out responses cannot change that fold's
fit. With <code>n</code> rows, <code>f</code> folds and <code>p</code> supplied predictor columns, predictors are row-major
<code>n * p</code>, response has <code>n</code> values, coefficients have <code>f * (p + 1)</code> float32 values (intercept
first), predictions have <code>f * n</code> float32 values, and <code>fitStatus</code>/<code>metricStatus</code> each have <code>f</code>
uint32 words. <code>metrics</code> has <code>6 * f</code> float32 values. Limits combine the fold route above and
OLS's 1–15 predictor columns, subject to device bindings; fold masks use the source row domain.
Generalized GWR supplies a training-only <code>bandwidthSelection</code> graph as described above; <a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced"><code>GPUNestedInterpolationValidation</code></a> supplies reusable inner-fold covariance/variogram and RBF bandwidth selection, outer refitting and held-out metrics using those masks.</p>
<h2 id="calibrated-spatial-interaction">Calibrated spatial interaction</h2>
<p><code>GPUSpatialInteraction</code> fits a one-covariate Poisson mean proportional to
<code>exp(coefficient * covariate)</code> over an explicit finite coefficient grid or continuous bounded search. Supported constraints
are unconstrained total mass, origin totals, destination totals and both margins. The latter uses
bounded iterative proportional fitting. Default <code>calibration: 'grid'</code> retains a finite-grid optimum. <code>calibration: 'bounded'</code> takes exactly two ascending coefficient endpoints and uses golden-section profile optimization, with <code>maximumCalibrationIterations</code> (1–64, default 32) and <code>coefficientTolerance</code> (default <code>1e-5</code>). The profiled deviance is optimized over the explicit interval; optimum-boundary and f32 flat-objective behavior remain visible in the interval. Candidates with exponent spans above 80 are rejected explicitly.</p>
<p>Rows are explicit OD count cells. <code>pairState</code> distinguishes structural zero (0), observed (1) and
missing (2). Missing cells are excluded from both support and margins and predict NaN; structural
zeros must have observed flow zero and predict zero. Observed zero counts remain in the support.
Duplicate supplied OD rows are independent cells; aggregate duplicates explicitly when appropriate.
Zero observed margins remain zero. Dense routes support at most 4096 cells, 128 origins, 128
destinations and 128 coefficient candidates. The sparse doubly constrained route uses explicit
pair tables within its device and command budget; candidate predictions occupy transient storage.</p>
<p>A numerically successful profile does not establish coefficient identification. A constant
covariate is absorbed by the total-mass intercept; an origin-only covariate under origin
constraints, or a destination-only covariate under destination constraints, is absorbed by those
margins. Under both margins an additive <code>originTerm + destinationTerm</code> is also absorbed.
Multiple coefficients can then produce the same fitted flows and deviance. Report the support,
constraints and search interval, and do not interpret a selected grid endpoint as an identified
gravity effect or as coefficient uncertainty.</p>
<p>For multiple covariates and model-based coefficient uncertainty, use
<a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuspatialinteractionglm"><code>GPUSpatialInteractionGLM</code></a> with an
explicit design for independent origin–destination cells.</p>
<p>Optional <code>output.coefficientStatus</code> is one uint32 word, independent of prediction/fit success.
Decode its typed words or logical byte read with <code>decodeGPUSpatialInteractionCoefficientStatus</code>
(<code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code>). Sampled codes 2/3 require finite-grid calibration
with at least two distinct coefficients and every candidate successful; bounded calibration
without a structural proof remains <code>undetermined</code>:</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Evidence</th>
<th>Meaning and limit</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td><code>undetermined</code></td>
<td>No conclusive structural proof or usable sampled comparison; includes missing/failed fits or insufficient distinct sampled coefficients.</td>
</tr>
<tr>
<td>1</td>
<td><code>structurally-absorbed</code></td>
<td>Exact incidence constraints prove absorption by the intercept, one profiled margin, or jointly profiled origin/destination margins on the observed support, including disconnected components.</td>
</tr>
<tr>
<td>2</td>
<td><code>sampled-flat</code></td>
<td>Successful sampled coefficients have equal deviance within the comparison tolerance below; this does not prove a globally flat profile or structural absorption.</td>
</tr>
<tr>
<td>3</td>
<td><code>sampled-varying</code></td>
<td>The successful sampled profile varies; this does not prove unique/global identification, good conditioning or finite uncertainty.</td>
</tr>
</tbody>
</table>
<p>The decoder returns <code>code</code>, <code>evidence</code>, <code>structurallyAbsorbed</code>, <code>sampledFlatProfile</code> and
<code>sampledVaryingProfile</code>. A fit may have status 0 and coefficient status 1. Retain both words;
neither sampled evidence value is an identification certificate. Structural checks use exact
float32 dyadic covariates on observed support: signed zeros agree, while subnormal bit patterns
remain distinct. With both margins, each connected component is independently rooted and
the certificate checks that every observed cell has <code>covariate = originPotential + destinationPotential</code>.
Missing and structural-zero cells do not constrain these potentials.</p>
<p>Sampled comparisons use published float32 deviances with tolerance
<code>8 * 2^-23 * max(1, abs(first), abs(second))</code>. Coefficients must be distinct at evaluation
precision: float32 after rounding on GPU, float64 on CPU. A grid that collapses to one
evaluated coefficient is <code>undetermined</code> in the absence of a structural proof, even if its
supplied values differ. A structural absorption certificate takes precedence and still reports
code 1 for a single-point or collapsed grid.
GPU one-margin checks take linear work in the pair count after sorting. Joint checks use
<code>V = originCount + destinationCount</code> grouped propagation rounds, <code>O(V * (pairCount + V))</code> work
after grouping, including visits to declared vertices with no observed pairs in every round,
and <code>O(pairCount + V)</code> storage. Their <code>256 + 2*V</code> command allowance and exact-potential
scratch are checked together with the fit against the 32,768-command and device budgets;
use the CPU reference if this optional certificate cannot fit. CPU propagation takes linear
work in the pair count plus group count. These costs belong to the optional coefficient
evidence, independently of whether the prediction fit succeeds.
The shorter <code>O(pairCount * V)</code> work bound applies when <code>V = O(pairCount)</code>; declaring many
empty groups still incurs the vertex visits.</p>
<p>For example, four observed cells <code>(origin, destination) = (0,0), (0,1), (1,0), (1,1)</code> with
flows <code>[1,3,2,6]</code> and covariate <code>[1,1,7,7]</code> under origin constraints fit <code>[2,2,4,4]</code> at
either coefficient in <code>[0,1]</code> or its reversal <code>[1,0]</code>. Their Poisson deviance is
<code>2 * (log(0.5) + 3*log(1.5) + 2*log(0.5) + 6*log(1.5))</code>, published as <code>3.13948894</code>.
The coefficient is structurally absorbed despite prediction success; reversing the grid
does not turn the selected coefficient into identification evidence.</p>
<p>The selected summary is <code>[coefficient, deviance, maximumRelativeMarginError, iterations]</code>.
Each candidate exposes deviance, error, iterations and status. Unconverged candidates are never
selected as converged fits. If none succeeds, predictions are NaN with a failure status.
Optional origin/destination residuals sum observed minus fitted flow per pair on each axis. The CPU
twin computes each pair's difference using its float64 fitted prediction before summing, so a large
exactly fitted pair contributes zero without erasing a smaller residual. A successful fit is
conditional on the specified support and search domain; coefficient uncertainty is unavailable. Optional bounded-only <code>output.calibration</code> is <code>[lower, upper, width, converged]</code>. Status 4 retains the best finite fit but reports an exhausted coefficient search; inner IPF failure remains separate. The final two candidates are exposed in bounded mode. Direct spint GLM fixtures cover all four constraint modes with the same explicit support.</p>
<p>The CPU twin honors explicit <code>maximumIterations</code> and <code>maximumCalibrationIterations</code> budgets.
Dense and sparse GPU Poisson deviances use a cancellation-free near-fit series so a small
positive deviance does not become an exact-fit tie. When both bounded-search probes fail their
inner balancing budget, CPU and GPU preserve the original interval and explore its endpoints
and successive dyadic subdivisions using the remaining outer budget; a valid incumbent is
retained. The inner limit is unchanged. A feasible fit is required before the converged slot of
<code>output.calibration</code> can be 1, even if the interval is already narrow. An exact zero-deviance fit certifies the global
lower bound and closes the interval at that coefficient (CPU permits float64 roundoff at zero).
Otherwise unresolved portions remain visible in the interval and status 4 retains a feasible
exploratory fit when the search budget ends.
An unfinished balancing candidate has candidate code 1 and cannot win; if no candidate converges,
status is 3 and predictions, summary and marginal residuals are NaN. Exhausting only the coefficient
search gives status 4, retains the best final fit and bracket, and suppresses marginal
residuals. Without explicit budgets the ordinary CPU float64 solve continues to tolerance or numerical
stagnation, without the GPU iteration caps; exploratory recovery after failed inner fits defaults
to 32 outer rounds. The contributor and both operation forms snapshot
settings and coefficient arrays at construction.</p>
<h2 id="gpusparserankmarkov"><code>GPUSparseRankMarkov</code></h2>
<p><code>GPUSparseRankMarkov</code> counts observed transitions between adjacent periods and writes them in
compressed sparse row (CSR) order. Import it from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. The ordinal defaults and transition-state
conventions follow the <a href="#joint-randomization-and-rank-dynamics">Rank Markov contract</a>, which uses
giddy 2.3.6 as its reference. Choose <code>GPURankMarkov</code> for dense probabilities, steady states and
other dense diagnostics.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>values</code></td>
<td>Packed period-major <code>float32</code> panel with the same number of rows in every period. Nonfinite observations are missing.</td>
</tr>
<tr>
<td><code>periodCount</code></td>
<td>Integer from 2 to 65,536.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional packed <code>uint32</code> view with one word per location. Zero excludes the location from all periods.</td>
</tr>
<tr>
<td><code>mode</code></td>
<td><code>'full-rank'</code> follows each location through ranks and is the default. <code>'geographic-rank'</code> follows the occupants of each fixed rank through location states.</td>
</tr>
<tr>
<td><code>tieOrder</code></td>
<td><code>'giddy'</code> is the default ordinal tie order. <code>'row-id'</code> favors earlier rows. <code>'average'</code> is full-rank only and stores twice the mean rank as the state ID.</td>
</tr>
<tr>
<td><code>rankingMethod</code></td>
<td><code>'auto'</code> uses pairwise ranking through 64 rows and stable GPU sorting above it. Choose <code>'pairwise'</code> or <code>'sorted'</code> to set it explicitly.</td>
</tr>
<tr>
<td><code>missingPanel</code></td>
<td><code>'complete-case'</code> excludes incomplete rows. <code>'interpolate'</code> fills interior gaps on an equally spaced period axis when both endpoints are finite.</td>
</tr>
</tbody>
</table>
<p>Provide packed views in <code>output</code>. For <code>n</code> locations, <code>stateCount</code> is <code>n</code> with ordinal ranks
and <code>2 * n - 1</code> with average ties, including unused states.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>ranks</code></td>
<td>One <code>uint32</code> per observation. Excluded rows have <code>0xffffffff</code> in every period.</td>
</tr>
<tr>
<td><code>rowOffsets</code></td>
<td>Exactly <code>stateCount + 1</code> <code>uint32</code> words. Row <code>s</code> occupies <code>[rowOffsets[s], rowOffsets[s + 1])</code>. Empty rows repeat an offset and the final offset equals <code>status.count</code>.</td>
</tr>
<tr>
<td><code>columnIndices</code>, <code>counts</code></td>
<td>Equally sized packed <code>uint32</code> views. Destination states strictly increase within each row. Counts are positive and exact in the stored prefix. Entries beyond it are untouched.</td>
</tr>
<tr>
<td><code>status.count</code></td>
<td>One <code>uint32</code> word with the smaller of entry capacity and <code>status.requiredCount</code>.</td>
</tr>
<tr>
<td><code>status.requiredCount</code></td>
<td>One <code>uint32</code> word with the number of distinct observed pairs.</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td>One <code>uint32</code> word equal to 1 when capacity drops any observed pair, and 0 otherwise.</td>
</tr>
<tr>
<td><code>ignored</code></td>
<td>Optional <code>uint32</code> word counting excluded adjacent-period observations, independent of entry capacity.</td>
</tr>
<tr>
<td><code>mobility</code></td>
<td>Optional <code>float32</code> view with mean absolute rank displacement per adjacent period pair. Writes NaN with fewer than two included locations.</td>
</tr>
</tbody>
</table>
<p>When capacity is insufficient, the CSR prefix retains pairs in ascending source and destination
order and preserves each retained pair's full count. For a sizing query, set both entry capacities
to zero. They may share the same empty view from the target graph. The producer still writes the
offsets, status and requested panel outputs. To reconstruct a complete dense count table, first
check that overflow is zero, then place each stored count at
<code>from * stateCount + columnIndices[entry]</code> in a zero-initialized table.</p>
<p>The producer sorts packed state-pair keys and counts their runs. Its transient scratch scales
with panel length, and the caller's CSR storage scales with state count plus entry capacity.
The panel and each entry view are capped at 2³¹ words. Sorted ranking accepts up to 65,535 rows
with ordinal ties or 32,768 with average ties. Pairwise ranking accepts up to 64 rows.
Packed bindings and scratch must fit the device. The status pass requires five storage buffers
per shader stage, or seven with <code>ignored</code>. View shapes and options are fixed at construction.
Panel values and mask contents can change between submissions. GPU float32 ordering and
interpolation have the same portability limits as dense Rank Markov.</p>
<h2 id="verification-and-evidence-limits">Verification and evidence limits</h2>
<p>The generator <code>modules/analysis/test/oracles/statistics-coverage.py</code> pins NumPy 2.2.6 and SciPy 1.15.3.
It constructs independent dense IV sandwiches, nested regime designs, block SUR GLS, probit
likelihood/information, profiled panel-error likelihood and interaction IPF references. These are
<strong>composed numerical references</strong>. Separately, <code>statistics-upstream.py</code> actually executes pinned spreg 1.8.3, mgwr 2.2.1, esda 2.7.0, giddy 2.3.6, libpysal 4.13.0 and spint 1.0.7 (with scikit-learn 1.7.2). Its checked-in fixture records full covariance, diagnostics, local inference, exact LOO scores, tied ranks, weights and calibrated flows. <code>statistics-upstream.spec.ts</code> compares GPU results directly against those outputs; it does not relabel the composed NumPy oracle as library parity.</p>
<p><code>coverage-statistics.spec.ts</code> tests robust inference, singular/nonfinite/kernel failures, spatial
fold invariants, both rank conventions and island capacity/provenance. <code>coverage-estimators.spec.ts</code>
adds numerical estimator comparisons, forced probit exhaustion, joint-vector permutation replay,
fuzzy distance/provenance/capacity and an actual held-out-response perturbation test. The node suite
parses and audits generated WGSL and checks storage binding budgets. Native GPU execution results
and final repository gates are recorded in the implementation report; constructors and shader
parsing alone do not validate numerical execution.</p>
<p><code>statistics-performance-benchmark.spec.ts</code> records preparation/upload, graph compilation, first and repeated resident execution, readback and graph transient bytes for increasing SUR and training-only bandwidth-selection workloads. These are device-specific bounded observations, not a universal throughput guarantee or driver-memory peak. Broader stochastic calibration/coverage studies, full topology adversaries and browser-family scaling remain additional evidence.</p>
<h2 id="executable-examples">Executable examples</h2>
<p>These small deterministic synthetic examples run the actual GPU producers and capture inputs, estimates and status outputs. They illustrate the bounded contracts above, not geographic observations or performance evidence.</p>
<h3 id="gpuinstrumentalvariablescovariance"><code>GPUInstrumentalVariablesCovariance</code></h3>
<p><a href="#iv-covariance-and-robust-spatial-2sls">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUInstrumentalVariablesCovariance */}</p>
<p><a href="/luma-contributors/fn/instrumental-variables-covariance">View IV robust covariance (result)</a></p>
<p><a href="/luma-contributors/fn/instrumental-variables-covariance">View IV robust covariance (graph)</a></p>
<h3 id="gpurestrictedregimeregression"><code>GPURestrictedRegimeRegression</code></h3>
<p><a href="#regimes-panels-and-sur">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURestrictedRegimeRegression */}</p>
<p><a href="/luma-contributors/fn/restricted-regime-regression">View Restricted regimes and Chow test (result)</a></p>
<p><a href="/luma-contributors/fn/restricted-regime-regression">View Restricted regimes and Chow test (graph)</a></p>
<h3 id="gpuspatialpanelerrormaximumlikelihood"><code>GPUSpatialPanelErrorMaximumLikelihood</code></h3>
<p>Tiled moments and reductions support 16,777,216 total rows, subject to device bindings. Panel period
count in unit mode is bounded by the total row count. Time/two-way GPU effects also require
<code>predictorCount + periodCount - 1 &#x3C;= 15</code> for the profiled period contrasts.</p>
<p>{/* lens:GPUSpatialPanelErrorMaximumLikelihood */}</p>
<p><a href="/luma-contributors/fn/spatial-panel-error-ml">View Spatial panel error (ML) (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-panel-error-ml">View Spatial panel error (ML) (graph)</a></p>
<h3 id="gpuseeminglyunrelatedregression"><code>GPUSeeminglyUnrelatedRegression</code></h3>
<p>Tiled moments and reductions support 16,777,216 aligned rows, subject to device bindings.
The system supports 2–4 equations and at most 16 coefficients, including equation intercepts.</p>
<p>{/* lens:GPUSeeminglyUnrelatedRegression */}</p>
<p><a href="/luma-contributors/fn/seemingly-unrelated-regression">View Seemingly unrelated regression (result)</a></p>
<p><a href="/luma-contributors/fn/seemingly-unrelated-regression">View Seemingly unrelated regression (graph)</a></p>
<p>{/* parameters: GPUSeeminglyUnrelatedRegression generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuseeminglyunrelatedregression-parameters"><code>GPUSeeminglyUnrelatedRegression</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSeeminglyUnrelatedRegression</code>.</p>
<ul>
<li>Packer: <code>getGPUSeeminglyUnrelatedRegressionParameterValues(settings?)</code>, writes <code>GPU_SUR_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSeeminglyUnrelatedRegressionParameterValues</code>:</p>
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
<td>Relative coefficient-change threshold, a positive normal float32 defaulting to 1e-5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuprobitregression"><code>GPUProbitRegression</code></h3>
<p><a href="#probit-and-local-collinearity">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUProbitRegression */}</p>
<p><a href="/luma-contributors/fn/probit-regression">View Probit regression (result)</a></p>
<p><a href="/luma-contributors/fn/probit-regression">View Probit regression (graph)</a></p>
<p>{/* parameters: GPUProbitRegression generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuprobitregression-parameters"><code>GPUProbitRegression</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUProbitRegression</code>.</p>
<ul>
<li>Packer: <code>getGPUProbitRegressionParameterValues(settings?)</code>, writes <code>GPU_PROBIT_REGRESSION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUProbitRegressionParameterValues</code>:</p>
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
<td>Relative step tolerance in (0, 1e-2]. Defaults to 1e-5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpulocalcollinearity"><code>GPULocalCollinearity</code></h3>
<p><a href="#local-collinearity-contract">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPULocalCollinearity */}</p>
<p><a href="/luma-contributors/fn/local-collinearity">View Local collinearity (result)</a></p>
<p><a href="/luma-contributors/fn/local-collinearity">View Local collinearity (graph)</a></p>
<h3 id="gpumultivariatelocalgearypermutationtest"><code>GPUMultivariateLocalGearyPermutationTest</code></h3>
<p>See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumultivariatelocalgearypermutationtest">runtime parameters and inference semantics</a>.</p>
<p>{/* lens:GPUMultivariateLocalGearyPermutationTest */}</p>
<p><a href="/luma-contributors/fn/multivariate-local-geary-permutation-test">View Multivariate Geary test (result)</a></p>
<p><a href="/luma-contributors/fn/multivariate-local-geary-permutation-test">View Multivariate Geary test (graph)</a></p>
<h3 id="gpurankmarkov"><code>GPURankMarkov</code></h3>
<p>Select <code>tieOrder: 'average'</code> for full-rank midranks and <code>missingPanel: 'interpolate'</code> to fill
interior gaps. The <a href="#joint-randomization-and-rank-dynamics">rank-dynamics contract</a> describes
the encoded ranks, dense output shapes and limits. Use <code>GPURankMarkov.getExecutionPlan(props, device.limits)</code> before construction.</p>
<p>{/* lens:GPURankMarkov */}</p>
<p><a href="/luma-contributors/fn/rank-markov">View Rank Markov (result)</a></p>
<p><a href="/luma-contributors/fn/rank-markov">View Rank Markov (graph)</a></p>
<h3 id="sparse-rank-markov-example">Sparse Rank Markov example</h3>
<p><a href="#gpusparserankmarkov">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUSparseRankMarkov */}</p>
<h3 id="gpufuzzycontiguity"><code>GPUFuzzyContiguity</code></h3>
<p><a href="#fuzzy-contiguity-contract">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUFuzzyContiguity */}</p>
<p><a href="/luma-contributors/fn/fuzzy-contiguity">View Fuzzy contiguity (result)</a></p>
<p><a href="/luma-contributors/fn/fuzzy-contiguity">View Fuzzy contiguity (graph)</a></p>
<h3 id="gpuislandattachment"><code>GPUIslandAttachment</code></h3>
<p><a href="#island-attachment-contract">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUIslandAttachment */}</p>
<p><a href="/luma-contributors/fn/island-attachment">View Island attachment (result)</a></p>
<p><a href="/luma-contributors/fn/island-attachment">View Island attachment (graph)</a></p>
<h3 id="gpuspatialcrossvalidation"><code>GPUSpatialCrossValidation</code></h3>
<p><a href="#spatial-cross-validation-contract">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUSpatialCrossValidation */}</p>
<p><a href="/luma-contributors/fn/spatial-cross-validation">View Spatial cross-validation (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-cross-validation">View Spatial cross-validation (graph)</a></p>
<h3 id="gpuspatialcrossvalidatedols"><code>GPUSpatialCrossValidatedOLS</code></h3>
<p><a href="#cross-validated-ols-contract">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUSpatialCrossValidatedOLS */}</p>
<p><a href="/luma-contributors/fn/spatial-cross-validated-ols">View Cross-validated regression (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-cross-validated-ols">View Cross-validated regression (graph)</a></p>
<h3 id="gpuspatialinteraction"><code>GPUSpatialInteraction</code></h3>
<p>Dense routes retain 4,096 pairs and 128 groups. Sparse doubly constrained balancing accepts explicit
pair tables, subject to device bindings and the command-node budget; incomplete balancing is
reported.</p>
<p>{/* lens:GPUSpatialInteraction */}</p>
<p><a href="/luma-contributors/fn/spatial-interaction">View Gravity model (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-interaction">View Gravity model (graph)</a></p>
<h2 id="recorded-reference-and-scaling-run">Recorded reference and scaling run</h2>
<p>The separate <code>statistics-blockcv.R</code> generator actually executes blockCV 4.0.1 <code>cv_spatial</code> with
explicit user polygons/predefined folds and <code>cv_buffer</code> with projected distances. The GPU design
is compared with both as a partition: every GPU fold must be one blockCV fold, with the same test
rows and the same training rows, whatever number the fold carries. Blocks are dealt to folds in a
seeded Philox order (see above), which is our explicit deterministic assignment rule;
this does not claim identity with blockCV's random balancing optimizer.</p>
<p>The checked-in <code>statistics-performance-baseline.json</code> records the Apple WebGPU run. Resident
median encode/submit/queue-completion times were:</p>
<table>
<thead>
<tr>
<th>Workload</th>
<th align="right">Rows</th>
<th align="right">Resident median</th>
<th align="right">Graph transient bytes</th>
</tr>
</thead>
<tbody>
<tr>
<td>Two-equation SUR</td>
<td align="right">64</td>
<td align="right">1.8 ms</td>
<td align="right">0</td>
</tr>
<tr>
<td>Two-equation SUR</td>
<td align="right">1,024</td>
<td align="right">4.8 ms</td>
<td align="right">0</td>
</tr>
<tr>
<td>Two-equation SUR</td>
<td align="right">16,384</td>
<td align="right">63.8 ms</td>
<td align="right">0</td>
</tr>
<tr>
<td>Three-candidate Poisson LOO search</td>
<td align="right">32</td>
<td align="right">2.5 ms</td>
<td align="right">1,928</td>
</tr>
<tr>
<td>Three-candidate Poisson LOO search</td>
<td align="right">128</td>
<td align="right">7.0 ms</td>
<td align="right">7,688</td>
</tr>
<tr>
<td>Three-candidate Poisson LOO search</td>
<td align="right">512</td>
<td align="right">17.5 ms</td>
<td align="right">30,728</td>
</tr>
</tbody>
</table>
<p>Caller-owned input/output buffers are counted separately in the fixture. Zero graph transients
for SUR does not mean zero GPU memory: it writes caller outputs and uses shader-local scratch.
Preparation includes allocation/upload and fixture creation. First execution includes deferred
pipeline work; cached resident measurements are not cold-driver performance. Compilation, readback,
input/output bytes and result certificates are retained with every observation.</p>
<h2 id="random-and-unit-effects-spatial-lag-maximum-likelihood">Random and unit-effects spatial lag maximum likelihood</h2>
<h3 id="gpuspatialpanellagmaximumlikelihood"><code>GPUSpatialPanelLagMaximumLikelihood</code></h3>
<p><code>GPUSpatialPanelLagMaximumLikelihood</code>: Auto selects tiled unit effects when entity eigenvalues are
supplied. Tiled fits support 1,024 entities and 16,777,216 total rows, subject to device bindings;
reference fits retain 32 entities and 32 periods.</p>
<p><code>GPUSpatialPanelLagMaximumLikelihood</code> fits <code>y = rho Wy + X beta + unitEffect + error</code>
on complete balanced panels in period-major order. The random-effects fit alternates analytic
variance-component shrinkage <code>phi</code> with an exact dense log-determinant profile search for <code>rho</code>;
unit effects use within-entity demeaning. The reference capacity is 2–32 entities, 2–32 periods and 1–7 predictors. With
<code>fitMode</code> selecting tiled unit effects and a supplied entity spectrum, the bound is 1,024 entities
and 16,777,216 total rows, subject to device bindings. Weights must be nonnegative, row-standardized, zero-diagonal CSR with sorted
unique neighbors and no islands. Missing observations invalidate the complete fit.</p>
<p>Both GPU routes and the CPU twin refuse incomplete weights: nonzero
<code>weights.status.overflow[0]</code> (final capacity loss) or
<code>weights.status.candidateOverflow[0]</code> (candidate loss) returns status 1 with NaN coefficients,
covariance, summary, fitted values and residuals. Clearing the input flags permits a subsequent
submission to fit normally; the two input flags retain their distinct meanings.
On both GPU routes and the CPU twin, the accessible retained CSR span is
<code>offsets[entityCount] - offsets[0]</code>; unused leading slots do not count as retained edges.
An available <code>requiredCount</code> must fit both edge capacity and this span, even when <code>count</code>
is supplied; a supplied <code>count</code> must equal that span. For offsets <code>[2,4,6,8]</code>, the span is
6: <code>count = requiredCount = 6</code> passes the count checks, while both set to 8 fail despite the
terminal offset being 8. Spare capacity cannot certify edges absent from the accessible CSR.
An over-capacity <code>count</code> also fails. These count
checks apply even when no overflow scalar is supplied and suppress dependent Hausman results.
Both count views must belong to the encoding graph and be disjoint from every fit and Hausman
output, as required for the overflow inputs.</p>
<p><code>CPUSpatialPanelLagMaximumLikelihoodOperation</code> uses the same <code>fitMode</code> and <code>eigenvalues</code> ports.
Auto selects the supplied spectrum only for unit effects; <code>reference</code> rejects a spectrum and
<code>tiled</code> requires one. Supply exactly one eigenvalue per entity: a length mismatch throws, while
a nonfinite value or an absolute value above float32(1.00001) returns status 1 and NaN outputs.
The CPU objective and determinant derivatives use the supplied spectrum; the caller must ensure
it belongs to the entity weights matrix. The pure <code>computeSpatialPanelLagMaximumLikelihoodOnCPU</code>
accepts the spectrum as <code>input.eigenvalues</code> and the mode as <code>options.fitMode</code>; with no spectrum
it evaluates the dense CSR determinant. GPU-specific size caps do not limit the CPU fit.
Explicit <code>maximumSearchIterations</code> and <code>maximumIterations</code> budgets bind the CPU fit: exhausting
a search budget with a rho bracket wider than <code>tolerance</code>, or an outer budget before convergence,
returns status 3 with the current coefficients, fitted values and residuals; covariance is withheld.
One golden-section step on <code>[-0.999, 0.999]</code> leaves a bracket about 1.23483 wide. When budgets are
explicit and the bracket meets tolerance, the CPU includes a retained interval endpoint and
applies the one-sided optimality test there. A converged constrained maximum is not budget
exhaustion. When budgets are
omitted, the CPU search continues to binary64 resolution and alternation continues to convergence
or a repeated state. Residual-square sums use compensated float64 accumulation so repeating
periods preserves the estimate and scales covariance by the inverse repetition count.</p>
<p>The contributor and both operation forms capture declared fit options, spectrum presence and
graph port/status maps by property read at construction, including inherited or non-enumerable
getters. Each getter is read once; changing its return value later cannot remove a loss flag.
Mutating the original props cannot change the declared spectrum dependency; the spectrum's
values are read anew on each execution. A graph spectrum-length error starts with the configured
operation ID; the standalone CPU function uses its own function name.</p>
<p>The fit runs on centered data: the pooled mean of each predictor and of the response is removed
before quasi-demeaning, so a predictor with a large mean (a year, an elevation, an income) costs
no precision. Only the intercept depends on the shift; it is mapped back as
<code>intercept + (1 - rho) mean(y) - slopes' mean(x)</code> and its covariance row and column are
transformed to match. Normal and information matrices are factored after diagonal equilibration,
and a Cholesky pivot of the unit-diagonal matrix below <code>1e-3</code> (the limit of
<code>GPUOrdinaryLeastSquares</code>) is status 2.
Unit effects factor the within design directly. The pooled initialization is used only by
random effects to initialize <code>phi</code>, in both GPU and CPU forms; collinear entity offsets cannot invalidate an identifiable
within design through that unused pooled solve.</p>
<p>An exact zero-RSS minimum at an admissible <code>rho</code> has no finite Gaussian maximum: a
nearby golden-section point with positive rounding-sized variance is not a successful fit.
Both GPU routes and both operation forms also run a sufficient original-input certificate.
It checks temporal differences against <code>X beta + rho W y</code> with exact integer products,
using 24 rounded slope/rho candidates from the fit.
For a single predictor, exact cross-products compare temporal differences of <code>y-rho Wy</code> with
those of <code>x</code> at each candidate rho (and at zero), independently of the fitted slope. A
non-dyadic slope such as <code>1/3</code> is detected both without and with spatial dependence.
A certified zero within variance returns status 2 with every floating output NaN;
dependent Hausman outputs are status 1/all NaN.
There is no variance threshold. The GPU certificate supports normal/zero operands with
at most a 168-bit span between triple-product exponents; unsupported operands yield no
certificate. Single-column cross-products use four factors and a 140-bit exponent-span
envelope; the separate original three-factor witnesses retain their 168-bit envelope.
The CPU uses BigInt and retains subnormals and larger spans. This is a
sufficient degeneracy check, not a complete symbolic rank test. The independent
<code>panel-lag-poles.oracle.py</code> uses Fraction arithmetic on 8-row copy, spatial-lag and weighted
fixtures, including a perturbation that must not be certified and affine copies.
Separately, if squared moments underflow to zero in float32, the GPU can reject before
publishing any floating diagnostic (status 2, all NaN). The CPU can retain a finite float64
likelihood while its variance rounds to zero on publication. This numerical refusal does
not certify a mathematical zero-variance pole; failed-fit diagnostics can differ by precision.</p>
<p>The concentrated variance is formed directly. With <code>e0</code>, <code>e1</code> the residuals of the quasi-demeaned
response and of its lag on the predictors, <code>rho0 = e0'e1 / e1'e1</code> and <code>r = e0 - rho0 e1</code> summed
per row, <code>u'u = S + e1'e1 (rho - rho*)^2</code>, two non-negative terms; the search and the published
<code>sigma2</code>, log-likelihood and covariance all use it. The former <code>e0'e0 - 2 rho e0'e1 + rho^2 e1'e1</code>
of three float32 sums is rounding once the model fits well. Measured on the test GPU against spreg
1.9.1 <code>Panel_FE_Lag</code> and <code>Panel_RE_Lag</code> (16 entities, 16 periods, <code>rho</code> 0.4, residual deviation
0.004): with <code>u'u</code> at 3e-5 of <code>e0'e0</code> the published <code>sigma2</code> was 1% to 2% off and is now within
1e-5; at 3e-7, 36% low and 96% high, now within 6.3e-5; at 3e-9 (eight scenes, both effects) it
was 10 to 241 times too large with status 0 in 9 of the 16 fits, negative with status 2 in one
and status 3 in six, and is now within 1.7e-3 with status 0 in all 16, where the float32 rounding
of the fitted values (0.6% of a residual per row) is what remains. The lag of the response is summed from differences rounded as written, with the
row sums of the float32 weights carried exactly.</p>
<p>During the <code>rho</code> search, both GPU routes remove the rho-independent log-variance constant and
evaluate small relative variance increments with a series. Otherwise float32 can round nearby
variances to the same value, so a narrow search bracket can still surround a biased estimate.
The published log-likelihood retains the full log variance and its existing constants.
After eight coarse golden steps, both GPU routes guide the remaining golden brackets by
the analytic derivative
<code>n (rho-rho*) / (S/(e1'e1)+(rho-rho*)^2) + T tr(W (I-rho W)^-1)</code>.
The reference route computes the trace with LU column solves; tiled unit effects use the
supplied spectrum. This avoids differences of rounded log determinants. The same explicit
step budget and bracket geometry apply; this is still a local bounded profile method.
CPU float64 profiling and GPU profiling can take different numbers of outer phi sweeps;
there is no one-sweep bound on their difference.</p>
<p>Entity effects survive the pooled centering. Each column is stored as its within deviation
(centered value less its entity mean) and its entity mean, and the quasi-demeaned value
<code>value - (1 - phi) mean</code> is formed as <code>deviation + phi mean</code>, whose terms do not cancel; the
normal equations of each step are the polynomial in <code>phi</code> of three moment sums taken once.
Both routes form within deviations with the shared split-center transform: scaled two-part
temporal sums preserve a large common level and isolated extreme observations, and the high
and low mean parts are subtracted separately. A time-invariant column therefore has exactly
zero deviation, including a non-power-of-two period count. A first-observation reference is
not used: with temporal values <code>[2^25,-2^25,1]</code> it would erase the final within value <code>2/3</code>.
The pooled-centered entity mean is carried separately for random effects.
The reference route reduces these moments in a fixed pairwise order; tiled unit effects use
the same order inside each tile and when merging tiles. Serial row sums could bias the slope
after rho was accurate by losing small predictor squares following larger ones. The 32-row
integer moment oracle in <code>panel-lag-pack</code> covers this loss in unit, random and tiled routes.
Formed as written, <code>(value - mean) - fitted</code> was regrouped by the shader compiler of the test GPU
as <code>value - (mean + fitted)</code>: with entity effects of +3000 and -3000 (16 entities, 16 periods,
unit effects, residual deviation 0.004) all 256 published residuals were multiples of the float32
step of 3000 and <code>rho</code> was 0.026 standard errors from spreg <code>Panel_FE_Lag</code>; an earlier fix
reached 0.002. A later Metal regression exposed a separate lag-packing loss (0.012 standard
errors): forming <code>Wy</code> on large entity levels before demeaning erased small spatial variation.
The reference pack now forms <code>W</code> times the within response, then stores lagged entity means
separately. This uses the exact commutation of temporal demeaning with fixed entity weights.
The 8-row <code>panel-lag-pack</code> oracle covers every fit output and exact half-step lag preservation,
with shifted/rescaled copies. Float32 entity means can still leave constant residual offsets;
the pack no longer rounds the within lag to the step of the large entity effect.</p>
<p><code>effects</code> defaults to <code>random</code>. <code>maximumIterations</code> (1–128, default 64) bounds outer sweeps;
<code>maximumSearchIterations</code> (1–64, default 32) bounds each golden-section search. <code>tolerance</code>
(default 1e-5) controls phi change and final rho bracket width; the change of phi is held against
it as an absolute change for a phi of 0.01 or more and in proportion to <code>phi / 0.01</code> below. Rho is
restricted to [-.999,.999], and random phi to [1e-8,1]. Boundary summary bit 1 flags rho near
either endpoint; bit 2 flags random phi at either endpoint; bit 4 (with bit 2 and status 3) flags
a phi whose estimate is below 1e-8 and was held there: the published numbers are then those of
the constrained problem, not the maximum, and there is no covariance. Unit phi is exactly zero
and sets neither bit. The lower limit was 1e-5 and was reported as status 0 with bit 2 only:
entity effects of +3000 and -3000 with residuals of 0.004 (spreg <code>Panel_RE_Lag</code> phi 2.5e-7) came
out with <code>sigma2</code> 105 times spreg's and <code>rho</code> 3.5 standard errors off; that fit is now status 0
with phi within 0.2% of spreg, <code>rho</code> within 0.009 standard errors, the intercept within 0.2 and
<code>sigma2</code> within 1.1% (the float32 entity means). float32 data cannot carry residuals much below
1e-6 of an entity effect, so with 16 periods phi stays above about 1e-8 on data the kernel can
resolve (effects of 16,000,000 with residuals of 0.5: spreg phi 9.1e-9, status 3).</p>
<p><code>fitted</code> is the quasi-demeaned response at the published phi less the residual
(<code>fitted + residuals = y - (1 - phi) mean_i(y)</code>). A phi inside the tolerance of the alternation
but <code>d</code> away from spreg's moves <code>fitted</code> by <code>d</code> times the entity mean of the response and leaves
<code>residuals</code> alone: with a response mean of 10,000 and residuals of 0.004, a phi within 4.5e-7 of
spreg's gives fitted values 1.2 residual deviations from spreg's.</p>
<p>With <code>p = predictorCount + 1</code>, output shapes are: <code>coefficients[p+2]</code> (intercept, slopes, rho,
phi), <code>covariance[(p+1)²]</code>, <code>summary[6]</code>, <code>status[1]</code>, and observation-sized <code>fitted</code>/<code>residuals</code>.
Unit intercept and its covariance row/column are NaN. Covariance matches spreg's conditional
<code>varb</code> expected-information block for beta/rho, excluding phi and innovation variance.
Summary is <code>[sigma2, reportedLogLikelihood, sweeps, phiChange, rhoBracketWidth, boundaryBits]</code>.
The log likelihood deliberately follows spreg 1.8.3 reporting: unit effects retain its additional
<code>-NT/2 * log(NT)</code> normalization; comparing random and unit reported values as a likelihood-ratio
test is inappropriate. Fitted values and innovations use the quasi-demeaned response convention.</p>
<p>Fit status is 0 converged, 1 invalid/incomplete inputs, 2 singular or nonpositive/nonfinite
innovation variance, and 3 iteration/search exhaustion. Exhaustion exposes provisional estimates
and diagnostics but NaN covariance. Other failures never publish completed inference.
On a singular conditional design, status 2 can retain initial or pooled coefficients and
summary values as failure diagnostics, while covariance, fitted values and residuals are NaN.
Those diagnostic values are not ML estimates and can differ between CPU and GPU initialization.
The all-floating-outputs-NaN requirement above applies to certified exact poles, not every
status-2 path. Check fit status before interpreting coefficients or variance.</p>
<p>Optional <code>hausman: {tests, status}</code> additionally fits unit effects and compares slopes/rho using
spreg's <code>RE.varb - FE.varb</code> convention. <code>tests[3]</code> is <code>[statistic, df, p]</code>. The compatibility df
is <code>predictorCount + 2</code> (spreg's <code>RE.k</code>, including intercept and rho), <strong>not</strong> the contrast rank
<code>predictorCount + 1</code>. Status is 0 valid, 1 unsuccessful constituent fit, or 2 non-positive-definite
covariance difference/nonfinite comparison; invalid comparisons return NaNs. This explicitly
rejects negative Hausman statistics instead of interpreting them as chi-square inference.</p>
<p>The pinned <code>statistics-advanced.py</code> generator executes spreg 1.8.3 <code>Panel_RE_Lag</code>, <code>Panel_FE_Lag</code>
and <code>panel_Hausman</code>, and mgwr 2.2.1 full response-smoother inference. Native tests compare panel
estimates, conditional covariance, innovations, reported likelihood and valid/invalid Hausman cases,
and exercise missing data, singular within-design, zero variance and both iteration budgets.</p>
<p>{/* lens:GPUSpatialPanelLagMaximumLikelihood */}</p>
<p><a href="/luma-contributors/fn/spatial-panel-lag-ml">View Spatial panel lag (ML) (result)</a></p>
<p><a href="/luma-contributors/fn/spatial-panel-lag-ml">View Spatial panel lag (ML) (graph)</a></p>`};export{e as default};