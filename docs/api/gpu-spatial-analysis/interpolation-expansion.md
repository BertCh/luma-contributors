# Interpolation and simulation

<a id="bounded-gpu-interpolation-and-simulation"></a>

These contributors keep observations, fitting, prediction and simulation on the GPU. All graph views are packed, caller-owned, and belong to the target graph. Capacities specialize a graph. `GPULocalKriging` reads covariance parameters from a runtime buffer or prepares them from a [resident fit](#extended-co-kriging-and-resident-fits). Input buffer contents can change between encodings. Outputs must have distinct buffers and must not alias inputs. Coordinates are native planar coordinates; project longitude/latitude before using these APIs.

The [global kriging port contract](#gpuglobalkriging-indexed-global-covariance-kriging) allows
disjoint output views to share a buffer across publication passes.

Constructors capture compile-time options, including nested covariance, loading arrays, contexts and output routing. Mutating the original options after construction does not change graph declaration. Graph views retain their identity and buffer contents remain live; use runtime parameter buffers or the documented setters for per-frame updates. The graph operation forms also capture options before deferred lowering.

| Contributor | Contract | Explicit capacity |
| --- | --- | --- |
| `GPUVariogramModelFit` | Spherical, exponential, Gaussian and Matérn 3/2 and 5/2 empirical-bin fitting, pair/unweighted/Cressie weights | 5 model candidates, 3–1024 ladder points, 0–64 refinement iterations |
| `addRegressionKrigingRecipe` | OLS trend with a fitted variogram and local simple kriging of the training residuals | 1–15 predictors, 1–512 lag bins and 1–32 neighbors |
| `GPULocalKriging` | Simple, ordinary, universal/custom drift, external drift and multivariate LMC co-kriging with spherical, exponential, Gaussian or Matérn (smoothness 1/2, 3/2, 5/2) covariance. Extended co-kriging can use a resident fit. | 32 private or 48 tiled neighbors, 8 drift columns and 64 weighted quadrature points. Standard co-kriging supports 2–4 variables and 1–4 PSD structures. Extended co-kriging supports 2–8 variables and 1–8 PSD structures. |
| `GPUSpaceTimeKriging` | Local simple or ordinary space-time kriging, five covariance families, metric/octant/staged neighbor search, per-frame parameters | 32 retained neighbors, 8 per octant, 64 staged candidates; O(queries · samples) scan |
| `GPULocalRBF` | Eight SciPy kernels, scalar/per-sample smoothing, resident fixed-width or CSR neighborhoods | 32 nearest observations, polynomial degree −1 through 2 subject to kernel constraints |
| `GPUGlobalRBF` | One planar radial-basis fit with Gaussian, inverse multiquadric or inverse quadratic kernels and optional smoothing | 1024 allocated observations and 128 PCG iterations |
| `GPUGlobalKriging` | Indexed planar spherical covariance kriging with separate observation error and a supplied or fitted constant mean | 2,048 samples, 4,096 queries, 131,072 directed candidates per relation and 128 PCG iterations per solve |
| `GPUConditionalGaussianSimulation` | Exact joint conditional Gaussian realizations with known mean | 4096 observation and query rows combined; dense factor and realization batch must fit device storage bindings |
| `GPUNaturalNeighbor` | Sibson stolen-Voronoi-area interpolation | 64 local sites and 64 polygon vertices; indexed Delaunay cavities over up to 2²⁴ sites |
| `GPUTINGrid` | Barycentric gridding over live planar Delaunay triangles with a hull validity mask | 1,048,576 point rows, 65,536 triangle slots and 4,194,304 raster cells, subject to device binding limits |

`GPUVariogramModelFit` is exported from `@luma-contributors/analysis/dataframe-analysis`; the prediction contributors are exported from `@luma-contributors/analysis/gpu-spatial-analysis`. Capacities are explicit and audited against core WebGPU binding and shader-memory limits. Indexed natural-neighbor interpolation consumes resident Delaunay topology and containing-triangle seeds; it does not silently construct a CPU index.

## Resident variogram fitting

Provide equal-length `distances: float32`, `semivariances: float32`, and `pairCounts: uint32` graph views. Outputs contain one row per requested model, in the same order:

- `parameters: float32x4`: nugget, partial sill, effective range, weighted squared residual.
- `diagnostics: float32x4`: usable bin count, unweighted squared residual, Gaussian residual AIC with three parameters, final log-range bracket width.
- `status: uint32`: 0 interior converged fit, 1 insufficient usable bins, 2 nonfinite fit, 3 boundary optimum or exhausted refinement.

The range search uses `[minimumLag / 10, maximumLag * 3]`. Every fixed range solves nonnegative nugget/sill least squares, comparing both boundary fits. Cressie weighting starts from pair weights and refits three times with `pairCount / fittedSemivariance²`; the f32 denominator floor is `1e-20`. Invalid/nonpositive lag or empty bins are skipped. At least two distinct positive lags are needed. AIC compares the same empirical bins and is an unweighted residual diagnostic, not a spatial likelihood. Status 3 returns a candidate without claiming an identified interior range. The existing `fitVariogramModel` remains an explicitly CPU-side helper. Request final-pass diagnostics explicitly:

```ts
import {fitVariogramModelWithDiagnostics} from '@luma-contributors/analysis/dataframe-analysis';

const fit = fitVariogramModelWithDiagnostics({
  distances: [1, 2, 3], semivariances: [0.2, 0.5, 0.7], pairCounts: [10, 10, 10]
}, {model: 'exponential'});
// fit.model is the candidate; convergence requires an interior, sufficiently narrow bracket.
const converged = !fit.atBoundary && fit.logRangeBracket <= 1e-5;
```

`fitVariogramModelWithDiagnostics` returns `model`, `logRangeBracket`, `atBoundary` and
`converged`. These diagnostics describe the final weighting pass.

Explicit `rangeSteps` (3–1024) and `maximumIterations` (0–64) bind the GPU contributor, both
operation forms and the CPU helpers for every weighting pass. The ladder defaults to 200 points;
omitted refinement budgets retain GPU 32 and CPU 60 steps. Zero performs no refinement steps,
while still evaluating the ladder and the initial two interior candidates. Both operation forms
publish the actual final log-range bracket and status 3 for an endpoint ladder optimum or a bracket
wider than `1e-5`; finite candidates remain available. GPU can stop once the bracket is at most
`1e-5`, while CPU uses float64 refinements up to its budget.

Range candidates execute in parallel. Refinement uses one 64-lane workgroup per model to reduce bin statistics and residuals, with ordered golden-section steps and Cressie rounds. Floating accumulation order differs from the CPU helper and the earlier serial refinement; compare numerical tolerances and statuses rather than bit identity. The refinement adds fixed workgroup storage without increasing the candidate-search buffer or combining input batches.

## `addRegressionKrigingRecipe`

{/* lens:addRegressionKrigingRecipe */}

Import `addRegressionKrigingRecipe` from `@luma-contributors/analysis/gpu-spatial-analysis`. It fits
ordinary least squares with an intercept, fits a variogram of the training residuals and adds a
local simple-kriging correction with residual mean zero to each query's trend prediction. The
reported variance is latent residual point prediction error variance in squared response units.
It treats the fitted coefficients and covariance as fixed and excludes uncertainty from estimating
either of them.

The point-kriging contributors use `positions`, `observations`, `queries`, `covariance`
and `output.values`. Indicator and regression kriging take one float32 observation per
sample. Global kriging takes two words per sample, the value and its observation-error
variance. Local kriging uses four observation words with variable and validity fields and
takes query-major `supports` to cover both individual points and weighted quadrature.
A TIN uses triangle geometry and evaluates cell centers on an affine grid.

Supply packed `float32x2` `positions` and `queries` in the same distance-compatible planar frame.
Supply `predictors` and `queryPredictors` as row-major `float32` views in the same column order,
with no intercept column, and `observations` as one `float32` per sample. A zero in the optional
`uint32` `mask` or a nonfinite sample position, predictor or response excludes that sample.
Query rows use the fitted OLS centers and contribute no training observations. Supply 1–15
predictors, at least `predictorCount + 2` declared samples and at least one query. Combined
row count must be below 2²⁴, with lower limits possible from device storage bindings and
the child stages.

### Parameters

Pack the resident `covariance` fitting settings with the
[`GPUVariogram` parameter packer](../gpu-dataframe-analysis.md#gpuvariogram-parameters).
Its bounds and cutoff select calibration pairs. The local solve retains the nearest usable
residuals from all samples, including samples outside the calibration window. Lag distances
and covariance ranges use the coordinate unit.

| Prop | Values and default |
| --- | --- |
| `gridSize` | Required empirical grid capacity as `[columns, rows]`. |
| `lagCount` | Required 1–512 omnidirectional Matheron bins. |
| `model` | One of `'spherical'`, `'exponential'`, `'gaussian'`, `'matern-3/2'` or `'matern-5/2'`. Defaults to `'spherical'`. |
| `weighting` | `'pairs'`, `'none'` or `'cressie'` for the model fit. Defaults to `'pairs'`. |
| `rangeSteps` | 3–1024 candidate effective ranges. Defaults to 200. |
| `maximumIterations` | 0–64 refinement iterations per fitting round. Defaults to 32. |
| `neighborCount` | 1–32 retained samples per query. Defaults to 16. |

### Outputs and diagnostics

On each submission, `output.values` and `output.variance` write one `float32` per query.
The `uint32` `output.validity` is 1 for finite predictions with finite nonnegative variance
and 0 on failure, when both floats are NaN. Extra destination rows stay untouched.
For a usable query at a noiseless sample site with exactly matching packed predictors, the
recipe can publish the sample response with zero variance. It requires a unique eligible site
row or a one-neighbor solve, which breaks coincident ties by lowest sample row. A failed model
handoff or solve still invalidates that query.

The optional `output.fittedVariogram` receives the raw fitter row
`[nugget, partialSill, effectiveRange, weightedResidual]`. The optional `output.status.code`
receives `GPU_REGRESSION_KRIGING_STATUS`. Code 0 accepts the covariance or a zero residual process,
1 indicates OLS failure, 2 indicates empirical overflow and 3 indicates an unusable covariance.
The handoff accepts raw fit code 3 (boundary or refinement budget) when the result supplies a
finite model with normal positive float32 total sill and a finite positive range. The raw OLS
and fit codes, the empirical overflow flag and the residual-model code and approximation flag
remain available in `result.status.stages`.

After a successful OLS fit and empirical accumulation, exactly zero stored residuals select the
zero residual process. If the covariance is unusable and there is one predictor, the recipe can
also certify that all included original predictor and response pairs lie on the exact line
defined by two distinct predictors. This
roundoff path requires normal or zero float32 inputs within the integer orientation predicate's
200-bit exponent span. It sets the residual-model stage's `status.approximation` when it drops
nonzero stored residuals. With multiple predictors the zero-process path requires exactly zero
stored residuals. A usable positive covariance takes precedence over the roundoff fallback.

Use graph views disjoint from input buffers. The fitted variogram and handoff code require
separate physical buffers. The handoff code also needs a separate buffer from each final
prediction, variance and validity view. Intermediate views and diagnostics without a caller
destination are graph-owned. Rewrite input view contents between submissions. Shape, spatial
context and fitting or neighborhood option changes require a new graph.

The Meuse fixture reuses the showcase extract collected by Ruud van Rijn and Mathieu Rikken
and compiled by Edzer Pebesma.

## Kriging modes and support

The construction option `solver` defaults to `'private'` for up to 32 neighbors. Use `'tiled'`
for up to 48 neighbors. The tiled route uses one workgroup per query and reuses one pipeline
across query batches. The largest system with 48 neighbors and eight drift columns uses
13,024 workgroup bytes, including per-variable rounding. It allows up to eight effective
storage bindings, including the covariance parameters unless packed with the observations.
Both solvers use the same symmetric scaling and pivot tests. Tiled elimination applies row
swaps and updates to the RHS in workgroup memory, so floating-point results can differ in
their last digits. Output shapes, candidate ordering and per-query diagnostics apply to both.

Supply sample `positions: float32x2` and `observations: float32x4` rows `[value, measurementErrorVariance, variableIndex, validity]`. Float validity includes an observation exactly when `validity > 0`: zero, negative values and NaN omit it. This is distinct from integer masks used by raster IDW/kriging, where any nonzero integer includes a sample. Nonfinite positions/value/error, negative errors, or missing sample drift are omitted. A query with no usable neighbors is invalid. `supports` stores query-major quadrature points. `float32x2` uses equal weights; `float32x4` stores `[x, y, weight, reserved]`. Nonnegative weights are normalized per query; negative, nonfinite, or zero-total weights invalidate that query. `supportCount` defaults to one and is at most 64.

By default, neighborhoods use distance from the weighted support centroid, breaking equal-distance
ties by original row order. The grid and solve compute the centroid as float32 sums of
`point * weight` divided by the accumulated weight, without rescaling. Weighted coordinates
or weight totals outside the normal float32 range can move or lose the centroid. The
finite-radius rule below covers coincident support points with a finite centroid.

Candidates come from caller `neighborhoods` (fixed rows or CSR) when supplied. Otherwise `sampleIndex` (compile-time) chooses: `'brute-force'` scans every sample from each query (rejected above `GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK`, 2³² sample-query tests); `'grid'` writes the support centroids and a mask of the usable samples, then a `GPUNeighborSearch` kNN grid lists the `neighborCount + max(neighborCount, 8)` nearest usable samples by float32 `dx² + dy²`, ordinarily around each centroid. The kernel ranks the candidates exactly as the scan does, by `distance()` with ties to the lower row; when a query's candidate list is full and its farthest candidate is within 1e-6 (relative) of the retained boundary, a tie may continue past the list and that query rescans every sample, so the grid keeps exactly the scan's neighbors even on float32 near-ties. If the raw sample extent would overflow float32, the solver also scans every sample. Queries run in chunks whose candidate rows, together with a copy of the sample positions, fit one storage binding; the grid kernel therefore binds as many storage buffers as the scan. With the default `'auto'`, the constructor first checks whether there are at most `GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT` (4,096) samples and at most 2³² sample-query tests. When both conditions hold it scans. Otherwise it selects the grid if there is at least one sample and one query, the sorted targets fit the device’s storage binding limit at 12 bytes per sample, and a separate binding can hold the packed sample positions plus at least one query’s candidate rows. If the grid fails those checks, `'auto'` falls back to a scan and rejects total sample-query work above 2³². An explicit `'grid'` requires at least one sample and one query and checks the grid’s storage bindings when its nodes are built. Every choice retains the same neighbors in the same order, so results do not depend on it. Optional `spatialContext` declares the coordinate space; only native planar coordinates are accepted.

`searchRadius` is measured in native coordinate units. A finite value must round to a positive
finite float32. For a single positive-weight quadrature point, or several positive-weight points
at the same represented coordinates, the finite-radius solve compares admission at the weighted
centroid and at the common position when the centroid is finite and the two centers differ.
If any usable candidate changes admission, the solve uses the common position for the entire
query's radius checks, distance ordering and built-in affine drift. If admissions agree, the
weighted centroid remains the center for ordering and drift. At `Math.fround(0.7)`, a support
with weight 13 or coincident supports with weights 3 and 4 can retain an exact sample with a
radius of `1e-8` even when the weighted centroid rounds one float32 step away. The coincidence
check excludes finite zero-weight rows. Malformed rows still invalidate the query. The covariance
uses the original quadrature points and normalized weights, and caller-supplied drift still uses
the supplied values.

For these coincident supports with a finite centroid, a radius below `2^-62` after rounding to
float32 uses scaled planar distance comparisons for admission and ordering. Exact coordinate
matches have zero separation. Scaling keeps nonzero subnormal separations distinct from exact
matches. Float32 weighted-centroid range and covariance limits still apply.

For coincident supports with a finite search radius, the grid finds candidates around the common
position. When admission has yet to differ and the centers differ, a full list must certify
clearance beyond the radius plus a bound on the center displacement. Otherwise, an omitted sample
can change admission even outside the retained neighbors. The solver rescans ambiguous queries
and full lists at the scaled comparison radii. A wide radius over tightly clustered samples can
require an exhaustive pass, and a change of center can require a second ranking pass.

| Mode | Mean/design contract |
| --- | --- |
| `simple` | Known scalar `means[0]`, default zero; solves the covariance system without an unbiasedness constraint. |
| `ordinary` | Unknown constant mean with one unbiasedness constraint. |
| `universal` | Defaults to an unknown affine trend `[1, x, y]` with locally centered/scaled coordinates. Supplying `sampleDrift` and `queryDrift` selects an arbitrary caller-defined design with 1–8 columns; rank-deficient designs fail explicitly. |
| `external-drift` | Caller supplies 1–8 columns in `sampleDrift` and support-averaged `queryDrift`. Flat `float32` stores row-major `driftCount` columns; `float32x4` remains available for up to 4 columns. Include an intercept explicitly. The caller computes support-averaged drift using the same quadrature weights; missing query drift invalidates prediction. |
| `co-kriging` | Select `targetVariable`. `layout: 'standard'` supports 2–4 variables and 1–4 structures. `layout: 'extended'` supports 2–8 variables and 1–8 structures. `coKrigingMean: 'known'` uses supplied means. `'ordinary'` imposes a separate unknown intercept per variable. `coregionalizationModels` supplies each structure's covariance and square row-major loading factors, so `C_ab(h)=Σ_s (L_s L_sᵀ)_ab C_s(h)` is PSD. The original 2×2 `coregionalization` shortcut remains supported. With `'ordinary'`, each absent secondary variable drops out of the local system. The system needs at least as many retained samples as kept constraints, so one target sample alone predicts its value. Without a target sample, the query reports status 1 when it retains fewer samples than kept constraints and status 2 otherwise. |

Supplied covariance values use the layout from `getGPULocalKrigingParameterValues`. Pass a caller-owned `parameters` view and write its `GPUParameterBuffer` between frames, or keep the convenience `covariance`, `coregionalization` and `coregionalizationModels` props as initial values and call `setCovariance(settings)` to change them. Model family, nugget, sill, range and loadings change without recompiling; variable and structure counts stay fixed. Submit preceding encodings before updating parameters. Each compiled graph owns its convenience parameter upload buffer and releases it on destruction; the contributor needs no separate cleanup. On devices where adding the runtime buffer would exceed the storage-binding limit, the convenience path appends parameters to a transient copy of the observation table, preserving the existing drift/weights configurations. That copy must fit one storage binding. Initialized zero-loading co-kriging models use normalization scale 1, keeping zero process variance distinct from an unwritten parameter buffer. With known means and positive observation error, such a model predicts the target mean with latent variance zero; an unwritten all-zero buffer still reports status 1.

The local kriging, RBF, space-time kriging and Vecchia kernels use the analysis-core LU factorization and substitution. The prediction adapter retains four sequential symmetric Ruiz passes and the existing pivot thresholds, so conditioning remains comparable to earlier results within float32 tolerance.

Each covariance structure has a supplied spherical/exponential/Gaussian/Matérn effective range and partial sill. `model: 'matern'` needs `smoothness` 1/2, 3/2 or 5/2 and uses the closed form with the argument `a = factor * h / range`, where `factor` is 3 at 1/2 (the exponential model), 4.749031386012701 at 3/2 and 5.924462618951797 at 5/2, so the correlation at `h = range` is `exp(-3)`, like the exponential and Gaussian models. For `a < 0.1` the correlation is evaluated by a Taylor series, because the f32 product `(1 + a) exp(-a)` can round above 1 and blurs the small `1 - correlation` that separates near-duplicate rows. To use GSTools `Matern`, set `len_scale = sqrt(nu) * range / factor`. Process nugget applies at coincident positions. Measurement error is added only to observation covariance diagonals; it is never added to latent prediction variance. Positive errors smooth sample hits. After a successful known-mean solve with one retained neighbor, a noiseless target observation with solved weight one at the only positive-weight support point returns the observed value directly. When the known mean is more than 2¹⁶ times larger in magnitude than the coincident observation, where centering can erase the observation, this also applies with additional retained neighbors and when several positive-weight support points all coincide with it. Duplicate observations with zero error can make the conditioning matrix singular and are reported; this API never silently adds jitter or merges them.

For block prediction, sample-to-block covariance sums weighted support covariances, and block variance uses the double weighted sum over every support pair. This includes the process-nugget contribution of repeated quadrature sites. The quadrature count is explicit provenance; it is a discrete weighted approximation to the intended support, not an exact polygon integral.

`output.values: float32x4` is `[prediction, latent variance, pivot ratio, retained neighbor count]`. `status` is 0 on success, 1 for missing/invalid data and 2 for deficient rank or unreliable variance. A query with no usable sample in its neighbourhood is status 1 with NaN by default (`emptyNeighborhood: 'insufficient'`). With `emptyNeighborhood: 'prior'` (compile-time, mode `simple` only, since only a known mean has a prior prediction) it reports status 0 with the known mean, the prior point or block variance, pivot ratio 1 and retained count 0, the simple kriging predictor of an empty neighbourhood; `GPUVecchiaLogLikelihood` uses it for sites whose conditioning rows are all excluded. Decreasing CSR offsets or offsets beyond the logical neighbor view produce status 1 with a NaN prediction and variance, including when the prior policy is enabled. Optional `weights` contains query-major neighbor weights in `(distance, row)` order, padded with zeros to `neighborCount`. Partial-pivot elimination of the equilibrated system rejects pivots below `1e-6` of the initial matrix scale and pivot ratios below `KRIGING_PIVOT_RATIO_TOLERANCE` (`1e-4`, the limit `GPUKriging` uses, measured at 5% weight error for a ratio of 3e-5; `GPULocalKriging` and `GPULocalRBF` used `1e-5` before and accepted such systems with status 0, now status 2); normalized negative variance within `1e-4` of the prior variance is clamped to zero. Outputs at failed queries contain NaN predictions. Weights are only valid with successful status. These f32 conditioning guards deliberately reject some solvable f64 systems.

### Reusing resident search neighborhoods

Both `GPULocalKriging` and `GPULocalRBF` accept `neighborhoodWeights: {offsets, neighbors, status?}`.
Pass the resident search output intact so producer `overflow` and `candidateOverflow` remain live:

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPULocalKriging, type GPULocalKrigingProps, type GPUNeighborSearch
} from '@luma-contributors/analysis/gpu-spatial-analysis';
declare const graph: GPUCommandGraph<void>;
declare const device: Device;
declare const positions: NonNullable<NonNullable<GPULocalKrigingProps>['positions']>;
declare const observations: NonNullable<NonNullable<GPULocalKrigingProps>['observations']>;
declare const queries: NonNullable<NonNullable<GPULocalKrigingProps>['supports']>;
declare const predictions: NonNullable<NonNullable<NonNullable<GPULocalKrigingProps>['output']>['values']>;
declare const predictionStatus: NonNullable<NonNullable<NonNullable<GPULocalKrigingProps>['output']>['status']>;
declare const search: GPUNeighborSearch;

const predictor = new GPULocalKriging({
  positions, observations, supports: queries, mode: 'ordinary',
  covariance: {model: 'exponential', range: 100, sill: 1},
  neighborCount: 16,
  neighborhoodWeights: search.outputWeights,
  output: {values: predictions, status: predictionStatus}
});
```

`offsets` is packed uint32 with query count + 1 rows; `neighbors` contains uint32 sample-row indices.
Optional `status.overflow` and `status.candidateOverflow` are uint32 scalars. `GPULocalKriging`
and `GPULocalRBF` both reject a supplied `complete` view at construction in
`neighborhoodWeights.status` or `neighborhoodStatus`, even when `candidateOverflow` is also supplied.
Use a neighborhood producer that reports loss through the supported flags. A nonzero producer
loss suppresses predictions to NaN, clears optional weights and writes query status **3**. This is
separate from status 1 (invalid/insufficient data) and status 2 (singular/unreliable solve).
Choosing a smaller complete neighborhood intentionally still reports numerical success. When the
producer recovers on a later frame, the same graph writes ordinary predictions again.
The legacy `neighborhoods`/`neighborhoodOffsets` spelling remains supported; attach
`neighborhoodStatus: search.outputWeights.status` to preserve loss on that route. If the legacy
and wrapper views are both supplied, their identities must agree. Tail rows beyond the query
count are unspecified. `decodeGPULocalKrigingStatus` and `decodeGPULocalRBFStatus` decode one query
word from uint32 or byte readback, including an optional row argument.

Covariance packers publish only their selected record prefix, preserving following arena records.
A rejected update leaves the entire destination unchanged. Co-kriging requires each float32
`L Lᵀ` coefficient and normalization scale to be finite; zero-loading covariances remain legal.

### Extended co-kriging and resident fits

Set `mode: 'co-kriging'` and `layout: 'extended'` for up to eight variables and eight
structures. Ordinary co-kriging can use up to eight mean constraints. Both solvers accept
up to 64 quadrature points per support. The default private solve accepts 32 neighbors and
reads extended coefficients from storage. The tiled solve accepts 48 neighbors.

For a supplied model, pass `coregionalizationModels` with the covariance and square loading
factors for each structure, or write a `parameters` view using
`getGPULocalKrigingParameterValues({layout: 'extended', variableCount, coregionalizationModels})`.
With a caller-owned packed view, set `variableCount` and `covarianceStructureCount` to match
its shape. With convenience models, `setCovariance` updates values between submissions and
preserves the layout and counts. Each extended structure requires a positive finite float32
range and a positive finite float32 sum of nugget and sill. The convenience packer rejects
violations. The extended packed reader reports status 1 for an unusable range, an unusable
total sill or a fractional model code. Keep total sill representable in float32 for standard
models as well.

For a [resident GPU fit](../dataframe-analysis/coregionalization-fit.md#extended-layout), add the
fit before the predictor in the same command graph and pass `coregionalizationFit: fit.props`
as the sole covariance source. The predictor takes its counts from the fit unless explicitly
set, in which case they must agree. One GPU command per submission reads the fit's
`[tolerance, modelCode, nugget, sill, range, …]` parameter prefix and fitted matrices packed by
structure and row. It prepares a prediction parameter block shared by all query chunks. The
binding layout may require a second command to pack observations with the parameters. All
buffers remain subject to device binding limits.

Prediction uses fits with `validity = 1`, `converged = 1` and `iterationLimitReached = 0`.
An invalid, unconverged or exhausted fit gives status 1, NaN prediction and variance, and zero
weights. An unreliable local solve gives status 2. Candidate loss still takes precedence with
status 3. Fit and prediction can replay with updated buffer contents.

The standard layout retains its parameter offsets and default private solver. The extended
layout uses the same offset formulas. At eight variables and eight structures the fit uses
33 parameter words and 512 matrix words. Prediction uses a four-word header, 32 structure words
and 512 coefficient words.

### `GPULocalKrigingOperation`

Import `GPULocalKrigingOperation` from `@luma-contributors/analysis/gpu-spatial-analysis`.
Name the packed graph values for `positions` (`float32x2`), `observations` (`float32x4`) and
`supports` (`float32x2` or `float32x4`). Set `queryCount` to declare the output row count and
provide exactly `queryCount * supportCount` support rows. Each named value resolves to one
packed chunk. Optional named inputs include `parameters`, drift views and candidate views.
For resident CSR candidates, name `neighborhoods` and `neighborhoodOffsets` and optionally
`neighborhoodStatus.overflow` and `neighborhoodStatus.candidateOverflow`. A supplied
`neighborhoodStatus.complete` graph name is rejected at construction.

Name `output.values` for `queryCount` `float32x4` rows carrying prediction, latent variance,
pivot ratio and retained neighbor count. Name `output.status` for one `uint32` code per query.
Optional `output.weights` uses `queryCount * neighborCount` `float32` rows in query-major
order, with neighbors ranked by distance and source row.

To compose GPU graph forms, pass the `CoregionalizationFitOperationProps` object as the
predictor's `coregionalizationFit` and set the predictor's `layout: 'extended'`. Add the fit
operation before the prediction operation. Destroy the compiled graph before destroying its
operations.

### Conditioning of smooth covariances

The pivot-ratio limit above is the only conditioning rule. No nugget floor is applied; a Matérn 3/2, 5/2 or Gaussian system with a small or zero nugget either passes the limit or reports status 2 with its pivot ratio in `values.z`. A floor was not added because it would silently change the requested model at every query, while this API never adds jitter, and it would change existing Gaussian results; the 1e-3-of-sill floor that the float32 Vecchia experiment recommends concerns the likelihood, not the prediction solve. Measured once on headless Chromium WebGPU over random 16- and 32-point neighborhoods (sill 1, range 0.6 of the scene), every system accepted at nugget 0 predicted within 1.6e-3 of the double-precision solve and within 2.5e-5 in variance; Matérn 3/2 and 5/2 systems had prediction errors of at most 1.4e-5 and 1.5e-4, and status 2 occurred for Gaussian and for one Matérn 5/2 query. Treat status 2 as a failed site in a likelihood or cross-validation sweep; do not skip it.

## Space-time kriging

`GPUSpaceTimeKriging` takes sample `positions` with relative float32 `times`, the observation rows of `GPULocalKriging`, query `queries` with `queryTimes`, and a per-frame `parameters` buffer from `getGPUSpaceTimeKrigingParameterValues`. `temporalContext` declares the time columns and is resolved with `float32-relative` (the output context of `GPUTimeWordsRelative`); `queryTemporalContext` defaults to it and must have the same unit and epoch, checked by `assertCompatibleGPUTemporalContexts`. Compile-time: the sample and query counts, the mode (`simple` or `ordinary`), `neighborCount`, and `neighborSearch` with its capacities. Everything in the buffer, including the model, changes without a recompile.

Covariance models (`SpaceTimeVariogramModel`) use the gstat 2.1-6 `vgmST` definitions, with `h` the spatial lag and `u` the time lag:

| Model | Covariance |
| --- | --- |
| `separable` | `sill · cs(h) · ct(u)`, on structures standardized to nugget + sill = 1 |
| `product-sum` | `k Cs(h) Ct(u) + Cs(h) + Ct(u)` |
| `metric` | `Cj(sqrt(h² + (anisotropy · u)²))` |
| `sum-metric` | `Cs(h) + Ct(u) + Cj(sqrt(h² + (anisotropy · u)²))` |
| `gneiting` | `sill ψ^-τ exp(-c h^(2γ) ψ^(-βγ)) + nugget at (0,0)`, `ψ = a u^(2α) + 1`, `c = 3 / spatialRange^(2γ)`, `a = (exp(3/τ) - 1) / temporalRange^(2α)`, with `β ∈ [0,1]`, `τ ≥ β` |

Each structure has the families and effective-range convention of the spatial model, and a nugget that applies at its own zero lag: `Cs` at `h = 0`, `Ct` at `u = 0`, `Cj` at zero joint lag. `anisotropy` is spatial units per unit of time (gstat `stAni`). Gneiting is not a gstat model; the definition is Gneiting (2002).

Neighbor search semantics (gstat documents staged and octant search as not yet available, so these are this library's):

| `neighborSearch` | Semantics |
| --- | --- |
| `'metric'` | The `neighborCount` samples nearest in the metric `sqrt(h² + (searchAnisotropy · u)²)`. |
| `'octant'` | Per quadrant of the sample offset from the query and per side in time (sample time before the query is the past, otherwise the future), the `neighborsPerOctant` nearest in the metric; then the `neighborCount` nearest of those. A sample exactly at the query goes to the positive-offset quadrant. |
| `'staged'` | The `stagedCandidateCount` samples nearest in the metric, then the `neighborCount` of those with the largest model covariance to the query, ties going to the nearer candidate. |

Exact metric ties resolve to the lower sample row. `searchRadius` and `maximumTimeLag` exclude samples before the search. `searchAnisotropy` defaults to the anisotropy of a metric or sum-metric model and is required otherwise. The kernel keeps the conditioning rule of `GPULocalKriging`: status 2 below `KRIGING_PIVOT_RATIO_TOLERANCE`, no nugget floor. `output.values` and `status` match `GPULocalKriging`. `sampleIndex` (compile time, default `'auto'`) scans every sample for every query (cost queries × samples) up to 4,096 samples and then builds a per-frame metric grid with identical neighbors, including distance ties; `'brute-force'` always scans and is limited to 1,048,576 samples, `'grid'` always indexes (up to 1,073,741,808 samples, `GPU_SPACE_TIME_KRIGING_INDEX_MAXIMUM_SAMPLE_COUNT`, subject to device bindings and at least 8 storage bindings per stage). Coincident samples, wide ties, restrictive filters or unfilled octant quotas can make a grid query visit the whole index. There is no caller-resident neighbor index input.

The indexed route's algorithmic sample ceiling does not guarantee that the packed sample bindings
fit a device. For one query, one retained neighbor and the ordinary indexed solve, the 16-byte
observation plane fits **8,388,608 samples** in a 128 MiB storage binding at zero offset, or
**8,388,607 samples** after a 16-byte prefix. Other bindings and scratch must also fit. Query
chunking splits queries and their outputs; it does not split the packed samples. The 4,096-sample
auto threshold, 1,048,576-sample forced-scan ceiling and eight-storage-binding indexed requirement
still apply.

`fitSpaceTimeVariogramModel` fits a model to the bins of `GPUSpaceTimeVariogram` on the CPU, reading back at most 409 bins, like `fitVariogramModel`. Use `getGPUSpaceTimeVariogramBinLags` for the representative lags (zero for class 0 of an axis, class midpoints otherwise). Nonlinear parameters (ranges, anisotropy, nugget fractions of the separable and product-sum structures, Gneiting `β`) use the ladder and golden-section search of `fitVariogramModel` in coordinate cycles, and the remaining sills and nuggets are exact non-negative weighted least squares. The spatial and temporal margins start the ranges. `maximumCycles` is an integer in `[1, 24]` (default 24), applied separately to each weighting pass.
The returned `cycleCount` is the actual number of completed coordinate cycles in the final pass,
not the sum over passes. `converged` reports that the final pass met the relative residual-improvement
criterion (`1e-9`); it can be true even at a boundary. `atBoundary` independently reports a nonlinear
parameter at the edge of its ladder. Gneiting `α`, `γ` and `τ` are fixed options, defaulting to 0.5, 0.5 and 1. gstat `variogramST` and `krigeST` fixtures are pending because R is not installed in this environment; covariances and predictions are verified against independent binary64 solves, and GSTools (metric models only, its one space-time family) covers the metric family.

{/* lens:GPUSpaceTimeKriging */}

## GPULocalRBF: local radial-basis interpolation

The construction option `sampleIndex` defaults to `'auto'`. With no supplied neighborhoods it
scans up to 4,096 samples and uses a shared GPU grid above that threshold. `'brute-force'`
forces a scan. `'grid'` requests the index for nonempty unsupplied workloads. Nonfinite
positions or values, and negative or nonfinite per-sample smoothing, exclude a sample before
indexing. The grid handles queries in tiles of up to 1,024 and retains rows in WGSL Euclidean
distance and original sample-row order. Uncertified extents or ties at the selection boundary
trigger an exact per-query scan. Both unsupplied routes cap the product of sample and query
counts at 2³² across all query chunks. Supplied fixed-width and CSR candidate routes retain
their existing layout and status semantics. Explicit `'grid'` requires omitting supplied candidates.

`GPULocalRBF` accepts scalar values, sample positions and query positions. Nonfinite samples are omitted. `epsilon` multiplies radial distance; `smoothing` adds a nonnegative kernel diagonal; optional `sampleSmoothing` supplies one diagonal per sample and replaces the scalar. Kernels are thin-plate-spline, cubic, Gaussian, linear, quintic, multiquadric, inverse-multiquadric and inverse-quadratic. Polynomial degree is −1, 0, 1, 2: thin-plate/cubic require at least 1; quintic requires 2; linear/multiquadric require at least 0. Gaussian and inverse kernels default to −1; set degree 0 to match SciPy's default constant polynomial.

Use `neighborhoodWeights: search.outputWeights` to retain search completeness. Optional legacy
`neighborhoods` restricts candidate indices. Fixed rows use `neighborhoodCapacity` slots and
`0xffffffff` padding. For CSR, pass `neighborhoodOffsets` with nondecreasing offsets within the
logical neighbor view. Each row contains distinct sample indices. The kernel orders candidates by
distance and original row index and retains at most 32. The augmented indefinite system uses
partial-pivot elimination with centered and scaled polynomial coordinates. Zero-smoothing
duplicate data and rank-deficient polynomial designs fail explicitly. Outside-hull extrapolation
is allowed within the local model defined by `searchRadius` and `neighborCount`. Per-query scratch
is bounded. The solve uses no global quadratic matrix.

`output.values` is `[prediction, pivot ratio, retained count, 0]`. Status 0 indicates success.
Status 1 covers invalid input, including invalid CSR offsets or parameter words, and insufficient
neighbors. Status 2 indicates a singular or numerically unreliable solve. Status 3 indicates
incomplete supplied candidates. Each supplied `overflow` or `candidateOverflow` view must contain
at least one packed `uint32` row. Only the first row carries the loss flag. A nonzero flag takes
precedence and publishes status 3 with NaNs in all four value words.

Inverse-multiquadric evaluates the square of `epsilon * distance` in float32. If a scaled separation
is nonfinite or reaches 2⁶⁴ during matrix assembly or query evaluation, the scalar and replay paths
both publish status 4 and `[NaN, 0, 0, 0]`. For status 4, `decodeGPULocalRBFStatus` returns
`radialRangeExceeded: 1` and `singular: 0`. Status 2 retains `singular: 1`.

**Runtime settings.** Allocate a caller-owned `GPUParameterBuffer` from
`@luma-contributors/analysis/analysis-core` with `format: 'float32'` and
`length: GPU_LOCAL_RBF_PARAMETER_LENGTH`. Initialize it with
`parameterBuffer.write(getGPULocalRBFParameterValues({epsilon, smoothing, searchRadius}))` and
pass `parameterBuffer.importToGraph(graph)` as `parameters`. The packer, length constant and
`GPULocalRBFSettings` type are exported by `@luma-contributors/analysis/gpu-spatial-analysis`.
Choose either the packed view or the scalar `epsilon`, `smoothing` and `searchRadius` props at
construction. Write updated words between submissions to the same compiled graph. Kernel,
polynomial degree, sample index, capacities and view shapes are chosen at construction. Destroy
the compiled graph before destroying the parameter buffer.

The view contains exactly three packed float32 rows in `[epsilon, smoothing, searchRadius]` order.
Epsilon defaults to 1 and smoothing defaults to 0. An omitted or infinite radius packs the same
finite unbounded-search sentinel as the scalar path. The radius is inclusive in native planar
units. The packer requires epsilon and any explicit finite radius to lie in the positive float32
range, from 2⁻¹⁴⁹ through the largest finite float32. It rejects `null` for the radius. Smoothing
must lie between zero and the largest finite float32. Subnormal settings are accepted at upload
and can flush to zero during device arithmetic. A `sampleSmoothing` view supplies the diagonal
per sample. The packed smoothing word still has to be valid. The `parameters` view adds one storage
binding. Combining it with CSR candidates and `sampleSmoothing` requires nine storage bindings.

Raw invalid words, including zero epsilon or radius and a raw infinite radius, publish status 1
and `[NaN, 0, 0, 0]` unless candidate loss takes precedence. Clearing the loss flag while the
settings are invalid restores that invalid-input result on the next submission. A later valid
upload lets the same graph attempt the solve with the new settings.

{/* parameters: GPULocalRBF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPULocalRBF` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPULocalRBF`.

- Packer: `getGPULocalRBFParameterValues(settings?)`, writes `GPU_LOCAL_RBF_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPULocalRBFParameterValues`:

| Field | Type | Description |
|---|---|---|
| `epsilon` (optional) | `number` | Positive multiplier of radial distance. Defaults to 1. |
| `smoothing` (optional) | `number` | Nonnegative diagonal regularizer. Defaults to 0. Per-sample smoothing takes precedence. |
| `searchRadius` (optional) | `number` | Positive radius in native planar units. Omit it or supply Infinity for an unbounded search. |

{/* /parameters */}

## GPUGlobalRBF: global radial-basis interpolation

Use `graph.add(new GPUGlobalRBF(props))` from
`@luma-contributors/analysis/gpu-spatial-analysis` to fit one planar scalar model. The GPU
assembles the dense kernel matrix in CSR form and uses the published `GPUJacobiPCG` to solve
`(K + smoothing I) coefficients = values`. Every submission starts with zero coefficients.
Queries evaluate the fitted basis sum. Gaussian, inverse multiquadric and inverse quadratic
multiply Euclidean distance by `epsilon` and use a polynomial-free model.

Pass packed `positions` and `queries` as `float32x2` graph views. `values` (`float32`) and the
optional `mask` (`uint32`) match the sample count. A zero mask or a nonfinite position or
observation excludes that sample. Caller-owned `output.values` (`float32`) and `output.validity`
(`uint32`) cover the query count. The operation leaves any extra rows untouched. A nonfinite
query or an unavailable prediction writes NaN and validity zero.

Pack `[epsilon, smoothing]` using `getGPUGlobalRBFParameterValues` and pass the imported
`GPUParameterBuffer` view as `parameters`. Buffer contents may change per submission.
`epsilon` defaults to 1 and must be at least 2⁻¹²⁶. `smoothing` is nonnegative and defaults
to zero. Unregularized interpolation needs distinct usable sites and a well-conditioned
float32 system. Positive smoothing adds diagonal regularization. The kernel defaults to
Gaussian. The kernel, row counts, port layout, `maximumIterations` (1–128, default 64)
and `toleranceSquared` (default 1e-12) are set at construction.

All four `output.status` views are one-row `uint32`.

| Status view | Meaning |
| --- | --- |
| `code` | 0 for a usable fit, including iteration exhaustion. 1 for no usable samples. 2 for invalid live parameters. 3 for solver breakdown or a nonfinite residual. |
| `complete`, `converged` | For code 0, both are 1 if PCG's recursively updated squared residual met the stopping threshold. A residual independently recomputed from stored coefficients can differ. |
| `iterationLimitReached` | 1 for a usable fit that exhausted its budget. Predictions use the last iterate. |

Nonzero codes clear all three flags and withhold predictions. Query validity is independent of
convergence. With an inverse kernel, a basis term that rounds to zero against any usable center
invalidates that query, even if multiplying the exact term by its coefficient could yield a
representable result. Inverse-kernel entries of the training matrix can round to zero at extreme
separations. Fit status refers to the assembled float32 system.

The fit accepts 1–1,024 allocated sample rows and uses quadratic scratch, including up to 4 MiB
each for CSR values and column indices. Prediction evaluates up to one basis per sample per query.
Device storage binding limits apply to the input, output and scratch views.

{/* lens:GPUGlobalRBF */}

{/* parameters: GPUGlobalRBF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUGlobalRBF` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGlobalRBF`.

- Packer: `getGPUGlobalRBFParameterValues(options?, id?)`, writes `GPU_GLOBAL_RBF_PARAMETER_LENGTH` (2) `float32` values.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUGlobalRBFParameterValues`:

| Field | Type | Description |
|---|---|---|
| `epsilon` (optional) | `number` | Multiplier of native planar separation. Default 1. |
| `smoothing` (optional) | `number` | Nonnegative diagonal regularizer for every usable sample. Default 0. |

{/* /parameters */}

## GPUGlobalKriging: indexed global covariance kriging

Use `graph.add(new GPUGlobalKriging(props))` from
`@luma-contributors/analysis/gpu-spatial-analysis` to predict latent point values at independent
planar queries with a supplied or fitted constant mean.

| Port or setting | Packed format and size |
| --- | --- |
| `positions` | `float32x2`, 1–2,048 sample rows |
| `observations` | `float32x2`, one `[value, independent observation-error variance]` per sample |
| `mask` | Optional `uint32`, one per sample. Nonzero includes the row if its inputs are finite and its error variance is nonnegative. |
| `queries` | `float32x2`, 0–4,096 native planar points |
| `meanMode` | Optional constructor setting. `'known'` is the default. `'ordinary'` fits an unknown constant mean. |
| `parameters` | Optional `float32` view with exactly eight words from `getGPUGlobalKrigingParameterValues`. Supply this view alone or supply `covariance` and, in known mode, optional `mean`. |
| `output.values`, `output.validity` | `float32` and `uint32`. Both cover the query count. The contributor writes the query-length prefix. |
| `output.residualSquared` | One `float32` with the audited squared residual, or NaN on failure |
| `output.mean` | Optional one-row `float32` fitted mean in ordinary mode, including usable last iterates. The view receives NaN on failure. |
| `output.status` | One `uint32` row each for `code`, `complete`, `converged`, `iterationLimitReached` and `candidateOverflow` |

Allocate output buffers separately from input buffers. Publication passes can write logically
disjoint views that share a buffer. Output views used in the same pass also need disjoint aligned
binding ranges. All views belong to the target graph. A zero-query submission can use empty
query, prediction and validity views at the ends of their backing buffers.

For Euclidean distance `h` and range `r`, the spherical covariance is
`sill * (1 - h/r)^2 * (1 + h/(2r))` for `h < r` and zero at and beyond `r`.
The process nugget contributes covariance at coincident coordinates, including between distinct
observations. Independent observation error contributes only to the corresponding training
diagonal.

Grid radius joins build the training and prediction support. A small float32 radius margin
keeps borderline candidates eligible for covariance evaluation. Omitted entries have zero
covariance in the supported model. `samplePairCapacity` and `queryPairCapacity` each accept
1–131,072 directed candidates. The training diagonal has separate slots. A cutoff candidate can
take a slot even when its covariance is zero. Either relation overflowing sets `candidateOverflow`
and withholds the fit. Device dispatch and binding limits apply.

Included sample coordinates must lie in `[-2^60, 2^60]` per axis. The covariance range lies
in `[2^-32, 2^60]` in native planar units. Sill and nugget are nonnegative and their float32 sum
must be normal and finite. Nugget defaults to zero. Use a caller-owned
`GPUParameterBuffer<'float32'>` to update covariance and, in known mode, the supplied mean
between submissions. Positions, observations, queries and mask contents can also change.
The mode, port shapes and presence, spatial context, capacities, iteration count and tolerance
are fixed at construction.

`maximumIterations` accepts 1–128 per solve and defaults to 64. `toleranceSquared` is an
absolute squared residual budget and defaults to `1e-12`. The constructor rejects budgets that
round to float32 values in `[2^63, 1e21)` because the installed PCG encoder emits these values
as out-of-range WGSL integer literals. After a usable fit, finite queries outside support return
the route’s constant mean. Nonfinite queries and nonfinite predictions write NaN and validity 0.

### Known mean

The supplied mean `m` defaults to zero. The solver uses `GPUJacobiPCG` to solve `A α = y - m`
over admitted samples and predicts `m + C(query, samples) α`. With complete support,
`complete` and `converged` are 1 when the recursive residual and the independently recomputed
float32 `||y - m - Aα||²` both meet the budget. `output.residualSquared` reports the recomputed
value for a usable fit. An exhausted recursive solve (code 0) or a failed residual verification
(code 5) can publish the last iterate.

### Ordinary mean

Set `meanMode: 'ordinary'` and omit the scalar `mean` prop. Supply `covariance` or use the existing
eight-word packed `parameters` view, whose mean word is ignored in this mode. Supply
`output.mean` to receive the fitted constant even when `queries.length` is zero.

Let `A` be the indexed training covariance with independent observation errors on its diagonal,
`y` the admitted observations and `u` the indicator of those same samples. The reference `r`
is the admitted value with the smallest absolute magnitude, with a preference for the nonnegative
value on ties. Published `GPUJacobiPCG` solves `A x = y - r u` and `A v = u`. Each solve has its
own iteration and residual budget. The mean correction is `d = (uᵀ x) / (uᵀ v)`, the fitted mean is
`m = r + d` and the prediction is `m + C(query, samples) (x - d v)`.

For a usable result, `output.residualSquared` is the maximum of the two independently recomputed
squared solve residuals and the assembled fit residual. The assembled residual adds the sum of
squared differences between admitted observations and rounded training predictions to
`(sum(x - d v) / (uᵀ v))²`, using the actual adjusted coefficients. `complete` and `converged`
are 1 only when support is complete, both recursive residuals meet the budget and all three
audits pass. For a usable fit or a denominator refusal, `iterationLimitReached` is 1 when either
recursive solve exhausts its budget.

### Fit status

| Code | Meaning |
| --- | --- |
| 0 | In ordinary mode both solves and the assembled fit passed. In known mode a finite solve can publish the last iterate after exhaustion, with `iterationLimitReached` set. |
| 1 | No usable observations. |
| 2 | Invalid model buffer, included coordinate outside the numeric domain or nonrepresentable centered value or diagonal. |
| 3 | PCG breakdown or invalid residual. Duplicate noiseless observations can cause breakdown. In ordinary mode a nonfinite mean or adjusted coefficient also triggers this code. |
| 4 | Capacity loss in the indexed support. |
| 5 | Known mode only. The recursive residual met the budget and the recomputed residual exceeded it. The last iterate is available with the convergence and `iterationLimitReached` flags cleared. |
| 6 | Known mode only. Float32 centering absorbs a nonzero observation or introduces a detected error larger than `2^-20` times its magnitude. |
| 7 | Positive observation-error variance rounds away from the float32 training diagonal. This code takes precedence over centering loss. |
| 8 | Ordinary mode only. The mean denominator `uᵀ v` is nonpositive or nonfinite. A large tolerance can leave the indicator solve at its initial zero vector. |
| 9 | Ordinary mode only. A usable last iterate is published when a recursive residual or an audit exceeds the budget. |
| 10 | Ordinary mode only. Detected precision loss in centering, the numerator or the assembled fit. |

Codes 1–4, 6–8 and 10 write NaN for predictions, residual and any fitted mean, with prediction
validity 0. The independent `candidateOverflow` flag can report capacity loss alongside a separate
input refusal. The outputs describe latent point predictions. Predictive uncertainty and other
covariance models remain open.

In ordinary mode, centering reports code 10 for a nonfinite contrast, absorption of either nonzero
operand, or detected error larger than `2^-20` times the smaller operand’s magnitude. A nonfinite
numerator or magnitude sum also reports code 10. If the numerator magnitude is at most `2^-20`
times the sum of absolute observation-solution coefficients and that threshold divided by `uᵀ v`
exceeds `sqrt(toleranceSquared)`, a GPU-gated signed 96-bit fixed-point sum checks for exact zero.
The fit uses a zero numerator if the integer sum is zero and every term is exactly representable
in the selected unit. The constrained audit still applies. Code 10 also reports an over-budget
assembled residual when both recursive solves met tolerance and both audited solve residuals are zero.

{/* lens:GPUGlobalKriging */}

{/* parameters: GPUGlobalKriging generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUGlobalKriging` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGlobalKriging`.

- Packer: `getGPUGlobalKrigingParameterValues({covariance, mean = 0}, id?)`, writes `GPU_GLOBAL_KRIGING_PARAMETER_LENGTH` (8) `float32` values.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUGlobalKrigingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `covariance` | `GPUGlobalKrigingCovariance` | - |
| `mean` (optional) | `number` | - |

{/* /parameters */}

## GPUConditionalGaussianSimulation: conditional Gaussian simulation

`GPUConditionalGaussianSimulation` uses the same covariance and observation row format, ignoring the variable-index lane, and rejects `model: 'matern'`: its dense Cholesky has no pivot ratio check, and Matérn is validated only for local kriging. It conditions a joint Gaussian field with a supplied known `mean`. Up to 128 observations and 128 query sites retain the four-node cooperative path. Larger domains use 16-row blocked Cholesky: a small diagonal factor, parallel panel solves, and 16×16 tiled trailing updates synchronize through GPU dispatch boundaries. Blocked forward solves and parallel query moments prepare a shared conditional factor, then tiled multiplication generates all realizations. There is no CPU solve or readback. By default each encoding repeats preparation. The supported capacity is 4096 observation and query rows combined, counting masked input slots. The factor requires `4 * (2 + N² + 5N)` bytes for combined capacity `N` (about 64 MiB at 4096), and blocked draws add `4 * queryCount * replicateCount` bytes of temporary normal samples. Both must fit an individual device storage binding. Use smaller explicit replicate batches to reduce draw storage; the joint site domain must remain intact. This is still a dense cubic-work, quadratic-storage method, not a large-raster approximation. Query covariance may be semidefinite, so exact observed query sites can have zero variance. Singular observation covariance fails; masks may omit all observations, producing an unconditional joint field.

`values` is replicate-major. `moments: float32x2` holds each query's conditional mean and variance. `status` has one row per replicate: 0 success, 1 invalid input, 2 numerical failure. `seed` and `replicateOffset` identify independent Philox streams, so explicit batches preserve replicate identities. Box–Muller uses f32 transcendental functions: compare reproducibility on the same backend and distributional moments across implementations. Blocking preserves the covariance model and observation-error handling, without silently adding jitter; changed floating-point evaluation order need not reproduce older draw bits. Exact-hit and repeated query sites retain semidefinite support. Splitting query sites into separate calls creates separate joint fields and does not preserve cross-call covariance. Conditioning, loading factors and random normals remain GPU-resident.

### GPUConditionalGaussianSimulationOperation and CPUConditionalGaussianSimulationOperation

`GPUConditionalGaussianSimulationOperation` names graph values in place of the producer's views;
`observationCount` and `queryCount` declare their exact lengths. Both CPU execution and GPU lowering reject resolved input lengths that disagree with these counts, preserving the advertised replicate stride. Inputs are `positions: float32x2`,
`observations: float32x4`, and `queries: float32x2`. Outputs name `values: float32`
(query count times replicate count, replicate-major), `moments: float32x2` (one per query), and
`status: uint32` (one per replicate), with the conventions above. The graph compiler lowers the
GPU form directly. `CPUConditionalGaussianSimulationOperation` uses the same
ports; `computeConditionalGaussianSimulationOnCPU` accepts typed arrays directly. The CPU twin's
binary64 conditioning and random-number arithmetic can give different draw bits; compare moments
and statuses. See [operation forms and CPU twins](../operation-forms-and-cpu-twins.md).

### Reusing preparation

For repeated draw batches, construct `GPUConditionalGaussianSimulation` with `reusePreparation: true`. Add the producer to one graph, compile it, and reuse the compiled graph across submissions. After submitting a batch, call `simulation.setDrawParameters({replicateOffset: nextOffset, replicateCount: nextCount})` before encoding the next one. Both operation forms prepare the simulation on each run.

The constructor's `replicateCount` becomes the maximum mutable batch size. The producer owns persistent factor, moment, control and validity buffers: 17,980 bytes at 32+32 or 268,348 bytes at 128+128, excluding caller inputs and outputs. The blocked path uses GPU-written indirect dispatch gates to skip factor and moment workgroups when their retained generations are current. It can be added to one graph once. Destroy compiled graphs before calling the producer's `destroy()`; input and output buffers remain caller-owned.

| Update | Required operation |
| --- | --- |
| Seed or replicate range | `setDrawParameters({seed?, replicateOffset?, replicateCount?})`; factor and moments are reused |
| Observation values | Write the observation buffer, then call `invalidateObservations()`; validation and conditional moments refresh |
| Known mean | `setMean(mean)`; the mean must be finite in f32 and conditional moments refresh |
| Positions, queries, validity flags or measurement errors | Write inputs, then call `invalidatePreparation()` |
| Compile-time covariance (`covariance`) or view shapes | Create a new producer and graph specialization |

Simulation covariance is captured at construction: changing it requires a new simulation and graph. `invalidatePreparation()` refreshes geometry and errors using that captured covariance; mutable covariance buffers belong to local kriging, described at that operation above.

Input writes do not trigger automatic invalidation. Observation invalidation also checks compacted geometry and error variances and rebuilds if they differ, but callers should use full invalidation for geometry changes. Failed validation never draws from stale moments; invalid inputs and recovery retain the default status contract. Reuse validity is committed by GPU execution, so discarding an encoded command buffer does not mark unbuilt state valid.

The setters enqueue buffer writes. Submit preceding encodings before changing their controls, just as with other mutable input buffers; encoding alone does not snapshot parameter values. Application code still owns command encoding, submission and completion. `replicateCount` must be at least one and at most the constructor capacity, and the last replicate identity must fit uint32. Rows beyond the active batch prefix are cleared to NaN with status 1. Only the active prefix belongs to the requested batch; moments remain one row per query.

If node generation fails (for example, a retained allocation fails), newly acquired buffers are released and preparation statistics remain unpublished. After node generation returns, the public graph API can still reject insertion (for example, a duplicate node ID) and does not notify the producer. In that case its retained buffers and statistics remain owned until you call `producer.destroy()`. On **any** failed `graph.add(producer)`, call `producer.destroy()` and discard the failed graph before rebuilding the graph, imports and producer. Imported IDs and partially inserted nodes cannot be rolled back by this contributor.

After node generation, `preparationStatistics` exposes a `uint32x2` view containing actual GPU factorization and moment-solve attempt counts. It is undefined before node generation and after destruction; its presence does not certify that graph insertion succeeded. Counts are diagnostic, accumulate across executions and use uint32 arithmetic; they are not timing measurements or cache-validity tokens.

## GPUNaturalNeighbor: natural neighbors

`GPUNaturalNeighbor` computes actual Sibson coordinates: it builds the inserted query's Voronoi cell, intersects it with each original sample Voronoi cell, and normalizes the stolen areas. A nearest-triangle method does not provide the same interpolation. Without a topology input, the direct path scans a bounded local site set. With `triangles: uint32`, each six-word triangle stores `[a,b,c,neighborAB,neighborBC,neighborCA]`, using `0xffffffff` at hull edges. `queryTriangles` supplies a containing triangle per query, or `0xffffffff` for outside-hull invalidity. The GPU traverses intersected circumcircles and gathers a bounded cavity (`maximumNeighborCount`, default 32, maximum 64; at most 4× that many inspected triangles), then computes the same stolen areas. Input triangles must be a valid Delaunay triangulation with unique sites and reciprocal adjacency. Site count may reach 2²⁴, subject to GPU buffer limits; no global pair scan occurs in indexed mode. Topology construction and seed location remain explicit caller operations.

Successful `output.values` is `[prediction, inserted cell area, weight sum, contributing count]`. Optional query-major `weights` is scalar in original sample order for the direct path. Indexed mode uses `float32x2` rows `[sampleIndex, weight]` in cavity discovery order, with `maximumNeighborCount` slots per query; unused rows are `[-1,0]`. The 2²⁴ site cap preserves exact integer indices in these f32 diagnostic rows. Weights are nonnegative, sum to one and reproduce affine fields within f32 geometry tolerances. Sample hits reproduce the sample; multiple samples exactly at the query average. The direct path reports duplicate sites elsewhere or globally collinear samples as status 2; indexed mode requires duplicate-free Delaunay topology. Hull-edge queries use the limiting interpolation between the closest bracketing edge samples; outside-hull queries return status 1. Exhausted cavity, traversal, or polygon capacity returns status 3 without a successful partial estimate. Geometry uses query-centered coordinates scaled by the maximum sample distance, with explicit f32 tolerances; extremely thin configurations may be rejected rather than assigned unreliable weights.

## GPUTINGrid

Import `GPUTINGrid` and `getGPUTINGridParameterValues` from
`@luma-contributors/analysis/gpu-spatial-analysis`. Add the `GPUDelaunayTessellation` producer
before the gridder on the same command graph. Pass its ungrouped `triangulation` output,
the original packed `positions: float32x2` and one packed `values: float32` scalar per original
point row. The tessellator's first row owns each coincident site. The gridder reads only the
live triangle prefix in `triangulation.status.count`. It requires `count`, `requiredCount`,
`overflow` and at least one of `invalidCount`, `converged` or an equivalent producer's
`complete` certificate. Any supplied loss fields also participate in source certification.

Keep grid metadata and source positions in the same original planar frame.
`getGPUTINGridParameterValues(grid)` packs the affine into a caller-owned eight-word
`float32` parameter view. Area pixels sample at half-cell offsets on both axes. Point pixels
sample at integer pixel coordinates. The affine controls row direction, rotation and shear.
Grid dimensions, pixel interpretation, view identities and status port presence are fixed at
construction. The graph can replay with updated positions, scalars, live topology, status and
packed affine. If the affine changes, supply matching raster metadata to downstream consumers.

The GPU builds a Morton-ordered BVH over usable counter-clockwise triangles. Adjacent float32
coordinates enclose inexact affine centers for BVH pruning. At the leaf, edge determinants use
the exact packed float32 affine terms before positive areas narrow to float32 for barycentric
weights. Exact zero includes hull and shared-edge cells. Exact vertex hits copy the source value.
Other cells interpolate from vertices with positive weights. Coordinates and packed affine
coefficients must be normal float32 or zero. The affine edge accumulator supports a 180-bit
product exponent span. Unsupported spans, positive areas outside the normal float32 range or
height normalization that would scale a participating nonzero value below that range can leave
cells unresolved.

Provide exact-length row-major `output.values: float32` and `output.validity: uint32`, plus four
distinct scalar uint32 status buffers. Keep these six destinations in separate buffers, disjoint
from the inputs. An uncovered or unresolved cell has NaN and validity zero. `invalidCount` counts
unusable live triangles, including out-of-range indices, clockwise or degenerate faces,
unsupported coordinates or determinants, and nonfinite source scalars. A rejected face can leave
a hole. `unresolvedCount` counts cells with unresolved classification or interpolation. An
invalid replay affine marks every cell unresolved. `inputIncomplete`
reports upstream loss and withholds the dependent samples. A certified empty TIN and ordinary
hull exterior can have `complete = 1`. Check `complete` before consuming the whole band.

`gridder.band` borrows values and validity as a `GPURasterBufferBand<'float32'>` for contour and
point-cloud surface workflows. The gridder accepts at most 1,048,576 point rows, 65,536 triangle
slots and 4,194,304 raster cells. At the cell cap the 16-byte candidate allocation uses 64 MiB.
A cell can visit at most 131,071 BVH nodes. Device buffer and binding limits still apply.
Constrained breaklines and large-domain paging remain open.

### `GPUTINGridOperation`

Import `GPUTINGridOperation` from the same entry point. `TinGridOperationProps` names the same
input and output graph values. The operation binds `triangulation.status.complete` internally as
`sourceComplete`, leaving the output `complete` port distinct. The operation accepts ungrouped
descriptors only and uses caller-supplied grid metadata.

The fixtures cover an analytic plane and a piecewise linear crease on an unambiguous TIN, shared
edges, duplicate sites, hull exterior and unusable triangles. The standalone SciPy oracle uses
`LinearNDInterpolator` after deduplicating in original row order and checking the topology.

{/* lens:GPUTINGrid */}

{/* parameters: GPUTINGrid generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTINGrid` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUTINGrid`.

- Packer: `getGPUTINGridParameterValues(grid)`, writes `GPU_TIN_GRID_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUTINGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `width` | `number` | Number of pixel columns. |
| `height` | `number` | Number of pixel rows. |
| `affine` | `readonly [number, number, number, number, number, number]` | `[a, b, c, d, e, f]` in grid world units; no CRS transformation is implied. |
| `pixelInterpretation` | `'area' \| 'point'` | Area pixels use corner coordinates; point pixels use center coordinates. |

{/* /parameters */}

## Vecchia likelihood and Fisher operation forms

`GPUVecchiaLogLikelihoodOperation`, `GPUVecchiaSpaceTimeLogLikelihoodOperation`, and
`GPUVecchiaFisherScoringOperation` are the graph operation forms of the correspondingly named
producers. Each names `positions: float32x2`, `observations: float32x4`, CSR
`neighborhoodOffsets: uint32` / `neighborhoods: uint32`, and runtime `parameters: float32` inputs;
`rowCount` and `neighborCount` specialize the graph. The space-time form also names `times: float32`
and declares `temporalContext`. Float observation validity uses the strictly positive comparison
above. The graph compiler lowers these GPU forms directly.

The spatial and space-time likelihood forms name `conditionals: float32x4`
(prediction, latent variance, pivot ratio, retained count), `conditionalStatus: uint32`,
`siteTerms: float32`, `siteStatus: uint32`, `logLikelihood: float32` (high/low pair), and
`status: uint32` (failed, excluded, used site counts). The Fisher form names `siteTerms: float32`
(ten cells per site: likelihood, three log-parameter scores, six upper-triangular information cells),
`siteStatus: uint32`, `totals: float32` (twenty high/low words), and the same three count words in
`status`. Decode totals with `getVecchiaLogLikelihoodResult` or `getVecchiaFisherEvaluation`.
`CPUVecchiaLogLikelihoodOperation`, `CPUVecchiaSpaceTimeLogLikelihoodOperation`, and
`CPUVecchiaFisherScoringOperation` expose the same named ports on CPU. Their direct helpers are
`computeVecchiaLogLikelihoodOnCPU`, `computeVecchiaSpaceTimeLogLikelihoodOnCPU`, and
`computeVecchiaFisherScoringOnCPU`. CPU twins currently consume all usable CSR slots; GPU Fisher and GPU space-time likelihood
retain the first `neighborCount` usable CSR entries, skipping padding, out-of-range IDs and unusable observations without consuming capacity. GPU spatial likelihood retains the nearest
`neighborCount` usable entries. Keep supplied rows within capacity for parity. See the
[Vecchia reference](./vecchia-likelihood.md) for covariance packing, conditioning and status details,
and [operation forms and CPU twins](../operation-forms-and-cpu-twins.md) for graph lowering.

`fitVecchiaCovarianceFisherScoring` returns `stopReason`: `converged`, `iteration-limit`,
`initial-failure`, or `line-search-stall`. The existing booleans keep their meanings. `iterationCount`
and `history.length` count accepted steps; immediate convergence and a first-step stall have empty
history. A stall preserves the last accepted covariance and likelihood. Disabling `fitNugget`, or
starting at zero, fixes the requested nugget, while the effective nugget still respects the model's
floor. At a sill-dependent Matérn floor its score and information carry into the sill direction. An estimated nugget pinned to that floor follows it for both upward and downward sill proposals. At a fixed positive nugget equal to the floor, convergence checks the feasible one-sided directions separately. Zero-score, zero-information coordinates such as range in a marginal-only fit stay fixed; an unusable information solve retains `stopReason: 'line-search-stall'` and reports
`stallReason: 'direction-failure'` without attempting a line search or evaluating a nonfinite
proposal. An attempted line search with no acceptable step instead reports
`stallReason: 'line-search-rejected'`. Both retain the last usable covariance and likelihood,
including the initial fit when no step was accepted.

`maximizeVecchiaLogLikelihood` caps objective callbacks at `maximumEvaluations`, a positive safe
integer that defaults to 200. A budget of 1 evaluates only the starting point. The convergence
check runs after a complete simplex even when its final evaluation uses the last callback. If the
budget runs out before convergence, the fit returns the best completed evaluation and sets
`iterationLimitReached`.

`buildVecchiaConditioningSets`, `buildVecchiaPredictionNeighborhoods`, and
`getVecchiaMaxMinOrdering` use scaled comparisons when squared distances fall outside the normal
float64 range. Space-time conditioning includes the scaled time difference in the same metric.
At equal distance, conditioning prefers the earlier row in the supplied Vecchia order.
Prediction and max-min ordering prefer the lower input row ID.

## Verification and limits

The original numerical suite `interpolation-coverage.spec.ts` uses pinned NumPy covariance-system fixtures, SciPy `RBFInterpolator`, Shapely/GEOS Voronoi intersection areas, analytic conditional moments and a 4096-replicate ensemble covariance check. `test/oracles/interpolation-coverage.py` regenerates independent fixtures with NumPy 2.2.6, SciPy 1.15.3 and Shapely 2.1.2. Tests also cover rank failure, hull edges, exact hits, outside-hull invalidity, forced geometric capacity, and all existing variogram weighting conventions. Node tests parse all mode kernels and enforce the default eight-storage-binding budget.

A native Apple WebGPU/Metal 3 run on October 23, 2026 validated ten small/bounded larger benchmark cases with unchanged and changed input buffers. At the larger shapes, warm encode/submit/queue-completion medians were 0.9 ms for 16-neighbor kriging over 128 queries with 16 support points, 0.7 ms for 16-neighbor RBF over 128 queries, 2.9 ms for 32-sample Sibson over 128 queries, and 3.9 ms for 128 conditional realizations of 16 sites given 16 observations. The original serial three-model variogram fit used 52.1 ms at 256 bins (51.8–117.4 ms over five samples). These historical results predate cooperative fitting and simulation factorization.

The [benchmark procedure and measured phases](https://github.com/visgl/luma.gl/blob/master/modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/interpolation-performance-README.md) and raw measurement artifact separate host compile, upload, first execution, warm samples, result readback, updates, caller storage and graph transient bytes. These are device-specific observations, not latency guarantees or GPU-only timestamps. The device exposed expanded limits; a separate static audit passed the default eight-binding and shader-memory budgets at maximum supported options. Original run source identifiers were omitted; extraction-time hashes carry an explicit provenance limitation.

These earlier measurements cover the first bounded implementation. The expanded indexed and shared-factor paths are measured below. No general throughput advantage is asserted. Applications should measure their own graph preparation, upload, execution and optional readback before choosing these contributors for a workload.


## Direct reference parity and expanded scaling

`interpolation-advanced.spec.ts` adds pinned GSTools 1.7.0 and PyKrige 1.7.3 mode-by-mode prediction/variance fixtures, SciPy 1.15.3 eight-kernel quadratic RBF fixtures, CGAL 6.0.1 natural-neighbor coordinates and linear interpolation, and gstat 2.1-6 weighted block and three-variable/two-structure LMC predictions. The committed `test/oracles/interpolation-advanced.py`, `interpolation-cgal.cpp`, and `interpolation-gstat.R` regenerate these references. CGAL and R dependencies are offline reference tools, not bundled runtime dependencies. GSTools effective ranges are converted explicitly (`len_scale = range/3` for exponential); gstat Gaussian uses `range/√3`. Arbitrary eight-column designs also use independent NumPy constrained solves.

The simulation comparison checks GSTools conditional means/variances and marginal conditioned-field moments, and gstat sequential conditional simulation for full joint covariance. GSTools 1.7 `CondSRF` pointwise rescales an unconditional random field by kriging variance, which generally gives a different off-diagonal covariance from exact joint Gaussian conditioning; this implementation does not claim joint distribution equality with that approximation. Seeded sequences are checked for this backend, while independent-library ensembles are compared statistically.

Expanded benchmarks include resident grid/CSR RBF at 1,024 and 16,384 samples, indexed Sibson at 1,024/16,384/65,536 sites, and shared-factor simulation at 32+32 and 128+128 observations/sites. They measure compile, upload, first/warm/updated execution, readback and transient storage separately. A repeated-fit comparison measures resident fitting against actual empirical-bin readback, CPU fitting, parameter upload and queue completion at 20/256 bins. These are observed workload comparisons, not a general GPU speedup claim.


On the same native Apple WebGPU/Metal device, the October 23 expanded run recorded these historical warm encode/submit/queue-completion medians (five samples, output readback excluded):

| Workload | Shape | Median | Graph transient bytes |
| --- | --- | ---: | ---: |
| Indexed Sibson | 1,024 / 16,384 / 65,536 sites, 128 queries | 0.3 / 0.3 / 0.4 ms | 0 |
| Resident grid + CSR RBF | 1,024 / 16,384 sites, 128 queries, 32 neighbors | 5.6 / 6.9 ms | 76,356 / 420,424 |
| Joint simulation | 32+32 / 128+128 observations+queries, 128 realizations | 5.1 / 146.2 ms | 17,672 / 267,272 |
| Three-model resident fit | 20 / 256 bins | 4.3 / 51.3 ms | 0 |
| Actual CPU fit round trip | Same bins, including readback and parameter reupload | 1.3 / 3.2 ms | Caller buffers only |

At that checkpoint, the CPU fit round trip was faster than the serial GPU fit. Later cooperative refinement records 0.7 ms warm at 256 bins in three sessions and 0.7 ms for changed-input GPU execution versus 2.3–2.5 ms CPU round trips; small fits have no consistent comparator winner. Cooperative simulation factorization records 8.1 ms at 128+128 across three sessions. The refinement and simulation reports with source hashes, first-use variability and validation are in git history; their conclusions are in `dev-docs/findings.md#measurements`. These results precede preparation reuse. A later reuse comparison measures complete sequences: 100 large draw batches take 92.55 ms retained versus 816.70 ms forced, including first preparation and per-batch completion. Each batch has 128 replicates and overwrites the same output buffer; per-batch readback and output retention are excluded. Value updates improve 2.66 times, geometry updates show no gain, and single-batch reuse has no demonstrated benefit. Indexed Sibson timings exclude topology construction and seed location; RBF timings include GPU grid construction and neighbor search. The full expanded record includes first execution, phase timings, every warm sample, changed-input validation, device metadata and capture-time source hashes. GPU timestamps were not enabled.


The blocked dense path adds full conditional-covariance checks at 129+129 and 128+384 rows, including repeated query sites, noiseless observation hits, masked counts crossing block boundaries, and an unconditional field. Retained lifecycle tests cover both algorithms, including discarded encodings and smaller active replicate batches. The optional `conditional-simulation-reuse-benchmark.spec.ts` also includes 256+256 and 512+512 domains; enable it with `VITE_SIMULATION_REUSE_BENCHMARK=true` and select workloads using the shared benchmark filter. These added sizes have no published timing claim; the historical measurements above cover the cooperative path.

## Great-circle raster neighborhoods

`GPUInverseDistanceWeighting` and `GPUKriging` accept `longitudeSearch: 'wrapped'` with a
great-circle spatial context and index-bound longitudes within `[-180, 180]` (checked at
construction). Wrapped searches reduce per-frame query longitudes to a canonical turn before
constructing candidate boxes, including multi-turn placements and inclusive ±180° endpoints.
This construction option searches both intersecting longitude
intervals across ±180° and all longitudes for a cap reaching a pole. Each represented index cell
is visited once, even when the widened intervals overlap in a coarse index. The default
`longitudeSearch: 'clipped'` preserves the clipped candidate-box route; bounded searches on that
route can omit samples across the seam. Distances and radius tests remain spherical on both routes.

## Raster IDW settings and focal outputs

Use `idw.getParameterValues(settings, grid)` before uploading IDW settings. This checks grid
width/height against construction and rejects positive `neighborCount` on a radius-only instance
(`maximumNeighborCount: 0`) or a request above the allocated capacity. The free packer remains
available for callers managing the encoded layout. Negative/NaN radii and negative power retain
the documented GPU nodata behavior (NaN cells, zero counts); valid finite settings that overflow
or lose their usable positive domain in float32 are rejected. For values 10 and 100 at distances 1 and 2,
nearest-one gives 10, while radius-only power-two IDW gives `(10 + 100/4) / (1 + 1/4) = 28`.
`searchRadius` uses position units (meters for a great-circle context); counts are sample counts,
and `power` is dimensionless. The clipped and wrapped longitude routes keep their existing rules.

Corner-derived IDW, raster-kriging and density packers reject float32 corners whose direction or finite nonzero per-cell step is lost.
For projected coordinates such as x = 5,000,000 with a 0.125-unit cell, subtract a common tile
origin from grid, positions and index bounds before packing. Positive covariance ranges must
remain positive and finite in float32; modified-Shepard radii must also remain finite.

`GPUFocalStatistics` requires one terminal output at minimum. Minimal selections are
`output: {mean}`, `{sum}`, `{min}`, `{max}`, `{range}`, `{standardDeviation}`, or `{counts}`.
Each float output is in the input value unit; counts is a uint32 valid-cell count. Radius and
`maximumRadius` use cells. Windows clip at physical edges and skip invalid neighbors by default:
for `[1, NaN, 3]` and radius 1, means are `[1, 2, 3]` and counts `[1, 2, 1]`. The missing center
is filled unless `propagateCenterNoData` is enabled.
