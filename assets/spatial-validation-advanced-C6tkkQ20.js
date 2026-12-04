var e={slug:`api/gpu-spatial-analysis/spatial-validation-advanced`,title:`Spatial fold designs and nested interpolation validation`,html:`<h1 id="spatial-fold-designs-and-nested-interpolation-validation">Spatial fold designs and nested interpolation validation</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>The <code>knndm</code> row and four-word kNNDM diagnostics below cover the discrete candidate routes. See
<a href="#continuous-range-knndm">Continuous-range kNNDM</a> for the square-block search and its outputs.</p>
<p><code>GPUSpatialCrossValidation</code> deals blocks to folds in a seeded random order (rank of a per-block Philox draw, modulo the fold count) when <code>design</code> is omitted. The optional design consumes resident covariates and prediction locations; outcomes are never an input to fold construction. All coordinates and exclusion distances use native planar units; an optional <code>spatialContext</code> accepts only the default planar context. Reference tier: fold designs are one serial invocation (256 rows; 64 for NNDM) and buffered masks cost O(folds * rows^2) at up to 65,536 rows and 64 folds. <code>bufferDistance</code> is finite and in [0, 1e18] native planar units on every GPU route. Fold-major training/testing masks remain the estimator boundary. Supplied <code>design.mode</code> accepts only <code>groups</code>, <code>environmental</code>, <code>nndm</code> or <code>knndm</code>; omit <code>design</code> for seeded block folds.</p>
<table>
<thead>
<tr>
<th>Design</th>
<th>Executed contract</th>
<th>Bounds and distinctions</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>groups</code></td>
<td>Sort distinct valid numeric group IDs, assign rank modulo fold count, preserve every group</td>
<td>At most 256 rows. Matches blockCV 4.0.1 <code>cv_group(balance=FALSE)</code> including leave-group-out. Seed does not change fixed group ranks.</td>
</tr>
<tr>
<td><code>environmental</code></td>
<td>Complete-row feature scaling, deterministic farthest-first seeds, Lloyd assignment/centroid iterations</td>
<td>At most 256 rows, eight feature columns and 16 clusters; 1–1024 iterations. Standardization uses sample mean/SD of supplied complete rows, not raster-wide moments. Constant columns contribute zero; insufficient distinct centers/empty clusters fail explicitly. blockCV partition comparison uses <code>cv_cluster(scale=FALSE)</code> on extracted covariates and compares memberships up to label permutation. R's Hartigan-Wong/random initialization is not replicated.</td>
</tr>
<tr>
<td><code>nndm</code></td>
<td>Leave-one-out nearest-neighbor distance-distribution matching with the prediction domain, bounded maximum distance and minimum retained training proportion</td>
<td>At most 64 complete sample rows and 256 prediction locations; fold count equals sample count. <code>minimumTrainingFraction</code> must be in <code>(0, 1)</code>. Direct blockCV <code>cv_nndm</code> radii and masks agree, including strict training distance <strong>greater than</strong> the final boundary defined by the retained neighbor. The upstream minimum-proportion rule operates during neighbor deletion; final boundary exclusion can retain fewer rows when distances tie.</td>
</tr>
<tr>
<td><code>knndm</code></td>
<td>Score every valid resident candidate partition by empirical 1-Wasserstein distance between test-to-training and prediction-to-training nearest distances; choose the lowest score subject to nonempty folds and maximum fold fraction</td>
<td>At most 256 sample/prediction rows and 64 candidates. <code>maximumFoldFraction</code> must be in <code>(1 / foldCount, 1)</code>. Omitted candidates generate deterministic seeded farthest-first/Lloyd spatial partitions (up to 16 folds). Caller-supplied partitions can instead come from any resident clustering graph. Direct blockCV hierarchical candidate partitions and <code>cv_knndm</code> selected partition/objective are verified. Automatic generation is a bounded Lloyd restart search, not blockCV's hierarchical/overcluster/merge ladder or its KS-test random fallback.</td>
</tr>
</tbody>
</table>
<p><code>design.diagnostics</code>, when supplied, contains <code>[status, iterations, objective, selectedCandidate]</code>; NNDM appends one exclusion radius per source row. Status is 0 success, 1 invalid/incomplete required inputs or nonfinite distance/objective arithmetic, 2 infeasible clustering/partition, or 3 exhausted Lloyd iterations. Unused objective/candidate fields are NaN. Failed designs publish <code>0xffffffff</code> folds and empty masks, so existing per-fold status reports empty training/testing. NNDM and kNNDM require all sample and prediction positions to be finite and unmasked; environmental/group designs explicitly omit masked/incomplete rows. Deterministic initialization, seed, candidate order and returned folds provide replay provenance. Candidate ties choose the lowest index. No CPU clustering, distance matching, readback or fitted-outcome reuse occurs.</p>
<p>The CPU twin honors an explicit <code>design.maximumIterations</code>. An exhausted environmental
budget publishes design status 3, missing folds, empty masks and per-fold status 3; it does not
continue to convergence. When omitted, CPU environmental clustering and generated kNNDM
restarts retain their original convergence default. GPU clustering defaults to 100 steps.
The CPU kNNDM route accepts at most 16,777,216 candidates. CPU fold masks, fold counts,
environmental feature tables and kNNDM candidate tables each cap at 4,294,967,295 entries.
The GPU NNDM route accepts <code>maximumDistance</code> in [0, 1e18] native planar units.
Failed NNDM designs publish zero for every exclusion radius on both CPU and GPU, including
when a GPU diagnostics buffer is reused across submissions.</p>
<p>Buffer membership on both CPU and GPU is inclusive Euclidean distance on the stored float32
coordinates: a training row at distance at most <code>bufferDistance</code> from a testing row is excluded.
Clear comparisons use a fast path; ambiguous boundaries use a residual-preserving exact
comparison of squared coordinate differences. For <code>(0,0)</code> and <code>(1,2^-13)</code>, the exact squared
distance is <code>1 + 2^-26</code>, strictly outside buffer 1, even though the displayed float32 distance
is 1. With one row in each fold, training is <code>[0,1,1,0]</code> and fold status is <code>[0,0]</code>.</p>
<p>NNDM independently compares each candidate training row against the neighbor defining its
matched boundary, using the stored coordinates rather than the rounded diagnostic radius.
Initial neighbor ordering, replacement after deletion and final neighbor recovery also resolve
ambiguous rounded-distance ties from the stored coordinates. For <code>(0,0)</code>, <code>(1,2^-13)</code>, <code>(1,0)</code>,
the last row defines the first row's boundary even though both displayed distances are 1;
with zero maximum matching distance and buffer, fold 0 retains training <code>[0,1,0]</code>.
It also applies the configured buffer comparison. A row is excluded if either inclusive
comparison holds; retained training rows are strictly beyond both boundaries. The explicit
buffer remains a minimum separation when matching stops earlier. Diagnostic radii report the
matched distances for inspection; using those displayed radii to rebuild masks can change
boundary membership. The defining neighbor is excluded even if its displayed radius rounds down.</p>
<p>Environmental GPU clustering materializes a lossless feature shift in a separate GPU pass
before moment and centroid accumulation, including when <code>standardize: false</code>. It tries the
first usable value and then the minimum as origins, checking a bit-exact rounded round trip
for every usable value. If neither shift preserves the packed inputs, it copies raw coordinates
instead; centering must not merge distinct groups. The Lloyd kernel reads only this materialized
matrix, keeping any removed translation outside its centroid arithmetic. Centroid updates sum
rounded deviations from the current centroid, including on the raw-coordinate fallback.
Each centroid retains a fixed cluster-local origin and a separate residual: seeding and
assignment subtract the origin, then the residual, before dividing by the sample SD. Updates
accumulate unscaled deviations into the residual rather than rounding a fractional update into
the origin. Distances are compared as scaled Euclidean norms before they are squared for the
objective, so a representable nonzero separation does not vanish merely because its square
underflows. Thus standardization
does not merge the distinct constant groups <code>[3,a,b,3,3,b,b,b]</code>, with <code>a = f32(0.1)</code> and
<code>b = a + 2^-25</code>: seed 0 yields folds <code>[0,1,2,0,0,2,2,2]</code>, design status 0 and zero objective.
For <code>u=2^-23</code>, <code>[0,1,1+u,1+2u,1+2u,1+2u,1+4u]</code> retains folds <code>[0,2,2,1,1,1,1]</code>;
the two nonzero centroids are <code>1+0.5u</code> and <code>1+2.5u</code>, with unstandardized SSE <code>3.5u²</code>.
For <code>h=2^-78</code>, <code>[0,h,1,0,h,1]</code> retains <code>[0,2,1,0,2,1]</code> and zero objective.
Constant groups therefore have exactly zero updates even when float32 division uses an
approximate reciprocal; repeated raw-coordinate sums could otherwise erase a distinct group.
Disabling standardization
removes scale normalization, rather than the numerical centering. Each design reserves
<code>rows * featureCount</code> float32 scratch values (two columns per generated kNNDM restart).
Originally unusable rows remain excluded. The raw fallback retains finite rows whose subtraction
would overflow; nonfinite fitting distances still report arithmetic failure rather than dropping rows.</p>
<p>The fold contributor, both CPU/GPU named operations and the pure CPU function capture their declared configuration
before validation. Each inherited getter is read once. Design options, output maps and spatial
context/frame metadata retain their construction values through later lowering and execution;
changing the caller's objects does not change the folds or redirect outputs. Input GPU buffers
and CPU input rows remain per-execution data.</p>
<p><code>GPUSpatialCrossValidatedOLS</code> evaluates each held-out fold with training-only centers, slopes and
the correction for rounded means. Its fold-major predictions use the same centered primitive as
OLS fitted values, preserving response-level detail with large coordinate-like predictors. The
published fold coefficients retain the raw intercept representation.
Each fit accepts 1–15 predictors and inherits its fold design's row and fold limits.
The recipe captures fold counts, design/context metadata and nested input/output view maps at
construction. Editing the caller's configuration later does not change the validated graph;
write input buffers to change per-frame data, or construct a new recipe to change topology.
Its metric status reports bit1 for no scored rows, bit2 for missing outcomes/predictions,
bit4 for undefined R² and bit8 for nonfinite metric arithmetic. Arithmetic failure preserves
scored/missing counts and returns NaN for all four aggregate metrics. Every fold-design
input and diagnostic is included in the recipe's input/output alias checks.
Held-out R² uses the variance of scored observations, accumulated as deviations from the first
scored observation. Translating representable outcomes and predictions together therefore retains
the same centered variance and metrics, including when the raw mean loses a half-step in float32.</p>
<h2 id="continuous-range-knndm">Continuous-range kNNDM</h2>
<p><code>GPUSpatialCrossValidation</code> can choose a square block side length over caller-supplied
effective ranges from a separate variogram analysis. Supply packed planar sample and prediction
positions in the same native units as the range. Use this <code>design</code> with the existing fold,
training and testing outputs.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialValidationDesign} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> predictionPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> design</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'knndm'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  candidateMethod: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'continuous-range'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  predictionPositions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rangeSearch: {minimumRange: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumRange: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">satisfies</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialValidationDesign</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>Omit <code>design.candidates</code> and <code>design.candidateCount</code>. The default <code>rangeTolerance</code> is one
thirty-second of the encoded span with a floor of <code>2^-100</code>. The default
<code>rangeSearch.maximumIterations</code> is 33 evaluations, including the endpoints. Equal encoded bounds
require one evaluation when the search runs. <code>maximumFoldFraction</code> defaults to 0.8 and must lie
in <code>(1 / foldCount, 1)</code>. The default maximum fold load is <code>floor(rowCount * maximumFoldFraction)</code>.</p>
<p>The one-sided Kolmogorov–Smirnov gate compares the leave-one-out sample nearest-neighbor
empirical CDF with the prediction-to-sample nearest-neighbor empirical CDF using
<code>D+ = max(F_loo - F_pred)</code>. It computes the conditional upper tail under uniform relabelling of
the pooled observations and advances each CDF through complete groups of equal distances. For
<code>p >= 0.05</code>, including equality by exact permutation counts, the route ranks rows by seeded
Philox keys with ties by row index and cycles them through the folds. This assignment also
honors the maximum fold load.</p>
<p>For <code>p &#x3C; 0.05</code>, the search evaluates the endpoints and then midpoint levels from lower to higher
range within each level. It anchors half-open square cells at the componentwise sample minimum.
It visits occupied cells in descending row count with ties by x then y cell ordinal, assigning
each whole cell to the lightest fold with ties by fold ID. A candidate with an empty fold or a
fold over the load cap is ineligible. Among eligible evaluated candidates, it minimizes the
empirical Wasserstein-1 distance between test-to-training and prediction-to-sample nearest
distances before buffering. Equal scores select the smallest evaluated range. The route leaves
the supplied block IDs intact and derives the partition from positions. The selected folds feed
the existing inclusive buffer and per-fold empty-set reporting, including in
<code>GPUSpatialCrossValidatedOLS</code>.</p>
<p>Use <code>getGPUSpatialBlockRangeParameterValues(rangeSearch, rowCount, seed, maximumFoldFraction)</code>
to pack a <code>design.parameters</code> view of <code>GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH</code> (five) uint32
words. The words hold the minimum range, maximum range and tolerance as float32 bit patterns,
followed by the uint32 seed and maximum fold load. Buffer updates override the defaults on each
execution. The evaluation budget, row counts, fold count and optional view presence are fixed at
construction. <code>GPUSpatialCrossValidationOperation</code> and <code>CPUSpatialCrossValidationOperation</code>
use graph-value names for <code>design.parameters</code>, <code>design.diagnostics</code> and the individual
<code>design.status</code> destinations. <code>computeSpatialCrossValidationOnCPU</code> accepts the same packed words
in <code>input.rangeParameters</code> and returns <code>searchStatus</code> as one-word arrays alongside its per-fold
<code>status</code> array.</p>
<p>The optional <code>design.diagnostics</code> view holds six float32 words
<code>[status, iterationCount, objective, range, ksStatistic, ksPValue]</code>. Status 0 publishes a
partition, 1 indicates invalid input or arithmetic failure, and 2 indicates that no eligible
partition was found. Failure publishes <code>0xffffffff</code> folds, empty masks and NaN objective and
range. A successful random assignment publishes its own pre-buffer objective and a NaN range.
The published p-value is a floating-point diagnostic.</p>
<table>
<thead>
<tr>
<th><code>design.status</code> field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Range evaluations attempted, including ineligible candidates. Zero on the random branch.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when the nominal spacing is reached or a feasible random assignment completes. Check diagnostic status for feasibility.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when the evaluation budget ends before the nominal spacing is reached. A feasible design can still be published.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One when the search samples a nonzero span. The reported spacing applies to the sampled grid and the score can be flat between changes in cell membership.</td>
</tr>
</tbody>
</table>
<p>Each optional status destination is a one-row uint32 view. All sample and prediction positions
must be finite, and a masked sample invalidates the design. Positive distances below the
smallest normal float32 or distances outside the finite float32 range can invalidate scoring.
The GPU route accepts 2–64 samples, 1–256 predictions, 2–16 folds up to the sample count and
2–129 range evaluations. Encoded ranges and spacing are in <code>[2^-100, Math.fround(1e18)]</code>.
The grid search requires each sample offset divided by the minimum range to be below <code>2^24</code>
on the GPU. A parallel pass builds at most 20,480 float32 distances in query-major order,
with sample queries first. The serial search uses nine float32 state words and five packed
parameter words. The CPU route uses float64 geometry, checks cell ratios against the safe-integer
limit, caps its square sample-distance table at 4,294,967,295 entries, and accepts up to
16,777,216 evaluations. Float32 geometry and summation can change decisions near cell, distance
or objective ties.</p>
<h3 id="occupied-square-block-polygons">Occupied square-block polygons</h3>
<p>Set <code>design.polygons</code> on <code>mode: 'knndm'</code> with <code>candidateMethod: 'continuous-range'</code>.
The GPU route supports 2–64 samples, 1–256 prediction rows, 2–16 folds up to the sample
count, and a budget of 2–129 range evaluations. <code>design.polygons.capacity</code> is an integer
from 1 through the sample count. Both routes also require <code>10 * capacity &#x3C;= 0xffffffff</code>
for the packed coordinate word count.</p>
<p>Supply caller-owned packed views with these exact shapes. The named
<code>GPUSpatialCrossValidationOperation</code> and <code>CPUSpatialCrossValidationOperation</code> forms use
graph-value names instead of views. <code>computeSpatialCrossValidationOnCPU</code> takes
<code>design.polygons: {capacity}</code> and returns the same layout as typed arrays in <code>result.polygons</code>.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Shape</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>geometry.kind</code></td>
<td><code>'polygons'</code></td>
</tr>
<tr>
<td><code>geometry.positions</code></td>
<td><code>5 * capacity</code> rows of <code>float32x2</code></td>
</tr>
<tr>
<td><code>geometry.featureOffsets</code>, <code>geometry.polygonOffsets</code>, <code>geometry.ringOffsets</code></td>
<td><code>capacity + 1</code> rows of <code>uint32</code> each</td>
</tr>
<tr>
<td><code>sourceFeatureRows</code>, <code>foldIds</code></td>
<td><code>capacity</code> rows of <code>uint32</code> each</td>
</tr>
<tr>
<td><code>status.count</code>, <code>status.requiredCount</code>, <code>status.overflow</code>, <code>status.complete</code>, <code>status.unresolvedCount</code></td>
<td>One <code>uint32</code> row each</td>
</tr>
</tbody>
</table>
<p>The grid uses the componentwise minimum sample position as its origin and the winning trial's
range and half-open cell assignments. Each output feature has one counterclockwise ring,
starting at the lower-left corner and repeating its first vertex. The smallest sample row
identifies the occupied block within that frame. Rings appear in ascending order of those rows.
<code>foldIds[i]</code> is the block's zero-based test fold. Unused lineage slots contain <code>0xffffffff</code>.</p>
<p>The live position rows for slot <code>i</code> start at <code>5 * i</code>. At index <code>i</code>, the feature and polygon
offsets both hold <code>min(i, status.count)</code> and the ring offset holds <code>5 * min(i, status.count)</code>.
The repeated terminal offsets keep the unspecified coordinate tail outside every live ring.</p>
<p><code>status.count</code> is the number of emitted rings. <code>requiredCount</code> counts representable occupied
squares before capacity truncation. <code>overflow</code> is one when capacity drops whole rings.
<code>unresolvedCount</code> counts occupied squares whose published float32 bounds are non-finite,
collapse, or exclude any assigned sample. Lower edges are inclusive and upper edges are
exclusive. Unresolved squares are omitted. The selected range, fold assignments, KS diagnostics
and fold masks used by <code>GPUSpatialCrossValidatedOLS</code> follow the same search and assignment rules.</p>
<p><code>complete</code> is one when the design succeeds and there are no unresolved or truncated squares.
A successful seeded random fallback writes zero counts and offsets and sets <code>complete</code> to one.
An invalid or infeasible design writes zero counts and offsets and sets <code>complete</code> to zero.
Geometry completeness is independent of search convergence. Capacity and destination shapes are
fixed at construction, and coordinates and packed range parameters may change on replay.
The CPU and GPU can select different partitions near their arithmetic boundaries.</p>
<h2 id="nested-variogram-and-bandwidth-selection">Nested variogram and bandwidth selection</h2>
<p><code>GPUNestedInterpolationValidation</code>: omitted mode and <code>mode: 'tiled'</code> support at most 4,096
observations total; <code>mode: 'reference'</code> supports at most 256 observations total. Both routes
support 2–32 local neighbors per fit and retain the fold, candidate and device limits below.</p>
<p><code>GPUNestedInterpolationValidation</code> takes explicit outer <code>training</code>/<code>testing</code> masks, inner block IDs and a finite candidate ladder. Each candidate is either an ordinary-kriging covariance/variogram specification (<code>model</code>, effective <code>range</code>, <code>sill</code>, <code>nugget</code>) or an RBF kernel with inverse bandwidth <code>epsilon</code> and smoothing. This is discrete predictive hyperparameter selection: it does not run an unbounded continuous optimizer or silently fit an empirical variogram on the complete dataset.</p>
<p>The contributor, named CPU/GPU operations and pure CPU function capture declared settings before
validation. Candidate arrays, candidate options, covariance maps and output maps are copied and
frozen; inherited getters are read once. Later edits to the caller's settings cannot change the
selected model, its topology or its output destinations. Views retain their identities and input
row/buffer contents remain live for subsequent executions.</p>
<p>For every outer fold the graph:</p>
<ol>
<li>Rejects intersecting outer training/testing masks and excludes nonfinite training responses.</li>
<li>Constructs inner block folds and optional buffers <strong>inside the outer training mask</strong>.</li>
<li>Fits every candidate separately on each inner training mask. Only inner held-out responses enter its score.</li>
<li>Selects the lowest complete inner MSE. Any missing inner prediction invalidates that candidate, so missing coverage cannot improve its score.</li>
<li>Fits candidates using only outer training observations, publishes the selected model's outer test predictions, and computes held-out coverage, MSE, MAE, signed prediction-minus-observation bias and R².</li>
</ol>
<p>Changing outer held-out responses changes the outer metrics but leaves that fold's candidate scores, selected index and predictions unchanged. Changed-buffer replay verifies this invariant. Kriging observations are packed with per-fit validity; RBF excluded responses are NaN. Existing local solvers retain rank, capacity and missing-neighborhood failure semantics. An empty inner test fold contributes no observations; all-empty inner validation cannot select a model. No complete candidate yields selected index <code>0xffffffff</code> and missing predictions.</p>
<p>Held-out outcome variance is accumulated around an observed origin in each tile and merged in
centered coordinates. This retains representable response differences when the outcome offset
is large: observations <code>[10000000, 10000001]</code> with predictions <code>[10000001, 10000002]</code> have
MSE 1 and R² −3, just as their copies shifted down by 10000000 do.</p>
<p>The single-invocation selection scans at most 16 candidate scores per outer fold. The metric merge
scans at most 64 tile partials per outer fold: the 4,096-observation total limit and tile width of
at least 64 rows on multi-tile default/tiled routes enforce that bound (the final tile can have
fewer live rows). Omitted mode retains one tile for at most 256 observations; explicit tiled mode
uses the tile layout even for small inputs. Reference mode merges one tile of at most 256 rows. These bounded loops
retain their reviewed contract allowances at their source call sites.</p>
<p>Bounds are 4,096 observations total by default/tiled (256 total with <code>mode: 'reference'</code>), 2–16 outer folds, 2–8 inner folds per outer fold, 1–16 candidates per ladder and 2–32 local neighbors per fit. <code>innerBufferDistance</code> is finite and in [0, 1e18] native planar units on both routes. Work scales with the product of these counts; a supported bound is not a latency guarantee. Outputs are caller-owned. Prediction rows outside the outer test mask are NaN. Status bit1 marks overlapping outer masks, bit2 no selected candidate, bit4 missing held-out predictions bit8 an empty held-out set and bit16 nonfinite held-out metric arithmetic (the four aggregate metrics become NaN). Undefined R² is NaN when the held-out outcome variance is zero.</p>
<p>The independent reference generator is <code>modules/analysis/test/oracles/spatial-validation-advanced.R</code>, pinned to blockCV 4.0.1. <code>spatial-validation-advanced.spec.ts</code> compares real native GPU results against that fixture, tests complete test coverage, disjoint masks, invalid/empty/exhausted designs, automatic kNNDM generation and nested changed-input leakage invariance. Independent NumPy 2.2.6 bordered covariance solves and SciPy 1.15.3 RBFInterpolator verify every nested candidate score, chosen model, held-out prediction and metric. Maximal shader options have their own kernel-audit cases.</p>
<p>The resident graph is limited to 32,768 estimated command nodes. The CPU nested-search route
accepts at most 16,777,216 observations so count outputs stay exact. CPU prediction,
inner-mask, candidate-score and metric array lengths each cap at 4,294,967,295.</p>
<p>{/* lens:GPUNestedInterpolationValidation */}</p>
<p><a href="/luma-contributors/fn/nested-interpolation-validation">View Nested interpolation validation (result)</a></p>
<p><a href="/luma-contributors/fn/nested-interpolation-validation">View Nested interpolation validation (graph)</a></p>
<h2 id="conformal-prediction-intervals">Conformal prediction intervals</h2>
<p>Both conformal contributors read declared construction fields once, including inherited getters,
and capture the calibration, query, neighbor and output maps. Replacing fields on the caller's
configuration after construction does not redirect the graph. GPU views retain their identity:
write their buffers and the parameter buffer to update each frame's scores and intervals.</p>
<p><code>GPUConformalPredictionIntervals</code> and <code>GPUGeoConformalPredictionIntervals</code> compute intervals from held-out predictions. Coverage claims require the statistical assumptions below; the contributors cannot verify them from numerical views. The calibration scores are <code>R_i = |y_i - prediction_i| / scale_i</code>, where <code>scale_i</code> is optional (for example the kriging standard deviation). The held-out predictions come from the fold-major <code>predictions</code> of <code>GPUSpatialCrossValidatedOLS</code>, or from one holdout model. Pass the fold of each row (<code>GPUSpatialCrossValidation</code> <code>output.folds</code>) as <code>calibration.folds</code>; a row with an unassigned fold, a non-finite value or a false mask is excluded.</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Interval</th>
<th>Coverage assumptions and limits</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUConformalPredictionIntervals</code>, <code>foldCount</code> 1</td>
<td>Split conformal: <code>p -+ s R_(r)</code> with <code>r = ceil((1 - alpha)(n + 1))</code></td>
<td>A common scoring rule fitted independently of calibration/test rows, and exchangeable scores: at least <code>1 - alpha</code>; at most <code>1 - alpha + 1/(n + 1)</code> with almost surely distinct scores</td>
</tr>
<tr>
<td><code>GPUConformalPredictionIntervals</code>, <code>foldCount</code> above 1</td>
<td>CV+: lower is the <code>floor(alpha (n + 1))</code>-th smallest of <code>p_k(i) - s R_i</code>, upper the <code>ceil((1 - alpha)(n + 1))</code>-th smallest of <code>p_k(i) + s R_i</code> (Barber et al. 2021)</td>
<td>The CV+ theorem requires balanced, data-independent folds and permutation-invariant fitting on each training complement; the finite-sample bound depends on calibration size and fold count. No universal bound for arbitrary group/spatial folds.</td>
</tr>
<tr>
<td><code>GPUGeoConformalPredictionIntervals</code></td>
<td>Weighted quantile of the neighbouring scores with the query's own weight as a point at infinity (Lou, Luo and Meng 2024, on Tibshirani et al. 2019)</td>
<td>Approximate; local when the weights reflect the exchangeability structure</td>
</tr>
</tbody>
</table>
<h3 id="gpuconformalpredictionintervals"><code>GPUConformalPredictionIntervals</code></h3>
<p>The global route accepts 1–64 folds, subject to the device binding and sort limits.</p>
<p>The CV+ finite-sample result is Barber et al. (2021), Theorem 4; an unqualified <code>1 - 2 alpha</code>
bound omits both its assumptions and fold-count correction. Spatial/group membership derived
from observations generally violates the data-independent fold design. Such callers can report
the computed intervals and measured held-out coverage; they need a separate justified theorem
or evaluation design to claim coverage for new observations. Exchangeable row order alone is
insufficient. For example, take 32 zero outcomes in eight groups of four, hold out one query,
and fit leave-group-out models predicting 1 for a group represented in training, 0 otherwise.
Every calibration residual is zero, while each query has three zero and 28 unit candidates.
At alpha 1/4, ranks 8 and 24 give [1,1], covering 0 of the 32 possible zero outcomes.
The exhaustive enumeration is in conformal-validation-audit.node.spec.ts; the device spec
checks the same endpoint calculation. Endpoints and ranks are unchanged by this clarification.</p>
<p>Ties can increase split-conformal coverage above the stated distinct-score upper bound. For example, seven calibration scores equal to one, prediction zero and <code>alpha = 0.25</code> give <code>[-1, 1]</code> with status 0. An exchangeable population always equal to one has coverage 1, exceeding <code>1 - alpha + 1/(n + 1) = 0.875</code>; the lower coverage guarantee still holds.</p>
<p><code>alpha</code> is a per-frame parameter: write <code>getGPUConformalPredictionParameterValues({miscoverage, selfWeight})</code> into a <code>GPUParameterBuffer</code> between encodings to change it without recompiling. Calibration scores are sorted once by (fold, score) with the shared stable radix sort. Each query then finds its exact order statistic by a 32-step bisection over the float32 keys of the candidate values, with one binary search per fold, so no loop runs over the calibration rows and a query costs <code>32 x folds x log n</code> comparisons. A rank outside <code>[1, n]</code> gives an unbounded side (<code>-Infinity</code> or <code>Infinity</code>) with a status bit instead of a clamped value.</p>
<p>The ranks are exact integers for the packed float32 <code>alpha</code>: the shader multiplies its significand by the integer <code>n + 1</code> using 64-bit integer words, then shifts to obtain <code>lowerRank = floor(alpha (n + 1))</code> and uses <code>upperRank = n + 1 - lowerRank</code>. There is no rank slack or snapping to a nearby decimal. For example, <code>alpha = 0.1</code>, <code>n = 99</code> gives ranks 10 / 90; <code>alpha = 0.7</code>, <code>n = 9</code> gives 6 / 4 because float32 0.7 is slightly below 7/10. The coverage statements refer to the packed alpha. At <code>n = 8,388,607</code>, <code>alpha = 0.25</code>, the exact ranks are 2,097,152 / 6,291,456. Use <code>getConformalPredictionRanks(n, alpha)</code> to inspect ranks on the CPU without allocating calibration rows. The global contributor accepts at most <code>GPU_CONFORMAL_MAXIMUM_CALIBRATION_COUNT</code> (4,294,967,294) calibration rows so that <code>n + 1</code> fits uint32; storage and sort limits can impose smaller bounds. Localized intervals retain a 2^-20 relative tolerance on their approximate float32 weighted-quantile threshold. Interval arithmetic is float32 (<code>p + s R</code>), so with a non-power-of-two <code>scale</code> the bound can differ from a binary64 evaluation by one ulp.</p>
<p>CV+ selects among computed candidates using ordered integer float32 keys, with both signed zeros
treated as the same tie and published as positive zero. Integer comparisons keep the search exact
at zero even on devices that flush subnormal float comparisons to zero.</p>
<p>Localized weighted quantiles preserve positive finite weight bits during entry filtering,
including positive subnormals. All neighbor and self masses are scaled by 2^-64 when their
maximum is at least 2^64, or by 2^128 when that maximum is positive and below 2^-64.
Subnormal inputs are decoded from their integer significands before arithmetic, so uniformly
tiny weights become normal values without a device-dependent flush to zero. These common
power-of-two factors prevent overflow and preserve uniformly small masses. Equal-weight ranks
still use the exact integer path; ordinary masses retain their arithmetic. Extremely small
relative masses can still underflow in float32, and the weighted-threshold tolerance still applies.</p>
<p><code>status</code> per query has bit1 for an unbounded lower side, bit2 for an unbounded upper side, bit4 for a nonfinite query prediction or a scale that is not finite and positive (the interval is NaN), bit8 for no usable calibration row, and bit16 (localized only) when a query has more than 256 neighbour entries and the tail was dropped. <code>output.calibrationCount</code> holds the number of usable calibration rows.</p>
<p>For localized intervals, bit16 (<code>GPU_CONFORMAL_STATUS_NEIGHBORS_TRUNCATED</code>) means the supplied
CSR row span itself exceeded the internal 256-entry cap; only that span's first 256 entries
were considered. A nonzero <code>neighbors.status.overflow</code> or <code>neighbors.status.candidateOverflow</code>,
or a supplied zero <code>neighbors.status.complete</code> certificate, sets bit32
(<code>GPU_CONFORMAL_STATUS_INPUT_INCOMPLETE</code>) and suppresses both endpoints to NaN with the lower/upper
unbounded bits cleared, even for a span
shorter than 256. Both bits can be set. Clearing the loss flags and restoring any supplied
certificate permits recomputation on a later submission. Carry the
search's loss views with its neighbor buffers. <code>neighbors.status.requiredCount</code> is refused by
this contract: first verify it fits the neighbor slot capacity, then omit that port and supply
the two loss flags. For <code>converged</code>, <code>iterationLimitReached</code> or <code>unresolvedCount</code>, verify
the neighbor lists are complete before construction and omit those status views. Decode
independent bits with <code>decodeConformalStatus(numberOrReadback)</code>,
which accepts a numeric word, <code>Uint32Array</code>, <code>Uint8Array</code> or <code>ArrayBuffer</code>, validates whole-word
length and preserves byte slices. It returns the six independent boolean fields <code>lowerUnbounded</code>,
<code>upperUnbounded</code>, <code>invalidQuery</code>, <code>noCalibration</code>, <code>neighborsTruncated</code> and <code>inputIncomplete</code>.
Neither bit16 nor bit32 establishes complete local coverage.</p>
<p>{/* lens:GPUConformalPredictionIntervals */}</p>
<p>{/* parameters: GPUConformalPredictionIntervals generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuconformalpredictionintervals-parameters"><code>GPUConformalPredictionIntervals</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUConformalPredictionIntervals</code>.</p>
<ul>
<li>Packer: <code>getGPUConformalPredictionParameterValues(settings)</code>, writes <code>GPU_CONFORMAL_PREDICTION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUConformalPredictionParameterValues</code>:</p>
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
<td><code>miscoverage</code></td>
<td><code>number</code></td>
<td>Target miscoverage <code>alpha</code> in the open interval (0, 1); coverage depends on the fold, fitting and exchangeability assumptions documented by the contributor.</td>
</tr>
<tr>
<td><code>selfWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Localized intervals only: weight of the query location itself in the weighted quantile, the kernel value at distance zero. Default 1, right for kernels scaled so that <code>K(0) = 1</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugeoconformalpredictionintervals"><code>GPUGeoConformalPredictionIntervals</code></h3>
<p>The localized contributor takes a compressed-sparse-row neighbour list per query (<code>offsets</code>, <code>indices</code>, <code>weights</code>; at most 256 entries are used per query) with kernel weights from any neighbour search, and uses one model (<code>foldCount</code> 1). An entry that is out of range, excluded or has a zero, negative or non-finite weight is skipped. When every usable weight equals the positive <code>selfWeight</code>, the quantile uses the global contributor's exact packed-alpha rank over those same usable entries. Both bounds and the unbounded status bits therefore agree, including at decimal boundaries: 49 scores <code>1..49</code>, prediction zero and alpha 0.02 produce <code>[-Infinity, Infinity]</code> with status 3 for both contributors. This equivalence is independent of the common weight's magnitude; a truncated neighbour list still sets its truncation bit. Weights are summed in float32 in list order, so otherwise the weighted quantile retains its approximate float32 threshold.</p>
<p>Carry the producer's final-output and candidate-loss views with the CSR, as this helper does.
Pass resident inputs/parameters and caller-owned interval outputs in <code>searchProps</code> and
<code>intervalProps</code>. Search target rows must be the calibration rows in the same order; search query
rows must be the interval query rows. CSR offsets/indices are slot/calibration-row indices,
not caller IDs; weights and <code>selfWeight</code> use the same dimensionless kernel scale.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createTransientView, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNeighborSearch,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGeoConformalPredictionIntervals,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNeighborSearchProps,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeoConformalPredictionIntervalsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addLocalizedIntervals</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  searchProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUNeighborSearchProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  intervalProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUGeoConformalPredictionIntervalsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'neighbors'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  neighborCapacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> queryCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (searchProps.queryPositions </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">??</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> searchProps.positions).</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> search</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    offsets: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-offsets\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, queryCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    neighbors: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-neighbors\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborCapacity),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-weights\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborCapacity),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      overflow: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-overflow\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      candidateOverflow: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-candidate-overflow\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNeighborSearch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">searchProps, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-search\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: search}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeoConformalPredictionIntervals</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">intervalProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-intervals\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    neighbors: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      offsets: search.offsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      indices: search.neighbors,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      weights: search.weights,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        overflow: search.status.overflow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        candidateOverflow: search.status.candidateOverflow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> search;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>This exact search writes a requested candidate-loss flag as zero; passing it preserves the
same wiring contract when using a producer with bounded candidates. The helper does not request
<code>requiredCount</code>. For an existing producer that supplies it, complete that producer submission
and resolve any candidate loss first: retry its candidate stage until the requirement is exact,
rather than treating a retained-candidate lower bound as the full requirement. Read the exact
requirement and verify that it fits both index and weight slot capacities <strong>before
constructing</strong> this consumer. Grow the buffers and rerun the producer if needed. Then build a
new neighbors descriptor containing the three CSR views and both loss views, omitting
<code>requiredCount</code>; passing even a zero-valued requirement view is rejected. Keep the loss views
attached for later changed-input submissions. A fitting total slot requirement does not remove
the consumer's separate 256-entry limit per query (bit16). Upstream loss (bit32) suppresses the
whole interval. Clearing both producer loss flags and setting any supplied <code>status.complete</code>
certificate to one restores ordinary computation on the next submission. Bit16 still reports
any internal row-span truncation.</p>
<p>{/* lens:GPUGeoConformalPredictionIntervals */}</p>
<h3 id="conformal-verification">Conformal verification</h3>
<p><code>conformal-prediction-intervals.spec.ts</code> checks real GPU results against a brute-force reference that sorts every candidate value and derives ranks independently by multiplying packed float32 alpha by the small fixture count exactly in binary64 (split, CV+ with 64 folds, scales, masks, non-finite inputs, unbounded sides, the exact-integer rank cases, tied scores, and the localized quantile with dyadic weights). Coverage is verified by simulation with seeded replicates of one compiled graph. For split conformal with continuous scores, calibration coverage is Beta(r, n + 1 - r), so a replicate covering <code>m</code> test points has mean <code>r/(n + 1)</code> and variance <code>p(1 - p)/m + (1 - 1/m) Var(C)</code>; the spec requires the mean over 1000 replicates to lie within 4.5 standard errors of that mean for <code>n</code> 99 with <code>alpha</code> 0.1 and <code>n</code> 19 with <code>alpha</code> 0.05. A heteroscedastic case (noise standard deviation 0.2 on the left half and 2 on the right) shows global intervals covering the right half only about 80 percent while the localized intervals reach 90 percent in both halves.</p>
<p>Reference: the external oracle (the authors' GeoConformal code) is pending; the reference used is the binary64 order-statistic implementation above. Lou, Luo and Meng (2024) is cited for the definition only.</p>
<h2 id="area-of-applicability">Area of applicability</h2>
<p>Accepts at most 65,536 training rows and 16 predictors. The optional cross-validation input
accepts 1–64 folds.</p>
<p>The moment pass centers each predictor around a usable training value before computing
sample variance. Identical packed decimal predictors therefore have exact zero deviation and
publish the constant-predictor/no-threshold status instead of a spurious positive variance.
The moment pass scales very small columns up and very large columns down by powers of two
before centering and accumulating squared deviations. The large-column guard accounts for
the training row count. Standardization uses the same scale for training and query values.</p>
<p><code>GPUAreaOfApplicability</code> captures declared construction fields once, including inherited getters,
and copies its cross-validation and output maps. Replacing predictor counts, fold metadata or
output views in the caller's objects after construction cannot alter the validated graph.
Training/query/weight/mask views remain live GPU inputs with their original identities.</p>
<p><code>GPUAreaOfApplicability</code> computes the dissimilarity index (DI) and the area of applicability (AOA) of Meyer and Pebesma (2021), following the definition of the R package CAST 1.2.0 (GPL: used as a definition and test oracle only, no code is copied). Predictors are standardized with the sample mean and standard deviation (<code>n - 1</code>) of the usable training rows and multiplied by optional variable-importance weights. The index of a point is its Euclidean distance to the nearest training point divided by <code>meanDistance</code>, the mean over training rows of their mean distance to all other training rows. With <code>crossValidation</code> (the <code>folds</code> and fold-major <code>training</code> masks of <code>GPUSpatialCrossValidation</code>) a training point's nearest neighbour is searched among the training rows of the fold in which it is held out, so a spatial buffer is honored; without it every other row is a candidate. The threshold is <code>min(Q3 + 1.5 IQR, max)</code> of the training indices, with type 7 quartiles as in R <code>quantile</code>, and a query row is inside the area when its index is at most the threshold. <code>summary</code> holds <code>[meanDistance, threshold, usableTrainingRows, scoredTrainingRows, Q1, Q3]</code>; <code>status</code> has bit1 for fewer than two usable rows, bit2 for a predictor without variance and bit4 for no scored training row.</p>
<p>Differences from CAST: Euclidean distance only; categorical predictors must be supplied as dummy columns; a training row held out in no fold or without a neighbour is left out of the threshold (CAST would give it an infinite index); rows with non-finite predictors are unusable. A query with no finite computed squared distance publishes NaN dissimilarity and applicability 0, including when every squared distance overflows float32. The distances are exhaustive and in float32: the training pass costs <code>O(rows^2 x predictors)</code> (at most 65,536 rows and 16 predictors) and each query row <code>O(rows x predictors)</code>. <code>area-of-applicability.spec.ts</code> compares real GPU results against a binary64 implementation of the CAST definition written independently of the kernels (with and without folds, buffered masks, weights, a row mask and non-finite entries), and checks two hand-computed examples, one of which exercises the maximum cap of the threshold. The R oracle is pending: R and CAST are not installed in the test environment.</p>
<p>{/* lens:GPUAreaOfApplicability */}</p>
<h2 id="measured-execution-envelopes">Measured execution envelopes</h2>
<p>The native Chromium WebGPU run recorded ten correctness-checked workloads on the Apple Metal-3 adapter. Timings include CPU encode, submit and queue completion. Warm medians use five repetitions after the first execution; source hashes, upload, compile, first-run, readback, three changed-input repetitions and caller/transient bytes are recorded in <code>dev-docs/evidence/spatial-validation-2026-10-23.json</code>. Shared device caches were not cleared; these observations are not latency guarantees or CPU speedup claims. GPU timestamps were unavailable for these runs.</p>
<table>
<thead>
<tr>
<th>Workload</th>
<th align="right">Warm median ms</th>
<th align="right">First execution ms</th>
<th align="right">Physical transient bytes</th>
</tr>
</thead>
<tbody>
<tr>
<td>validation-groups-64</td>
<td align="right">2.600</td>
<td align="right">53.900</td>
<td align="right">0</td>
</tr>
<tr>
<td>validation-groups-256</td>
<td align="right">5.200</td>
<td align="right">46.400</td>
<td align="right">0</td>
</tr>
<tr>
<td>validation-environmental-64</td>
<td align="right">0.400</td>
<td align="right">3.800</td>
<td align="right">0</td>
</tr>
<tr>
<td>validation-environmental-256</td>
<td align="right">0.700</td>
<td align="right">4.100</td>
<td align="right">0</td>
</tr>
<tr>
<td>validation-nndm-16</td>
<td align="right">0.500</td>
<td align="right">6.300</td>
<td align="right">1024</td>
</tr>
<tr>
<td>validation-nndm-64</td>
<td align="right">9.200</td>
<td align="right">23.600</td>
<td align="right">16384</td>
</tr>
<tr>
<td>validation-knndm-64</td>
<td align="right">3.400</td>
<td align="right">50.600</td>
<td align="right">1040</td>
</tr>
<tr>
<td>validation-knndm-256</td>
<td align="right">42.400</td>
<td align="right">148.600</td>
<td align="right">4112</td>
</tr>
<tr>
<td>nested-interpolation-12</td>
<td align="right">0.600</td>
<td align="right">28.100</td>
<td align="right">1584</td>
</tr>
<tr>
<td>nested-interpolation-256</td>
<td align="right">2.100</td>
<td align="right">270.900</td>
<td align="right">33792</td>
</tr>
</tbody>
</table>
<p>The 256-row nested measurement uses two outer folds, two inner folds, two candidates and four neighbors. Increasing these axes multiplies the fit count; maximal per-kernel capacities are separately audited, and the combined maximum graph is not a measured interactive workload. Automatic kNNDM measurements use four deterministic clustering candidates. Every workload validates disjoint masks or constant-function prediction and repeats after changing resident input values.</p>`};export{e as default};