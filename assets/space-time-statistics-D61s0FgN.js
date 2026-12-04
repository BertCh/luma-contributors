var e={slug:`api/gpu-spatial-analysis/space-time-statistics`,title:`Space-time weights, lagged and differential local Moran, cross-correlation`,html:`<h1 id="space-time-weights-lagged-and-differential-local-moran-cross-correlation">Space-time weights, lagged and differential local Moran, cross-correlation</h1>
<p>STX-02. This section belongs under <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics">operators-dynamics.md</a>; it lives in its own
file until that file is free of other edits. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Cube layouts are those of <code>GPUCubeLayoutTranspose</code>: <code>'cell-major'</code> is <code>cell * periodCount + period</code>,
<code>'period-major'</code> is <code>period * cellCount + cell</code>.</p>
<h2 id="space-time-weights-gpuspatialweightsalgebra-operation-spacetime">Space-time weights: <code>GPUSpatialWeightsAlgebra</code> operation <code>'spaceTime'</code></h2>
<p><code>T (x) W</code>: a spatial weights matrix <code>W</code> crossed with a temporal lag matrix <code>T</code>. The result is the ordinary
sparse <code>GPUSpatialWeights</code> CSR over <code>cellCount * periodCount</code> rows (ascending neighbor IDs per row), so the
permutation tests, <code>GPUSpatialLag</code>, global statistics and multiple testing read it unchanged.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeights, GPUSpatialWeightsAlgebraProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeightsAlgebra} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> periodCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsAlgebraProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsAlgebra</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'spaceTime'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weights, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// W over cellCount cells</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  periodCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  layout: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// or 'cell-major'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  lags: [{lag: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {lag: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, weight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, includeSelf: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// rows = cellCount * periodCount, with status.overflow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>Row (cell <code>i</code>, period <code>t</code>) lists, for each lag <code>l</code>, the cells <code>j</code> of row <code>i</code> of <code>W</code> at period <code>t - l</code> with
weight <code>T * w_ij</code>. Lag 0 is the contemporaneous neighborhood, lags above 0 look into the past, negative lags
look ahead. Entries outside <code>[0, periodCount)</code> are dropped, so the first <code>max(lag)</code> periods of a pure lag
matrix are islands. <code>includeSelf</code> adds the same cell at the lagged period with spatial weight 1 (<code>I + W</code>
for that lag) and replaces a diagonal slot of <code>W</code>; it is refused at lag 0. Lags must be distinct (at most
16) and temporal weights positive. <code>output.distances</code> is not supported. The result keeps the <code>'raw'</code> or
<code>'binary'</code> transform of <code>W</code> only for unit temporal weights without <code>includeSelf</code>; otherwise it is
<code>'unknown'</code>, so row-standardize afterwards with <code>GPUSpatialWeightsTransform</code> when the permutation test
should see rows that sum to 1.</p>
<p>Reference: a dense Kronecker sum built independently in the spec (both layouts, negative lags, self
entries, overflow).</p>
<h2 id="lagged-and-differential-local-moran-gpuspacetimelocalmoran">Lagged and differential local Moran: <code>GPUSpaceTimeLocalMoran</code></h2>
<p>Construction rejects a missing <code>cube</code>, a non-float32 cube, non-uint32 <code>parameters</code>, and unknown
<code>layout</code>, <code>variant</code> or <code>direction</code> values. Delegated permutation options are validated before
scratch allocation, so a corrected setting can reuse the same graph and ID.</p>
<p>Like analytic local Moran, permutation scoring is unavailable when either supplied neighborhood
loss word (<code>weights.status.overflow</code> or <code>candidateOverflow</code>) is nonzero or a supplied weights
certificate is zero. Every p-value and observed statistic is NaN, and optional
<code>output.status.complete</code> is zero. The permutation test's <code>output.status.overflow</code> reports its
own neighbor limit. <code>weightsOverflow</code> and <code>candidateOverflow</code> report inherited final and candidate
capacity loss independently. Clearing the input loss restores inference on the same graph.
For a nonempty analysis, <code>output.status.complete = 1</code> certifies every eligible row. Optional
<code>output.status.ineligibleCount</code> counts local tests skipped by design, including kept islands.</p>
<p>The Knox, Mantel and Jacquez contributors also suppress inference on either pair/neighborhood
loss word: their entire float summary is NaN, float statistics are NaN, integer count statistics
are zero, and an optional permutations-used output is zero. The named GPU and CPU Mantel operation
routes accept <code>overflow</code> and <code>candidateOverflow</code> graph-value names in <code>pairs.status</code>. They refuse
any supplied <code>complete</code> graph-value name at construction. The capacity flags are read afresh on
each submission.</p>
<p>Direct calls to <code>computeMantelTestOnCPU</code> accept <code>overflow</code>, <code>candidateOverflow</code> and <code>complete</code> as
optional <code>Uint32Array</code> words in <code>input.status</code>. Either nonzero capacity flag or a supplied
certificate with <code>complete[0] === 0</code> suppresses inference. A nonzero certificate permits inference
when the capacity flags are clear and the data meet the test's other requirements. Capacity metadata
such as <code>requiredCount</code> is ignored.</p>
<p>Suppression writes only the published layout: <code>GPU_SPACE_TIME_SUMMARY_LENGTH</code> summary words,
<code>maximumPermutations + 1</code> statistic words and one permutations-used word. Larger caller views
retain their spare words on complete, suppressed and recovered submissions.
The decoder represents a suppressed zero-draw frame with
<code>permutationCount: 0, available: false</code>; positive draw counts retain their existing lower bounds.</p>
<p>Mantel correlations for exactly two nonconstant listed pairs use the ordering of their transformed
distances and time gaps before any variance guard. They are exactly +1 or -1, so
permutations with the same sign count as ties in the upper tail and sequential stopping.
Null moments are centered on the first permuted correlation: identical nonzero null statistics
have zero sample variance and a NaN z-score, just like an all-zero null distribution.
CPU inference compares null and observed correlations in float64 and then rounds the published
statistics vector to float32. Correlations that round to the same value can therefore differ
for exceedance counting and sequential stopping. GPU Pearson moments use a selected pair's
data-valued anchor rather than a rounded mean to preserve equal integral moments across reordered gaps.
Published <code>GPUReduction</code> stages sum the observed pair counts and select the first nonempty
block's anchor. The shift publication reads that anchor directly, without a serial scan of
block summaries. This adds two hierarchical reductions to the Mantel command graph.
Hawkes and Mantel operation forms refuse resolved positions/times/pair offsets that disagree
with their declared <code>rowCount</code>, before building a GPU contributor, matching CPU execution.
Both Hawkes backends capture nested spatial/temporal metadata, counts and named optional diagnostics at construction, including
prototype getters; caller mutation cannot change the population or drop a declared status binding.</p>
<p>GeoDa definitions (the GeoDa workbook lab 6c (multivariate local statistics) and the GeoDa 1.22 differential
Moran):</p>
<ul>
<li><code>variant: 'lagged'</code>: bivariate local Moran of one variable at two times,
<code>I_i = z_{i,t} sum_j w_ij z_{j,t-lag}</code> (<code>direction: 'inward'</code>, default); <code>'outward'</code> swaps the roles
(<code>z_{i,t-lag}</code> with the neighbors at <code>t</code>). It runs <code>GPULocalPermutationTest</code> <code>'localBivariateMoran'</code>
with the permuted variable being the second one.</li>
<li><code>variant: 'differential'</code>: the univariate local Moran of the change <code>y_t - y_{t-lag}</code> (GeoDa documents the
differential Moran as the Moran statistic of the difference variable). It runs <code>'localMoran'</code>.</li>
</ul>
<p>The recipe slices period <code>period</code> and <code>period - lag</code> out of the cube (one kernel), then forwards every other
prop (<code>parameters</code>, <code>maximumPermutations</code>, <code>alternative</code>, <code>islands</code>, <code>multipleTesting</code>, <code>output</code>, ...) to the
permutation test. Scaling is esda's: <code>I = (n - 1) z_x lag(z_y) / sum z_x^2</code>, which is <code>(n - 1) / n</code> times the
GeoDa z product. Permutations are conditional on the focal row and drawn over the cells of the period.</p>
<p><code>output.analysisCount</code> counts the finite analysis rows after the island policy; <code>islandCount</code>
counts finite included rows with no included neighbor. Missing cube values are excluded, and
untested rows have exceedances/permutation counts <code>0xffffffff</code>, NaN p-values and zero significance.
<code>permutationCounts</code> reports actual draws for tested rows in both fixed-budget and stopped runs;
unavailable rows contain <code>GPU_LOCAL_PERMUTATION_NOT_TESTED</code> (<code>0xffffffff</code>). <code>quadrants</code> is available for the lagged
bivariate variant (1 HH, 2 LH, 3 LL, 4 HL; zero for excluded rows), independently of significance.
The inherited <code>classes</code> output is refused at construction, before graph mutation, because it
applies only to local Geary. Use lagged Moran <code>quadrants</code>, or a local Geary permutation test for classes.
Differential <code>quadrants</code> are also refused at construction, before scratch registration; use lagged Moran.
<code>status.invalidCount</code> is the shared Getis-Ord negative-value diagnostic and is always zero for
these Moran variants; it does not count missing cube values.</p>
<p>GeoDa's caveat applies: the lagged bivariate form ignores in-situ correlation between the two times, so
High-High can reflect temporal inertia rather than diffusion.</p>
<p>The whole cube at once is a composition, not a class: build <code>'spaceTime'</code> weights with <code>lags: [{lag: 1}]</code>
and run <code>localBivariateMoran</code> with <code>values = secondValues = cube</code>. The permutation then draws over the
pooled cube (a different null from the per-period recipe), the first period is an island, and the
standardization is pooled. Use <code>islands: 'keep'</code>.</p>
<p>References: esda 2.10.0 <code>Moran_Local_BV</code> and <code>Moran_Local</code> (fixture
<code>modules/analysis/test/oracles/fixtures/space-time-statistics.json</code>, p-values within five binomial standard
errors), an independent double-precision CPU twin, and the Philox twin for exceedance counts.</p>
<p>{/* lens:GPUSpaceTimeLocalMoran */}</p>
<h2 id="cross-correlation-per-location-gpuspacetimecrosscorrelation">Cross-correlation per location: <code>GPUSpaceTimeCrossCorrelation</code></h2>
<p><code>GPUSpaceTimeCrossCorrelation</code>: periodCount is at most 2,147,483,647; cube and correlation address
products must fit uint32.</p>
<p>For each cell and lag <code>l</code> (distinct integers, <code>|l| &#x3C;= periodCount - 4</code>, at most 64) the Pearson correlation of
the overlapping pairs <code>(first[t], second[t + l])</code>, so a positive lag asks whether <code>second</code> follows <code>first</code>.
When a series lies on one side of zero with a spread of at most <code>2^-14</code> times its largest absolute
observation, that series subtracts its minimum before normalizing (exact in float32), and both series
of the pair are then scaled by powers of two only. A large common offset (for example
<code>12000000 + [1, 2, 3, 4]</code>) therefore keeps a perfect correlation. Pairs without such a series use the
original normalization.
The p-value is Fisher's z test, <code>erfc(|atanh r| sqrt(n - 3) / sqrt 2)</code>. It assumes serially independent
observations: autocorrelated series give p-values that are too small, so difference or prewhiten first.
Pairs with a non-finite value, fewer than 4 overlapping periods or a constant series are NaN and outside the
family. <code>multipleTesting</code> (default <code>'benjamini-hochberg'</code>; use <code>'benjamini-yekutieli'</code> for arbitrary
dependence, which neighboring cells and adjacent lags are) adjusts across every tested (cell, lag) pair
through <code>GPUMultipleTestingAdjustment</code>. Outputs are indexed <code>cell * lags.length + lagIndex</code>: <code>correlations</code>,
<code>pValues</code>, optional <code>adjustedPValues</code>, <code>pairCounts</code>, <code>testedCount</code>. Both layouts are read in place.
The optional outputs are independent: <code>testedCount</code> is a one-row uint32 count of finite raw p-values
even without <code>adjustedPValues</code>. It is rewritten on every submission, including zero when no pair
can be tested. <code>pairCounts</code> records overlap lengths even for untestable constant or missing series.
<code>testedCount</code> may share a buffer with <code>pValues</code> in disjoint ranges, with or without adjusted p-values;
counting uses private storage and a separate publication pass.</p>
<p>Reference: numpy <code>corrcoef</code>, scipy <code>norm.sf</code> for the Fisher p-values and <code>false_discovery_control</code> for BH
(same fixture), plus an independent double-precision implementation with an exact <code>erfc</code>. f32 sums, so
correlations agree to 1e-4 and Fisher p-values to 1e-5 absolute plus 1e-3 relative.</p>
<p>{/* lens:GPUSpaceTimeCrossCorrelation */}</p>`};export{e as default};