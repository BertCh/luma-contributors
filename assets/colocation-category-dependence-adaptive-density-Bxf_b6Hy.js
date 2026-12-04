var e={slug:`api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density`,title:`Colocation quotient, local category dependence and adaptive-bandwidth density`,html:`<h1 id="colocation-quotient-local-category-dependence-and-adaptive-bandwidth-density">Colocation quotient, local category dependence and adaptive-bandwidth density</h1>
<p>STX-08, second group. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Weights are the published <code>GPUSpatialWeights</code> CSR; the density reuses the kernels, parameter packer and grid-index gather of <code>GPUKernelDensity</code>.</p>
<h2 id="gpucolocationquotient"><code>GPUColocationQuotient</code></h2>
<p>Both categorical-association contributors capture their declared settings, category/CSR views,
CSR status/information/provenance metadata and output maps before validation. Inherited getters
are read once; later edits to caller maps cannot redirect a graph or change its category count.
The captured GPU views retain their identities and their buffer contents remain per-frame inputs.
Neither class exposes Cramer's V or a general contingency-table chi-square result; local
composition and co-location use the specific chance/tail conventions documented here.</p>
<p>Retain the producer's <code>status.overflow</code> and <code>status.candidateOverflow</code> views when supplying
weights to either categorical contributor. These uint32 scalar flags remain live per frame:
either nonzero flag suppresses the dependent results to NaN, and clearing both flags restores
ordinary computation on the next execution. Category row counts remain available during loss.
<code>status.requiredCount</code> is admitted only alongside <code>status.overflow</code>, which certifies whether
the final capacity was sufficient; <code>candidateOverflow</code> alone cannot certify that relationship.
A required-count-only input is rejected at construction. Without status views, callers must
supply a complete CSR.</p>
<p>When the producer supplies <code>status.complete</code>, retain that uint32 scalar certificate too.
A zero certificate suppresses the same dependent outputs even when both overflow flags are zero
(for example, incomplete network costs whose retained edges fit). A nonzero certificate permits
ordinary computation only while both overflow flags are zero. Recovery occurs on the next
execution when the certificate becomes nonzero and both loss flags are clear. Omitted status
provides no evidence: the caller remains responsible for supplying a complete CSR.
If the producer supplies <code>converged</code>, <code>iterationLimitReached</code> or <code>unresolvedCount</code>, verify
that the CSR is complete and omit those status views.</p>
<p>Co-location uses finite positive weights, including weights above 3e38. If the largest eligible
weight in a neighborhood is at least 2^64, every eligible weight is scaled by 2^-64 before summing.
This common power-of-two factor preserves the ratios and bounds the sum below 2^96 for uint32
slot counts, avoiding overflow and a subnormal reciprocal on Metal. Normal scaled weights use
an exponent-bit adjustment; extremely small relative weights can underflow in float32.
Neighborhoods whose largest eligible weight is between 2^-64 (inclusive) and 2^64 (exclusive)
retain their original accumulation order and arithmetic.</p>
<p>When the largest eligible weight is below 2^-64, co-location instead scales every eligible
weight up by 2^64 before summing, keeping a sole subnormal weight's share at one without an
overflowing reciprocal. Positive finite weights are recognized from their bits; subnormal
weights are raised using their integer significand, avoiding arithmetic on subnormal inputs.</p>
<p>Reference: Leslie and Kronenfeld (2011), "The colocation quotient: a new measure of spatial association between categorical subsets of points", Geographical Analysis 43(3). No pinned package implements it, so the specs compare with an independent binary64 evaluation of the definition.</p>
<p>For a row <code>i</code> of category <code>a</code>, the neighbour share <code>f(i, b)</code> is the weight on neighbours of category <code>b</code> divided by the weight on all neighbours. The chance share is <code>ratio(a, b) = (N_b - [a = b]) / (N - 1)</code>. The local quotient is <code>f(i, b) / ratio(a, b)</code>; the global quotient <code>CLQ(a -> b)</code> is the mean of <code>f(i, b)</code> over the rows of <code>a</code> that have a neighbour, divided by the same ratio. With one neighbour per row it is Leslie and Kronenfeld's <code>(N_{a->b} / N_a) / (N_b / (N - 1))</code>; Gaussian-kernel weights give the adaptive form of Wang et al. (2017). 1 is independence, above 1 attraction, below 1 avoidance.</p>
<ul>
<li>Neighbours are listed slots with a finite positive weight, to another row with a valid category. Rows with category <code>0xffffffff</code> (or at or above <code>categoryCount</code>) are left out. Results are NaN where a row has no neighbour or the chance share is 0.</li>
<li>Outputs: <code>globalQuotients</code> (<code>categoryCount^2</code>, entry <code>a * categoryCount + b</code>), optional <code>localQuotients</code> (<code>rows * categoryCount</code>) and <code>categoryRowCounts</code>.</li>
<li>At most 32 categories. The shares are summed in the shared fixed-point accumulator, so the global values do not depend on thread order.</li>
<li>Incomplete weights (nonzero <code>weights.status.overflow</code> or <code>weights.status.candidateOverflow</code>, or a supplied <code>weights.status.complete</code> of zero) make <code>globalQuotients</code> and <code>localQuotients</code> NaN; <code>categoryRowCounts</code> does not depend on the weights and is kept.</li>
<li>Suppression writes exactly <code>categoryCount^2</code> global entries and <code>rows * categoryCount</code> local entries. Excess caller storage in these outputs and in <code>categoryRowCounts</code> is preserved.</li>
<li>Not implemented: the permutation test of the paper.</li>
</ul>
<p>{/* lens:GPUColocationQuotient */}</p>
<h2 id="gpucolocationquotientinference"><code>GPUColocationQuotientInference</code></h2>
<p>Use the same complete weighted CSR and category marks as <code>GPUColocationQuotient</code>. Read the
observed quotients from that contributor. Supply <code>output.globalPValues</code>
(<code>categoryCount ** 2</code> entries, source-major ordered pairs), <code>output.localPValues</code>
(<code>rowCount * categoryCount</code> entries, row-major), or both. The optional
<code>globalValidPermutationCounts</code> view requires the global output and uses the same pair order.</p>
<p>The global null shuffles all valid marks. The local null fixes the focal mark and shuffles the
remaining valid marks. Both keep the original graph support, missing positions, weights and
category frequencies. Both report <code>min(1, 2 * (min(lower, upper) + 1) / (validDraws + 1))</code>
with inclusive tails. Global draws without a linked focal row of the source category are
excluded for that pair. Zero chance share, an undefined observed quotient or zero valid draws
yields NaN. The global comparison uses the observed contributor's 96-bit fixed-point grid
for float32 row shares and four-word integer cross products to compare means. The local
comparison uses float32 weighted shares. P-values are unadjusted.</p>
<p>The reference tier accepts up to 64 rows, eight categories and 255 draws. Use the
<code>getGPUCategoricalInferenceParameterValues(seed, scenario)</code> packer for the two live Philox
key words. <code>permutationCount</code> is fixed at construction. Retain applicable upstream overflow
and completeness views. An incomplete or malformed CSR suppresses the tests for that
submission. Output buffers must be distinct from all supplied inputs, including CSR
distances and status views.</p>
<p>See <a href="https://doi.org/10.1111/j.1538-4632.2011.00821.x">Leslie and Kronenfeld (2011)</a>
and <a href="https://doi.org/10.1080/00330124.2016.1157498">Wang et al. (2017)</a>.</p>
<p>{/* lens:GPUColocationQuotientInference */}</p>
<p>{/* parameters: GPUColocationQuotientInference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucolocationquotientinference-parameters"><code>GPUColocationQuotientInference</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUColocationQuotientInference</code>.</p>
<ul>
<li>Packer: <code>getGPUCategoricalInferenceParameterValues(seed?, scenario?)</code>, writes <code>GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>seed</code> (<code>unknown</code>)</li>
<li><code>scenario</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpulocalcategorydependence"><code>GPULocalCategoryDependence</code></h2>
<p>Accepts 1–32 input categories.</p>
<p>Reference: Boots (2003), "Developing local measures of spatial association for categorical data", Journal of Geographical Systems 5, which defines the LICD family. Implemented: a local composition measure. Per row (<code>GPU_LOCAL_CATEGORY_DEPENDENCE_COLUMNS</code>), with the row itself never counted: own-category neighbours (<code>likeCount</code>), neighbours with a category (<code>neighborCount</code>, <code>k</code>), the local share <code>likeCount / k</code> (<code>proportion</code>), the global share <code>N_c / N</code> (<code>expectedProportion</code>), the binomial upper tail <code>P(X >= likeCount)</code> for <code>Binomial(k, N_c / N)</code> and the z score of the same binomial. A neighbour is an active slot of the shared rule (positive weight, another row); the size of a positive weight is not used.</p>
<p>This is not the output of <code>licd_multi</code> of the R package spdep, and no parity with it is claimed (R is not installed, so it cannot be checked here). spdep counts the focal row among its own neighbours (<code>k + 1</code> trials, the focal row always a like), reports the global share as <code>prop_i</code>, and its <code>pbinom_like_BW</code> is the lower tail <code>P(X &#x3C;= like)</code>. Example: 4 neighbours, 3 of them like, share 0.5. This class gives <code>P(X >= 3) = 0.3125</code> on <code>Binomial(4, 0.5)</code>; spdep's <code>pbinom_like_BW</code> is <code>P(X &#x3C;= 4) = 0.96875</code> on <code>Binomial(5, 0.5)</code>.</p>
<p>Incomplete weights (nonzero <code>weights.status.overflow</code> or <code>weights.status.candidateOverflow</code>, or a supplied <code>weights.status.complete</code> of zero) make every column of <code>statistics</code> NaN, including both count columns. Exactly <code>rows * GPU_LOCAL_CATEGORY_DEPENDENCE_COLUMNS.length</code> entries (six per row) are suppressed. Independent <code>categoryRowCounts</code> and excess caller storage are preserved.</p>
<p>Not implemented: the local configuration part (local join counts and the chi-square), the permutation p-values and the unlike-neighbour tails. The binomial test is checked against hand-computed tails (0.3125, 0.648) and a binary64 evaluation.</p>
<p>The inclusive upper tail uses probabilities relative to the binomial mode and normalizes their
sum, avoiding cancellation from a log-binomial coefficient accumulated from zero. A SciPy
regression with 2,190 neighbors, 1,134 like and global share 0.5 gives 0.049933762130512475;
the GPU tolerance is 2e-7 absolute, small enough to preserve its side of the 0.05 boundary.</p>
<p>{/* lens:GPULocalCategoryDependence */}</p>
<h2 id="gpulocalcategoryconfiguration"><code>GPULocalCategoryConfiguration</code></h2>
<p>The window contains the focal row and its valid positive-weight outgoing neighbors. Within
that window, <code>output.joinCounts</code> counts each undirected edge from the positive-weight union
of the input directions once, including edges between neighbors. Weight magnitude does
not affect the count. For categories <code>a &#x3C;= b</code>, the packed pair column is
<code>b * (b + 1) / 2 + a</code>.</p>
<p>The null shuffles the labels of the entire window, including the focal position, while
preserving its category counts. For <code>n</code> rows, <code>e</code> edges and category counts <code>m[a]</code>, the
expected count is <code>e * m[a] * (m[a] - 1) / (n * (n - 1))</code> on the diagonal and
<code>e * 2 * m[a] * m[b] / (n * (n - 1))</code> off the diagonal. <code>output.joinPValues</code> uses
inclusive add-one doubled minimum tails. <code>output.pValues</code> uses the inclusive upper
permutation tail of the Pearson discrepancy, with a small float32 equality allowance.
Optional outputs are <code>chiSquare</code> and <code>validity</code>.</p>
<p>Windows without an eligible edge or valid focal mark publish zero counts and validity and
NaN tests. Structurally impossible pairs in valid windows have NaN p-values. The tests
condition on local composition and apply neither global autocorrelation adjustment nor
multiple-testing correction. Compose with <code>GPULocalCategoryDependence</code> for the local
composition columns. <a href="https://doi.org/10.1007/s10109-003-0110-3">Boots (2003)</a></p>
<p>The reference tier accepts up to 32 rows, eight categories and 255 draws. Use
<code>getGPUCategoricalInferenceParameterValues(seed, scenario)</code> to write the two live Philox key
words. <code>permutationCount</code> is fixed at construction. An incomplete or malformed CSR
suppresses inference on that submission. Output buffers must be distinct from all supplied
inputs, including CSR distances and status views.</p>
<p>{/* lens:GPULocalCategoryConfiguration */}</p>
<p>{/* parameters: GPULocalCategoryConfiguration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulocalcategoryconfiguration-parameters"><code>GPULocalCategoryConfiguration</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocalCategoryConfiguration</code>.</p>
<ul>
<li>Packer: <code>getGPUCategoricalInferenceParameterValues(seed?, scenario?)</code>, writes <code>GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>seed</code> (<code>unknown</code>)</li>
<li><code>scenario</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuadaptivebandwidthkerneldensity"><code>GPUAdaptiveBandwidthKernelDensity</code></h2>
<p>Reference: Abramson (1982), "On bandwidth variation in kernel estimates: a square root law", Annals of Statistics 10(4), with the two-stage form of Silverman (1986), Density Estimation, section 5.3.1. A fixed-bandwidth pilot <code>f</code> at every point (including itself) sets <code>h_i = h * clamp((f(x_i) / g)^(-alpha), 1/L, L)</code>, where <code>g</code> is the weighted geometric mean of <code>f</code> and <code>alpha</code> the sensitivity (default 1/2; 0 is the fixed bandwidth). The density is <code>sum_i w_i K_{h_i}(|u - x_i|)</code> with the gaussian (truncated at 5 bandwidths), quartic or epanechnikov kernel of <code>GPUKernelDensity</code>.</p>
<ul>
<li>Per-frame: <code>parameters</code> from <code>getGPUAdaptiveBandwidthKernelDensityParameterValues</code> (the layout of <code>getGPUKernelDensityParameterValues</code>, plus the sensitivity in slot 9). Compile-time: grid, index, kernel, normalization, <code>bandwidthFactorLimit</code> (1 to 16, default 4; it bounds the gather radius, so it is a deliberate approximation) and the optional <code>pointBandwidths</code> and <code>pilotDensities</code> outputs.</li>
<li><code>GPUKernelDensity</code> is not modified, so its results are unchanged. The new class is separate because the existing gather, edge-correction mass and binned path all assume one bandwidth.</li>
<li>With <code>alpha = 0</code> it matches <code>GPUKernelDensity</code> with <code>edgeCorrection: 'none'</code> to 1e-4 of the peak (tested).</li>
<li>Not implemented: edge correction, the binned method, polygon windows, bandwidth selection.</li>
<li>Accuracy against binary64 all-pairs (weighted clustered data, 24 by 20 grid): point bandwidths and pilots within 1e-3 relative, cell values within 2e-3 of the peak, for the three kernels. The pilot is evaluated in float32.</li>
</ul>
<h3 id="chunked-adaptive-density">Chunked adaptive density</h3>
<p>Supply <code>positions</code> as a packed <code>GraphDataView&#x3C;'float32x2'></code> or an ordered
<code>GraphVectorView&#x3C;'float32x2'></code> of packed chunks. Optional <code>weights</code> (<code>float32</code>) and <code>mask</code>
(<code>uint32</code>) use the same layout as <code>positions</code>. For vectors, match every chunk length in
order, including empty chunks. This rule also applies to an explicit single-chunk vector.
All views belong to the target graph. Use the same planar coordinate frame for all
positions, the raster grid and the inclusive <code>indexBounds</code>.</p>
<p>Each pilot at an eligible point includes all eligible samples within kernel support across
the chunks, including the point itself and distinct rows at the same position. One global
weighted geometric mean sets the clamped point bandwidths. The final raster sums density
over all eligible samples, and probability normalization uses the global eligible weight.
The optional packed <code>output.pilotDensities</code> and <code>output.pointBandwidths</code> follow the original
logical row order. Rows with zero mask or weight, negative or non-finite weight, or a
non-finite or out-of-bounds position have zero diagnostics.</p>
<p>With multiple nonempty chunks, the pilot and raster sum each source chunk from zero and
merge its subtotal once. The raster search rounds endpoints outward from the local cell
offset. The float32 sums can differ from packed sums. Packed inputs and vectors with one
nonempty chunk use the legacy raster search. Chunk boundaries and the optional ports are
fixed at construction. Position, weight, mask and parameter contents can change on replay.</p>
<p>The packer accepts positive finite float32 bandwidth in position units and sensitivity in
<code>[0, 1]</code>. Both routes check these limits on the resident float32 values. With
<code>L = bandwidthFactorLimit</code>, the multi-chunk route also requires <code>bandwidth * (1 / L) >= 2^-63</code> and
<code>supportFactor * (bandwidth * L) &#x3C; 2^64</code>. The support factor is five for Gaussian and one
for the compact kernels. These bounds keep the square of the smallest clamped bandwidth
normal and the square of the largest support radius finite. Invalid adaptive parameters
yield NaN raster values and zero point diagnostics. An invalid raster frame or probability
normalization with zero eligible weight also yields NaN raster values. When supplied,
<code>output.weightSum</code> reports the eligible input weight even on an invalid frame.</p>
<p>Each source chunk is limited to <code>2^31</code> rows and the vector to <code>2^32 - 1</code> logical rows
before device limits. The multi-chunk pilot requires at least eight storage buffers per
shader stage. The aligned source and scratch ranges, raster accumulator, packed raster
output and index grid must fit device limits. Each diagnostic write uses a subview for
one chunk, and the packed destination allocation must also fit the device. Only nonempty
chunks contribute point scratch and dispatches. The graph makes one pilot pass per ordered
pair of nonempty chunks. For <code>C</code> nonempty chunks, <code>estimatedCommandNodeCount</code> is
<code>C * C + 270 * C + 8</code> on the multi-chunk route. The 32,768-command estimate limit permits
at most 90 nonempty chunks, subject to the device limits above.</p>
<p>{/* lens:GPUAdaptiveBandwidthKernelDensity */}</p>
<p>{/* parameters: GPUAdaptiveBandwidthKernelDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuadaptivebandwidthkerneldensity-parameters"><code>GPUAdaptiveBandwidthKernelDensity</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUAdaptiveBandwidthKernelDensity</code>.</p>
<ul>
<li>Packer: <code>getGPUAdaptiveBandwidthKernelDensityParameterValues(settings, grid)</code>, writes <code>GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The output grid: axis-aligned with a nonzero finite cell size.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAdaptiveBandwidthKernelDensityParameterValues</code>:</p>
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
<td><code>bandwidth</code></td>
<td><code>number</code></td>
<td>Pilot and global bandwidth <code>h</code> in position units. Positive and finite as float32.</td>
</tr>
<tr>
<td><code>sensitivity</code> (optional)</td>
<td><code>number</code></td>
<td>Abramson exponent <code>alpha</code> in <code>[0, 1]</code>; 0 is the fixed bandwidth. Defaults to 1/2.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};