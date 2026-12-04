var e={slug:`api/gpu-raster/fractional-zonal-distribution`,title:`GPURasterFractionalZonalDistribution`,html:`<h1 id="gpurasterfractionalzonaldistribution">GPURasterFractionalZonalDistribution</h1>
<p>Computes coverage-weighted quantiles, population and reliability sample variance, and effective
sample support from the <code>(zoneId, cellId, fraction)</code> output of <code>GPURasterFractionalCoverage</code>.
The value band contains intensive cell observations. Statistical weights are coverage fractions times optional independent per-cell observation weights. Optional per-cell areas remain separate from those weights; there is no implicit conversion of cell totals into densities.</p>
<p>This is RS01's bounded planar distribution contract. All computation, sorting and grouping stays
inside the command graph. Construction does not submit GPU work or read data back to the CPU.
The input buffers or sampled textures and all outputs belong to the caller.</p>
<p><code>GPURasterFractionalZonalDistributionOperation</code> and <code>CPURasterFractionalZonalDistributionOperation</code>
take logical graph value names and require buffer-backed bands. Gather a texture explicitly before
using either operation form.</p>
<h2 id="inputs-and-shapes">Inputs and shapes</h2>
<table>
<thead>
<tr>
<th>Property</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Raster dimensions and an invertible planar affine transform; area is the absolute affine determinant. The determinant and the maximum covered area must be representable in float32.</td>
</tr>
<tr>
<td><code>input</code></td>
<td>A buffer or sampled texture raster band, with an explicit channel for multichannel textures. Public conversion applies native nodata and masks before calibration and finite-value filtering; texture contents are read on every submission.</td>
</tr>
<tr>
<td><code>zoneCount</code></td>
<td>Dense source-zone rows, from 0 through 65,536. Empty zones retain their row.</td>
</tr>
<tr>
<td><code>coverage</code></td>
<td>The complete existing fractional-coverage output object: <code>zoneIds</code>, <code>cellIds</code>, <code>fractions</code>, <code>zoneValidity</code>, and <code>status.count</code>, <code>status.requiredCount</code>, <code>status.overflow</code>. Tuple capacity is 1 through 65,536; the active count may be zero.</td>
</tr>
<tr>
<td><code>probabilities</code></td>
<td>A float32 view of 1 through 32 probabilities. Values may change between encodings. Each must be finite and in <code>[0,1]</code>; invalid probabilities yield NaN and zero quantile validity.</td>
</tr>
<tr>
<td><code>observationWeights</code></td>
<td>Optional packed float32 cell column. Finite nonnegative reliability weights; zero excludes a cell from distribution statistics but retains its valid area. Negative/nonfinite weights invalidate the zone. Default one.</td>
</tr>
<tr>
<td><code>cellAreas</code></td>
<td>Optional packed float32 cell column. Positive finite areas in caller-declared units supplied by the caller, including geographic/geodesic areas. <code>coveredArea</code> and <code>validArea</code> use those same units; no automatic unit conversion occurs. Default absolute planar affine determinant, or ground area with <code>cellSizeMode</code>. Areas never silently become statistical weights.</td>
</tr>
<tr>
<td><code>cellSizeMode</code></td>
<td><code>'uniform'</code> (default, planar coordinate units), <code>'geographic'</code> (degrees) or <code>'web-mercator'</code> (EPSG:3857 meters). The latter two multiply the default cell area by the grid-derived WGS84 midpoint ground-area scale (the product of local ground scales at the row midpoint, rather than an integrated geodesic cell area), so <code>coveredArea</code> and <code>validArea</code> are ground square meters. The row edges are read from <code>parameters</code> (slots 1 and 5, plus word 9 when word 8 is <code>2</code>) on every encoding when it is given, else baked from <code>grid.affine</code>. Needs an axis-aligned grid; rejected together with <code>cellAreas</code>. The mode is compile-time.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Optional. The per-frame georeference view given to <code>GPURasterFractionalCoverage</code> (<code>getGPURasterFractionalCoverageParameterValues</code>). Without <code>cellAreas</code>, the cell area is then read from it on every encoding as the absolute determinant, so the area outputs follow a georeference repacked for another cell size. With neither <code>cellAreas</code> nor <code>parameters</code> the cell area is the determinant of <code>grid.affine</code> fixed at compile time.</td>
</tr>
<tr>
<td><code>quantileMethod</code></td>
<td><code>'exactextract'</code> (default) distinct-value interpolation, or <code>'inverse-cdf'</code> without interpolation. Both sort the exact observed float32 values; neither bins a continuous range.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned, nonaliasing buffers described below.</td>
</tr>
</tbody>
</table>
<p>For rebased geometry, pack
<code>getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})</code> and subtract
<code>localOrigin</code> from the original binary64 vertices <strong>before</strong> converting them to float32. Give the
same ten-word view to coverage and distribution: words 0–6 are relative origins, axes and area
determinant; word 7 remains ignored legacy padding; word 8 is <code>2</code>; word 9 restores absolute Y
for geographic/Web Mercator row areas. The no-options eight-word legacy layout remains accepted.
See the <a href="/luma-contributors/docs/api/gpu-raster/expansion#geometry-and-coverage">shared clipping/area frame</a>.</p>
<p>Public coverage and patch-metrics packets retain the signed physical determinant of the original
affine in word 6. Clipping inverts the packed axes independently. The analysis-core resolver's
coordinate packet instead carries its packed-axes determinant and exposes <code>affineDeterminant</code>
separately.</p>
<p>Tuple buffers have matching capacities and only their active prefix is read. Fractions must be
finite and in <code>[0,1]</code>; zero contributes no observation. A <code>(zoneId, cellId)</code> pair must occur once.
Duplicates are rejected, including a duplicate carrying zero weight. Negative/nonfinite observation weights, nonpositive/nonfinite cell areas, or overflowing combined weights also invalidate the zone. Different zones may refer to
the same cell. Invalid source-cell IDs invalidate their zone; an out-of-range zone ID invalidates
all zones because its intended destination cannot be recovered.</p>
<p>The direct contributor and both operation forms capture documented fields by name, including
inherited and non-enumerable getters, once at construction. Required destinations must be present;
unknown quantile and cell-size options reject at construction. Changing the caller's descriptors
later does not retarget the captured views or logical graph names.</p>
<p>The input band, fractions, IDs, probabilities, counts, validity and overflow words are read again on
every encoding. There is no prepared cache to invalidate. Sizes, calibration and the grid affine
are captured at construction. The grid snapshot includes a copy of the affine tuple. Supply
<code>parameters</code> when the coverage georeference is rewritten between encodings so the cell area follows
the updated packet.
Prepared coverage may also supply <code>status.candidateOverflow</code>; both operation forms preserve this
optional input and suppress dependent results when it is nonzero. <code>requiredCount</code> must equal
<code>count</code>, which must fit the tuple capacity. Coverage status inputs (<code>count</code>, <code>requiredCount</code>,
<code>overflow</code> and optional <code>candidateOverflow</code>) must each contain at least one word. Only the first
logical word is read, including for offset views; spare words do not affect completeness.
Ground modes check both packed cross-axis words on every run, suppressing all affected results
when nonzero; a later aligned frame restores validity.</p>
<h2 id="outputs-and-definitions">Outputs and definitions</h2>
<p>For valid cells of one zone, let <code>w</code> be coverage fraction times observation weight, <code>W = sum(w)</code>, <code>W2 = sum(w*w)</code>,
<code>mean = sum(w*x)/W</code>, and <code>M2 = sum(w*(x-mean)^2)</code>.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Shape</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>mean</code></td>
<td><code>zoneCount</code> float32</td>
<td>Coverage-weighted mean.</td>
</tr>
<tr>
<td><code>populationVariance</code></td>
<td><code>zoneCount</code> float32</td>
<td><code>M2/W</code>; zero for singleton or constant observed values.</td>
</tr>
<tr>
<td><code>sampleVariance</code></td>
<td><code>zoneCount</code> float32</td>
<td>Reliability-weighted correction <code>M2/(W-W2/W)</code>. NaN with fewer than two observed source cells or a nonpositive denominator. Fractions are not frequency counts.</td>
</tr>
<tr>
<td><code>effectiveSampleSizes</code></td>
<td><code>zoneCount</code> float32</td>
<td>Kish effective support <code>W*W/W2</code>; zero without observations. This measures weight concentration, not independent spatial information or inferential degrees of freedom.</td>
</tr>
<tr>
<td><code>weightSum</code>, <code>squaredWeightSum</code></td>
<td><code>zoneCount</code> float32 each</td>
<td><code>W</code> and <code>W2</code>, computed from individual source cells before equal values are grouped.</td>
</tr>
<tr>
<td><code>coveredArea</code>, <code>validArea</code></td>
<td><code>zoneCount</code> float32 each</td>
<td>Sum of fraction times the corresponding cell area, over all accepted cells or only finite unmasked values. Zero observation weight does not remove valid area. Nodata remains visible as missing support.</td>
</tr>
<tr>
<td><code>quantiles</code></td>
<td><code>zoneCount * probabilities.length</code> float32</td>
<td>Zone-major quantiles: <code>zone * probabilities.length + probabilityIndex</code>.</td>
</tr>
<tr>
<td><code>quantileValidity</code></td>
<td>Same shape, uint32</td>
<td>One for a valid finite quantile, otherwise zero.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>zoneCount</code> uint32</td>
<td>One for a complete zone with supported finite mean/population results. Sample variance additionally needs sufficient sample support.</td>
</tr>
<tr>
<td><code>status</code></td>
<td><code>zoneCount</code> uint32</td>
<td>Bit mask below; overwritten on every encoding.</td>
</tr>
<tr>
<td><code>zoneStatus</code></td>
<td><code>zoneCount</code> uint32 per requested field</td>
<td>Optional named flag columns derived from <code>status</code>.</td>
</tr>
</tbody>
</table>
<p>A complete empty/all-nodata zone has zero support and area sums as appropriate, NaN distribution
statistics and zero validity. Incomplete or malformed coverage yields NaN numeric outputs and zero
validity, so a truncated set of tuples cannot appear to be a complete distribution.</p>
<h3 id="mean-and-variance-recovery">Mean and variance recovery</h3>
<p>The GPU normally recovers the weighted mean from the centered float32 sum. For a complete zone
with finite positive support and a finite provisional mean, it switches to exact significand
accumulation if a centered weighted product falls below the normal float32 range or if the
reconstructed mean falls within the cancellation bound based on stripe length and reduction depth.
The recovery pass sums exact products of the uncentered stored binary32 values and weights.
It divides by the exact sum of those weights and publishes the rounded float32 word directly,
including subnormal results. An exactly balanced first moment in this path produces positive zero.</p>
<p>Near cancellation, if recovery changes the mean word or the centering round trip loses an
observation, the variance reducers subtract the recovered mean from each original value. The CPU
route keeps its float64 calibration and weights, uses exact binary64 significands near mean
cancellation, and applies the same centering round-trip check. The CPU operation has no GPU-specific
tuple, zone or probability caps.</p>
<p>For underflow recovery around a nonzero anchor, the GPU can use the recovered mean offset even
when the reported mean rounds to the anchor. If a value distinct from the reported mean has a
zero anchored residual, the GPU sets <code>nonFiniteResult</code> and clears moment and quantile validity.
For example, values <code>[-1, -1+2^-23, 1, 1+2^-23]</code> with weights <code>[2^-120, 2^-120, 1, 1]</code> hit this
guard. The guard detects zero residuals only. Nonzero residuals remain subject to float32 rounding.</p>
<p>When weighted squared deviations risk underflow, the GPU reduces them under a shared power-of-two
exponent and divides the reduced moment once per estimator. This preserves a representable
variance even when the unscaled second moment rounds to zero.</p>
<h3 id="quantile-convention">Quantile convention</h3>
<p>By default quantiles match the <strong>exactextract 0.3.0 distinct-value histogram convention</strong>. Equal finite values
are grouped and their combined coverage/observation weights added. For <code>m</code> sorted distinct values, group weight <code>g[j]</code>,
and cumulative weight strictly before group <code>j</code>, plotting positions are
<code>p[j] = j*g[j] + (m-1)*cumulativeWeightBefore[j]</code>. The requested position is <code>q*(m-1)*W</code>.
Linear interpolation occurs between adjacent plotting positions. A singleton distinct value is
returned for every valid probability; endpoints return the observed minimum and maximum.</p>
<p>This convention differs from an inverse empirical CDF and from applying unweighted type-7
quantiles to replicated cells. Grouping equal values affects quantiles, but does <strong>not</strong> collapse
source cells when calculating <code>W2</code>, sample variance or effective support. The reference generator
calls the external library directly rather than reimplementing its quantile algorithm.</p>
<p><code>quantileMethod: 'inverse-cdf'</code> selects the first distinct value whose cumulative positive weight
reaches <code>q*W</code> for interior probabilities. For either method, the GPU and CPU select the observed
maximum at <code>q=1</code> in a valid zone, even when the tiny weight at that value leaves the rounded
cumulative total unchanged. Endpoints use finite positive-weight observations.</p>
<p>Direct exactextract <code>weighted_mean</code> and <code>weighted_variance</code>, NumPy 2.2.6
<code>quantile(method='inverted_cdf', weights=...)</code>, and <code>cov(aweights=...)</code> are executed by
<code>raster-round-two.py</code>.</p>
<h3 id="status-bits-and-named-flags">Status bits and named flags</h3>
<p>The contributor and both graph operations require the packed per-zone <code>output.status</code> destination.
Supply any subset of <code>output.zoneStatus</code> fields to also receive those flags as separate columns.
For the command contributor, each field is a caller-owned packed <code>uint32</code> view with exactly
<code>zoneCount</code> rows. The named columns can occupy disjoint subviews of one allocation. For either
graph operation, each field names a distinct graph value with the same format and length. Each
requested column is overwritten with 0 or 1 on every submission. The standalone array function
returns the packed <code>status</code> array.</p>
<table>
<thead>
<tr>
<th>Mask</th>
<th>Packed constant</th>
<th><code>output.zoneStatus</code> field</th>
<th>Set when</th>
</tr>
</thead>
<tbody>
<tr>
<td>1</td>
<td><code>INCOMPLETE_COVERAGE</code></td>
<td><code>incompleteCoverage</code></td>
<td>Upstream tuple or candidate overflow, inconsistent active and required counts, failed source-zone validity, or an unsupported ground-area frame.</td>
</tr>
<tr>
<td>2</td>
<td><code>INVALID_TUPLE</code></td>
<td><code>invalidInput</code></td>
<td>Invalid tuple or duplicate cell within the zone. An out-of-range zone ID sets this flag for every zone.</td>
</tr>
<tr>
<td>4</td>
<td><code>NO_VALID_SUPPORT</code></td>
<td><code>noValidSupport</code></td>
<td>No finite observation has positive combined weight.</td>
</tr>
<tr>
<td>8</td>
<td><code>INSUFFICIENT_SAMPLE_SUPPORT</code></td>
<td><code>insufficientSampleSupport</code></td>
<td>Fewer than two observed source cells or a nonpositive reliability sample divisor. A valid singleton can still have valid population results.</td>
</tr>
<tr>
<td>16</td>
<td><code>NON_FINITE_RESULT</code></td>
<td><code>nonFiniteResult</code></td>
<td>A moment, support value or area exceeds the route's finite range, or the GPU detects a zero anchored variance residual for a value distinct from the reported mean during underflow recovery.</td>
</tr>
</tbody>
</table>
<p>The masks are exported as <code>GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS</code>. The public
<code>RasterFractionalZonalDistributionZoneStatus</code> type describes the named destinations.
Invalid probabilities are represented by <code>quantileValidity</code>, independently of valid moment outputs.</p>
<h2 id="example">Example</h2>
<p>The output buffers are allocated by the application. <code>coverage</code> is the output of an earlier
<code>GPURasterFractionalCoverage</code> producer in the same graph.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFractionalZonalDistributionProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFractionalZonalDistribution} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> observationBand</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFractionalZonalDistributionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coverage'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> probabilities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populationVariance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sampleVariance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> effectiveSampleSizes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> weightSum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> squaredWeightSum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coveredArea</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validArea</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantiles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantileValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Moment, area, validity and status outputs each have zoneCount rows.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// probabilities contains [0.25, 0.5, 0.75]. Quantile outputs need zoneCount * 3 rows.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFractionalZonalDistribution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: observationBand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zoneCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coverage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  probabilities,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mean,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    populationVariance,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sampleVariance,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    effectiveSampleSizes,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weightSum,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    squaredWeightSum,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    coveredArea,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validArea,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    quantiles,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    quantileValidity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h2 id="partition-and-numerical-limits">Partition and numerical limits</h2>
<p>For tiled inputs, prepare an explicit tuple union with disjoint cell cores and cell IDs rebased to
the explicitly assembled value band. Exclude halos. This operation does not merge source chunks
or tile summaries. Never average tile quantiles: the combined weighted histogram is required.
Repeated source cells are rejected to protect support and area accounting.</p>
<p>GPU radix sorting produces deterministic <code>(zone,value,cell)</code> order; moments use a centered,
two-pass calculation to avoid subtracting two large raw second moments. A separate GPU pass
materializes centered observations before reduction, preventing backend arithmetic reassociation
from restoring a large baseline inside the residual calculation. The sample variance uses a scaled
sum of distinct weight products, <code>2 * sum(i&#x3C;j, w[i]*w[j]) / W</code>, when the ordinary subtraction risks
cancellation or squared weights exceed the normal arithmetic range. The published <code>W</code> and <code>W2</code>
still come from the individual weights. When the squared total overflows or the sum of squares is
too small for normal float32 arithmetic, Kish support is computed from weights divided by <code>W</code>.
Float32 reductions can still lose small contributions. A nonpositive sample denominator reports
insufficient support, and non-finite published moments or weight sums set bit 16.</p>
<p>The tuple/zone/probability bounds are implementation limits, not a measured throughput promise.
Per-zone moment scans stripe sums across 256 local partials and reduce a fixed tree to limit float32 accumulation drift; the scan itself is serial. Each quantile scans its zone's exact distinct-value histogram. A large skewed
zone with 32 quantiles can dominate execution. Every pass respects the default eight-storage-buffer
limit; sort scratch is graph-owned and proportional to tuple capacity. There is no claim of a
browser speed advantage or production-scale envelope until dedicated GPU measurements are recorded.</p>
<p>First-moment recovery uses 288 bytes of integer arrays per active invocation and one additional
walk of the affected zone. <code>estimatedCommandNodeCount</code> is a construction-time upper bound that
includes the raster-band and sort allowances and one publication node per requested named flag.</p>
<h2 id="reference-and-verification">Reference and verification</h2>
<p>The pinned generator is
<code>modules/analysis/test/oracles/fractional-zonal-distribution.py</code>, using Python 3.12,
exactextract 0.3.0, NumPy 2.3.4 and Shapely 2.1.2. Direct <code>exact_extract</code> calls provide quantiles,
mean, population variance and coverage count. <code>numpy.cov(aweights=coverage, ddof=1)</code> independently
provides sample variance; sum/dot composition provides effective support. Geometry fixtures use
exactly representable planar strips and a partial polygon with a hole.</p>
<p>Tests cover repeated values, unequal weights, singleton/empty/all-nodata zones, tiny positive
support, large offsets with small variance, malformed/duplicate tuples, capacity exhaustion,
source triangulation failure, per-frame updates, overlapping zones and explicit disjoint tile
composition. Node kernel audits and numerical GPU parity are separate checks.</p>
<p>References: <a href="https://isciences.github.io/exactextract/operations.html">exactextract operations</a>,
<a href="https://github.com/isciences/exactextract/blob/v0.3.0/src/raster_stats.h">version-pinned histogram integration</a>,
<a href="https://github.com/isciences/exactextract/blob/v0.3.0/src/weighted_quantiles.cpp">version-pinned quantile implementation</a>,
<a href="https://pypi.org/project/exactextract/0.3.0/">exactextract 0.3.0</a>.</p>
<h2 id="executable-examples">Executable examples</h2>
<p>These examples use explicit synthetic inputs and expose real GPU graph captures.</p>
<h3 id="gpurasterfractionalzonaldistribution-1">GPURasterFractionalZonalDistribution</h3>
<p>{/* lens:GPURasterFractionalZonalDistribution */}</p>
<p><a href="/luma-contributors/fn/fractional-zonal-distribution">View Fractional zonal distribution (graph)</a></p>`};export{e as default};