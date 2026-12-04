var e={slug:`api/gpu-raster/raster-eof-analysis`,title:`Raster EOF analysis and lagged correlation`,html:`<h1 id="raster-eof-analysis-and-lagged-correlation">Raster EOF analysis and lagged correlation</h1>
<p>Empirical orthogonal functions of a raster time series by the method of snapshots, and lagged correlation maps
against an index. Import from <code>@luma-contributors/analysis/raster-analysis</code>. By default, slices
are regular slots. To use elapsed time, supply a strictly increasing
<a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#irregular-date-axis"><code>GPURasterIrregularDateAxis</code></a> as <code>dateAxis</code>.</p>
<h2 id="method-of-snapshots-the-readback-is-explicit">Method of snapshots: the readback is explicit</h2>
<p>A contributor never reads the GPU back, and the eigenproblem is small enough (<code>T x T</code>, <code>T</code> at most 256) to do on the CPU
in binary64. The flow is three steps, and the middle one needs your readback:</p>
<ol>
<li><code>GPURasterSnapshotCovariance</code> writes the Gram matrix <code>X_w' X_w</code> as fixed-point words.</li>
<li>Read <code>output.covarianceWords</code> back, then call <code>getGPURasterSnapshotCovarianceMatrix</code> and
<code>getGPURasterSnapshotEOFDecomposition</code> on the CPU. The decomposition is a cyclic Jacobi eigendecomposition.
Its convergence test uses a scaled Frobenius norm to protect the squared terms at extreme
magnitudes. For a Gram matrix <code>[a,a; a,a]</code>, the explained fractions are <code>[1,0]</code> at both
<code>a = 1e-200</code> and <code>a = 1e200</code>. Sample variances use the input's units. To use the returned
<code>singularValues</code> for projection, nonzero singular values must fit in float32.</li>
<li>Upload <code>temporalModes</code> and <code>singularValues</code>, and run <code>GPURasterEOFProjection</code> for the spatial EOF maps.</li>
</ol>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterSnapshotCovarianceParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterSnapshotCovarianceMatrix,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterSnapshotEOFDecomposition</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {readPackedBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 2..256</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> modeCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 1..min(sliceCount, 32) for GPU projection</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Resolve the physical buffer backing output.covarianceWords after executing the graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> covarianceBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> covarianceByteOffset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// output.covarianceWords.byteOffset in that buffer</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> entryCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sliceCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (sliceCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Reads exactly three words per upper-triangle entry via bounded readAsync(byteOffset, byteLength).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The helper respects the returned Uint8Array's byteOffset and byteLength.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameterValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterSnapshotCovarianceParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({maximumValueMagnitude: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">40</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, cellCount);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Step 1 on the GPU, with parameterValues uploaded as \`parameters\`.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Step 2 after executing the GPU graph:</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(covarianceBuffer, covarianceByteOffset, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, entryCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> matrix</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterSnapshotCovarianceMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(words, sliceCount, parameterValues[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decomposition</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterSnapshotEOFDecomposition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(matrix, sliceCount, modeCount);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Step 3: upload decomposition.temporalModes and decomposition.singularValues.</span></span></code></pre>
<h2 id="gpurastersnapshotcovariance"><code>GPURasterSnapshotCovariance</code></h2>
<p>Chooses a temporal anchor per cell: the first sample when every observation has the same sign and
is within a factor of two of it (so each subtraction is exact), otherwise zero. It sums anchored
observations in a local 96-bit accumulator before computing the mean offset, preserving cancellation
and small signed observations. It forms anomalies as <code>(value - anchor) - meanOffset</code>, then accumulates <code>weight * anomaly[s] * anomaly[t]</code> over cells for every pair of
slices. A cell with any missing sample, a sample above <code>maximumValueMagnitude</code>, or a weight outside <code>(0, 1]</code> is excluded
entirely, so results reflect complete cases; <code>keptCellCount</code> reports how many contributed. The sum uses the shared 96-bit
fixed-point accumulator, per block of 256 cells and matrix entry, so it is independent of thread order and reaches CPU
decoding at full precision. Accumulation invocations (<code>ceil(cells / 256) * T * (T + 1) / 2</code>) are limited to 65,535 workgroups of 256 in one dispatch, exactly
16,776,960 invocations, and a larger raster is refused at construction.</p>
<p><strong>Area weighting.</strong> A weight <code>w</code> is applied as <code>sqrt(w)</code> on the data matrix, so pass <code>cos(latitude)</code> on a regular
latitude-longitude grid. Weights scale the anomaly products, not the temporal mean.</p>
<p>With <code>dateAxis</code>, divide half the adjacent interval at each endpoint and half the span over both
neighbors at each interior date by the full acquisition span. These normalized trapezoidal
weights determine each cell's temporal mean. Before forming the Gram matrix, multiply the
centered value by the square root of its time weight and the square root of its area weight.</p>
<p><code>maximumValueMagnitude</code> is at most <code>MAXIMUM_RASTER_SNAPSHOT_COVARIANCE_VALUE_MAGNITUDE</code> (<code>2^62</code>)
on both routes. The parameter packer rejects bounds above this limit. Uploading an unsupported
bound directly produces zero kept cells.</p>
<p>{/* parameters: GPURasterSnapshotCovariance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastersnapshotcovariance-parameters"><code>GPURasterSnapshotCovariance</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSnapshotCovariance</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSnapshotCovarianceParameterValues(settings, cellCount)</code>, writes <code>GPU_RASTER_SNAPSHOT_COVARIANCE_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>cellCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSnapshotCovarianceParameterValues</code>:</p>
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
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Largest absolute sample, in [0, 2^62]. A sample above it excludes its cell.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="getgpurastersnapshoteofdecomposition"><code>getGPURasterSnapshotEOFDecomposition</code></h2>
<p>Eigendecomposes the Gram matrix. <code>singularValues</code> are <code>sqrt(eigenvalue)</code>; <code>explainedVariance</code> is <code>s^2 / (T - 1)</code>;
<code>explainedVarianceRatio</code> is over the trace. <code>temporalModes</code> are mode-major and orthonormal.</p>
<p>For a Gram matrix built with <code>dateAxis</code>, pass <code>'normalized-quadrature'</code> as the fourth argument to
<code>getGPURasterSnapshotEOFDecomposition</code>. The eigenvalues already give the time-weighted explained
variance. The default <code>'sample'</code> normalization divides by <code>max(sliceCount - 1, 1)</code>.</p>
<p><strong>Sign convention.</strong> Singular vectors have no intrinsic sign. Each temporal mode is flipped so that its largest-magnitude
entry (the first on a tie) is positive, and a spatial EOF takes its sign from its temporal mode. This is the convention
tested here against a NumPy SVD with the same rule; it is not claimed to equal xeofs' rule. Negating the data leaves
a temporal mode unchanged and negates the corresponding EOF.</p>
<h2 id="gpurastereofprojection"><code>GPURasterEOFProjection</code></h2>
<p><code>u[cell, mode] = sqrt(weight) * sum_t((x[cell, t] - mean[cell]) * v[t, mode]) / s[mode]</code>. <code>componentSpace: 'weighted'</code>
(the default) publishes the left singular vectors of the weighted matrix, orthonormal under the plain dot product.
<code>'value'</code> divides by <code>sqrt(weight)</code>, giving a pattern in the field's own units, orthonormal under the area-weighted dot
product. The GPU projection accepts at most 32 modes per cell (<code>MAXIMUM_EOF_PROJECTION_MODE_COUNT</code>).
Both GPU steps use the same anchor selection and local fixed-point temporal sum, keeping small temporal
contrasts on a large common offset and small observations in a signed field. Excluded cells are NaN with status 1; a mode with a zero singular value is NaN.</p>
<p>For dated projection, pass the same <code>dateAxis</code> used for covariance and keep the order of the
acquisitions when uploading the field and temporal modes. The projection uses the same weighted
mean and square-root time scaling as the Gram matrix. An unsupported uploaded
<code>maximumValueMagnitude</code> excludes every cell, as in the covariance calculation.</p>
<p>Reference: a binary64 NumPy SVD of the weighted anomaly matrix (<code>test/oracles/rts07-snapshot-eof-numpy.py</code>). <strong>xeofs (MIT)
was not run</strong> (it was not installed, to stay within the disk available when the fixture was generated), so the EOF definition is verified but the package itself is a pending oracle.</p>
<p>{/* parameters: GPURasterEOFProjection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastereofprojection-parameters"><code>GPURasterEOFProjection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEOFProjection</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSnapshotCovarianceParameterValues(settings, cellCount)</code>, writes <code>GPU_RASTER_SNAPSHOT_COVARIANCE_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>cellCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSnapshotCovarianceParameterValues</code>:</p>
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
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Largest absolute sample, in [0, 2^62]. A sample above it excludes its cell.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterlaggedcorrelation"><code>GPURasterLaggedCorrelation</code></h2>
<p>Pearson correlation of each cell against <code>referenceIndex</code> at fixed slice <code>lags</code>. At lag <code>L</code> the pairs are
<code>index[t]</code> and <code>cell[t + L]</code>, so a <strong>positive lag means the index leads the cell</strong>. Pairs are pairwise-complete and
means and variances are taken over those pairs. Below <code>minimumPairCount</code> the status is 1 and the value NaN;
zero variance is status 2: every paired index value, or every paired cell value, is equal. Any other series is
correlated whatever its offset or magnitude, because each series is scaled by an exact power of two and centred on
its first paired value before the sums. Reference: NumPy, the same fixture.</p>
<p>A supplied packer target must hold at least <code>GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH = 1</code> float32 element.
Short targets throw before any write; oversized targets, including nonzero-offset subviews, preserve
the tail beyond that record and surrounding backing elements.</p>
<p>For irregular acquisitions, pass <code>dateAxis</code> with <code>lagTicks</code> in place of slice <code>lags</code>.
<code>getGPURasterLaggedCorrelationDateLagValues</code> packs signed Int64 bigint offsets into low/high words
for the <code>uint32x2</code> view. Up to 64 lags and 256 slices are supported. The view length fixes the
output shape, and the offsets can be rewritten between submissions. At lag <code>L</code>, a reference
observation at tick <code>t</code> pairs with a cell observation at exactly <code>t + L</code>. A missing date or
signed Int64 overflow supplies no pair. Every cell and the reference use the same acquisition axis.</p>
<p>{/* parameters: GPURasterLaggedCorrelation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterlaggedcorrelation-parameters"><code>GPURasterLaggedCorrelation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterLaggedCorrelation</code>.</p>
<ul>
<li>Packer: <code>getGPURasterLaggedCorrelationParameterValues(settings?)</code>, writes <code>GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterLaggedCorrelationParameterValues</code>:</p>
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
<td><code>minimumPairCount</code> (optional)</td>
<td><code>number</code></td>
<td>Fewest valid <code>(index, cell)</code> pairs for a correlation; defaults to 3.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};