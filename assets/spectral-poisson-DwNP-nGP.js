var e={slug:`api/gpu-raster/spectral-poisson`,title:`Spectral raster Poisson solve`,html:`<h1 id="spectral-raster-poisson-solve">Spectral raster Poisson solve</h1>
<h2 id="gpurasterspectralpoisson"><code>GPURasterSpectralPoisson</code></h2>
<p><code>GPURasterSpectralPoisson</code> from <code>@luma-contributors/analysis/raster-analysis</code> solves
<code>(-Δₕ + α)u = f</code> on a complete planar raster using the discrete five-point stencil. The lengths
of the input affine's column and row basis vectors determine the stencil spacing. Uniform grids
can have unequal axis lengths, rotations and reflections as long as the axes are orthogonal.
Recognized geographic CRS identifiers, angular WKT and angular PROJJSON metadata are rejected.</p>
<p>Pass the forcing as a packed <code>GPURasterBufferBand&#x3C;'float32'></code>. The solve applies the optional
scale, offset, raw no-data sentinel and <code>uint32</code> validity before transforming. Raw and calibrated
forcing must be zero or finite normal float32. Stored bits identify raw subnormals even on devices
that flush them to zero. The caller owns the views and submits the compiled graph.</p>
<table>
<thead>
<tr>
<th><code>boundary</code></th>
<th>Outer cell face convention</th>
<th>Raster cells per axis</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>periodic</code></td>
<td>Wrap to the opposite cell.</td>
<td>Power of two, 2–2048</td>
</tr>
<tr>
<td><code>neumann</code></td>
<td>Ghost equals the adjacent interior value, giving zero normal flux.</td>
<td>Power of two, 1–1024</td>
</tr>
<tr>
<td><code>dirichlet</code></td>
<td>Ghost equals the negative of the adjacent value, giving zero at the face midpoint.</td>
<td>Power of two, 1–1024</td>
</tr>
</tbody>
</table>
<p>Neumann reflects evenly and Dirichlet reflects oddly across the outer faces. Both extensions
double the raster size along each axis. The published <code>GPUFFT2D</code> transforms the extended or
periodic field. For transform dimensions <code>transformWidth</code> and <code>transformHeight</code> and affine axis
lengths <code>columnSpacing</code> and <code>rowSpacing</code>, each retained mode <code>(k, l)</code> is divided by</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span>alpha + 4 sin²(π k / transformWidth) / columnSpacing²</span></span>
<span class="line"><span>      + 4 sin²(π l / transformHeight) / rowSpacing²</span></span></code></pre>
<p>The inverse FFT normalizes the result, which is cropped to the original affine order. The formula
gives the exact discrete eigenvalues, evaluated in float32. FFT work is proportional to
<code>transformWidth * transformHeight * (log(transformWidth) + log(transformHeight))</code>. Scratch grows
linearly with the number of transform cells.</p>
<p>The packed parameter view holds one float32 <code>alpha</code> in inverse squared affine units. Use
<code>getGPURasterSpectralPoissonParameterValues({alpha})</code> to initialize or update the buffer between
submissions. <code>alpha</code> defaults to zero. Positive values must lie in <code>[2^-126, 2^124]</code>. The grid,
boundary, band metadata and view layouts are fixed at construction. Forcing, validity and <code>alpha</code>
can change on each submission.</p>
<p>Periodic and Neumann solves suppress the FFT's DC coefficient and sum the calibrated forcing
exactly in signed integer bins before rounding its mean. At <code>alpha = 0</code>, the solver projects out
that mean and chooses a zero-mean solution. At positive <code>alpha</code>, it adds <code>mean / alpha</code> to the
reconstructed nonconstant solution. Before the forward FFT, the solver subtracts the endpoint
nearest zero when all calibrated values have one sign and their magnitudes differ by at most a
factor of two. This translation is exact and leaves the nonconstant modes unchanged. The
removed-mean diagnostic is rounded directly from the exact sum to binary32.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.values</code></td>
<td>One float32 solution per input cell, in the same affine order.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One uint32 per cell, all ones on success or all zeros on failure.</td>
</tr>
<tr>
<td><code>output.removedMean</code></td>
<td>Optional one-row float32. The projected forcing mean in a singular solve, zero for screened or Dirichlet solves.</td>
</tr>
<tr>
<td><code>output.status.invalidCount</code></td>
<td>Optional one-row uint32. Counts missing, nonfinite or unsupported raw or calibrated forcing cells.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>Optional one-row uint32. One when every cell is solved within the supported range.</td>
</tr>
</tbody>
</table>
<p>Any unsupported forcing cell, invalid <code>alpha</code> or detected range failure invalidates the whole
output. Invalid results receive NaN values and removed mean, zero validity and <code>complete = 0</code>.
Periodic and Neumann frames are incomplete when the largest nonconstant-mode divisor divided
by the smallest exceeds 2^22. Both divisors include the submitted alpha. Transform and
reconstruction range failures preserve the input <code>invalidCount</code>. Padding in
output views is untouched. Preflight checks the aligned ranges of bound raster and parameter
prefixes and separately validates their backing allocation sizes.</p>
<p>Both FFT inputs use power-of-two scaling to keep butterflies in range. The maximum exponent
of the original forcing and the maximum exponent of the spectral response each scale their
respective FFT input to at most 48. The
affine axis coefficients and spectral divisors must fit the supported normal range. The solver
combines constant and nonconstant terms with separate exponent arithmetic before final float32
encoding, with explicit range checks on division, rescaling and reconstruction.</p>
<p>Each complex field uses eight bytes per transform cell. Mirroring increases complex storage
fourfold versus a periodic solve of the same raster size. The graph declares four complex working
fields and one scratch field per FFT. A <code>2048 × 2048</code> transform uses 32 MiB per field, or 192 MiB
of logical complex fields before transient reuse, plus raster-sized forcing and candidate results,
small parameter buffers and caller storage. Every field must fit device storage limits. Kernels
use up to six storage bindings, or seven with all periodic or Neumann diagnostics.</p>
<p>{/* lens:GPURasterSpectralPoisson */}</p>
<p>{/* parameters: GPURasterSpectralPoisson generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterspectralpoisson-parameters"><code>GPURasterSpectralPoisson</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSpectralPoisson</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSpectralPoissonParameterValues(settings?)</code>, writes <code>GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSpectralPoissonParameterValues</code>:</p>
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
<td><code>alpha</code> (optional)</td>
<td><code>number</code></td>
<td>Screen strength in inverse squared affine units. Zero (default) selects Poisson.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};