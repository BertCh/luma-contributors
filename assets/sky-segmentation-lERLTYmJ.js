var e={slug:`api/gpu-raster/sky-segmentation`,title:`Sky segmentation and guided filtering`,html:`<h1 id="sky-segmentation-and-guided-filtering">Sky segmentation and guided filtering</h1>
<p>Import both contributors from <code>@luma-contributors/analysis/raster-analysis</code>. Add them with
<code>graph.add(producer)</code> using caller-owned views bound to that graph. The compiled graph owns
scratch and checkpoint upload buffers. Destroy the compiled graph after use.</p>
<h2 id="gpuimageskysegmentation"><code>GPUImageSkySegmentation</code></h2>
<p>Supply the WebGPU device, image dimensions, a row-major packed RGBA8 raster band, and the bytes
of a Rigi <code>rigi-u2netp-1</code> safetensors checkpoint. Red occupies the low byte, followed by green
and blue. The model ignores alpha. The reader accepts F16 and F32 weights with folded convolution
biases. Construction decodes the supplied bytes into a captured plan. Each activation and weight
binding must fit the device. The package leaves checkpoint supply to the caller.</p>
<p><code>modelSize</code> sets inference resolution independently of the photograph. By default the long side
is 512 pixels, each axis rounds to a multiple of 32, and the minimum axis is 64 pixels. A 1920 ×
1080 image therefore uses a 512 × 288 model grid. For the full checkpoint, use axes divisible by
32 for explicit overrides. The graph uses area reduction or half-pixel bilinear enlargement before
ImageNet normalization. Large area footprints use bounded partial reductions. Dilated convolution,
max pooling, residual addition, concatenation, half-pixel interpolation and sigmoid are graph
nodes. The checkpoint carries the tensor program and parameters.</p>
<p>RGB-guided refinement computes coefficients on the model grid and evaluates them on the photo
grid. The default <code>radius</code> is three model pixels, clipped to the longest axis minus one. The
default <code>epsilon</code> is 0.002. Refinement blends the network and guide predictions around the 0.5
transition and where the model is unsure. Set <code>epsilon</code> at construction or supply a <code>parameters</code>
view packed by <code>getGPURasterGuidedFilterParameterValues(epsilon)</code> to change it between submissions.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>skyProbability</code></td>
<td>One float32 refined probability per input pixel. Missing values are NaN.</td>
</tr>
<tr>
<td><code>rawSkyProbability</code></td>
<td>Optional float32 network probability resampled to each input pixel.</td>
</tr>
<tr>
<td><code>skyMask</code></td>
<td>One uint32 per pixel. One at valid refined probabilities of at least 0.5.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One uint32 per pixel. One for a valid refined probability.</td>
</tr>
<tr>
<td><code>skylineRow</code></td>
<td>One float32 per column. The first falling 0.5 crossing, linearly interpolated in pixels from the upper image edge. The first pixel center is at 0.5.</td>
</tr>
<tr>
<td><code>skylineValidity</code></td>
<td>One uint32 per column. Zero when there is no falling crossing. The corresponding row is NaN.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>Optional one-row uint32. One when every refined pixel is valid, even if some columns have no crossing.</td>
</tr>
</tbody>
</table>
<p>The network mixes spatial evidence, so a zero image validity sample invalidates the whole result.
Invalid pixels publish NaN probability, zero mask and zero validity. Raster views keep input
row order. Use the source affine to georeference them. Use buffers separate from <code>skyProbability</code> for the skyline
outputs because skyline publication reads that probability buffer.</p>
<p>{/* lens:GPUImageSkySegmentation */}</p>
<h2 id="gpurasterguidedfilter"><code>GPURasterGuidedFilter</code></h2>
<p>Supply the device, a shared raster grid, a packed float32 source band and either one normalized
float32 guide band or three co-registered normalized RGB bands. Use identity scale and offset.
Each band can supply uint32 validity to mark missing samples. Moment fitting excludes invalid
or nonfinite samples and guide values outside [0, 1]. Invalid center cells stay missing. The
output keeps the input row order. Use the source affine to georeference it.</p>
<p>The filter computes local regularized covariance regressions and averages their coefficients
with separable clipped box filters. The default radius is four cells, clipped to the longest
axis minus one. Windows use direct accumulation up to eight cells of radius per axis and
parallel prefix differences for larger radii. Signed integer accumulators sum finite float32
moments and coefficients before dividing by the valid count. Moment products and the local
Cholesky solve use float32. Moment planes, batch accumulators and dispatches must fit the
device limits.</p>
<p>Set <code>epsilon</code> at construction or supply a one-float32 <code>parameters</code> view packed by
<code>getGPURasterGuidedFilterParameterValues(epsilon)</code>. The packer defaults to 0.001 and accepts
values from <code>1e-6</code> through <code>1e6</code>. Update the packed view between submissions for live tuning.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>values</code></td>
<td>One float32 regression prediction per cell. Missing cells and cells without usable neighboring coefficients receive NaN.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One uint32 per cell. One for a usable prediction.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>Optional one-row uint32. One when every cell has a usable prediction.</td>
</tr>
</tbody>
</table>
<p>{/* lens:GPURasterGuidedFilter */}</p>
<p>{/* parameters: GPURasterGuidedFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterguidedfilter-parameters"><code>GPURasterGuidedFilter</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterGuidedFilter</code>.</p>
<ul>
<li>Packer: <code>getGPURasterGuidedFilterParameterValues(epsilon?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>epsilon</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};