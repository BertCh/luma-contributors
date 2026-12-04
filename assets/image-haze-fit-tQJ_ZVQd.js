var e={slug:`api/gpu-raster/image-haze-fit`,title:`Depth-guided image dehazing`,html:`<h1 id="depth-guided-image-dehazing">Depth-guided image dehazing</h1>
<h2 id="gpuimagehazefit"><code>GPUImageHazeFit</code></h2>
<p>Import <code>GPUImageHazeFit</code> from <code>@luma-contributors/analysis/raster-analysis</code> and register it
with <code>graph.add(new GPUImageHazeFit({device, grid, image, range, parameters, output}))</code>.
The contributor fits airlight and extinction separately for red, green and blue, then
inverts the aerial-perspective model on the GPU.</p>
<p>Supply buffer-backed <code>float32</code> bands as <code>image.red</code>, <code>image.green</code>, <code>image.blue</code> and <code>range</code>
on one already-aligned grid. Each band can supply <code>validity</code>, <code>noDataValue</code>, <code>scale</code> and
<code>offset</code>. Raw missing samples, including NaN, are excluded before calibration. Calibrated
color must be linear and in [0, 1]. Calibrated range must be finite and nonnegative, with
zero denoting sky. Output pixels keep the input affine and pixel order.</p>
<h3 id="fit-and-recovery">Fit and recovery</h3>
<p>An optional uint32 <code>mask</code> limits the pixels used for the fit. <code>skyMask</code> gives preference to
a cohort of valid zero-range pixels. With insufficient support in that cohort, the fit uses
all eligible zero-range pixels. Airlight is the channelwise median of the sky samples at or
above the cohort's 40th-percentile luminance rank. A fixed-point luminance key uses weights
2126, 7152 and 722 with 49 fractional bits before division by 10000. Insufficient sky yields
airlight [0.62, 0.70, 0.80] and zero <code>skySampleCount</code>.</p>
<p>Positive-range samples enter 24 logarithmic distance bands after a four-neighbor log-range
edge test and optional square dilation. <code>depthEdgeRadius</code> accepts 0–8 pixels and defaults
to <code>min(8, max(1, round(3 * grid.width / 1024)))</code>. A zero <code>maximumLogRangeJump</code> disables
edge rejection. Each band must meet both the absolute population floor and the 0.2% relative
floor. The fit uses the inclusive 1st–9th percentile dark tail in each channel, taking the
ceiling of the lower rank and the floor of the upper rank. Each channel contributes its own
mean intensity and geometric-mean range, with a shared square-root population weight.</p>
<p>A fit needs at least three bands with dark-tail support in all channels, contrast above four
float32 epsilons relative to each channel's airlight, and at least one band per channel whose
transmission differs between the extinction bounds. The solver profiles dark radiance at 65
log-spaced extinction candidates per channel. It bisects the slope of an interior bracket
with a sign change and uses golden-section objective comparisons otherwise. A transmission
denominator at or below <code>1e-12</code> gives zero profiled dark radiance. Later rounds apply Cauchy
weights and a gray prior. Convergence compares relative extinction change and absolute
dark-radiance change. <code>maximumIterations</code> accepts 1–32 rounds and defaults to four.</p>
<p>Recovery uses <code>J = A + (I - A) / max(minimumTransmission, exp(-beta * distance))</code>. The fit
applies to all valid positive-range pixels, including pixels outside the fit mask or range
window. The output is unclipped and valid sky is copied through. Without a fit, valid sky
and airlight remain available and terrain RGB, extinction and dark radiance are NaN.</p>
<h3 id="outputs-and-replay">Outputs and replay</h3>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>airlight</code></td>
<td>Three float32 airlight values in RGB order, in linear intensity units.</td>
</tr>
<tr>
<td><code>extinction</code></td>
<td>Three float32 extinction values in RGB order, in inverse range units.</td>
</tr>
<tr>
<td><code>dehazed</code></td>
<td>One packed float32x3 row of recovered linear RGB per pixel.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One uint32 per pixel. Zero marks missing input, invalid parameters or terrain without a fit.</td>
</tr>
<tr>
<td><code>darkRadiance</code></td>
<td>Optional three float32 fitted dark-radiance values in RGB order.</td>
</tr>
<tr>
<td><code>skySampleCount</code></td>
<td>Optional uint32 count of sky samples at or above the luminance cutoff, or zero on fallback.</td>
</tr>
<tr>
<td><code>bandCount</code></td>
<td>Optional uint32 count of distance bands with usable dark tails in all channels.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when the fit converged with measured airlight.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One because the fit summarizes samples into bands and uses a bounded search.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Number of robust rounds performed.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>One when the coefficient-change criterion was met.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>One when the fit used the full budget without convergence. The current fit is still published.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Number of source pixels with invalid RGB or range, independent of fit selection.</td>
</tr>
</tbody>
</table>
<p>Status views are optional one-row uint32 buffers. Use disjoint output bindings on buffers
separate from the inputs. Update buffer contents between submissions. The graph rewrites all
bound output words on replay. Invalid packed parameters set model coefficients and RGB to NaN,
clear validity, support counts and fit progress, and keep the source invalid count and
approximation flag available.</p>
<p>Use <code>getGPUImageHazeFitParameterValues(options)</code> to pack ten float32 words for per-frame
updates with <code>GPUParameterBuffer</code>. Each pair of range or extinction bounds must have distinct,
ascending float32 logarithms. Sample floors are integers in [1, 16777216]. Adjust distances
and inverse-distance settings together when changing units. Construction checks device buffer,
binding, workgroup and dispatch limits. The largest scratch binding is
<code>max(16 * grid.width * grid.height, 150528)</code> bytes.</p>
<p>The classical fit follows Rigi's free-extinction model. It accepts aligned rasters and
caller-supplied masks and performs the robust solve on the device.</p>
<p>{/* lens:GPUImageHazeFit */}</p>
<p>{/* parameters: GPUImageHazeFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimagehazefit-parameters"><code>GPUImageHazeFit</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageHazeFit</code>.</p>
<ul>
<li>Packer: <code>getGPUImageHazeFitParameterValues(options?)</code>, writes <code>GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageHazeFitParameterValues</code>:</p>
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
<td><code>minimumRange</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive lower edge of the logarithmic distance bands. Defaults to 200.</td>
</tr>
<tr>
<td><code>maximumRange</code> (optional)</td>
<td><code>number</code></td>
<td>Exclusive upper edge of the logarithmic distance bands. Defaults to 150000.</td>
</tr>
<tr>
<td><code>minimumTransmission</code> (optional)</td>
<td><code>number</code></td>
<td>Lower bound on transmission. One copies calibrated samples where recovery is valid. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>minimumExtinction</code> (optional)</td>
<td><code>number</code></td>
<td>Lower bound of extinction in inverse range units. Defaults to 1e-7.</td>
</tr>
<tr>
<td><code>maximumExtinction</code> (optional)</td>
<td><code>number</code></td>
<td>Upper bound of extinction in inverse range units. Defaults to 1e-3.</td>
</tr>
<tr>
<td><code>minimumSkyCount</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum sky population before the brighter-sky filter. Defaults to 20.</td>
</tr>
<tr>
<td><code>minimumBandCount</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute minimum band population, in addition to Rigi's 0.2% rule. Defaults to 40.</td>
</tr>
<tr>
<td><code>minimumTailCount</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum selected dark-tail population per channel per band. Defaults to 5.</td>
</tr>
<tr>
<td><code>maximumLogRangeJump</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum log-range jump across a 4-neighbor edge. Zero disables the test. Defaults to 0.12.</td>
</tr>
<tr>
<td><code>fitTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative extinction and absolute dark-radiance tolerance between rounds. Defaults to 1e-3.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};