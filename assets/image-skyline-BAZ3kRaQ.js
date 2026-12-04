var e={slug:`api/gpu-raster/image-skyline`,title:`Image skyline detection`,html:`<h1 id="image-skyline-detection">Image skyline detection</h1>
<h2 id="gpuimageskyline"><code>GPUImageSkyline</code></h2>
<p>Extract a sky-to-foreground boundary from a photograph with <code>GPUImageSkyline</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. This classical detector fits a color model from the
image itself. Add the contributor with <code>graph.add(new GPUImageSkyline({device, grid, image, parameters, output}))</code>. Supply the target graph's device and caller-owned output views.</p>
<p>The image is a top-to-bottom row-major raster band with one packed <code>uint32</code> RGBA8 word per pixel.
Red occupies bits 0–7, green bits 8–15 and blue bits 16–23. The detector ignores alpha. Use identity
scale and offset and supply explicit band validity for missing pixels. Neighborhood features mix
samples, so a single zero validity word invalidates the image. The sky mask and probability retain
the input row order and can use the source affine. The skyline denotes one row in image coordinates
per column, measured down from the top.</p>
<h3 id="fit-and-boundary">Fit and boundary</h3>
<p>Central luminance gradients and vertical color steps measure image texture and edge strength. An
eight-term polynomial color model uses stride-four samples, ridge regularization and Cauchy
reweighting. The seed fit prioritizes likely sky near the top. A second fit uses samples above the
first boundary. An unsuccessful fit keeps the previous sky probability plane, starting with the
heuristic prior. <code>maximumIterations</code> allows four attempted solves per fit by default. Zero traces
the heuristic sky probability once and skips both fits. GPU dispatches for later fit rounds stay
inactive after a fit stops.</p>
<p>The detector combines asymmetric sky and non-sky band costs with capped edge rewards. It subtracts
each candidate edge reward from the column's largest capped reward before multiplying by
<code>edgeWeight</code>. The recurrence adds edge, band and transition costs separately and tracks a float32
rounding correction alongside each path cost. It compares the leading cost and then the correction
so large edge deficits do not erase the band evidence in tied paths. A segmented scan sums bounded
fixed-point probabilities. Viterbi considers integer boundary rows from zero through <code>height</code>.
A row change within <code>maximumRowStep</code> costs the lesser of
<code>jumpCap</code> and <code>jumpCost</code> times the vertical distance. The default hard step is the lesser of 40 and
the image height. Zero restricts the path to a constant integer row, and <code>height</code> admits every
transition. Steps above 64 use parallel directional range minima. Ties between predecessors favor
the same row, then the closer row, then the smaller row. A terminal tie favors the smallest row.</p>
<p>An edge parabola refines the published row by up to half a pixel. Concavity within eight float32
epsilons of the local edge scale retains the integer row. Confidence incorporates edge contrast,
darkening polarity and the separation of model probabilities on either side of the boundary.
Continuity weighting downweights short runs and rejects short upward runs above both neighbors.
Local upper-median trend weighting attenuates upward excursions, using the global upper median when
local support is sparse. Both trend medians use only observations with positive confidence at or
above the cutoff. The local trend radius is <code>min(64, round(0.10 * width))</code> columns. The maximum
rejected spike width is <code>min(32, max(2, round(0.02 * width)))</code> columns, and the spike median radius
is <code>min(64, max(2 * maximumSpikeWidth, round(0.04 * width)))</code>. Each local median therefore inspects a
neighborhood of at most 129 columns. The mask retains the integer segmentation where a column lacks
a usable subpixel observation.</p>
<h3 id="output-views">Output views</h3>
<table>
<thead>
<tr>
<th>Field</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>skylineRow</code></td>
<td>One float32 row per column. NaN indicates inadequate margin or confidence.</td>
</tr>
<tr>
<td><code>confidence</code></td>
<td>One float32 value in [0, 1] per column, zero for unusable observations.</td>
</tr>
<tr>
<td><code>skyMask</code></td>
<td>One uint32 per pixel, one strictly above the integer Viterbi boundary.</td>
</tr>
<tr>
<td><code>skyProbability</code></td>
<td>Optional float32 classifier score per pixel, before boundary extraction.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Optional uint32 per column, one for a finite output row.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>Optional one-row uint32 views, rewritten on each submission.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when input validity permits publication, including fallbacks and budget exits.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Attempted solves across both fits, including attempts that stop for insufficient weight.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when both fits met the coefficient and scale tolerance on a valid image.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a fit used its budget without meeting its stopping criterion, or the valid image used a zero budget. An early low-weight stop alone leaves it clear.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One on a processed image because the prefix scan quantizes probabilities. The optional probability view holds the float32 scores.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Exact count of rejected input pixels. A nonzero count publishes NaN rows and zero confidence, validity, mask and probability.</td>
</tr>
</tbody>
</table>
<h3 id="replay-and-limits">Replay and limits</h3>
<p>Keep image dimensions, device, view topology, <code>maximumRowStep</code> and <code>maximumIterations</code> fixed for the
compiled graph. Image contents, band validity and parameter values can change between submissions.
Use <code>getGPUImageSkylineParameterValues(grid, options)</code> to fill a seven-word float32
<code>GPUParameterBuffer</code> and import it to the graph. The words are <code>belowBand</code>, <code>aboveBand</code>,
<code>edgeWeight</code>, <code>jumpCost</code>, <code>jumpCap</code>, <code>minimumConfidence</code> and <code>fitTolerance</code>, in that order.
The band defaults round 15% and 20% of the image height, respectively. Each defaults to at least
eight rows, subject to the image height.
The remaining defaults are 60, 2, 80, 0.1 and 1e-5, respectively. The packer bounds each band
between zero and the image height, each cost between zero and <code>2 ** 125 / (width * height)</code>,
and the confidence and tolerance between zero and one.</p>
<p>Use packed output views of exactly the documented lengths. Writable bindings must be aligned and
disjoint, with backing buffers separate from the inputs. The contributor declares the commands,
and the caller submits them and reads results. Construction checks storage bindings, buffer and
workgroup storage sizes, storage slots, dispatch dimensions and command count. Scratch bindings
include three float32 image planes and two float32 words per Viterbi state. Image dimensions also
respect 32-bit indexing and the float32 half-pixel limit of 8,388,607 rows. The graph uses batches
of up to 64 dependent
backtracking links per command. Increasing width raises graph compilation cost even for a
shallow photograph.</p>
<p>The detector follows Rigi's MIT-licensed classical skyline detector, GPU Viterbi implementation and
<code>rejectSpikes</code> cleanup. The Node oracle uses Gaussian elimination and an exhaustive float64
recurrence. The GPU uses Cholesky and fixed-order reductions, so float32 and prefix rounding can
change near-tied boundaries.</p>
<p>{/* lens:GPUImageSkyline */}</p>
<p>{/* parameters: GPUImageSkyline generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuimageskyline-parameters"><code>GPUImageSkyline</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUImageSkyline</code>.</p>
<ul>
<li>Packer: <code>getGPUImageSkylineParameterValues(grid, options?)</code>, writes <code>GPU_IMAGE_SKYLINE_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>{width: number; height: number}</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUImageSkylineParameterValues</code>:</p>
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
<td><code>belowBand</code> (optional)</td>
<td><code>number</code></td>
<td>Rows below a candidate in which sky probability is penalized.</td>
</tr>
<tr>
<td><code>aboveBand</code> (optional)</td>
<td><code>number</code></td>
<td>Rows above a candidate in which non-sky probability is fully penalized.</td>
</tr>
<tr>
<td><code>edgeWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of the vertical colour edge reward.</td>
</tr>
<tr>
<td><code>jumpCost</code> (optional)</td>
<td><code>number</code></td>
<td>Cost per row of vertical change within the admissible Viterbi step.</td>
</tr>
<tr>
<td><code>jumpCap</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum transition penalty within the admissible Viterbi step.</td>
</tr>
<tr>
<td><code>minimumConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>Columns below this confidence publish NaN and zero.</td>
</tr>
<tr>
<td><code>fitTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative coefficient and scale tolerance for the robust fit.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};