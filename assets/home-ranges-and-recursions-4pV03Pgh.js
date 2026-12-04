var e={slug:`api/gpu-spatial-analysis/home-ranges-and-recursions`,title:`Home ranges and recursions`,html:`<h1 id="home-ranges-and-recursions">Home ranges and recursions</h1>
<p>Brownian bridge utilization distributions with volume isopleths, and recursion analysis (revisits,
residence time, first passage time) of trajectories. Planar only. Out of scope: continuous-time
movement models and autocorrelated kernel density estimation (ctmm).</p>
<p>None of this was checked against the R packages <code>move</code> or <code>recurse</code>: R is not installed here, the
licence of <code>move</code> is not verified, and both are used only as definitions. Tests use binary64 CPU
references written from the formulas below, and cases with hand-computable answers.</p>
<h2 id="gpubrownianbridgeutilization"><code>GPUBrownianBridgeUtilization</code></h2>
<p>The utilization distribution of Horne et al. (Ecology 2007). Between fixes <code>a</code> and <code>b</code>, <code>T</code> apart
in time, the position <code>alpha T</code> after <code>a</code> is bivariate normal with mean <code>a + alpha (b - a)</code> and
variance <code>T alpha (1 - alpha) sigma^2 + (1 - alpha)^2 delta_a^2 + alpha^2 delta_b^2</code>, with <code>sigma^2</code>
the Brownian motion variance (length squared per time unit) and <code>delta</code> the location errors. The
density of a cell is the duration-weighted average, over all segments, of the time average of that
normal density at the cell centre. The time average over a segment is the midpoint rule with
<code>subStepCount</code> steps (default 15).</p>
<p>The dynamic Brownian bridge (Kranstauber et al. 2012) differs only in giving a variance per
segment: <code>motionVariances</code> has one row per fix, the variance of the segment that starts there. The
CPU helpers <code>estimateBrownianMotionVariance</code> and <code>estimateWindowedBrownianMotionVariance</code> produce
it (binary64, a leave-one-out maximum likelihood in the manner of Horne et al.). The likelihood
predicts every second fix from its two neighbours with variance
<code>T alpha (1 - alpha) sigma^2 + (1 - alpha)^2 delta_a^2 + alpha^2 delta_b^2 + delta_i^2</code>: the last
term is the location error of the predicted fix itself, which the three-term bridge variance of
<code>BBMM</code> and <code>move</code> leaves out. With a location error above 0 the estimate is therefore lower than
theirs (15.6 against 28.5 on a simulated walk of true variance 15 and location error 20); with no
location error the two are the same. The windowed estimate fits a single variance per window.
Use <code>estimateDynamicBrownianMotionVariance</code> for the change-point fit below.
Both estimators include the exact lower bound of zero motion variance. For diagnostics,
<code>estimateBrownianMotionVarianceWithStatus</code> returns <code>{motionVariance, status: {lowerBoundReached}}</code>;
the flag is true when the estimate is zero. <code>estimateWindowedBrownianMotionVarianceWithStatus</code>
returns <code>{motionVariances, segmentStatus}</code>, with the same diagnostic for each segment's window.
If at least one bridge has zero error variance and all zero-error bridges have zero residual,
the likelihood grows without bound as motion variance approaches zero. Both APIs return exactly
zero with <code>lowerBoundReached: true</code> for that limit, even when other bridges have positive error.
Any nonzero residual on a zero-error bridge rules out this singular boundary.
Windows with fewer than three fixes, unusable terms (including non-finite coordinates, times or
location errors), or no finite likelihood candidate return NaN and <code>lowerBoundReached: false</code>.
Boundary comparisons use stable likelihood differences, including when coordinates and errors
are rescaled or the optimum is positive but very near zero. The likelihood difference
keeps a small-change series near zero and uses log/reciprocal-variance differences for large ratios,
so heterogeneous location errors do not erase the boundary likelihood. The scan includes the
individual terms' error-transition and positive-optimum scales and refines each detected local
peak; it does not assume the mean residual scale brackets the best peak. Zero-residual terms skip
the reciprocal penalty, including for subnormal positive error variances. The estimator uses the
closed-form mean residual scale when all location errors are zero. For nonzero errors,
overlapping logarithmic scan intervals are merged before scoring; the interval from zero to the
first positive sample is refined even when that sample has a lower likelihood than zero. Thus a
positive optimum below the scan spacing is not labelled as a boundary optimum. The numeric-only helper
does not retain a per-segment diagnostic array. The original
helpers still return a number or <code>Float64Array</code>. The CPU and GPU utilization operations both
accept zero motion variance; positive location error still supplies the bridge's uncertainty.</p>
<p>The windowed helpers return one variance per segment (<code>fixCount - 1</code>), while utilization requires
one row per fix. Allocate the per-fix column and copy each track's segment variances at its first
fix row, leaving that track's unused final row zero. For one three-fix track:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {estimateWindowedBrownianMotionVariance} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> track</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {x: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], y: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], times: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentVariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> estimateWindowedBrownianMotionVariance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(track, {locationError: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> motionVariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(track.times.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">motionVariances.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(segmentVariances); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [0, 0, 0], including the unused final row</span></span></code></pre>
<p>For packed tracks, use <code>motionVariances.set(segmentVariances, trackOffsets[trackRow])</code> for each
separately estimated track. Do not concatenate the segment columns without the final rows.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code>, <code>timestamps</code>, <code>trackOffsets</code></td>
<td>The trajectory port</td>
</tr>
<tr>
<td><code>motionVariances</code>, <code>locationErrors</code></td>
<td>One float32 per fix</td>
</tr>
<tr>
<td><code>gridSize</code>, <code>parameters</code></td>
<td>Grid size (compile-time) and extent from <code>getGPUBrownianBridgeUtilizationParameterValues</code></td>
</tr>
<tr>
<td><code>output.density</code></td>
<td>Density per unit area at each cell centre, row 0 at the smallest y</td>
</tr>
</tbody>
</table>
<p><code>density</code> is cell-centre density in inverse square coordinate units, not probability per cell.
The area-weighted raster sum approximates captured mass and can exceed one on coarse grids.
For two stationary fixes at <code>(0, 0)</code>, times <code>[0, 1]</code>, location errors <code>[1, 1]</code>, zero motion variance
and one midpoint substep, the midpoint variance is <code>1/2</code>; the centre density is <code>1 / π</code>.
One cell spanning <code>[-5, -5, 5, 5]</code> estimates mass <code>100 / π ≈ 31.8309886</code>, despite the analytic
Gaussian total mass being 1. Refine the grid to reduce spatial quadrature error; expand the extent
to capture more tails, then check stability of both mass and isopleths under further refinement.
If extent endpoints collapse after float32 packing, translate coordinates to a local planar origin
and pack the translated extent; increasing <code>gridSize</code> cannot recover collapsed coordinates.</p>
<p><code>tailPolicy: 'truncate-at-seven-sigma'</code> skips segments outside a conservative seven-sigma
support box for that cell; <code>tailPolicy: 'full'</code> retains the full Gaussian tail. An explicit policy
applies to the direct GPU class and both GPU/CPU operation forms. Historical omitted defaults remain
GPU <code>'truncate-at-seven-sigma'</code> and CPU <code>'full'</code>; supply the same policy to compare backends.
The first and last segments are used (<code>move</code> omits them by default). The tier is reference: every cell loops over
all fixes, so the GPU fix count is limited to 16,384 total fixes across all tracks.
The CPU utilization reference's default retains all positive-variance midpoint Gaussian tails.
An explicit <code>subStepCount</code> applies to both forms (default 15), as does an explicit <code>tailPolicy</code>.
Neither form renormalizes bridge density to the chosen extent.</p>
<p>Kepler's <code>trajectory-brownian-bridge</code> and <code>trajectory-isopleths</code> bindings accept one fix when
padding gives a valid float32 extent. With no bridge segment the requested grid is all zero;
the isopleth selects no cells. Both summaries retain <code>gridWidth</code>, <code>gridHeight</code> and numeric
<code>empty</code> (1 for zero positive density, otherwise 0), independently of the published <code>cellCount</code>.</p>
<h3 id="dynamic-brownian-motion-variance">Dynamic Brownian motion variance</h3>
<p>Import <code>estimateDynamicBrownianMotionVariance</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. It fits one planar track on the CPU in
binary64. Supply equal-length <code>x</code>, <code>y</code> and <code>times</code> columns with finite coordinates and strictly
increasing times. Optional <code>locationError</code> is a nonnegative finite standard deviation, given
as a scalar or one value per fix. Use an odd <code>windowSize</code> from 7 through 127 (default 31).
Use an odd <code>margin</code> from 3 through <code>floor((windowSize - 1) / 2)</code>. The default is the largest
admissible odd margin up to 11.</p>
<p>For each full window, the estimator compares a pooled fit with fits that allow one change
point. It predicts every other fix from its neighbors and considers splits at shared bridge
endpoints, so the pooled and split fits score the same residuals. The location error in each
likelihood comes from the two endpoints. A split wins when twice its log-likelihood gain
exceeds <code>log(windowSize)</code>. Tied winning splits keep the earlier fix.
<a href="https://doi.org/10.1111/j.1365-2656.2012.01955.x">Kranstauber et al. (2012)</a>
<a href="https://github.com/cran/move/blob/master/R/brownianmotionvariancedyn.R#L89-L109">Reference BIC calculation</a></p>
<p><code>windowChangePointRows[windowStart]</code> holds the selected fix row, or <code>0xffffffff</code> when the
window has no selected split. Invalid input, a singular pooled or admissible split fit, or a
nonfinite fit or score makes that window indeterminate and increments <code>status.invalidCount</code>.
Where the optimizer forms its initial variance estimate, the sum of squared residuals divided
individually by twice their bridge weights must fit in binary64, even when the mean would fit.
A track shorter than <code>windowSize</code> has no full windows.</p>
<p>Each window contributes only to the segments between its margin boundaries. A segment gets
<code>validity = 1</code> and the mean of its covering estimates when it has the maximum coverage
available on the track and all covering fits are usable. Other <code>motionVariances</code> entries are
<code>NaN</code>. Variance is in squared coordinate units per time unit. For utilization, pack each
contiguous valid segment run as a separate track with its endpoint fixes and one unused
variance at the terminal fix. This keeps durations of rejected segments out of normalization.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {estimateDynamicBrownianMotionVariance} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> track</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  x: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  y: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  times: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fit</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> estimateDynamicBrownianMotionVariance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(track, {windowSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, margin: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Segments 2 through 5 are valid in this fixture, with a split at fix 4.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> motionVariances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fixes 2 through 6, with one terminal slot.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">motionVariances.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(fit.motionVariances.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span></code></pre>
<p>{/* lens:GPUBrownianBridgeUtilization */}</p>
<p>{/* parameters: GPUBrownianBridgeUtilization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpubrownianbridgeutilization-parameters"><code>GPUBrownianBridgeUtilization</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUBrownianBridgeUtilization</code>.</p>
<ul>
<li>Packer: <code>getGPUBrownianBridgeUtilizationParameterValues(settings)</code>, writes <code>GPU_BROWNIAN_BRIDGE_UTILIZATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUBrownianBridgeUtilizationParameterValues</code>:</p>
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
<td><code>extent</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Grid extent <code>[minX, minY, maxX, maxY]</code>; the cells are <code>gridSize</code> equal rectangles, row 0 at the smallest y.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuutilizationvolumeisopleths"><code>GPUUtilizationVolumeIsopleths</code></h2>
<p>Normalizes over the supplied raster's positive finite density, not over the unobserved plane.
With equal-area cells this is the area-weighted raster normalization; it does not repair coarse-grid
quadrature or restore mass outside the extent. Nonpositive or nonfinite rows have volume 1 and
inside 0; an all-empty raster selects no cells. All grid rows are written; there is no compact tail.</p>
<p>Sorts the cells by density and takes a cumulative sum, giving each cell the share of total mass
held by the cells at least as dense as it, its own mass included (<code>output.volume</code>), and a mask
<code>output.inside</code> of the smallest set of densest cells whose mass reaches <code>level</code>. A cell of zero
density has volume 1, so <code>volume &#x3C;= level</code> includes empty cells at <code>level: 1</code>.
Use <code>output.inside</code> for membership. Level 1 includes every positive finite cell, even when float32
rounding makes the preceding mass equal to the total. For densities <code>[7, 3, 0]</code>, volumes are <code>[0.7, 1, 1]</code> and
<code>inside = [1, 1, 0]</code> at level 1; the volume threshold alone would select all three cells.
Cells of equal density are
ordered by cell index. Sums are float32 in a fixed order. When the density and cell count indicate
a risk of overflow, a common power-of-two scale keeps sums finite for normalization and membership.
Optional <code>output.totalMass</code> reports the raw float32 total and yields positive infinity on overflow.
The volume raster of <code>move</code>
(<code>getVolumeUD</code>) serves the same purpose; whether it counts a cell's own mass was not checked, so
values can differ from it by one cell's share.</p>
<p>{/* lens:GPUUtilizationVolumeIsopleths */}</p>
<p>{/* parameters: GPUUtilizationVolumeIsopleths generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuutilizationvolumeisopleths-parameters"><code>GPUUtilizationVolumeIsopleths</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUUtilizationVolumeIsopleths</code>.</p>
<ul>
<li>Packer: <code>getGPUUtilizationVolumeIsoplethsParameterValues(settings)</code>, writes <code>GPU_UTILIZATION_VOLUME_ISOPLETHS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUUtilizationVolumeIsoplethsParameterValues</code>:</p>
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
<td><code>level</code></td>
<td><code>number</code></td>
<td>Isopleth level in <code>(0, 1]</code>, for example 0.95 for the 95% home range.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputrajectoryrecursions"><code>GPUTrajectoryRecursions</code></h2>
<p>For a circle of radius <code>r</code> around each fix (several radii in one pass), after Bracis et al.
(<code>recurse::getRecursions</code>, Ecography 2018). The path between fixes is a straight segment at
constant speed. The GPU uses the float32 quadratic for ordinary crossings. For ill-scaled
crossings or ambiguous discriminants, it computes and clips the chord of the closed disc and
keeps time scaled until converting the clipped interval to residence or first passage time.
Ambiguous stationary cases compare squared distances using the widened arithmetic. A tangent
reached from outside counts as a visit with zero residence time.</p>
<p>Recovery uses bounded dyadic arithmetic with 32 base-65,536 digits. Intermediates spanning more
than 512 bits retain their leading bits, so endpoint membership can lose a small residual even
for finite coordinates and times. A recovered subnormal time can flush to zero when converted
to float32.</p>
<p><code>CPUTrajectoryRecursionsOperation</code> and <code>computeTrajectoryRecursionsOnCPU</code> compute intersections
and accumulate residence in float64, then publish times in float32. When the intersection solver
accepts a chord with a positive half-width and its clipped endpoint fractions coincide, residence
uses the chord width clipped against both segment ends relative to the chord centre. The result
is multiplied by the segment duration. Revisit and first-passage calculations still use the
float64 interval and endpoint membership.</p>
<p>At extreme scales, float64 rounding can erase a perpendicular separation and give an interior
miss positive residence, round a true near-tangent crossing to zero width, or cancel the small
remaining width near a segment end. These precision limits can occur with <code>candidateOverflow</code>
equal to zero.</p>
<p>The GPU reference tier supports up to 32 radii and a <code>maximumTrackSegments</code> setting of up to
65,536. The optional <code>output.status.candidateOverflow</code> must be exactly one uint32 row. Like every
output, it must be disjoint from the retained inputs. The named operation form declares it as a
one-row uint32 output.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Definition</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>revisits</code></td>
<td>Entries into the closed disc, not counting the visit that contains the fix</td>
</tr>
<tr>
<td><code>residenceTimes</code></td>
<td>Total time inside the disc over the whole track</td>
</tr>
<tr>
<td><code>firstPassageTimes</code></td>
<td>Time from the fix until the track first leaves the disc; if the track ends inside, the time to the end</td>
</tr>
<tr>
<td><code>firstPassageCensored</code></td>
<td>1 where the previous value is the time to the end</td>
</tr>
</tbody>
</table>
<p><code>firstPassageTimes</code> is the forward leg only: from the fix at the centre to the first exit. The
first passage time of Fauchald and Tveraa (2003) and of <code>adehabitatLT::fpt</code> is the time to cross the
whole circle, backward leg plus forward leg; on a straight track at constant speed <code>v</code> that is
<code>2 r / v</code> against <code>r / v</code> here. Add the value of the reversed track to get the two-sided time.</p>
<p>Only the fix's own track is examined, and each fix examines at most <code>maximumTrackSegments</code> segments
(GPU default 4,096; CPU omission examines the whole track); a longer track is examined in a
window around the fix and sets
<code>status.candidateOverflow</code>. Not provided: polygon locations, a minimum time outside to end a visit,
and interval residence time.</p>
<p><code>CPUTrajectoryRecursionsOperation</code> honours an explicit <code>maximumTrackSegments</code> with the same
centred windows and <code>candidateOverflow</code> meaning. <code>computeTrajectoryRecursionsOnCPU</code> accepts this
cap, a positive safe integer, in its optional second argument. When omitted, both CPU forms
examine whole tracks. An explicit window censors first passage at its last segment endpoint if
no exit was found.</p>
<p>Both graph operations capture their window budget, dimensions and timestamp format at
construction. Each declared caller field is read once, including inherited and non-enumerable
output/status getters. Spatial metadata and the temporal descriptor, including its axis, are
copied before validation and lowering. Changing the original props or context objects later
does not change an existing operation; construct a new operation to change these settings.
Input buffer contents remain per-frame. Recursion result rows are fix-major/radius-minor, with
exactly <code>rowCount * radiusCount</code> entries; every requested row is written, so there is no compact
tail. The radius predicate is <code>radius > 0</code>: nonpositive or NaN radii produce zero times/counts and
censored 1. A radius of positive infinity passes that predicate and includes the whole examined track/window;
it is not rejected as an invalid radius. Rows outside tracks also produce zero times/counts and
censored 1.
For bridge density, every grid cell is written; allocation capacity beyond these logical views
is outside the output contract.</p>
<p>{/* lens:GPUTrajectoryRecursions */}</p>
<p>The synthetic crossing uses a 2 m disc and a window of at most two segments per fix. Each fix
examines its own track in a local planar metre frame. The moving track's first fix (row 2) has
one revisit and 4 s of residence across two visits. Its forward passage takes 2 s. At the final
fix on that track, passage is censored with zero time remaining. The contributor supports up to
32 radii and uses a bounded reference-tier scan. The lens refuses to publish a result when the
segment window truncates the search.</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.trajectory-recursions">View trajectory recursions (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.trajectory-recursions">View trajectory recursions (datum)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.trajectory-recursions">View trajectory recursions (formula)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.trajectory-recursions">View trajectory recursions (kernel)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.trajectory-recursions">View trajectory recursions (graph)</a></p>
<h2 id="operation-forms">Operation forms</h2>
<p><code>GPUBrownianBridgeUtilizationOperation</code> and <code>CPUBrownianBridgeUtilizationOperation</code> accept the
same logical input names for planar positions, timestamps, track offsets, per-fix motion variances
and location errors, and the extent parameter vector. Set <code>timestampFormat</code> to <code>float32</code> (relative
time, the default) or <code>uint32x2</code> (signed Int64 words) with the matching <code>temporalContext</code>.
<code>rowCount</code>, <code>gridSize</code> and <code>subStepCount</code> are construction settings. The sole output is <code>density</code>:
there is no packed status output. For example, <code>output: {density: 'bridgeDensity'}</code> names the graph
value consumed by a later isopleth stage. The GPU reference route accepts at most 16,384 total
fixes across all tracks; this is an input-row limit, not a per-track or per-grid-cell allowance.</p>
<p><code>GPUTrajectoryRecursionsOperation</code> and <code>CPUTrajectoryRecursionsOperation</code> take logical names for
planar positions, timestamps in either encoding, track offsets and radii. Supply <code>rowCount</code> and
<code>radiusCount</code>; each selected result has <code>rowCount * radiusCount</code> entries. Outputs are optional
<code>revisits</code>, <code>residenceTimes</code>, <code>firstPassageTimes</code>, <code>firstPassageCensored</code>, and the scalar
<code>output.status.candidateOverflow</code>. The GPU's <code>maximumTrackSegments</code> bounds the window examined
for each fix, and that flag marks an incomplete search. An explicit cap bounds both backends.
With the cap omitted, the CPU examines the whole track and the GPU defaults to 4,096 segments
per fix. A truncated window sets <code>candidateOverflow</code> and censors an unobserved first passage
at the window's last segment endpoint.</p>
<p>The graph compiler lowers the GPU operation stages directly. These forms preserve
the contributor's first-passage and censoring definitions above.</p>`};export{e as default};