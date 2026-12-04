var e={slug:`api/gpu-raster/nearshore-waves`,title:`Phase-resolving nearshore waves`,html:`<h1 id="phase-resolving-nearshore-waves">Phase-resolving nearshore waves</h1>
<h2 id="gpunearshorewaves"><code>GPUNearshoreWaves</code></h2>
<p>Import the solver from <code>@luma-contributors/analysis/raster-analysis</code>. It advances one physical
step per graph encoding. The graph borrows the bed, forcing, parameter and output buffers. The
contributor owns its persistent state. Compile one graph per contributor, then destroy the
compiled graph before destroying the contributor.</p>
<h3 id="model-and-resolution">Model and resolution</h3>
<p>The solver advances water depth <code>H = max(0, eta - relativeBed)</code> and depth-integrated
discharge in both grid directions. A finite-volume update uses MUSCL reconstruction, a
local Lax–Friedrichs (symmetric HLL) flux, and hydrostatic reconstruction with bed-pressure
corrections. Factoring the pressure differences at each face preserves exactly
zero momentum forcing in still water. In smooth water a four-cell reconstruction
reduces dissipation at wave crests.
At wet/dry faces a donor draining limiter caps outgoing volume. Lakes at rest keep their
surface and zero discharge. Water below the 0.0001 m wet threshold remains in the conserved
state, and velocity is regularized in thin films.</p>
<p>The momentum equations use the extended Madsen–Sørensen terms with <code>B = 1/15</code>, following
Tavakkol and Lynett. Centered differences supply the mixed derivatives and still-depth
gradients. Mixed surface and acceleration stencils require connected cardinal
paths across a corner. The acceleration solve uses the dispersive support at the
start of the step. SSP-RK3 advances depth and discharge. Each stage solves two
implicit inertia factors by coupling row and column solves with block-Jacobi sweeps.
The compiled depth-to-cell-size ratio sets the coupling budget for waves resolved by
24 cells per wavelength through <code>kh = 3</code>. The CPU uses Thomas elimination. WebGPU
uses parallel cyclic reduction and skips passes once the normalized coupling left in
a line is below float32 precision. The depth bound also caps still-water depth in the
dispersive terms. <a href="https://doi.org/10.1016/j.cpc.2017.03.002">Tavakkol and Lynett (2017)</a>.</p>
<p>With <code>z = kh</code>, the flat-bed squared phase speed divided by <code>g h</code> is
<code>(1 + z²/15) / (1 + 2 z²/5 + epsilon z⁴)</code>. The positive fourth-order inertia
correction leaves the leading Madsen–Sørensen coefficients intact. It sets
<code>epsilon = 0.00207878417</code> to target a phase speed 0.58% above Airy at <code>kh = 3</code>.
This meets the tested tolerances for both standard Madsen–Sørensen speed and
long-baseline Airy phase drift. At 24 cells per wavelength, axis and diagonal CPU tests are within 2%
of standard Madsen–Sørensen speed at <code>kh = 0.5, 1.5, 3</code>.
The weakly nonlinear momentum equations still underpredict the Stokes second
harmonic near <code>kh = 1</code>.</p>
<p>Breaking uses positive surface rise rate divided by <code>sqrt(g H)</code>. The default
onset threshold is 0.35 for cells up to 2 m and 0.28 for cells 4 m and coarser,
with linear interpolation in between. Set <code>breakingThreshold</code> to override it.
The 4 m value restores connected fronts on the experimental oblique-bar case.
An active front ages and lowers the threshold toward one quarter of its onset
value over <code>5 sqrt(H/g)</code>. Upstream donors are weighted by discharge direction.
Flows below a local Froude number of 0.01 do not transfer age. The closure
applies a bounded eddy viscosity to discharge through shared face fluxes.
The output intensity is evaluated at the accepted end of the step.
<a href="https://doi.org/10.1061/%28ASCE%290733-950X%282000%29126%3A1%2839%29">Kennedy et al. (2000)</a>.</p>
<h3 id="inputs-and-stepping">Inputs and stepping</h3>
<table>
<thead>
<tr>
<th>Port or option</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Axis-aligned square metre cells, columns east, 2–1024 cells per side. Rows may advance north or south. Use a ground cell size for a conformal projected grid.</td>
</tr>
<tr>
<td><code>elevation</code></td>
<td>Buffer-backed <code>GPURasterBand</code>, packed float32 metres positive up, identity calibration. Zero validity or nonfinite terrain marks a solid no-data cell. Change the bed or validity only on reset.</td>
</tr>
<tr>
<td><code>maximumDepth</code></td>
<td>Required upper bound on instantaneous depth in metres, including tide and crest headroom. At most 32 cell widths. Sets a step-size bound. Depth relative to cell size and the grid dimensions bound the number of line-reduction passes.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Packed float32 values from <code>getGPUNearshoreWavesParameterValues(settings, grid)</code>. Grid sizes and orientation must match the compiled grid.</td>
</tr>
<tr>
<td><code>components</code></td>
<td>Required with a wave maker. Packed float32x4 rows or four consecutive words per row in a packed float32 scalar view. The compiled row capacity defaults to 64 and is at most 1024. Rewrite the active prefix between submissions.</td>
</tr>
<tr>
<td><code>waveMakerSide</code></td>
<td>Optional <code>west</code>, <code>east</code>, <code>first-row</code> or <code>last-row</code>. Selects one boundary relaxation strip with incident forcing.</td>
</tr>
<tr>
<td><code>solidSides</code></td>
<td>Closed, reflective sides. Omit to allow sponges on all sides.</td>
</tr>
<tr>
<td><code>spongeWidth</code></td>
<td>Compiled width, in cells, at most half the shortest open-normal grid extent. Defaults to zero, which gives a reflecting boundary. A wave maker requires a positive width on an open side.</td>
</tr>
<tr>
<td><code>initialState</code></td>
<td>Optional packed float32x4 reset state, one row per cell. Words are eta, east-face velocity, increasing-row-face velocity and an unused word. The solver averages adjacent supplied face velocities into cell-centred discharge. With no input, reset starts at rest.</td>
</tr>
</tbody>
</table>
<p>A reset-only encoding uses <code>reset: true</code> and omits <code>timeStep</code>. It resets wave state, the solver
clock, the gauge cursor and the sticky <code>unstable</code> flag. To start an independent statistics window,
use <code>resetStatistics: true</code> on one encoding. Then submit the same compiled graph N times with
<code>timeStep > 0</code> and <code>accumulateStatistics: true</code>. Encode those steps together when their parameters
and component buffer contents are identical. Submit them before rewriting buffers for the next
batch. Set <code>accumulateStatistics: false</code> to freeze the window while the solver and gauges continue.</p>
<p>Use <code>getNearshoreWavesTimeStep(cellSize, maximumDepth, maximumSpeed)</code> to choose a step with
a Courant factor of 0.4. Leave margin for the largest expected face speed. The GPU checks the compiled depth limit and the local Courant factor over reconstructed states on all four faces before commit. A step that fails before
commit preserves the last accepted simulation state and stops subsequent steps until reset. A valid reset request reinitializes the state and clock, even if the resulting water depth exceeds the compiled limit and immediately sets the instability flag.
The wave maker uses elapsed seconds since reset. The tide shifts the reference surface
uniformly on a positive-duration step, preserving the previous wet cells’ relative eta where
the new bed allows it. Rising water also wets dry cells whose beds cross below still-water level.
A tide change can add or remove water. Mass conservation applies to
closed domains at a fixed water level.</p>
<p>The relaxation weight rises quadratically toward the outer boundary. The maker
relaxes depth and discharge toward the incident sum. Its target discharge is zero
where the target surface leaves the cell dry. Other open sides relax toward still
water. The outer face has zero normal flux. Intersecting strips add their weights.</p>
<h4 id="sponge-width">Sponge width</h4>
<p>Allow at least <strong>1.5 wavelengths of the longest energetic component</strong> at the
local still-water depth on each open side. For a single compiled width, round
<code>1.5 * wavelength / cellSize</code> up to a whole number of cells and size the nest
to accommodate the strips. The table shows the reflected-to-incident <strong>amplitude</strong>
ratio at normal incidence for 20 m depth and 4 m cells. Two weak packets independently
approached the west maker and east open strip. The maker's incident amplitude was
zero to isolate reflection of an incoming perturbation. Both sides use the same
linear damping profile. A companion run at 8 s and 1.5 wavelengths used an active
maker and subtracted a maker-only baseline. It reproduced the same reflection to
the precision shown. Widths in the experiment were rounded to the nearest cell.</p>
<table>
<thead>
<tr>
<th>Period</th>
<th>Strip width</th>
<th align="right">Cells</th>
<th align="right">Open sponge</th>
<th align="right">Maker strip</th>
</tr>
</thead>
<tbody>
<tr>
<td>8 s</td>
<td>0.5 λ</td>
<td align="right">11</td>
<td align="right">8.271%</td>
<td align="right">8.271%</td>
</tr>
<tr>
<td>8 s</td>
<td>1 λ</td>
<td align="right">22</td>
<td align="right">0.909%</td>
<td align="right">0.909%</td>
</tr>
<tr>
<td>8 s</td>
<td>1.5 λ</td>
<td align="right">33</td>
<td align="right">0.149%</td>
<td align="right">0.149%</td>
</tr>
<tr>
<td>8 s</td>
<td>2 λ</td>
<td align="right">44</td>
<td align="right">0.073%</td>
<td align="right">0.073%</td>
</tr>
<tr>
<td>12 s</td>
<td>0.5 λ</td>
<td align="right">19</td>
<td align="right">3.125%</td>
<td align="right">3.125%</td>
</tr>
<tr>
<td>12 s</td>
<td>1 λ</td>
<td align="right">38</td>
<td align="right">0.249%</td>
<td align="right">0.249%</td>
</tr>
<tr>
<td>12 s</td>
<td>1.5 λ</td>
<td align="right">57</td>
<td align="right">0.051%</td>
<td align="right">0.051%</td>
</tr>
<tr>
<td>12 s</td>
<td>2 λ</td>
<td align="right">76</td>
<td align="right">0.022%</td>
<td align="right">0.022%</td>
</tr>
<tr>
<td>16 s</td>
<td>0.5 λ</td>
<td align="right">27</td>
<td align="right">1.582%</td>
<td align="right">1.582%</td>
</tr>
<tr>
<td>16 s</td>
<td>1 λ</td>
<td align="right">53</td>
<td align="right">0.110%</td>
<td align="right">0.110%</td>
</tr>
<tr>
<td>16 s</td>
<td>1.5 λ</td>
<td align="right">80</td>
<td align="right">0.028%</td>
<td align="right">0.028%</td>
</tr>
<tr>
<td>16 s</td>
<td>2 λ</td>
<td align="right">106</td>
<td align="right">0.017%</td>
<td align="right">0.017%</td>
</tr>
</tbody>
</table>
<p>Use maker components with <code>k * waveMakerDepth ≤ 3</code> and at least 24 cells per
wavelength when phase matters. Compute the maker wavenumber from Airy dispersion
at the specified <code>waveMakerDepth</code>. Beyond this range the maker can still evaluate
the requested Airy target, while interior phase accuracy is unqualified.
Reflection at oblique incidence, in overlapping strips, and for a steep nonlinear
sea remains unqualified.</p>
<p>The four component words are <code>[amplitude metres, period seconds, directionFromDegrees, phase radians]</code>.
A component contributes <code>a cos(omega t - k · (position - origin) + phase)</code>, where the origin
is the affine's first corner and the position is the cell centre in grid metres. <code>omega = 2π / period</code>. <code>|k|</code> comes from Airy dispersion at <code>waveMakerDepth</code>.
Directions are measured clockwise from grid north and describe where the waves come from.
Travel is 180° opposite. North is decreasing rows for a negative affine row step.</p>
<p>The packed settings contain eleven float32 words in this order.</p>
<table>
<thead>
<tr>
<th>Word</th>
<th>Field</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td><code>waterLevel</code>, bed datum metres</td>
</tr>
<tr>
<td>1</td>
<td><code>timeStep</code>, seconds, zero for a control-only encoding</td>
</tr>
<tr>
<td>2</td>
<td><code>waveMakerDepth</code>, metres, at least 0.05</td>
</tr>
<tr>
<td>3</td>
<td><code>componentCount</code>, integer active prefix</td>
</tr>
<tr>
<td>4</td>
<td><code>rampDuration</code>, seconds</td>
</tr>
<tr>
<td>5</td>
<td><code>breakingThreshold</code>, dimensionless front onset threshold from 0.0001 to 1</td>
</tr>
<tr>
<td>6–8</td>
<td><code>reset</code>, <code>resetStatistics</code>, <code>accumulateStatistics</code>, one for true</td>
</tr>
<tr>
<td>9</td>
<td>Cell size in metres derived from the affine</td>
</tr>
<tr>
<td>10</td>
<td>Grid north sign in row coordinates derived from the affine</td>
</tr>
</tbody>
</table>
<h3 id="outputs">Outputs</h3>
<p>Raster cells use <code>index = row * width + column</code>. All outputs are caller-owned packed storage
views. Allocate distinct storage for writable and readable ports.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>surfaceElevation</code></td>
<td>float32 eta in metres relative to still water. Dry cells hold relative bed elevation. No-data cells hold NaN.</td>
</tr>
<tr>
<td><code>wet</code></td>
<td>uint32, one when water depth exceeds 0.0001 m.</td>
</tr>
<tr>
<td><code>velocity</code></td>
<td>float32x2 depth-averaged m/s in increasing column and row directions. Dry cells carry zero velocity.</td>
</tr>
<tr>
<td><code>breaking</code></td>
<td>Optional float32 intensity in [0, 1].</td>
</tr>
<tr>
<td><code>status.unstable</code></td>
<td>One uint32. One marks a bad parameter, local CFL or depth violation, nonfinite calculation, or a missing initial reset. Sticky until a valid reset.</td>
</tr>
<tr>
<td><code>statistics.significantHeight</code></td>
<td>float32 <code>4 * sqrt(populationVariance(eta))</code>.</td>
</tr>
<tr>
<td><code>statistics.maximumCrest</code></td>
<td>float32 largest sampled eta in metres. Empty windows and no-data cells hold NaN.</td>
</tr>
<tr>
<td><code>statistics.breakingShare</code></td>
<td>float32 fraction of samples with positive breaking intensity.</td>
</tr>
<tr>
<td><code>statistics.meanCurrent</code></td>
<td>float32x2 time-weighted mean in the same axes as <code>velocity</code>.</td>
</tr>
</tbody>
</table>
<p>Each cell updates Welford moments relative to its first finite sample. Valid steps have
equal weight for variance and breaking share. The mean current uses step duration and
compensated sums. Wet and dry steps enter the window using their published values.
Missing samples leave that cell's statistics intact, including when a reset changes the
mask during a window. The window holds at most 16,777,216 accepted steps before it
freezes. Wave-only reset on first use publishes an empty window with zero height, share
and current and NaN crest.</p>
<p>The optional <code>gauges.cells</code> view holds 1–1024 uint32 row-major indices. Each committed step
writes one slot in <code>gauges.surfaceElevation</code> at <code>slot * gaugeCount + gauge</code> and one end-of-step
float32 timestamp in <code>gauges.time</code>. Out-of-range indices write NaN. <code>gauges.sampleCapacity</code> is
1–65,536 and the gauge-count × capacity product must fit the device's storage binding limit.
The one-row <code>gauges.cursor</code> uint32x2 holds <code>[nextWriteSlot, validSlotCount]</code>. After reset, the cursor marks the valid part of the caller-owned sample buffer.</p>
<h3 id="minimal-graph-declaration">Minimal graph declaration</h3>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUNearshoreWavesParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUNearshoreWaves,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterMetadata,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNearshoreWavesOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNearshoreWavesOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nearshore-settings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_NEARSHORE_WAVES_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNearshoreWavesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({reset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resetStatistics: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> solver</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNearshoreWaves</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, elevation, parameters: settings.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output, maximumDepth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">18</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(solver);</span></span></code></pre>
<p>See the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation walkthrough</a> for submission, readback
and cleanup. Retain the contributor so its resident buffers can be destroyed.</p>
<h3 id="parent-spectrum-and-cpu-twin">Parent spectrum and CPU twin</h3>
<p><code>buildNearshoreWaveComponents(train)</code> combines the parent solver’s normalized period and
direction bin weights. It assumes <code>m0 = (significantHeight/4)²</code> and packs
<code>a = sqrt(2 * m0 * periodWeight * directionWeight * energyRatio)</code> in period-major order.
The weights already incorporate each frequency and angular bin width. Sample any parent
<code>energyRatio</code> at the nest edge before calling it. Use one seed per independently phased train
and keep the seed stable across updates. The packed list follows the same phase convention
as the wave maker.</p>
<h4 id="what-differs-from-the-gpu-contributor">What differs from the GPU contributor</h4>
<ul>
<li><code>computeNearshoreWavesOnCPU</code> initializes on entry, accepts typed arrays and runs an ordered
list of frames. Each frame can repeat a settings block for multiple steps.</li>
<li>It follows the GPU stencil and records float32 state, with JavaScript arithmetic for
intermediate values. Expect small float differences and wet-mask sensitivity near the
wet threshold.</li>
<li>The CPU function returns a boolean instability flag and its final elapsed time. Optional
statistics and gauges use the same row-major and sample-major layouts as the GPU views.</li>
<li>The GPU contributor uses <code>GPUCommandGraph</code> directly to retain state across encodings.</li>
</ul>
<p>The Node qualification includes the 1:35 Ting–Kirby spilling case on a 2 m prototype
grid (25:1 Froude scale). The measured case uses a breaking threshold of 0.28 and compares
onset, crest-to-trough height and the sign of setup. <a href="https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/0/7241/files/2018/03/CACR-94-20-zltfg2.pdf#page=16">Ting and Kirby (1994), §3.1 and Table 1</a>.</p>
<p>The solver is experimental for surf prediction. The bar regression checks that
breaking forms connected moving fronts. Quantitative peel trajectories and
breaking location remain unqualified on measured oblique bathymetry. Stokes
crest shape near <code>kh = 1</code> remains outside the tested operating envelope.</p>
<p>The Berkhoff laboratory fixture reproduces the elliptic shoal on the rotated slope. The
CPU benchmark compares peaks with approximate open-circle values in sections 3 and 5.
On 0.10 m cells the CPU peak on section 3 is within 20% of the plotted value.
Section 5 increases from 0.79 times the incident height on 0.20 m cells to 1.51
on 0.10 m cells, compared with about 1.9 in the experiment. Finer-grid
convergence remains open.
The WebGPU spec compares eight transects with the CPU twin. A full laboratory comparison
requires surveyed gauge positions and heights or digitized experimental points.
<a href="https://doi.org/10.1016/0378-3839%2882%2990022-9">Berkhoff, Booij and Radder (1982)</a>.
<a href="https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/0/7241/files/2018/03/CACR-94-02-ucbfb7.pdf#page=42">Wei and Kirby, CACR-94-02, Fig. 23</a>.</p>
<p>{/* parameters: GPUNearshoreWaves generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpunearshorewaves-parameters"><code>GPUNearshoreWaves</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUNearshoreWaves</code>.</p>
<ul>
<li>Packer: <code>getGPUNearshoreWavesParameterValues(settings, grid)</code>, writes <code>GPU_NEARSHORE_WAVES_PARAMETER_LENGTH</code> (11) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNearshoreWavesParameterValues</code>:</p>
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
<td><code>waterLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Still water level in metres in the bed datum. Defaults to zero.</td>
</tr>
<tr>
<td><code>timeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Seconds per step. Omit for a reset-only or statistics-reset encoding.</td>
</tr>
<tr>
<td><code>waveMakerDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Still-water depth in metres used to compute incident wavenumbers. Defaults to 1.</td>
</tr>
<tr>
<td><code>componentCount</code> (optional)</td>
<td><code>number</code></td>
<td>Active rows in the packed component buffer. Defaults to zero.</td>
</tr>
<tr>
<td><code>rampDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Seconds for the incident amplitude to ramp up after reset. Defaults to zero.</td>
</tr>
<tr>
<td><code>breakingThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Positive surface rise rate divided by local shallow-water wave speed at onset. Defaults to 0.35 at 2 m cells and finer, and 0.28 at 4 m and coarser, with linear interpolation.</td>
</tr>
<tr>
<td><code>reset</code> (optional)</td>
<td><code>boolean</code></td>
<td>Reset water state, sticky instability status, solver clock and gauge cursor.</td>
</tr>
<tr>
<td><code>resetStatistics</code> (optional)</td>
<td><code>boolean</code></td>
<td>Reset statistics before any step in this encoding.</td>
</tr>
<tr>
<td><code>accumulateStatistics</code> (optional)</td>
<td><code>boolean</code></td>
<td>Include the step in the statistics window. Defaults to false.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};