var e={slug:`api/gpu-raster/flow-map-and-particle-diagnostics`,title:`Flow-map and particle diagnostics`,html:`<h1 id="flow-map-and-particle-diagnostics">Flow-map and particle diagnostics</h1>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p>Particles integrated through a time-varying vector field, with FTLE, raster ridge extraction,
connectivity and residence time. Planar inputs use the field's own distance units. Geographic
inputs are projected internally through published luma.gl projection programs. Tests include
NumPy-generated ridge and geographic-flow fixtures; OceanParcels was not run.</p>
<h2 id="choose-a-flow-diagnostic">Choose a flow diagnostic</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuparticleadvection">Advect persistent particles</a> for frame-by-frame trajectories and trails.</li>
<li><a href="#gpuflowpathlines">Trace pathlines, streaklines or ribbons</a> through a stack of velocity rasters.</li>
<li><a href="#gpuflowribbonframes">Build 3D ribbon frames</a> along supplied or previously integrated trajectories.</li>
<li><a href="#gpudifferentiablefieldsampling">Sample velocity and its position derivatives</a> at planar query points.</li>
<li><a href="#gpuflowparameterinverse">Fit a bounded advection lag</a> from observed velocities.</li>
<li><a href="#gpulagrangianflowmap">Integrate a two-slice flow map</a> for fixed-duration endpoints and residence times.</li>
<li><a href="#gpulagrangianvortexboundaries">Measure vorticity deviation along trajectories</a> and find candidate vortex centres.</li>
<li><a href="#gpuresidencetime">Measure first exit and cumulative exposure</a> for releases inside a raster mask.</li>
<li><a href="#gpuparticlefootprint">Map a backward particle footprint</a> from one or more receptor cells.</li>
<li><a href="#gpufinitetimelyapunovexponent">Compute FTLE</a> from a regular seed lattice; extract <a href="#gpuscalarfieldridges">scalar ridges</a>.</li>
<li><a href="#gpuvariationalhyperboliclcs">Trace candidate hyperbolic material lines</a> from a planar flow map.</li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/finite-size-lyapunov#gpufinitesizelyapunovexponent">Compute FSLE</a> at a prescribed separation scale for planar seeds.</li>
<li><a href="#gpuvectorfieldtopology">Find instantaneous rotation and critical points</a> in two velocity bands.</li>
<li><a href="#gputensorfieldeigen">Find principal directions and anisotropy</a> in tensors or two gradient bands.</li>
<li><a href="#connectivity-matrix">Count region connectivity</a> using start/end region classes.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#flow-diagnostics-recordings">Inspect flow recordings</a> and their operation contracts.</li>
</ul>
<h2 id="gpuflowpathlines"><code>GPUFlowPathlines</code></h2>
<p>Supply velocity snapshots on one planar area-pixel grid. Pack each <code>float32</code> buffer band in
snapshot order, then in raster row order within a snapshot. Values are planar world units per
temporal tick after optional scale and offset. Each band may have its own validity and no-data
value. The affine controls sampling, including signed, rotated and sheared axes. The grid and
seed CRS identifiers must agree when both are declared. For a relative-origin spatial frame,
upload seed positions as world coordinates minus <code>frame.origin</code> and add the origin back in
float64 when displaying the results. Supply the affine in the native CRS.</p>
<p>Declare a <code>float32-relative</code> temporal context with an irregular axis and give the actual
snapshot timestamps, including for equally spaced data. Write the result of
<code>getGPUFlowPathlinesParameterValues</code> into a caller-owned <code>float32</code> parameter view with
<code>4 + snapshotCount</code> rows, then use <code>graph.add(contributor)</code>. The grid, mode, counts and port
layouts are fixed at construction. You can update velocity, seed and timing buffer contents
before each submission.</p>
<p>Each trace uses forward midpoint Runge–Kutta with bilinear spatial sampling and linear temporal
interpolation. The full spatial stencil must be valid at each sampled time. An exact snapshot
time uses only that snapshot. Steps are shortened at snapshot boundaries and at <code>endTime</code>.
Integration uses the raster origin and a snapshot-interval clock internally. Published float32
positions or sample times can coincide after rounding. A coarse step can skip an exit or a
no-data gap between sampled positions.</p>
<ul>
<li><strong>Pathline</strong> stores one seed followed by each accepted step, using <code>maximumIterations + 1</code>
slots per seed. Each shortened advance consumes one iteration.</li>
<li><strong>Streakline</strong> stores <code>releaseCount</code> slots per seed, ordered by release time from <code>startTime</code>
through <code>releaseEndTime</code>, inclusive. Every valid result is at the common observation
<code>endTime</code>. Invalid slots break the polyline. Supply <code>lastAcceptedState</code> as a <code>float32x4</code>
view holding <code>(x, y, lastAcceptedTime, releaseTime)</code> per release, including releases that
stopped early. These four words are NaN if timing or seed validation failed before release.
The entire schedule is rejected if the release span is nonpositive or nonfinite in float32,
or if adjacent releases coalesce after packing.</li>
<li><strong>Ribbon</strong> takes a matching <code>ribbonSeeds</code> row per seed. It stores both edge positions in
each <code>float32x4</code> row, using <code>maximumIterations + 1</code> slots per pair, and advances both edges
together. <code>ribbonGeometry</code> contains the width and the signed change in across-ribbon bearing
in radians since the previous vertex. Positive twist turns counterclockwise in the XY plane.
The initial twist is zero at positive width. Twist is undefined across a collapsed section.</li>
</ul>
<p><code>times</code> contains <code>(sampleTime, releaseTime)</code> for each vertex. Invalid slots have zero
<code>validity</code> and NaN positions and times. <code>traceDiagnostics</code> contains
<code>(termination code, iterationCount, iterationLimitReached, converged)</code> as four uint32 words.
Paths and ribbons supply one diagnostic row per seed and retain the accepted prefix after an
exit, missing data or an exhausted budget. Streaklines supply one diagnostic row per release.
<code>GPUFlowPathlinesTermination</code> names the termination codes. <code>status.approximation</code> is one when
a valid timing plan uses fixed-step integration and zero when the plan is rejected.</p>
<p>The contributor supports 2–64 snapshots, 0–2,048 accepted advances per trace and 2–2,048
releases per streakline. Storage limits cap the velocity stack at 16,777,216 cells and the
history at 8,388,608 vertex slots. Each raster axis is limited to 65,535 cells and the affine
must have a nonsingular float32 inverse. Device binding limits also apply.</p>
<p>For CPU-resident normalized seeds on a shared forward clock, luma.gl's
<code>@luma.gl/graph/experimental-simulation</code> entry offers <code>ScientificFlowTracer</code> and
<code>FlowTrajectoryHistory</code>. The tracer owns field upload, execution and counter readback.
<code>GPUFlowPathlines</code> takes graph views for velocity snapshots and retains independent releases.</p>
<p>{/* lens:GPUFlowPathlines */}</p>
<p>{/* parameters: GPUFlowPathlines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuflowpathlines-parameters"><code>GPUFlowPathlines</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUFlowPathlines</code>.</p>
<ul>
<li>Packer: <code>getGPUFlowPathlinesParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFlowPathlinesParameterValues</code>:</p>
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
<td><code>snapshotTimes</code></td>
<td><code>readonly number[]</code></td>
<td>Timestamp of each velocity snapshot, in velocity stack order. Strictly increasing.</td>
</tr>
<tr>
<td><code>startTime</code></td>
<td><code>number</code></td>
<td>Initial path/ribbon release time, or first streakline release time.</td>
</tr>
<tr>
<td><code>endTime</code></td>
<td><code>number</code></td>
<td>Common end of the observation. Must be within the snapshot times.</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Positive maximum RK2 step. Steps are shortened at snapshot times and at endTime.</td>
</tr>
<tr>
<td><code>releaseEndTime</code> (optional)</td>
<td><code>number</code></td>
<td>Last streakline release time, inclusive. Defaults to endTime. Streaklines require a positive finite float32 release span.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuflowribbonframes"><code>GPUFlowRibbonFrames</code></h2>
<p>Add <code>new GPUFlowRibbonFrames({positions, mask, samplesPerTrajectory, parameters, output})</code>
to the graph to build rotation-minimizing frames and paired 3D edges along fixed-slot trajectories.
Use packed <code>float32x3</code> positions, <code>float32x2</code> with Z set to zero by the operator, or <code>float32x4</code>
with W ignored. Supply up to <strong>3,728,270</strong> total slots. Three XYZ vectors per frame bring the
largest storage binding to the core 128 MiB limit. <code>positions.length</code> must be a positive multiple
of <code>samplesPerTrajectory</code>. The optional packed <code>uint32</code> mask has the same order and number of
rows as <code>positions</code>. Nonzero rows select samples.</p>
<p>With the default <code>'trajectory-major'</code> layout, trajectory <code>i</code>, sample <code>j</code> has source row
<code>i * samplesPerTrajectory + j</code>. With <code>'sample-major'</code>, it has source row
<code>j * trajectoryCount + i</code>. Supply chronological snapshots with no ring wrap inside the view.
For Cartesian data, use one linear unit on all three axes and declare <code>coordinateSpace: 'planar'</code>
and <code>metric: 'native'</code> if supplying a <code>spatialContext</code>. Geographic CRSs such as EPSG:4979 and
split float64 coordinates are rejected.</p>
<p>Place the framer after <code>GPUFlowPathlines</code> in the same graph. Use its pathline <code>output.positions</code>
and <code>output.validity</code> as <code>positions</code> and <code>mask</code>, and set <code>samplesPerTrajectory</code> to its
<code>slotsPerSeed</code>. Consult <code>traceDiagnostics</code> to decide whether an accepted prefix is sufficient
after an exit or iteration-limit termination. To frame streaklines, use the release order and
per-release validity. To frame planar paired ribbons, supply a centerline derived from their
XY/XY rows. If using snapshots retained by <code>FlowTrajectoryHistory</code>, pack the samples in
chronological order. XYZ/age records can be used as XYZW, and XY/age/generation records must be
repacked as XY or XYZ.</p>
<p>Pack four float32 words with <code>getGPUFlowRibbonFramesParameterValues</code> and write them to a
caller-owned <code>GPUParameterBuffer</code> for replay. <code>ribbonWidth</code> is the full edge separation in native
units. It ranges from 2⁻¹²⁵ to the largest finite float32 after packing. <code>initialNormal</code> must be zero
or have at least one packed component with magnitude at least 2⁻¹²⁶. The hint is projected into
the first tangent plane of each run. A zero or nearly parallel hint selects the least-aligned
Cartesian axis. The axis comparison uses chord components before normalization, recoverable
float32 subtraction residuals, and X, Y, Z order for remaining ties.</p>
<p>The tangent uses the outgoing chord to the next distinct position and the incoming chord at
the end of a run. Consecutive equal positions share a frame. Mask gaps and nonfinite positions
split runs, and a stationary run has no frame. The shortest rotation transports the width
direction, followed by reorthogonalization to a right-handed frame. For turns with negative
cosine and sine near the 2⁻²⁰ reversal cutoff, the kernel refines the turn using exact planar
determinants on power-of-two scaled corner coordinates where the determinant kernel supports
their range. Outside that range it uses the float32 tangent estimate. At a cusp the algorithm
holds the width direction through the reversal and then applies a small tangent correction.
Use finer input sampling to resolve coarse corners. Closed-loop seam correction,
self-intersection checks, and adaptive stream-surface seed insertion are outside the contract.</p>
<p>For <code>vertexCount = positions.length</code>, allocate these caller-owned graph views in
trajectory-major order, regardless of input layout.</p>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Format and size</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.frames</code></td>
<td><code>3 * vertexCount</code> rows of <code>float32x3</code></td>
<td>Unit tangent, normal and binormal for each sample.</td>
</tr>
<tr>
<td><code>output.ribbonEdges</code></td>
<td><code>2 * vertexCount</code> rows of <code>float32x3</code></td>
<td>Center minus and plus half the width along the normal.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>vertexCount</code> rows of <code>uint32</code></td>
<td>One for valid samples. Zero marks a gap and all its float words are NaN.</td>
</tr>
<tr>
<td><code>output.status.uncertainCount</code></td>
<td>One <code>uint32</code> row</td>
<td>Near-antipodal transitions handled by the cusp policy with valid parameters.</td>
</tr>
<tr>
<td><code>output.status.unresolvedCount</code></td>
<td>One <code>uint32</code> row</td>
<td>Selected slots without a valid frame and edge pair. Masked slots are excluded.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One <code>uint32</code> row</td>
<td>One if <code>uncertainCount</code> is nonzero.</td>
</tr>
</tbody>
</table>
<p>Invalid parameters, including a raw subnormal-only hint, make selected samples unresolved.
Nonfinite coordinates, directionless runs, overflowed edges, coincident rounded edges, and any
nonzero edge displacement component below 2⁻¹²⁶ also make selected samples unresolved. An
axis-aligned normal can still produce valid edges at the minimum width. Use logically disjoint
writable ranges. The two count views can share one imported buffer at disjoint aligned ranges
because their reductions run in separate dispatches. <code>approximation</code> uses storage distinct
from <code>uncertainCount</code> because its publication reads that count. The framer publishes every
output on each submission. Use the source integrator's diagnostics for termination and timing.</p>
<p>The discrete transport follows the shortest-arc approach described in Hanson and Ma's
curve-framing report, with the tangent and cusp conventions given above.
<a href="https://hdl.handle.net/2022/34260">Parallel Transport Approach to Curve Framing, TR425</a></p>
<p>{/* lens:GPUFlowRibbonFrames */}</p>
<p>{/* parameters: GPUFlowRibbonFrames generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuflowribbonframes-parameters"><code>GPUFlowRibbonFrames</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUFlowRibbonFrames</code>.</p>
<ul>
<li>Packer: <code>getGPUFlowRibbonFramesParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFlowRibbonFramesParameterValues</code>:</p>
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
<td><code>ribbonWidth</code></td>
<td><code>number</code></td>
<td>Full edge-to-edge width in the trajectory's native linear units.</td>
</tr>
<tr>
<td><code>initialNormal</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Direction projected into the first tangent plane. Use zero to select the default, or supply a hint with at least one component normal in float32.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpulagrangianflowmap"><code>GPULagrangianFlowMap</code></h2>
<p>Takes one second-order Runge-Kutta (midpoint) step <code>p' = p + h v(p + h/2 v(p, t), t + h/2)</code>,
<code>stepCount</code> times, for every seed. The field has two slices, <code>velocitiesStart</code> valid at
<code>sliceStartTime</code> and <code>velocitiesEnd</code> at <code>sliceEndTime</code>; the velocity at time <code>t</code> is their linear
blend with weight <code>(t - sliceStartTime) / (sliceEndTime - sliceStartTime)</code> clamped to <code>[0, 1]</code>, so
the field is held constant outside the interval. To integrate a longer record, swap the slices and
slice times between encodings. A negative <code>timeStep</code> integrates backward. Spatial sampling is the
bilinear sampler of <code>GPUParticleAdvection</code>.</p>
<p>There is no respawn, no randomness and no atomic; a run is bitwise reproducible.</p>
<p>Every RK2 landing, including the last step, must have velocity support at the end time.
A landing inside the rectangle on a missing velocity cell is lost immediately: both position
components become NaN and <code>output.validity</code> is 0. A supported landing retains its coordinates
and validity 1. This rule also applies with signed cell sizes and backward time steps.</p>
<p>Set <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}</code> for geographic
fields. Seeds, <code>fieldPlacement</code> and final <code>output.positions</code> are longitude/latitude <strong>degrees</strong>.
The two velocity components are <strong>Web Mercator projected metres per time unit</strong>. The contributor
projects each seed into EPSG:3857, integrates there, and inversely projects each RK2 sampling
position before sampling the degree grid. Ground east/north velocities must be transformed to
that projected frame by the caller. There is no implicit geodesic motion, longitude wrapping or
pole clamping: projection-rejected positions are lost. Continuous longitudes must stay inside
[-180, 180] and latitudes inside the Web Mercator square-world domain (about ±85.05113°).
Absolute projected float32 positions lose metre-scale detail at continental offsets; this mode
is unsuitable for sub-metre movement there.</p>
<p><code>spatialContext</code>, field dimensions, step count and optional outputs are compile-time. Input values
and the parameter view are per-frame. <code>output.validity</code> optionally writes one flag per seed,
including zero for projection rejection. Lost particles also retain the existing NaN positions.</p>
<p><code>fieldPlacement.cellSize</code> is signed. With a positive <code>cellHeight</code> the field
slices place row 0 at the smallest y; a north-up field (row 0 at the top) is uploaded as is with
<code>originY</code> at its top edge and a negative <code>cellHeight</code>. <code>v</code> is always the velocity toward larger y.
The parameter packer rejects a zero or non-finite float32 cell size. The constructor validates
view layouts and dimensions, but no raster affine is inferred: supply the placement explicitly. The seed grid that <code>GPUFiniteTimeLyapunovExponent</code> reads needs
no reordering: output row <code>r</code> belongs to seed row <code>r</code>, and the exponent is the same whether seed
rows advance toward larger or smaller y.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>seeds</code></td>
<td><code>float32x2</code> start positions</td>
</tr>
<tr>
<td><code>velocitiesStart</code>, <code>velocitiesEnd</code></td>
<td>Packed <code>(u, v)</code> rows, <code>fieldWidth * fieldHeight</code>, row 0 at <code>originY</code> (the smallest y with a positive <code>cellHeight</code>)</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Per-frame, <code>getGPULagrangianFlowMapParameterValues</code>: field extent, start time, signed time step, slice times</td>
</tr>
<tr>
<td><code>stepCount</code></td>
<td>Compile-time, 1 to 8192: the bounded per-thread loop</td>
</tr>
<tr>
<td><code>regions</code></td>
<td>Optional <code>uint32</code> region of each field cell, <code>GPU_LAGRANGIAN_NO_REGION</code> outside every region</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Planar by default, or longitude-latitude with metric <code>none</code></td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Optional explicit flag: 1 for a valid final position, otherwise 0</td>
</tr>
<tr>
<td><code>output.positions</code></td>
<td>Final positions. NaN for a particle that left the field or reached a NaN cell</td>
</tr>
<tr>
<td><code>output.regionClasses</code></td>
<td>Start regions then end regions, period-major (needs <code>regions</code>)</td>
</tr>
<tr>
<td><code>output.residenceTimes</code></td>
<td>Time in the start region before its first exit (needs <code>regions</code>)</td>
</tr>
</tbody>
</table>
<p>Residence time is <code>|timeStep|</code> times the number of steps that began inside the start region, so its
resolution is one step. A particle that never leaves reports <code>stepCount * |timeStep|</code> (censored); a
particle that leaves the field counts as having exited; a seed outside every region reports 0.</p>
<h3 id="preserve-local-displacement-and-slice-times">Preserve local displacement and slice times</h3>
<p>Use signed <code>fieldPlacement.cellSize</code> for the field. Here time is seconds and
planar distance is meters; positive x velocity means east even with a negative row cell size.
The packer subtracts the origins in binary64 before float32 conversion. Seeds must be uploaded
in that same local frame before narrowing, and outputs remain local.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPULagrangianFlowMapParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localOrigin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceStartTime</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1_700_000_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceEndTime</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sliceStartTime </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPULagrangianFlowMapParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  fieldPlacement: {origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  localOrigin, timeOrigin: sliceStartTime,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  startTime: sliceStartTime, timeStep: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sliceStartTime, sliceEndTime</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Convert world seeds in binary64, THEN create the float32 upload.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedWorld</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_050</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">50</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedLocal</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(seedWorld[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localOrigin[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], seedWorld[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localOrigin[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After GPU readback, reconstruct in binary64; retain local values for further GPU integration.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> reconstructWorldPosition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">position</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [position[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localOrigin[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], position[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> localOrigin[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]];</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>With a one-cell field, velocities <code>[0,0]</code> then <code>[2,0]</code>, and one 10-second midpoint step,
the local endpoint is <code>[60,50]</code>, validity 1, and reconstructed world position <code>[10000060,50]</code>.
For a constant 0.25 m/s field, four one-second steps retain a total 1 m displacement even at
world x=10,000,000. Keep <code>GPUParticleAdvection</code> persistent positions and trails local across
encodings too; its packer accepts <code>localOrigin</code> and <code>fieldPlacement</code> and rebases world
<code>spawnBounds</code>. <code>GPUStreamlines</code> likewise accepts those packer settings and publishes local points; its separate
<code>gridPlacement</code> defines the seed lattice and clipping rectangle in the same world frame.
For LIC, use signed cell sizes in <code>fieldPlacement</code> and pass the output grid to the packer. Its affine places the LIC pixels.</p>
<p><code>timeOrigin: sliceStartTime</code> rebases <code>startTime</code>, <code>sliceStartTime</code> and <code>sliceEndTime</code> together;
<code>timeStep</code> and residence durations are unchanged. Distinct slices that collapse to the same
float32 instant are rejected with guidance to set <code>timeOrigin</code>. Intentionally equal source
slice times retain the constant-field convention. Local origins are for planar integration;
do not combine them
with the internal longitude-latitude projection route.</p>
<p>{/* parameters: GPULagrangianFlowMap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulagrangianflowmap-parameters"><code>GPULagrangianFlowMap</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPULagrangianFlowMap</code>.</p>
<ul>
<li>Packer: <code>getGPULagrangianFlowMapParameterValues(settings)</code>, writes <code>GPU_LAGRANGIAN_FLOW_MAP_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULagrangianFlowMapParameterValues</code>:</p>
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
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Planar origin subtracted before float32 packing. Upload seeds as world minus this origin before narrowing; positions are local too. Add it in binary64 on readback. Do not use with longitude-latitude projection mode. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Field raster placement with an outer-corner <code>origin</code> and <code>cellSize</code>, the placement of <code>GPUParticleAdvection</code>: cell <code>(i, j)</code> is centred at <code>origin + (i + 0.5, j + 0.5) * cellSize</code>. Cell sizes are signed: a positive cellHeight puts row 0 at the smallest y; a negative one (north-up, origin at the top edge) puts row 0 at the largest y. A cell size that is zero or not finite in float32 throws.</td>
</tr>
<tr>
<td><code>timeOrigin</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute time origin subtracted from startTime, sliceStartTime and sliceEndTime in binary64. Durations (timeStep and residenceTimes) are unchanged. For epoch timestamps, use timeOrigin: sliceStartTime. Distinct slices that still alias in float32 throw. Defaults to 0.</td>
</tr>
<tr>
<td><code>startTime</code></td>
<td><code>number</code></td>
<td>Time at which the particles are released, in the time unit of the field velocities.</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Signed time step. A negative step integrates backward in time, which is what backward FTLE and backward connectivity need. The integration time is <code>stepCount * |timeStep|</code>.</td>
</tr>
<tr>
<td><code>sliceStartTime</code></td>
<td><code>number</code></td>
<td>Time at which the field <code>velocitiesStart</code> is valid.</td>
</tr>
<tr>
<td><code>sliceEndTime</code></td>
<td><code>number</code></td>
<td>Time at which the field <code>velocitiesEnd</code> is valid.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpulagrangianvortexboundaries"><code>GPULagrangianVortexBoundaries</code></h2>
<p>Integrate Lagrangian-averaged vorticity deviation (LAVD) over a forward time window,
using one trajectory per raster cell. The contributor also writes instantaneous
vorticity deviation (IVD) at the requested start. The method follows
<a href="https://doi.org/10.1017/jfm.2016.151">Haller, Hadjighasem, Farazmand and Huhn (2016)</a>.</p>
<p>Supply a shared Cartesian affine raster and two to 256 regularly spaced velocity
snapshots in increasing time order. Each snapshot has collocated, buffer-backed
<code>float32</code> bands <code>u</code> and <code>v</code> in world x and y units per tick, with optional validity and
calibration. Use <code>cellSizeMode: 'uniform'</code> and a <code>GPUTemporalContext</code> with
<code>encoding: 'float32-relative'</code>, a regular positive numeric step, and the epoch at
snapshot zero. The grid supports area or point pixels and a signed or sheared affine
with a nonsingular float32 inverse. Each axis needs 2 to 65,535 samples and
<code>grid.width * grid.height * slices.length</code> is limited to 8,388,608.</p>
<p>The GPU computes signed curl at cell centres using finite differences in the affine
world basis. A GPU reduction finds the signed mean for each slice over usable cells.
Scientific use requires coverage of the intended fluid domain. Midpoint Runge–Kutta
advection samples velocity and curl bilinearly in space and interpolates between
snapshots in time. LAVD integrates the absolute difference from the interpolated
mean. Refine <code>timeStep</code> to resolve changes in sign within a quadrature interval.</p>
<p>Pack the 23-word <code>float32</code> parameter view with
<code>getGPULagrangianVortexBoundariesParameterValues(settings, grid, temporalContext, slices.length)</code>.
The requested window must lie inside the snapshots. Each snapshot boundary splits
the window into spans with equal-sized steps within each span. Each interval uses one
<code>maximumIterations</code> unit. That construction budget accepts 0 to 8,192. Upload new
packed words between submissions to change the affine, start, duration, step or
centre threshold. A zero duration evaluates IVD and writes zero LAVD for usable seeds.
The GPU checks the packed inverse affine and integration schedule on every submission. A
singular or nonfinite inverse or an invalid schedule yields NaN means and deviations, zero
validity masks, and zero integration status.</p>
<p>Provide separate caller-owned buffers on the same graph for each writable view.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Shape and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.lavd</code>, <code>output.ivd</code></td>
<td>One <code>float32</code> per cell in raster order. Unusable values are NaN. A lost trajectory can still have usable IVD.</td>
</tr>
<tr>
<td><code>output.validity</code>, <code>output.ivdValidity</code></td>
<td>One independent <code>uint32</code> mask per cell. One means the corresponding value is usable.</td>
</tr>
<tr>
<td><code>output.meanVorticity</code></td>
<td>One signed <code>float32</code> mean per snapshot. An empty slice gives NaN.</td>
</tr>
<tr>
<td><code>output.status.iterationCount</code></td>
<td>Maximum number of successful intervals across seeds, including work before a later loss.</td>
</tr>
<tr>
<td><code>output.status.converged</code></td>
<td>One if at least one usable seed reaches the requested end.</td>
</tr>
<tr>
<td><code>output.status.iterationLimitReached</code></td>
<td>One if at least one usable seed publishes only the integrated prefix at budget exhaustion.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One for a usable inverse affine and numerical schedule.</td>
</tr>
</tbody>
</table>
<p>Each status view has one <code>uint32</code> row. Optional <code>output.centres.ids</code> holds row-major
<code>uint32</code> seed indices with capacity between zero and the grid cell count. The GPU
selects strict interior maxima above the threshold after a completed window. The
centre and all eight neighbours must have usable LAVD, and plateaus are excluded.
The three scalar <code>uint32</code> views in <code>output.centres.status</code> report the live prefix
<code>count</code>, the full <code>requiredCount</code> and <code>overflow</code>. Closed convex contour extraction
requires a separate analysis.</p>
<p>Add the contributor with <code>graph.add(producer)</code>. The caller owns submission and readback.</p>
<p>{/* lens:GPULagrangianVortexBoundaries */}</p>
<p>{/* parameters: GPULagrangianVortexBoundaries generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulagrangianvortexboundaries-parameters"><code>GPULagrangianVortexBoundaries</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPULagrangianVortexBoundaries</code>.</p>
<ul>
<li>Packer: <code>getGPULagrangianVortexBoundariesParameterValues(settings, grid, temporalContext, sliceCount)</code>, writes <code>GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>temporalContext</code> (<code>GPUTemporalContext</code>)</li>
<li><code>sliceCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULagrangianVortexBoundariesParameterValues</code>:</p>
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
<td><code>startTime</code></td>
<td><code>number</code></td>
<td>Start offset in temporal ticks from the first snapshot, which is at the context epoch.</td>
</tr>
<tr>
<td><code>duration</code></td>
<td><code>number</code></td>
<td>Forward integration duration in temporal ticks. Zero evaluates IVD only and writes zero LAVD.</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Positive nominal integration step in temporal ticks. Steps are equal within each snapshot span.</td>
</tr>
<tr>
<td><code>minimumLagrangianDeviation</code> (optional)</td>
<td><code>number</code></td>
<td>Centres must be strictly above this nonnegative threshold. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuresidencetime"><code>GPUResidenceTime</code></h2>
<p>One particle starts at the center of each valid, nonzero cell of <code>mask</code>.
<code>output.residenceTime</code> measures elapsed time to first exit. <code>output.exposureTime</code> counts
all time inside the mask, including after re-entry. A negative <code>timeStep</code> integrates
backward to estimate time since entry and can identify the first source region reached.</p>
<p>Supply a planar area-pixel <code>grid</code> and packed <code>float32x2</code> velocity samples in world
coordinate units per tick of the <code>float32-relative</code> <code>temporalContext</code>. The raster
affine determines cell placement and row order for inputs and outputs, including with
signed, rotated or sheared axes. Use <code>velocitiesStart</code> alone for a steady field.
With <code>velocitiesEnd</code>, velocities interpolate linearly between <code>sliceTimes</code> and hold
the nearest endpoint velocity outside the interval. The grid metadata and any supplied
spatial frame must describe planar linear coordinates. The parameter packer subtracts
<code>startTime</code> from both slice timestamps in binary64 before encoding the offsets.</p>
<p>Initialize a caller-owned <code>GPUParameterBuffer</code> with the packed settings and pass
its <code>importToGraph(graph)</code> view as <code>parameters</code>. Add the contributor with
<code>graph.add(new GPUResidenceTime(props))</code>. The timing record and raster contents can
change between submissions. Changes to the grid, view layouts, optional ports or
<code>maximumIterations</code> require a new contributor.</p>
<p>The solver takes fixed nominal fourth-order Runge–Kutta advances. A slice timestamp or
<code>timeHorizon</code> can shorten an advance, and each shortened advance counts toward
<code>maximumIterations</code> (0–2,048 per particle). Bilinear sampling requires a valid full
stencil in every temporally contributing slice, including corners with zero weight.
Stage samples extend the nearest edge velocity. An unusable exterior RK4 stage triggers a
bounded search for a shorter trial that crosses the field edge. Only the accepted trial
consumes an iteration. Observation ends at the first positive-duration visit outside the
velocity raster. The fifth float32 parameter holds the nominal advance count, derived before
packing and capped at 2,049. The final nominal endpoint uses the packed horizon.</p>
<p>Boundary timing follows a cubic approximation built from the four RK4 stages. Each
advance traverses up to 128 positive-duration cell visits. Boundary localization uses
up to 24 bisections with a target bracket width of <code>2^-21</code> of an advance. Isolated
boundary and corner contacts have zero duration. A path that follows a grid line
uses the half-open cell on the positive side. The grid may have up to 65,535 cells
per axis and 1,073,741,823 total cells. Device storage and allocation limits apply,
including 16 bytes of trajectory scratch per cell.</p>
<p>Both <code>mask</code> and optional <code>sourceRegions</code> are packed <code>uint32</code> bands with identity
calibration and optional <code>validity</code> and <code>noDataValue</code>. Valid zero mask cells are outside
the region. For backward attribution, provide both <code>sourceRegions</code> and
<code>output.originRegionId</code>. The first valid source label reached, including at release,
is retained. Labels can be zero and use <code>GPU_RESIDENCE_TIME_NO_REGION</code> (<code>0xffffffff</code>)
for missing values.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>residenceTime</code></td>
<td><code>float32</code></td>
<td>Elapsed time to first exit, or the measured inside duration if no exit was found.</td>
</tr>
<tr>
<td><code>exposureTime</code></td>
<td><code>float32</code></td>
<td>Total time inside the mask over the measured prefix, including later visits.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One for a usable result. Unseeded cells, unknown mask cells, invalid velocity stencils and numerical failures have zero, NaN times and a missing origin.</td>
</tr>
<tr>
<td><code>censored</code></td>
<td><code>uint32</code></td>
<td>One when observation ends inside without a detected exit or unresolved crossing. At the horizon both times then equal the horizon.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td><code>uint32</code></td>
<td>Number of computed RK4 advances, including slice splits and a final partially traversed advance.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td><code>uint32</code></td>
<td>One if the RK4 budget ends a valid observation before the horizon or field exit.</td>
</tr>
<tr>
<td><code>traversalLimitReached</code></td>
<td><code>uint32</code></td>
<td>One if the visit cap or unresolved boundary ordering stops traversal. The measured prefix and any detected exit remain usable.</td>
</tr>
<tr>
<td><code>originRegionId</code> (optional)</td>
<td><code>uint32</code></td>
<td>First backward source label or <code>0xffffffff</code>. Forward runs write the sentinel.</td>
</tr>
<tr>
<td><code>status.approximation</code> (optional)</td>
<td><code>uint32</code></td>
<td>Single row set to one for numerical RK4 path measurements.</td>
</tr>
</tbody>
</table>
<p>Each output raster has <code>grid.width * grid.height</code> rows. Larger views are allowed and
only their result prefix is rewritten. When traversal stops before resolving a first
exit, <code>residenceTime</code> is a lower bound and <code>censored</code> is zero.</p>
<p>{/* parameters: GPUResidenceTime generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuresidencetime-parameters"><code>GPUResidenceTime</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUResidenceTime</code>.</p>
<ul>
<li>Packer: <code>getGPUResidenceTimeParameterValues(settings)</code>, writes <code>GPU_RESIDENCE_TIME_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUResidenceTimeParameterValues</code>:</p>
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
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Largest step duration, in the temporal context's units. Negative integrates backward.</td>
</tr>
<tr>
<td><code>timeHorizon</code></td>
<td><code>number</code></td>
<td>Nonnegative duration to observe. The last step may be shortened to reach it.</td>
</tr>
<tr>
<td><code>startTime</code> (optional)</td>
<td><code>number</code></td>
<td>Release instant in temporal context units, default 0.</td>
</tr>
<tr>
<td><code>sliceTimes</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Increasing slice times. When omitted, the stored offsets are [0, 1] relative to release.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuparticlefootprint"><code>GPUParticleFootprint</code></h2>
<p>Release particles from raster cell centers and trace them backward through a deterministic
planar flow. Supply <code>release: {kind: 'cells', receptorCells}</code> with a row-major <code>uint32</code> cell index
per particle. Repeat an index to give that receptor more weight. With
<code>release: {kind: 'mask', mask, particleCount}</code>, select receptor cells with nonzero <code>uint32</code> flags.
Particles are assigned cyclically over the selected cells in row-major order. An empty mask
releases zero particles.</p>
<p>Each <code>velocitySlices</code> entry pairs <code>horizontal</code> and <code>vertical</code> float32 buffer bands on the same
grid. Each band can supply calibration, nodata and validity. Velocity components use planar
CRS units per temporal tick. Supply the existing row order and affine, including signed or
rotated axes. The inverse linear transform converts world velocities to pixel velocities.</p>
<p>A single slice is steady. For multiple slices, list them oldest first on a numeric regular axis
with a bigint epoch at the oldest slice and <code>float32-relative</code> time encoding. The kernel uses
cell-center bilinear sampling and linear interpolation between adjacent slices. At an encoded
slice timestamp it samples that slice alone. Beyond the slice span it holds the nearest endpoint
constant. The continuous reverse is exact for deterministic advection and evaluates negated
velocity at decreasing original times. The midpoint (RK2) path is a numerical approximation
and models deterministic advection without diffusion or decay. The published luma.gl
<code>ScientificFlowTracer</code> and <code>SphericalFlowTracer</code> are forward-only (LM-09).</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>dwellTime</code></td>
<td>Total particle-time in ticks, including transit cells along each resolved step chord.</td>
</tr>
<tr>
<td><code>visitDensity</code></td>
<td>Supported release and landing instants per cell divided by actual releases. Revisits count again.</td>
</tr>
<tr>
<td><code>sensitivity</code></td>
<td>Dwell time divided by actual releases. For a conservative tracer this weights source mixing-ratio rates.</td>
</tr>
<tr>
<td><code>firstArrivalTime</code> (optional)</td>
<td>Earliest elapsed time at a supported release or entry along a resolved chord. Untouched cells hold NaN.</td>
</tr>
<tr>
<td><code>status.particleCount</code></td>
<td>Actual in-range releases, including releases on missing velocity.</td>
</tr>
<tr>
<td><code>status.escapedCount</code></td>
<td>Particles whose chord heads outside the raster without first meeting unsupported velocity.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Out-of-range seed indices and particles stopped by unsupported velocity or nonfinite arithmetic.</td>
</tr>
<tr>
<td><code>status.stepCount</code></td>
<td>Greatest number of steps attempted by any particle.</td>
</tr>
<tr>
<td><code>status.unresolvedCount</code></td>
<td>Particles stopped at the chord traversal bound. This can include an escape whose credited prefix ends before the boundary.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when at least one particle was released and every particle reached the horizon or exited normally without invalid or unresolved trajectories.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One for the midpoint and piecewise-linear path approximation.</td>
</tr>
</tbody>
</table>
<p>Each raster output has one <code>float32</code> row per grid cell in the input order. Each status view
has one <code>uint32</code> row. Output ranges must be disjoint. Outputs bound together by one publisher
also need disjoint aligned storage ranges. Each step deposits time along a straight chord,
rounded at crossings to 1/65536 of a step and accumulated with fixed-point integer atomics. A midpoint predictor
that leaves the grid uses the start velocity for the clipped path. An unsupported in-grid midpoint
prevents the corrected chord from forming. A formed chord contributes its supported prefix up
to an invalid spatial or temporal interval, the boundary or the traversal bound. Landing exactly
on the exclusive upper raster face credits dwell through that face and counts as an escape.
An interior landing that would round onto the face keeps its signed distance for the next step.</p>
<p>Pass all views to <code>graph.add(new GPUParticleFootprint(props))</code>. Pack a positive <code>timeStep</code> in
[2^-125, 2^95] after float32 rounding, the relative <code>releaseTime</code>, the authoritative affine,
and the current slice spacing. Use the grid affine and the declared regular-axis step
on initial upload. On replay, keep dimensions, spatial and temporal interpretation, band metadata,
and slice order fixed. Updates can change the affine, spacing, timings, velocity values, validity
and the contents of the release views. Rebuild for changes to release mode, capacity,
<code>maximumSteps</code>, optional-output presence, or view layouts. A parameter buffer with an unusable
duration, slice span or inverse affine clears previous results and produces zero releases.
With no releases, dwell time, visit density and sensitivity contain zeros.</p>
<p>Use 1 to 64 slices and at most 1,048,576 cells on either grid axis. The number of cells times
the slice count may be at most 16,777,216. The grid may have at most 11,184,810 cells, or
8,388,608 with first arrival. The device's binding limits also apply. Request at most
33,554,432 releases and 0 to 8,192 steps. The requested particle count times
<code>(maximumSteps + 1)</code> must fit uint32. Each step can resolve at most 256 positive-length
cell intervals.</p>
<h3 id="composed-backward-paths">Composed backward paths</h3>
<p>Supply <code>output.composition</code> to opt in. Use <code>getGPUParticleFootprintCompositionParameterValues</code>
to write the seven direct parameters followed by <code>maximumError</code> into an eight-row <code>float32</code>
parameter view. The packed budget can be zero or a positive normal float32 up to
1,048,576 pixels. The budget, velocity slices and release contents can change on replay.</p>
<p>Each step builds a short map of backward midpoint displacements at the raster cell centers.
The query interpolates each displacement bilinearly and accumulates the pixel-map Jacobian
by the chain rule. At a center line, the derivative uses the tile on the increasing-coordinate
side. From the outermost centers to the raster faces, displacement is constant along the
clamped axis.</p>
<p>The contributor compares the composed path with direct RK2 at the endpoints of each full
numerical chord. Each chord is linear over the same interval, so the larger endpoint
discrepancy covers the interval in the pixel max norm. The estimate retains the peak across
steps and includes a float32 roundoff allowance. Acceptance also charges terminal float32
encoding error and requires the published position to index the endpoint cell. This budget
applies only to numerical path positions. Continuous-flow error, Jacobian entries, first
arrival times and intermediate raster-bin assignments have no separate bound.</p>
<p>Supply one packed row per requested release, in explicit release order or cyclic mask order,
for each view in <code>output.composition</code> except the scalar status destination.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x2</code></td>
<td>Terminal continuous pixel column and row. Both values are NaN when composition is invalid.</td>
</tr>
<tr>
<td><code>jacobian</code></td>
<td><code>float32x4</code></td>
<td>Derivative of terminal pixels with respect to seed pixels in column-major order. All four values are NaN when composition is invalid.</td>
</tr>
<tr>
<td><code>errorEstimate</code></td>
<td><code>float32</code></td>
<td>Peak estimated discrepancy over the comparisons attempted, including the first over-budget comparison and terminal encoding error when evaluated. NaN if no comparison was made. A valid zero-step path has error zero.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One when the full composed path was accepted and credited. Zero otherwise.</td>
</tr>
<tr>
<td><code>status.uncertainCount</code></td>
<td>One <code>uint32</code> row</td>
<td>Number of direct fallbacks that reached the horizon or resolved a raster exit.</td>
</tr>
</tbody>
</table>
<p>With a usable seed and budget, a zero-step path returns the seed and identity Jacobian.
Empty masks and invalid base parameters produce no valid composition rows. A malformed
budget, unavailable map support, raster exit, unusable chord, nonfinite Jacobian or failed
position check routes an eligible query to direct integration from its seed before any trial
chord is deposited. A resolved fallback contributes direct raster values and counts toward
footprint completeness. Invalid or traversal-limited paths clear <code>output.status.complete</code>
and retain their loss counts. If crediting a validated composed chord fails, the query also
clears completeness and reports an unresolved path. With categorical origin attribution
also enabled, attribution uses the accepted composed endpoint cell or the direct fallback's
endpoint or resolved exit.</p>
<p>Composition requires <code>width * height * maximumSteps + 4 * particleCount</code> scratch rows of
<code>float32x2</code> in one storage binding, up to 16,777,216 rows and subject to the device's binding
limit. The same 8,192-step and 256-cell-interval limits apply.</p>
<h3 id="backward-origin-attribution">Backward origin attribution</h3>
<p>Supply <code>originAttribution: {regionLabels, regionCount}</code> together with
<code>output.originAttribution</code>. Use a named, packed <code>uint32</code> buffer band with one label per
velocity-grid cell, unit scale and zero offset. Labels in <code>[0, regionCount)</code> are eligible.
A label of <code>0xffffffff</code>, a value outside that range, a declared <code>uint32</code> <code>noDataValue</code>, or a
zero in the optional packed <code>uint32</code> validity view marks a missing label.</p>
<p>The release label comes from the seed cell. The origin label comes from the cell containing
the accepted backward horizon endpoint, with cells half-open toward increasing row and column.
A usable zero-step release samples the seed for both labels. With composition enabled,
accepted paths use the composed endpoint and resolved direct fallbacks use the direct outcome.
Each release with two usable labels increments
<code>transitionCounts[releaseRegion * regionCount + originRegion]</code> by one. Repeated releases
each contribute. Allocate exactly <code>regionCount * regionCount</code> packed <code>uint32</code> rows.</p>
<p>If supplied, <code>originRegionId</code> takes one packed <code>uint32</code> row per requested particle, in explicit
release order or cyclic mask assignment order. Missing origins, exits and unused slots hold
<code>0xffffffff</code>. A usable origin label is published even when its release label is missing.</p>
<p>Allocate one packed <code>uint32</code> row for each <code>output.originAttribution.status</code> destination.
Use separate backing buffers for the footprint's <code>output.status.complete</code> and the destinations
for <code>transitionCounts</code> and attribution status. The attribution publisher reads the footprint
word while writing those destinations. Use one graph import per backing buffer when any of
its active views are writable.</p>
<table>
<thead>
<tr>
<th>Word</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>unknownCount</code></td>
<td>In-grid releases without a resolved raster exit whose trace stops before an accepted horizon endpoint or whose release or origin label is missing.</td>
</tr>
<tr>
<td><code>outOfDomainCount</code></td>
<td>In-grid releases whose chord reaches a resolved raster exit, including releases with a missing label.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when footprint <code>status.complete</code> is one and <code>unknownCount</code> is zero. Resolved exits count as valid outcomes.</td>
</tr>
</tbody>
</table>
<p>The matrix sum plus <code>unknownCount</code> and <code>outOfDomainCount</code> equals footprint
<code>status.particleCount</code>. Out-of-range seed indices contribute only to the footprint's invalid
count. A traversal-limited chord headed outside the grid can contribute to both the legacy
escape count and attribution's unknown count. An empty mask or invalid base footprint parameters
produces a zeroed matrix, zero counts and <code>complete = 0</code>. A malformed composition error budget
with valid base parameters sends eligible queries to direct RK2. Accepted fallback endpoints
contribute to attribution and can yield <code>complete = 1</code>.</p>
<p>Use 1 to 5,792 regions (<code>GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT</code>), subject to the
device's storage binding limit and the footprint limits above. Attribution adds four command
nodes for classification, histogram clear and accumulation, and publication. It uses one
scratch <code>uint32</code> per requested particle and <code>regionCount * regionCount + 2</code> histogram words
in one storage binding. Counts are exact <code>uint32</code> values within the release cap and describe
the endpoints of numerical planar backtraces at the selected horizon.</p>
<p>Label and validity contents can change between submissions. Rebuild when the region count,
band metadata, view layouts or optional ports change.</p>
<p>{/* lens:GPUParticleFootprint */}</p>
<p>{/* parameters: GPUParticleFootprint generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuparticlefootprint-parameters"><code>GPUParticleFootprint</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUParticleFootprint</code>.</p>
<ul>
<li>Packer: <code>getGPUParticleFootprintCompositionParameterValues(settings)</code>, writes <code>GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
<li>Packer: <code>getGPUParticleFootprintParameterValues(settings)</code>, writes <code>GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUParticleFootprintCompositionParameterValues</code>:</p>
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
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Positive duration of one backward step in the declared temporal unit.</td>
</tr>
<tr>
<td><code>releaseTime</code> (optional)</td>
<td><code>number</code></td>
<td>Release time in ticks relative to the oldest slice; defaults to zero.</td>
</tr>
<tr>
<td><code>affine</code></td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>Authoritative affine for this encoding. Supply the declared grid affine on initial upload.</td>
</tr>
<tr>
<td><code>sliceSpacing</code></td>
<td><code>number</code></td>
<td>Fixed interval between consecutive velocity slices in ticks.</td>
</tr>
<tr>
<td><code>maximumError</code></td>
<td><code>number</code></td>
<td>Maximum trajectory discrepancy from direct RK2, measured in the raster pixel max norm.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUParticleFootprintParameterValues</code>:</p>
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
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Positive duration of one backward step in the declared temporal unit.</td>
</tr>
<tr>
<td><code>releaseTime</code> (optional)</td>
<td><code>number</code></td>
<td>Release time in ticks relative to the oldest slice; defaults to zero.</td>
</tr>
<tr>
<td><code>affine</code></td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>Authoritative affine for this encoding. Supply the declared grid affine on initial upload.</td>
</tr>
<tr>
<td><code>sliceSpacing</code></td>
<td><code>number</code></td>
<td>Fixed interval between consecutive velocity slices in ticks.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpufinitetimelyapunovexponent"><code>GPUFiniteTimeLyapunovExponent</code></h2>
<p><code>FTLE = ln(sqrt(lambdaMax(J^T J))) / |T|</code>, where <code>J</code> is the gradient of the final positions with
respect to the seeds on a regular seed grid. Central differences are used in the interior and
one-sided differences on the border; <code>lambdaMax</code> is the closed-form larger eigenvalue of the 2 by 2
matrix. The result is NaN where a particle in the stencil is lost. Integrate with a negative time
step for the backward exponent. When the largest gradient component magnitude is above 2³⁰ or
below 2⁻³⁰ and nonzero, the kernel scales the gradient before forming the tensor and restores the
scale in log space to avoid overflow or underflow. The parameter packer requires
<code>integrationTime</code> to be finite and nonzero after rounding to float32. A rejected setting leaves the
destination array untouched.</p>
<p>For geographic final positions, pass the same longitude-latitude spatial context. The stencil
projects them before differencing, so the original seeds must form a <strong>regular grid in projected
metres</strong>, with <code>seedSpacingX/Y</code> in those metres. A regular degree grid does not meet that
requirement. Optional input <code>validity</code> rejects the center and every stencil that uses it;
optional <code>output.validity</code> identifies finite FTLE results.</p>
<p>Grid dimensions, spatial context and port bindings are captured at construction. Position,
input validity and parameter view contents can be updated between frames.</p>
<p>Verified on a linear strain field <code>u = e x, v = -e y</code>, where the exponent is <code>e</code> everywhere, on a
one-directional stretch (forward <code>e</code>, backward 0), and on a strain rate that ramps linearly across
the two slices, where the exponent is the time mean of the rate (a frozen first slice gives 0).</p>
<p>{/* parameters: GPUFiniteTimeLyapunovExponent generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpufinitetimelyapunovexponent-parameters"><code>GPUFiniteTimeLyapunovExponent</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUFiniteTimeLyapunovExponent</code>.</p>
<ul>
<li>Packer: <code>getGPUFiniteTimeLyapunovExponentParameterValues(settings)</code>, writes <code>GPU_FINITE_TIME_LYAPUNOV_EXPONENT_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFiniteTimeLyapunovExponentParameterValues</code>:</p>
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
<td><code>seedSpacingX</code></td>
<td><code>number</code></td>
<td>Distance between neighbouring seeds along x, in field units.</td>
</tr>
<tr>
<td><code>seedSpacingY</code></td>
<td><code>number</code></td>
<td>Distance between neighbouring seeds along y, in field units.</td>
</tr>
<tr>
<td><code>integrationTime</code></td>
<td><code>number</code></td>
<td>Integration time <code>T</code> of the flow map. The exponent is divided by <code>|T|</code>, so a backward flow map (negative time step) gives the backward FTLE, whose ridges are attracting structures.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvariationalhyperboliclcs"><code>GPUVariationalHyperbolicLCS</code></h2>
<p>Supply the planar <code>positions</code> and optional <code>validity</code> from a regular-seed
<a href="#gpulagrangianflowmap"><code>GPULagrangianFlowMap</code></a>. The <code>grid</code> describes the initial seed grid.
Its affine sets the sample centers and row direction. Caller <code>seeds</code> can be off-grid in that
same planar frame. A forward map gives repelling candidates at its start time. A backward map
gives forward-attracting candidates at the backward start time.</p>
<p>Central differences give the endpoint-map Jacobian <code>J</code> and the right Cauchy–Green tensor
<code>C = transpose(J) * J</code>. Each <code>eigenvalues</code> row is <code>[lambda1, lambda2]</code> in ascending order.
Each <code>eigenvectors</code> row contains the smaller-stretch direction <code>xi1</code> and then <code>xi2</code> as two
packed planar vectors. Missing or nonfinite stencil samples give NaN diagnostics. Degenerate
axes give NaN eigenvectors and preserve finite eigenvalues. The eigensystem has a one-cell halo.</p>
<p>The condition mask requires <code>0 &#x3C; lambda1 &#x3C; lambda2</code>, <code>lambda2 > 1</code>, the configured relative
eigenvalue gap, a near-zero derivative of <code>lambda2</code> along <code>xi2</code>, and normal curvature
strictly below <code>-minimumNormalCurvature</code>. The grid affine transforms the gradient and Hessian,
including mixed derivatives, to the planar metric. <code>output.validity</code> distinguishes an evaluable
condition from a missing stencil. The condition stencil has a two-cell halo.
<a href="https://www.georgehaller.com/reprints/compvariLCS.pdf">Farazmand and Haller (2012)</a></p>
<p>The tracer follows <code>xi1</code> in both directions with midpoint RK2 and joins the branches at
the seed. The seed, every midpoint and every endpoint must pass the interpolated condition.
Contributing axes must agree within 45 degrees modulo sign relative to the first contributing
axis. This ends traces where the samples cannot resolve an axis exchange. Samples within
float32 roundoff of the stencil boundary can snap to it. Displacements accumulate relative
to the seed. A seed with no accepted step produces no line. The sampled curves are candidates.
Use the optional <code>ranking</code> route to select distinct representatives among completed traces.</p>
<p>Use <code>getGPUVariationalHyperbolicLCSParameterValues(settings, grid)</code> with a
<code>GPUParameterBuffer</code>. The operation uses a planar linear metric and uniform cell-size mode.
For large world coordinates, set <code>localOrigin</code> and supply both endpoint and seed positions in
that origin-relative frame. Returned vertices use that frame. Repack the affine on replay
while preserving shape and pixel interpretation. After float32 packing, the determinant
must agree with the axis products within eight float32 unit roundoffs times the larger
absolute product, and its magnitude must exceed that bound. The step length is positive
and projects to at most half a cell on either axis. The default budget is 64 accepted
steps per seed and direction.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>eigenvalues</code>, <code>eigenvectors</code></td>
<td>One <code>float32x2</code> and one <code>float32x4</code> per grid cell.</td>
</tr>
<tr>
<td><code>conditionMask</code>, <code>validity</code></td>
<td>One <code>uint32</code> each per grid cell. A one means the test passed or was evaluable, respectively.</td>
</tr>
<tr>
<td><code>lines.positions</code></td>
<td>Packed planar vertices through <code>status.vertexCount</code>. Its length sets vertex capacity.</td>
</tr>
<tr>
<td><code>lines.offsets</code>, <code>lines.sourceFeatureRows</code></td>
<td>Line ranges and original seed rows in seed order. Offsets have one more row than the line capacity.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One-row <code>uint32</code> views for retained and required counts, tracing outcomes and settings validity.</td>
</tr>
</tbody>
</table>
<p><code>status.count</code> and <code>status.vertexCount</code> delimit a seed-ordered prefix of whole polyline
records. Their required counterparts count candidates after the tracing budget and before
capacity truncation. <code>status.overflow</code> reports capacity loss. <code>status.iterationCount</code> is
the largest accepted step count for any single direction, and one lookahead distinguishes
natural termination from <code>status.iterationLimitReached</code>. <code>status.converged</code> means all
branches stopped naturally with usable settings. <code>status.approximation</code> marks the sampled
finite-difference and tracing approximation. <code>status.validity</code> describes the packed settings.</p>
<p>Optional <code>status.unresolvedCount</code> counts seeds with a branch that could not advance
numerically, including when a step rounds to the previous vertex. Optional <code>status.complete</code>
requires usable settings, natural termination of all traces and sufficient output capacity.
An empty seed set still produces the grid diagnostics. Empty line or vertex storage still
produces required counts and an initial zero offset.</p>
<p>Grids support 5–65,535 cells per axis and at most 4,194,304 cells total. Limits are
1,048,576 seeds, 1,048,576 lines, 8,388,608 output vertices and 0–256 steps per direction.
Trace scratch is limited to 16,777,216 words, and device binding limits apply. At extreme
stretch ratios, a scaled Jacobian component or determinant below the normal float32 range
(<code>2^-126</code>) can flush to zero even if both final eigenvalues fit. The resulting zero smaller
eigenvalue is visible in the diagnostics and makes that stencil ineligible.</p>
<p>Use <code>graph.add(new GPUVariationalHyperbolicLCS(props))</code> with <code>GPUCommandGraph</code> views.</p>
<h3 id="optional-curve-ranking">Optional curve ranking</h3>
<p>Set <code>ranking</code> when constructing <code>GPUVariationalHyperbolicLCS</code>. Pack
<code>getGPUVariationalLCSRankingParameterValues({distanceTolerance})</code> into the one-row <code>float32</code>
view <code>ranking.parameters</code>. The inclusive tolerance is in the local planar units of the trace,
defaults to zero and can change between submissions. The named
<code>GPUVariationalHyperbolicLCSOperation</code> accepts the same input and output ports as graph value
names under <code>ranking</code>, with <code>ranking.lineCapacity</code> and <code>ranking.vertexCapacity</code> for output
declarations.</p>
<p>The score is the minimum bilinearly interpolated largest Cauchy–Green eigenvalue (<code>lambda2</code>)
over the stored vertices of a completed trace. It measures the weakest sampled squared normal
stretch. Scores sort in descending order, with ascending seed row for equal float32 scores.
Selection visits candidates in this order and suppresses a candidate that matches any earlier
representative. Both orientations are checked. At zero tolerance the ordered geometric corners
must match exactly, skipping vertices certified to lie between their neighbors on the same
straight section. At positive tolerance the comparison also checks the maximum Euclidean
separation at equal normalized cumulative arc lengths. The sweep checks breakpoints of both
piecewise linear curves. Each retained representative keeps its original vertices and direction.
Partial overlaps and chains of nearby curves can leave multiple representatives.</p>
<p>Positive-tolerance decisions can vary near the threshold because the comparison uses float32
significands. If adding an edge fails to advance cumulative length, the nearby comparison leaves
both curves distinct unless exact corner matching succeeds. Corner certification keeps vertices
with subnormal coordinates or when the exact orientation predicate cannot certify collinearity
because the product exponents span more than 200 binary orders. Device flush-to-zero behavior
can affect subnormal coordinates and distances.</p>
<p>Supply separate caller-owned <code>ranking.output</code> views. <code>positions</code> (<code>float32x2</code>) sets vertex
capacity. <code>sourceFeatureRows</code> (<code>uint32</code>) sets line capacity and gives the original seed row for
each representative. <code>scores</code> (<code>float32</code>) has one row per line slot. <code>offsets</code> (<code>uint32</code>) has one
more row than <code>sourceFeatureRows</code>. Ranking uses trace scratch before the seed-ordered output's
capacity truncation. The reference-tier route supports at most 128 seeds, 128 ranked lines and
65,664 ranked vertices, with up to 256 RK2 steps per seed and direction. The pair table uses at
most 64 KiB. Pair comparisons are quadratic in seed count and linear in the stored vertices per
pair. The greedy pass checks the table against earlier representatives. Device binding limits
also apply.</p>
<p>Supply all ten one-row <code>uint32</code> views in <code>ranking.output.status</code>. <code>count</code> and <code>vertexCount</code> bound
the usable prefix of whole curves. <code>requiredCount</code> and <code>requiredVertexCount</code> cover all selected
representatives of scoreable completed traces before ranked output capacity. <code>overflow</code> reports
ranked capacity loss. <code>validity</code> covers both packed parameter views, and <code>approximation</code> is one
with valid settings because the traces and scores are sampled. <code>iterationLimitReached</code> reports
any RK2 budget stop. <code>unresolvedCount</code> counts seeds with a numerical branch stop or an unavailable
score for a completed line, once per seed. These traces cannot suppress representatives.
<code>complete</code> requires valid settings, no budget or numerical stops or unavailable scores, and room
for every representative. Valid settings with an empty seed list give a complete empty ranking.
Invalid packed settings clear all ten status words and write <code>offsets[0] = 0</code>. Destinations beyond
the published result prefixes retain their previous contents.</p>
<p>{/* lens:GPUVariationalHyperbolicLCS */}</p>
<h3 id="gpuvariationalhyperboliclcsoperation"><code>GPUVariationalHyperbolicLCSOperation</code></h3>
<p>For a <code>GPUGraph</code>, pass the names of the input and output graph values to
<code>GPUVariationalHyperbolicLCSOperation</code> from the same entry point. Supply <code>lineCapacity</code>
and <code>vertexCapacity</code> so the adapter can declare the packed line views. The adapter lowers
to the same command producer.</p>
<p>{/* parameters: GPUVariationalHyperbolicLCS generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvariationalhyperboliclcs-parameters"><code>GPUVariationalHyperbolicLCS</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVariationalHyperbolicLCS</code>.</p>
<ul>
<li>Packer: <code>getGPUVariationalHyperbolicLCSParameterValues(settings, grid)</code>, writes <code>GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
<li>Packer: <code>getGPUVariationalLCSRankingParameterValues(settings?)</code>, writes <code>GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li>Input port: <code>ranking.parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVariationalHyperbolicLCSParameterValues</code>:</p>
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
<td><code>stepLength</code></td>
<td><code>number</code></td>
<td>RK2 arc length. The displacement along each pixel axis must be at most half a cell.</td>
</tr>
<tr>
<td><code>relativeEigenvalueGap</code> (optional)</td>
<td><code>number</code></td>
<td>Require (lambda2 - lambda1) > relativeEigenvalueGap * lambda2. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>normalGradientTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute tolerance on the normal derivative of lambda2, in inverse length.</td>
</tr>
<tr>
<td><code>minimumNormalCurvature</code> (optional)</td>
<td><code>number</code></td>
<td>Require strictly more negative normal curvature than this magnitude, in inverse length squared.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Subtracted from the grid origin before float32 packing. Seeds and returned lines use this frame.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUVariationalLCSRankingParameterValues</code>:</p>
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
<td><code>distanceTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive maximum separation at equal normalized arc length in planar trace units. Defaults to zero, which requires certified equality of the ordered geometric corners.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuscalarfieldridges"><code>GPUScalarFieldRidges</code></h2>
<p>{/* lens:GPUScalarFieldRidges */}</p>
<p><a href="/luma-contributors/lens/gpu-raster.scalar-field-ridges">View scalar field ridges (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-raster.scalar-field-ridges">View scalar field ridges (formula)</a></p>
<p><a href="/luma-contributors/lens/gpu-raster.scalar-field-ridges">View scalar field ridges (datum)</a></p>
<p><a href="/luma-contributors/lens/gpu-raster.scalar-field-ridges">View scalar field ridges (kernel)</a></p>
<p><a href="/luma-contributors/lens/gpu-raster.scalar-field-ridges">View scalar field ridges (graph)</a></p>
<p>The synthetic lens uses <code>f = 20 - (column - 2.5)^2</code> on a 7 × 7 metre grid. Its normal curvature
is 2. The half-open pixel rule selects column 3 in interior rows 1 through 5. Missing cell 40
(column 5, row 5) invalidates every stencil touching it; border outputs are also zero.</p>
<p>Extracts a fixed-sized ridge mask from a scalar <code>GPURasterBand</code>, including Brownian-bridge
utilization densities, cumulative utilization volumes and FTLE. The grid must have orthogonal
pixel axes and at least 3 × 3 cells. Rotated uniform grids work; geographic and Web Mercator
ground-distance modes require axis-aligned grids. The parameter packer reads the grid affine,
so update the parameter view when the affine changes. Dimensions and <code>cellSizeMode</code> are
compile-time. Geographic grids require a longitude-latitude spatial context with metric <code>none</code>
and <code>cellSizeMode: 'geographic'</code>; otherwise the context is planar.</p>
<p>A central 3 × 3 difference stencil gives the gradient and Hessian in the orthogonal pixel basis.
The smallest Hessian eigenvalue defines downward curvature and its eigenvector the ridge normal.
Spacing quotients combine mantissas and integer exponents without forming a spacing product,
so a representable curvature survives even when the squared cell spacing would overflow.
The shared 2 × 2 eigenpair helper retains the smaller diagonal in its original units and subtracts
a rationalized Jacobi correction; only its bounded direction calculation is scaled. This avoids
half-trace cancellation and preserves a small normal negative eigenvalue beside a much larger
positive diagonal. Subnormal inputs and results may still be flushed to zero by the GPU.
A cell is selected when curvature is strictly positive and meets <code>minimumCurvature</code>, its calibrated
value meets <code>minimumValue</code>, and the normal Newton displacement falls inside its pixel box
[-0.5, 0.5) along both axes. Exact half-cell ties go to the larger column/row; equal Hessian
eigenvalues choose the column normal. This is a local raster approximation of the
<a href="https://cgl.ethz.ch/Downloads/Publications/Papers/2008/Pei08/Pei08.pdf">height-ridge criterion of Peikert and Sadlo (2008)</a>,
with no curve tracing, smoothing, or claim that every detected ridge is a material LCS.</p>
<p><code>output.ridges</code> and <code>output.validity</code> are required <code>uint32</code> views, one row per cell.
<code>output.strength</code> optionally holds <code>max(0, -smallestEigenvalue)</code> at every valid stencil.
Borders and stencils touching missing or nonfinite samples write zero to every output.
Band calibration, no-data and validity are honoured. Flat plateaus and valleys have no ridges.
Geographic and Web Mercator modes use the existing row-local WGS84 ground scale; their Hessian
is a local tangent approximation. Outputs preserve the source cell index and never truncate,
so no compact-output capacity or overflow status is needed. There is no CPU operation twin for
these raster contributors.</p>
<p>Grid geometry, band metadata, spatial context and port bindings are captured at construction.
Update the contents of the band and parameter views between frames.</p>
<p>{/* parameters: GPUScalarFieldRidges generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuscalarfieldridges-parameters"><code>GPUScalarFieldRidges</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUScalarFieldRidges</code>.</p>
<ul>
<li>Packer: <code>getGPUScalarFieldRidgesParameterValues(settings, grid)</code>, writes <code>GPU_SCALAR_FIELD_RIDGES_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): Grid affine; update these parameters when the affine changes.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUScalarFieldRidgesParameterValues</code>:</p>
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
<td><code>minimumValue</code> (optional)</td>
<td><code>number</code></td>
<td>Lowest accepted calibrated field value. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumCurvature</code> (optional)</td>
<td><code>number</code></td>
<td>Lowest accepted downward curvature, in field units per squared distance. Defaults to 0; flat cells are always rejected.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvectorfieldtopology"><code>GPUVectorFieldTopology</code></h2>
<p>Supply collocated, packed float32 buffer bands <code>u</code> and <code>v</code> on the same <code>GPURasterMetadata</code>
grid. Optional band validity and calibration are honored. For <code>cellSizeMode: 'uniform'</code>,
the affine can rotate, shear or reverse axes, and velocity components follow the world x/y
basis. For <code>geographic</code> and <code>web-mercator</code>, use an axis-aligned affine and local east/north
components in metres per time unit. Geographic spacing requires
<code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}</code>. Both modes use
row-local WGS84 tangent scales to approximate ground distances. Diagnostics are instantaneous
and depend on the velocity frame.</p>
<p>Allocate <code>grid.width * grid.height</code> rows for each raster output. Derivatives use central
differences and one-sided differences at the outermost samples. Missing samples or nonfinite
results yield NaN metrics and zero <code>output.validity</code>. The diagnostic invariants use
exponent-aware products and sums to preserve representable results across widely different
gradient magnitudes.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>diagnostics</code> (<code>float32x4</code>)</td>
<td>Vorticity <code>dv/dx − du/dy</code>, divergence <code>tr(J)</code>, Okubo–Weiss <code>(du/dx − dv/dy)² + (du/dy + dv/dx)² − (dv/dx − du/dy)²</code>, and <code>Q = (‖rotation‖² − ‖strain‖²)/2</code>, in that lane order. The norms are Frobenius norms of the antisymmetric and symmetric parts of the velocity Jacobian <code>J</code>.</td>
</tr>
<tr>
<td><code>swirlingStrength</code> (<code>float32</code>)</td>
<td>Magnitude of the imaginary part of a Jacobian eigenvalue, zero for real eigenvalues.</td>
</tr>
<tr>
<td><code>validity</code> (<code>uint32</code>)</td>
<td>1 for a usable diagnostic stencil.</td>
</tr>
</tbody>
</table>
<p>The Q criterion follows Hunt, Wray and Moin (1988). The strain–vorticity diagnostic follows
Okubo (1970) and Weiss (1991), and swirling strength follows Zhou et al. (1999).</p>
<p>Allocate equal-length <code>criticalPoints.ids</code> and <code>criticalPoints.classes</code> (<code>uint32</code>) and
<code>criticalPoints.positions</code> (<code>float32x2</code>) views. Capacity can be zero. An interpolation cell is
the quad between four neighboring sample centers, with ID <code>row * (grid.width - 1) + column</code>.
Each cell can have up to two isolated zeros, so an ID can repeat. The first eligible incident
cell in row-major order owns a shared edge or corner. A cell is eligible when all four corners
are valid and finite. The owner checks the Jacobian in every eligible incident cell before it
publishes a root. Shared-edge tests use identical endpoint order and exact orientation. Singular
or poorly conditioned Jacobians, non-isolated zero sets, discriminants in the float32 guard band,
and interior candidates within 2e-6 pixel units of an uncertified boundary leave cells unresolved.</p>
<p>The list is ordered by cell ID, local column and local row. Positions follow the affine and
pixel-center convention. The kernels store translated cell origins before adding each root's local
offset in a separate dispatch, preserving the float32 offset calculation near translated origins.
<code>GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS</code> assigns 1 to source, 2 to sink, 3 to saddle, 4 to centre,
5 to spiral source and 6 to spiral sink.</p>
<p>Supply five distinct one-row <code>uint32</code> status views. Give <code>unresolvedCount</code> its own physical
buffer because the publication dispatch reads it while writing the other status words.
<code>requiredCount</code> counts all classified roots before truncation. <code>count</code> is the prefix that fits,
and <code>overflow</code> is 1 if any classified root was dropped. <code>unresolvedCount</code> counts eligible
interpolation cells with numerical ambiguity or non-isolated zeros. <code>complete</code> certifies the
list over eligible cells when the packed settings are usable, every classified root fit and
no eligible cell was unresolved. Use only rows below <code>count</code>.</p>
<p>Each grid axis spans 2–65,535 samples. At most 8,388,608 interpolation cells and 16,777,216
critical-point output rows are supported. The device storage binding limit also applies to
each view, including the 16-byte diagnostic sample and the 16-byte candidate position scratch
per interpolation cell.</p>
<p>Use <code>graph.add(contributor)</code> with the caller-owned views. Write the per-frame settings with
<code>getGPUVectorFieldTopologyParameterValues({cellSizeMode, degeneracyTolerance}, grid)</code>. A
caller-owned <code>GPUParameterBuffer</code> can import the parameter view and update it between encodings.
Band contents, the affine and the tolerance can change on replay. Dimensions, pixel
interpretation, spacing mode, calibration, view layouts and list capacity are fixed by the
compiled graph. Scratch belongs to the graph.</p>
<p>{/* parameters: GPUVectorFieldTopology generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvectorfieldtopology-parameters"><code>GPUVectorFieldTopology</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVectorFieldTopology</code>.</p>
<ul>
<li>Packer: <code>getGPUVectorFieldTopologyParameterValues(settings, grid)</code>, writes <code>GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVectorFieldTopologyParameterValues</code>:</p>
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
<td><code>degeneracyTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Dimensionless guard on the determinant and trace after normalizing the Jacobian by its largest absolute entry. Defaults to 1e-6. A determinant within the guard is unresolved. A complex pair with absolute trace within the guard is classified as a centre.</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Controls ground spacing. Use the same mode as the contributor, defaulting to uniform.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gputensorfieldeigen"><code>GPUTensorFieldEigen</code></h2>
<p>Decompose a field of symmetric 2 × 2 or 3 × 3 tensors with <code>GPUTensorFieldEigen</code>
from <code>@luma-contributors/analysis/raster-analysis</code>. Use the signed spectrum for
strain diagnostics and the right-handed basis and semiaxes to draw ellipses or
ellipsoids. Express all tensor components in the same orthonormal basis.</p>
<p>Create the input and output views on the same <code>GPUCommandGraph</code> and call
<code>graph.add(contributor)</code>. Supply <code>dimension</code>, <code>tensorCount</code> and <code>tensors</code> for
the packed route. The upper triangle is row-major, <code>[xx, xy, yy]</code> in 2D or
<code>[xx, xy, xz, yy, yz, zz]</code> in 3D. An optional <code>mask</code> is one <code>uint32</code> per
tensor, with nonzero keeping the output row.</p>
<p>For a 2D structure tensor, supply <code>dimension: 2</code> and
<code>gradient: {grid, column, row, smoothingRadius}</code>. The bands are co-registered,
precomputed gradient components. Use the affine for raster row order and supply
gradient components in matching units and the desired basis. The contributor
honors band validity, no-data and calibration. It requires a valid center and
averages the outer products of valid gradient pairs in the clipped square
window. Band validity controls the samples in the window. The optional row
mask controls output rows. The radius is measured in cells, ranges from 0 to
4, and defaults to zero. Bands that require conversion must also fit the
device's raster conversion dispatch limits.</p>
<p>Let <code>count</code> be <code>tensorCount</code> or <code>grid.width * grid.height</code>, and <code>d</code> be
<code>dimension</code>. Each caller-owned output is rewritten on every replay.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and length</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>eigenvalues</code></td>
<td><code>float32</code>, <code>count * d</code></td>
<td>Signed eigenvalues in descending algebraic order.</td>
</tr>
<tr>
<td><code>eigenvectors</code></td>
<td><code>float32</code>, <code>count * d * d</code></td>
<td>Contiguous unit columns of a right-handed basis in eigenvalue order.</td>
</tr>
<tr>
<td><code>axes</code></td>
<td><code>float32</code>, <code>count * d</code></td>
<td>Semiaxes <code>sqrt(abs(eigenvalue))</code> paired with the corresponding eigenvectors.</td>
</tr>
<tr>
<td><code>anisotropy</code></td>
<td><code>float32x4</code>, <code>count</code></td>
<td>Fractional anisotropy, followed by Westin linear, planar and spherical coefficients.</td>
</tr>
<tr>
<td><code>superquadric</code></td>
<td><code>float32x4</code>, <code>count</code></td>
<td>Shape tuple <code>(alpha, beta, betaPrime, poleAxis)</code> in the published eigenbasis.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code>, <code>count</code></td>
<td>Bit 0 is validity, bit 1 is <code>converged</code>, bit 2 is <code>iterationLimitReached</code> and bits 8–11 hold <code>iterationCount</code>.</td>
</tr>
</tbody>
</table>
<p>The first one or two eigenvectors have a nonnegative dominant component, with
ties resolved in coordinate order. The last vector makes the rotation
right-handed. Repeated eigenvalues admit any orthonormal basis in their
eigenspace. With close eigenvalues, small input or rounding changes can cause
large changes in individual directions.</p>
<p>Fractional anisotropy is
<code>sqrt(d / (d - 1) * sum((lambda - mean)^2) / sum(lambda^2))</code> and can exceed
one for an indefinite tensor. The Westin coefficients are <code>(a - b) / T</code>,
<code>2 * (b - c) / T</code> and <code>3 * c / T</code> for sorted absolute eigenvalues
<code>a >= b >= c</code> and <code>T = a + b + c</code>. Pad the 2D spectrum with zero. All four
measures are zero for the all-zero tensor.</p>
<p>In 3D the superquadric uses Kindlmann's Eq. 7 at sharpness 1 for same-sign
spectra and Schultz and Kindlmann's Fig. 5(d) for mixed signs. The pole is
eigenvector column 0 or 2. Use the hybrid parameterization when <code>betaPrime</code>
differs from <code>beta</code>. <a href="https://doi.org/10.2312/VisSym/VisSym04/147-154">Kindlmann (2004)</a>,
<a href="https://people.cs.uchicago.edu/~glk/pubs/pdf/Schultz-Superquad2-VIS-2010.pdf">Schultz and Kindlmann (2010)</a>.</p>
<p>In 2D use <code>alpha</code> for both signed sine and cosine powers. With
<code>r = min(abs(lambda)) / max(abs(lambda))</code>, that power is <code>r</code> for same-sign
spectra and <code>2 + 2 * r</code> for mixed signs. The all-zero tensor returns
<code>(1, 1, 1, 0)</code>. Budget-limited rows report the shape of the provisional diagonal.</p>
<p>Pack the caller-owned one-row <code>float32</code> parameter view with
<code>getGPUTensorFieldEigenParameterValues({convergenceTolerance})</code>. A
<code>GPUParameterBuffer</code> can update it between submissions. The tolerance ranges
from 0 to 1e-3 and defaults to 1e-6. At zero tolerance the working matrix must be
diagonal to converge. At positive tolerance the solver compares scaled
off-diagonal and diagonal norms. In exact arithmetic the stopping bound is
<code>sqrt(2) * convergenceTolerance</code> times the diagonal norm for the full
off-diagonal Frobenius norm. Float32 rotations and eigenvalue restoration add
roundoff. The device may flush subnormal values.</p>
<p><code>maximumIterations</code> ranges from 0 to 10 and defaults to 10. On budget exhaustion,
read the last diagonal and basis with <code>iterationLimitReached</code> set. Invalid
rows have zero validity and NaN numeric outputs. Invalid input includes
masked rows, nonfinite input or tolerance, out-of-range tolerance, and
unrepresentable results. Near the float32 range limit, coupled rows in the
screening check's rounding margin are also invalid. The tensor count may be
at most 477,218,581, subject to the device's per-binding limits.</p>
<p>{/* lens:GPUTensorFieldEigen */}</p>
<h3 id="gputensorfieldeigenoperation"><code>GPUTensorFieldEigenOperation</code></h3>
<p>For a <code>GPUGraph</code>, use <code>GPUTensorFieldEigenOperation</code> from the same entry point.
Supply <code>dimension</code>, <code>tensorCount</code>, the graph value names for the packed
<code>tensors</code> and <code>parameters</code>, and an optional <code>mask</code> value name. Set
<code>maximumIterations</code> at construction and name the six result values in <code>output</code>.
The adapter declares the output view shapes from the tensor count and
dimension. Use the command producer for gradient bands.</p>
<p>{/* parameters: GPUTensorFieldEigen generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputensorfieldeigen-parameters"><code>GPUTensorFieldEigen</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTensorFieldEigen</code>.</p>
<ul>
<li>Packer: <code>getGPUTensorFieldEigenParameterValues(options?)</code>, writes <code>GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTensorFieldEigenParameterValues</code>:</p>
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
<td><code>convergenceTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative residual tolerance in [0, 1e-3]. Zero requests a diagonal iterate.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="connectivity-matrix">Connectivity matrix</h2>
<p>Compose <code>GPULagrangianFlowMap</code> (with <code>regions</code> and <code>output.regionClasses</code>) with the spatial
contributor imported below. Set <code>periodCount: 2</code> and <code>classCount</code> equal to the number of regions.
Basic counts and probabilities accept <strong>1 to 65,535 classes</strong>, subject to dense buffer/device
bounds: each counts/probabilities plane has <code>classCount * classCount</code> rows (four bytes per row).
Optional transition diagnostics retain the <strong>64-class</strong> limit; request them only within that
bound. A large declared class count is not a promise that its dense matrices fit the device.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTransitionMatrix} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addFlowConnectivity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">regionClasses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">classCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">probabilities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ignored</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTransitionMatrix</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    classes: regionClasses, periodCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, classCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {counts, probabilities, ignored}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><code>regionClasses</code> is period-major (all start regions, then all end regions). <code>counts[from * K + to]</code>
is the connectivity matrix and <code>probabilities</code> is row-normalized. Particles ending outside every
region, including lost ones, are not counted; <code>output.ignored</code> counts these rejected transitions.
See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gputransitionmatrix">transition-matrix contract</a>
for diagnostic ports and device bounds.</p>
<h2 id="gpudifferentiablefieldsampling"><code>GPUDifferentiableFieldSampling</code></h2>
<p>Add the contributor with <code>graph.add(producer)</code>. Supply packed, row-major <code>float32x2</code> velocity
pairs, an optional <code>uint32</code> cell validity grid, and packed <code>float32x2</code> query positions in
the same planar frame. Each field axis accepts 1 to 65,535 cells. The total field is limited
to 16,777,216 cells and each dispatch accepts 1 to 1,048,576 queries, subject to device binding
limits. Use planar native units such as Lambert equal-area metres.</p>
<p>Pack the outer-corner origin and signed cell sizes with
<code>getGPUDifferentiableFieldSamplingParameterValues</code>. Each cell size has magnitude at least
<code>1e-12</code> in float32. For a local origin, subtract the same binary64 origin from query
positions before narrowing them to float32. A negative cell height places row zero at the
top while the velocity still points along the declared planar axes.</p>
<p>The forward velocity uses the existing streamlines and LIC cell-centre bilinear sampling
order. The grid is half open in index order and extends the outermost centre constantly
to the edge on each axis. The <code>float32x4</code> Jacobian rows hold
<code>(du/dx, dv/dx, du/dy, dv/dy)</code>. At an interior centre knot the derivative uses the
increasing-index patch, including on a reversed axis. At the final centre, in a clamped
edge strip, or on a one-cell axis, that axis's derivative is zero.</p>
<p>Every footprint cell, including a zero-weight corner, must have finite components within
±2^126 and nonzero <code>fieldValidity</code> when that view is supplied. The cap leaves room to
subtract opposite-sign corners. Missing or out-of-bounds samples and nonfinite Jacobians
write NaN in both vector outputs and zero to the corresponding <code>output.validity</code> row.
The views and field dimensions are fixed at construction. Their contents can change between
submissions.</p>
<p>{/* lens:GPUDifferentiableFieldSampling */}</p>
<p>{/* parameters: GPUDifferentiableFieldSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudifferentiablefieldsampling-parameters"><code>GPUDifferentiableFieldSampling</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUDifferentiableFieldSampling</code>.</p>
<ul>
<li>Packer: <code>getGPUDifferentiableFieldSamplingParameterValues(settings)</code>, writes <code>GPU_DIFFERENTIABLE_FIELD_SAMPLING_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDifferentiableFieldSamplingParameterValues</code>:</p>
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
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Outer-corner origin and signed cell sizes in planar units.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Subtract this origin on the host from the placement and query positions before upload.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuflowparameterinverse"><code>GPUFlowParameterInverse</code></h2>
<p>Fit one scalar advection lag <code>p</code> to supplied velocities by sampling at
<code>position + p * direction</code>. Each direction is planar displacement per unit lag, for example
metres per second when the lag is in seconds. This is a one-step displacement model. Bind
the same planar field and optional cell validity as for the sampler. Supply 1 to 16,384
base positions with matching <code>float32x2</code> directions and observations and an optional
<code>uint32</code> observation mask. Zero in the mask excludes a row.</p>
<p><code>getGPUFlowParameterInverseParameterValues</code> appends five words to the four placement words.
They are the initial, minimum and maximum lag, the absolute vector RMSE tolerance, and the
minimum mean squared sensitivity for local rank one. Lags must be within ±1,000,000.
The float32 bounds must be strictly ordered and contain the initial lag. The RMSE tolerance
ranges from zero to 1e12. The sensitivity floor ranges from float32(1e-24) to float32(2e24).
Set <code>maximumIterations</code> at construction to 0 through 128 trial attempts, default 32. Zero
evaluates the initial lag only. Each submission reads the current inputs and starts at the
initial lag.</p>
<p>Direction, observed velocity and predicted velocity components must be finite with magnitude
at most 1e12. Every nonzero residual vector must have a component of magnitude at least 2^-50
to keep a nonzero half mean squared vector error in the normal float32 range. Every unmasked
row must be usable at the initial lag. A trial that loses a retained row is rejected. An
all-masked submission or invalid parameter words produce no fit.</p>
<p>The loss is half the mean squared vector error. The lag derivative is the product of the
position Jacobian with the row direction. At knots each feasible lag side uses the patches
entered on that side, and derivatives are expressed in increasing lag units. A side is usable
when every retained row has finite lag derivatives within ±1e12 on that side.
<code>output.gradient</code> is the mean residual–lag-derivative dot product and <code>output.sensitivity</code>
is the mean squared lag derivative. Both describe the ranked descent side selected for a
trial, or the most sensitive available side when there is no ranked descent. Both are zero
when neither side is usable.</p>
<p>Projected scalar Gauss–Newton confines each trial to the supplied interval. A full projected
step retains the exact endpoint. Acceptance requires a strict reduction calculated from
componentwise squared-residual changes against the latest accepted predictions. Rejected
trials halve the step and repeat the accepted objective in the history. Rounded history words
can also tie across an accepted improvement.</p>
<p><code>output.fittedParameter</code>, <code>output.gradient</code>, <code>output.residual</code> (vector RMSE), and
<code>output.sensitivity</code> are scalar <code>float32</code> views. <code>output.lossHistory</code> has
<code>maximumIterations + 1</code> words, including the initial objective. Unused words are NaN.
<code>output.validity</code> and each named status view contain one <code>uint32</code> word.</p>
<ul>
<li><code>iterationCount</code> counts attempted trials, including rejections.</li>
<li><code>converged</code> indicates the RMSE tolerance was met or all bound-feasible sides certified
stationarity with local rank one. An unavailable derivative side precludes the stationarity check.</li>
<li><code>iterationLimitReached</code> flags budget exhaustion on a valid unconverged fit. A valid fit can
also stop earlier without convergence when no ranked descent direction is usable.</li>
<li><code>invalidCount</code> counts unusable unmasked rows at the initial lag. Invalid parameter words
return zero because evaluation never started.</li>
<li><code>unresolvedCount</code> is zero for local rank one and one for rank zero or a missing fit.
Global uniqueness remains outside this diagnostic.</li>
</ul>
<p>A missing fit sets validity to zero and the final float scalars to NaN. Each submission resets
the accepted state, dispatch gates, history and diagnostics.</p>
<p>{/* lens:GPUFlowParameterInverse */}</p>
<p>{/* parameters: GPUFlowParameterInverse generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuflowparameterinverse-parameters"><code>GPUFlowParameterInverse</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUFlowParameterInverse</code>.</p>
<ul>
<li>Packer: <code>getGPUFlowParameterInverseParameterValues(settings)</code>, writes <code>GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFlowParameterInverseParameterValues</code>:</p>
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
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Outer-corner origin and signed cell sizes in planar units.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Subtract this origin on the host from the placement and query positions before upload.</td>
</tr>
<tr>
<td><code>initialParameter</code></td>
<td><code>number</code></td>
<td>Initial scalar advection lag, inside the closed interval.</td>
</tr>
<tr>
<td><code>minimumParameter</code></td>
<td><code>number</code></td>
<td>Inclusive lower lag bound.</td>
</tr>
<tr>
<td><code>maximumParameter</code></td>
<td><code>number</code></td>
<td>Inclusive upper lag bound, strictly greater than the lower bound in float32.</td>
</tr>
<tr>
<td><code>lossTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute vector RMSE tolerance. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>minimumSensitivity</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum mean squared lag sensitivity for local rank one. Defaults to 1e-12.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};