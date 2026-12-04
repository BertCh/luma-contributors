var e={slug:`api/gpu-raster/physarum-network`,title:`Physarum transport network`,html:`<h1 id="physarum-transport-network">Physarum transport network</h1>
<h2 id="gpuphysarumnetwork"><code>GPUPhysarumNetwork</code></h2>
<p>Import <code>GPUPhysarumNetwork</code> from <code>@luma-contributors/analysis/raster-analysis</code> and attach it with
<code>graph.add(new GPUPhysarumNetwork(props))</code>. Each simulated time step advances the agents against
the previous trail, collects their deposits and diffuses and decays the resulting concentration.</p>
<p>Initialize the caller-owned buffers before the first submission. Pass distinct writable buffers for
<code>state.positions</code>, <code>state.headings</code>, <code>state.trail.storage.values</code>, <code>state.step</code> and each output view.
Keep writable buffers disjoint from the read-only inputs. The same compiled graph can advance the
same state over repeated submissions.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>state.positions</code></td>
<td>One <code>float32x2</code> (column, row) per agent. Cell (0, 0) is centered at (0.5, 0.5).</td>
</tr>
<tr>
<td><code>state.headings</code></td>
<td>One <code>float32</code> heading in radians per agent, initially in [−2π, 2π]. Positive angles turn toward increasing row.</td>
</tr>
<tr>
<td><code>state.trail</code></td>
<td>Row-major buffer band of raw <code>float32</code> concentrations. Optional band <code>validity</code> intersects <code>mask</code>.</td>
</tr>
<tr>
<td><code>state.step</code></td>
<td>One <code>uint32</code> time counter. Initialize it to zero or a saved step. It wraps modulo 2³².</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional row-major <code>uint32</code> grid. Zero excludes a cell.</td>
</tr>
<tr>
<td><code>attractor</code></td>
<td>Optional aligned <code>float32</code> band with validity, no-data sentinel and calibration.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Optional one <code>uint32</code> per cell for the combined trail domain.</td>
</tr>
</tbody>
</table>
<p>Positions and distances use raster-cell units. For area pixels, apply <code>grid.affine</code> directly
to <code>(column, row)</code>. For point pixels, apply it to <code>(column - 0.5, row - 0.5)</code>. With affine
<code>[10, 0, 100, 0, -10, 200]</code>, agent position <code>(0.5, 0.5)</code> gives <code>(105, 195)</code> for area pixels
and <code>(100, 200)</code> for point pixels. The raster uses the same row order as the input grid.</p>
<h3 id="submission-settings">Submission settings</h3>
<p>Use <code>GPUParameterBuffer</code> with <code>getGPUPhysarumNetworkParameterValues(settings)</code> and
<code>getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed})</code>. Write both packed arrays before
submitting the graph. The grid dimensions, agent count, <code>maximumSteps</code>, view shapes and optional
port presence are fixed when constructing the operator.</p>
<table>
<thead>
<tr>
<th>Float32 setting</th>
<th>Range</th>
<th>Default</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>sensorDistance</code></td>
<td>0–128 cells</td>
<td>3</td>
</tr>
<tr>
<td><code>sensorAngle</code></td>
<td>0–π radians</td>
<td>π/4</td>
</tr>
<tr>
<td><code>rotationAngle</code></td>
<td>0–π radians</td>
<td>π/4</td>
</tr>
<tr>
<td><code>stepDistance</code></td>
<td>0–1 cell</td>
<td>1</td>
</tr>
<tr>
<td><code>depositAmount</code></td>
<td>0–16, quantized to 1/256</td>
<td>1</td>
</tr>
<tr>
<td><code>decay</code></td>
<td>0–1 fraction removed after diffusion</td>
<td>0.05</td>
</tr>
<tr>
<td><code>attractorWeight</code></td>
<td>0–1,024</td>
<td>1</td>
</tr>
</tbody>
</table>
<p>Each agent coordinate rounds to float32 after every step and the next step starts from that
stored value. A displacement along an axis must exceed half the spacing to the next float32
coordinate in its direction to guarantee a change from rounding. At exactly half that spacing,
ties round to even. At column 32768.5, the eastward spacing is 1/256 cell. Eastward steps of
1/1024 cell round away and a step of 1/256 cell advances one representable position.</p>
<p>An agent compares the trail plus weighted attractor at the forward, left and right sensors. A
strictly strongest forward sample preserves the heading. If both sides are stronger than forward,
Philox chooses the turn. Otherwise the agent turns toward the stronger side, including a tie
between that side and forward. Equal side readings in this last case preserve the heading.
Missing attractor samples contribute zero. The raw float32 no-data sentinel is tested before
calibration. Invalid or negative concentrations contribute zero, and positive inputs cap at <code>1e30</code>.</p>
<p>Walls and edges leave the agent in place and choose a seeded heading. Crossing a cell corner
requires that both intervening side cells are passable. Every valid agent deposits once, even on a
blocked move. Agents can share a cell. Invalid agents stay unchanged and contribute no deposit.
The 3 × 3 mean returns unavailable shares to their source cell, conserving mass up to float32
rounding before decay. Diagonal diffusion checks the source and destination cells. Excluded cells
are written as <code>NaN</code>.</p>
<h3 id="status-and-limits">Status and limits</h3>
<table>
<thead>
<tr>
<th><code>output.status</code> view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Time steps executed in this submission.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when <code>stepCount</code> exceeds <code>maximumSteps</code>.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Agents skipped for an invalid position or heading in the first step.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Always zero.</td>
</tr>
</tbody>
</table>
<p>Each status view holds one <code>uint32</code>. A zero-step request updates status and preserves state and
validity. The random schedule uses the agent row and absolute step, so it is preserved when a
request is split over submissions with the same seed. Longer trajectories can differ across devices
due to float32 sensing and trigonometry.</p>
<p>The graph supports 1–1,000,000 agents, dimensions of 1–65,535 with at most 33,554,432 cells total,
and 0–64 compiled steps per submission. Device dispatch and storage binding limits also apply.</p>
<p>The model is based on <a href="https://doi.org/10.1162/artl.2010.16.2.16202">Jones (2010), Characteristics of Pattern Formation and Evolution in
Approximations of Physarum Transport Networks</a>.
This synchronous variant allows agents to share cells and deposits at the current cell when a
wall or edge blocks movement. Jones's motor stage requires an empty destination and deposits only
on a successful move (p. 133). Repeated blocked moves in this variant can build up trail near walls.</p>
<p>{/* lens:GPUPhysarumNetwork */}</p>
<p>{/* parameters: GPUPhysarumNetwork generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuphysarumnetwork-parameters"><code>GPUPhysarumNetwork</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUPhysarumNetwork</code>.</p>
<ul>
<li>Packer: <code>getGPUPhysarumNetworkParameterValues(settings?)</code>, writes <code>GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
<li>Packer: <code>getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed = 0})</code>, writes <code>GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPhysarumNetworkParameterValues</code>:</p>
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
<td><code>sensorDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Sensor offset in [0, 128]. Defaults to 3.</td>
</tr>
<tr>
<td><code>sensorAngle</code> (optional)</td>
<td><code>number</code></td>
<td>Angle of each side sensor relative to the forward sensor in [0, π]. Defaults to π/4.</td>
</tr>
<tr>
<td><code>rotationAngle</code> (optional)</td>
<td><code>number</code></td>
<td>Steering angle in [0, π]. Defaults to π/4.</td>
</tr>
<tr>
<td><code>stepDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Travel distance in [0, 1]. Defaults to 1. Each axis rounds to float32 on every step. A displacement of at least the gap to the next representable coordinate in its direction survives position rounding. With round-to-nearest, a displacement below half that gap rounds away. Every step starts from the stored coordinate. At column 32768.5, the eastward gap is 1/256 cell, and a displacement of 1/1024 cell can round away on every step.</td>
</tr>
<tr>
<td><code>depositAmount</code> (optional)</td>
<td><code>number</code></td>
<td>Deposit per valid agent in [0, 16], rounded to the nearest 1/256. Defaults to 1.</td>
</tr>
<tr>
<td><code>decay</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction of trail removed after diffusion in [0, 1]. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>attractorWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of the optional attractor in [0, 1024]. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPhysarumNetworkUint32ParameterValues</code>:</p>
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
<td><code>stepCount</code></td>
<td><code>number</code></td>
<td>Requested steps. The graph executes at most its maximumSteps.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>32-bit Philox seed. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};