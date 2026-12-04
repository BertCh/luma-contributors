var e={slug:`api/gpu-spatial-analysis/movement-coverage`,title:`Trajectory estimation, restriction and search`,html:`<h1 id="trajectory-estimation-restriction-and-search">Trajectory estimation, restriction and search</h1>
<p>These executable examples use small projected Cartesian trajectories and relative times. Full
parameter, status and limitation contracts are in
<a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage">Bounded network optimization and trajectory analysis</a>.
The examples declare real GPU work and capture caller-visible results; they are not performance
benchmarks or claims of complete upstream-library parity.</p>
<p>Kalman and restriction use <code>timestamps</code> and <code>trackOffsets</code> in the direct GPU, operation, and
CPU array forms.</p>
<h2 id="constant-velocity-filtering-and-smoothing">Constant-velocity filtering and smoothing</h2>
<p>{/* lens:GPUTrajectoryKalman */}</p>
<p><a href="/luma-contributors/fn/trajectory-kalman">View Trajectory Kalman filter (graph)</a></p>
<p>Two observations at x=0 and x=2 give a forward estimate x=4/3 at the second observation.
Backward RTS smoothing revises the first estimate to x=2/3. The record preserves raw observations,
filtered states, smoothed states, both covariance arrays and status independently. Position and
velocity covariance are shared by the two independent isotropic axes.</p>
<p>RTS smoothing sets status bit <code>8</code> when the predicted covariance is singular or when the backward
correction produces a nonfinite state <strong>or covariance</strong>, including covariance-only overflow after a
successful inversion. For that row, the smoother retains both the filtered state and the filtered
covariance; it publishes neither part of the rejected correction. The next backward step consumes
that filtered fallback. This applies to both isotropic and full covariance and to the operation
forms.</p>
<p>Filtering retains position high parts and small residuals through prediction, measurement updates
and smoothing, then publishes absolute positions. This preserves small velocity increments at
projected coordinates and small measured positions after movement far from the first fix. Velocity
and covariance retain their existing units; segment resets and RTS fallback retain their meanings.</p>
<p><code>prepareGPUTrajectoryObservations</code> returns planar metre positions and elapsed <strong>seconds</strong> in
<code>times</code>. Its <code>timesMetadata</code> retains the exact source <code>epochTicks</code> and <code>epochUnitsPerSecond</code>;
the legacy top-level <code>epoch</code> and <code>unitsPerSecond</code> also describe the source ticks.
<code>timeWords</code> contains absolute source ticks, with <code>timeWordsTemporalContext</code> supplied for second,
millisecond, microsecond and nanosecond rates. <code>timesTemporalContext</code> is available when the source
epoch is an integral second. A fractional-second origin remains exact in <code>timesMetadata</code> even
though it cannot be expressed as an integer-second temporal context. <code>spatialContext</code> uses
<code>units: 'meters'</code>, and the projection origin is a frozen copy of the supplied longitude/latitude
degrees. Pass the prepared <code>times</code> as <code>timestamps</code> for elapsed seconds. Supply the word context
when passing <code>timeWords</code> as <code>timestamps</code>.
The spatial frame identity includes the WGS84 tangent-plane projection and copied origin: equal
origins compose, while different origins fail coordinate compatibility.</p>
<h2 id="closed-time-and-rectangle-restriction">Closed time and rectangle restriction</h2>
<p>{/* lens:GPUTrajectoryRestriction */}</p>
<p><a href="/luma-contributors/fn/trajectory-restriction">View Trajectory restriction (graph)</a></p>
<p>A segment from x=-2 to x=2 over four seconds crosses the closed rectangle from time one to three.
Its ever relationship is true and always relationship false. A separate observation at time twenty
has no common temporal support and therefore has unknown relationships, represented by 0xffffffff.
Output intervals retain source-segment rows instead of hiding absent support through compaction.</p>
<p>The pure CPU restriction function accepts the same <code>timestamps</code>, <code>trackOffsets</code> pair as the graph:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeTrajectoryRestrictionOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> restricted</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeTrajectoryRestrictionOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// planar metres</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// elapsed seconds</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  trackOffsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// observation row indices</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// time window, rectangle, no gap limit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>The returned interval endpoints use the
timestamp unit and output positions use the input position unit.</p>
<h2 id="exact-batched-similarity-search">Exact batched similarity search</h2>
<p>{/* lens:GPUTrackSimilaritySearch */}</p>
<p><a href="/luma-contributors/fn/track-similarity-search">View Track similarity search (graph)</a></p>
<p>The first candidate exactly matches the query. The second has endpoints ten units away and is
safely pruned before the existing DTW program runs. Captured lower bounds, distances, match flags
and status distinguish the evaluated zero distance from the pruned NaN distance. The contributor
also supports discrete Fréchet and normalized LCSS, with metric-specific admissible bounds.</p>
<h2 id="operation-forms">Operation forms</h2>
<p>These public classes take logical graph-value names in place of buffer views. Declare lengths
and capacities at construction. The graph compiler lowers the GPU stages directly.
The CPU classes use the corresponding input/output names. Their binary64 reference calculations
need not reproduce GPU rounding or bounded searches.</p>
<table>
<thead>
<tr>
<th>GPU operation</th>
<th>CPU operation</th>
<th>Inputs and status outputs</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUTrajectoryKalmanOperation</code></td>
<td><code>CPUTrajectoryKalmanOperation</code></td>
<td>Planar <code>float32x2</code> observations, track offsets, relative <code>float32</code> or signed Int64 <code>uint32x2</code> timestamps, and parameters. <code>rowCount</code> sizes the filtered and optional smoothed states/covariances. Per-observation <code>status</code> accompanies the estimates; bit <code>8</code> retains both filtered moments on a singular prediction or nonfinite backward correction, and the next backward step uses that fallback. <code>covarianceMode</code> selects isotropic or full covariance.</td>
</tr>
<tr>
<td><code>GPUTrajectoryRestrictionOperation</code></td>
<td><code>CPUTrajectoryRestrictionOperation</code></td>
<td>Planar positions, track offsets, relative <code>float32</code> or signed Int64 <code>uint32x2</code> timestamps, parameter vector, and optional track-pair columns/count. Word timestamps require a logical <code>timeOrigin</code> input containing at least two uint32 rows (low/high words); omit it for float32 time. Outputs retain per-interval <code>status</code> and per-track/pair <code>relationships</code>; optional compact outputs retain <code>compactStatus</code> and <code>compactSummary</code>.</td>
</tr>
<tr>
<td><code>GPUTrajectoryThinningOperation</code></td>
<td><code>CPUTrajectoryThinningOperation</code></td>
<td>Bind <code>output.status.candidateOverflow</code> to a one-row uint32 value for the bounded forward search. The pure CPU function returns the flag.</td>
</tr>
<tr>
<td><code>GPUTrajectoryStaypointsOperation</code></td>
<td><code>CPUTrajectoryStaypointsOperation</code></td>
<td>Bind <code>output.status.candidateOverflow</code> to a one-row uint32 value for the bounded staypoint search. The pure CPU function returns the flag.</td>
</tr>
<tr>
<td><code>GPUTrajectoryLocationsOperation</code></td>
<td><code>CPUTrajectoryLocationsOperation</code></td>
<td>Bind <code>output.status.iterationLimitReached</code> to a one-row uint32 value. Forward both <code>staypointStatus</code> loss flags when the input comes from Staypoints. The pure CPU function returns the iteration flag.</td>
</tr>
<tr>
<td><code>GPUMobilityIndicatorsOperation</code></td>
<td><code>CPUMobilityIndicatorsOperation</code></td>
<td>Timestamps and a counted staypoint table (tracks, centroids, start rows, durations and optional location IDs), with optional triplegs. Forward stay/tripleg overflow and the global location-iteration flag. Optional <code>output.status.excludedLocationCount</code> counts excluded sentinel or unsettled keys. The three entropies and home/work use only retained keys. Optional <code>output.status.candidateOverflow</code> reports supplied loss or bounded entropy work.</td>
</tr>
<tr>
<td><code>GPUModalSplitOperation</code></td>
<td><code>CPUModalSplitOperation</code></td>
<td>Positions, timestamps, track offsets and a counted tripleg table. Supply observed <code>modes</code> or <code>modeSpeedUpperBoundsFloat32</code> for prediction; outputs are <code>modalSplit</code> and optional <code>predictedModes</code>. There is no separate output status port: forward available tripleg loss flags; supplied tripleg loss makes all shares NaN.</td>
</tr>
<tr>
<td><code>GPUTrackSimilarityOperation</code></td>
<td><code>CPUTrackSimilarityOperation</code></td>
<td>Planar or longitude/latitude great-circle line positions/offsets, pair-index columns, optional <code>activePairCount</code> and Fréchet epsilon. Requested metric outputs have one row per <code>pairCount</code>; <code>pairStatus</code> distinguishes empty, invalid and capped results. Inactive pairs share the invalid bit with invalid indices: use <code>activePairCount</code> to identify the inactive suffix. The CPU honors an explicit <code>maximumFrechetVertexCount</code>; omitting it removes that CPU cap. This is the base distance operation, with the metrics of <code>GPUTrackSimilarity</code>.</td>
</tr>
</tbody>
</table>
<p>For example, this maps Kalman's input <code>positions</code> to the logical value <code>observations</code> and its
output <code>filteredState</code> to <code>filtered</code>. The graph supplies those values as vectors:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTrajectoryKalmanOperation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> kalman</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTrajectoryKalmanOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'observations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'observationTimes'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  trackOffsets: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'trackOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kalmanParameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    filteredState: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'filtered'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    filteredCovariance: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'filteredCovariance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'kalmanStatus'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>Each table's count and completeness flags describe its usable prefix. Preserve those flags when
connecting staypoints, locations and triplegs to mobility or modal aggregation; allocated capacity
alone does not describe the amount of valid input.</p>`};export{e as default};