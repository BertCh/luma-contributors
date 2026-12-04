var e={slug:`api/gpu-spatial-analysis/finite-size-lyapunov`,title:`Finite-size Lyapunov exponent`,html:`<h1 id="finite-size-lyapunov-exponent">Finite-size Lyapunov exponent</h1>
<h2 id="gpufinitesizelyapunovexponent"><code>GPUFiniteSizeLyapunovExponent</code></h2>
<p>Trace one central particle and four cardinal neighbours from each planar seed. The neighbours
start at distance <code>initialSeparation</code>. The first neighbour to reach
<code>separationRatio * initialSeparation</code> from the central particle sets the passage time <code>tau</code>.
The exponent is <code>ln(separationRatio) / tau</code> in inverse field time units. The estimator follows
Equation 1 of the original study. The executed double-gyre fixture uses a steady velocity field
from Equations 71–76 of the double-gyre study.
<a href="https://doi.org/10.1029/2004GL020328">d’Ovidio et al. (2004)</a> ·
<a href="https://www.cds.caltech.edu/~marsden/bib/2005/19-ShLeMa2005/ShLeMa2005.pdf">Shadden, Lekien and Marsden (2005)</a></p>
<p>Supply packed <code>float32x2</code> seeds and row-major, cell-centred velocities. Allocate caller-owned packed
<code>output.fsle</code> (<code>float32</code>) and <code>output.status</code> (<code>uint32</code>) with one row per seed. Add the producer with
<code>graph.add(new GPUFiniteSizeLyapunovExponent(props))</code>. Write the settings packed by
<code>getGPUFiniteSizeLyapunovExponentParameterValues(settings)</code> into a <code>GPUParameterBuffer</code> and import
its view as <code>parameters</code>. Seeds, velocities, validity and parameters can change on replay.
Each submission overwrites both outputs. A zero-row seed view declares zero commands.</p>
<p>Use the same local planar frame for the seeds and the signed, axis-aligned field placement.
The packer subtracts an optional <code>localOrigin</code> from the placement before float32 rounding.
Apply the same subtraction to the seeds before upload. The placement origin is an outer corner.
A negative cell height places row zero at the upper edge, and the velocity components keep their
physical signs. Zero in an optional packed <code>validityStart</code> or <code>validityEnd</code> view marks a missing
cell. A nonfinite component also marks a cell missing. All four cells in each sampled bilinear
footprint must be usable, including corners with zero interpolation weight.</p>
<p>With one snapshot the flow is steady. With two snapshots, both must cover the swept footprints.
Velocities interpolate linearly until <code>snapshotDuration</code> and then hold the end value. A
float32-relative temporal context can declare the time unit, which must agree with the durations
and velocity denominator.</p>
<p>Midpoint RK2 advances neighbour offsets using stage velocity differences. The nominal time steps
span <code>timeBudget</code> and split at <code>snapshotDuration</code> when it lies within a step. The two RK2 stages
define a quadratic trajectory for each actual step. The kernel searches it in time order and
checks the swept bilinear footprints. A measured passage has a bracket at most <code>2^-17</code> of its
elapsed time in float32 arithmetic, and the bracket excludes domain exit. Increase <code>maximumSteps</code>
to reduce the nominal step duration and better resolve the flow.</p>
<table>
<thead>
<tr>
<th>Terminal status</th>
<th align="right">Value</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>reached</code></td>
<td align="right">1</td>
<td>A valid threshold crossing was measured.</td>
</tr>
<tr>
<td><code>timeLimitReached</code></td>
<td align="right">2</td>
<td>The cluster stayed valid through its budget without a detected crossing. Zero budget checks the release footprint.</td>
</tr>
<tr>
<td><code>leftDomain</code></td>
<td align="right">4</td>
<td>A seed is nonfinite, or a cluster member crossed outside the raster or touched a missing footprint before passage.</td>
</tr>
<tr>
<td><code>invalidParameters</code></td>
<td align="right">8</td>
<td>The packed settings are unusable for this graph.</td>
</tr>
<tr>
<td><code>numericalFailure</code></td>
<td align="right">16</td>
<td>The kernel could not resolve the initial cluster, certify the first event within its bounds, or publish a finite positive exponent.</td>
</tr>
</tbody>
</table>
<p><code>output.fsle</code> contains NaN for every terminal status except <code>reached</code>. The terminal codes are
exported as <code>GPU_FINITE_SIZE_LYAPUNOV_STATUS</code>.</p>
<p>Each field axis allows 1–65,535 cells. Each velocity snapshot and the seed view can hold up to
16,777,216 rows, subject to device binding limits. <code>maximumSteps</code> allows 1–2,048 nominal time
steps. Each nominal step allows 32 midpoint trials, and each accepted trial can search up to 256
event intervals with space for 64 pending endpoints. Each swept box checks at most 8 × 8 corners
per particle, with wider boxes subdivided. The operator uses one command node for nonempty seeds
and keeps its scratch storage local to each invocation.</p>
<p>{/* lens:GPUFiniteSizeLyapunovExponent */}</p>
<p>{/* parameters: GPUFiniteSizeLyapunovExponent generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpufinitesizelyapunovexponent-parameters"><code>GPUFiniteSizeLyapunovExponent</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFiniteSizeLyapunovExponent</code>.</p>
<ul>
<li>Packer: <code>getGPUFiniteSizeLyapunovExponentParameterValues(settings)</code>, writes <code>GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFiniteSizeLyapunovExponentParameterValues</code>:</p>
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
<td>Signed, axis-aligned raster placement. Each sample sits at origin + (index + 0.5) * cellSize.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Subtract this planar origin in float64 from both field placement and seeds before packing.</td>
</tr>
<tr>
<td><code>initialSeparation</code></td>
<td><code>number</code></td>
<td>Initial distance from the seed to each of its four cardinal neighbours, in planar units.</td>
</tr>
<tr>
<td><code>separationRatio</code></td>
<td><code>number</code></td>
<td>Target distance divided by initial distance. Must remain greater than 1 in float32.</td>
</tr>
<tr>
<td><code>timeBudget</code></td>
<td><code>number</code></td>
<td>Nonnegative elapsed time after release in the field's time units.</td>
</tr>
<tr>
<td><code>snapshotDuration</code> (optional)</td>
<td><code>number</code></td>
<td>Elapsed time of velocitiesEnd. Required and positive when that snapshot is bound.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};