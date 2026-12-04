var e={slug:`api/gpu-raster/acoustic-wave-field`,title:`Acoustic wave propagation`,html:`<h1 id="acoustic-wave-propagation">Acoustic wave propagation</h1>
<h2 id="gpuacousticwavefield"><code>GPUAcousticWaveField</code></h2>
<p>Use <code>GPUAcousticWaveField</code> from <code>@luma-contributors/analysis/raster-analysis</code> to model acoustic
transmission and reflection through a constant-density medium. It updates staggered face velocities
from adjacent pressure differences, then updates cell-center pressure from velocity divergence
and local sound speed. A quadratic sponge applies centered drag at the staggered sample locations.
With <code>spongeWidth: 0</code>, the outer faces reflect. The ports and stability rules below describe the
2D raster form. See <a href="#layered-acoustic-volumes">Layered acoustic volumes</a> for the 3D form.</p>
<p>Allocate and initialize the imported pressure, particle velocity and elapsed-step buffers.
Initialize all three to zero to start from rest. Add the contributor with <code>graph.add(contributor)</code>
and retain the buffers for the next submission. Keep the medium, time step and active geometry
consistent when continuing a simulation. Reinitialize the state before replaying an independent run.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout and behavior</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>soundSpeed</code></td>
<td>One float32 value per cell with optional uint32 validity. The band applies scale, offset and no-data. A missing or out-of-range calibrated speed at any open cell refuses the submission.</td>
</tr>
<tr>
<td><code>rigidWall</code></td>
<td>Optional uint32 per cell. Any nonzero value closes all faces touching that cell.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Three float32 rows for column Courant coefficient, row Courant coefficient and sponge width in cells. Pack them with <code>getGPUAcousticWaveFieldParameterValues(settings, grid, {spongeWidth, affine})</code> and upload them to a caller-owned <code>GPUParameterBuffer</code>. The active affine defaults to the reference affine.</td>
</tr>
<tr>
<td><code>output.pressure</code></td>
<td>Persistent float32 pressure at cell centers, updated in place.</td>
</tr>
<tr>
<td><code>output.peakPressure</code>, <code>output.validity</code></td>
<td>One float32 peak magnitude and one uint32 validity per cell. The peak spans initial pressure and accepted steps in this submission. A rigid cell has zero validity and a NaN peak.</td>
</tr>
<tr>
<td><code>state.particleVelocity</code></td>
<td>One float32x2 per cell on the positive-column and positive-row faces at a half step before the pressure time. Values are physical particle velocity multiplied by reference impedance (constant density times maximum sound speed). Committed steps write zero on closed faces.</td>
</tr>
<tr>
<td><code>state.elapsedStepCount</code></td>
<td>One uint32 value, incremented only when a step commits.</td>
</tr>
<tr>
<td><code>sources</code></td>
<td>Distinct open cells and a float32 waveform table. The value at <code>elapsedStepCount * sourceCount + sourceIndex</code> is added to pressure in that step. A source is silent after <code>sampleCount</code> steps. Use <code>createGPURickerWavelet</code> to generate a waveform and interleave the samples for multiple sources.</td>
</tr>
<tr>
<td><code>output.receivers</code></td>
<td>Ordered cells and a float32 buffer of at least <code>max(1, stepCount * receiverCount)</code> values. The pressure after a committed step, including source increments, is stored at <code>step * receiverCount + receiverIndex</code>. Rigid cells yield NaN. The buffer tail stays untouched.</td>
</tr>
</tbody>
</table>
<p>Locations use zero-based column and row indices. The affine governs raster order and the two
axis lengths. Use planar linear units, sound speed in affine distance units per second and
time in seconds. Allocate distinct buffers for writable ports. An active affine can increase
the reference spacings while keeping them within the wavelength resolution bound.</p>
<h3 id="stability-and-limits">Stability and limits</h3>
<p>Construction checks the CFL condition <code>maximumSoundSpeed * timeStep * hypot(1 / columnSpacing, 1 / rowSpacing) &#x3C;= 1</code>.
It requires at least 16 cells per shortest modeled wavelength on each axis. Set <code>maximumFrequency</code>
to include the useful upper band of a source waveform. A Ricker wavelet's peak frequency lies
below that band. Cumulative elapsed steps are limited by the smaller of 16,777,216 and
<code>floor(maximumPropagationWavelengths / (maximumFrequency * timeStep))</code>. In 2D the default and
maximum value of <code>maximumPropagationWavelengths</code> is 16 periods at <code>maximumFrequency</code>.</p>
<p>A submission accepts up to 16,777,216 cells, 1,024 requested time steps, 256 source locations,
256 receiver locations and 33,554,432 source waveform values. Storage bindings also follow
device limits. The declared speed interval lies within <code>[2^-32, 2^32]</code> with a minimum-to-maximum
ratio of at least <code>2^-16</code>. Pressure, impedance-scaled velocity and source increments are bounded
in magnitude by <code>2^100</code>. The sponge can extend up to half the shorter grid dimension.</p>
<h3 id="submission-status">Submission status</h3>
<p>Each status view stores one uint32. Invalid initial inputs clear the output validity and leave
persistent state untouched. A failed trial preserves the last committed pressure, velocity,
peak, cursor and receiver prefix.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>stepCount</code></td>
<td>Number of committed steps in this submission.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Counts rejected open cells, source locations on walls, a malformed frame packet and a cursor beyond the effective limit.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when validation passes and all requested steps commit, including a valid zero-step submission.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One when a usable discretized result exists, including a committed prefix after early termination.</td>
</tr>
<tr>
<td><code>propagationLimitReached</code>, <code>cursorLimitReached</code></td>
<td>The corresponding limit prevented a requested step. Both can be one when the budgets coincide.</td>
</tr>
<tr>
<td><code>numericalFailure</code></td>
<td>A numerical trial was rejected, for example due to an invalid waveform sample.</td>
</tr>
</tbody>
</table>
<h3 id="layered-acoustic-volumes">Layered acoustic volumes</h3>
<p>Use <code>GPUAcousticWaveVolumeProps</code> with <code>GPUAcousticWaveField</code>. Provide an orthogonal horizontal
reference <code>grid</code> and <code>volume: {depth, layerSpacing}</code>. Every layer shares the horizontal affine.
<code>depth</code> is the positive layer count, and <code>layerSpacing</code> uses the same linear units as the affine.
Pack one row per voxel for sound speed, optional speed validity, rigid walls, pressure, peak,
output validity and particle velocity. Zero-based voxel locations use <code>{column, row, layer}</code> with
flat index <code>(layer * grid.height + row) * grid.width + column</code>. Velocity uses <code>float32x3</code> rows
for the positive column, row and layer faces, in that order. Each component is scaled by
reference impedance, the constant density times <code>maximumSoundSpeed</code>. Source locations must be
distinct. Receiver locations can repeat and use the same step-major history layout as in 2D.</p>
<p>Fill the caller-owned parameter buffer with
<code>getGPUAcousticWaveVolumeParameterValues(settings, grid, volume, frame)</code>. Its four float32 rows
hold column Courant, row Courant, sponge width in cells and layer Courant, in that order. The
optional <code>frame.affine</code> and <code>frame.layerSpacing</code> default to their reference values. Active
spacings can increase while retaining at least 16 cells per shortest declared wavelength on each
axis. For reference and active geometry, the requested maximum speed must satisfy
<code>maximumSoundSpeed * timeStep * hypot(1 / columnSpacing, 1 / rowSpacing, 1 / layerSpacing) &#x3C;= 1</code>.
The norm of the three packed float32 Courant coefficients must also be at most one. A positive
integer sponge width applies quadratic centered drag on all six faces, up to half the smallest
axis extent rounded down. The outer walls still reflect any residual wave that reaches them. A
width of zero selects rigid reflecting faces without sponge drag.</p>
<p>The volume cap is <code>GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_CELL_COUNT</code> (<code>2^23</code> voxels). Both forms accept
up to 1,024 steps per submission, 256 sources, 256 receivers and <code>2^25</code> waveform values. The
absolute elapsed-step cap is <code>2^24</code>. Device storage-binding limits also apply. When sound speed
requires the radius-zero calibration pass, both <code>grid.width</code> and <code>grid.height * volume.depth</code>
must fit the device's per-axis dispatch limit in eight-cell tiles. This pass applies when speed
validity is omitted or the band has scale, offset or no-data metadata.</p>
<p>In 3D <code>maximumPropagationWavelengths</code> bounds cumulative travel at the fastest admitted speed in
units of the shortest modeled wavelength. Its default and maximum are 16. The effective cursor
limit is the smaller of <code>2^24</code> and
<code>floor(maximumPropagationWavelengths * (cMin / cMax) / (maximumFrequency * timeStep))</code>.
Use the smaller of the requested and packed minimum speeds for <code>cMin</code> and the larger of the
requested and packed maximum speeds for <code>cMax</code> in this calculation.</p>
<p><code>GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE</code> (<code>2^40</code>) bounds the magnitudes of pressure,
impedance-scaled velocity and source increments in 3D. An invalid starting value in an open
voxel contributes to <code>status.invalidCount</code>. A rejected trial sets <code>status.numericalFailure</code> and
preserves the last committed state and receiver prefix. Use <code>status.stepCount</code> to read the prefix
and <code>status.complete</code> to check whether all requested steps committed. Small flux residuals can
round away within the amplitude cap. The numerical approximation also has dispersion and
residual boundary reflections. The caller supplies the sound-speed band and pressure waveform.</p>
<p>{/* lens:GPUAcousticWaveField */}</p>
<p>{/* parameters: GPUAcousticWaveField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuacousticwavefield-parameters"><code>GPUAcousticWaveField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUAcousticWaveField</code>.</p>
<ul>
<li>Packer: <code>getGPUAcousticWaveFieldParameterValues(settings, grid, frame)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>frame</code> (<code>GPUAcousticWaveFieldFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAcousticWaveFieldParameterValues</code>:</p>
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
<td>Fixed simulation interval in seconds.</td>
</tr>
<tr>
<td><code>minimumSoundSpeed</code></td>
<td><code>number</code></td>
<td>Minimum calibrated speed in native affine distance units per second.</td>
</tr>
<tr>
<td><code>maximumSoundSpeed</code></td>
<td><code>number</code></td>
<td>Maximum calibrated speed in native affine distance units per second.</td>
</tr>
<tr>
<td><code>maximumFrequency</code></td>
<td><code>number</code></td>
<td>Highest modeled frequency in Hz. Include the useful upper band of each source waveform.</td>
</tr>
<tr>
<td><code>maximumPropagationWavelengths</code> (optional)</td>
<td><code>number</code></td>
<td>Defaults to 16. For a volume this bounds maximum travel in shortest modeled wavelengths. For a 2D raster this bounds elapsed simulation time × maximumFrequency.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};