var e={slug:`api/gpu-raster/terrain-wind`,title:`Terrain wind projection`,html:`<h1 id="terrain-wind-projection">Terrain wind projection</h1>
<h2 id="gpurasterterrainwind"><code>GPURasterTerrainWind</code></h2>
<p>Import <code>GPURasterTerrainWind</code> from <code>@luma-contributors/analysis/raster-analysis</code>. It computes a
two-dimensional, constant-density, depth-integrated wind field for a flat upper surface.
Supply a complete orthogonal planar grid in ground metres, a packed <code>float32</code> elevation band,
and one packed <code>float32x2</code> ambient world x/y velocity in m/s per cell. Both axes are periodic.
<code>cellSizeMode</code> defaults to <code>'uniform'</code>. Axis spacings may differ.</p>
<p>An omitted CRS declares a local metre grid. A supplied authority must resolve to metres or
come with metric WKT or PROJJSON describing the affine. Calibrate the DEM with the band's
scale and offset. Its optional validity mask rejects zero words, and the optional no-data
sentinel compares raw samples before calibration. The upper surface elevation is in metres
in the same vertical datum as the calibrated DEM.</p>
<p>Pack <code>upperSurfaceElevation</code> with <code>getGPURasterTerrainWindParameterValues</code> into a one-row
<code>float32</code> <code>GPUParameterBuffer</code>. The affine, shape, band calibration and view layouts are fixed at
construction. DEM, mask, ambient velocity and the parameter word may change on each submission.</p>
<h3 id="periodic-projection">Periodic projection</h3>
<p>Subtract the calibrated elevation from the upper surface to obtain layer depth. Multiply depth
by the ambient velocity components along the affine axes, then average adjacent cell fluxes
at their shared face. Compute discrete divergence from outgoing minus incoming face fluxes
divided by their respective axis spacings.</p>
<p>The forward cell-to-face potential gradient and backward face-to-cell divergence compose to
the five-point Laplacian. Pass negative divergence to
<a href="/luma-contributors/docs/api/gpu-raster/spectral-poisson"><code>GPURasterSpectralPoisson</code></a> with zero screening and subtract the
resulting face gradient from the provisional flux. The solver uses luma.gl's published FFT.
Reconstruct centered velocity by averaging opposing corrected face fluxes, dividing by local
depth and rotating back into world x/y.</p>
<h3 id="outputs-and-tracer-handoff">Outputs and tracer handoff</h3>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.depth</code></td>
<td><code>width × height</code> packed <code>float32</code> thicknesses in metres.</td>
</tr>
<tr>
<td><code>output.velocity</code></td>
<td><code>width × height</code> packed <code>float32x2</code> world x/y velocities in m/s.</td>
</tr>
<tr>
<td><code>output.faceDischargeX</code></td>
<td><code>(width + 1) × height</code> row-major <code>float32</code> discharges, positive toward increasing column.</td>
</tr>
<tr>
<td><code>output.faceDischargeY</code></td>
<td><code>width × (height + 1)</code> row-major <code>float32</code> discharges, positive toward increasing row.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td><code>width × height</code> packed <code>uint32</code> words, all one when the frame completes and all zero otherwise.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>One <code>uint32</code> word each for <code>complete</code> and <code>invalidCount</code>.</td>
</tr>
</tbody>
</table>
<p>Discharges multiply the depth-integrated flux by the transverse face width, giving m³/s at
unit density. Both copies of each periodic seam hold the same discharge. For conservative
<a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gpurastertracertransport">tracer transport</a>, use the
discharge views directly, wrap <code>depth</code> and <code>validity</code> as the tracer depth band, and select
<code>boundary: 'periodic'</code> on the same uniform grid. The tracer shares the column-zero and row-zero
discharges across the seams and wraps advection and diffusion. Check both producers'
<code>status.complete</code> words before consuming the result.</p>
<h3 id="limits-and-completeness">Limits and completeness</h3>
<p>Both axis lengths must be powers of two from 2 through 2048, subject to device limits. Each axis
spacing must be in [2^-20, 2^20] m. Depth must be in [2^-30, 2^30] m. The absolute bound of 2^30
applies to raw elevation, elevation scale and offset, upper surface elevation and each ambient
velocity component. The potential must be within ±2^70 m³/s. The spectral solver can refuse
unsupported dynamic range, including a spread above 174 binary exponent steps among the
nonzero components of either FFT input, or a nonconstant-mode divisor ratio above 2^22.
Publication requires eight storage-buffer bindings per shader stage.</p>
<p>Completion requires finite results and a local residual check on the rounded face discharges.
Divide absolute net outward discharge by cell ground area. The tolerance is 1e-6 m/s plus
2^-16 times the larger of the provisional and corrected local sums of absolute face discharges
per unit ground area.</p>
<p><code>status.invalidCount</code> counts rejected input cells once each. An invalid input, unsuccessful
solve, out-of-range projection or excessive residual clears <code>complete</code> and the entire validity
raster and writes NaN to depth, velocity and discharges. A solve or projection failure can leave
<code>invalidCount</code> at zero. All views have exact logical row counts. The writable views use distinct
backing buffers disjoint from the inputs. The contributor publishes status on the GPU.</p>
<p>Headless specs include a manufactured gradient, uniform flow over flat terrain, a binary64
dense reference solve, and a tracer pulse that crosses a periodic seam. WindNinja comparison
and vertically resolved terrain winds remain open.</p>
<p>{/* lens:GPURasterTerrainWind */}</p>
<p>{/* parameters: GPURasterTerrainWind generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterterrainwind-parameters"><code>GPURasterTerrainWind</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterTerrainWind</code>.</p>
<ul>
<li>Packer: <code>getGPURasterTerrainWindParameterValues(settings)</code>, writes <code>GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterTerrainWindParameterValues</code>:</p>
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
<td><code>upperSurfaceElevation</code></td>
<td><code>number</code></td>
<td>Constant upper surface in metres in the DEM's vertical datum.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};