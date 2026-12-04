var e={slug:`api/gpu-raster/wave-refraction`,title:`Wave refraction and breaking`,html:`<h1 id="wave-refraction-and-breaking">Wave refraction and breaking</h1>
<p>Four contributors from <code>@luma-contributors/analysis/raster-analysis</code> turn an offshore sea state
and a bed elevation raster into nearshore wave fields. <code>GPUWaveRefraction</code> carries one wave train
from the open boundary to the shore. <code>GPUWaveBreaking</code> adds the trains and limits their height by
depth. <code>GPUSurfZoneMetrics</code> describes how they break. <code>GPUWaveKinematicBathymetry</code> inverts the
problem: it estimates the depth from the observed motion of the waves.
Both are stationary and phase-averaged: they describe wave energy and direction, not the surface
of individual waves.</p>
<h2 id="gpuwaverefraction"><code>GPUWaveRefraction</code></h2>
<p>{/* lens:GPUWaveRefraction */}</p>
<p>Rays (wave orthogonals) start on the open boundary and turn toward lower phase speed:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span>dx/ds = d,   dd/ds = -((grad c . n) / c) n</span></span></code></pre>
<p>Here <code>d</code> is the unit direction, <code>n</code> its normal, and <code>c</code> the phase speed of linear wave theory for
the local depth, from <code>omega^2 = g k tanh(k h)</code>. The energy flux between two neighbouring rays is
conserved. Each ray step distributes flux to the four nearest cells with bilinear weights.
The local group speed converts each period's flux into energy. Crossing rays add their energy,
which stays finite at caustics at the resolution of the grid. Direction bins follow a <code>cos^2s</code>
distribution about the mean direction. Period bins use their own phase and group speeds, so a
shoal can focus different parts of a train's spectrum in different places.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout and behavior</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>elevation</code></td>
<td>Bed elevation in metres, positive up, one float32 per cell in a buffer band with identity calibration. Validity zero or NaN marks a cell without data, which is treated as dry.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>GPU_WAVE_REFRACTION_PARAMETER_LENGTH</code> (92) float32 values from <code>getGPUWaveRefractionParameterValues(settings, grid)</code>. The single-period uniform launch also accepts the original 56-value view.</td>
</tr>
<tr>
<td><code>boundary.energyRatio</code>, <code>boundary.directionFromDegrees</code></td>
<td>Optional packed float32 views with one word per perimeter cell in each view. Energy is relative to the train's reference energy. Direction is where the waves come from in degrees clockwise from grid north, the convention used by forecasts and buoys.</td>
</tr>
<tr>
<td><code>output.energyRatio</code></td>
<td>float32 per cell. Local energy over the train's reference energy (the square of the height ratio). Zero on dry cells and where no ray arrives.</td>
</tr>
<tr>
<td><code>output.direction</code></td>
<td>Optional float32x2 per cell: energy-weighted mean of the unit directions of travel, in grid axes <code>[column, row]</code>. Its length is the directional concentration: one where all the energy travels one way, shorter where rays of different directions meet. Zero where no ray arrives.</td>
</tr>
<tr>
<td><code>output.rayDensity</code></td>
<td>Optional float32 per cell. Geometric ray density, weighted by the direction and period bins and projected edge spacing, independent of boundary height and shoaling.</td>
</tr>
<tr>
<td><code>output.boundaryShare</code></td>
<td>Optional float32 per cell: share of the energy, 0 to 1, that entered through boundary cells shallower than <code>deepWaterDepth</code>.</td>
</tr>
<tr>
<td><code>output.arrivalTime</code></td>
<td>Optional float32 per cell. The earliest crest travel time in seconds for the direction bin nearest the mean and the period bin nearest the spectral peak. The uniform launch times a plane wave from the first grid corner it reaches. A varying boundary starts each ray's clock at entry. NaN on dry or unreached cells.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>uint32 per cell: one where the depth exceeds <code>minimumDepth</code>.</td>
</tr>
<tr>
<td><code>output.status.converged</code>, <code>output.status.iterationLimitReached</code></td>
<td>Optional uint32 each. <code>iterationLimitReached</code> is one when any ray used its whole step capacity, and <code>converged</code> is one when none did. The fields hold what the rays deposited either way.</td>
</tr>
<tr>
<td><code>output.status.overflow</code></td>
<td>Optional uint32. For extended routes, one when the energy-to-density cap is exceeded beyond the float32 roundoff allowance.</td>
</tr>
<tr>
<td><code>output.status.inputIncomplete</code></td>
<td>Optional uint32. One when a varying-boundary or multi-period solve receives packed counts that disagree with the compiled counts. That frame publishes an invalid raster with zero energy, density and direction, NaN arrivals and <code>converged = 0</code>.</td>
</tr>
</tbody>
</table>
<p>The grid must be axis aligned with square cells in metres and columns advancing east. Only
uniform cell sizes are supported. On a Web Mercator tile grid, pass the ground cell size at the
latitude of the area; Mercator is conformal, so directions are preserved.
When the CRS identifies horizontal units they must be Cartesian metres. For compound CRS
definitions the solver checks the horizontal component. For bound CRS definitions it checks
the source. Explicit height axes may use a different unit. A recognised CRS must supply a
horizontal component. Opaque or absent metadata leaves the metre coordinate contract with the caller.</p>
<p>Compile-time props are the grid dimensions, <code>raysPerCell</code> (1 to 8, default 2), <code>directionBinCount</code>
(1 to 16, default 1), <code>periodBinCount</code> (1 to <code>GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS</code>, 8,
default 1), <code>maximumSteps</code> (default <code>4 * (width + height)</code>, at most 65,536), boundary presence
and the optional outputs. Match both bin counts in the settings to the compiled props. Parameter
and boundary values can be rewritten between encodings of the same compiled graph. The
multi-period medium uses four float32 values per cell per period, so the storage binding limit
can constrain the grid size.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUWaveRefractionParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUWaveRefraction,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterMetadata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> energyRatio</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">120</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  period: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">14</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  directionFromDegrees: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">285</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spreadingExponent: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  directionBinCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  directionWeighting: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'integrated'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  periodBinCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'wave-refraction-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_WAVE_REFRACTION_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUWaveRefractionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(settings, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUWaveRefraction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directionBinCount: settings.directionBinCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    periodBinCount: settings.periodBinCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {energyRatio, validity}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Later, for another tide or swell:</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUWaveRefractionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">settings, waterLevel: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p>See the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation walkthrough</a> for device creation,
submission, readback and cleanup.</p>
<h3 id="direction-bins">Direction bins</h3>
<p><code>getWaveDirectionBins(spreadingExponent, binCount, directionWeighting?)</code> returns bin-centre
offsets in radians and their normalised weights. Both weighting modes cover 2.5 standard
deviations on either side of the mean, up to a quarter turn. The default <code>'centre'</code> samples
the directional density at each centre. Set <code>directionWeighting: 'integrated'</code> to assign each
bin the integral of that density over its angular width. The packer uses eight-point
Gauss–Legendre quadrature for the smooth <code>cos^2s</code> profile, with a fixed number of evaluations
per bin. It writes the weights into the existing parameter slots, so the weighting can change
between solves on the same compiled graph.</p>
<p>Use 11 to 15 direction bins for spreading exponents above 20. At an exponent of 30 this
gives bins about 5–7° wide, roughly one third of the narrow end of the 20–40° swell shadow
transitions measured at Waimea Bay. The 3–4° wind-sea transition can still be narrower than a
bin. At seven bins and three rays per cell, individual energy ratios near shelf caustics
varied by about 0.05, with some cases reaching 0.09. Where the single-cell value matters,
report the interval between results at 11 and 15 bins as a measure of sensitivity to sampling.</p>
<h3 id="period-spectrum">Period spectrum</h3>
<p><code>getWavePeriodBins(period, binCount, peakEnhancement?, frequencyRange?)</code> returns angular
frequencies in radians per second and their energy weights. It samples the midpoints of
equal-width frequency bins and normalises the weights to sum to one. With multiple bins,
<code>period</code> is the peak period. The default band covers 0.7 to 1.5 times the peak frequency, holding
about 85% of standard JONSWAP energy and 78% of Pierson–Moskowitz energy before normalisation.
Choose a narrower band to concentrate the frequencies around the peak, or adjust
<code>peakEnhancement</code> between 1 and 10 to change the weight near the peak. The default
<code>deepWaterDepth</code> uses the wavelength of the period supplied in settings. With one period
bin, its frequency is exactly the supplied period's frequency.
The packer accepts the float32 angular frequency band from <code>1e-4</code> through <code>1e4</code> radians
per second for the peak and every sampled bin. This corresponds to about 0.628 ms to 17.45 h
for a single period. With eight bins over the default range, the longest peak period is
about 13.09 h. The solver models wind waves and swell. Tidal periods are outside its scope.
If two period bins are equally close to the peak, crest arrival uses the lower-frequency bin.</p>
<h3 id="open-boundary-and-nested-grids">Open boundary and nested grids</h3>
<p>The default launch spaces rays evenly across a uniform sea. With <code>boundary</code> supplied, use
<code>getWaveBoundaryCellIndices(grid)</code> to allocate both views and map each slot to a row-major raster
cell. The <code>2 * (width + height) - 4</code> slots run along the first row toward increasing columns,
down the last column, back along the last row and up the first column, starting at cell
<code>(0, 0)</code>. Each corner supplies both adjoining edges.</p>
<p>Each edge cell has <code>raysPerCell</code> evenly spaced starts per direction and period pair. Each ray
uses the cell's bearing plus the direction-bin offset. The flux at launch is proportional to
the local group speed, the supplied relative energy, and the edge spacing projected across
the travel direction by the inward cosine. Rays with an inward cosine of at most <code>1e-6</code>
contribute no inflow at that edge. Cells with non-positive or non-finite energy or a non-finite bearing launch
nothing. To supply a boundary height <code>H</code>, write <code>(H / Href)²</code> and give <code>Href</code> to
<code>GPUWaveBreaking</code> for that train. A uniform sea is expressible in the two views. On the CPU
flat-bed and shoal fixtures, the edge launch differs from the uniform front by less than 1%
and 7.5%, respectively, relative to unit incoming energy or the local uniform-front
prediction when larger. These tolerances cover the different subcell sampling of the same
front, with stronger differences around the shoal's focus.</p>
<p><code>sampleWaveBoundaryFromParent({grid, energyRatio, direction, validity?}, childGrid)</code> returns
the two float32 arrays for a child boundary. Supply the parent's packed <code>energyRatio</code> and
float32x2 <code>direction</code> readbacks. The helper bilinearly samples energy and the directional
moments (energy times the mean travel vector) at each child perimeter cell centre and converts
the sampled direction to a from-bearing. Dry cells and cells with non-finite energy or
direction contribute zero. A finite zero moment still contributes energy. A sampled moment
no larger than <code>2^-20</code> times the sampled energy plus up to two legacy fixed-point units
(<code>2^-29</code>) yields zero boundary energy. The fixed-point allowance is capped at <code>1/1024</code>
of sampled energy so weak, coherent waves keep their bearing.
The two metre grids must share the CRS and axis orientation. If both CRS fields are omitted,
the helper assumes a shared local metre frame. The entire child pixel footprint must be inside
the parent. The helper rejects grids when estimated float64 coordinate uncertainty is greater
than 1/64 of the smaller cell on either axis. Samples in an outer half-cell of the parent use
its nearest cell centre. The same
arrays can go directly to <code>computeWaveRefractionOnCPU</code> or be uploaded to the two GPU views for
the next solve.</p>
<h3 id="model-limits">Model limits</h3>
<ul>
<li>The model omits diffraction, reflection, wave-current interaction, wind input, bottom
friction and breaking. The sharpness of a geometric shadow depends on refraction over the bed.</li>
<li>A uniform boundary assumes offshore wave direction even at shallow edge cells. A high
<code>boundaryShare</code> identifies cells where that assumption matters. A varying boundary can carry
the energy and direction already refracted by a parent grid.</li>
<li>The solver traces rays until they exit or run aground. Edge coverage depends on the incoming
directions and the launch spacing.</li>
<li><code>arrivalTime</code> is the travel time of a crest, which moves at the phase speed. The energy of a
newly arriving swell moves at the group speed and takes up to twice as long. Behind a caustic
two sheets of the front overlap and the later one is not reported.</li>
<li>With multiple periods or a varying boundary, a ray stops at the first crossing of
<code>minimumDepth</code>. A footprint with four wet corners is fully wet. In other footprints,
the solver checks the quadratic depth along the ray. It takes the deep-water limit before
a large relative-depth product. Spectral uniform-front rays check depth at the physical
entrance. At a grazing face where a small inset rounds away, the first step starts on the
face and tracks normal displacement locally.
The legacy single-period uniform route checks depth at endpoints and cell-centre lines.
That route can step across a dry pocket within a bilinear footprint, and float32 can lose
uniform inflow at a far face or near a tangent. <code>minimumDepth</code> is at least 0.05 m.</li>
<li><code>stepSize</code> is at most one cell and at least the longer grid side over 131072, so that a step
still moves a float32 grid coordinate at the far edge.</li>
<li>The bed is sampled bilinearly, so the speed gradient is only as smooth as the elevation raster.
Smooth a noisy bathymetry first.</li>
</ul>
<p>The legacy route uses 64-bit integer accumulation with 30 fractional bits. With several
periods or a varying boundary, accumulation uses 96 bits with 48 fractional bits for energy,
both direction moments, geometric density and shallow-boundary energy. The extended grid
side is limited to 131,072 cells. Even if all steps revisit the same cell, normalised bin
weights give a geometric density bound of <code>2^35</code> and an energy bound of <code>2^45</code>, with
headroom for rounding. The physical energy-to-density cap is 1024, independent of the step
budget. Read <code>output.status.overflow</code> to detect clipping beyond float32 roundoff at the cap.
Individual shares below half a fixed-point unit round to zero. Quantisation loss does not set
<code>output.status.overflow</code>. A deposit whose footprint reaches past the grid edge gives that part
to the edge cell. A step that leaves the grid deposits only the part inside. One invocation
traces one ray with at most <code>maximumSteps</code> steps.</p>
<p><strong>Whole-sea resolution.</strong> On a flat, deep bed with a normally incident uniform boundary sea,
no corner deposit can exceed the incoming relative energy times <code>stepSize</code> times the largest
direction and period weights divided by <code>raysPerCell</code>. A sea below <code>2^-49</code> divided by that
coefficient rounds to zero in every deposit. For eight default period bins, sixteen equally
weighted coincident directions, eight rays per cell and a 1/16384-cell step, this lower bound
is about <code>1.24e-8</code> relative energy. The practical threshold can be higher because of bilinear
weights and oblique incidence. Changes in group speed can also change the receiving energy.
The CPU twin does not quantise individual deposits.</p>
<p><code>computeWaveRefractionOnCPU</code> uses the same settings and boundary arrays and integrates in
float64. The Node specs check Snell's law, flux conservation, the frequency spectrum and nested
boundaries. The GPU specs compare beach, shoal and headland runs with the CPU reference.</p>
<h3 id="waimea-bay-validation">Waimea Bay validation</h3>
<p>On the 512 × 512 Waimea Bay grid, GPU and CPU energy ratios agreed within <code>2e-4</code> at the
buoy across 12 trains. Grid-wide RMS differences were at most <code>1e-3</code> and validity matched in
every cell. Energy-ratio differences above the <code>5e-3</code> comparison tolerance occurred on the
shallow shelf.</p>
<p>At the buoy, about 15 km from Kahuku Point, the swell shadow widened to 20–40° through
refraction over the shelf. The corresponding Fresnel zone spans only a few degrees. A
half-plane estimate suggested that the omitted diffraction could add at most about 0.01
to the energy ratio in this case. Grid padding shifted buoy energy ratios by about 0.05 or
less in the ordinary comparisons. The one larger shift coincided with an artificial shelf
ridge created by replicating the eastern edge.</p>
<p>{/* parameters: GPUWaveRefraction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuwaverefraction-parameters"><code>GPUWaveRefraction</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWaveRefraction</code>.</p>
<ul>
<li>Packer: <code>getGPUWaveRefractionParameterValues(settings, grid)</code>, writes <code>GPU_WAVE_REFRACTION_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWaveRefractionParameterValues</code>:</p>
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
<td><code>period</code></td>
<td><code>number</code></td>
<td>Wave period in seconds. With multiple period bins this is the spectral peak period.</td>
</tr>
<tr>
<td><code>directionFromDegrees</code></td>
<td><code>number</code></td>
<td>Direction the waves come from on a uniform open boundary, in degrees clockwise from grid north (the convention of wave forecasts and buoys). Grid north is the direction of decreasing rows when the grid's rows advance south, and of increasing rows otherwise.</td>
</tr>
<tr>
<td><code>spreadingExponent</code> (optional)</td>
<td><code>number</code></td>
<td>Exponent <code>s</code> of a <code>cos^2s</code> directional distribution about the mean direction. Omit it for a single direction. Long swell is narrow (25 to 75) and wind sea is broad (about 5).</td>
</tr>
<tr>
<td><code>directionBinCount</code> (optional)</td>
<td><code>number</code></td>
<td>Must equal the contributor's compiled <code>directionBinCount</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>directionWeighting</code> (optional)</td>
<td><code>'centre' | 'integrated'</code></td>
<td>Weights from the bin centre or its integrated energy. Defaults to <code>'centre'</code>.</td>
</tr>
<tr>
<td><code>periodBinCount</code> (optional)</td>
<td><code>number</code></td>
<td>Must equal the contributor's compiled <code>periodBinCount</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>peakEnhancement</code> (optional)</td>
<td><code>number</code></td>
<td>JONSWAP peak enhancement from 1 (Pierson–Moskowitz) to 10. Defaults to 3.3.</td>
</tr>
<tr>
<td><code>frequencyRange</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Lower and upper frequency bounds as multiples of the peak frequency. Bounds must be distinct, straddle or touch the peak, and lie in [0.5, 2]. Defaults to [0.7, 1.5].</td>
</tr>
<tr>
<td><code>waterLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Still-water level in the units and datum of the elevation band. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Water depth at which a ray stops and below which a cell is dry, at least 0.05 m: the dispersion solver does not go shallower. Defaults to 0.25.</td>
</tr>
<tr>
<td><code>stepSize</code> (optional)</td>
<td><code>number</code></td>
<td>Ray step in cells, at most 1 and at least the longer grid side over 131072, so a step still moves a float32 grid coordinate. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>deepWaterDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Depth below which an open-boundary cell counts as shallow for <code>boundaryShare</code>. Defaults to 0.2 of the deep-water wavelength.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuwavebreaking"><code>GPUWaveBreaking</code></h2>
<p>{/* lens:GPUWaveBreaking */}</p>
<p>Trains differ in frequency or direction, so their energies add. The unbroken significant height
is <code>sqrt(sum(height_i^2 * energyRatio_i))</code>. Breaking follows Thornton and Guza (1983): the
root-mean-square height <code>Hrms = Hs / sqrt(2)</code> cannot exceed <code>breakerIndex * depth</code>, and the
fraction of waves breaking is <code>min(1, (Hrms / (breakerIndex * depth))^4)</code> of the unbroken height.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout and behavior</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>elevation</code></td>
<td>The same band as <code>GPUWaveRefraction</code>.</td>
</tr>
<tr>
<td><code>components</code></td>
<td>One to four wave trains. Each supplies <code>energyRatio</code> (float32 per cell) and optionally <code>direction</code> (float32x2 per cell), the mean travel vector <code>GPUWaveRefraction</code> writes. A train without energy in a cell adds nothing there, whatever its direction holds.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>GPU_WAVE_BREAKING_PARAMETER_LENGTH</code> (8) float32 values from <code>getGPUWaveBreakingParameterValues(settings)</code>: water level, minimum depth, breaker index and one boundary significant height per component.</td>
</tr>
<tr>
<td><code>output.significantHeight</code></td>
<td>float32 per cell: significant height after saturation, in metres.</td>
</tr>
<tr>
<td><code>output.breakingFraction</code></td>
<td>float32 per cell: fraction of waves breaking, 0 to 1.</td>
</tr>
<tr>
<td><code>output.unbrokenHeight</code></td>
<td>Optional float32 per cell: significant height before breaking.</td>
</tr>
<tr>
<td><code>output.direction</code></td>
<td>Optional float32x2 per cell: energy-weighted mean direction over the components. Its length is the directional concentration of the combined sea, which carries the spread inside each train. Zero on dry cells. Needs a direction from every component.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>uint32 per cell: one where the depth exceeds <code>minimumDepth</code>.</td>
</tr>
</tbody>
</table>
<p>The number of components and the set of optional ports are compile-time. Heights, water level,
minimum depth and breaker index are per-frame. A zero height removes a component without
recompiling.</p>
<p>This is a local saturation rule, not an integration of dissipation along the wave path. The height
seaward of the saturated zone is not reduced, and there is no wave set-up, no reformation over
troughs and no dependence on bed slope. <code>computeWaveBreakingOnCPU</code> is the CPU reference.</p>
<p>{/* parameters: GPUWaveBreaking generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuwavebreaking-parameters"><code>GPUWaveBreaking</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWaveBreaking</code>.</p>
<ul>
<li>Packer: <code>getGPUWaveBreakingParameterValues(settings)</code>, writes <code>GPU_WAVE_BREAKING_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWaveBreakingParameterValues</code>:</p>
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
<td><code>heights</code></td>
<td><code>readonly number[]</code></td>
<td>Significant height of each component on the open boundary, in metres, in component order. A zero height removes a component.</td>
</tr>
<tr>
<td><code>waterLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Still-water level in the units and datum of the elevation band. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Water depth below which a cell is dry. Defaults to 0.25.</td>
</tr>
<tr>
<td><code>breakerIndex</code> (optional)</td>
<td><code>number</code></td>
<td>Saturated ratio of root-mean-square height to depth. Defaults to 0.42.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpusurfzonemetrics"><code>GPUSurfZoneMetrics</code></h2>
<p>{/* lens:GPUSurfZoneMetrics */}</p>
<p>Describes how the waves break once <code>GPUWaveBreaking</code> has combined them. It answers three
questions per cell: is the sea saturated here, what kind of breaker does the bed produce, and does
the wave break along its whole crest at once or peel along it.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Packed layout and behavior</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>elevation</code></td>
<td>The same band as <code>GPUWaveRefraction</code>.</td>
</tr>
<tr>
<td><code>unbrokenHeight</code></td>
<td>float32 per cell: significant height before breaking, from <code>GPUWaveBreaking</code>.</td>
</tr>
<tr>
<td><code>direction</code></td>
<td>Optional float32x2 per cell: direction of travel. Needed for <code>output.peelAngle</code>.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH</code> (8) float32 values from <code>getGPUSurfZoneMetricsParameterValues(settings, grid)</code>: cell size, water level, minimum depth, breaker index and the deep-water wavelength of <code>settings.period</code>.</td>
</tr>
<tr>
<td><code>output.saturation</code></td>
<td>float32 per cell: <code>unbrokenHeight / sqrt(2) / (breakerIndex * depth)</code>. One and above is the saturated surf zone.</td>
</tr>
<tr>
<td><code>output.iribarren</code></td>
<td>Optional float32 per cell: <code>bedSlope / sqrt(height / deepWaterWavelength)</code> with the local height after saturation. Below about 0.4 waves spill, up to about 2 they plunge, above that they surge (Battjes 1974).</td>
</tr>
<tr>
<td><code>output.peelAngle</code></td>
<td>Optional float32 per cell, radians from 0 to pi/2: the angle between the wave crest and the depth contour. Zero is a crest that breaks along its whole length at once. NaN where the direction or the bed slope is zero.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>uint32 per cell: one where the depth exceeds <code>minimumDepth</code>.</td>
</tr>
</tbody>
</table>
<p>Gradients are central differences over wet neighbours and one-sided beside dry cells and grid
edges, so the bed slope is that of the submerged bed. The peel angle (Walker 1974) takes the
depth contour as the breaker line. That neglects the variation of wave height along the shore,
which ray tracing renders too noisily to differentiate. It describes one direction of travel;
with crossing trains use the direction of the dominant one. The Iribarren number and the peel
angle use the slope of the cell, so they are as rough as the elevation raster. <code>computeSurfZoneMetricsOnCPU</code> is
the CPU reference.</p>
<p>{/* parameters: GPUSurfZoneMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusurfzonemetrics-parameters"><code>GPUSurfZoneMetrics</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUSurfZoneMetrics</code>.</p>
<ul>
<li>Packer: <code>getGPUSurfZoneMetricsParameterValues(settings, grid)</code>, writes <code>GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSurfZoneMetricsParameterValues</code>:</p>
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
<td><code>period</code></td>
<td><code>number</code></td>
<td>Wave period in seconds that sets the deep-water wavelength of the Iribarren number.</td>
</tr>
<tr>
<td><code>waterLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Still-water level in the units and datum of the elevation band. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Water depth below which a cell is dry. Defaults to 0.25.</td>
</tr>
<tr>
<td><code>breakerIndex</code> (optional)</td>
<td><code>number</code></td>
<td>Ratio of root-mean-square wave height to depth at saturation. Defaults to 0.42.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuwavekinematicbathymetry"><code>GPUWaveKinematicBathymetry</code></h2>
<p>{/* lens:GPUWaveKinematicBathymetry */}</p>
<p>Works the other way round: it reads the waves and returns the depth. Given two images of the sea
taken a moment apart, such as two bands of one satellite pass, it measures how far the dominant
wave moved in each window and finds the depth that explains that speed.</p>
<table>
<thead>
<tr>
<th>Port or prop</th>
<th>Packed layout and behavior</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Image grid: axis-aligned square pixels in metres.</td>
</tr>
<tr>
<td><code>first</code>, <code>second</code></td>
<td>float32 per pixel, co-registered, <code>timeLag</code> seconds apart. NaN marks land, cloud and missing pixels. Any linear brightness unit, at any level and scale.</td>
</tr>
<tr>
<td><code>firstValidity</code>, <code>secondValidity</code></td>
<td>Optional uint32 per pixel: zero marks a pixel of that image as no data, as NaN does.</td>
</tr>
<tr>
<td><code>windowSize</code>, <code>windowStride</code></td>
<td>Compile-time, in pixels. A window should hold at least three waves. The outputs lie on <code>getWaveKinematicBathymetryWindowGrid(grid, windowSize, windowStride)</code>, also published as <code>contributor.windowGrid</code>.</td>
</tr>
<tr>
<td><code>directionCount</code>, <code>wavelengthCount</code></td>
<td>Compile-time candidate counts. Default 24 each; directions cover the half plane and wavelengths are spaced by a constant ratio.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td><code>GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH</code> (8) float32 values from <code>getGPUWaveKinematicBathymetryParameterValues(settings, grid)</code>: pixel size, time lag, wavelength range and the three thresholds.</td>
</tr>
<tr>
<td><code>output.depth</code></td>
<td>float32 per window: depth in metres below the water surface the images show. NaN where a threshold fails or the waves do not feel the bed.</td>
</tr>
<tr>
<td><code>output.wavelength</code>, <code>output.celerity</code></td>
<td>Optional float32 per window: wavelength in metres and phase speed in metres per second of the peak wave. Zero where the window fails; the speed is also zero where the lag is too long to tell how far the wave moved.</td>
</tr>
<tr>
<td><code>output.direction</code></td>
<td>Optional float32x2 per window: <code>[column, row]</code> unit vector of travel, with its sense taken from the sign of the phase advance. Zero where the wave did not move or the lag is too long to tell which way it moved.</td>
</tr>
<tr>
<td><code>output.quality</code></td>
<td>Optional float32 per window: share of the image variance the peak wave carries, corrected for the smoothing of the projection. Zero where fewer than <code>minimumValidFraction</code> of the pixels hold data.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>uint32 per window: one where <code>depth</code> holds a depth.</td>
</tr>
</tbody>
</table>
<p>Each window is tapered with a Hann window and projected on every candidate direction; by the
projection-slice theorem the transform of that projection is the transform of the window along the
direction. The cross-spectrum of the two projections is evaluated at every candidate wavelength,
and its strongest value over all candidates picks the wave. A parabola through the neighbouring
candidates refines the wavelength and the direction. The phase of the cross-spectrum is how far the
wave advanced, <code>omega * timeLag</code>, so the phase speed is <code>phase / (k * timeLag)</code>, and linear
dispersion gives <code>depth = atanh(c^2 k / g) / k</code>.</p>
<p>Limits to keep in view:</p>
<ul>
<li>
<p>Two images fix the phase advance only up to a whole turn. The advance is taken as the smallest
one, which is right when <code>timeLag</code> is shorter than half the wave period. Where the wave could
also have gone the other way round without exceeding its deep-water speed, the window reports
its wavelength and quality and no speed, direction or depth. With a lag of a second this never
happens for waves longer than a few metres; with a lag of several seconds it does.</p>
</li>
<li>
<p>Depth is resolved only where the waves feel the bed. <code>maximumCelerityRatio</code> (default 0.9) stops
at a depth of 0.23 wavelengths; deeper windows still report wavelength, celerity and direction.</p>
</li>
<li>
<p>The inversion amplifies error. Near the default limit a 5% celerity error is about 30% of depth;
in water a tenth of a wavelength deep it is about 12%. Raising <code>maximumCelerityRatio</code> extends
the range and the amplification with it: at 0.99 the depth is 0.42 wavelengths and a celerity
error is amplified nearly forty times.</p>
</li>
<li>
<p>The depth is under the water level at the time of the images, tide and surge included.</p>
</li>
<li>
<p>A current along the waves and the extra speed of steep waves near breaking both raise the
measured celerity and deepen the estimate.</p>
</li>
<li>
<p>One wave per window. Crossing seas give the stronger train.</p>
</li>
<li>
<p>A window whose spectrum peaks at the first or last candidate wavelength has not resolved its
wave. It reports <code>quality</code> and nothing else. Widen the wavelength range if many windows do so.</p>
</li>
<li>
<p>A pattern that does not move between the images, such as the bed seen through clear water or
sensor striping, pulls the phase toward zero and the depth shallow. Where the depth is known to
exceed half a wavelength, the measured celerity should equal <code>sqrt(g wavelength / (2 pi))</code>;
check that before trusting a scene.</p>
</li>
<li>
<p>With satellite bands the lag is about a second, so a wave moves about one pixel. Band
misregistration of a few tenths of a pixel is a first-order error.</p>
</li>
</ul>
<p><code>computeWaveKinematicBathymetryOnCPU</code> is the CPU reference.</p>
<p>{/* parameters: GPUWaveKinematicBathymetry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuwavekinematicbathymetry-parameters"><code>GPUWaveKinematicBathymetry</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWaveKinematicBathymetry</code>.</p>
<ul>
<li>Packer: <code>getGPUWaveKinematicBathymetryParameterValues(settings, grid)</code>, writes <code>GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWaveKinematicBathymetryParameterValues</code>:</p>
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
<td><code>timeLag</code></td>
<td><code>number</code></td>
<td>Seconds from the first image to the second. Must be positive.</td>
</tr>
<tr>
<td><code>windowSize</code></td>
<td><code>number</code></td>
<td>Must equal the contributor's compiled <code>windowSize</code>, in pixels.</td>
</tr>
<tr>
<td><code>minimumWavelength</code> (optional)</td>
<td><code>number</code></td>
<td>Shortest candidate wavelength in metres. Defaults to six pixels.</td>
</tr>
<tr>
<td><code>maximumWavelength</code> (optional)</td>
<td><code>number</code></td>
<td>Longest candidate wavelength in metres. Defaults to half the window side.</td>
</tr>
<tr>
<td><code>minimumQuality</code> (optional)</td>
<td><code>number</code></td>
<td>Smallest share of the window's image variance, 0 to 1, that the peak wave must carry for the window to count. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>minimumValidFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Smallest share of window pixels with data in both images. Defaults to 0.9.</td>
</tr>
<tr>
<td><code>maximumCelerityRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Largest ratio of the measured to the deep-water squared phase speed, <code>c^2 k / g</code>, at which a depth is reported. The ratio equals <code>tanh(k depth)</code>. Defaults to 0.9.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="references">References</h2>
<ul>
<li>Hasselmann, K. et al. (1973). Measurements of wind-wave growth and swell decay during the
Joint North Sea Wave Project. <a href="https://airsea.ucsd.edu/wp-content/uploads/sites/10/2019/10/Jonswap-Hasselmann1973.pdf#page=45">JONSWAP final report</a>.</li>
<li>Munk, W. H. and Arthur, R. S. (1952). Wave intensity along a refracted ray. <em>Gravity Waves</em>,
NBS Circular 521.</li>
<li>Bergsma, E. W. J., Almar, R. and Maisongrande, P. (2019). Radon-augmented Sentinel-2 satellite
imagery to derive wave-patterns and regional bathymetry. <em>Remote Sensing</em> 11(16), 1918.</li>
<li>Battjes, J. A. (1974). Surf similarity. <em>Proceedings of the 14th Conference on Coastal
Engineering</em>.</li>
<li>Walker, J. R. (1974). Recreational surf parameters. University of Hawaii, Look Laboratory
Technical Report 30.</li>
<li>Thornton, E. B. and Guza, R. T. (1983). Transformation of wave height distribution.
<em>Journal of Geophysical Research</em> 88 (C10).</li>
</ul>`};export{e as default};