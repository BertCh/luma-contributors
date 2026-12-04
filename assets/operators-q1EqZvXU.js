var e={slug:`api/gpu-terrain/operators`,title:`GPU Terrain operators`,html:`<h1 id="gpu-terrain-operators">GPU Terrain operators</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>.</p>
<p>This entry exports terrain contributors, their props/output types and parameter packers.
Raster band/grid helpers come from
<code>@luma-contributors/analysis/raster-analysis</code>, with band/grid types from
<code>@luma.gl/graph/gpu-raster</code>; graph and parameter-buffer types are imported explicitly in the
fragments below. Each fragment declares the caller-provided inputs and output views it needs.
Views must belong to the declared graph. Only per-pixel ports have <code>width * height</code> rows;
per-scale, direction-map, pair, particle and scalar-status ports use the lengths stated beside
their declarations. Packed parameter buffers use the lengths in each contributor’s parameters
section. The caller owns the backing resources and parameter buffers; see the <a href="/luma-contributors/docs/api#first-run-terrain-derivatives">first-run terrain example</a>
for allocation and readback. Destroy compiled graphs and retained contributors before releasing
the caller-owned resources they use.</p>
<h2 id="grid-metrics-and-visibility-limits">Grid metrics and visibility limits</h2>
<p>These 16 terrain contributors use perpendicular pixel-axis lengths. Their constructors and
public grid-taking packers reject shear:</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Public parameter packer</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUTerrainCurvature</code></td>
<td><code>getGPUTerrainCurvatureParameterValues</code></td>
</tr>
<tr>
<td><code>GPUGeomorphons</code></td>
<td><code>getGPUGeomorphonsParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainVectorRuggedness</code></td>
<td><code>getGPUTerrainVectorRuggednessParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainWeissLandforms</code></td>
<td><code>getGPUTerrainWeissLandformsParameterValues</code></td>
</tr>
<tr>
<td><code>GPUReliefShading</code></td>
<td><code>getGPUReliefShadingParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainHorizon</code></td>
<td><code>getGPUTerrainHorizonParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainCastShadow</code></td>
<td><code>getGPUTerrainCastShadowParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainViewshed</code></td>
<td><code>getGPUTerrainViewshedParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainLineOfSight</code></td>
<td><code>getGPUTerrainLineOfSightParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainCumulativeViewshed</code></td>
<td><code>getGPUTerrainLineOfSightParameterValues</code> (delegated layout)</td>
</tr>
<tr>
<td><code>GPUTerrainSummits</code></td>
<td><code>getGPUTerrainSummitsParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainPeakSnap</code></td>
<td><code>getGPUTerrainPeakSnapParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainFlowField</code></td>
<td><code>getGPUTerrainFlowFieldParameterValues</code></td>
</tr>
<tr>
<td><code>GPUPointHorizonProfile</code></td>
<td><code>getGPUPointHorizonProfileParameterValues</code></td>
</tr>
<tr>
<td><code>GPUPointHorizonVisibility</code></td>
<td><code>getGPUPointHorizonVisibilityParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainNoisePropagation</code></td>
<td><code>getGPUTerrainNoisePropagationParameterValues</code></td>
</tr>
<tr>
<td><code>GPUTerrainRadioCoverage</code></td>
<td><code>getGPUTerrainRadioCoverageParameterValues</code></td>
</tr>
<tr>
<td><code>GPUSkyVisibilityDilution</code></td>
<td><code>getGPUSkyVisibilityDilutionParameterValues</code></td>
</tr>
</tbody>
</table>
<p>Both pixel-axis lengths must be finite, positive and representable as nonzero finite float32
values; for example, lengths <code>1e-46</code> and <code>1e39</code> are rejected before packing. Orthogonal uniform
rotation is supported. Geographic and Web Mercator cell-size modes require axis-aligned grids.
Point-horizon planar projection supports orthogonal grids; its Web Mercator route additionally
requires square pixels, columns increasing east and rows increasing south. Full-affine distance
operators keep their own shear support. See <a href="/luma-contributors/docs/api/gpu-terrain/concepts#grid-metrics-and-texture-shading-tiles">Grid metrics and texture-shading tiles</a>.</p>
<p><code>GPUPointHorizonProfile</code>, <code>GPUPointHorizonVisibility</code> and <code>GPUTerrainCumulativeViewshed</code> expose
<code>estimatedCommandNodeCount</code> and reject estimates above 32,768 command nodes
(<code>GPU_MAXIMUM_COMMAND_NODE_COUNT = 32768</code>) at construction. This is a <strong>total per contributor</strong>,
including preparation, locally built
pyramids, table writers and finalization, rather than a per-chunk allowance. A shared pyramid's
construction belongs to its producer. Increase <code>raysPerDispatch</code>, <code>targetsPerDispatch</code> or
<code>observersPerDispatch</code>, respectively, or partition the input to reduce the estimate. Point
visibility includes at least one target chunk even for zero targets.</p>
<h3 id="gputerrainderivatives-gputerraincontours-gputerrainviewshed-gputerrainlineofsight-and-gputerraincumulativeviewshed"><code>GPUTerrainDerivatives</code>, <code>GPUTerrainContours</code>, <code>GPUTerrainViewshed</code>, <code>GPUTerrainLineOfSight</code>, and <code>GPUTerrainCumulativeViewshed</code></h3>
<p>Elevation-tile analysis composed from <code>gpu-raster</code> operators. <code>GPUTerrainDerivatives</code> computes
Horn slope, aspect, and hillshade (uniform, Web Mercator, or geographic cell sizes) with an optional
hillshade texture. Its border pixels use one-sided differences by default
(<code>borderMode: 'one-sided'</code>): the surface is extended one cell by the quadratic through the three
nearest samples, which makes the difference across the edge the second-order one-sided stencil
<code>(-3 f0 + 4 f1 - f2) / (2 h)</code> of luma.gl's <code>GPUFiniteDifference2D</code>, exact on a plane.
<code>borderMode: 'clamp'</code> repeats the edge sample instead and halves the gradient across the edge (a
plane of slope 11.31° reads 5.71° in its border column); <code>'reflect'</code>, <code>'constant'</code> and <code>'nodata'</code>
are forwarded to <code>GPURasterGradient</code>. North comes from the grid: <code>rowDirection</code> defaults to the
sign of the row term <code>grid.affine[4]</code> (negative: rows advance south), and an explicit value that
contradicts the grid throws at construction. The same rule holds for <code>GPUTerrainCurvature</code>,
<code>GPUTerrainVectorRuggedness</code>, <code>GPUReliefShading</code>, <code>GPUTerrainHorizon</code> and <code>GPUTerrainCastShadow</code>.
Increasing columns define grid east. On a rotated <code>'uniform'</code> grid azimuths are measured
clockwise from grid north, toward decreasing rows when <code>rowDirection: 'south'</code> and increasing
rows when <code>rowDirection: 'north'</code>. <code>GPUTerrainContours</code> extracts marching-squares segments for several fixed or
per-frame levels with one aggregate overflow flag (<code>output.status.overflow</code>). Every contributor
takes a <code>grid</code> (<code>GPURasterMetadata</code>), reads <code>parameters</code>, and writes into an <code>output</code> bag. The grid
supplies the width, height, cell size and latitude band, so the packers take it as their second
argument. The three visibility contributors share one sight-line model, with <code>cellSizeMode</code> selecting
how grid world units become ground meters. At endpoints and along each ray, bilinear sampling uses
only positive-weight corners and never evaluates <code>0 * NaN</code>: an integer pixel centre depends only
on that pixel. A missing participating ground-relative observer or target makes the sight line
noData; an absolute observer uses its supplied elevation without sampling observer ground.
A missing participating interior sample is skipped and cannot block. With unit cells, zero
observer/target heights and no curvature, <code>[0, 0, NaN]</code> has a visible target at <code>(1, 0)</code> from
<code>(0, 0)</code>, and the height-10 ridge in <code>[[0, 10, 0], [0, 0, NaN]]</code> still hides <code>(2, 0)</code>.
This policy is shared by march, pyramid and cumulative routes:</p>
<ul>
<li><code>GPUTerrainViewshed</code> writes a <code>GPU_TERRAIN_VISIBILITY</code> code (<code>output.visibility</code>, or
<code>output.visibilityTexture</code>) per pixel from one per-frame observer.</li>
<li><code>GPUTerrainLineOfSight</code> tests a batch of <code>[observerColumn, observerRow, targetColumn, targetRow]</code>
pairs. Optional per-pair heights override the defaults. It writes <code>output.visibility</code> and can also
write <code>output.clearance</code>: how many metres the target could sink and stay visible.</li>
<li><code>GPUTerrainCumulativeViewshed</code> makes observers the dispatch dimension, like the <code>gdal_viewshed</code>
cumulative mode. It counts, per pixel, the observers that see it (<code>output.visibleCount</code>, optional
<code>output.marginalCount</code>), with <code>observersPerDispatch</code> observers per node. It uses the packer of
<code>GPUTerrainLineOfSight</code> (<code>getGPUTerrainLineOfSightParameterValues</code>) because the heights, distance,
cell size, curvature and tolerance semantics are shared.</li>
</ul>
<p>All three accept <code>heightReference</code> (default <code>'ground'</code>) and, for absolute observer heights,
<code>observerVerticalDatum</code>, checked against the elevation band's <code>verticalDatum</code>. Targets remain
ground-relative. See <a href="/luma-contributors/docs/api/gpu-terrain/concepts#heights-and-datums">Heights and datums</a>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainDerivatives,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainDerivativesParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slope</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainDerivatives</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {slope}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainDerivativesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({azimuthDegrees: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">315</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p><code>GPUTerrainDerivatives</code> requires at least one of <code>slope</code>, <code>aspect</code>, <code>hillshade</code>, <code>validity</code>
or <code>hillshadeTexture</code> in <code>output</code>. Request any combination of these ports.</p>
<p><code>GPUTerrainContours</code> takes a required <code>grid</code> (its former optional <code>metadata</code>), which also sets
<code>pixelInterpretation</code> for the vertex offset, and reports the aggregate flag in
<code>output.status.overflow</code>. Each level keeps its own <code>vertices</code>, <code>status</code> (<code>count</code>, optional
<code>requiredCount</code> and <code>overflow</code>) and optional <code>draw</code> members. Live output byte ranges must be
disjoint from each other and from the elevation, validity and GPU threshold inputs. For example,
a level's count and another level's threshold can occupy disjoint slices of the same allocation.
The aggregate overflow and per-level overflow use separate buffers because the aggregation
dispatch binds them together. Construction captures the grid, level settings and bindings. The
contents of the bound elevation and level views can change between submissions.</p>
<p>Each contour level's optional <code>draw</code> record is rewritten on every encoding from the
capacity-clamped GPU segment count. <code>drawLayout: 'instanced'</code> (default) writes
<code>[verticesPerInstance, segments, 0, 0]</code> for renderers that read segment endpoints from storage
(<code>verticesPerInstance</code> defaults to 2 and accepts integers from 1 through <code>0xffffffff</code>). <code>drawLayout: 'line-list'</code> writes <code>[2 * segments, 1, 0, 0]</code> for one non-instanced <code>line-list</code> draw over the
<code>vertices</code> column used as a vertex buffer. The first word of <code>output.status.overflow</code> may use the
same allocation as an indirect draw buffer if it is outside every 16-byte record selected by a level.</p>
<p>The three sight-line contributors accept <code>cellSizeMode?: GPURasterCellSizeMode</code>:
<code>'uniform'</code> (default) means grid world units are ground meters on a projected planar grid;
<code>'geographic'</code> means a degree grid; <code>'web-mercator'</code> means an EPSG:3857 grid. The latter two
require an axis-aligned affine and use WGS84 ground meters for <code>maximumDistance</code>, curvature drop
<code>c·d²</code>, tolerance bands, <code>targetIgnoreDistance</code>, and clearance. Elevations and heights must use
meters too. A ray uses one constant ground cell evaluated at its middle row,
<code>0.5 * (observerRow + targetRow) + 0.5</code>. Along-ray scale change is ignored, so range boundaries
and curvature drops are approximate on long rays, especially at high latitudes; the error depends
on the latitude span and ray bearing.</p>
<p>Each sight line joins pixel positions at one-pixel steps with bilinear elevation and ignores
samples with an invalid positive-weight corner. There is no azimuth input and no pixel-direction conversion.
Row order comes from the affine, so these contributors have no <code>rowDirection</code> prop. Holding the
ground cell constant along a ray preserves the monotone sample distances used by pyramid skipping.</p>
<p>More precisely, for pixel-centre endpoints <code>o</code> and <code>p</code>, set
<code>n = ceil(max(abs(p.x-o.x), abs(p.y-o.y)))</code>. Test only <code>o + (p-o)·k/n</code>,
<code>k = 1, …, n−1</code>; neither endpoint is an occluder. Ground distance is
<code>D = hypot((p.x-o.x)·cellX, (p.y-o.y)·cellY)</code> and sample distance is <code>D·k/n</code>.
The eye is observer ground plus observer height (unless absolute height is selected).
With zero tolerance, a target is hidden only when a sampled apparent slope strictly exceeds
the target's apparent slope; equality is visible. Curvature lowers both intervening terrain
and the target by <code>c·d²</code>, using each one's distance from the eye. Cumulative viewshed sums the
visible codes from this same test; hidden, out-of-range and no-data observers contribute zero.</p>
<p>This finite sampling convention can miss relief between samples, including the bilinear hump
between diagonally adjacent cells, which have no interior sample. It differs from both
<a href="https://grass.osgeo.org/grass-stable/manuals/r.viewshed.html">GRASS's angular sweep</a> and
<a href="https://gdal.org/en/stable/programs/gdal_viewshed.html">GDAL's Wang reference-plane propagation</a>.
Matching heights, curvature and cell centres alone does not make their native 2D masks equal.
For sampler-matched reference testing, resample the DEM along each ray and put sample <code>i</code> at
height <code>i·(z(d_i)−eye−c·d_i²)/d_i</code> on a unit-spaced radial raster, with the target last and the
observer at height zero. GDAL with observer/target offsets and curvature all zero then tests
the identical slopes along one row. This preserves the discrete visibility test exactly;
it does not establish equivalence to GDAL on the original 2D DEM.</p>
<ul>
<li><strong>Tolerance band.</strong> <code>GPUTerrainViewshed</code> takes an optional per-frame <code>toleranceParameters</code>
(<code>[toleranceMeters, tolerancePerKilometer, targetIgnoreDistance, targetIgnoreFraction]</code>, all 0 by
default, packed by <code>getGPUTerrainViewshedToleranceParameterValues</code>; <code>GPUTerrainLineOfSight</code> and
<code>GPUTerrainCumulativeViewshed</code> carry the same four values inside their 12-float layout) that turns
the hard cut into a band
<code>β = (toleranceMeters + tolerancePerKilometer·D/1000)/D</code> around the target slope. Codes are
<code>hidden</code> above <code>T + β</code>, <code>visible</code> at or below <code>T − β</code>, and <code>marginal</code> (4) in between.</li>
<li><strong>Ignored final stretch.</strong> Samples within <code>max(targetIgnoreDistance, targetIgnoreFraction·D)</code> of
the target are ignored. This removes the self-occlusion speckle of targets just behind their own
lip; mt-image uses <code>2 m + 1 m/km</code> and ignores <code>max(150 m, 2 %·d)</code>.</li>
<li><strong>Traversal.</strong> <code>traversal: 'pyramid'</code> builds a min-max
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis"><code>GPURasterExtremaPyramid</code></a> and skips blocks that provably
cannot change the code. Results are bit-identical to <code>'march'</code> (the default).</li>
<li><strong>Shared pyramid.</strong> Pass <code>pyramid</code> (a <code>GPURasterExtremaPyramidOutput</code>) to reuse one pyramid across
<code>GPUTerrainViewshed</code>, <code>GPUTerrainLineOfSight</code>, <code>GPUTerrainCumulativeViewshed</code>,
<code>GPUPointHorizonProfile</code> and <code>GPUPointHorizonVisibility</code>. It must cover the same grid with a
bilinear footprint. Building one costs 0.3 to 0.9 ms, but the pyramid-skip kernels are still about
2x slower than <code>'march'</code> for viewsheds, so prefer <code>'march'</code> there.</li>
</ul>
<p>With the default <code>'uniform'</code> mode, all sight-line kernels retain their previous WGSL and variants.</p>
<p>Earth curvature and refraction lower terrain at ground distance <code>d</code> by <code>c·d²</code> with
<code>c = getGPUTerrainCurvatureCoefficient(k) = (1 − k)/(2R)</code>, R = 6371008.8 m. The default k = 0.13
is the geodetic standard used by mt-image. GDAL's <code>gdal_viewshed -cc 0.85714</code> is the same model
with <code>cc = 1 − k</code>, k = 1/7, so use <code>getGPUTerrainCurvatureCoefficient(1 / 7)</code> to match GDAL. The
difference matters little in practice. Changing k by ±0.1 moves a skyline by 0.011°, 0.022° and
0.034° at 50, 100 and 150 km, and k ± 0.3 (inversions) by 0.03–0.10°. GDAL and mt-image differ by
Δk ≈ 0.013, about 0.003° at 50 km. Range truncation (120 instead of 150 km: up to 0.28°) and DEM
bias (30 m is 0.034° at 50 km) dominate (mt-image measurements).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainLineOfSight,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainLineOfSightParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainCurvatureCoefficient</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pairs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x4'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One float32x4 row per observer-target pair.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> visibility</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One code per pair (pairs.length).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> clearance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One value per pair (pairs.length).</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainLineOfSight</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    pairs,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    traversal: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pyramid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {visibility, clearance}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUTerrainLineOfSightParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      curvatureCoefficient: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainCurvatureCoefficient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      toleranceMeters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      tolerancePerKilometer: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      targetIgnoreDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">150</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      targetIgnoreFraction: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.02</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Compile-time prop: <code>cellSizeMode</code> defaults to <code>'uniform'</code>; use <code>'geographic'</code> for degrees or
<code>'web-mercator'</code> for EPSG:3857, with per-ray WGS84 ground-meter distances as described above.</p>
<p>Parameter layout: <code>[observerHeight, targetHeight, maximumDistance, cellSizeX, cellSizeY, curvatureCoefficient, toleranceMeters, tolerancePerKilometer, targetIgnoreDistance, targetIgnoreFraction, northEdge, southEdge]</code>.
The packer always writes cell sizes and row edges in grid world units, regardless of mode.
<code>northEdge</code> is the top edge of row 0 and <code>southEdge</code> the bottom edge of the last row, in latitude
degrees or EPSG:3857 y meters for the respective modes; point grids include the half-row shift.</p>
<p>Compile-time prop: <code>cellSizeMode</code> defaults to <code>'uniform'</code>; use <code>'geographic'</code> for degrees or
<code>'web-mercator'</code> for EPSG:3857, with per-ray WGS84 ground-meter distances as described above.</p>
<p>Parameter layout: <code>[observerHeight, targetHeight, maximumDistance, cellSizeX, cellSizeY, curvatureCoefficient, toleranceMeters, tolerancePerKilometer, targetIgnoreDistance, targetIgnoreFraction, northEdge, southEdge]</code>.
The packer always writes cell sizes and row edges in grid world units, regardless of mode.
<code>northEdge</code> is the top edge of row 0 and <code>southEdge</code> the bottom edge of the last row, in latitude
degrees or EPSG:3857 y meters for the respective modes; point grids include the half-row shift.</p>
<p>Compile-time prop: <code>cellSizeMode</code> defaults to <code>'uniform'</code>; use <code>'geographic'</code> for degrees or
<code>'web-mercator'</code> for EPSG:3857, with per-ray WGS84 ground-meter distances as described above.</p>
<p>Parameter layout: <code>[observerColumn, observerRow, observerHeight, targetHeight, maximumDistance, cellSizeX, cellSizeY, curvatureCoefficient, northEdge, southEdge]</code>.
The packer always writes cell sizes and row edges in grid world units, regardless of mode.
<code>northEdge</code> is the top edge of row 0 and <code>southEdge</code> the bottom edge of the last row, in latitude
degrees or EPSG:3857 y meters for the respective modes; point grids include the half-row shift.</p>
<h4 id="gputerrainderivatives"><code>GPUTerrainDerivatives</code></h4>
<p>Turns an elevation grid into Horn slope, aspect and hillshade with two Sobel passes and one fused per-cell kernel.</p>
<p>The grid's column and row axes must be orthogonal. Both construction and
<code>getGPUTerrainDerivativesParameterValues</code> reject shear with a <code>grid.affine</code> error; resample a sheared
DEM first. Rotated orthogonal grids remain supported in <code>'uniform'</code> mode, with azimuths relative
to the resolved grid-north row direction. Latitude-dependent cell sizes require axis-aligned grids.
Each pixel-axis length must remain positive and finite after float32 conversion. Orthogonality
uses the normalized-axis dot product (absolute tolerance 1e-6), so rescaling the affine cannot
make shear pass by underflow or overflow.</p>
<p><a href="/luma-contributors/fn/slope-aspect-hillshade">View Slope, aspect and hillshade (result)</a></p>
<p>{/* parameters: GPUTerrainDerivatives generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainderivatives-parameters"><code>GPUTerrainDerivatives</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainDerivatives</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainDerivativesParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainDerivativesParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier applied to derivatives. Defaults to 1.</td>
</tr>
<tr>
<td><code>azimuthDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Direction the light comes from, degrees clockwise from north. Defaults to 315.</td>
</tr>
<tr>
<td><code>altitudeDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Light elevation above the horizon in degrees. Defaults to 45.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes">How it computes</h4>
<p>Construction captures the grid metadata, elevation band descriptor, selected output views, and derivative settings. To change the border mode or another compile-time setting, create a new contributor. The bound elevation and parameter contents can still change between executions.</p>
<p>{/* lens:GPUTerrainDerivatives */}</p>
<p><a href="/luma-contributors/fn/slope-aspect-hillshade">View Slope, aspect and hillshade (datum)</a></p>
<p><a href="/luma-contributors/fn/slope-aspect-hillshade">View Slope, aspect and hillshade (formula)</a></p>
<p><a href="/luma-contributors/fn/slope-aspect-hillshade">View Slope, aspect and hillshade (kernel)</a></p>
<p><a href="/luma-contributors/fn/slope-aspect-hillshade">View Slope, aspect and hillshade (graph)</a></p>
<h4 id="gputerraincontours"><code>GPUTerrainContours</code></h4>
<p>Extracts contour segment endpoints from elevation at seven levels, 1,100–1,700 m, spaced every 100 m.</p>
<p><a href="/luma-contributors/fn/terrain-contours">View Terrain contours (result)</a></p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUTerrainContours */}</p>
<p><a href="/luma-contributors/fn/terrain-contours">View Terrain contours (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-contours">View Terrain contours (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-contours">View Terrain contours (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-contours">View Terrain contours (graph)</a></p>
<h4 id="gputerrainviewshed"><code>GPUTerrainViewshed</code></h4>
<p>Classifies terrain visibility from ridge cell (45, 49), with an eye 1.7 m above the DEM.</p>
<p><a href="/luma-contributors/fn/viewshed">View Viewshed (result)</a></p>
<p>{/* parameters: GPUTerrainViewshed generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainviewshed-parameters"><code>GPUTerrainViewshed</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainViewshed</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainViewshedParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_VIEWSHED_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
<li>Packer: <code>getGPUTerrainViewshedToleranceParameterValues(settings?)</code>, writes <code>GPU_TERRAIN_VIEWSHED_TOLERANCE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainViewshedParameterValues</code>:</p>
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
<td><code>observer</code></td>
<td><code>readonly [number, number]</code></td>
<td>Observer <code>[column, row]</code> in pixel-center index space; fractional values allowed.</td>
</tr>
<tr>
<td><code>observerHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Eye height above terrain, or absolute eye elevation with <code>heightReference: 'absolute'</code>. In elevation-band units. Defaults to 1.7; set explicitly in absolute mode.</td>
</tr>
<tr>
<td><code>targetHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Height added to every target cell. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground radius in meters; <code>&#x3C;= 0</code> means unlimited. Defaults to 0.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Drop coefficient <code>c</code> in 1/meters: terrain at distance <code>d</code> is lowered by <code>c * d^2</code>. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUTerrainViewshedToleranceParameterValues</code>:</p>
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
<td><code>toleranceMeters</code> (optional)</td>
<td><code>number</code></td>
<td>Constant half-width of the tolerance band in metres of sight-line height at the target. mt-image uses 2. Defaults to 0.</td>
</tr>
<tr>
<td><code>tolerancePerKilometer</code> (optional)</td>
<td><code>number</code></td>
<td>Additional band half-width per kilometre of target distance, in metres. mt-image uses 1. Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Samples closer than this many metres to the target are not tested (<code>viewPeaks</code> ignores the last <code>max(150 m, 2 %)</code> of the ray). Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction in [0, 1] of the target distance at the target end that is not tested. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUTerrainViewshed */}</p>
<p><a href="/luma-contributors/fn/viewshed">View Viewshed (datum)</a></p>
<p><a href="/luma-contributors/fn/viewshed">View Viewshed (formula)</a></p>
<p><a href="/luma-contributors/fn/viewshed">View Viewshed (kernel)</a></p>
<p><a href="/luma-contributors/fn/viewshed">View Viewshed (graph)</a></p>
<h4 id="gputerrainlineofsight"><code>GPUTerrainLineOfSight</code></h4>
<p>Tests twelve observer-to-target pairs against terrain, returning visibility codes and clearance in metres.</p>
<p><a href="/luma-contributors/fn/line-of-sight">View Line of sight (result)</a></p>
<p>{/* parameters: GPUTerrainLineOfSight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainlineofsight-parameters"><code>GPUTerrainLineOfSight</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainLineOfSight</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainLineOfSightParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_LINE_OF_SIGHT_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainLineOfSightParameterValues</code>:</p>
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
<td><code>observerHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Eye height above terrain, or absolute eye elevation with <code>heightReference: 'absolute'</code>. In elevation-band units. Defaults to 1.7; set explicitly in absolute mode.</td>
</tr>
<tr>
<td><code>targetHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Height added to the target elevation. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground radius in metres; <code>&#x3C;= 0</code> means unlimited. Defaults to 0.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Drop coefficient <code>c</code> in 1/metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>toleranceMeters</code> (optional)</td>
<td><code>number</code></td>
<td>Constant tolerance band half-width in metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>tolerancePerKilometer</code> (optional)</td>
<td><code>number</code></td>
<td>Additional band half-width per kilometre of distance, in metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Metres at the target end that are not tested. Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction in [0, 1] of the distance at the target end that is not tested. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUTerrainLineOfSight */}</p>
<p><a href="/luma-contributors/fn/line-of-sight">View Line of sight (datum)</a></p>
<p><a href="/luma-contributors/fn/line-of-sight">View Line of sight (formula)</a></p>
<p><a href="/luma-contributors/fn/line-of-sight">View Line of sight (kernel)</a></p>
<p><a href="/luma-contributors/fn/line-of-sight">View Line of sight (graph)</a></p>
<h4 id="gputerraincumulativeviewshed"><code>GPUTerrainCumulativeViewshed</code></h4>
<p>Counts how many of six ridge observers can see each terrain cell.</p>
<p><a href="/luma-contributors/fn/cumulative-viewshed">View Cumulative viewshed (result)</a></p>
<p>{/* parameters: GPUTerrainCumulativeViewshed generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerraincumulativeviewshed-parameters"><code>GPUTerrainCumulativeViewshed</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainCumulativeViewshed</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainLineOfSightParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_LINE_OF_SIGHT_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainLineOfSightParameterValues</code>:</p>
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
<td><code>observerHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Eye height above terrain, or absolute eye elevation with <code>heightReference: 'absolute'</code>. In elevation-band units. Defaults to 1.7; set explicitly in absolute mode.</td>
</tr>
<tr>
<td><code>targetHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Height added to the target elevation. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground radius in metres; <code>&#x3C;= 0</code> means unlimited. Defaults to 0.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Drop coefficient <code>c</code> in 1/metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>toleranceMeters</code> (optional)</td>
<td><code>number</code></td>
<td>Constant tolerance band half-width in metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>tolerancePerKilometer</code> (optional)</td>
<td><code>number</code></td>
<td>Additional band half-width per kilometre of distance, in metres. Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Metres at the target end that are not tested. Defaults to 0.</td>
</tr>
<tr>
<td><code>targetIgnoreFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction in [0, 1] of the distance at the target end that is not tested. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUTerrainCumulativeViewshed */}</p>
<p><a href="/luma-contributors/fn/cumulative-viewshed">View Cumulative viewshed (datum)</a></p>
<p><a href="/luma-contributors/fn/cumulative-viewshed">View Cumulative viewshed (formula)</a></p>
<p><a href="/luma-contributors/fn/cumulative-viewshed">View Cumulative viewshed (kernel)</a></p>
<p><a href="/luma-contributors/fn/cumulative-viewshed">View Cumulative viewshed (graph)</a></p>
<h3 id="gpuviewshedcoverageplacement"><code>GPUViewshedCoveragePlacement</code></h3>
<p>Import <code>GPUViewshedCoveragePlacement</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it
with <code>graph.add(new GPUViewshedCoveragePlacement(props))</code>. Supply <code>visibilityMasks</code> as one
packed <code>uint32</code> matrix with <code>candidateCount</code> consecutive rows of <code>ceil(targetCount / 32)</code> words.
In a candidate row, bit <code>targetIndex % 32</code> of word <code>floor(targetIndex / 32)</code> marks visibility.
The contributor ignores padding bits. For a raster, flatten targets in the input affine's
row-major order.</p>
<p><code>maximumSiteCount</code> includes the distinct candidate indices in <code>fixedSites</code>. The fixed sites seed
coverage. Each greedy round picks the largest positive marginal gain and breaks ties by lowest
candidate index. <code>targetWeights</code> defaults to one per target. To use gain per cost, supply one
positive integer cost per candidate and a one-row <code>uint32</code> <code>parameters</code> view packed by
<code>getGPUViewshedCoveragePlacementParameterValues(costBudget)</code>. The budget is debited only for
new sites. The contributor ranks supported weights and gain-per-cost ratios exactly before
rounding the published gain and covered weight to float32. Completed cardinality-only greedy
coverage attains at least <code>1 - 1/e</code> of optimal weighted coverage. The gain-per-cost heuristic
has no such bound.</p>
<p>Allocate exactly <code>maximumSiteCount - (fixedSites?.length ?? 0)</code> rows each for <code>output.ids</code> and
<code>output.marginalGains</code>. The live prefix <code>[0, output.status.count)</code> holds newly selected candidate
indices and their gains in target-weight units. <code>output.coveredWeight</code> sums the weights of the
covered targets once. <code>output.coverageCounts</code> reports per-target redundancy, including fixed
sites and coverage of zero-weight targets.</p>
<p>All status words are one-row <code>uint32</code> views. <code>count</code>, <code>requiredCount</code> and <code>iterationCount</code> equal
the number of new picks, and <code>overflow</code> is zero. <code>complete</code> and <code>converged</code> certify that the
site budget was reached or no positive feasible gain remained. If <code>maximumIterations</code> stops a
run while another positive feasible gain exists, <code>iterationLimitReached</code> is one and the partial
coverage is usable. <code>approximation</code> is one for a usable greedy result. <code>invalidCount</code> counts
out-of-range or repeated fixed rows, invalid weights and invalid costs. Invalid data produces
zero count and zero coverage.</p>
<p>The limits are 4,096 candidates, 1,048,576 targets, 4,194,304 packed mask words and 64 total
sites, subject to device limits. Weights must be zero or in <code>[2^-100, 2^100]</code>. Costs must be in
<code>[1, 2^24]</code>. All input buffer contents can change between submissions. To share a physical
storage buffer across writable outputs, use disjoint views of one graph import with compatible
binding ranges.</p>
<p>{/* lens:GPUViewshedCoveragePlacement */}</p>
<p>{/* parameters: GPUViewshedCoveragePlacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuviewshedcoverageplacement-parameters"><code>GPUViewshedCoveragePlacement</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUViewshedCoveragePlacement</code>.</p>
<ul>
<li>Packer: <code>getGPUViewshedCoveragePlacementParameterValues(costBudget)</code>, writes <code>GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.
<ul>
<li><code>costBudget</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="addviewshedcoveragemasksrecipe"><code>addViewshedCoverageMasksRecipe</code></h3>
<p>On the same graph, pass <code>grid</code>, <code>elevation</code>, and <code>candidateParameters</code> in candidate index order.
Pack each candidate view with <code>getGPUTerrainViewshedParameterValues</code>. Set
<code>output.visibilityMasks</code> to the caller-owned packed matrix. The recipe runs one march viewshed
and one packing stage per candidate. Only the <code>visible</code> code sets a bit. The cumulative
viewshed combines observers into per-cell totals, which discards candidate identity. The recipe
overwrites every mask word and publishes no scalar status. It accepts up to 32 candidates and
<code>2^27</code> estimated march samples per candidate, computed as <code>width * height * max(width, height)</code>.
Placement can consume <code>outputs.visibilityMasks</code> on the same graph without a readback.</p>
<p>{/* lens:addViewshedCoverageMasksRecipe */}</p>
<h3 id="gpuvirtualdepthcamera"><code>GPUVirtualDepthCamera</code></h3>
<p>Import <code>GPUVirtualDepthCamera</code> from <code>@luma-contributors/analysis/gpu-terrain</code> and add it with
<code>graph.add(new GPUVirtualDepthCamera(props))</code>. Supply an <code>elevation</code> band on a planar Cartesian
<code>grid</code> and, optionally, an aligned <code>buildingHeights</code> band of height above terrain. Use valid zero
building heights outside footprints. Use one linear unit for XYZ, with Z up and camera height in
the terrain datum. The input affine, including rotation, shear or reflection, determines the
sample positions. Keep the source row order.</p>
<p>Calibrated pixel centers form a heightfield. Each square is split along the diagonal from
<code>(column, row)</code> to <code>(column + 1, row + 1)</code>, with three valid vertices required per facet. The
heightfield ends at the outer centers. The surface models building roofs and represents facades
as transitions between raster samples. Nonfinite or out-of-range samples create holes. Terrain and
the combined surface are each bounded to ±10,000,000 native units. Building height is bounded to
[0, 10,000,000] before addition.</p>
<p>Use a <code>GPUParameterBuffer</code> of <code>GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH</code> <code>uint32</code> words and write
<code>getGPUVirtualDepthCameraParameterValues(settings)</code> for the current frame. <code>focalLength</code> and
<code>principalPoint</code> use image pixels, with the top-left pixel centered at (0.5, 0.5).
<code>cameraForward</code> sets the optical axis and <code>cameraUp</code> determines roll after projection perpendicular
to forward. Repack the affine on replay if it changes. Grid and image dimensions, band formats and
calibration, view identities and the traversal budget are fixed at construction.</p>
<p>The nearest crossing in the inclusive depth interval is reported as distance along the optical
axis. Incidence is the acute angle between the ray and the facet normal in radians. The search
accepts crossings from either side. Coplanar rays have no unique crossing. A simultaneous row and
column crossing checks incident facets in the same step. Ties favor the current patch, then the
column, row and diagonal neighbors in traversal order. Within a patch, the facet with local row
less than or equal to local column takes precedence. The outgoing patch has first priority at a
near-plane corner. Incident facets remain eligible at a far-plane corner. Along a shared edge,
the walk uses the increasing-index side, clamped to the outer patch.</p>
<p>The optional noise model adds zero-mean Gaussian error with standard deviation
<code>depthSigmaIntercept + depthSigmaSlope * cleanDepth</code>. An independent Philox draw drops the return
with probability <code>incidenceDropout * (1 - cos(incidenceAngle))</code>. The same seed and pixel
index reproduce the draws. Float32 transcendental results may vary across devices.</p>
<p>After any Gaussian error, quantisation selects the nearest bin using the represented float32
<code>depthResolution</code>, with exact half ties up. The camera rounds the exact product of the selected
bin index and that resolution to the nearest float32 value, with ties to even. Both clipping
bounds are inclusive for the encoded result. Noise, dropout and quantisation default to disabled,
so each accepted clean depth retains its float32 word.</p>
<p>Supply exactly <code>imageWidth * imageHeight</code> rows per output, in image row-major order. <code>output.depth</code>
and <code>output.incidenceAngle</code> are packed <code>float32</code> views. Both are NaN where <code>output.validity</code> is
zero. <code>output.validity</code> is a packed <code>uint32</code> view with one for a measured return. Output storage
must be disjoint from inputs. Outputs written together must occupy disjoint aligned binding ranges.</p>
<p>All four status words are one-row <code>uint32</code> views. <code>iterationCount</code> is the largest number of
traversal steps taken by any ray. <code>iterationLimitReached</code> flags unfinished rays. <code>complete</code> and
<code>converged</code> certify usable camera words and resolved outcomes for all rays, including misses,
holes and intentional dropout. An exhausted budget still publishes resolved rays. Invalid camera
words invalidate the whole image and clear all four status words.</p>
<p>Terrain axes are 2–32,768 with at most 16,777,216 samples. Image axes are 1–8,192 with at most
4,194,304 pixels. <code>maximumIterations</code> is 0–4,096 and defaults to 1,024. The packer bounds inverse
affine coefficients to ±1,000,000 and requires a normal float32 inverse determinant whose magnitude
exceeds eight float32 epsilons times the sum of the product magnitudes. Camera XY must be within
±2^20 grid units from the first sample center in each axis. Focal lengths are 0.125–32,768 pixels.
Clipping depths range from approximately 0.0001 to 10,000,000 native units, and the far plane must
exceed the near plane in float32. A positive <code>depthResolution</code> must be at least approximately
0.000001 native units.
The upper bound for <code>depthResolution</code> is 10,000,000 native units. Zero disables quantisation.
A subnormal resolution written directly to the parameter buffer marks all pixels missing and
clears all four status words.</p>
<p>{/* lens:GPUVirtualDepthCamera */}</p>
<p>{/* parameters: GPUVirtualDepthCamera generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuvirtualdepthcamera-parameters"><code>GPUVirtualDepthCamera</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUVirtualDepthCamera</code>.</p>
<ul>
<li>Packer: <code>getGPUVirtualDepthCameraParameterValues(settings)</code>, writes <code>GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH</code> (24) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVirtualDepthCameraParameterValues</code>:</p>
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
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Source affine and pixel interpretation. Use the contributor's grid dimensions.</td>
</tr>
<tr>
<td><code>focalLength</code></td>
<td><code>ImagePosition</code></td>
<td>Positive horizontal and vertical focal lengths in pixels.</td>
</tr>
<tr>
<td><code>principalPoint</code></td>
<td><code>ImagePosition</code></td>
<td>Principal point in image coordinates with the top-left pixel center at [0.5, 0.5].</td>
</tr>
<tr>
<td><code>cameraPosition</code></td>
<td><code>CameraVector</code></td>
<td>World XYZ in the same planar linear frame and height datum as the terrain.</td>
</tr>
<tr>
<td><code>cameraForward</code></td>
<td><code>CameraVector</code></td>
<td>World vector pointing along the optical axis.</td>
</tr>
<tr>
<td><code>cameraUp</code></td>
<td><code>CameraVector</code></td>
<td>World vector pointing toward the top of the image, projected orthogonal to cameraForward.</td>
</tr>
<tr>
<td><code>minimumDepth</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive near axial depth. Defaults to approximately 0.0001 in native units.</td>
</tr>
<tr>
<td><code>maximumDepth</code></td>
<td><code>number</code></td>
<td>Inclusive far axial depth, strictly greater than minimumDepth.</td>
</tr>
<tr>
<td><code>depthSigmaIntercept</code> (optional)</td>
<td><code>number</code></td>
<td>Gaussian standard deviation at depth zero in native units. Defaults to zero.</td>
</tr>
<tr>
<td><code>depthSigmaSlope</code> (optional)</td>
<td><code>number</code></td>
<td>Gaussian standard deviation added per unit of clean axial depth, in [0, 1].</td>
</tr>
<tr>
<td><code>depthResolution</code> (optional)</td>
<td><code>number</code></td>
<td>Round noisy depths to the nearest multiple, with half ties up. Zero disables quantisation.</td>
</tr>
<tr>
<td><code>incidenceDropout</code> (optional)</td>
<td><code>number</code></td>
<td>Dropout probability at grazing incidence, in [0, 1]. Defaults to zero.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Full uint32 Philox seed. Defaults to zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerraincamerarangeimage"><code>GPUTerrainCameraRangeImage</code></h3>
<p>Cast one pinhole ray per output pixel and find its first contact with the continuous bilinear DEM.
The DEM and camera share a local east/north/up frame in meters and the same vertical datum. Use
<code>getGPUTerrainCameraRangeImageParameterValues(settings, grid)</code> to fill a <code>GPUParameterBuffer</code> of
<code>GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH</code> (28) float32 values. Pass the same grid to the
packer and contributor. The packer stores the eye's fractional DEM cell position separately from
its integer cell coordinates. The affine determines the DEM's row and column directions. Use
full-frame pixels for the camera intrinsics. <code>maximumDistance</code> defaults to 150,000 ground meters,
also the maximum. Set <code>earthCurvature: false</code> for a rectilinear local frame.</p>
<p>At ground distance <code>d</code>, the curved model adds <code>(1 - k) * d² / (2R)</code> to the apparent ray height,
where <code>R = 6,371,008.8</code> meters. Hits are reconstructed in the eye's tangent ENU frame. The DEM
extends to its sample centers. A cell with any invalid corner is a hole, and either cell at a shared
border can supply a hit. A ray starting in the terrain solid hits at zero. A ray entering the DEM
footprint below its surface hits at the point of entry.</p>
<p>Add the contributor with <code>graph.add(new GPUTerrainCameraRangeImage(graph, props))</code>. Supply distinct
caller-owned packed buffers for the outputs. Each image band has <code>floor(imageWidth / stride) * floor(imageHeight / stride)</code> scalar rows, in camera row-major order. At stride <code>s</code>, pixel
<code>(column, row)</code> samples the full-resolution center <code>(column * s + floor(s / 2) + 0.5, row * s + floor(s / 2) + 0.5)</code>. Stride defaults to one. Incomplete edge blocks are dropped.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>range</code></td>
<td>Float32 straight-line distance from the eye to the published ENU hit, in meters. Positive infinity for a miss.</td>
</tr>
<tr>
<td><code>zDepth</code></td>
<td>Float32 projection of the eye-relative hit on the camera's forward axis, in meters. NaN for a miss.</td>
</tr>
<tr>
<td><code>hitEast</code>, <code>hitNorth</code>, <code>hitUp</code></td>
<td>Float32 eye-relative hit coordinates in meters. NaN for a miss.</td>
</tr>
<tr>
<td><code>sky</code></td>
<td>Uint32, zero for a published hit and one when no hit is published.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>Five one-row uint32 views described below.</td>
</tr>
</tbody>
</table>
<p><code>complete</code> and <code>converged</code> are one when every ray resolves within the declared DEM footprint and
distance. <code>iterationLimitReached</code> flags any exhausted ray. An exhausted ray publishes the nearest
hit found so far, or the miss encoding when it found none. <code>unresolvedCount</code> counts exhausted rays
and rays whose inputs or hit geometry could not be evaluated. <code>iterationCount</code> is the highest number
of block visits and parent returns by any ray. Check <code>status</code> before interpreting <code>sky</code> as a resolved
miss.</p>
<p>The graph canonicalizes elevation and validity, builds a maximum pyramid to skip clear blocks and
traces rays with a per-ray <code>maximumIterations</code> budget that defaults to 16,384 and fits a uint32.
The intersection solver uses power-of-two scaling and an integer discriminant fallback for uncertain
signs. The assembled cell polynomial and returned geometry use float32 precision. Image axes are
limited to 2²³ pixels and DEM axes to <code>[2, 2²⁴]</code> samples. The constructor also checks aligned bindings,
scratch sizes and dispatch limits. Rewrite the packed settings or elevation contents to update the
next image on the same graph.</p>
<p>{/* lens:GPUTerrainCameraRangeImage */}</p>
<p>{/* parameters: GPUTerrainCameraRangeImage generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerraincamerarangeimage-parameters"><code>GPUTerrainCameraRangeImage</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainCameraRangeImage</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainCameraRangeImageParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH</code> (28) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainCameraRangeImageParameterValues</code>:</p>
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
<td><code>intrinsics</code></td>
<td><code>Matrix3</code></td>
<td>Row-major pinhole K: [focalX, skew, principalX, 0, focalY, principalY, 0, 0, 1].</td>
</tr>
<tr>
<td><code>cameraToEnu</code></td>
<td><code>Matrix3</code></td>
<td>Row-major, proper rotation mapping camera right/down/forward to east/north/up.</td>
</tr>
<tr>
<td><code>eye</code></td>
<td><code>Position3</code></td>
<td>Eye east/north in the grid's local metric frame, and absolute elevation in the DEM datum.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive ground-distance limit in (0, 150000] meters. Vertical rays have zero ground distance.</td>
</tr>
<tr>
<td><code>earthCurvature</code> (optional)</td>
<td><code>boolean</code></td>
<td>Apply spherical curvature and refraction. Defaults to true.</td>
</tr>
<tr>
<td><code>refractionCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Refraction coefficient in [0, 1]. Defaults to 0.13.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuphototerraindrape"><code>GPUPhotoTerrainDrape</code></h3>
<p>Project one or more posed photographs onto a DEM and balance the colors where their views
overlap. Add the contributor with <code>graph.add(new GPUPhotoTerrainDrape(graph, props))</code>.
Use <code>getGPUPhotoTerrainDrapeParameterValues(settings, grid)</code> to fill the 11-row float32
parameter view. Supply elevations and camera eyes in a local east, north and up frame with
meters and a common vertical datum. The DEM affine defines the location and row order of every
output cell, including the half-cell offset for area pixels.</p>
<p>Supply each photo as top-down, row-major <code>float32x4</code> linear RGBA in [0, 1]. Alpha weights
bilinear sampling, and zero-alpha texels contribute neither color nor weight. Use the same
grid and packed camera parameters as <code>GPUTerrainCameraRangeImage</code>. The range image contains
slant distance in meters in top-down row order. Nonpositive and nonfinite values indicate no
hit. If a <code>rangeComplete</code> view is supplied, any value other than one excludes the photo and
clears drape completeness. Raw range images can omit that certificate. The camera's inclusive
<code>maximumDistance</code> limits horizontal ground distance. With <code>rangeStride</code> greater than one, each
range texel represents the full-resolution index <code>blockIndex * stride + floor(stride / 2)</code> on
each axis. Trailing partial stride blocks lie outside the drape footprint.</p>
<p>Nearest visibility compares the projected cell's slant range to the nearest depth sample plus
the absolute, relative and slope-dependent biases. Percentage-closer visibility compares four
depth samples and tests their bilinearly weighted vote against <code>minimumVisibility</code>. Among
visible photos, the winner maximizes visibility times sampled alpha divided by local ground
sampling distance (GSD). Ties go to the first photo. View angle is measured from the upward
DEM normal to the ray toward the camera. GSD is the square root of the local tangent-plane
area subtended by one photo pixel. With curved geometry, the contributor compares spherical
slant ranges and differentiates the matching apparent pinhole projection for GSD.</p>
<p>Allocate <code>grid.width * grid.height</code> rows for each cell output and <code>photos.length</code> for each gain
output. Allocate one uint32 row per status view. Caller-owned outputs must be disjoint from the
input buffers and each other. Every row is rewritten on replay.</p>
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
<td><code>color</code></td>
<td><code>float32x4</code></td>
<td>Gain-corrected linear RGB and alpha one where covered, zero RGBA elsewhere. Corrected RGB can exceed one.</td>
</tr>
<tr>
<td><code>photoIndex</code></td>
<td><code>uint32</code></td>
<td>Winning photo index, or <code>0xffffffff</code> when uncovered.</td>
</tr>
<tr>
<td><code>viewAngle</code></td>
<td><code>float32</code></td>
<td>View angle in radians, or NaN when uncovered.</td>
</tr>
<tr>
<td><code>groundSamplingDistance</code></td>
<td><code>float32</code></td>
<td>Local area-equivalent meters per photo pixel, or NaN when uncovered.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One where covered, zero elsewhere.</td>
</tr>
<tr>
<td><code>exposureGain</code></td>
<td><code>float32</code></td>
<td>Geometric mean of the photo's three RGB gains.</td>
</tr>
<tr>
<td><code>whiteBalanceGain</code></td>
<td><code>float32x3</code></td>
<td>RGB gains divided by the exposure gain.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td><code>uint32</code></td>
<td>One when all declared inputs were evaluated, supplied range certificates were one, and the fit succeeded.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td><code>uint32</code></td>
<td>One because visibility is sampled and GSD is local.</td>
</tr>
</tbody>
</table>
<p>Use <code>overlapPairs</code> to supply unique pairs in ascending photo index order within each pair, the
explicit exhaustive choice <code>'all'</code>, or <code>[]</code> for unit gains. Each fit-eligible sample is visible
in both photos and has every RGB component in the configured color interval. A pair requires
at least 24 samples. The fit uses each channel's exact median log-color difference and weights
it by <code>min(1, sampleCount / 150)</code>. Five Huber reweighting rounds with a knee of 0.1 log units
solve a dense regularized overlap Laplacian over the participating photos. The diagonal penalty
is <code>max(0.001, gainRegularization * 2 * weightSum / photoCount)</code> with <code>photoCount</code> equal to the
number of participating photos. Empty support, a failed solve and photos outside the candidate
graph use unit gains. Each combined RGB gain is clamped to [0.5, 2].</p>
<p>The grid requires at least two rows and two columns. Per-photo projection scratch grows with
the DEM and the number of photos. Overlap sorting uses one row per candidate pair per DEM cell
in each RGB sort plane. The dense solve allocates one augmented row per participating photo,
with one extra column for RGB right-hand sides. Device limits on storage bindings, workgroups
and dispatches and the shared 32,768 command-node budget bound the graph.</p>
<p>{/* lens:GPUPhotoTerrainDrape */}</p>
<p>{/* parameters: GPUPhotoTerrainDrape generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuphototerraindrape-parameters"><code>GPUPhotoTerrainDrape</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUPhotoTerrainDrape</code>.</p>
<ul>
<li>Packer: <code>getGPUPhotoTerrainDrapeParameterValues(settings, grid)</code>, writes <code>GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH</code> (11) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPhotoTerrainDrapeParameterValues</code>:</p>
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
<td><code>depthBias</code> (optional)</td>
<td><code>number</code></td>
<td>Added to the measured range in meters. Default 0.05.</td>
</tr>
<tr>
<td><code>relativeDepthBias</code> (optional)</td>
<td><code>number</code></td>
<td>Added as a fraction of the measured range. Default 0.001.</td>
</tr>
<tr>
<td><code>slopeBiasScale</code> (optional)</td>
<td><code>number</code></td>
<td>Scale of Rigi's optional slope-dependent texel slack. Default 0 (disabled).</td>
</tr>
<tr>
<td><code>minimumVisibility</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum bilinearly weighted vote in percentage-closer mode, in (0, 1]. Default 0.5.</td>
</tr>
<tr>
<td><code>gainRegularization</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction of mean photo overlap degree used as a diagonal log-gain penalty. Default 0.1.</td>
</tr>
<tr>
<td><code>minimumGainColor</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum linear RGB component included in the gain fit. Default 0.02.</td>
</tr>
<tr>
<td><code>maximumGainColor</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum linear RGB component included in the gain fit. Default 0.95.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuskylinecamerapose"><code>GPUSkylineCameraPose</code></h3>
<p>Search a regular yaw, pitch, roll and horizontal field-of-view grid for the centered pinhole camera
that best fits a photo skyline to the DEM horizon at a known observer. Yaw increases clockwise from
grid north, pitch is positive up, and positive roll moves the right end of a level horizon up in
the photo. The search holds the observer position fixed.</p>
<p>Supply one packed <code>float32</code> skyline row per image column, for example from
<a href="/luma-contributors/docs/api/gpu-raster/image-skyline"><code>GPUImageSkyline</code></a>. Row zero is the top image edge and columns are
sampled at <code>column + 0.5</code>. The search excludes nonfinite rows and rows outside the image. Supply
one observer's packed <code>GPUPointHorizonProfile.output.skylineAngle</code> slice and the full-turn
<code>azimuthCount</code>. A partial window can cross north.
Horizon interpolation needs two available endpoints with angles strictly between −90° and 90°.</p>
<p>Create the contributor with the graph's device and add it with
<code>graph.add(new GPUSkylineCameraPose(props))</code>. Use
<code>getGPUSkylineCameraPoseParameterValues(grid, settings, azimuthCount?)</code> to fill a 12-row
<code>float32</code> <code>GPUParameterBuffer</code>. Image height, the pose axes and <code>settings.firstAzimuthIndex</code>
can change between submissions. The window origin defaults to zero and must be an integer
from 0 to <code>azimuthCount - 1</code>. Pass the full-turn count to the packer for any nonzero origin.
The same horizon view can be updated and replayed with a different origin.
Use a zero step for singleton axes and positive steps for multi-sample axes. Yaw must start in
[0°, 360°) and span less than one turn. Keep pitch within ±89°, roll within ±180°, and horizontal
field of view within 1–179°.</p>
<p>The GPU minimizes mean truncated absolute image-row error in pixels. It estimates the pixel
residual using the local rate at which ray elevation minus interpolated DEM elevation decreases
with increasing image row. At an exact endpoint with an unavailable successor, it uses the
incoming segment. The estimator checks that the predicted crossing belongs to its terrain segment.
If the estimate crosses an azimuth bin, it searches at most 16 neighboring segments within the
cutoff. It charges <code>truncationPixels</code> (default 4) for an unverified crossing, near-tangent ray
or missing DEM interpolation. Above 65,536 azimuth bins it recovers phase relative to a nearby
bin using high and low ray components. Every usable photo row counts in the denominator.
A usable camera candidate needs DEM support for at least four columns and the
<code>minimumOverlap</code> fraction of usable photo rows (default 0.5).</p>
<ul>
<li><code>output.yawCosts</code> holds the minimum cost at each yaw. Optional <code>output.scores</code> holds one cost
per grid cell. Unusable costs are <code>NaN</code>.</li>
<li>Optional <code>output.yawBestIds</code> holds <code>yawCount</code> <code>uint32</code> rows. Each gives the lowest grid ID
attaining that yaw's minimum cost, or <code>0xffffffff</code> for an unusable yaw.</li>
<li><code>output.candidates.ids</code> holds grid IDs in increasing cost order. Grid IDs run yaw fastest,
followed by pitch, roll and horizontal field of view. Exact ties use increasing grid ID.</li>
<li><code>output.candidates.status.requiredCount</code> is the smaller of <code>maximumCandidates</code> and the number
of usable cells. Read IDs up to <code>status.count</code>. <code>status.overflow</code> flags capacity loss in the
destination.</li>
</ul>
<p>The image height, column count, azimuth count and each axis count are limited to 2²⁴. The grid
cell count times the column count padded to a multiple of 64 must fit in <code>uint32</code>. The largest
score scratch buffer uses <code>12 × cellCount × ceil(columnCount / 64)</code> bytes and must fit the device
storage-binding and allocation limits. Construction also checks the bound ranges of supplied
views, including any prefix bound for an observer slice. Graph declaration checks buffer ownership
and storage bindings.</p>
<p>For optional CPU refinement, pass <code>polishSkylineCameraPose</code> the same input arrays and packed
settings, the yaw costs, and the ranked IDs with <code>count</code> and <code>overflow</code> from the same GPU
submission. Read back and pass the optional yaw best IDs to seed distinct circular yaw minima
first within the ranked shortlist's live count. The caller manages readback. The function fits
Huber then Tukey losses using a common
fixed <code>residualScalePixels</code> (default 1). The scheduler gives active seeds turns and redistributes
spare attempts. Each attempted step counts toward <code>maximumIterations</code> (default 64). If work remains
when the budget is exhausted, the best usable fit is provisional and the status reports
<code>converged = 0</code> and <code>iterationLimitReached = 1</code>. The function returns a null pose when no seed
has at least four positive-weight Tukey observations.</p>
<p>The heuristic confidence combines the winning yaw basin's peak-to-sidelobe ratio, distinct
refined yaw modes, the inlier fraction, and local covariance in degrees squared. The ratio needs
at least two finite sidelobes with positive spread. The mode ratio compares common-scale Tukey
support for completed fits more than 1° from the winner, counting duplicate fits in a yaw basin
once. The mode ratio is unavailable and confidence is zero while a selected seed is unfinished
or unvisited. The covariance accounts for positive residual autocorrelation across image columns.
Singular covariance or unavailable diagnostics yield zero confidence.</p>
<p>{/* lens:GPUSkylineCameraPose */}</p>
<p>{/* parameters: GPUSkylineCameraPose generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuskylinecamerapose-parameters"><code>GPUSkylineCameraPose</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSkylineCameraPose</code>.</p>
<ul>
<li>Packer: <code>getGPUSkylineCameraPoseParameterValues(grid, settings, azimuthCount?)</code>, writes <code>GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPUSkylineCameraPoseGrid</code>)</li>
<li><code>azimuthCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSkylineCameraPoseParameterValues</code>:</p>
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
<td><code>imageHeight</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>yaw</code></td>
<td><code>SkylineCameraPoseAxis</code></td>
<td>-</td>
</tr>
<tr>
<td><code>pitch</code></td>
<td><code>SkylineCameraPoseAxis</code></td>
<td>-</td>
</tr>
<tr>
<td><code>roll</code></td>
<td><code>SkylineCameraPoseAxis</code></td>
<td>-</td>
</tr>
<tr>
<td><code>horizontalFieldOfView</code></td>
<td><code>SkylineCameraPoseAxis</code></td>
<td>-</td>
</tr>
<tr>
<td><code>truncationPixels</code> (optional)</td>
<td><code>number</code></td>
<td>Truncated L1 cutoff in image-row pixels. Defaults to 4.</td>
</tr>
<tr>
<td><code>minimumOverlap</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum DEM overlap as a fraction of observed columns. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>firstAzimuthIndex</code> (optional)</td>
<td><code>number</code></td>
<td>First global bin of the horizon window, which may wrap across north. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointhorizonprofile-and-gpupointhorizonvisibility"><code>GPUPointHorizonProfile</code> and <code>GPUPointHorizonVisibility</code></h3>
<p>A 360° horizon profile from any number of observers, ported from mt-image's horizon march.</p>
<ul>
<li><strong>Inputs.</strong> The elevation raster is the <code>elevation</code> prop on a <code>grid</code>. Observers are
<code>[column, row, height, 0]</code>. <code>heightReference</code> is <code>'ground'</code> (the default) or <code>'absolute'</code>.
In absolute mode, <code>observerVerticalDatum</code> declares the observer heights' datum and is checked
against the elevation band's <code>verticalDatum</code>; see <a href="/luma-contributors/docs/api/gpu-terrain/concepts#heights-and-datums">Heights and datums</a>.</li>
<li><strong>Outputs.</strong> In <code>output</code>, for each (observer, azimuth bin) the profile writes the maximum
apparent-elevation tangent <code>t = (h − h0)/d − c·d</code>, the <code>skylineAngle</code> in degrees (−90 when nothing was sampled), and the
crest distance. Azimuth bin <code>i</code> is at <code>i·360/azimuthCount</code> degrees clockwise from north. Sectors
are selected with <code>firstAzimuthIndex</code> (integer bin index, default 0) and <code>azimuthBinCount</code> (bin count,
default <code>azimuthCount</code>), rather than degree angles. Bin zero is north; indices advance clockwise
over one 360° period. With 720 bins, index 90 means 45°. On rotated planar grids north means
the resolved row direction: bin zero points along <code>[0,-1]</code> when <code>rowDirection: 'south'</code>
and <code>[0,+1]</code> when <code>rowDirection: 'north'</code>. For example, affine <code>[2,-1,0,1,2,0]</code> resolves
to rows north and bin zero points toward increasing rows. Web Mercator uses geographic north.</li>
<li><strong>Projections.</strong>
<ul>
<li><code>'planar'</code>: projected metres, a straight ray. The packer takes the cell size from the grid.</li>
<li><code>'web-mercator'</code>: a window of the EPSG:3857 grid (square pixels, rows increasing south). The
packer derives the world size <code>worldPixelSize = 2πa/cellSize</code> (pixels per 360°, a = 6378137 m)
and the Mercator ordinate of the top edge <code>northEdge/a</code> from the grid, so no <code>worldPixelSize</code>
or <code>originY</code> is passed. The ray is a piecewise great circle traced on a sphere of
R = 6371008.8 m. Breakpoints are baked from <code>maximumLatitude</code> and <code>segmentTolerance</code>, and
positions are linear in pixels between them. Distances and azimuths are WGS84 ground metres
and ground bearings, by the same rule as the <code>'web-mercator'</code> row scale of the raster-grid
contributors (<code>M cos(lat)/a</code> north-south and <code>N cos(lat)/a</code> east-west per EPSG:3857 metre): a
sphere metre along sphere azimuth <code>A</code> is <code>sqrt((N sin A)² + (M cos A)²)/R</code> ground metres at the
observer latitude, and a ground bearing <code>T</code> is traced along <code>normalize(M sin T, N cos T)</code>.
The scale is evaluated once per ray at the observer. Tangents, the curvature drop, the
per-frame <code>maximumDistance</code>, <code>targetIgnoreDistance</code> and the distance outputs are ground
metres; the topology <code>maximumDistance</code> sizes the sample lattice in sphere metres, so a ray
reaches <code>min(1, scale)</code> times that far (0.56% short due north at the equator).</li>
<li><code>getGPUPointHorizonProfileParameterValues(settings, grid)</code> and
<code>getGPUPointHorizonVisibilityParameterValues(settings, grid)</code> tag the words with
<code>settings.projection</code> (default <code>'planar'</code>); a contributor whose <code>projection</code> differs reports NaN
(profile) or no-data (visibility) instead of misreading them. The lattice <code>cellSize</code> prop stays
a topology value: it sizes the distance lattice, and on Web Mercator the true pixel size varies
with latitude.</li>
</ul>
</li>
<li><strong>Sample distances.</strong> Samples sit on an exact power-of-two octave lattice: within
<code>[2^k, 2^(k+1))</code> the step is a power of two following mt-image's step rule
<code>max(stepFactor·d, clamp(nearFactor·d, minimumStep, cellSize·cellSteps))</code>, from 20 m out to
<code>maximumDistance</code>. Every distance is exact in float32.
Specifically, evaluate the step rule at the octave's lower endpoint <code>2^k</code>, round it down
to a power of two, and clamp its exponent to <code>[-8, k]</code>. Keep distances
<code>2^k + j·step</code> inside that octave and the requested inclusive distance range.
<code>minimumDistance</code> is in metres (default 20), not cells. Planar distances use both grid cell
sizes; the scalar <code>cellSize</code> option controls only this sampling density.</li>
<li><strong>Precision.</strong> Precision follows mt-image:
<ul>
<li>the eye is held as an integer pixel plus a float32 fraction;</li>
<li>heights are taken relative to the eye as a hi/lo pair behind an <code>opaque()</code> guard, against
Metal fast math;</li>
<li>breakpoint offsets use the cancellation-free <code>bp()</code> with series <code>atan</code> and <code>atanh</code>;</li>
<li>azimuth sin/cos use an exact integer octant reduction, and degrees use an accurate <code>atan</code>
(the WGSL builtins are only 2^-11 or about 4096 ULP accurate).</li>
</ul>
</li>
<li><strong>Traversal.</strong> <code>traversal: 'pyramid'</code> (the default) skips min-max pyramid blocks whose
conservative bound cannot raise the running maximum. Tangent and distance bits are identical to
<code>'march'</code>. A shared <code>pyramid</code> can be passed as for the viewshed contributors.</li>
</ul>
<p>For point visibility with zero ignore distance/fraction, only lattice samples strictly before
the target contribute to occlusion. The target itself is excluded even when it lies exactly
on the lattice. With zero angular and elevation uncertainty, equality is visible. Observer
height is added to bilinear observer ground in ground-relative mode; target height is always
added to bilinear target ground. Curvature subtracts <code>c·d</code> from both apparent tangents.
These denser samples can detect an obstruction that the three coarse sight-line contributors
miss. Native GRASS/GDAL masks can therefore differ here too; the radial reference adapter
above preserves this sample set as well, including its unequal distance intervals.</p>
<p><code>GPUPointHorizonVisibility</code> classifies targets <code>[column, row, height, observerIndex]</code> like
mt-image's peak classifier:</p>
<ul>
<li><strong>The ray.</strong> It marches the full ray along the observer→target bearing. On Web Mercator the
bearing and distance come from a cancellation-free spherical inverse, and the distance is then
scaled to WGS84 ground metres as above, so a <code>maximumDistance</code> cut agrees with
<code>GPUTerrainLineOfSight</code> on the same tile.</li>
<li><strong>What it records.</strong> It keeps the occluder maximum before <code>q = d − max(targetIgnoreDistance, targetIgnoreFraction·d)</code> and the full skyline maximum.</li>
<li><strong>Codes.</strong> With <code>tol = toleranceDegrees + σz/d</code>, a target is <code>hidden</code> below the occluder by more
than <code>tol</code>, <code>marginal</code> from exactly <code>tol</code> below it up to (not including) <code>tol</code> above it, and
otherwise <code>visible</code>. The classes are ordered with no gap between <code>hidden</code> and <code>marginal</code>.</li>
<li><strong>Skyline.</strong> <code>onSkyline</code> is set when the target is within <code>skylineToleranceDegrees</code> of the
skyline.</li>
<li><strong>Details.</strong> The optional <code>output.details</code> holds <code>[targetElevation°, occluderElevation°, skylineElevation°, onSkyline]</code>.</li>
</ul>
<p>Measured against float64 oracles, the elevation error is at most 3.3e-5° (planar) and 3.0e-5°
(Web Mercator).</p>
<h4 id="gpupointhorizonprofile"><code>GPUPointHorizonProfile</code></h4>
<p>Reduces terrain rays to skyline angles and tangents for three ridge observers and 36 azimuth bins.</p>
<p><a href="/luma-contributors/fn/point-horizon-profile">View Point horizon profile (result)</a></p>
<p>{/* parameters: GPUPointHorizonProfile generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpupointhorizonprofile-parameters"><code>GPUPointHorizonProfile</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUPointHorizonProfile</code>.</p>
<ul>
<li>Packer: <code>getGPUPointHorizonProfileParameterValues(settings, grid)</code>, writes <code>GPU_POINT_HORIZON_PROFILE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointHorizonProfileParameterValues</code>:</p>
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
<td><code>projection</code> (optional)</td>
<td><code>GPUPointHorizonProjection</code></td>
<td>Projection the packed grid words describe. Must equal the contributor's <code>projection</code>, else the kernel reports NaN or no-data. Defaults to <code>'planar'</code>.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Drop coefficient <code>c</code> in 1/meters. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ray length cap in meters; <code>&#x3C;= 0</code> or absent means the topology <code>maximumDistance</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUPointHorizonProfile */}</p>
<p><a href="/luma-contributors/fn/point-horizon-profile">View Point horizon profile (datum)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-profile">View Point horizon profile (formula)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-profile">View Point horizon profile (kernel)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-profile">View Point horizon profile (graph)</a></p>
<h4 id="gpupointhorizonvisibility"><code>GPUPointHorizonVisibility</code></h4>
<p>Classifies four fixed targets from each of three ridge observers and records target, occluder and skyline angles.</p>
<p><a href="/luma-contributors/fn/point-horizon-visibility">View Point horizon visibility (result)</a></p>
<p>{/* parameters: GPUPointHorizonVisibility generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpupointhorizonvisibility-parameters"><code>GPUPointHorizonVisibility</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUPointHorizonVisibility</code>.</p>
<ul>
<li>Packer: <code>getGPUPointHorizonVisibilityParameterValues(settings, grid)</code>, writes <code>GPU_POINT_HORIZON_VISIBILITY_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointHorizonVisibilityParameterValues</code>:</p>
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
<td><code>projection</code> (optional)</td>
<td><code>GPUPointHorizonProjection</code></td>
<td>Projection the packed grid words describe. Must equal the contributor's <code>projection</code>, else the kernel reports NaN or no-data. Defaults to <code>'planar'</code>.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Drop coefficient <code>c</code> in 1/meters. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ray length cap in meters; <code>&#x3C;= 0</code> or absent means the topology <code>maximumDistance</code>.</td>
</tr>
<tr>
<td><code>toleranceDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Angular tolerance in degrees of the occlusion test. Defaults to 0.02.</td>
</tr>
<tr>
<td><code>sigmaZ</code> (optional)</td>
<td><code>number</code></td>
<td>Vertical standard error in meters, widening the tolerance by <code>sigmaZ / d</code> radians. Defaults to 5.</td>
</tr>
<tr>
<td><code>skylineToleranceDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Tolerance in degrees of the skyline test. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>targetIgnoreDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Meters before the target where the occlusion test stops: terrain in this last stretch of the ray is never tested, so a target inside it cannot be hidden by it. Defaults to one ground pixel along the ray at the target (library rule 4: derived from the cell size), which keeps the target's own bilinear cell from occluding it. mt-image's fixed 150 m is the named preset <code>GPU_POINT_HORIZON_MT_IMAGE_TARGET_IGNORE_DISTANCE</code>.</td>
</tr>
<tr>
<td><code>targetIgnoreFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Fraction of the target distance added to the ignore stretch. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUPointHorizonVisibility */}</p>
<p><a href="/luma-contributors/fn/point-horizon-visibility">View Point horizon visibility (datum)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-visibility">View Point horizon visibility (formula)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-visibility">View Point horizon visibility (kernel)</a></p>
<p><a href="/luma-contributors/fn/point-horizon-visibility">View Point horizon visibility (graph)</a></p>
<h3 id="gputerrainnoisepropagation"><code>GPUTerrainNoisePropagation</code></h3>
<p>Add <code>GPUTerrainNoisePropagation</code> to a <code>GPUCommandGraph</code> to estimate combined A-weighted
outdoor sound pressure levels in dB(A) across an elevation grid. Supply a DEM calibrated in
metres and one packed <code>float32x3</code> row <code>[column, row, heightAboveDem]</code> per point source or
area element. Integer columns and rows refer to pixel centers. Fractional coordinates must
fall within the first and last pixel centers. Supply eight levels per position at 63, 125,
250, 500, 1000, 2000, 4000 and 8000 Hz in source-major order. Point sources use sound power
levels in dB re 1 pW. Area sources use sound power density in dB re 1 pW/m². A band value
of <code>-Infinity</code> contributes zero energy.</p>
<p>Pack settings with <code>getGPUTerrainNoisePropagationParameterValues(settings, grid)</code> into a
caller-owned <code>GPUParameterBuffer</code> of <code>GPU_TERRAIN_NOISE_PARAMETER_LENGTH</code> (15) float32 words.
Supply eight nonnegative atmospheric absorption coefficients in dB/km. Receiver height
defaults to 1.5 m above the DEM. Scalar <code>groundFactor</code> ranges from 0 (hard ground) to 1
(porous ground) and defaults to 0. An optional co-registered <code>groundFactor</code> band overrides
the scalar.</p>
<p>You can supply a co-registered <code>barrierHeight?: GPURasterBand</code> for independent acoustic
obstacles. After applying scale and offset, each sampled corner with positive interpolation
weight must have a finite height in [0, 2^116] metres above the DEM. Use zero for bare terrain.
A contributing corner that is masked, is no-data or falls outside the range leaves the path
unresolved. Source and receiver altitudes are measured from the ground DEM.</p>
<p>The screening top at each interior profile position is the sum of the bilinearly interpolated
DEM and barrier heights. With a barrier band, the first pass finds the greatest clearance above
the direct ray that exceeds its float32 roundoff bound. For screened rays, the second pass
revisits the same positions and selects the greatest two-leg path excess among clearances that
tie with the final maximum within their combined roundoff bounds. Sparse profiles can miss
narrow barriers, and <code>maximumProfileSamples: 0</code> disables interior screening.</p>
<p>The barrier band adds one raster conversion and one packing pass. The packed profile raster
uses 4 bytes per pixel for barrier height and 4 more when a <code>groundFactor</code> band is supplied.
The barrier profile shader uses seven storage-buffer bindings. Band presence, storage layout
and calibration are fixed at construction. Write new values or validity into the same views
to replay the compiled graph.</p>
<p>Use the same <code>cellSizeMode</code> in the contributor and the settings. Both default to <code>'uniform'</code>
for orthogonal metre grids and reject declared angular coordinates in that mode. Use
<code>'geographic'</code> for WGS84 degree grids or <code>'web-mercator'</code> for EPSG:3857. Those modes require
axis-aligned pixels and apply WGS84 ground scale at the middle row of each ray. When supplied,
raster CRS authority identifiers must match the mode (EPSG:4326 or OGC:CRS84 for geographic
mode, EPSG:3857 for Web Mercator). With either latitude-dependent mode, WKT or PROJJSON
requires an authority identifier on the root CRS or as a separate authority declaration.
If a Web Mercator spatial frame declares a CRS, it must identify EPSG:3857. Rewrite the
parameter buffer to change settings or the affine while keeping dimensions, pixel
interpretation and mode fixed. A packet packed for another mode produces unresolved output.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>Divergence and absorption use the actual 3D path distance, including positive distances
below 1 m. Coincident source and receiver positions use 11 dB reference divergence and
zero absorption. The general ground equations use a single effective G for all three
regions. With a G raster, the effective G is a trapezoidal average of nearest-cell samples
along the screening profile. The shader subtracts a common ray elevation datum from the DEM
corners before bilinear interpolation in canonical raster order. It picks the sample with the
greatest clearance above the direct ray, accounting for float32 roundoff. Equal clearances are
resolved by the greatest two-leg path excess.
Screened attenuation is <code>max(Agr, Dz)</code>, where <code>Dz = min(20, 10 log10(3 + 20 z / λ))</code>,
<code>λ = 340 / f</code> and <code>z</code> is the path excess in metres.</p>
<p>The model uses isotropic sources, straight rays and <code>Kmet = 1</code>. It omits reflections,
multipath and meteorological correction and provides approximate screening estimates.
The 1996 standard gives accuracy examples out to 1,000 m. The contributor evaluates all
supplied distances. A non-silent slant path longer than 1,000 m is an extrapolation.</p>
<p>Short profiles are sampled on roughly one-pixel intervals. Longer profiles spread the
interior sample budget along the ray, so narrow obstacles and no-data gaps can be missed.
<code>maximumProfileSamples</code> defaults to 128 and accepts 0–256. Zero leaves endpoint sampling
and disables interior terrain screening. Each declaration takes 1–256 sources and up to
1,048,576 receiver-source pairs. Raster conversions also obey the device's per-axis
dispatch limit. A standalone tile needs DEM coverage for its complete source–receiver profiles.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.soundPressureLevel</code></td>
<td>One <code>float32</code> per pixel in raster order. Unresolved cells are NaN and resolved silence is <code>-Infinity</code>.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One <code>uint32</code> per pixel, set to 1 when all requested inputs and paths resolve for the receiver.</td>
</tr>
<tr>
<td><code>output.outOfRange</code></td>
<td>Optional <code>uint32</code> view of <code>grid.width * grid.height</code> rows, set to 1 per valid receiver with any non-silent path longer than 1,000 m. Silence and unresolved receivers receive 0.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One <code>uint32</code>, set to 1 when every receiver resolves, including silence.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One <code>uint32</code>, always set to 1 for this model.</td>
</tr>
</tbody>
</table>
<h4 id="area-sources">Area sources</h4>
<p>Supply <code>sourceAreaWeights</code> to select area mode at graph construction. This packed <code>float32</code>
view holds one quadrature weight in square metres per <code>sourcePositions</code> row. The caller
supplies the quadrature points, heights, octave-band power densities and weights. The GPU
integrates the weights as supplied. For a uniform patch with octave sound power level <code>Lw</code>
and area <code>A</code> in square metres, supply <code>Lw - 10 log10(A)</code> at each point and make the weights
sum to <code>A</code>.</p>
<p>Each element uses the existing point-path attenuation. The GPU multiplies each element's
received energy density by its weight and sums the energies before converting to dB(A).
It applies the weight by adding <code>10 log10(weight)</code> to the path level before the
peak-normalized sum. For equal path attenuation, subdividing the same area at fixed density
preserves the modeled level. Doubling the area at fixed density adds <code>10 log10(2)</code> dB.</p>
<p>Point and area paths use the same screening rule for each raster configuration. Terrain-only
profiles make one raster-order pass and resolve near-ties against the running clearance
maximum. A chain of near-ties can retain an earlier edge as that maximum advances. With a
<code>barrierHeight</code> band, screened rays revisit their profile and select the greatest two-leg
path excess among clearances that tie with the final maximum. Even an all-zero barrier band
can change the selected edge for near-tied clearances.</p>
<p>Use positive normal float32 weights of at least <code>2 ** -126</code> m². A zero, negative, subnormal
or nonfinite weight makes that element's path unresolved at every receiver. In area mode,
bind <code>output.status.unresolvedCount</code> to a packed, one-row <code>uint32</code> view. Each submission
rewrites this exact count of unresolved receiver/element pairs. Multiple failures on the
same pair count once. Any unresolved pair gives its receiver a NaN level, validity zero
and an out-of-range flag of zero if that view is bound. An all-silent receiver whose paths
resolve has level <code>-Infinity</code> and validity one. Omit both <code>sourceAreaWeights</code> and
<code>output.status.unresolvedCount</code> for point mode.</p>
<p>Area mode shares the 1–256 source/element limit, the 1,048,576 receiver/element pair limit
and the 0–256 distinct interior sample limit per path. It adds one <code>uint32</code> of scratch per
pair and smaller reduction partials, subject to device binding and dispatch limits. Weight
values can change in place between submissions. Disjoint weight and count views may share
one imported buffer. <code>output.validity</code> and <code>output.status.complete</code> require separate
buffers because the reduction reads one and writes the other.</p>
<p><a href="https://puc.sd.gov/commission/dockets/electric/2019/el19-003/KMExhibit9.pdf">ISO 9613-2:1996, filed copy</a></p>
<p>{/* lens:GPUTerrainNoisePropagation */}</p>
<p>{/* parameters: GPUTerrainNoisePropagation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerrainnoisepropagation-parameters"><code>GPUTerrainNoisePropagation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainNoisePropagation</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainNoisePropagationParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_NOISE_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainNoisePropagationParameterValues</code>:</p>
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
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Match the contributor's construction-time cellSizeMode. Defaults to uniform.</td>
</tr>
<tr>
<td><code>receiverHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Receiver height in metres above the DEM. Defaults to 1.5.</td>
</tr>
<tr>
<td><code>groundFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Path ground factor in [0, 1]. Defaults to hard ground (0). A ground raster overrides it.</td>
</tr>
<tr>
<td><code>atmosphericAbsorption</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>One nonnegative absorption coefficient (dB/km) per nominal octave band.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerrainradiocoverage"><code>GPUTerrainRadioCoverage</code></h3>
<p>Add <code>GPUTerrainRadioCoverage</code> to a <code>GPUCommandGraph</code> with <code>graph.add(producer)</code> to
estimate received power across an elevation grid. Supply a <code>GPURasterBand</code> calibrated in metres
and the matching <code>GPURasterMetadata</code>. For each transmitter, supply a packed <code>float32x3</code> row
<code>[column, row, antennaHeight]</code> and a packed <code>float32x2</code> row <code>[EIRP, frequency]</code>. Positions
use pixel-center indices and accommodate fractional locations. Antenna heights are metres
above local terrain and must be in [0, 10,000]. EIRP is in dBm and carrier frequency is in
Hz, from 30 MHz through 100 GHz.</p>
<p>Pack the settings into a seven-word <code>GPUParameterBuffer</code> with
<code>getGPUTerrainRadioCoverageParameterValues(settings, grid)</code> and import it into the graph
as <code>parameters</code>. Receiver height defaults to 1.5 m and <code>effectiveEarthRadiusFactor</code> defaults
to 4/3. Pass <code>Infinity</code> for a flat Earth. Use the same <code>cellSizeMode</code> in the packer and
contributor. The default <code>'uniform'</code> mode takes an orthogonal affine in ground metres.
Axis-aligned WGS84 degree and EPSG:3857 grids use <code>'geographic'</code> and <code>'web-mercator'</code>
respectively, with ground scale evaluated at the ray midpoint. Declared angular grids such
as EPSG:4326 require geographic mode. Grid shape, buffer layouts, sampling budget,
aggregation and diffraction method are fixed at construction. DEM, transmitter and
parameter buffer contents can change between submissions.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>Each link uses free-space loss at the antenna-to-antenna slant distance, floored at 1 m.
Links past 500 km are excluded. The profile samples the DEM bilinearly using only
positive-weight neighbors and adds the effective Earth bulge <code>d1 * d2 / (2 * k * R)</code> to
each sampled height, using ground distances <code>d1</code> and <code>d2</code>, the radius factor <code>k</code>, and the
mean Earth radius <code>R</code>. Profiles start at the smaller pixel row, then the smaller column
for equal rows, preserving sample order when endpoints are swapped.</p>
<p><code>diffractionMethod: 'single-knife-edge'</code> applies the loss <code>J(v)</code> of the sample with the
largest signed diffraction parameter <code>v</code>. The default <code>'deygout'</code> also finds the
highest-<code>v</code> sample on each side of a geometrically blocking main edge, using each subpath's
own chord. The signed turn and slant leg distances follow P.526 Eq. 27, a small-angle
approximation that the model extrapolates for turns beyond about 0.2 radians. Each selected
sample uses <code>J(v)</code>, with zero loss at <code>v &#x3C;= -0.78</code>. Grazing and Fresnel-limited paths can
have diffraction loss even when the geometric line of sight is clear. The geometric
test weights the rises by the opposite profile interval counts and treats differences
within <code>2^-20</code> of the sum of the weighted magnitudes as grazing. The model uses isotropic
reception and omits clutter, buildings and atmospheric loss.</p>
<p>The nominal profile divides the ray into <code>ceil(max(abs(deltaColumn), abs(deltaRow)))</code>
equal intervals. <code>maximumProfileSamples</code> accepts 0–256 and defaults to 128. A cap coarsens
the lattice over the whole ray, zero skips interior samples, and features between samples
can be missed. Each declaration takes 1–256 transmitters and up to 1,048,576 receiver/transmitter pairs.</p>
<h4 id="outputs">Outputs</h4>
<p>The default <code>aggregation: 'max'</code> reports the strongest usable link. <code>'energetic-sum'</code>
adds usable linear powers before converting to dBm. Use the sum across different carriers
only when total received power across those carriers is meaningful. Both modes break
power ties by lowest transmitter row. Invalid endpoints, sampled no-data, invalid
transmitter settings and out-of-range links are omitted.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.receivedPower</code></td>
<td>One <code>float32</code> in dBm per cell. NaN when no link is usable.</td>
</tr>
<tr>
<td><code>output.bestServerIndex</code></td>
<td>One <code>uint32</code> per cell. The strongest transmitter's zero-based row, or <code>0xffffffff</code> when absent.</td>
</tr>
<tr>
<td><code>output.lineOfSight</code></td>
<td>One <code>uint32</code> per cell. One when the strongest link has clear geometric line of sight.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One <code>uint32</code> per cell. One when at least one link is usable.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One <code>uint32</code> for the submission. One when every requested link is evaluable at nominal sample density. Usable links still contribute when this flag is zero.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One <code>uint32</code> for the submission, always set to one for this model.</td>
</tr>
</tbody>
</table>
<p>All four raster outputs have exactly <code>width * height</code> rows in input affine order.</p>
<p><a href="https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.525-5-202411-I%21%21PDF-E.pdf#page=5">ITU-R P.525-5 §2.3</a>,
<a href="https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.526-16-202511-I%21%21PDF-E.pdf">ITU-R P.526-16 §4.1 and §4.5.1</a>,
<a href="https://doi.org/10.1109/TAP.1966.1138719">Deygout (1966)</a></p>
<p>{/* lens:GPUTerrainRadioCoverage */}</p>
<p>{/* parameters: GPUTerrainRadioCoverage generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerrainradiocoverage-parameters"><code>GPUTerrainRadioCoverage</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainRadioCoverage</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainRadioCoverageParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_RADIO_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainRadioCoverageParameterValues</code>:</p>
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
<td><code>receiverHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Receiver antenna height above the DEM in metres, 0–10,000. Defaults to 1.5.</td>
</tr>
<tr>
<td><code>effectiveEarthRadiusFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Effective Earth radius divided by mean Earth radius, at least 0.1. Defaults to 4/3.</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Must match the contributor's cell-size mode. Declared angular grids require geographic mode.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuskyvisibilitydilution"><code>GPUSkyVisibilityDilution</code></h3>
<p>Add <code>GPUSkyVisibilityDilution</code> to a <code>GPUCommandGraph</code> with <code>graph.add(producer)</code>
to map satellite visibility and dilution of precision (DOP) over a raster grid.
Supply up to 128 packed <code>float32x2</code> rows <code>[azimuthDegrees, elevationDegrees]</code> in
the local east/north/up frame. Azimuth increases clockwise from north from 0 to
360 degrees, with 360 equivalent to zero. Elevation ranges from −90 to 90 degrees.
Compute the directions in float64 before upload. The same directions apply to
every cell in the tile. Orbit propagation and local frame conversion are part
of the calling application.</p>
<p>For an existing horizon, use <code>terrain.kind: 'horizon'</code> with a horizon view and
<code>directionCount</code> between 4 and 64. The default <code>sectorFrame: 'terrain-grid'</code> follows
<code>GPUTerrainHorizon</code> and requires an axis-aligned grid with east-increasing columns.
Use <code>sectorFrame: 'compass'</code> for a supplied horizon already expressed in true
compass sectors. Its grid can also have west-increasing columns or be rotated. The DEM and
terrain-grid sector routes require longitude or easting as raster x and latitude or northing
as raster y, with positive world y toward true north. A declared CRS must identify EPSG:4326,
OGC:CRS84 or EPSG:3857 through its authority. The DEM route infers geographic cell sizes for
the first two and Web Mercator cell sizes for EPSG:3857. It rejects conflicting explicit modes.
Without CRS metadata the DEM route uses caller-supplied east/north axes and defaults to uniform
metre distances. Other CRSs can use a supplied true-compass horizon.
The horizon follows the grid's cell order. For <code>horizonFormat: 'float32'</code> (the
default), store the angle in degrees at <code>pixel * directionCount + sector</code>. For
<code>'unorm16'</code>, store two such elements per <code>uint32</code> word, with the even element in
the low half. The logical horizon is capped at 4,294,967,232 elements. Horizon
and output views must also fit the device's storage-binding limits.</p>
<p>For a DEM, use <code>terrain.kind: 'dem'</code> and pass an elevation <code>GPURasterBand</code>,
<code>directionCount</code>, <code>maximumRadius</code>, and a settings view packed by
<code>getGPUTerrainHorizonParameterValues</code>. Supply a caller-owned <code>terrain.horizon</code>
destination. The DEM route also requires an axis-aligned, east-increasing grid.
The grid affine determines row order, and the horizon inherits the producer's
sampling and tile-edge limits. See <a href="#gputerrainhorizon">Terrain horizons</a> for
the distance and elevation settings.</p>
<p>Pack the inclusive elevation mask with
<code>getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees})</code> and import
the one-word float32 parameter buffer into the graph. The mask is in [0, 90]
degrees. A satellite must also meet the nearest compass sector's horizon
angle. The smallest float32 azimuth at or above each exact half-sector boundary
selects the next sector, wrapping through north. For a packed horizon, compare
against the exact encoded angle <code>(code - 32768) × 90 / 32767</code> degrees. Elevation
equal to the horizon is visible. Code zero marks missing horizon data. Supply
an explicit horizon validity view when unavailable cells must remain unavailable
even if all directions fall below the mask. An elevation below zero disables
a satellite row. The mask, directions and terrain contents can change between
submissions.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.visibleSatelliteCount</code></td>
<td>One <code>uint32</code> per cell. Zero with flag 4 means the count is unknown.</td>
</tr>
<tr>
<td><code>output.dilution</code></td>
<td>One <code>float32x4</code> per cell in GDOP, PDOP, HDOP, VDOP order. All four values are NaN when unavailable.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One <code>uint32</code> per cell, set to 1 when all four DOP values are available.</td>
</tr>
<tr>
<td><code>output.cellFlags</code></td>
<td>One <code>uint32</code> per cell. 0 means success, 1 means fewer than four visible satellites, 2 means singular or ill-conditioned geometry, and 4 means incomplete input.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One <code>uint32</code>, always set to 1 because the horizon uses discrete sectors.</td>
</tr>
</tbody>
</table>
<p>DOP assumes equal satellite weights and a common receiver-clock term. GDOP
includes clock variance along with east, north and up. PDOP covers east, north
and up, HDOP covers east and north, and VDOP covers up. The solver accumulates
the mean and centered covariance of the visible directions in float32 and
uses a closed-form inverse of the 4 × 4 normal matrix. Small pivots or a
float32 trace-product condition estimate at or above 9,900 make DOP unavailable. The
solver reserves the top 1% below the 10,000 limit as a numerical guard band. A large count
on its own can still indicate poor geometry when directions cluster near the
same elevation or azimuth.</p>
<p>{/* lens:GPUSkyVisibilityDilution */}</p>
<p>{/* parameters: GPUSkyVisibilityDilution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuskyvisibilitydilution-parameters"><code>GPUSkyVisibilityDilution</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSkyVisibilityDilution</code>.</p>
<ul>
<li>Packer: <code>getGPUSkyVisibilityDilutionParameterValues(settings)</code>, writes <code>GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSkyVisibilityDilutionParameterValues</code>:</p>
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
<td><code>elevationMaskDegrees</code></td>
<td><code>number</code></td>
<td>Minimum satellite elevation, inclusive, in degrees in [0, 90].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerrainrgbdecode-and-gputerrainspikerepair"><code>GPUTerrainRGBDecode</code> and <code>GPUTerrainSpikeRepair</code></h3>
<p>These contributors turn RGB-encoded elevation tiles into float32 heights with uint32 validity.</p>
<p><code>GPUTerrainRGBDecode</code> handles two encodings:</p>
<ul>
<li>Terrarium: <code>R·256 + G + B/256 − 32768</code>.</li>
<li>Mapbox terrain-RGB: <code>−10000 + 0.1·(R·65536 + G·256 + B)</code>.</li>
</ul>
<p>It reads either an <code>rgba8unorm</code> texture (with <code>textureLoad</code>) or a buffer of packed little-endian
RGBA8 words, which is <code>getImageData().data</code> viewed as a <code>Uint32Array</code>. It writes heights and
validity. A pixel is nodata when any of these hold, and nodata pixels hold NaN bits and validity 0:</p>
<ul>
<li>its alpha is 0;</li>
<li>it matches the optional <code>noDataRGB</code>;</li>
<li>the optional input <code>validity</code> marks it invalid;</li>
<li>its height falls outside <code>validRange</code> (default <code>[-11000, 9000]</code> m, which removes blank-canvas pixels).</li>
</ul>
<p><code>clampBathymetry</code> is opt-in. It flattens heights in (−12000, 0) to sea level, which also flattens
the Dead Sea and polders.</p>
<p>Decode before you filter. Never sample the encoded texture bilinearly or through mips, because
filtering byte channels mixes carries. Decode with nearest/<code>textureLoad</code>, then resample the float
heights.</p>
<p>Terrarium decoding is bit-exact in f32 for all 2^24 codes: every partial sum is a multiple of 1/256
below 2^16. Mapbox decoding is one correctly rounded multiply, <code>f32(N − 100000) · f32(0.1)</code>. Its
error is at most <code>½ulp + |M|·1.5e-9</code>, which is below 0.6 mm for |h| ≤ 9000 m.</p>
<p><code>GPUTerrainSpikeRepair</code> is opt-in. <code>grid</code> holds at most <code>getGPUTerrainSpikeRepairMaximumCellCount(device)</code>
cells (4194304, 2048 × 2048 on a default device), because the per-component vote bit counts take 32
bytes per cell in one storage binding. It fixes ±256·k m Terrarium red-byte errors, such as canvas
anti-fingerprinting noise:</p>
<ol>
<li>It labels 4-connected components across edges with |Δh| ≤ <code>jump</code>, using the analysis-domain
weak-component kernel (bounded minimum-label propagation with pointer jumping) on a
fixed-stride grid CSR. A label is the lowest pixel index of its component.</li>
<li>A component that is neither the largest nor bigger than 25 % of the valid pixels is shifted by
−<code>step</code>·k when at least 80 % of its border seams agree on a jump of <code>step</code>·k ± <code>tolerance</code>.</li>
</ol>
<p>Each compiled graph owns the CSR offsets, neighbors, labels and convergence scratch.
Every submission rebuilds connectivity and initializes component state from the current input.
Destroy the compiled graph to release its scratch. The contributor's <code>destroy()</code> is a no-op.</p>
<p>Run it on full-resolution decoded heights, before any filtering. Nodata is never filled or
repaired. It can shift a real enclosed butte whose walls happen to measure 216–296 m, so enable it
only when the source is known to be noisy.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTerrainRGBDecode, GPUTerrainSpikeRepair} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterMetadata,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterBand</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer, Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphTextureView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> repaired</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> repairedValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Five words: jump, repaired, shifted, remaining, converged.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> texture</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphTextureView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rgba8unorm'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> repairedBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Backing buffer of the repaired output view.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainRGBDecode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    encoding: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'terrarium'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    input: {texture},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {values, validity}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> repair</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainSpikeRepair</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  elevation: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values, grid, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'dem'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, validity}),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values: repaired, validity: repairedValidity, statistics}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Awaited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ReturnType</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.compileAsync>> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ReturnType</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'createCommandEncoder'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(repair);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  encoder </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> commandBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  encoder </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(commandBuffer);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> repairedBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Wait for the submitted repair before disposing of the graph.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    encoder?.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  } </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    compiled?.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><code>output.statistics</code> holds <code>[jumpCount, repairedPixelCount, shiftedComponentCount, remainingJumpCount, converged]</code>. If the labelling does not converge within
<code>maximumComponentIterations</code>, nothing is repaired and the valid pixels are marked instead of
copied: heights are <code>+Infinity</code>, validity is 0 and labels hold <code>GPU_TERRAIN_SPIKE_REPAIR_UNRESOLVED</code>,
and <code>converged</code> is 0. The optional one-row <code>output.status.converged</code> and <code>output.status.iterationLimitReached</code>
ports carry the same answer under the shared status names (<code>iterationLimitReached</code> is the
complement).</p>
<h4 id="gputerrainrgbdecode"><code>GPUTerrainRGBDecode</code></h4>
<p>Decodes raw Terrarium RGBA words into elevation metres and validity on the 32×32 grid.</p>
<p><a href="/luma-contributors/fn/terrain-rgb-decode">View Terrain-RGB decode (result)</a></p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUTerrainRGBDecode */}</p>
<p><a href="/luma-contributors/fn/terrain-rgb-decode">View Terrain-RGB decode (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-rgb-decode">View Terrain-RGB decode (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-rgb-decode">View Terrain-RGB decode (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-rgb-decode">View Terrain-RGB decode (graph)</a></p>
<h4 id="gputerrainspikerepair"><code>GPUTerrainSpikeRepair</code></h4>
<p>Repairs three injected +900 m spikes by shifting small components whose border jumps agree on the configured 900 m step.</p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (result)</a></p>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPUTerrainSpikeRepair */}</p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (datum)</a></p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (formula)</a></p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (iterations)</a></p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (kernel)</a></p>
<p><a href="/luma-contributors/fn/spike-repair">View Spike repair (graph)</a></p>
<h3 id="gputerrainpeakprominence"><code>GPUTerrainPeakProminence</code></h3>
<p>Computes elder-rule prominence of every peak of an elevation grid, entirely on the GPU, from a join tree of sorted saddle edges.</p>
<p><a href="/luma-contributors/fn/peak-prominence">View Peak prominence (result)</a></p>
<p>Computes eight-connected upper-excursion-set prominence (zero-dimensional persistence): a peak
dies at the highest saddle connecting its component to an elder peak, and prominence is peak
height minus that saddle. Higher peaks are elder; equal heights prefer the lowest cell index.
Plateau members and nonpeaks have zero prominence except for the plateau's representative.
Nodata is a barrier and receives NaN. Each disconnected component's surviving peak has infinite
prominence and a key saddle of negative infinity; the boundary has no artificial sea level.</p>
<p>The GPU sorts the depression-fill spill graph's neighbor edges by descending saddle, then builds
a join tree with the parallel parent-splicing helper shared by HDBSCAN. One label per cell preserves
peaks inside tiles that the fill-only outlet contraction would erase. Cycle edges create unary nodes;
gated ancestor doubling propagates elder peaks in logarithmic dispatch depth, and each binary merge
records one losing peak. Stable saddle-edge ordering preserves <code>parentPeak</code> ties. There is no CPU
readback or fallback. Contended splices can traverse long chains; performance measurements are pending.
Storage is linear and the maximum grid size is <code>getGPUTerrainPeakProminenceMaximumCellCount(device)</code>:
the child table requires 40 bytes per cell per binding (3,355,443 cells on a 128 MiB binding limit),
compared with the previous serial implementation's 16 bytes per cell.
The NumPy vertex-activation reference and definition are in
<code>modules/analysis/test/oracles/terrain-peak-prominence.py</code>.</p>
<p>For offset-encoded integer DEMs, subtract the integer origin <strong>before float32 upload</strong>. Raw
<code>sint32</code> samples <code>[16777216,16777217]</code> with scale 1 and offset <code>-16777216</code> should become <code>[0,1]</code>.
Casting the raw integers to float32 first collapses both to <code>16777216</code>; applying the offset then
creates a false plateau and can change which peak survives. Upload calibrated <code>Float32Array</code>
samples <code>[0,1]</code> with scale 1 and offset 0 instead, and retain the original vertical origin in
application metadata if absolute heights are needed.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTerrainPeakProminence} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prominence</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> keySaddle</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parentPeak</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainPeakProminence</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {prominence, keySaddle, parentPeak}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<h4 id="parameters">Parameters</h4>
<p>No packed settings or packer: <code>grid</code> fixes dimensions and connectivity is eight neighbors.
<code>elevation</code> is per-frame. <code>output.prominence</code> is required; <code>output.keySaddle</code> and
<code>output.parentPeak</code> are optional, each one value per cell. <code>parentPeak</code> records the winning peak
at the merge, with <code>0xffffffff</code> for surviving peaks and nodata; equal-saddle parent links follow
stable cell/direction edge order. Output buffers must be disjoint from inputs and each other.</p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPUTerrainPeakProminence */}</p>
<p><a href="/luma-contributors/fn/peak-prominence">View Peak prominence (datum)</a></p>
<p><a href="/luma-contributors/fn/peak-prominence">View Peak prominence (kernel)</a></p>
<p><a href="/luma-contributors/fn/peak-prominence">View Peak prominence (graph)</a></p>
<h3 id="gputerrainsummits-gputerrainpeaksnap-gputerraincriticalpoints-and-gpuprofilepeaks"><code>GPUTerrainSummits</code>, <code>GPUTerrainPeakSnap</code>, <code>GPUTerrainCriticalPoints</code>, and <code>GPUProfilePeaks</code></h3>
<p>These contributors find terrain features. Summit and snap discs are metric: the packers read the
cell size and latitude band from the <code>grid</code> they are given (per frame), in <code>uniform</code>,
<code>web-mercator</code> or <code>geographic</code> mode, evaluated at the centre row. Nodata never contributes a
height.</p>
<p><strong><code>GPUTerrainSummits</code></strong> marks pixel <code>p</code> as a summit when all of these hold:</p>
<ul>
<li><code>p</code> is the strict (height, −index) maximum of its radius-<code>r</code> disc;</li>
<li><code>drop = h_p − max(ring) ≥ minimumDrop</code>, where the ring is the disc pixels with an 8-neighbour
outside the disc. Every path leaving the disc crosses the ring, so <code>drop</code> is a radius-limited
lower bound on prominence.</li>
</ul>
<p>Under <code>incompleteNeighborhood: 'reject'</code> (the default), discs clipped by the grid edge or touching
nodata are rejected. <code>output</code> holds an optional <code>summitMask</code>, an optional per-pixel <code>drop</code>, an
optional compact list <code>summits</code> with an optional <code>summitDrop</code> column, and
<code>status.radiusClamped</code>, set when the radius was clamped to <code>maximumRadiusPixels</code>.</p>
<p>Cost is O(R) per candidate pixel in the disc radius R (pixels), not O(R²): the maximum test
descends a <code>'cell'</code>-footprint max pyramid (first block 2) and reads the maximum of every block that
lies wholly inside the disc, and the ring is visited from per-row half-widths. A 3×3 pre-test
rejects almost every pixel first. The optional <code>pyramid</code> prop reuses a prebuilt
<code>GPURasterExtremaPyramid.output</code> (<code>footprint: 'cell'</code>, <code>incompleteNeighborhood: 'ignore'</code> only);
results are bit-identical to the previous full disc scan.</p>
<p><strong><code>GPUTerrainPeakSnap</code></strong> takes at most <code>getGPUTerrainPeakSnapMaximumCandidateCount(device)</code>
candidates (6710886 on a default device), because it keeps five result words per candidate in one
storage binding. It moves caller
candidate points, given as <code>[column, row]</code>, to the highest
valid pixel within a per-candidate or per-frame radius. It keeps the original point in four
cases:</p>
<ul>
<li>the maximum lies on the disc ring (a flank, not a summit);</li>
<li>the move would exceed <code>maximumMove</code>;</li>
<li>the height would change by more than <code>maximumHeightChange</code>;</li>
<li>there is no valid data.</li>
</ul>
<p>Each candidate gets <code>output.snapStatus</code> from <code>GPU_TERRAIN_PEAK_SNAP_STATUS</code>, beside
<code>output.positions</code>, <code>output.heights</code> and the optional <code>output.snapDistance</code>. mt-image's distance
rule
<code>min(250, 60 + 0.004·d)</code> m can be supplied through <code>candidateRadii</code>.</p>
<p>Optional <code>candidateHeights</code> supplies absolute catalogue elevations. <code>candidateVerticalDatum</code>
requires <code>candidateHeights</code> and is checked against the elevation band's <code>verticalDatum</code>;
see <a href="/luma-contributors/docs/api/gpu-terrain/concepts#heights-and-datums">Heights and datums</a>.</p>
<p><strong><code>GPUTerrainCriticalPoints</code></strong> classifies each pixel as regular, peak, pit, saddle, boundary or
noData by counting sign changes around its ring. Equal heights are ordered by index (simulation of
simplicity). There are two rings:</p>
<ul>
<li>8 is the classic Peucker–Douglas ring.</li>
<li>6 is the Freudenthal triangulation, which keeps the Euler relation peaks − saddles + pits
consistent.</li>
</ul>
<p><code>output.classes</code> is required; <code>output.signChanges</code> (per pixel) and <code>output.counts</code> (per class)
are optional.</p>
<p><strong><code>GPUProfilePeaks</code></strong> finds peaks along 1-D profiles in CSR spans, for example <code>GPURasterProfile</code>
<code>sampleValues</code> + <code>lineSampleOffsets</code>, or a horizon profile with <code>wrap: true</code>. For each candidate it:</p>
<ul>
<li>tests for a local maximum over ±2 samples;</li>
<li>computes windowed topographic prominence;</li>
<li>refines the position with a parabola.</li>
</ul>
<p>Non-maximum suppression within <code>suppressionRadius</code> runs in GPU rounds (at most
<code>maximumSuppressionIterations</code>) and reaches exactly the greedy (prominence-descending) result. If
it does not converge, <code>output.status.converged</code> is 0, undecided candidates carry the
<code>GPU_PROFILE_PEAKS_UNRESOLVED_*</code> sentinels and optional <code>output.peaks.status.candidateOverflow</code> is 1.
<code>output.peaks.status.overflow</code> reports final peak-list capacity only. The optional <code>output.status.iterationLimitReached</code> is
1 in that case. <code>minimumProminence</code> is set per frame and
<code>minimumSide</code> at compile time. Acceptance against the inclusive minimum and suppression ordering
both use the reported float32 prominence in the GPU class, operation and CPU twin. Values that
round to the same prominence tie by ascending sample index. This agreement covers minimum
thresholding and priority among competing candidates. CPU refinement uses binary64 while the GPU
uses float32: refined-distance rounding can change which candidates compete at the inclusive
suppression-radius boundary. For <code>[2^-26, 1, 0, 0, 1, 0]</code> with window/minimum side 1, minimum
prominence 1 and suppression radius 3, the CPU refined distance is slightly greater than 3 and
keeps rows 1 and 4; the GPU distance rounds to 3, so row 1 suppresses row 4.</p>
<p>A populated status-only selection such as <code>output: {status: {converged}}</code> or
<code>output: {status: {iterationLimitReached}}</code> is accepted (<code>converged</code> and <code>iterationLimitReached</code>
are one-row uint32 views). An empty <code>output: {status: {}}</code> is not a terminal. A compact <code>peaks</code>
selection includes its required count and capacity-overflow status.</p>
<p>The CPU twin and operation forms honor the same explicit suppression budget (default 16).
Both operation forms capture that budget and their declared output maps once at construction,
including inherited getters. Later JavaScript property mutations do not change the operation.
Display only <code>peakMask === 1</code> as a kept peak; the unresolved mask sentinel means suppression is
incomplete and must qualify a peak-count readout.</p>
<p>The three mask states are <code>1</code> kept (measured prominence), <code>0</code> absent (NaN prominence), and
<code>0xffffffff</code> undecided (+Infinity prominence). Undecided rows are not drawable peaks.
At extreme finite input magnitudes, a kept peak can also have +Infinity prominence from numeric
overflow. Read <code>peakMask</code> or request convergence status; an infinite value alone does not prove
that suppression was incomplete.
The terrain explorer counts every kept peak in its chart and readout; its 64-marker limit applies
only to map markers. A truncated suppression run is labeled incomplete.
CPU rows are visited in source order within a round; the GPU may decide a different subset at a
small budget because its atomic updates happen in invocation order. Both suppress unresolved
rows from the compact result and mark candidate loss. The old overflow bit-2 constant is replaced
by <code>GPU_PROFILE_PEAKS_CANDIDATE_UNCONVERGED</code> (value 1).</p>
<p>Read both compact-list capacity and candidate-completion evidence before reporting a complete
peak count. For values <code>[0,1,0]</code>, offsets <code>[0,3]</code>, window/minimum side 1, suppression radius 0
and <code>maximumSuppressionIterations: 0</code>, the compact count is 0 and final <code>overflow</code> is 0, but
<code>candidateOverflow</code> is 1, <code>converged</code> is 0 and <code>iterationLimitReached</code> is 1. The mask is
<code>[0,0xffffffff,0]</code>: its middle word is undecided. A truthiness conversion would draw a false
kept peak. The following host conversion produces <code>[0,0,0]</code> and an incomplete count:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Read back these status words and the dense mask from the same execution.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> peakMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> displayMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint8Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(peakMask, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">word</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (word </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ?</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> :</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> complete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> overflow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> candidateOverflow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> converged </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<p>Request <code>output.peaks.status.candidateOverflow</code> and <code>output.status.converged</code> alongside
<code>output.peaks.status.overflow</code>. The compact prefix is bounded by <code>output.peaks.status.count</code>;
storage beyond that count is unspecified. If candidate evidence is unavailable, zero final
overflow alone does not certify that suppression completed.</p>
<h4 id="gputerrainsummits"><code>GPUTerrainSummits</code></h4>
<p>Marks pixels that are the highest point of a metric disc and stand out from its boundary ring.</p>
<p><a href="/luma-contributors/fn/terrain-summits">View Summits (result)</a></p>
<p>{/* parameters: GPUTerrainSummits generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainsummits-parameters"><code>GPUTerrainSummits</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainSummits</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainSummitsParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_SUMMITS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainSummitsParameterValues</code>:</p>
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
<td><code>radius</code></td>
<td><code>number</code></td>
<td>Disc radius in ground metres. Finite and positive.</td>
</tr>
<tr>
<td><code>minimumDrop</code> (optional)</td>
<td><code>number</code></td>
<td>Smallest accepted drop in elevation units. Finite and at least 0. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUTerrainSummits */}</p>
<p><a href="/luma-contributors/fn/terrain-summits">View Summits (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-summits">View Summits (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-summits">View Summits (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-summits">View Summits (graph)</a></p>
<h4 id="gputerrainpeaksnap"><code>GPUTerrainPeakSnap</code></h4>
<p>Moves candidate points to the highest pixel of a metric disc around them, subject to move and height limits.</p>
<p><a href="/luma-contributors/fn/peak-snap">View Peak snap (result)</a></p>
<p>{/* parameters: GPUTerrainPeakSnap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainpeaksnap-parameters"><code>GPUTerrainPeakSnap</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainPeakSnap</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainPeakSnapParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_PEAK_SNAP_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainPeakSnapParameterValues</code>:</p>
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
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Default disc radius in ground metres, used for candidates without a radius. Defaults to 150.</td>
</tr>
<tr>
<td><code>maximumMove</code> (optional)</td>
<td><code>number</code></td>
<td>Largest accepted move in ground metres. Defaults to 300.</td>
</tr>
<tr>
<td><code>maximumHeightChange</code> (optional)</td>
<td><code>number</code></td>
<td>Largest accepted <code>|best - reference|</code> in elevation units. Defaults to 80.</td>
</tr>
<tr>
<td><code>interior</code> (optional)</td>
<td><code>boolean</code></td>
<td>Keep the candidate when the best pixel lies on the disc ring (a flank). Defaults to true.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPUTerrainPeakSnap */}</p>
<p><a href="/luma-contributors/fn/peak-snap">View Peak snap (kernel)</a></p>
<p><a href="/luma-contributors/fn/peak-snap">View Peak snap (graph)</a></p>
<h4 id="gputerraincriticalpoints"><code>GPUTerrainCriticalPoints</code></h4>
<p>Classifies every pixel as peak, pit, saddle, regular, boundary or nodata by counting ring sign changes.</p>
<p><a href="/luma-contributors/fn/terrain-critical-points">View Critical points (result)</a></p>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUTerrainCriticalPoints */}</p>
<p><a href="/luma-contributors/fn/terrain-critical-points">View Critical points (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-critical-points">View Critical points (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-critical-points">View Critical points (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-critical-points">View Critical points (graph)</a></p>
<h4 id="gpuprofilepeaks"><code>GPUProfilePeaks</code></h4>
<p>Finds local maxima along a 1-D profile with windowed prominence, parabolic refinement and non-maximum suppression.</p>
<p><a href="/luma-contributors/fn/profile-peaks">View Profile peaks (result)</a></p>
<p>{/* parameters: GPUProfilePeaks generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuprofilepeaks-parameters"><code>GPUProfilePeaks</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUProfilePeaks</code>.</p>
<ul>
<li>Packer: <code>getGPUProfilePeaksParameterValues(settings)</code>, writes <code>GPU_PROFILE_PEAKS_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUProfilePeaksParameterValues</code>:</p>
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
<td><code>minimumProminence</code></td>
<td><code>number</code></td>
<td>Minimum prominence, in profile-value units, packed as float32. Acceptance and candidate ranking use the reported float32 prominence in both GPU and CPU forms. A candidate with <code>prominence &#x3C; minimumProminence</code> is rejected. Must not be NaN; a value at or below zero accepts every candidate.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-15">How it computes</h4>
<p>{/* lens:GPUProfilePeaks */}</p>
<p><a href="/luma-contributors/fn/profile-peaks">View Profile peaks (formula)</a></p>
<p><a href="/luma-contributors/fn/profile-peaks">View Profile peaks (iterations)</a></p>
<p><a href="/luma-contributors/fn/profile-peaks">View Profile peaks (kernel)</a></p>
<p><a href="/luma-contributors/fn/profile-peaks">View Profile peaks (graph)</a></p>
<h3 id="gputerraincurvature"><code>GPUTerrainCurvature</code></h3>
<p>Estimates profile and plan curvature from local partial derivatives of an elevation raster; convex ground is positive.</p>
<p><a href="/luma-contributors/fn/terrain-curvature">View Terrain curvature (result)</a></p>
<p>Florinsky's curvature system from local partial derivatives <code>p, q, r, s, t</code>, estimated by
Evans–Young (3×3, default), Zevenbergen–Thorne (3×3), or Florinsky's 5×5 polynomial (the
WhiteboxTools estimator). <code>curvatures</code> maps any of 15 kinds to a float32 output: <code>profile</code>,
<code>plan</code>, <code>tangential</code>, <code>mean</code>, <code>gaussian</code>, <code>minimal</code>, <code>maximal</code>, <code>unsphericity</code>, <code>difference</code>,
<code>horizontal-excess</code>, <code>vertical-excess</code>, <code>accumulation</code>, <code>ring</code>, <code>rotor</code>, <code>laplacian</code>. Signs follow
WhiteboxTools: a convex hill is positive, a valley floor negative. Where <code>p² + q² ≤ flatGradient²</code>
the direction-dependent kinds are 0, as in Whitebox. Window samples are differenced against the
centre before any sum, so a 1000 m base height costs no float32 precision.
<code>ringCurvature</code> ports mt-image's multi-radius ring curvature: up to four rings of 8 samples,
<code>Σ gain_k · Σ(z_c − z_i) / (8 r_k · cell)</code>, with an optional Padé-tanh squash. Cell sizes are
uniform, Web Mercator, or geographic per row, as for <code>GPUTerrainDerivatives</code>. Window samples
outside the raster follow <code>borderMode</code>: <code>'one-sided'</code> (default) extends the surface with the
quadratic through the three nearest in-grid samples, so first derivatives across the edge are the
second-order one-sided stencil of luma.gl's <code>GPUFiniteDifference2D</code> and every curvature is 0 on a
plane and exact on a quadratic surface up to the border; <code>'clamp'</code> repeats the edge sample, which
reports curvature on a plane (gradient 0.2 on 10 m cells: profile curvature −0.0197 1/m in the
border column with Zevenbergen–Thorne); <code>'nodata'</code> invalidates windows that leave the raster.
<code>'florinsky'</code> is a third-order (cubic) 5×5 fit, not a quadratic one. Outputs go into
<code>output</code> (<code>curvatures</code>, <code>ringCurvature</code>, and the per-pixel <code>validity</code>). <code>zFactor</code>,
<code>flatGradient</code> and <code>ringGains</code> are per-frame settings; the ring radii are compile time.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainCurvature,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainCurvatureParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> profile</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> planCurvature</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringCurvature</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainCurvature</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {curvatures: {profile, plan: planCurvature, mean}, ringCurvature, validity},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    ringRadii: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Cell size and latitude band come from the grid.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainCurvatureParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({zFactor: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPUTerrainCurvature */}</p>
<p><a href="/luma-contributors/fn/terrain-curvature">View Terrain curvature (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-curvature">View Terrain curvature (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-curvature">View Terrain curvature (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-curvature">View Terrain curvature (graph)</a></p>
<p>{/* parameters: GPUTerrainCurvature generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerraincurvature-parameters"><code>GPUTerrainCurvature</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainCurvature</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainCurvatureParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainCurvatureParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier converting elevation units into ground units. Defaults to 1.</td>
</tr>
<tr>
<td><code>flatGradient</code> (optional)</td>
<td><code>number</code></td>
<td>Gradients with <code>p^2 + q^2 &#x3C;= flatGradient^2</code> are flat: the direction-dependent curvatures (profile, plan, tangential, difference, excesses, accumulation, ring, rotor) are 0 there. Defaults to 1e-6.</td>
</tr>
<tr>
<td><code>ringGains</code> (optional)</td>
<td><code>readonly number[]</code></td>
<td>Up to four per-ring gains of the multi-radius ring curvature, one per entry of <code>ringRadii</code>. Defaults to <code>[0.55, 0.45, 0, 0]</code>. These are mt-image's pre-division weights. mt-image additionally divides ring 0 by 0.35 and ring 1 by 0.3; reproduce it with <code>[0.55 / 0.35, 0.45 / 0.3]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpugeomorphons"><code>GPUGeomorphons</code></h3>
<p>Classifies each cell of an elevation raster into one of ten landforms from eight lines of sight.</p>
<p><a href="/luma-contributors/fn/geomorphons">View Geomorphons (result)</a></p>
<p>Jasiewicz &#x26; Stepinski (2013) geomorphons, mirroring GRASS <code>r.geomorphon</code>: eight line-of-sight
scans per cell out to <code>searchRadius</code> cells (skipping <code>skipRadius</code>), a flatness threshold in degrees
with optional <code>flatDistance</code>, GRASS's <code>anglev1</code> (default), <code>anglev2</code>, or <code>anglev2-distance</code>
comparison, and GRASS's 9×9 table from (minus, plus) counts to ten forms (<code>GPU_GEOMORPHON_FORMS</code>:
flat 1 … pit 10, 0 invalid). <code>pattern</code> writes the raw base-3 code (GRASS <code>ternary_6561</code>, directions
NE, N, NW, W, SW, S, SE, E) and <code>ternary</code> its rotation- and mirror-invariant minimum (GRASS's 498
classes). Comparisons use cross-multiplied heights and step counts instead of <code>atan</code>, so integer
DEMs with exact ties classify identically to the float64 oracle. Cells within <code>skipRadius + 1</code> of
the border are invalid, as in GRASS. A line of sight with no valid sample after the skip gives
digit 0 (flat) in every mode, where GRASS <code>anglev2</code> gives +1 from its initial ±90° angles. Outputs <code>forms</code>, <code>ternary</code>, <code>pattern</code> and <code>validity</code> go
into <code>output</code>. The flatness threshold, <code>flatDistance</code> and <code>zFactor</code> are per-frame settings
(<code>getGPUGeomorphonsParameterValues(settings, grid)</code> takes the cell size and latitude band from the
grid); <code>searchRadius</code> and <code>skipRadius</code> size the line-of-sight loops and are compile time. North
comes from the grid: <code>rowDirection</code> defaults to the direction <code>grid.affine[4]</code> states (negative:
rows advance south) and an explicit value that contradicts the grid throws. It fixes the digit
order of <code>pattern</code>; forms and <code>ternary</code> are mirror-invariant and do not depend on it.</p>
<p>The instance's <code>searchRadius</code> is advisory for tiling: it measures row-based ground distance,
and east-west reach exceeds it when north-south cells are larger than east-west cells. Cell sizes
can change per frame. Geomorphons exposes no <code>requiredHalo</code> and cannot be supplied directly as a
<code>GPURasterHaloStage</code>; the caller must bound both axes over every row and parameter update.</p>
<h4 id="how-it-computes-17">How it computes</h4>
<p>{/* lens:GPUGeomorphons */}</p>
<p><a href="/luma-contributors/fn/geomorphons">View Geomorphons (datum)</a></p>
<p><a href="/luma-contributors/fn/geomorphons">View Geomorphons (formula)</a></p>
<p><a href="/luma-contributors/fn/geomorphons">View Geomorphons (kernel)</a></p>
<p><a href="/luma-contributors/fn/geomorphons">View Geomorphons (graph)</a></p>
<p>{/* parameters: GPUGeomorphons generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpugeomorphons-parameters"><code>GPUGeomorphons</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUGeomorphons</code>.</p>
<ul>
<li>Packer: <code>getGPUGeomorphonsParameterValues(settings, grid)</code>, writes <code>GPU_GEOMORPHONS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUGeomorphonsParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier converting elevation units into ground units. Defaults to 1.</td>
</tr>
<tr>
<td><code>flatThresholdDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Flatness threshold in degrees, greater than 0 and below 90. Defaults to 1.</td>
</tr>
<tr>
<td><code>flatDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Distance in ground metres beyond which the flatness threshold is lowered to the height <code>tan(threshold) * flatDistance</code>. 0 disables the rule. Defaults to 0. As in GRASS <code>r.geomorphon</code> (<code>main.c</code>: <code>flat_distance &#x3C;= skip_distance || flat_distance >= search_distance</code> sets it to 0), a distance at or inside the skip distance (<code>skipRadius</code> cells) or at or beyond the search distance (<code>searchRadius</code> cells) disables the rule; both are measured with the row's north-south ground cell size.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerrainruggedness-and-gputerrainvectorruggedness"><code>GPUTerrainRuggedness</code> and <code>GPUTerrainVectorRuggedness</code></h3>
<p><code>GPUTerrainRuggedness</code> reproduces gdaldem's TPI, TRI (Riley, the default since GDAL 3.3, or Wilson)
and roughness on 3×3 windows, including both edge modes: <code>'nodata'</code> (default) and <code>'extrapolate'</code>
(gdaldem <code>-compute_edges</code>, with GDAL's linear edge extrapolation and centre substitution for nodata
neighbours). It needs no parameters buffer; its outputs (<code>topographicPositionIndex</code>,
<code>terrainRuggednessIndex</code>, <code>roughness</code>, <code>validity</code>) go into <code>output</code>.
<code>GPUTerrainVectorRuggedness</code> is Sappington et al.'s (2007) vector ruggedness measure,
<code>1 − |Σn| / N</code> over Horn unit normals in a <code>(2·radius + 1)²</code> window. The window radius is a
per-frame setting: <code>maximumRadius</code> (compile time, default 1) sizes <code>requiredHalo</code>, bounds the loops
and selects the direct square sum (<code>maximumRadius</code> below 3) or the separable row and column passes
(from 3), and <code>getGPUTerrainVectorRuggednessParameterValues({radius}, grid)</code> picks any integer in
<code>[1, maximumRadius]</code> per frame with the same pipelines. An omitted radius uses <code>maximumRadius</code>, the
packer throws for a value that is not an integer of at least 1, and a larger word written to the
buffer by other means clamps to <code>maximumRadius</code>.</p>
<h4 id="gputerrainruggedness"><code>GPUTerrainRuggedness</code></h4>
<p>Computes the Riley terrain ruggedness index of an elevation raster over 3×3 windows, in elevation units.</p>
<p><a href="/luma-contributors/fn/terrain-ruggedness">View TPI, TRI and roughness (result)</a></p>
<h4 id="how-it-computes-18">How it computes</h4>
<p>{/* lens:GPUTerrainRuggedness */}</p>
<p><a href="/luma-contributors/fn/terrain-ruggedness">View TPI, TRI and roughness (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-ruggedness">View TPI, TRI and roughness (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-ruggedness">View TPI, TRI and roughness (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-ruggedness">View TPI, TRI and roughness (graph)</a></p>
<h4 id="gputerrainvectorruggedness"><code>GPUTerrainVectorRuggedness</code></h4>
<p>Measures how much unit surface normals diverge inside a window of an elevation raster, from 0 smooth to 1 rugged.</p>
<p><a href="/luma-contributors/fn/vector-ruggedness">View Vector ruggedness (VRM) (result)</a></p>
<p>{/* parameters: GPUTerrainVectorRuggedness generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainvectorruggedness-parameters"><code>GPUTerrainVectorRuggedness</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainVectorRuggedness</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainVectorRuggednessParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_VECTOR_RUGGEDNESS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainVectorRuggednessParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier converting elevation units into ground units. Defaults to 1.</td>
</tr>
<tr>
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Window half-width in pixels: the window is <code>(2 * radius + 1)</code> square. Integer in <code>[1, maximumRadius]</code>. Defaults to <code>maximumRadius</code>. The packer throws for a value that is not an integer of at least 1; a value above <code>maximumRadius</code> written to the buffer by other means is clamped to <code>maximumRadius</code> by the kernel.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-19">How it computes</h4>
<p>{/* lens:GPUTerrainVectorRuggedness */}</p>
<p><a href="/luma-contributors/fn/vector-ruggedness">View Vector ruggedness (VRM) (datum)</a></p>
<p><a href="/luma-contributors/fn/vector-ruggedness">View Vector ruggedness (VRM) (formula)</a></p>
<p><a href="/luma-contributors/fn/vector-ruggedness">View Vector ruggedness (VRM) (kernel)</a></p>
<p><a href="/luma-contributors/fn/vector-ruggedness">View Vector ruggedness (VRM) (graph)</a></p>
<h3 id="gputerraintopographicposition-and-gputerrainweisslandforms"><code>GPUTerrainTopographicPosition</code> and <code>GPUTerrainWeissLandforms</code></h3>
<p><code>GPUTerrainTopographicPosition</code> evaluates any number of square scales (up to 64) in O(1) per pixel
from one summed-area table: TPI over the annulus <code>(innerRadius, radius]</code>, the deviation from mean
elevation (DEV) over the full window, and Lindsay et al.'s (2015) DEVmax with the radius at which
it occurs. A float32 summed-area table cannot do this: on a 512×384 tile at 3800 m its window means
are off by 5.4 m. Elevations are instead quantized (<code>quantum</code>, default 1/256) into an exact
64-bit modular table built with <code>GPUScanUint64</code>, <code>GPUScan</code>, and <code>GPUTranspose</code>; variances are formed
relative to the centre cell in integer arithmetic. Measured: TPI within 2.2 mm (the quantization)
and DEV within 2.4e-4 of the float64 definition, and within 4.6e-6 m / 7.3e-7 of the quantized
oracle. Windows are clipped to the raster and to valid cells.</p>
<p>Both contributors accept at most <code>getGPUTerrainSummedAreaMaximumCellCount(device)</code> (11184810, a hard constructor cap, about 3344 × 3344 on a default device) cells: the table keeps 12 bytes per cell in one storage binding, and its scans and
transpose run over the whole grid, so a 4096 × 4096 grid must be split into tiles with a halo of the
largest radius. <code>GPUTerrainTopographicPosition</code> also limits <code>grid</code> cells × <code>scales</code> to
<code>getGPUTerrainTopographicPositionMaximumPlaneCount(device)</code> (33554432 on a default device) when it writes
<code>topographicPositionIndex</code> or <code>deviationFromMean</code>.</p>
<p><code>GPUTerrainWeissLandforms</code> classifies Weiss's (2001) ten landforms from a small and a large TPI
scale and Horn slope. <code>'global'</code> standardization (default) uses the grid mean and population
standard deviation of each scale (two-pass <code>GPUReduction</code>); <code>'local'</code> uses DEV. Thresholds
(<code>standardThreshold</code>, default 1; <code>slopeThresholdDegrees</code>, default 5) are per-frame settings, and
<code>getGPUTerrainWeissLandformsParameterValues(settings, grid)</code> takes the cell size for the slope from
the grid. Both contributors write into <code>output</code> (<code>output.validity</code> is the per-pixel mask); the scales
are compile time.</p>
<p>Weiss exposes <code>localRadius = max(1, smallScale.radius, largeScale.radius)</code> for the local terms.
Use <code>weiss.getHaloStage()</code> with <code>'local'</code> standardization to obtain a complete published halo
stage. It throws in <code>'global'</code> mode because no local radius covers grid-wide statistics.
Weiss instances have no <code>requiredHalo</code> field and cannot be passed directly to the halo assembler.
Both scale radii (including inner radii), standardization and grid dimensions/affine are captured
at construction by reading declared fields once, including inherited and non-enumerable getters.
Output bindings and elevation-band metadata use the same capture rule. Reusing or editing the
caller's scale/grid objects cannot enlarge a live contributor's footprint beyond its advertised
halo. Construct a new contributor to change those topology fields; elevation contents and the
packed per-frame parameters remain updateable.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTerrainTopographicPosition} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> deviationFromMean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Three planes of width * height values, one per scale.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maximumDeviation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// width * height values.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maximumDeviationRadius</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// width * height words.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainTopographicPosition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    scales: [{radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {deviationFromMean, maximumDeviation, maximumDeviationRadius}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<h4 id="gputerraintopographicposition"><code>GPUTerrainTopographicPosition</code></h4>
<p>Subtracts the mean elevation of a square annulus from each cell of an elevation raster, per scale.</p>
<p><a href="/luma-contributors/fn/topographic-position">View Multiscale topographic position (result)</a></p>
<h4 id="how-it-computes-20">How it computes</h4>
<p>{/* lens:GPUTerrainTopographicPosition */}</p>
<p><a href="/luma-contributors/fn/topographic-position">View Multiscale topographic position (datum)</a></p>
<p><a href="/luma-contributors/fn/topographic-position">View Multiscale topographic position (formula)</a></p>
<p><a href="/luma-contributors/fn/topographic-position">View Multiscale topographic position (kernel)</a></p>
<p><a href="/luma-contributors/fn/topographic-position">View Multiscale topographic position (graph)</a></p>
<h4 id="gputerrainweisslandforms"><code>GPUTerrainWeissLandforms</code></h4>
<p>Classifies each cell of an elevation raster into ten Weiss landforms from standardized topographic position at two scales and slope.</p>
<p><a href="/luma-contributors/fn/weiss-landforms">View Weiss landforms (result)</a></p>
<p>{/* parameters: GPUTerrainWeissLandforms generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainweisslandforms-parameters"><code>GPUTerrainWeissLandforms</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainWeissLandforms</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainWeissLandformsParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_WEISS_LANDFORMS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainWeissLandformsParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier converting elevation units into ground units. Defaults to 1.</td>
</tr>
<tr>
<td><code>standardThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Standardized position threshold separating low, mid, and high. Defaults to 1.</td>
</tr>
<tr>
<td><code>slopeThresholdDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Slope in degrees at or below which a mid/mid cell is a plain. Defaults to 5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-21">How it computes</h4>
<p>{/* lens:GPUTerrainWeissLandforms */}</p>
<p><a href="/luma-contributors/fn/weiss-landforms">View Weiss landforms (datum)</a></p>
<p><a href="/luma-contributors/fn/weiss-landforms">View Weiss landforms (formula)</a></p>
<p><a href="/luma-contributors/fn/weiss-landforms">View Weiss landforms (kernel)</a></p>
<p><a href="/luma-contributors/fn/weiss-landforms">View Weiss landforms (graph)</a></p>
<h3 id="gputerrainhorizon-gpusolarshadowmask-gputerraincastshadow-gpusolarirradiance-gpureliefshading-gputextureshading-and-gpusolarposition"><code>GPUTerrainHorizon</code>, <code>GPUSolarShadowMask</code>, <code>GPUTerrainCastShadow</code>, <code>GPUSolarIrradiance</code>, <code>GPUReliefShading</code>, <code>GPUTextureShading</code>, and <code>GPUSolarPosition</code></h3>
<p>Cartographic relief and terrain light in data space, for "sun and shadow" maps on DEM tiles. Every
style and sun value is a per-frame parameters write; none of them recompile the graph. Each class
takes the raster <code>grid</code> (its width and height size the kernels; the cell size and the latitude band
of the packers come from it), packed <code>parameters</code>, and a caller-owned <code>output</code> bag. Outputs are
float32 rasters, each with an optional <code>r32float</code> or <code>rgba32float</code> storage texture (channel 0);
the validity destination is <code>output.validity</code>.</p>
<ul>
<li><code>GPUTerrainHorizon</code> marches <code>directionCount</code> (4 to 64) azimuth sectors per pixel, one node per
sector, over a baked step schedule (<code>maximumRadius</code> pixels, optional geometric <code>stepGrowth</code>) with
bilinear samples, z factor, earth curvature, and an optional ground <code>maximumDistance</code>. It writes
a pixel-major horizon map (<code>horizon[pixel * directionCount + sector]</code>, degrees, sector <code>d</code> at
azimuth <code>d * 360 / directionCount</code>), the sky-view factor <code>1 - mean(sin(max(h, 0)))</code>, and positive
openness <code>mean(90 - h)</code>, all in <code>output</code>. Sky-view-only use needs no <code>output.horizon</code> buffer.
There are two sky-view factors and they are not interchangeable. <code>output.skyViewFactor</code> is the
solid-angle factor of Zakšek et al. (2011), <code>1 - mean(sin(max(h, 0)))</code>: the visible fraction of
the hemisphere, made for relief visualization. <code>output.irradianceSkyViewFactor</code> is the
cosine-weighted factor of Dozier and Frew (1990) for a horizontal receiver,
<code>mean(cos²(max(h, 0)))</code>: the fraction of isotropic diffuse irradiance received, which is what
<code>GPUSolarIrradiance</code> needs. A uniform 30 degree horizon gives 0.50 and 0.75; an infinite plane
of slope <code>s</code> gives <code>(1 + cos(s)) / 2</code> in the second. The irradiance factor is reduced from the
horizon map (the quantised one when <code>output.horizon</code> is <code>'unorm16'</code>, error below 3e-5; a
transient float32 map when <code>output.horizon</code> is not bound). Sector azimuths are ground
azimuths on any cell shape: on anisotropic cells (<code>'geographic'</code> off the equator, or non-square
grid cells) each ray's pixel step is <code>normalize(groundDirection / groundCell)</code> at the pixel's own
row, so a 45 degree sector at 60 N steps about two columns per row instead of along the pixel
diagonal (a 26.6 degree ground ray). The cell size is not re-evaluated along a ray; at 60 N and
30 km that leaves a 0.25 degree bearing and 0.14% distance error. Options:
<ul>
<li><code>algorithm: 'sweep'</code> replaces the per-pixel march with an exact upper-hull sweep (Stewart 1998
style) over digital lines through pixel centres: amortised O(1) per pixel and sector, equal
to brute force over the same samples, 4x faster at radius 256 and 36x at full-tile radius on
1024² (16 sectors). It is nearest-pixel sampling of the ray, not an exact horizon of the
surface: each sample takes the elevation of a pixel centre on the digital line, whose lateral
offset from the ray through the pixel's own centre is below one pixel (up to 0.86 px at line
slope 0.3), and its distance is measured along the ideal ray (<code>k · hypot(1, slope)</code> cells),
not to that centre. A sample one cell ahead and 10 m higher on 10 m cells reads 41.8° at line
slope 0.5, where centre-to-centre geometry gives 45.0° (side neighbour) or 35.3° (diagonal).
Sky-view
factors differ from the bilinear march by about 0.01 on rough terrain. The sweep has a large
fixed cost per pixel and sector: it wins at large radii (1024² at radius 1023: 41 ms against
about 1300 ms; 512² at full radius: 36 against 109 ms) and loses at small ones (512² at radius
128: 60–125 ms against about 20 ms). Prefer the march for small radii and the sweep near the
full tile radius. One line family has one pixel slope, so on anisotropic cells the sweep uses
the ground cell of row <code>height / 2</code> for every row; on a <code>'geographic'</code> tile the other rows see
sectors rotated by up to about <code>tan(lat) * halfSpan / 2</code> radians (0.44 degrees at the edges of
a 1 degree tall tile at 60 N).
For mosaics, select <code>parameterLayout: 'sweep'</code> and pack <code>sweepOrigin: [column, row]</code> in settings
to anchor digital-line phase relative to the common <code>sweepSourceGrid</code>. Placement and reference
cells update per frame without changing shader source. A level number does not determine exact
anisotropic downsampling; supply overview pixel coordinates. Standard settings keep the local
sampling model and refuse a sweep halo even when their view has spare capacity.</li>
<li><code>horizonFormat: 'unorm16'</code> halves the horizon map (two 16-bit codes per <code>uint32</code>, 0.00275 degree
steps, code 0 = nodata; <code>unpackGPUTerrainHorizonUnorm16</code> decodes on the CPU). <code>GPUSolarShadowMask</code>
and <code>GPUSolarIrradiance</code> read it.</li>
<li><code>output.negativeOpenness</code> is openness of the inverted DEM (Yokoyama), and
<code>output.anisotropicSkyViewFactor</code> is
RVT's weighted SVF <code>1 - sum(w sin h+) / sum(w)</code>, <code>w = (1 - wMin) cos((a - A)/2)^level + wMin</code>,
computed exactly as RVT's <code>sky_view_factor_compute</code>. <code>rvtDirectionDegrees</code> (<code>A</code>) uses RVT's
direction convention, so the same number means the same direction as RVT's <code>asvf_dir</code>: angles
run counterclockwise from north (90 west, 270 east), and the default 315 is RVT's default, which
is compass north-east. <code>a</code> is each sector's RVT angle, <code>(360 - t) mod 360</code> for compass sector
azimuth <code>t</code>. <code>anisotropyLevel</code> is RVT's integer <code>a_poly_level</code> with RVT's signed power (presets:
low 4 with minimum weight 0.4, high 8 with 0.1). Parameter slots 8-10 hold them per frame
(<code>parameters</code> must then hold 12 floats). This is the only counterclockwise angle in gpu-terrain; sun
azimuths already match RVT's compass <code>shadow_az</code>. In compass terms, independent of RVT: the
sector at compass azimuth <code>(360 - A) mod 360</code> gets the largest weight, so <code>A = 315</code> weights the
north-east sky and <code>A = 90</code> the west. This is checked against unmodified rvt-py 2.2.1
(<code>test/oracles/terrain-sky-view-rvt.py</code>): RVT direction <code>i</code> has angle <code>i * 360 / n</code> and looks at
the pixel offset <code>(-cos, -sin) * r</code> over (rows, columns) of a north-up array, which is
counterclockwise from north; a wall to the north, west, south, east or north-east of a pixel
darkens it most at <code>A = 0, 90, 180, 270, 315</code>, in RVT and here, on north-up and rows-north
grids. RVT does not wrap <code>a - A</code>, so odd levels are not periodic in <code>A</code>; the kernel follows.</li>
<li>Agreement with RVT in numbers: RVT samples whole pixels (1 to the radius on the axes, <code>(k, k)</code>
on the diagonals, a rounded staircase in between, each at its centre-to-centre distance) and
reflect-pads the array by the radius. Where the kernel reads the same samples (the march with
4 sectors, the sweep with 4 or 8, any plane with up to 8) the sky-view factor and the
anisotropic factor agree with RVT to 3e-7 and both openness outputs to 3e-5 degrees, away from
the edge band. Otherwise the two differ by sampling, not by definition: on a plane of gradient
0.5 with 16 sectors the march equals the closed form (openness 90), RVT reads a sky-view factor
0.022 and an openness 3.3 degrees lower, and the sweep 0.019 and 2.6 degrees lower. Inside the
edge band a ray here stops at the edge, where RVT sees mirrored terrain.</li>
<li>Convert compass azimuth <code>t</code> to <code>rvtDirectionDegrees</code> with <code>(360 - t) mod 360</code>.
Non-integer levels throw.</li>
</ul>
</li>
<li><code>GPUSolarShadowMask</code> reads the horizon map and a per-frame sun: it interpolates the horizon at
the sun azimuth and writes <code>output.sunVisibility</code>, the solar-disk area fraction above the horizon
(soft penumbra from the disk's angular radius, hard when 0). With <code>slope</code> (Horn or compatible
slope in degrees) and <code>aspect</code> it also writes <code>output.illumination = ambient * svf + sun * sunVisibility * max(cos(incidence), 0)</code>. <code>horizon</code>, <code>slope</code>, <code>aspect</code>, and <code>skyViewFactor</code> are inputs. One frame
costs two reads per pixel.</li>
<li><code>GPUTerrainCastShadow</code> casts one sun's shadow with no horizon map: an exact sweep along the
per-frame sun azimuth gives the horizon in that direction, then the same solar-disk penumbra as
<code>GPUSolarShadowMask</code>; it writes <code>output.sunVisibility</code>, <code>output.horizonAngle</code>, and
<code>output.validity</code>. The CPU packer <code>getGPUTerrainCastShadowParameterValues(settings, grid)</code>
computes the line geometry, so moving the sun never recompiles. The packer also stores the sun's
ground direction and takes no row direction or cell size mode: the contributor mirrors the line
for its <code>rowDirection: 'north'</code> and, on anisotropic cells, turns the direction into a pixel slope
with its own <code>cellSizeMode</code> and the ground cell of row <code>height / 2</code>. Use it when only one sun
matters and a full horizon map is too large.
This middle-row model is local to the window. Seamless mosaics require explicit
<code>parameterLayout: 'sweep'</code>, shared source-grid/reference settings, and per-frame window origins;
<code>getHaloStage()</code> then returns the chosen radius. Standard settings refuse a halo claim even
with a padded parameter view. See the cast-shadow API section below for its 32-value layout.
The sweep follows a Bresenham-style digital line family through cell centres, rather than
bilinearly sampling an arbitrary continuous azimuth. For native <code>r.sunmask -z</code> parity on
finite square metric grids, use cardinal azimuths, positive altitude, zero curvature,
<code>angularRadiusDegrees: 0</code>, and a radius covering the whole domain. The comparison then
reduces, away from exact grazing, to <code>max((z_i-z_0)/d_i) > tan(altitude)</code>.
The GPU hard step requires <code>altitude > horizonAngle</code>, so equality is shadowed;
GRASS requires terrain strictly above the solar ray, so mathematical equality is sunlit.
Exact grazing therefore needs a separately specified tie convention. The <code>-z</code> flag makes
GRASS include zero-elevation terrain. Other azimuths can use different digital lines;
this is a sampling difference, not a floating-point error allowance.</li>
<li><code>GPUSolarIrradiance</code> integrates a sun path over a horizon map: <code>output.sunHours</code> (disk-visible
hours) and <code>output.insolation</code> (Wh/m², direct normal irradiance times visibility times cos incidence, plus an
optional diffuse term <code>diffuseIrradiance * skyViewFactor * duration</code>). Bind the horizon's
<code>output.irradianceSkyViewFactor</code> as <code>skyViewFactor</code>, not its solid-angle <code>output.skyViewFactor</code>,
which understates diffuse energy (50 instead of 75 Wh/m² for 100 W/m² over one hour under a
uniform 30 degree horizon). The diffuse term is for a horizontal receiver. <code>slope</code> (Horn or
compatible slope in degrees) and <code>aspect</code> enter the direct term only, and no
<code>(1 + cos(slope)) / 2</code> factor is added because a horizon
measured on the same terrain already contains the receiver's own slope. Terrain-reflected
radiation is not modelled. <code>getGPUSolarIrradianceSunTable</code> samples
<code>getSolarPosition</code> over a day or a date range (Meinel clear-sky DNI with Kasten–Young air mass by
default). The last row covers any remaining positive interval, including a partial step.
<code>samplesPerNode</code> splits long tables across dispatches while preserving the float32 sums in
table order. Each submission starts both sums from zero.</li>
<li><code>GPUReliefShading</code> computes a hillshade from up to 8 lights with fixed weights or the USGS
multidirectional oblique weighting (<code>lights: 'mdow'</code>, per-pixel <code>sin^2(aspect - azimuth)</code> as in
GDAL <code>-multidirectional</code>). It writes <code>output.hillshade</code>, and blends a Swiss/Imhof relief
(<code>output.relief</code> luminance and packed RGBA8 <code>output.color</code>, plus <code>output.validity</code>) from the hillshade, an optional sky-view factor, an optional texture shade, an
elevation tint ramp of up to 8 stops, and a warm-lit/cool-shaded aspect tint. Imhof options:
<code>lightWeighting: 'imhof-swing'</code> swings each light toward the
slope's side by up to <code>imhofSwingDegrees</code> (default 65), an optional <code>curvature</code> raster adds
<code>curvatureStrength * curvature</code>, and <code>contrastStrength</code> with
<code>contrastLowElevation</code>/<code>contrastHighElevation</code> raises contrast with elevation. Zero values keep the
previous output bit for bit.</li>
<li><code>GPUTextureShading</code> approximates Leland Brown's texture shading (fractional Laplacian
<code>|f|^alpha</code>) with a cascade of separable Gaussian levels (<code>sigma_k = baseSigma * 2^k</code>) summed as
weighted band differences. Nodata uses normalized convolution. <code>detail</code> (alpha), the band
weights, and gain are per frame; it writes <code>output.textureShade</code> and <code>output.validity</code>.
<code>hasNodata: false</code> (default <code>true</code>) promises an all-valid
elevation and blurs one channel instead of value plus validity, which is exact and about halves
the blur cost. <code>downsampleLevels</code> (default <code>true</code>) computes levels with incremental sigma of at
least 4 pixels on a 2x decimated grid and upsamples bilinearly; output stays within 1% of the exact
output range (measured 0.1-0.27%), and <code>false</code> restores the exact full-resolution cascade.
For tiles, use <a href="/luma-contributors/docs/api/gpu-terrain/concepts#grid-metrics-and-texture-shading-tiles"><code>getCommandNodesForTile(graph, expandedOrigin)</code></a>:
the expanded window's integer column <strong>and</strong> row, measured from one common source-pixel origin,
must each be divisible by <code>2 ** levelScaleLog2[levelCount - 1]</code>, the largest decimated scale.
Supply at least <code>requiredHalo</code> source pixels around the retained core and use identical cascade
settings across tiles. With <code>downsampleLevels: false</code>, that scale is 1 and any integer origin
works. Physical source edges retain replicated-edge sampling. The radius-only halo assembler
sees the support radius and cannot inspect or validate the two-axis decimation phase.</li>
<li><code>GPUSolarPosition</code> evaluates the NOAA solar position for every row of a longitude/latitude
column at one per-frame instant. It has no grid (it takes positions): <code>parameters</code> holds the time
and <code>output</code> the azimuth, altitude (with optional refraction), and a daylight flag.
Select at least one of <code>output.azimuth</code>, <code>output.altitude</code> or <code>output.daylight</code>, for example
<code>output: {altitude}</code> with one float32 degree value per position row. An empty output bag is rejected.
<code>getSolarPosition</code> is the float64 CPU version used to drive the shadow mask.
Both use the <strong>NOAA daily spreadsheet's Meeus-based approximation</strong>, without observer parallax,
rather than NREL SPA. <a href="https://gml.noaa.gov/grad/solcalc/calcdetails.html">NOAA's published accuracy</a>
is about one minute for sunrise/set within ±72° latitude and ten minutes outside; NOAA does
not give a universal 0.01° angular guarantee. Float32 orbital-angle error increases with time
from J2000, and azimuth is ill-conditioned near zenith/nadir. Time is transported as separate
whole days and day fraction. <code>daylight</code> compares <strong>geometric sun-center altitude</strong> with a strict
<code>></code> threshold (default −0.833°), independently of the optional refraction applied to <code>altitude</code>.
Near that threshold, NOAA and SPA can legitimately produce different daylight flags.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getSolarPosition,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainHorizon,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSolarShadowMask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSolarShadowMaskParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> horizonParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shadowParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> horizon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// width * height * 16 float32 angles, pixel-major then bin.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> skyViewFactor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slope</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> aspect</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> illumination</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> longitude</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 8.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  latitude</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 46.8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sun</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getSolarPosition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Date.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">now</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(), longitude, latitude);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Local east/north metre coordinates: +Y is true north; rows advance south.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainHorizon</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: horizonParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    stepGrowth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {horizon, skyViewFactor}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSolarShadowMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    horizon,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: shadowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    slope,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    aspect,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    skyViewFactor,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {illumination}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">shadowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUSolarShadowMaskParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    azimuthDegrees: sun.azimuthDegrees,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    altitudeDegrees: sun.altitudeDegrees,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    ambientIntensity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.3</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Solar azimuth is clockwise from <strong>true north</strong>. Terrain lighting on a rotated uniform grid is
clockwise from <strong>grid north</strong>, the decreasing-row direction for rows south or the increasing-row
direction for rows north. Both solar examples use a true-north-aligned grid, where the bearings
agree. On a rotated grid, convert the sun bearing into the resolved grid frame before packing:
if grid north is 45° east of true north, a true-east sun at 90° needs grid bearing 45°.</p>
<p>The horizon map needs <code>width * height * directionCount * 4</code> bytes in one binding (268 MB for a
2048² tile with 16 sectors). The contributor checks <code>maxStorageBufferBindingSize</code>. For seamless
march mosaics, pass <code>horizon.getHaloStage()</code> to the published halo assembler: it returns
<code>{requiredHalo: maximumRadius + 1}</code>. This is a conservative halo for bilinear sampling. Only
positive-weight corners must be valid. At a pixel center the sample uses just that pixel.
Horizon instances expose no <code>requiredHalo</code> field.
For sweep, <code>getHaloStage()</code> returns <code>{requiredHalo: maximumRadius}</code> with explicit
<code>parameterLayout: 'sweep'</code>. Both algorithms require that layout for geographic or Web Mercator
halos. It uses a common source-row georeference and the integer source row, so independently
rounded tile edges cannot change which side of a distance cutoff contains a sample. Standard
geographic settings remain usable on whole windows but refuse a halo claim. The march radius
is at most <code>Number.MAX_SAFE_INTEGER - 1</code>, keeping its extra halo cell representable. The
constructor captures that radius; reusing or changing the original props cannot shrink a live halo.</p>
<p>Pack <code>{sweepReferenceCellSize: [groundCellX, groundCellY], sweepSourceGrid, sweepOrigin}</code> with
<code>getGPUTerrainHorizonParameterValues(settings, windowGrid)</code> and pass a view of at least 24 values
with <code>parameterLayout: 'sweep'</code>. <code>GPU_TERRAIN_HORIZON_SWEEP_PARAMETER_LENGTH</code> is 24: base values
0..7, anisotropy 8..11, reference ground cells 12..13, origin coordinates modulo 65536 at 14..15,
source cell sizes 16..17, source north/south edges 18..19, source height and window source-row
offset 20..21, reserved zeros 22..23. The source height is at most 16777215 and the entire window
must lie inside the source grid. Origin defaults to [0, 0] relative to that shared overview grid.
Choose reference ground cells at a fixed mosaic location; use the same source grid and reference
pair for every window and update them consistently per frame. Both cells must remain finite and
positive after float32 packing. The CPU oracle rounds reference components to those same bytes
before curvature selection, retaining the nearest sample on a tie. Comparisons allow ordinary
float32 numerical tolerance. Existing 8- and 12-value settings remain usable in oversized targets;
neither the packer nor the contributor interprets padding as shared-reference data.</p>
<p>March samples split the ray displacement into integer and fractional parts before adding the
integer pixel origin. Bounds checks, validity corners and interpolation use that split in both
the fused and per-sector paths, so changing the window-local coordinate magnitude cannot change
which no-data corner is checked.</p>
<p>March construction bounds <code>stepDistances</code> by the ceiling of the pixel-centre diagonal (at least
one). This filters the original schedule without adding an off-schedule endpoint. Sweep exposes
an empty <code>stepDistances</code> array and constructs no march schedule or WGSL distance literals.
The standalone <code>getGPUTerrainHorizonStepDistances(radius, growth, maximumSampleDistance?)</code>
retains the full schedule by default; supply the optional bound to limit materialization.</p>
<p>Typical 2048² timings on an Apple-silicon laptop are about 100 ms for the horizon
(16 sectors, radius 256, growth 1.1), 3.4 ms per frame for the shadow mask, 3.7 ms for relief
shading, and 28 ms for six-level texture shading.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainHorizon,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSolarIrradianceSunTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUSolarIrradianceParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUSolarIrradiance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Local east/north metre coordinates: +Y is true north; rows advance south.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7680</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> irradianceParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> irradianceSkyViewFactor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slope</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> aspect</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sunHours</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> insolation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> horizon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ceil(width * height * 16 / 2) uint32 words (two angles per word).</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainHorizon</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumRadius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1023</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    algorithm: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sweep'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    horizonFormat: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'unorm16'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {horizon, irradianceSkyViewFactor}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">counts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">formats</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUSolarIrradianceSunTable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  longitude: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  latitude: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">46.8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  start: Date.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">UTC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2026</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">21</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  end: Date.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">UTC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2026</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">22</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Four float32 elements per allocated row; counts distinguish live rows from storage capacity.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sunTableBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sun-table'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: formats.sunTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: counts.sampleCapacity </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: values.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, counts.sampleCapacity </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">irradianceParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUSolarIrradianceParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({sampleCount: counts.sampleCount})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSolarIrradiance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    directionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    horizonFormat: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'unorm16'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    horizon,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sunTable: sunTableBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sampleCapacity: counts.sampleCapacity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: irradianceParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    slope,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    aspect,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    skyViewFactor: irradianceSkyViewFactor,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {sunHours, insolation}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>The builder returns <code>values</code>, <code>counts</code> and <code>formats</code>: <code>counts.sampleCount</code> is the active row count,
<code>counts.sampleCapacity</code> the allocated complete-row count, and <code>formats.sunTable</code> is <code>'float32'</code>.
Each row has four scalar elements. The builder measures steps and the final partial row relative
to the start, so sub-millisecond durations are independent of the Unix timestamp's precision.
Every row duration must remain finite and positive when packed as float32 hours. A supplied builder target
may have partial trailing-row padding. Upload only <code>values.subarray(0, counts.sampleCapacity * 4)</code>
to omit that padding from the imported view. The per-frame active count must be a nonnegative integer
exactly representable in float32, no larger than the capacity. The total index limit is
<code>MAXIMUM_GPU_SOLAR_IRRADIANCE_SAMPLE_COUNT = 1073741824</code> (<code>2^30</code>) rows at scalar binding offset
zero. For nonempty tables the final scalar lane <code>offset + 4 * count - 1</code> must be at most
<code>4294967295</code>, where <code>count</code> is the allocated <code>sampleCapacity</code> in rows and <code>offset</code> is the sun-table
view's scalar binding offset. A nonzero offset lowers the allowed capacity. This limit applies to the
whole table, and splitting it with <code>samplesPerNode</code> does not raise it. Device buffer and storage
binding limits can be smaller. Destroy <code>sunTableBuffer</code> after the compiled graph that uses it.</p>
<p>At 1024² with 16 sectors the sweep horizon takes 41 ms at full radius (98.6 ms at radius 256), and
a 288-sample day of irradiance takes about 29 ms.</p>
<p>Read a packed <code>'unorm16'</code> horizon directly from buffer bytes with the bounded public decoder:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {unpackGPUTerrainHorizonUnorm16} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> horizonBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Packed map starts at byte zero in this buffer.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> directionCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> angleCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> width </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> height </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> directionCount;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> degrees</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> unpackGPUTerrainHorizonUnorm16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {bytes: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> horizonBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  angleCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>The element count is the number of angles, with two angles per uint32 word. The decoder returns
degrees in pixel-major, then direction-bin order; code 0 becomes NaN. It preserves a byte view's
offset and length and rejects partial words or insufficient storage. For a suballocated map,
read just its byte range before decoding, rather than the entire backing buffer.</p>
<h4 id="gputerrainhorizon"><code>GPUTerrainHorizon</code></h4>
<p>Marches 16 azimuth sectors from every cell over an elevation grid to find horizon angles, then reduces them to sky-view factor and openness.</p>
<p>The packer returns 8 base, 12 anisotropic, or 24 sweep float32 elements. Allocate at least 12
when setting <code>rvtDirectionDegrees</code> or another anisotropy field; a supplied target of at least 12
also selects the anisotropic layout. Explicit <code>sweepReferenceCellSize</code> and <code>sweepSourceGrid</code>
select 24 elements; padded ordinary settings do not select sweep. Size a parameter buffer from
the returned array length when the settings can select different layouts.</p>
<p><code>rvtDirectionDegrees</code> sets the anisotropy direction counterclockwise from grid north.
Sector azimuths and solar bearings remain clockwise.</p>
<p><a href="/luma-contributors/fn/horizon-angles">View Horizon angles and sky view (result)</a></p>
<p>{/* parameters: GPUTerrainHorizon generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainhorizon-parameters"><code>GPUTerrainHorizon</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainHorizon</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainHorizonParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_HORIZON_PARAMETER_LENGTH</code> (8) for base settings; <code>GPU_TERRAIN_HORIZON_ANISOTROPIC_PARAMETER_LENGTH</code> (12) with any anisotropy field or a target of at least 12 elements; <code>GPU_TERRAIN_HORIZON_SWEEP_PARAMETER_LENGTH</code> (24) with explicit sweep settings <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainHorizonParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier. Defaults to 1.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Earth curvature and refraction drop in 1/meters: a sample at ground distance <code>d</code> is lowered by <code>c * d^2</code>. See <code>getGPUTerrainCurvatureCoefficient</code>. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground search radius in meters; <code>&#x3C;= 0</code> searches the full pixel radius. Defaults to 0.</td>
</tr>
<tr>
<td><code>sweepReferenceCellSize</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Shared ground metres per overview pixel <code>[x, y]</code> for sweep geometry and curvature decisions. Use the same positive finite pair for every window of a mosaic, including the whole-grid evaluation. Required for a seamless sweep halo in latitude-dependent cell-size modes. With <code>sweepSourceGrid</code>, packs the explicit 24-value sweep layout; this pair occupies 12..13.</td>
</tr>
<tr>
<td><code>sweepOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Source-window origin in overview pixels, relative to <code>sweepSourceGrid</code>; per frame. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>sweepSourceGrid</code> (optional)</td>
<td><code>GPURasterMetadata</code></td>
<td>Shared full overview grid for row spacing and distance cutoffs; required with sweep settings. Every window uses the same source grid per frame. Its height is at most 16777215 so global source rows can be combined exactly as integers before conversion to float32.</td>
</tr>
<tr>
<td><code>rvtDirectionDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Direction of maximum weight for <code>anisotropicSkyViewFactor</code>, in RVT's convention: the same number as RVT's <code>asvf_dir</code> / <code>a_main_direction</code> means the same direction. RVT direction angles run counterclockwise from north (0 north, 90 west, 180 south, 270 east), so <code>A</code> is compass azimuth <code>(360 - A) mod 360</code>. Defaults to <code>GPU_TERRAIN_HORIZON_DEFAULT_ANISOTROPY_AZIMUTH_DEGREES</code> (315, RVT's default, which is compass north-east). This is the only counterclockwise angle in gpu-terrain: sector azimuths, sun azimuths and aspect are compass azimuths, clockwise from north.</td>
</tr>
<tr>
<td><code>anisotropyLevel</code> (optional)</td>
<td><code>number</code></td>
<td>Weight exponent of <code>anisotropicSkyViewFactor</code>: a non-negative integer, RVT's <code>a_poly_level</code>. RVT's presets are low (level 4, minimum weight 0.4) and high (level 8, minimum weight 0.1). The power is signed as in RVT, <code>cos((a - A) / 2)^level</code>, so an odd level gives a weight below the minimum weight on the far side of the main direction, exactly like RVT. Defaults to <code>GPU_TERRAIN_HORIZON_DEFAULT_ANISOTROPY_LEVEL</code>.</td>
</tr>
<tr>
<td><code>anisotropyMinimumWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Weight floor of <code>anisotropicSkyViewFactor</code> in <code>[0, 1]</code> (RVT: low 0.4, high 0.1). Defaults to <code>GPU_TERRAIN_HORIZON_DEFAULT_ANISOTROPY_MINIMUM_WEIGHT</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-22">How it computes</h4>
<p>{/* lens:GPUTerrainHorizon */}</p>
<p><a href="/luma-contributors/fn/horizon-angles">View Horizon angles and sky view (datum)</a></p>
<p><a href="/luma-contributors/fn/horizon-angles">View Horizon angles and sky view (formula)</a></p>
<p><a href="/luma-contributors/fn/horizon-angles">View Horizon angles and sky view (kernel)</a></p>
<p><a href="/luma-contributors/fn/horizon-angles">View Horizon angles and sky view (graph)</a></p>
<h4 id="gpusolarshadowmask"><code>GPUSolarShadowMask</code></h4>
<p>Turns a horizon map and a sun position into the visible fraction of the solar disk for every cell.</p>
<p><a href="/luma-contributors/fn/solar-shadow-mask">View Solar shadow mask (result)</a></p>
<p>{/* parameters: GPUSolarShadowMask generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpusolarshadowmask-parameters"><code>GPUSolarShadowMask</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSolarShadowMask</code>.</p>
<ul>
<li>Packer: <code>getGPUSolarShadowMaskParameterValues(settings)</code>, writes <code>GPU_SOLAR_SHADOW_MASK_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSolarShadowMaskParameterValues</code>:</p>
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
<td><code>azimuthDegrees</code></td>
<td><code>number</code></td>
<td>Direction of the sun, degrees clockwise from north. See <code>getSolarPosition</code>.</td>
</tr>
<tr>
<td><code>altitudeDegrees</code></td>
<td><code>number</code></td>
<td>Elevation of the sun center above the astronomical horizon in degrees.</td>
</tr>
<tr>
<td><code>angularRadiusDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Angular radius of the solar disk in degrees: 0 gives hard shadows. Defaults to <code>GPU_SOLAR_DISK_ANGULAR_RADIUS_DEGREES</code>.</td>
</tr>
<tr>
<td><code>sunIntensity</code> (optional)</td>
<td><code>number</code></td>
<td>Direct light multiplier for <code>illumination</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>ambientIntensity</code> (optional)</td>
<td><code>number</code></td>
<td>Ambient light multiplier for <code>illumination</code>, scaled by the sky-view factor. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-23">How it computes</h4>
<p>{/* lens:GPUSolarShadowMask */}</p>
<p><a href="/luma-contributors/fn/solar-shadow-mask">View Solar shadow mask (datum)</a></p>
<p><a href="/luma-contributors/fn/solar-shadow-mask">View Solar shadow mask (formula)</a></p>
<p><a href="/luma-contributors/fn/solar-shadow-mask">View Solar shadow mask (kernel)</a></p>
<p><a href="/luma-contributors/fn/solar-shadow-mask">View Solar shadow mask (graph)</a></p>
<h4 id="gputerraincastshadow"><code>GPUTerrainCastShadow</code></h4>
<p>Computes the visible fraction of the solar disk per cell with one hull sweep toward the sun, without a horizon map.</p>
<p>Cast-shadow instances expose no <code>requiredHalo</code> field. Use <code>castShadow.getHaloStage()</code> with
<code>parameterLayout: 'sweep'</code>: it returns <code>{requiredHalo: maximumRadius}</code> only for the explicit
shared-source model. The standard 16-value model has window-relative digital-line phase and a
window-local reference row, so padding alone cannot make its results seamless. Its halo method
throws, including when the parameter view has 32 or more words.</p>
<p>For a mosaic, pack <code>sweepReferenceCellSize: [groundCellX, groundCellY]</code>, <code>sweepSourceGrid</code>, and
each window's <code>sweepOrigin</code> alongside the sun settings. The origin is in overview pixels relative
to that common source grid, default [0, 0]. Use the same positive finite reference pair and source
grid for every window (including whole-grid comparisons), and update them consistently per frame.
The source grid's height is at most 16777215, and every window must fit inside it. This anchors
the digital-line phase, curvature decisions and source-row spacing for geographic/Web Mercator
angles and distance cutoffs. Sun and placement updates reuse the same compiled graph.</p>
<p>Those explicit settings make <code>getGPUTerrainCastShadowParameterValues(settings, windowGrid)</code> return
<code>GPU_TERRAIN_CAST_SHADOW_SWEEP_PARAMETER_LENGTH</code> (32) values: the existing solar fields in 0..15,
reference ground cells 16..17, origin modulo 65536 in 18..19, source native cell sizes 20..21,
source north/south edges 22..23, source height and window source-row offset 24..25, reserved zeros
26..31. Ordinary settings still write only 16 values, even in larger caller-owned targets;
spare capacity never selects a layout. Set the same explicit <code>maximumRadius</code> for all mosaic
windows: its default, the window diagonal, varies with window size. Keep only the core outputs
covered by the returned halo. Float32 numerical comparisons use a tolerance rather than requiring
bit-identical angles; visibility near an exact solar-disk boundary retains the documented tie rule.</p>
<p><a href="/luma-contributors/fn/terrain-cast-shadow">View Terrain cast shadow (result)</a></p>
<p>{/* parameters: GPUTerrainCastShadow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerraincastshadow-parameters"><code>GPUTerrainCastShadow</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainCastShadow</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainCastShadowParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH</code> (16) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainCastShadowParameterValues</code>:</p>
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
<td><code>azimuthDegrees</code></td>
<td><code>number</code></td>
<td>Direction of the sun, degrees clockwise from north. See <code>getSolarPosition</code>.</td>
</tr>
<tr>
<td><code>altitudeDegrees</code></td>
<td><code>number</code></td>
<td>Elevation of the sun center above the astronomical horizon in degrees.</td>
</tr>
<tr>
<td><code>angularRadiusDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Angular radius of the solar disk in degrees: 0 gives hard shadows. Defaults to <code>GPU_SOLAR_DISK_ANGULAR_RADIUS_DEGREES</code>.</td>
</tr>
<tr>
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier. Defaults to 1.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Earth curvature and refraction drop in 1/meters, see <code>GPUTerrainHorizonSettings</code>. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground search radius in meters; <code>&#x3C;= 0</code> is unlimited. Defaults to 0.</td>
</tr>
<tr>
<td><code>sweepReferenceCellSize</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Shared positive ground metres per overview pixel <code>[x, y]</code> for line geometry and curvature. Together with <code>sweepSourceGrid</code>, selects the 32-value sweep layout (this pair is at 16..17). Use the same pair in every window of a mosaic and update it consistently per frame.</td>
</tr>
<tr>
<td><code>sweepOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Per-frame window origin in overview pixels relative to <code>sweepSourceGrid</code>. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>sweepSourceGrid</code> (optional)</td>
<td><code>GPURasterMetadata</code></td>
<td>Common full overview grid for row spacing and distance cutoffs. Required with sweep settings; its height is at most 16777215, and every window must lie inside it. Use the same grid in each window, including the whole-grid evaluation.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-24">How it computes</h4>
<p>{/* lens:GPUTerrainCastShadow */}</p>
<p><a href="/luma-contributors/fn/terrain-cast-shadow">View Terrain cast shadow (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-cast-shadow">View Terrain cast shadow (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-cast-shadow">View Terrain cast shadow (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-cast-shadow">View Terrain cast shadow (graph)</a></p>
<h4 id="gpuincrementalterraincastshadow"><code>GPUIncrementalTerrainCastShadow</code></h4>
<p><code>GPUIncrementalTerrainCastShadow</code> updates persistent hard-sun visibility and validity rasters
after terrain edits. Add it with <code>graph.add(new GPUIncrementalTerrainCastShadow(props))</code>, then
compile the graph. Construction fixes the grid, buffer bindings, band calibration and
<code>maximumRadius</code>. Elevation, validity, edit bounds and packed solar settings can change on replay.</p>
<p>Supply a whole-grid, row-major float32 elevation buffer band with optional raw nodata,
calibration and uint32 validity. Use an axis-aligned grid with east-advancing columns, either row
direction and constant horizontal spacing in metres. Rectangular cells are supported. Declared
CRS metadata must establish metre units on both horizontal axes. For a local grid without CRS
metadata, supply the affine in metres. Convert projected-foot coordinates and repack the solar
parameters before construction. <code>cellSizeMode</code> defaults to <code>'uniform'</code>. Each axis is limited to
32,767 cells, and the grid is limited to 33,554,432 cells. Aligned storage bindings and dispatch
must also fit the device limits.</p>
<p>Pack solar settings with <code>getGPUTerrainCastShadowParameterValues(settings, grid)</code>. Set
<code>angularRadiusDegrees: 0</code> explicitly and omit the shared-source sweep settings. The adapter uses
the standard 16-float layout. The caller supplies a coherent packet, including matching azimuth
and packed direction. <code>maximumRadius</code> is an integer from 1 to 256 pixels along the ideal digital
ray, inclusive. A positive <code>maximumDistance</code> also applies an inclusive ground-distance cutoff
in metres. Rays end at the boundary of the supplied DEM.</p>
<p>Allocate one row per cell in the imported, caller-owned <code>output.sunVisibility</code> and
<code>output.validity</code> buffers. Keep the cache buffers separate from inputs and all planning outputs.
Seed both caches by writing <code>[0, 0, width, height]</code> to <code>editBounds</code> and submitting. For replay,
write the updated elevation or validity, then four uint32 half-open edges in
<code>[minimumColumn, minimumRow, maximumColumn, maximumRow]</code> order. Cover every edit since the last
successful submission. Submit full-grid bounds whenever the solar settings change.</p>
<p>The GPU extends the rectangle away from the sun by the bounded ray reach. At <code>k</code> major steps,
the receiver can differ by up to <code>ceil(abs(slope) * k)</code> minor cells in the digital line family.
The GPU clips this conservative rectangle to the DEM, publishes the four edges in <code>pixelBounds</code>
and uses <a href="/luma-contributors/docs/api/analysis-core/dirty-region-invalidation">dirty-region invalidation</a> to select
intersecting 8×8 tiles. <code>tileMask</code> holds one uint32 flag per tile in row-major order, including
partial edge tiles. Selected cells read obstructions from the full DEM and overwrite both cache
words. Unselected tiles retain their words.</p>
<p>Visibility is 1 when a positive-altitude sun is strictly above the sampled horizon and 0 otherwise.
Invalid centres produce NaN and validity 0. Invalid obstructions are transparent. The bounded
scan ranks obstructions by float32 cross-products, retains the nearer sample on a tie and
computes the metric angle for the winner. Intermediate rises and cross-products must be finite.
The bounded scan and the full-grid hull can choose different winners for nearly tied obstructions
if rounding changes the ranking.</p>
<p>Each <code>status</code> field is one uint32 row. <code>count</code> is the selected tile count. <code>complete</code> certifies
the plan for the supplied ray after checks on edit order, finite solar fields, spacing, zero disk
radius and consistency of the packed slope, travel sign and pixel step. An empty valid edit
reports <code>complete = 1</code>. A rejected edit or packet reports <code>complete = 0</code> and <code>invalidCount = 1</code>.
Empty and rejected plans clear bounds, tile flags and count and preserve the caches. The caller
owns initialization, edit coverage, readback and resource lifetime.</p>
<p>{/* lens:GPUIncrementalTerrainCastShadow */}</p>
<p>{/* parameters: GPUIncrementalTerrainCastShadow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuincrementalterraincastshadow-parameters"><code>GPUIncrementalTerrainCastShadow</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUIncrementalTerrainCastShadow</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainCastShadowParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH</code> (16) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>azimuthDegrees</code>, <code>altitudeDegrees</code>, <code>angularRadiusDegrees</code>, <code>zFactor</code>, <code>curvatureCoefficient</code>, <code>maximumDistance</code>; other settings in the shared layout are ignored.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainCastShadowParameterValues</code>:</p>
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
<td><code>azimuthDegrees</code></td>
<td><code>number</code></td>
<td>Direction of the sun, degrees clockwise from north. See <code>getSolarPosition</code>.</td>
</tr>
<tr>
<td><code>altitudeDegrees</code></td>
<td><code>number</code></td>
<td>Elevation of the sun center above the astronomical horizon in degrees.</td>
</tr>
<tr>
<td><code>angularRadiusDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Set explicitly to 0 for this consumer.</td>
</tr>
<tr>
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier. Defaults to 1.</td>
</tr>
<tr>
<td><code>curvatureCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Earth curvature and refraction drop in 1/meters, see <code>GPUTerrainHorizonSettings</code>. Defaults to 0.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Ground search radius in meters; <code>&#x3C;= 0</code> is unlimited. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="gpusolarirradiance"><code>GPUSolarIrradiance</code></h4>
<p>Sums sun hours and insolation over a day or date range from a horizon map. Construction captures
the grid, table capacity, chunk size, and selected input and output views. Update the input buffers
to change sun rows or parameters between submissions.</p>
<p><code>estimatedCommandNodeCount</code> counts one shared accumulation node per chunk when hours or
insolation are requested, one validity node when requested, and one copy per requested texture.
Construction rejects counts above 32,768. A validity-only request uses one node.</p>
<p><code>output.sunHoursTexture</code> and <code>output.insolationTexture</code> each select one mip level and array layer.
When both are supplied, their destination subresources must be distinct. To write two layers of
one texture, use two views of the same graph texture handle.</p>
<p><a href="/luma-contributors/fn/solar-irradiance">View Solar irradiance (result)</a></p>
<p>{/* parameters: GPUSolarIrradiance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpusolarirradiance-parameters"><code>GPUSolarIrradiance</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSolarIrradiance</code>.</p>
<ul>
<li>Packer: <code>getGPUSolarIrradianceParameterValues(settings)</code>, writes <code>GPU_SOLAR_IRRADIANCE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSolarIrradianceParameterValues</code>:</p>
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
<td><code>sampleCount</code></td>
<td><code>number</code></td>
<td>Active rows in <code>[0, sampleCapacity]</code>, exactly representable in float32 and at most 1073741824.</td>
</tr>
<tr>
<td><code>angularRadiusDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Angular radius of the solar disk in degrees: 0 gives hard shadows. Defaults to <code>GPU_SOLAR_DISK_ANGULAR_RADIUS_DEGREES</code>.</td>
</tr>
<tr>
<td><code>diffuseIrradiance</code> (optional)</td>
<td><code>number</code></td>
<td>Diffuse horizontal irradiance of an open site in W/m^2, added while the sun is up and scaled by <code>GPUSolarIrradianceProps.skyViewFactor</code> when one is bound (the irradiance sky-view factor, not the solid-angle one). Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-25">How it computes</h4>
<p>{/* lens:GPUSolarIrradiance */}</p>
<p><a href="/luma-contributors/fn/solar-irradiance">View Solar irradiance (datum)</a></p>
<p><a href="/luma-contributors/fn/solar-irradiance">View Solar irradiance (formula)</a></p>
<p><a href="/luma-contributors/fn/solar-irradiance">View Solar irradiance (kernel)</a></p>
<p><a href="/luma-contributors/fn/solar-irradiance">View Solar irradiance (graph)</a></p>
<h4 id="gpumeanradianttemperature"><code>GPUMeanRadiantTemperature</code></h4>
<p>Estimate instantaneous outdoor mean radiant temperature for a standing person on a co-registered
raster grid. Supply a packed <code>uint32</code> building mask with identity calibration, zero for outdoor
cells and nonzero for buildings. The mask supports optional validity and a no-data value. Supply
the projected horizontal <code>irradianceSkyViewFactor</code> (mean cos² of the horizon angles) and current
<code>sunVisibility</code> (visible fraction of the solar disk). An optional <code>horizontalIrradiance</code> view supplies horizontal beam plus
sky-diffuse irradiance in W/m² before obstruction reflections. Without this view, the contributor
projects the beam from visibility and scales the open-site diffuse irradiance by the sky-view
factor. Set visibility to zero when the disk is fully below the horizon.</p>
<p>Pack weather with <code>getGPUMeanRadiantTemperatureParameterValues(settings)</code>. The three temperatures
are uniform across the grid for each submission. They range from 0 to 1,000 K, open-site irradiance
settings range from 0 to 10,000 W/m², and emissivities and albedos range from 0 to 1. Rewrite the
weather and illumination views together when the instant changes. Use <code>graph.add(producer)</code>.</p>
<p>The six-direction balance weights the four cardinal directions at 0.22 each and the upward and
downward directions at 0.06 each. It scales the weighted shortwave and longwave fluxes by 0.70
and 0.97, respectively. Mean radiant temperature in kelvin is the fourth root of that absorbed
flux divided by 0.97 times the Stefan–Boltzmann constant. The output subtracts 273.15 for °C.
Cardinal beam heating follows visible disk fraction even during a partially risen disk.
Horizontal beam projection is clamped at zero. Diffuse sky and modeled obstruction illumination
use the above-horizon sun-center convention. Ground reflection includes obstruction-reflected
shortwave. <a href="https://doi.org/10.1007/s00484-008-0162-7">Lindberg, Holmer and Thorsson (2008), Eqs. (1)–(7) and (11)</a></p>
<p>One equivalent uniform horizon partitions the upper hemisphere into sky and obstructions. Each
cardinal plane sees sky over the fraction <code>0.5 - (h + sin(h) cos(h)) / π</code>, where <code>h</code> is the
equivalent horizon angle. The default <code>obstructionModel: 'urban'</code> assigns wall properties to
the whole blocked fraction, including terrain in a mixed skyline. With <code>'terrain-only'</code>, the
blocked fraction uses ground properties and wall settings have no effect.</p>
<p>Provide caller-owned <code>output.temperature</code> and <code>output.validity</code> views matching the input cell
order and <code>output.status.approximation</code> as a one-word <code>uint32</code> view. Building cells and cells
with missing or invalid inputs receive NaN and validity zero. The status word is one on every
submission. Output views require disjoint logical ranges. Temperature and validity also require
disjoint aligned storage binding ranges. Grid dimensions are subject to uint32 and device
binding limits.</p>
<p>{/* lens:GPUMeanRadiantTemperature */}</p>
<h5 id="directional-surface-exchange">Directional surface exchange</h5>
<p>The equivalent-horizon model above is the default. To supply directional temperatures and
separate terrain and building obstruction fractions, pass <code>directionalSurfaces</code> as a packed
<code>GraphDataView&#x3C;'float32x4'></code> with exactly <code>6 * grid.width * grid.height</code> rows. Store the six rows
for each cell consecutively in grid storage order. Use <code>obstructionModel: 'urban'</code> or omit it.</p>
<table>
<thead>
<tr>
<th>Panel</th>
<th>X</th>
<th>Y</th>
<th>Z</th>
<th>W</th>
</tr>
</thead>
<tbody>
<tr>
<td>Up</td>
<td>Terrain fraction</td>
<td>Building fraction</td>
<td>Terrain temperature (K)</td>
<td>Building temperature (K)</td>
</tr>
<tr>
<td>North</td>
<td>Terrain fraction</td>
<td>Building fraction</td>
<td>Terrain temperature (K)</td>
<td>Building temperature (K)</td>
</tr>
<tr>
<td>East</td>
<td>Terrain fraction</td>
<td>Building fraction</td>
<td>Terrain temperature (K)</td>
<td>Building temperature (K)</td>
</tr>
<tr>
<td>South</td>
<td>Terrain fraction</td>
<td>Building fraction</td>
<td>Terrain temperature (K)</td>
<td>Building temperature (K)</td>
</tr>
<tr>
<td>West</td>
<td>Terrain fraction</td>
<td>Building fraction</td>
<td>Terrain temperature (K)</td>
<td>Building temperature (K)</td>
</tr>
<tr>
<td>Down</td>
<td>Ground temperature (K)</td>
<td>Ignored</td>
<td>Ignored</td>
<td>Ignored</td>
</tr>
</tbody>
</table>
<p>Use nonnegative fractions projected onto the full receiving panel. The upper hemisphere occupies
the entire up panel and half of each cardinal panel. The two stored <code>float32</code> obstruction
fractions must total at most 1 for up and 0.5 per cardinal panel, before rounding their sum.
The remainder of that upper portion sees sky. Ground fills the down panel and the lower half
of each cardinal panel. The down temperature and every temperature with a positive obstruction
fraction must be finite and in [0, 1,000] K. Temperature lanes for zero fractions are ignored.</p>
<p>Terrain uses ground emissivity and albedo. Buildings use wall emissivity and albedo. This
approximation assumes isotropic sky diffuse and uniform illumination of equivalent obstructions.
Open-sky longwave is the sole source for building-wall reflection on all five upper portions,
including where direct sky coverage is zero. A blackbody 300 K enclosure with zero shortwave
gives 300 K. With 300 K walls of emissivity 0.5 filling the upper hemisphere, black 300 K ground
and a black 240 K sky, the modeled wall reflection gives
<code>T_mrt^4 = 0.75 × 300^4 + 0.25 × 240^4</code> with <code>T_mrt</code> in kelvin.</p>
<p>The 12-word weather packer still takes <code>groundTemperatureKelvin</code> and <code>wallTemperatureKelvin</code>
in [0, 1,000] K. The directional exchange takes surface temperatures from the packed rows and
the open-sky temperature from the weather record. The required <code>irradianceSkyViewFactor</code> view
supplies terrain validity and must be finite and in [0, 1] for a valid receiver. The supplied
up-panel fractions determine the sky-diffuse contribution. If you supply <code>horizontalIrradiance</code>
directly, calculate its sky-diffuse component using the same upward sky fraction. When the sun
center is above the horizon, the value must be finite and in [0, 20,000] W/m².</p>
<p>Rewrite the directional rows and synchronize the weather and illumination views for each
instant. Building or invalid cells receive NaN and validity zero, and the approximation status
is one on each submission. The directional view uses 96 bytes per cell. Its aligned binding
prefix plus <code>24 * grid.width * grid.height</code> scalar words must fit in <code>uint32</code>. Device storage
binding limits also apply. Direct use with both mask validity and supplied horizontal irradiance
requires nine storage bindings for the exchange dispatch.</p>
<h6 id="sunlit-and-shaded-courtyard-receivers">Sunlit and shaded courtyard receivers</h6>
<p>From <code>examples/deck/spatial-analysis-showcase</code>, run
<code>yarn start --config src/scenes/radiant-courtyard/vite.config.ts</code> and open the server root in a
WebGPU browser. The standalone page generates its inputs in memory and compares the six receiving
panels and mean radiant temperatures of two outdoor cells at one instant.</p>
<p>The two receivers share an 8 × 6 m courtyard with 3 m building walls to the east and west and
3 m terrain banks to the north and south. With the sun fixed at azimuth 270° and elevation 30°,
the west wall blocks the center ray at the western receiver. A fixed 64 × 64 midpoint grid per
face projects the skyline above receiver height. Each material's equivalent panel temperature
preserves the projected fourth-power sum of its faces. Wall reflection uses open-sky longwave.</p>
<p>The two cells use twelve packed <code>float32x4</code> rows in up, north, east, south, west and down order
per cell. The projected terrain and building fractions total at most 1 for up and 0.5 per
cardinal panel. The down row supplies ground temperature for the entire down panel and the lower
half of each cardinal panel. Temperatures for contributing surfaces must be in [0, 1,000] K.</p>
<p>Call <code>runRadiantCourtyard(device)</code> from the scene's <code>index.ts</code> to read the two temperatures in
°C and their validity words in west-to-east order, along with one <code>status.approximation</code> word.
The caller owns the device. The scene releases its compiled graph and buffers after readback.
<a href="https://github.com/visgl/luma-contributors/tree/master/examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard">Standalone example source</a></p>
<p>{/* parameters: GPUMeanRadiantTemperature generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpumeanradianttemperature-parameters"><code>GPUMeanRadiantTemperature</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUMeanRadiantTemperature</code>.</p>
<ul>
<li>Packer: <code>getGPUMeanRadiantTemperatureParameterValues(settings)</code>, writes <code>GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH</code> (12) <code>float32</code> values.</li>
<li>Packer: <code>getGPUMeanRadiantTemperatureRecipeParameterValues(settings, grid, options?)</code>, writes the parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>options</code> (<code>GPUMeanRadiantTemperatureRecipeParameterOptions</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMeanRadiantTemperatureParameterValues</code>:</p>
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
<td><code>azimuthDegrees</code></td>
<td><code>number</code></td>
<td>Compass azimuth clockwise from north in degrees, in [0, 360].</td>
</tr>
<tr>
<td><code>altitudeDegrees</code></td>
<td><code>number</code></td>
<td>Elevation of the sun center in degrees, in [-90, 90].</td>
</tr>
<tr>
<td><code>directNormalIrradiance</code></td>
<td><code>number</code></td>
<td>Open-site direct normal irradiance in W/m².</td>
</tr>
<tr>
<td><code>diffuseHorizontalIrradiance</code></td>
<td><code>number</code></td>
<td>Open-site diffuse horizontal irradiance in W/m².</td>
</tr>
<tr>
<td><code>skyTemperatureKelvin</code></td>
<td><code>number</code></td>
<td>Effective open-sky temperature in K before applying sky emissivity.</td>
</tr>
<tr>
<td><code>groundTemperatureKelvin</code></td>
<td><code>number</code></td>
<td>Representative ground skin temperature in K.</td>
</tr>
<tr>
<td><code>wallTemperatureKelvin</code></td>
<td><code>number</code></td>
<td>Representative wall skin temperature in K.</td>
</tr>
<tr>
<td><code>skyEmissivity</code> (optional)</td>
<td><code>number</code></td>
<td>In [0, 1]. Defaults to 1 (e.g. if the effective sky temperature already includes emissivity).</td>
</tr>
<tr>
<td><code>groundEmissivity</code> (optional)</td>
<td><code>number</code></td>
<td>In [0, 1]. Defaults to 0.95.</td>
</tr>
<tr>
<td><code>wallEmissivity</code> (optional)</td>
<td><code>number</code></td>
<td>In [0, 1]. Defaults to 0.95.</td>
</tr>
<tr>
<td><code>groundAlbedo</code> (optional)</td>
<td><code>number</code></td>
<td>Shortwave diffuse reflectance in [0, 1]. Defaults to 0.15.</td>
</tr>
<tr>
<td><code>wallAlbedo</code> (optional)</td>
<td><code>number</code></td>
<td>Shortwave diffuse reflectance in [0, 1]. Defaults to 0.15.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="addmeanradianttemperaturerecipe"><code>addMeanRadiantTemperatureRecipe</code></h4>
<p>Use <code>addMeanRadiantTemperatureRecipe(graph, props)</code> to derive the illumination views from a DSM
that includes buildings, or from a bare DEM with <code>obstructionModel: 'terrain-only'</code> and an
all-zero building mask. The recipe accepts eastward columns and either direction of axis-aligned
rows. Output cells follow the input affine. Texture-backed elevations must match both grid
dimensions. Choose 4–64 horizon sectors (default 16) and a positive integer search radius in
pixels. Terrain stages apply <code>cellSizeMode</code> when interpreting ground distances.</p>
<p>Use <code>getGPUMeanRadiantTemperatureRecipeParameterValues(settings, grid, options)</code> to pack the
weather, horizon and solar settings for one instant. Import every returned array as a matching
<code>float32</code> view and update them together on replay. The default <code>'solar-irradiance'</code> route uses
one unit-duration sample so <code>insolation</code> and <code>sunHours</code> numerically represent instantaneous
horizontal W/m² and fractional disk visibility. Choose <code>'solar-shadow-mask'</code> for interpolated
horizon shadows or <code>'terrain-cast-shadow'</code> for a digital sweep projected along the sun azimuth.
The sweep route inherits the 32,767-cell axis limit. Both shadow routes let the temperature stage
project horizontal irradiance. <code>angularRadiusDegrees: 0</code> gives a hard shadow. The optional
<code>zFactor</code>, <code>curvatureCoefficient</code> and <code>maximumDistance</code> must be finite in float32. A nonpositive
packed <code>maximumDistance</code> leaves the pixel radius as the distance cutoff.</p>
<p>The result exposes graph-owned <code>irradianceSkyViewFactor</code> and <code>sunVisibility</code> intermediates, plus
<code>horizontalIrradiance</code> on the solar-irradiance route. The recipe uses cell-center geometry and
standard stage layouts for whole grids or local windows. Uniform-grid horizon marching needs a
<code>maximumRadius + 1</code> halo for interior cells. Seamless oblique sweep shadows and seamless
latitude-dependent marching require shared source placement or reference geometry on the individual
terrain stages.</p>
<p>Pass <code>directionalSurfaces</code> using the <a href="#directional-surface-exchange">directional surface exchange layout</a>
in any of the three solar routes with <code>obstructionModel: 'urban'</code> or the default. The exchange
uses terrain validity and the solar stage's disk visibility, and computes horizontal sky diffuse
from the supplied up-panel fractions. The <code>horizontalIrradiance</code> intermediate on the
<code>'solar-irradiance'</code> route reports terrain-derived irradiance for diagnostics. With directional
surfaces, the exchange dispatch uses at most eight storage bindings.</p>
<p>{/* lens:addMeanRadiantTemperatureRecipe */}</p>
<h4 id="addroofstatisticsrecipe"><code>addRoofStatisticsRecipe</code></h4>
<p>Call <code>addRoofStatisticsRecipe(graph, props)</code> with a digital surface model (DSM), a digital terrain
model (DTM), and GeoArrow building footprints. The recipe writes dense output columns in feature
order to caller-owned graph views. It returns those views, the qualified zone raster, the
relative-height raster and its validity, stage status, and an estimated command-node bound.</p>
<p>Each usable cell contributes where its center lies inside a footprint. Courtyards are excluded
and centers on edges follow the polygon rasterizer's half-open rule. Rasterization in forward
and reverse feature order detects centers claimed by multiple features. When this occurs, the
optional <code>unresolvedCount</code> records the number of multiply claimed centers, <code>complete</code> is zero,
and all footprint summaries are withheld. This is a whole-cell, unweighted calculation.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>What it contains</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>height</code></td>
<td>Median signed <code>DSM − DTM</code>, count, validity and optional feature-major percentiles. Both calibrated operands and their difference must be finite in float32.</td>
</tr>
<tr>
<td><code>ground</code></td>
<td>Median, count and validity from usable DTM cells, independent of DSM coverage.</td>
</tr>
<tr>
<td><code>slope</code></td>
<td>Feature-major counts by Horn DSM slope class, plus the count and validity of slopes with a usable 3×3 DSM stencil inside the footprint. The qualified slope count can exceed the histogram total.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One-word <code>candidateOverflow</code>, <code>invalidInput</code>, <code>complete</code> and optional <code>unresolvedCount</code> views.</td>
</tr>
</tbody>
</table>
<p>The median and optional percentiles share the height sort and segment offsets from
<code>GPURasterZonalDistribution</code>. A probability of <code>0.5</code> copies the median word exactly. Other
probabilities use the integer rank and remainder of <code>p × (n − 1)</code> for packed float32 <code>p</code>, then
interpolate adjacent sorted heights in float32. Empty populations write NaN medians and
percentiles, zero counts and zero validity. Invalid probabilities write NaN in their columns
and clear completeness. Invalid class edges write <code>0xffffffff</code> to the class counts. Crossing
overflow writes all-ones counts, invalidates the summaries and clears completeness. Invalid
replay placement withholds all summaries. Invalid derivative settings withhold slope summaries
while retaining usable height and ground results.</p>
<h5 id="addroofstatisticsrecipe-parameters"><code>addRoofStatisticsRecipe</code> parameters</h5>
<p>Import <code>addRoofStatisticsRecipe</code> and <code>getGPURoofStatisticsParameterValues</code> from
<code>@luma-contributors/analysis/gpu-terrain</code>. The packer takes <code>(grid, zFactor = 1)</code> and returns
<code>rasterization</code> (4 float32 words) and <code>derivatives</code> (8 float32 words). Import them as
<code>rasterizationParameters</code> and <code>derivativeParameters</code>. <code>zFactor</code> must be positive and finite
in float32. It converts elevation differences in the DSM stencil to horizontal distance units.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>surface</code>, <code>terrain</code></td>
<td>Aligned <code>GPURasterBand</code>s with independent calibration and missing-data metadata. Use matching vertical units and compatible declared vertical datums.</td>
</tr>
<tr>
<td><code>surfaceGrid</code>, <code>terrainGrid</code></td>
<td>Identical dimensions, affine, pixel interpretation, CRS and overview placement. Columns increase eastward. Axis-aligned rows may increase northward or southward.</td>
</tr>
<tr>
<td><code>footprints</code></td>
<td>Finite positions and consistent terminal feature, polygon and ring offsets in the shared coordinate space, with linear edges and a <code>crossingCapacity</code> for each rasterization.</td>
</tr>
<tr>
<td><code>cellSizeMode</code>, <code>spatialContext</code></td>
<td>Optional distance and coordinate settings consistent with the shared grid CRS.</td>
</tr>
<tr>
<td><code>slopeClassEdges</code></td>
<td>Two or more strictly increasing finite degree edges. Bins include the left edge and exclude the right edge, except that the final bin includes its right edge.</td>
</tr>
<tr>
<td><code>heightProbabilities</code></td>
<td>Optional float32 fractions in <code>[0, 1]</code>. Supply <code>output.height.quantiles</code> together with the probabilities.</td>
</tr>
</tbody>
</table>
<p>The rasterizer's lower-left origin and signed steps must be exactly representable in float32.
Float32 spacing at the farthest edge must be at most one quarter cell on each axis. For projected
inputs outside that precision envelope, rebase grid and footprint positions together to a local
frame before packing. Recognized authority or root identifiers in CRS metadata select ground
spacing: <code>geographic</code> for EPSG:4326 or OGC:CRS84, <code>web-mercator</code> for EPSG:3857, and <code>uniform</code>
for recognized UTM grids. An unrecognized CRS uses the explicit mode if supplied, else
<code>geographic</code> for a longitude-latitude footprint context and <code>uniform</code> by default.</p>
<p>The recipe admits up to 8,388,608 pixels per axis, 16,777,216 cells, 2 to 33,554,432 crossing
slots per rasterization, 33,554,431 footprint rows, and 33,554,432 entries per histogram or
quantile table. Supply 1 to 32 probabilities when requesting percentiles. The device and child
stages may impose tighter storage, dispatch or command limits. Replay can change view contents
within fixed layouts. Rebuild for changes to the grid, view layout, band calibration, spatial
model, crossing capacity or presence of the percentile stage.</p>
<p>For <code>GPUPointCloudSurfaces</code>, wrap the <code>surface</code> output as a DSM with decoded any-point validity.
Use <code>outputElevation.band</code> when the elevation raster is configured, or wrap the <code>terrain</code> output
as a DTM band with decoded ground validity.
Preserve the producer's row direction in both affines. <code>output.height.median</code> can serve as the
urban morphology <code>buildingHeights</code> column when feature order matches and the consumer accounts
for missing heights.</p>
<p>The headless fixture uses disjoint synthetic footprints with a courtyard and missing roof data.
Its TypeScript oracle follows the rasterstats center-inclusion rule (<code>all_touched=False</code>) and
the linear percentile convention on calibrated float32 values. Rasterstats evaluates features
independently, so overlapping features can have results there even when this recipe withholds
them. Sub-pixel reconstruction and automatic roof-type identification remain open.</p>
<p>{/* lens:addRoofStatisticsRecipe */}</p>
<h4 id="addurbansunjourneyrecipe"><code>addUrbanSunJourneyRecipe</code></h4>
<p>{/* lens:addUrbanSunJourneyRecipe */}</p>
<p>Import <code>addUrbanSunJourneyRecipe</code> from <code>@luma-contributors/analysis/gpu-terrain</code>.
Pass a resident <code>surface</code> with <code>grid</code>, a packed float32 raster <code>band</code> and optional
surface status. The grid uses east-advancing square cells in planar metres with
either row direction. The caller owns the graph and the packed cell destinations.
The graph owns its horizon and schedule intermediates.</p>
<p>Supply 1–96 solar intervals with <code>azimuthDegrees</code> in 45° sectors, altitude in degrees,
duration in hours and direct normal irradiance in W/m². Use <code>createUrbanSunPlan</code> to
validate and preview a schedule on the host. <code>diffuseIrradiance</code> defaults to zero.
The recipe combines first-interval cast shadow, eight-direction horizon and sky view,
and daylight sums for sun hours, shadow hours and horizontal insolation. Check
<code>output.validity</code> before using the numeric columns. Surface and status views may
change on replay with the same grid and schedule.</p>
<p>The urban sun showcase reduces aligned roof zones with
<code>GPURasterZonalStatistics</code> and integrates street segments with
<code>summarizeTerrainExposureAlongLine</code>, which weights valid raster cells by the
line length within each cell.</p>
<h4 id="addurbansurfacerecipe"><code>addUrbanSurfaceRecipe</code></h4>
<p>Use <code>addUrbanSurfaceRecipe(graph, props)</code> to build an absolute digital surface model (DSM) from
a bare-earth DEM, building footprints and optional canopy heights. Supply one grid and align the
inputs in its horizontal frame beforehand. The DEM and canopy accept buffer or texture bands with
no-data, validity and calibration metadata. Supply packed GeoArrow positions and terminal
feature, polygon and ring offsets, one float32 height per feature, an optional uint32 keep mask
and a crossing capacity. All heights use the DEM's vertical unit. Absolute roofs use the DEM
datum, and explicitly declared datums must agree.</p>
<h5 id="addurbansurfacerecipe-parameters"><code>addUrbanSurfaceRecipe</code> parameters</h5>
<p>Fill <code>footprints.parameters</code> with
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpupolygonrasterization"><code>getGPUPolygonRasterizationParameterValues(grid)</code></a>
from <code>@luma-contributors/analysis/raster-analysis</code>. The four float32 words are the lower-left
burn origin, positive x step and signed y step. The grid must be axis-aligned, and those four
values must be exactly representable in float32. The graph compares the resident placement
with the declared grid on each submission. Both row directions are supported, and the output
follows affine row order. Samples, masks, coordinates and placement can be rewritten within
the declared view shapes. Grid, band metadata, height convention and capacity are fixed.</p>
<p>The footprint burn takes the maximum finite unmasked feature height at each cell center and
honors courtyard holes. At an exact horizontal span tie it includes the left edge and
excludes the right edge. The checked-in GDAL exact-edge fixture assigns the opposite cell.
Supply well-formed geometry in planar coordinates or the polygon burn's prepared
longitude/latitude context. The burn checks coordinate finiteness and offset chains.
Polygon topology and ring validity are the caller's responsibility.</p>
<ul>
<li>With <code>footprints.heightReference: 'ground'</code>, the DSM is the DEM plus the largest of
zero, the burned roof height and the canopy height above ground.</li>
<li>With <code>footprints.heightReference: 'absolute'</code>, the DSM takes the higher of the absolute
roof elevation and the DEM raised by any positive canopy.</li>
</ul>
<p>Uncovered cells and missing roof or canopy observations contribute nothing. The DEM must be
valid even under an absolute roof. An invalid DEM cell or a constructed elevation above the
finite float32 ceiling (about 3.40282347 × 10³⁸) writes NaN and validity zero. Integer inputs
apply native no-data and validity before rebasing. With a nonzero float32 scale, a delta
outside ±2²⁴ or a nonfinite calibrated result becomes missing and clears the corresponding
<code>elevation-calibration</code> or <code>canopy-calibration</code> stage's <code>complete</code> word. These stage
certificates are reported separately from surface completeness.</p>
<p>Provide disjoint <code>output.values</code> and <code>output.validity</code> views of exactly one row per cell.
The status destinations <code>complete</code> and <code>candidateOverflow</code> each have one uint32 row. Keep
the backing buffer of <code>complete</code> separate from the value and validity destinations. A
placement mismatch, failed burn check or crossing overflow clears <code>complete</code> and withholds
the whole DSM. <code>candidateOverflow</code> identifies crossing capacity exhaustion. The surface
may publish with <code>complete = 1</code> while some cells are missing. All output cells and status
words are rewritten on replay.</p>
<p>The polygon burn limits each axis to 2²³ cells, crossing capacity to 2 through 2³¹, and
<code>grid.height * (grid.width + 1)</code> to the uint32 range. With canopy, two scratch float32
words per cell cap the grid at 2,147,483,647 cells before device binding and dispatch limits.
The burn's additional geometry and storage limits still apply. Align canopy samples in
advance, including any interpolation.</p>
<p>Pass <code>result.grid</code> and the borrowed <code>result.outputs.band</code> to
<a href="#gputerraincastshadow"><code>GPUTerrainCastShadow</code></a>, <a href="#gputerrainhorizon"><code>GPUTerrainHorizon</code></a> or
<code>GPUSkyVisibilityDilution</code> with <code>terrain.kind: 'dem'</code> on the same graph. A horizon stage can
supply horizon angles and the optional <code>irradianceSkyViewFactor</code> to
<a href="#gpusolarirradiance"><code>GPUSolarIrradiance</code></a>. Keep the surface certificate wherever a consumer
needs to distinguish a withheld tile from ordinary no-data. The intermediate
<code>result.intermediates.footprintHeights</code> is a graph-resident band with its own validity.</p>
<p>{/* lens:addUrbanSurfaceRecipe */}</p>
<h4 id="gpureliefshading"><code>GPUReliefShading</code></h4>
<p>Computes a multidirectional hillshade and a relief luminance from Horn normals of an elevation grid.</p>
<p><a href="/luma-contributors/fn/relief-shading">View Relief shading (result)</a></p>
<p>{/* parameters: GPUReliefShading generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpureliefshading-parameters"><code>GPUReliefShading</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUReliefShading</code>.</p>
<ul>
<li>Packer: <code>getGPUReliefShadingParameterValues(settings, grid)</code>, writes <code>GPU_RELIEF_SHADING_PARAMETER_LENGTH</code> (80) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUReliefShadingParameterValues</code>:</p>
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
<td><code>zFactor</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation multiplier applied to derivatives. Defaults to 1.</td>
</tr>
<tr>
<td><code>lights</code> (optional)</td>
<td><code>'mdow' | readonly GPUReliefShadingLight[]</code></td>
<td>Lights, or <code>'mdow'</code> for the USGS set: azimuths 225, 270, 315, 360 at 30 degrees altitude with <code>'aspect'</code> weighting. Defaults to <code>'mdow'</code>.</td>
</tr>
<tr>
<td><code>lightWeighting</code> (optional)</td>
<td><code>GPUReliefShadingWeighting</code></td>
<td>Light weighting. Defaults to <code>'aspect'</code> for <code>'mdow'</code> and <code>'fixed'</code> for custom lights.</td>
</tr>
<tr>
<td><code>imhofSwingDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Largest azimuth swing of <code>'imhof-swing'</code> weighting in degrees (settings slot 19). Defaults to 65 for <code>'imhof-swing'</code> and 0 otherwise; ignored by the other weightings. 0 disables the swing.</td>
</tr>
<tr>
<td><code>curvatureStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of the optional <code>curvature</code> raster added to the shade (settings slot 76): <code>shade += curvatureStrength * curvature</code>. Defaults to 1; ignored when no curvature is bound.</td>
</tr>
<tr>
<td><code>contrastLowElevation</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation (calibrated units, before <code>zFactor</code>) where the elevation-dependent contrast starts fading in (settings slot 77). Defaults to 0.</td>
</tr>
<tr>
<td><code>contrastHighElevation</code> (optional)</td>
<td><code>number</code></td>
<td>Elevation where the contrast reaches full strength (slot 78). When it is not above <code>contrastLowElevation</code> the contrast steps at the low elevation. Defaults to 0.</td>
</tr>
<tr>
<td><code>contrastStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Strength in <code>[0, 1]</code> of the elevation-dependent contrast (slot 79): with <code>k = mix(1 - strength, 1, smoothstep(low, high, z))</code> the shade becomes <code>mix(GPU_RELIEF_SHADING_CONTRAST_PIVOT, shade, k)</code>, so low ground is flattened toward grey and high ground keeps full relief. Defaults to 0, which is off and leaves output unchanged.</td>
</tr>
<tr>
<td><code>hillshadeStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Blend of the hillshade into <code>relief</code>: 0 ignores it, 1 uses it fully. Defaults to 1.</td>
</tr>
<tr>
<td><code>skyViewStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Blend of the sky-view factor into <code>relief</code>. Defaults to 1 (only when the input is bound).</td>
</tr>
<tr>
<td><code>textureShadeStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of the texture shade added to <code>relief</code>. Defaults to 0.5 (only when bound).</td>
</tr>
<tr>
<td><code>exposure</code> (optional)</td>
<td><code>number</code></td>
<td>Final <code>relief</code> multiplier before clamping to <code>[0, 1]</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>tintStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Imhof aspect tint strength in <code>[0, 1]</code>. Defaults to 0.3.</td>
</tr>
<tr>
<td><code>warmColor</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Tint toward which lit slopes shift. Defaults to <code>[1, 0.95, 0.85]</code>.</td>
</tr>
<tr>
<td><code>coolColor</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Tint toward which shaded slopes shift. Defaults to <code>[0.8, 0.85, 1]</code>.</td>
</tr>
<tr>
<td><code>elevationStops</code> (optional)</td>
<td><code>readonly GPUReliefShadingStop[]</code></td>
<td>Ascending elevation tint stops; empty gives a 0.85 grey base. Defaults to <code>[]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-26">How it computes</h4>
<p>{/* lens:GPUReliefShading */}</p>
<p><a href="/luma-contributors/fn/relief-shading">View Relief shading (datum)</a></p>
<p><a href="/luma-contributors/fn/relief-shading">View Relief shading (formula)</a></p>
<p><a href="/luma-contributors/fn/relief-shading">View Relief shading (kernel)</a></p>
<p><a href="/luma-contributors/fn/relief-shading">View Relief shading (graph)</a></p>
<h4 id="gputextureshading"><code>GPUTextureShading</code></h4>
<p>Approximates Brown's fractional Laplacian of an elevation grid with a Gaussian band-pass pyramid.</p>
<p><a href="/luma-contributors/fn/texture-shading">View Texture shading (result)</a></p>
<p>{/* parameters: GPUTextureShading generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputextureshading-parameters"><code>GPUTextureShading</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTextureShading</code>.</p>
<ul>
<li>Packer: <code>getGPUTextureShadingParameterValues(settings?)</code>, writes <code>GPU_TEXTURE_SHADING_PARAMETER_LENGTH</code> (12) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTextureShadingParameterValues</code>:</p>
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
<td><code>detail</code> (optional)</td>
<td><code>number</code></td>
<td>Fractional Laplacian order <code>alpha</code> (Leland Brown's "detail"): band <code>k</code> gets weight <code>2^(-k * detail)</code>, which approximates the frequency response <code>|f|^detail</code>. 0 weighs every band equally; 1 is the half Laplacian <code>|f|</code>; 2 approaches a Laplacian, whose response is <code>|f|^2</code>. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>gain</code> (optional)</td>
<td><code>number</code></td>
<td>Output multiplier. Defaults to 1.</td>
</tr>
<tr>
<td><code>levelWeights</code> (optional)</td>
<td><code>readonly number[]</code></td>
<td>Explicit per-band weights (up to 8), overriding <code>detail</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-27">How it computes</h4>
<p>{/* lens:GPUTextureShading */}</p>
<p><a href="/luma-contributors/fn/texture-shading">View Texture shading (datum)</a></p>
<p><a href="/luma-contributors/fn/texture-shading">View Texture shading (formula)</a></p>
<p><a href="/luma-contributors/fn/texture-shading">View Texture shading (kernel)</a></p>
<p><a href="/luma-contributors/fn/texture-shading">View Texture shading (graph)</a></p>
<h4 id="gpusolarposition"><code>GPUSolarPosition</code></h4>
<p>Computes the sun azimuth, altitude and daylight flag for each longitude and latitude row at one instant.
Both named operation forms require at least one selected <code>azimuth</code>, <code>altitude</code> or <code>daylight</code>
output and reject an empty JavaScript selection at construction. Angles are in degrees;
<code>daylight</code> is a 0/1 flag. Output selection, row count and refraction are captured at construction.</p>
<p><a href="/luma-contributors/fn/solar-position">View Solar position (result)</a></p>
<p>{/* parameters: GPUSolarPosition generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpusolarposition-parameters"><code>GPUSolarPosition</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSolarPosition</code>.</p>
<ul>
<li>Packer: <code>getGPUSolarPositionParameterValues(settings)</code>, writes <code>GPU_SOLAR_POSITION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSolarPositionParameterValues</code>:</p>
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
<td><code>timestamp</code></td>
<td><code>number | Date</code></td>
<td>Unix epoch milliseconds (UTC) or a <code>Date</code>.</td>
</tr>
<tr>
<td><code>daylightAltitudeDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Geometric altitude above which <code>daylight</code> is 1. Defaults to <code>GPU_SOLAR_SUNRISE_ALTITUDE_DEGREES</code>; use -6, -12, or -18 for civil, nautical, or astronomical twilight.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-28">How it computes</h4>
<p>{/* lens:GPUSolarPosition */}</p>
<p><a href="/luma-contributors/fn/solar-position">View Solar position (datum)</a></p>
<p><a href="/luma-contributors/fn/solar-position">View Solar position (formula)</a></p>
<p><a href="/luma-contributors/fn/solar-position">View Solar position (kernel)</a></p>
<p><a href="/luma-contributors/fn/solar-position">View Solar position (graph)</a></p>
<h3 id="gpusimplelocalrelief-gpumultiscalerelief-gpulocaldominance-and-gpureliefblend"><code>GPUSimpleLocalRelief</code>, <code>GPUMultiScaleRelief</code>, <code>GPULocalDominance</code>, and <code>GPUReliefBlend</code></h3>
<p>Archaeological and micro-relief visualizations with Relief Visualization Toolbox (RVT; Kokalj and
Somrak 2019) parity. The float64 test oracles follow RVT-py's formulas, including edge padding, NaN
handling and Python's half-even rounding.</p>
<ul>
<li><code>GPUSimpleLocalRelief</code> (SLRM; Hesse 2010): <code>ve * (z - mean(z))</code> over a <code>(2r + 1)²</code> window with
edge-clamped coordinates and nodata excluded. On grids up to
<code>getGPUTerrainSummedAreaMaximumCellCount(device)</code> cells (about 3344 x 3344 on a default device) the mean is an O(1) box query
over an exact 64-bit summed-area table of elevations quantized to <code>quantum</code> (a power of two,
default <code>2^-16</code>), with RVT's edge replication applied as edge-strip weights and the deviation formed
from exact integers; the error against RVT is at most <code>quantum / 2</code> (zero for <code>|z| >= 128</code>) plus a
few float32 ULP, at any radius up to 23170. The GPU selects the first finite valid elevation,
snaps it to the quantum, then forms <code>round(z / quantum) - round(anchor / quantum)</code> by exact
integer subtraction before building the table. Accepted quantized offsets are inclusive
<code>[-2147483520,2147483520]</code>; with the default quantum, elevation offsets are inclusive
<code>[-32767.998046875,32767.998046875]</code>. Samples with absolute <code>|z / quantum| >= 2^62</code> are
invalid even if their offset from the anchor is small. Larger grids use a separable O(radius)
filter with anchored,
centre-relative sums, so any radius keeps sub-millimetre precision at alpine elevations. The radius is a
per-frame setting: <code>maximumRadius</code> (compile time) sizes <code>requiredHalo</code> and bounds the loops, and
<code>getGPUSimpleLocalReliefParameterValues({radius})</code> picks any integer in <code>[1, maximumRadius]</code> per
frame with the same pipelines (an omitted radius uses <code>maximumRadius</code>).</li>
<li><code>GPUMultiScaleRelief</code> (MSRM; Orengo and Petrie 2018): RVT's radii from <code>resolution</code>,
<code>featureMinimum</code>, <code>featureMaximum</code> and <code>scalingFactor</code> (<code>getGPUMultiScaleReliefRadii</code>). RVT's sum of
consecutive low-pass differences telescopes, so the contributor runs only two mean filters, which
share one summed-area table on grids within the cell cap. On that route, the first finite valid
elevation is the quantum-snapped anchor; exact integer subtraction forms the quantized offsets.
The same inclusive offset range <code>[-2147483520,2147483520]</code> applies (default elevation offsets
<code>±32767.998046875</code>), and absolute <code>|z / quantum| >= 2^62</code> is invalid, as for SLRM.
<code>cellSizeMode</code> (default <code>'uniform'</code>, unchanged square windows) accepts <code>'geographic'</code> and
<code>'web-mercator'</code> on axis-aligned grids: the RVT index ladder is unchanged, each nonzero radius <code>k^s</code>
becomes <code>k^s * resolution</code> ground metres, and every row converts it to rectangular pixel half-widths
with its WGS84 ground cell (rounded, at least 1). The summed-area path evaluates these rectangles
exactly; the separable path (large grids) averages rows filtered with their own horizontal radius.
<code>requiredHalo</code> is the largest coarsest half-width over all rows.</li>
<li><code>GPULocalDominance</code> (Hesse 2016): the mean dominance of the observer (<code>observerHeight</code> above the
cell) over an annulus of baked shifts. Distances are in pixels, as in RVT.</li>
<li><code>GPUReliefBlend</code> (VAT): up to five float32 layers, bottom to top, each stretched
<code>clamp((x - min)/(max - min))</code>, optionally inverted, and blended (normal, multiply, screen, overlay,
soft light, luminosity) with an opacity. The packer requires finite bounds that are strictly
increasing after float32 rounding. It reports the zero-based layer index for invalid bounds and
leaves the target unchanged. For spans above 2^126, the stretch scales both differences by the
same factor. Presets <code>GPU_RELIEF_BLEND_VAT_ARCHAEOLOGICAL</code> (hillshade; slope 0-50° inverted,
luminosity 50 %; positive openness 68-93°, overlay 50 %; SVF 0.7-1, multiply 25 %) and
<code>GPU_RELIEF_BLEND_VAT_FLAT</code>. Feed it from <code>GPUReliefShading</code>, <code>GPUTerrainDerivatives</code> and
<code>GPUTerrainHorizon</code>. Use <code>percentileStretch</code> to derive the bounds on the GPU from each layer's
finite samples.</li>
</ul>
<p>At 1024²: SLRM r=20 takes 3.3 ms, MSRM at radius 100 takes 5.4 ms, local dominance with the RVT
defaults (264 taps) takes 84.5 ms, and a four-layer VAT blend takes 1.2 ms. All style values are
per-frame <code>parameters</code>. Each contributor takes <code>grid</code> instead of <code>width</code> and <code>height</code> and writes into
<code>output</code> (<code>relief</code>, <code>dominance</code>, <code>blend</code>, <code>color</code>, and <code>validity</code>); the blend <code>layers</code> stay an
input. The blend layer limit is <code>GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT</code> and the local dominance
offset limit <code>GPU_LOCAL_DOMINANCE_MAXIMUM_SHIFT_COUNT</code>.</p>
<h4 id="gpusimplelocalrelief"><code>GPUSimpleLocalRelief</code></h4>
<p>Subtracts the local window mean from an elevation raster, leaving small features such as banks and mounds.</p>
<p><a href="/luma-contributors/fn/simple-local-relief">View Simple local relief (SLRM) (result)</a></p>
<p>{/* parameters: GPUSimpleLocalRelief generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpusimplelocalrelief-parameters"><code>GPUSimpleLocalRelief</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUSimpleLocalRelief</code>.</p>
<ul>
<li>Packer: <code>getGPUSimpleLocalReliefParameterValues(settings?)</code>, writes <code>GPU_SIMPLE_LOCAL_RELIEF_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSimpleLocalReliefParameterValues</code>:</p>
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
<td><code>verticalExaggeration</code> (optional)</td>
<td><code>number</code></td>
<td>Vertical exaggeration applied to the relief. Defaults to 1.</td>
</tr>
<tr>
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Window half-width in pixels, an integer in <code>[1, maximumRadius]</code>. Defaults to <code>maximumRadius</code>. The packer throws for a value that is not an integer of at least 1; a value above <code>maximumRadius</code> written to the buffer by other means is clamped to <code>maximumRadius</code> by the kernel.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-29">How it computes</h4>
<p>{/* lens:GPUSimpleLocalRelief */}</p>
<p><a href="/luma-contributors/fn/simple-local-relief">View Simple local relief (SLRM) (datum)</a></p>
<p><a href="/luma-contributors/fn/simple-local-relief">View Simple local relief (SLRM) (formula)</a></p>
<p><a href="/luma-contributors/fn/simple-local-relief">View Simple local relief (SLRM) (kernel)</a></p>
<p><a href="/luma-contributors/fn/simple-local-relief">View Simple local relief (SLRM) (graph)</a></p>
<h4 id="gpumultiscalerelief"><code>GPUMultiScaleRelief</code></h4>
<p>Averages the differences between consecutive low-pass filters of an elevation raster to isolate features between two sizes.</p>
<p><a href="/luma-contributors/fn/multi-scale-relief">View Multi-scale relief (MSRM) (result)</a></p>
<p>{/* parameters: GPUMultiScaleRelief generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpumultiscalerelief-parameters"><code>GPUMultiScaleRelief</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUMultiScaleRelief</code>.</p>
<ul>
<li>Packer: <code>getGPUMultiScaleReliefParameterValues(settings?)</code>, writes <code>GPU_MULTI_SCALE_RELIEF_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMultiScaleReliefParameterValues</code>:</p>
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
<td><code>verticalExaggeration</code> (optional)</td>
<td><code>number</code></td>
<td>Vertical exaggeration applied to the relief. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-30">How it computes</h4>
<p>{/* lens:GPUMultiScaleRelief */}</p>
<p><a href="/luma-contributors/fn/multi-scale-relief">View Multi-scale relief (MSRM) (datum)</a></p>
<p><a href="/luma-contributors/fn/multi-scale-relief">View Multi-scale relief (MSRM) (formula)</a></p>
<p><a href="/luma-contributors/fn/multi-scale-relief">View Multi-scale relief (MSRM) (kernel)</a></p>
<p><a href="/luma-contributors/fn/multi-scale-relief">View Multi-scale relief (MSRM) (graph)</a></p>
<h4 id="gpulocaldominance"><code>GPULocalDominance</code></h4>
<p>Measures how far an observer standing above each cell of an elevation raster rises over rings of surrounding terrain.</p>
<p><a href="/luma-contributors/fn/local-dominance">View Local dominance (result)</a></p>
<p>{/* parameters: GPULocalDominance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpulocaldominance-parameters"><code>GPULocalDominance</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPULocalDominance</code>.</p>
<ul>
<li>Packer: <code>getGPULocalDominanceParameterValues(settings?)</code>, writes <code>GPU_LOCAL_DOMINANCE_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULocalDominanceParameterValues</code>:</p>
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
<td><code>observerHeight</code> (optional)</td>
<td><code>number</code></td>
<td>Height of the observer above the surface, in elevation units. Positive. Defaults to 1.7.</td>
</tr>
<tr>
<td><code>verticalExaggeration</code> (optional)</td>
<td><code>number</code></td>
<td>Vertical exaggeration applied to the elevation. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-31">How it computes</h4>
<p>{/* lens:GPULocalDominance */}</p>
<p><a href="/luma-contributors/fn/local-dominance">View Local dominance (datum)</a></p>
<p><a href="/luma-contributors/fn/local-dominance">View Local dominance (formula)</a></p>
<p><a href="/luma-contributors/fn/local-dominance">View Local dominance (kernel)</a></p>
<p><a href="/luma-contributors/fn/local-dominance">View Local dominance (graph)</a></p>
<h4 id="gpureliefblend"><code>GPUReliefBlend</code></h4>
<p>Combines hillshade and slope layers from GPUTerrainDerivatives into one grey image with stretches, inversion and blend modes.</p>
<p><a href="/luma-contributors/fn/relief-blend">View Relief blend (VAT) (result)</a></p>
<h5 id="percentile-stretch">Percentile stretch</h5>
<p><code>percentileStretch</code> is an optional array of <code>GPUReliefBlendPercentileStretch | undefined</code> with
one entry per layer, bottom to top. For two layers, set
<code>percentileStretch: [undefined, {lowerPercentile: 0.02, upperPercentile: 0.98}]</code> to keep the
bottom layer's manual bounds and derive the top layer's bounds from its finite samples on each
encoding. Probabilities are fractions in <code>[0, 1]</code>, strictly ordered after float32 rounding.</p>
<p>The default <code>'exact'</code> method linearly interpolates adjacent order statistics at the float32 rank
<code>(validCount - 1) * probability</code>. Equal exact bounds retry with the observed extrema. The
<code>'histogram'</code> method uses the published raster statistics, histogram and percentile operators.
For interior probabilities it returns the centre of the bin containing the lower integer rank
in a 256-bin histogram. Probabilities of zero and one select the observed extrema. A pair
containing both endpoints uses the exact route without computing a sample sum.</p>
<p>The method and literal probabilities are fixed at construction. To change exact probabilities
between encodings, pass <code>{probabilities}</code> with a packed two-row float32 view in <code>[lower, upper]</code>
order and update the view before encoding. The layer samples and blend settings can also change
between encodings.</p>
<p>Invalid runtime probabilities or a missing, nonfinite or non-increasing computed pair use the
manual bounds. This includes constant layers, histogram bounds that round to the same float32
value, and interior histogram requests that exceed upstream float32 sum or extent limits.
Pack valid fallback bounds using <code>getGPUReliefBlendParameterValues</code>. The same read-only
<code>parameters</code> view supplies inversion, blend mode and opacity. A nonfinite sample in any layer
produces NaN greyscale, zero packed color and zero validity at that pixel. The optional one-row
<code>uint32</code> view <code>output.status.approximation</code> receives one when any applied bound is a histogram
bin centre and zero otherwise. Supply at least one of <code>output.blend</code>, <code>output.color</code> and
<code>output.validity</code>.</p>
<p>Layers share the grid and its pixel order. Percentiles cover the whole supplied grid, up to 2^24
pixels subject to device storage and dispatch limits. A configured layer sets <code>requiresWholeGrid</code>
and the finite-halo tile planner rejects the stage. Manual stretches have a zero halo. To share
bounds across tiles, compute them across the dataset and pass the same manual bounds to each tile.</p>
<p>{/* parameters: GPUReliefBlend generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpureliefblend-parameters"><code>GPUReliefBlend</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUReliefBlend</code>.</p>
<ul>
<li>Packer: <code>getGPUReliefBlendParameterValues(layers)</code>, writes <code>GPU_RELIEF_BLEND_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>layers</code> (<code>readonly GPUReliefBlendLayerSettings[]</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-32">How it computes</h4>
<p>{/* lens:GPUReliefBlend */}</p>
<p><a href="/luma-contributors/fn/relief-blend">View Relief blend (VAT) (datum)</a></p>
<p><a href="/luma-contributors/fn/relief-blend">View Relief blend (VAT) (formula)</a></p>
<p><a href="/luma-contributors/fn/relief-blend">View Relief blend (VAT) (kernel)</a></p>
<p><a href="/luma-contributors/fn/relief-blend">View Relief blend (VAT) (graph)</a></p>
<h3 id="gputerrainflow"><code>GPUTerrainFlow</code></h3>
<p>Select at least one data output: <code>filledElevation</code>, <code>flowDirections</code>, <code>cellClasses</code>, <code>accumulation</code>
or <code>streams</code>. For example, <code>output: {flowDirections}</code> is a minimal terminal; status-only Flow
selections are rejected. Status words qualify the selected data and do not replace it.</p>
<p>Turns an elevation grid into filled elevation, D8 directions, cell classes, upstream-cell accumulation and a stream mask.</p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (result)</a></p>
<p>Hydrology on an elevation tile: optional Planchon–Darboux depression filling with a per-frame
epsilon, D8 flow directions (ESRI codes, cell-size-aware diagonal distances, uniform, Web Mercator,
or geographic cells) with flat, pit, and outlet classes, flow accumulation in cells or ground area
optionally weighted by a per-cell runoff view, and a stream mask with a per-frame threshold.
With <code>fillEpsilon</code> 0, filling is a tiled spill graph (Barnes 2016): tile-local fill with outlet
labels, a Borůvka spanning tree of the spill graph, and bottleneck paths to the grid boundary, in
O(log n) gated GPU rounds whatever the basin shape, bit-identical to the Planchon–Darboux fill
(and to pysheds <code>fill_depressions</code>); <code>output.status.fillIterationCount</code> then reports Borůvka rounds.
The 32 × 32 fill tile requires 12,320 bytes of workgroup storage: three 4,096-byte arrays and
two flags, each rounded to 16 bytes under WebGPU's limit calculation. Devices below that limit
use 16 × 16 tiles, requiring 3,104 bytes of workgroup storage.
The fill is the greatest solution of <code>W = max(Z, min W(n) + epsilon)</code>, the minimax elevation to the
boundary. With <code>fillEpsilon</code> 0 that equation has lower solutions too (any level between a pit and
its pour point), so a relaxation restarted from a stale surface is not guaranteed to reach the fill;
both paths here start from above and reach it.
A <code>fillEpsilon</code> above 0 selects, per frame on the GPU, the GPU-gated tiled min-relaxation, which is
also used on grids whose <code>8 · (cells + 1)</code> bytes exceed one storage binding. D8 <code>'cells'</code> accumulation without <code>runoff</code> is tree
contraction on the Euler tour of the receiver forest: every cell enumerates its children in fixed
direction order, and gated pointer jumping ranks the <code>2 n</code> tour edges in <code>ceil(log2(2 n)) + 1</code>
rounds, so a cell's count is an exact integer (written as float32) for any stem length and
<code>maximumAccumulationIterations</code> does not apply. Weighted accumulation (<code>runoff</code>, <code>'area'</code>) and the
other routings are a deterministic pull over dependency order with downstream walking, bounded by
<code>maximumAccumulationIterations</code>. Everything stops early on the GPU and reports convergence flags, so
nothing is read back and accumulation is bit-reproducible. <code>maximumFillIterations</code> and
<code>maximumFlatIterations</code> default to 512 (up to 1024); after 96 plain tiled iterations each phase adds
directional row and column sweeps so serpentine and spiral basins converge. Check
<code>output.status.fillConverged</code> and <code>output.status.flatsConverged</code> for longer ones. The optional
one-row outputs <code>output.status.fillIterationCount</code>, <code>output.status.flatsIterationCount</code> (the sum of
the three flat relaxations) and <code>output.status.accumulationIterationCount</code> report the iterations
executed, including the final unchanged one, so a budget can be tuned (the SF terrain used 14 of 256
fill and 2 of 128 accumulation rounds). Every unrolled loop has one gate node per four rounds; rounds
after convergence inside a group are idempotent no-ops, so results and counts are unchanged and the
graph has about a third fewer nodes.</p>
<p><code>output.status.accumulationConverged</code> measures dependency completion, rather than arithmetic
finiteness. Finite inputs can overflow float32 during an area calculation: for example, a
<code>1e20</code> by <code>1e20</code> metre cell has nonfinite accumulation and unresolved stream word <code>0xffffffff</code>,
even when <code>accumulationConverged</code> is 1. Check accumulation finiteness and stream sentinels as well
as the convergence flag.</p>
<p>The tiled fill and flat-relaxation counts, and in-place pull accumulation counts, depend on GPU
scheduling: a workgroup can observe another workgroup's updates within a round. These counts and
finite-budget completion can vary even when completed values are identical. Use the respective
convergence flags to certify completion, rather than comparing counts between submissions or runs.
Tiled fill counts are bounded by <code>maximumFillIterations</code>, and pull accumulation counts by
<code>maximumAccumulationIterations</code>. A submission adds at most <code>3 * maximumFlatIterations</code> to the
flat count, which is cumulative when flat continuation is enabled.
The separate Borůvka and Euler-tour counters keep their own algorithm-specific meanings.</p>
<p>An unfinished fill or flat stage clears <code>output.status.accumulationConverged</code> and suppresses
dependent accumulation with NaNs, even when the caller omits the upstream status outputs.
The CPU operation honors an explicit <code>maximumFillIterations</code> for positive epsilon with bounded
tiled relaxation, including unchanged confirmation. On a 3×3 bowl with rim 2, centre 0 and
epsilon 0.25, budget one reports fill convergence/count <code>0/1</code> and suppresses filled elevations;
budget two reports <code>1/2</code> and publishes centre 2.25. Without an explicit budget, the CPU retains
its complete priority flood and zero fill-round count. Zero-epsilon spill filling remains exact
and does not use the relaxation budget.</p>
<p>Bounded CPU fill and flat fields follow the same sweep phases as the GPU: after 96 plain
rounds they cycle tiled, right, left, down and up. A sweep publishes each tile to the next
tile on its line. On a 1616×3 corridor with outer rows 10000, middle row 0 (right boundary
10000), and epsilon 1, the middle-row fill at column <code>c &#x3C; 1615</code> is exactly <code>c</code>. The rightward
sweep in round 98 carries the left outlet through the row and round 99 can confirm completion.
Other GPU workgroup schedules may confirm earlier; all complete values agree.</p>
<p>The grid supplies the width, height, cell size and latitude band, so the settings carry only the
algorithm values (<code>fillEpsilon</code>, <code>streamThreshold</code>, <code>flowExponent</code>) and the packer takes the grid as
its second argument. The grid may be rotated but not sheared: <code>GPUTerrainFlow</code>,
<code>GPUTerrainHydrologicIndices</code> and <code>GPUTerrainFlowFractions</code> measure the diagonal D8 step as
<code>sqrt(x² + y²)</code> of the two cell sizes, so they throw at construction when the two pixel axes of the
affine are not orthogonal, as <code>GPUCostDistance</code> does.</p>
<p>When <code>maximumAccumulationIterations</code> runs out on the pull path, unresolved cells keep NaN <code>accumulation</code>, and their
<code>streams</code> word is <code>GPU_TERRAIN_FLOW_STREAM_UNRESOLVED</code> (<code>0xffffffff</code>), never 0: the unresolved cells
are the downstream trunk, so 0 would silently drop the main river. Read the Flow output's
stream-membership plane with <code>word != 0 &#x26;&#x26; word != 0xffffffff</code>. HAND and StreamOrder accept
<code>0xfffffffe</code> as membership too; in these input domains only <code>0xffffffff</code> marks unknown stream
status, and their outputs propagate that uncertainty.</p>
<p>FlowDistance, StreamNetwork, CatchmentSummary and TiledFlow reserve both <code>0xfffffffe</code> and
<code>0xffffffff</code> for unknown stream status. Their ordinary membership words are <code>1..0xfffffffd</code>,
so their predicate is <code>word != 0 &#x26;&#x26; word &#x3C; 0xfffffffe</code>. Stream masks containing Strahler orders
must respect the selected consumer's reserved values. These rules apply to stream-membership
planes; direction, terminal-cell and catchment-ID planes have their own sentinel domains.
Imported planes need the consumer-specific sentinel translation described below.</p>
<p>Direction and stream planes have separate sentinel domains. In a direction plane,
<code>0xfffffffe</code> means <strong>unknown direction</strong>, <code>0xffffffff</code> means no data and 0 means terminal.
For <code>GPUTerrainStreamOrder</code>, a stream word <code>0xffffffff</code> means <strong>unknown order</strong>, propagated to
downstream stream cells; <code>0xfffffffe</code> is ordinary stream <strong>membership</strong>, just like any word in
<code>[1,0xfffffffe]</code>. Direction no-data or stream 0 takes precedence and produces nonstream order 0.
For a participating stream cell, unknown direction or unknown stream order takes precedence over
ordinary membership. Unknown-direction stream neighbors also seed uncertainty because their
receiver is unknown. Do not copy a direction sentinel into a stream plane by numeric value.</p>
<p>If an imported stream plane uses <code>0xfffffffe</code> for unknown membership/order, translate it before
upload and pass the normalized mask to both HAND and StreamOrder. Apply this only when that
is the imported plane's declared convention. D8 and fractional HAND both treat <code>0xfffffffe</code> as
membership; their unknown stream word is <code>0xffffffff</code>:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainHeightAboveDrainage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainStreamOrder</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> importedStreams</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One word per grid cell.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streamBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// width * height words.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> flowDirections</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> heightAboveDrainage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streamOrder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> normalizedWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(importedStreams, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">word</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  word </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xfffffffe</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ?</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0xffffffff</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> :</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> word</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">streamBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(normalizedWords);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> normalizedStreams</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> streamBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainHeightAboveDrainage</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    flowDirections,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    streams: normalizedStreams,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {heightAboveDrainage}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainStreamOrder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    flowDirections,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    streams: normalizedStreams,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {streamOrder}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>For example, direction <code>[0]</code> and StreamOrder stream input <code>[0xfffffffe]</code> yield order <code>[1]</code>;
the translated input <code>[0xffffffff]</code> yields unknown order <code>[0xffffffff]</code>. For the same terminal
cell, unnormalized HAND input <code>[0xfffffffe]</code> gives height zero and drainage cell 0; the normalized
unknown word gives NaN height and unresolved drainage <code>0xfffffffe</code>. CatchmentSummary,
StreamNetwork, FlowDistance and TiledFlow reserve <strong>both</strong> <code>0xfffffffe</code> and <code>0xffffffff</code> for unknown stream
status (membership is <code>1..0xfffffffd</code>). Normalize imported sentinels for the selected consumer
rather than interpreting every nonzero word as a boolean; see also <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">Terrain processing</a>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainFlow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainFlowParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> accumulation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> flowDirections</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streams</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fillConverged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One word for the whole execution.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> accumulationConverged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One word for the whole execution.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainFlow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fillDepressions: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {flowDirections, accumulation, streams, status: {fillConverged, accumulationConverged}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainFlowParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({fillEpsilon: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.01</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, streamThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p>Weighted and non-D8 accumulation walks downstream after each publication for at most 1024 steps
(<code>TERRAIN_FLOW_MAXIMUM_WALK_LENGTH</code>). That is a performance cliff, not a correctness limit: a drainage path
longer than 1024 cells needs further gated rounds, so convergence within <code>maximumAccumulationIterations</code>
(default 64, at most 1024) can fail on very long unbranched stems and leaves their cells unresolved (NaN).
Exact D8 <code>'cells'</code> accumulation without <code>runoff</code> uses an Euler tour and is not affected.</p>
<p><code>resolveFlats: true</code> routes flow across flats without changing elevations (Barnes, Lehman, and
Mulla 2014). Hop distances toward the flat's draining edge and away from its higher edge are GPU
relaxations over equal-height cells. Each drainable flat cell drains to the equal-height neighbor
whose <code>2 * towardLower + (flatMaximum - awayFromHigher)</code> is strictly lower. Pair it with
<code>fillDepressions</code> and <code>fillEpsilon: 0</code> to drain filled depressions as true flats;
<code>output.status.flatsConverged</code> reports the three relaxations. <code>flowRouting</code> selects how <code>accumulation</code> and <code>streams</code> split flow:
<code>'d8'</code> (default), <code>'d-infinity'</code> (Tarboton 1997 facets), <code>'mfd-freeman'</code> (Freeman 1991,
<code>tan(beta)^p</code>, <code>p = 1.1</code>) or <code>'mfd-quinn'</code> (Quinn et al. 1991, contour-length weighted, <code>p = 1</code>).
Set <code>p</code> per frame with <code>flowExponent</code>. Non-D8 accumulation uses the same deterministic pull, with
each donor's fraction recomputed from the surface, so it is reproducible bit for bit.
<code>flowDirections</code> is the <strong>steepest D8 companion under every routing option</strong>, and <code>cellClasses</code>
stays D8. For the one-row ridge <code>[0,10,0]</code> without filling or flat resolution, both <code>'d8'</code> and
<code>'mfd-freeman'</code> return directions <code>[0,1,0]</code>. With unit cell contributions, D8 accumulation is
<code>[1,1,2]</code>, while Freeman splits the centre's contribution equally and gives <code>[1.5,1,1.5]</code>.
Tracing the companion pointers therefore reconstructs only D8 drainage; it cannot reconstruct
branching accumulation.</p>
<p><code>flatContinuation</code> opts into 64 rounds per pass per execution (override with
<code>maximumFlatIterations</code>). Supply <code>lower</code>, <code>higher</code>, and <code>maximum</code>, each with a zero-initialized
<code>uint32</code> state of <code>getGPURasterRelaxationContinuationStateLength(grid)</code> words and a <code>float32</code>
values view with one element per cell. All six views must be distinct imported buffers, since
transients can alias between executions. Completed stages stay frozen; the maximum pass starts
only after the higher-edge distances converge. <code>status.flatsIterationCount</code> is cumulative across
executions. Outputs retain the unresolved contract until all three stages converge. Keep inputs
unchanged while resuming, or set <code>GPU_RASTER_RELAXATION_RESTART_WORD</code> in any stage state to restart
all three. The execution after complete convergence also restarts all three, as cost distance does.</p>
<p>Outputs may share one buffer over disjoint byte ranges. For example, <code>status.fillConverged</code> and
<code>status.accumulationConverged</code> can be two one-row views of an 8-byte summary buffer. Outputs that one
pass writes together (<code>filledElevation</code>, <code>flowDirections</code> and <code>cellClasses</code>; <code>accumulation</code> and
<code>streams</code>) must start in different 256-byte binding windows. No output may share a buffer with
an input.</p>
<h4 id="how-it-computes-33">How it computes</h4>
<p>{/* lens:GPUTerrainFlow */}</p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (iterations)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow">View Terrain flow routing (graph)</a></p>
<p>{/* parameters: GPUTerrainFlow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerrainflow-parameters"><code>GPUTerrainFlow</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainFlow</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainFlowParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_FLOW_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainFlowParameterValues</code>:</p>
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
<td><code>fillEpsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum rise per D8 step on filled surfaces, in elevation units. Negative or non-finite values act as 0. Defaults to 0. Must exceed the float32 spacing at the elevation magnitude to create drainable gradients; 0 leaves flats.</td>
</tr>
<tr>
<td><code>streamThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Accumulation at or above which <code>streams</code> is 1. Defaults to <code>Infinity</code> (no streams).</td>
</tr>
<tr>
<td><code>flowExponent</code> (optional)</td>
<td><code>number</code></td>
<td>Exponent <code>p</code> of the multiple-flow-direction weights. Values that are not finite and positive (including the default 0) select the routing's published exponent: 1.1 for <code>'mfd-freeman'</code>, 1 for <code>'mfd-quinn'</code>. Ignored by <code>'d8'</code> and <code>'d-infinity'</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurasterinfiltration"><code>GPURasterInfiltration</code></h3>
<p>Use <code>GPURasterInfiltration</code> from <code>@luma-contributors/analysis/gpu-terrain</code> with one affine grid and
a rainfall band in m/s. Pass a published band such as <code>rainfallRaster.getBand('rainfall')</code>. Bands
accept packed float32, uint32 or sint32 buffers and compatible sampled textures. A graph conversion
pass per supplied band resolves raw no-data and uint32 validity, applies scale and offset, and
produces canonical float32 values. Calibrated rainfall is in m/s. A bound soil band supplies its
parameter throughout the grid. Missing or out-of-range samples make a cell invalid. The operation
works cell by cell without computing distances or areas. Its output raster keeps the input affine
and cell order.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterInfiltration,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterInfiltrationProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterInfiltrationParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterInfiltrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rainfall</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterInfiltrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rainfall'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> eventDepths</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterInfiltrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'state'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'eventDepths'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterInfiltrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'infiltration-controls'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_RASTER_INFILTRATION_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterInfiltrationParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    timeStep: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">300</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    hydraulicConductivity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2e-6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    wettingFrontSuctionHead: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    moistureDeficit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.25</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> infiltration</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterInfiltration</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rainfall,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  model: {method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'green-ampt'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  state: {eventDepths},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(infiltration);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rainfallExcess</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> infiltration.raster.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rainfallExcessRate'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Use distinct physical buffers for all writable ports and a persistent graph buffer for state.
Initialize state to zero for a new event before compiling and submitting the graph. An event state
row is packed <code>float32x4</code>, in meters. The lanes hold event rainfall, its rounding remainder,
cumulative infiltration, and its rounding remainder in that order. Keep all four words across
submissions. The event accumulators track rainfall and infiltration independently of surface-water
depth. The two-word accumulators carry the rounding residual between runs. This preserves increments
such as 1 mm/h over 1 s (about 0.28 µm) even when they are below the float32 spacing at the current
depth. The published cumulative infiltration band has one float32 word per cell.</p>
<p>Before each submission, write the current rainfall and parameters, including the duration. The model
assumes rain is constant within each step. Keep soil parameters fixed during an event for standard
Green–Ampt or SCS semantics. Each encoding advances the state once and writes fresh outputs. Invalid
cells produce NaN in all three numeric bands and zero in <code>output.validity</code>. Their state is
preserved. With a capped solve, the bracket midpoint advances state and
<code>output.status.iterationLimitReached</code> is one. <code>iterationCount</code> is the maximum bisection count over
usable cells, and <code>converged</code> is one when none exhausted the budget. Consult cell validity
separately.</p>
<p><code>infiltrationRate</code> and <code>rainfallExcessRate</code> report interval averages in m/s. <code>cumulativeInfiltration</code>
reports the event total in meters. The contributor's <code>raster</code> borrows all three output bands and
their shared validity view.</p>
<p>For Green–Ampt, the wetting-front suction head times the initial moisture deficit defines the
capillary head. The method consumes rainfall at the supply rate until Mein–Larson ponding, then
solves the implicit integrated infiltration equation by bisection. The stopping rule is a relative
bracket width of <code>1e-6</code> for the ponded increment, measured in float32. The bracket uses normalized
depth to avoid small dimensional stopping thresholds. Near ponding, the converged excess is
calculated directly from the integrated equation. The ponding threshold still uses float32, and
subnormal amounts may flush to zero. Zero conductivity makes all rain excess. Zero effective suction
reduces the capacity to saturated conductivity. Dry steps retain state. The model assumes
homogeneous soil within a cell and omits redistribution and recovery during dry gaps.</p>
<p>For SCS, choose <code>model.method: 'scs-curve-number'</code> and supply <code>curveNumber</code> as a scalar or band. The
potential retention is <code>S = 0.254 * (100 / CN - 1)</code> meters and initial abstraction is
<code>initialAbstractionRatio * S</code>. The default ratio is 0.2. Once cumulative rainfall exceeds initial
abstraction, let <code>Pnet</code> be cumulative rainfall minus initial abstraction. Event excess is
<code>Pnet² / (Pnet + S)</code>. The contributor computes the change in excess over each interval. CN 100
sends all rain to excess. The SCS infiltration output includes initial abstraction and represents
total retained rainfall.</p>
<p>Supported float32 values are rates from 0 to 100 m/s, suction head from 0 to 1,000,000 m, moisture
deficit from 0 to 1, curve number from 1 to 100, abstraction ratio from 0 to 1, and duration from 1
µs to 100,000,000 s. Each persistent depth high word is limited to approximately 10¹² m. Omitted
soil scalars are unavailable unless their corresponding bands are bound.</p>
<p>Use the <code>rainfallExcessRate</code> band as rainfall forcing on the same grid with a matching interval.
Set fallback rainfall and infiltration deduction to zero to avoid counting the same losses twice.
<a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainsurfacerunoff">Surface runoff API</a></p>
<p>The grid can contain up to 1,048,576 cells. Each four-word per-cell binding is at most 16 MiB. The
full Green–Ampt band route requires a device limit of at least seven storage bindings per
shader stage. Soil preparation binds the settings buffer only when a soil field is a scalar. Each bound input band adds one
conversion dispatch with 8 × 8 workgroups, and the status reduction requires 256 invocations per
workgroup. <code>maximumIterations</code> defaults to 32 and accepts 0–64. SCS uses zero iterations.</p>
<p>{/* lens:GPURasterInfiltration */}</p>
<p>{/* parameters: GPURasterInfiltration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterinfiltration-parameters"><code>GPURasterInfiltration</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPURasterInfiltration</code>.</p>
<ul>
<li>Packer: <code>getGPURasterInfiltrationParameterValues(settings)</code>, writes <code>GPU_RASTER_INFILTRATION_PARAMETER_LENGTH</code> (6) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterInfiltrationParameterValues</code>:</p>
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
<td>Duration of this rainfall interval in seconds.</td>
</tr>
<tr>
<td><code>hydraulicConductivity</code> (optional)</td>
<td><code>number</code></td>
<td>Green-Ampt saturated hydraulic conductivity, in m/s. Required unless bound as a band.</td>
</tr>
<tr>
<td><code>wettingFrontSuctionHead</code> (optional)</td>
<td><code>number</code></td>
<td>Green-Ampt wetting-front suction head, in meters. Required unless bound as a band.</td>
</tr>
<tr>
<td><code>moistureDeficit</code> (optional)</td>
<td><code>number</code></td>
<td>Green-Ampt volumetric moisture deficit in [0, 1]. Required unless bound as a band.</td>
</tr>
<tr>
<td><code>curveNumber</code> (optional)</td>
<td><code>number</code></td>
<td>SCS curve number in [1, 100]. Required unless bound as a band.</td>
</tr>
<tr>
<td><code>initialAbstractionRatio</code> (optional)</td>
<td><code>number</code></td>
<td>SCS initial abstraction as a fraction of potential retention in [0, 1]. Defaults to 0.2.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerrainheightabovedrainage-gputerrainwatersheds-gputerrainstreamorder-and-gputerrainhydrologicindices"><code>GPUTerrainHeightAboveDrainage</code>, <code>GPUTerrainWatersheds</code>, <code>GPUTerrainStreamOrder</code>, and <code>GPUTerrainHydrologicIndices</code></h3>
<p>Products derived from <code>GPUTerrainFlow</code> outputs. Each takes a <code>grid</code> and D8 <code>flowDirections</code>, plus
<code>streams</code> or <code>accumulation</code> where needed, and writes into an <code>output</code> bag. The direction codes are
ESRI by default (1 east, then powers of two clockwise), which is what <code>GPUTerrainFlow</code>, ArcGIS,
pysheds and WhiteboxTools with <code>--esri_pntr</code> write. A grid from another tool needs the compile-time
<code>directionEncoding</code> prop: <code>'whitebox'</code> for the WhiteboxTools default pointer (1 north-east, then
powers of two clockwise) and <code>'taudem'</code> for a TauDEM D8 grid (1 east, then 2 to 8
counter-clockwise). Without it a Whitebox grid is read 45 degrees off with no error, because all its
codes are valid ESRI codes, and most TauDEM codes are read as terminal cells. In every encoding 0
is a terminal cell, <code>0xffffffff</code> a cell without data and <code>0xfffffffe</code> an unresolved direction, so
map the tool's own no-data value to <code>0xffffffff</code>.</p>
<p><strong>Direction codes are raster offsets, not compass bearings.</strong> In every encoding "south" means the
next row (<code>row + 1</code>), "north" the previous row and "east" the next column. No hydrology class reads
the row sign of the grid affine (<code>grid.affine[4]</code>), and <code>GPUTerrainFlow</code> writes its <code>flowDirections</code>
by the same rule, so producer and consumers agree on any grid. On a north-up raster (rows advance
south), which is how ArcGIS, WhiteboxTools and TauDEM write their grids, the names are true compass
directions. On a grid whose rows advance north, code 4 of <code>GPUTerrainFlow</code> points geographically
north. A tool's direction grid held with its rows flipped to advance north still carries the tool's
compass codes and would be followed mirrored north to south with no error: flip the rows back, or
exchange the north and south codes, before passing it in.</p>
<p><code>GPUTerrainFlowDistance</code>,
<code>GPUTerrainStreamNetwork</code>, <code>GPUTerrainCatchmentSummary</code> and <code>GPUTerrainTiledFlow</code> take the same
prop. The inputs of the four products stay inputs; the convergence words are
<code>output.status.converged</code>, <code>output.status.iterationLimitReached</code> (1 when the cap ran out before
convergence) and <code>output.status.iterationCount</code>, and the iteration caps are <code>maximumIterations</code>.</p>
<ul>
<li>
<p><code>GPUTerrainHeightAboveDrainage</code>: HAND (Rennó et al. 2008), the height of each cell above the
first stream cell on its D8 path, with an optional <code>output.drainageCells</code> index output. A path that
first meets an unresolved stream word gives NaN and <code>GPU_TERRAIN_DRAINAGE_UNRESOLVED</code>.
It also accepts D-infinity fractions; the <a href="/luma-contributors/docs/api/gpu-terrain/height-above-drainage">HAND guide</a> defines the
fractional recurrence, branch-contamination rules, drainage codes and mode-specific budgets.</p>
</li>
<li>
<p><code>GPUTerrainWatersheds</code>: labels every cell (<code>output.labels</code>) with its nearest downstream pour point (nested pour
points give nested watersheds). Without pour points it labels drainage basins by their outlet or
pit cell.</p>
</li>
<li>
<p><code>GPUTerrainStreamOrder</code>: Strahler order on the stream mask (<code>output.streamOrder</code>), with an optional
<code>output.status.iterationCount</code>. The CPU and GPU stream-order graph operations accept
<code>streamOrder</code> and <code>status</code> in <code>output</code>. The nested <code>output.status</code> accepts <code>converged</code>,
<code>iterationLimitReached</code> and <code>iterationCount</code>. Both maps reject unknown enumerable keys at
construction, including keys whose value is <code>undefined</code>.
Unknown stream word <code>0xffffffff</code> and the stream cells below it keep unknown order <code>0xffffffff</code>;
<code>0xfffffffe</code> in this input is membership, while that value in <code>flowDirections</code> is unknown direction.</p>
</li>
<li>
<p><code>GPUTerrainFlowDistance</code> (<code>output.distance</code>) and <code>GPUTerrainStreamNetwork</code> (<code>output.lengths</code>)
measure in grid affine units with the default <code>cellSizeMode: 'uniform'</code>, and in WGS84 ground
metres with <code>'geographic'</code> or <code>'web-mercator'</code> on an axis-aligned grid. With <code>transitionCosts</code>,
flow distance sums costs in caller units. Stream-network <code>output.positions</code> are grid affine
coordinates relative to <code>localOrigin</code> in all modes.</p>
</li>
<li>
<p><code>GPUTerrainHydrologicIndices</code>: computes, from contributing area in m²
(<code>accumulationUnits: 'area'</code>, any routing), into <code>output.descentTangent</code>, <code>output.specificCatchmentArea</code>,
<code>output.wetnessIndex</code> and <code>output.streamPowerIndex</code>:</p>
<ul>
<li>specific catchment area <code>a = A / b</code>;</li>
<li>topographic wetness <code>ln(a / tan β)</code>;</li>
<li>stream power <code>a · tan β</code>;</li>
</ul>
<p><code>output.descentTangent</code> is <code>tan β</code>, the tangent of the steepest D8 descent (rise over run,
dimensionless), clamped to the per-frame <code>minimumSlope</code> (default 0.001).
The contour width <code>b</code> is the geometric mean of the cell axis lengths, computed with scaling when
their product leaves the float32 range. Wetness uses <code>ln(a) - ln(tan β)</code> when only the final
quotient risks overflow or underflow. If forming <code>a = A / b</code> itself risks either, wetness uses
<code>ln(A) - ln(b) - ln(tan β)</code>, so it can stay finite even when the specific catchment area
exceeds the float32 range. Ordinary inputs use the direct quotients.</p>
</li>
</ul>
<p>HAND and watersheds resolve D8 paths by GPU pointer jumping, which needs about log₂(path length)
gated rounds. Stream order is Strahler by levels on the Euler tour of the stream forest: one
list ranking, then per level a scatter, a prefix scan (<code>GPUScan</code>) and a gather, at most
<code>floor(log2(n))</code> levels, each gated on the GPU; <code>maximumIterations</code> bounds only the pull rounds
used when the <code>2 n</code> tour words exceed one storage binding (grids above 4096 x 4096 cells), and
<code>status.iterationCount</code> reports the ranking rounds. A receiver cycle (caller-supplied directions
only) leaves every cell of its component at <code>0xffffffff</code> and clears <code>converged</code>. Every iterative contributor stops early on the
GPU and can publish <code>output.status.converged</code>.</p>
<p><code>CPUTerrainWatershedsOperation</code> honors an explicit <code>maximumIterations</code> with synchronous
pointer-jumping rounds, including the unchanged confirming round. A three-cell eastward chain
<code>[1,1,0]</code> with budget one labels every cell 2 but reports <code>converged=0</code>,
<code>iterationLimitReached=1</code>, and <code>iterationCount=1</code>; budget two confirms convergence. Pointers
that have not reached a fixpoint produce unresolved labels. Without an explicit budget the
CPU operation retains its complete memoized walk and zero-round diagnostics. Explicit budgets
must lie in <code>[1,1024]</code> on the CPU function and both operation forms. Explicitly budgeted GPU
watershed rounds read a separate pointer snapshot, so <code>[1,1,1,0]</code> at budget one produces
<code>[UNRESOLVED,3,3,3]</code> and status <code>[0,1,1]</code> independent of scheduling. The default GPU route
retains in-place jumping. The budget and output selection, including inherited getters, are
captured once at construction in both operation forms. Terrain flow operations require at least
one per-cell writer; status-only selections are rejected. Filled elevation and fill diagnostics
require <code>fillDepressions</code>, flat diagnostics require <code>resolveFlats</code>, and accumulation diagnostics
require <code>accumulation</code> or <code>streams</code>. Both operation forms reject unknown routing, cell-size and
accumulation-unit options at construction; watershed forms likewise reject unknown direction encodings.</p>
<p>Pointer stability alone does not certify a watershed: the reached cell must have no original
receiver, or be an explicit pour point. On directions <code>[1,16,0]</code> and budget two, doubling makes
the cycle's pointers look like terminals, but the original receivers remain cyclic. Both forms
publish labels <code>[0xfffffffe,0xfffffffe,2]</code> and <code>(converged,iterationLimitReached,iterationCount)</code>
<code>(0,0,2)</code>. A pour point at cell 0 legitimately stops that cycle.</p>
<p>An unmarked unresolved direction also clears watershed convergence on both forms. Directions
<code>[1,0xfffffffe,0xffffffff,1,0]</code> give two unresolved labels, invalid label <code>0xffffffff</code> and
resolved labels <code>[4,4]</code>, with convergence/limit <code>0/0</code>; a pour point at cell 1 intercepts the
unknown direction and restores convergence.</p>
<p>D8 HAND applies the original-receiver check with stream cells as stops. Directions <code>[1,16]</code>
and no streams give two <code>GPU_TERRAIN_DRAINAGE_UNRESOLVED</code> words, NaN heights and convergence 0,
even after the cycle collapses to stable pointers. With streams <code>[1,0]</code>, both drainage cells
are 0 and convergence is 1. The loop may stop before exhausting its budget in either case.
Both D8 and fractional HAND clear <code>converged</code> for unknown drainage, including stream word
<code>0xffffffff</code> and its unresolved dependents. Unknown membership alone does not set
<code>iterationLimitReached</code>; known outlets without streams remain complete with NaN height and no
drainage. Missing drainage retains precedence over an unknown fractional branch.</p>
<p>An explicit CPU flow <code>maximumFlatIterations</code> in <code>[1,1024]</code> bounds each of the three tiled flat
stages and includes unchanged confirmation. With filling, zero epsilon and a 3×3 plateau of
tens, budget one reports <code>flatsConverged=0</code>, <code>flatsIterationCount=3</code>; filled elevation remains
nine tens. An unfinished fill clears <code>flatsConverged</code> as well, even when the fill flag is
omitted. The 3×3 rim-2/centre-0 bowl at epsilon 0.25, fill cap one and flat cap two gives nine
unresolved directions and flat convergence 0; fill cap two gives centre direction 1 and flag 1.
Incomplete flats suppress dependent routing outputs. The no-budget CPU route keeps
its complete traversals and zero-round count. Plain CPU tile halos read a round snapshot;
directional sweeps publish within each line. GPU scheduling across lines can change finite-budget completion. Flat status is computed even when
only filled elevation is requested, and either status word can be omitted independently.
The two flat status words share one writable finalizer dispatch: pooled words require disjoint
256-byte binding windows (offsets 0/4 are refused; 0/256 are legal).</p>
<p>Chain the contributors by wrapping a flow output with <code>makeGPURasterBand(view, grid)</code> where a
downstream contributor takes a band (the <code>elevation</code> of HAND and the hydrologic indices); the
direction, stream and accumulation views feed the other inputs directly.</p>
<p>The example uses a finite stream threshold of <strong>1,800 m²</strong> with <code>accumulationUnits: 'area'</code>: two
30 m cells contribute that much area. The omitted threshold defaults to no streams. On the 3×2
DEM <code>[6,5,4,3,2,1]</code>, this threshold gives streams <code>[0,0,0,1,1,1]</code>; a threshold of 500 m² would
mark every cell because each cell already contributes 900 m². Both parameter writes use the same grid.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainFlow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainFlowParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainHydrologicIndicesParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainHeightAboveDrainage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainWatersheds,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainStreamOrder,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainHydrologicIndices</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterMetadata,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterBand</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> flowParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> indexParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> filledElevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> accumulation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> heightAboveDrainage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> wetnessIndex</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> flowDirections</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streams</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pourPoints</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> streamOrder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Accumulation is area: each 30 m cell contributes 900 m².</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">flowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUTerrainFlowParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({fillEpsilon: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, streamThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1800</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">indexParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainHydrologicIndicesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({minimumSlope: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.001</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainFlow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: flowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fillDepressions: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    resolveFlats: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    flowRouting: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'d8'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    accumulationUnits: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {filledElevation, flowDirections, accumulation, streams}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> surface</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(filledElevation, grid, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'filled'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainHeightAboveDrainage</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation: surface,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    flowDirections,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    streams,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {heightAboveDrainage}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainWatersheds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({grid, flowDirections, pourPoints, output: {labels}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainStreamOrder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({grid, flowDirections, streams, output: {streamOrder}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainHydrologicIndices</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation: surface,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    accumulation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: indexParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {wetnessIndex}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<h4 id="gputerrainheightabovedrainage"><code>GPUTerrainHeightAboveDrainage</code></h4>
<p>Subtracts the elevation of each cell's first downstream stream cell from its own, found by pointer jumping along D8 paths.</p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (result)</a></p>
<h4 id="how-it-computes-34">How it computes</h4>
<p>{/* lens:GPUTerrainHeightAboveDrainage */}</p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (iterations)</a></p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-height-above-drainage">View Height above nearest drainage (graph)</a></p>
<h4 id="gputerrainwatersheds"><code>GPUTerrainWatersheds</code></h4>
<p>Labels every cell with the outlet or pit cell its D8 path reaches, resolved by pointer jumping.</p>
<p><a href="/luma-contributors/fn/terrain-watersheds">View Watershed delineation (result)</a></p>
<h4 id="how-it-computes-35">How it computes</h4>
<p>{/* lens:GPUTerrainWatersheds */}</p>
<p><a href="/luma-contributors/fn/terrain-watersheds">View Watershed delineation (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-watersheds">View Watershed delineation (iterations)</a></p>
<p><a href="/luma-contributors/fn/terrain-watersheds">View Watershed delineation (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-watersheds">View Watershed delineation (graph)</a></p>
<h4 id="gputerrainstreamorder"><code>GPUTerrainStreamOrder</code></h4>
<p>Assigns Strahler order to stream cells by levels on the Euler tour of the stream forest.</p>
<p><a href="/luma-contributors/fn/terrain-stream-order">View Strahler stream order (result)</a></p>
<h4 id="how-it-computes-36">How it computes</h4>
<p>{/* lens:GPUTerrainStreamOrder */}</p>
<p><a href="/luma-contributors/fn/terrain-stream-order">View Strahler stream order (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-stream-order">View Strahler stream order (iterations)</a></p>
<p><a href="/luma-contributors/fn/terrain-stream-order">View Strahler stream order (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-stream-order">View Strahler stream order (graph)</a></p>
<h4 id="gputerrainhydrologicindices"><code>GPUTerrainHydrologicIndices</code></h4>
<p>Combines upstream area and the D8 <code>descentTangent</code> into specific catchment area, topographic wetness and stream power.</p>
<p><a href="/luma-contributors/fn/terrain-hydrologic-indices">View Wetness and stream power indices (result)</a></p>
<p>{/* parameters: GPUTerrainHydrologicIndices generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputerrainhydrologicindices-parameters"><code>GPUTerrainHydrologicIndices</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainHydrologicIndices</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainHydrologicIndicesParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainHydrologicIndicesParameterValues</code>:</p>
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
<td><code>minimumSlope</code> (optional)</td>
<td><code>number</code></td>
<td>Lower bound applied to <code>tan(beta)</code> before the indices are formed, so filled flats do not give an infinite wetness index. Negative or non-finite values act as 0 (no clamp: zero slopes give <code>+Infinity</code> wetness and zero stream power). Defaults to <code>GPU_TERRAIN_HYDROLOGIC_INDICES_DEFAULT_MINIMUM_SLOPE</code> (0.001, about 0.06 degrees).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-37">How it computes</h4>
<p>{/* lens:GPUTerrainHydrologicIndices */}</p>
<p><a href="/luma-contributors/fn/terrain-hydrologic-indices">View Wetness and stream power indices (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-hydrologic-indices">View Wetness and stream power indices (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-hydrologic-indices">View Wetness and stream power indices (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-hydrologic-indices">View Wetness and stream power indices (graph)</a></p>
<h3 id="gputerrainpourpointsnap"><code>GPUTerrainPourPointSnap</code></h3>
<p><code>GPUTerrainPourPointSnap</code> moves each supplied outlet to the highest eligible flow-accumulation
cell within an inclusive center-to-center ground distance. Use the same grid for flow accumulation,
snapping and watershed delineation. Wrap <code>GPUTerrainFlow</code>'s <code>output.accumulation</code> view with
<code>makeGPURasterBand(accumulation, grid)</code>. To require a converged surface, wire the flow output's
<code>status.accumulationConverged</code> to the snapper's <code>accumulationConverged</code> port.</p>
<h4 id="how-it-computes-38">How it computes</h4>
<p>{/* lens:GPUTerrainPourPointSnap */}</p>
<p>Construction uses the full binary64 affine basis, including rotation and shear, to select the
offsets and order them by exact squared ground distance. The GPU checks each outlet independently.
A candidate needs a finite raw sample distinct from any raw nodata sentinel and, when supplied,
nonzero band validity. Use band validity to restrict the search to stream cells. A nodata sentinel
may be NaN or a number that rounds to a finite float32 value.</p>
<p>Eligibility and score order use the mathematical calibrated value with scale and offset rounded
to float32. The calibrated value must be in <code>[0, 2^128 − 2^104]</code>. Negative scale reverses raw-value
order and zero scale makes all eligible scores equal. Ties go to the shorter distance, then to the
lowest row-major cell index. An outlet already at its winning cell keeps its index and zero distance.</p>
<p>Outputs keep input order and have exactly one row per outlet. An unresolved row retains its ID and
writes cell <code>0xffffffff</code>, NaN distance and validity zero. A resolved row has validity one and a
float32 distance. The required <code>output.status.unresolvedCount</code> is a single uint32 row. Invalid
outlet indices, empty neighbourhoods and a supplied convergence word other than one contribute
to that count. With zero outlets, the graph writes only the status scalar, setting it to zero.
Empty row views may start at the end of their backing buffers. Keep the writable scalar disjoint
from the accumulation values, validity and convergence inputs even for an empty submission.</p>
<p>Pass nonempty <code>output.pourPoints</code> directly to <code>GPUTerrainWatersheds</code> on the same graph. Watersheds
ignore unresolved cell indices and use the earliest input row when outlets share a winning cell.
Use that row in <code>output.pourPointIds</code> to recover the caller's ID.</p>
<p>{/* constructor-parameters: GPUTerrainPourPointSnap */}</p>
<h4 id="gputerrainpourpointsnap-parameters"><code>GPUTerrainPourPointSnap</code> parameters</h4>
<p>Import <code>GPUTerrainPourPointSnap</code> from <code>@luma-contributors/analysis/gpu-terrain</code>.</p>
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
<td><code>id</code> (optional)</td>
<td><code>string</code></td>
<td>Node and transient ID prefix. Defaults to <code>'terrain-pour-point-snap'</code>.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Shared affine raster grid for accumulation and watershed flow directions.</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Supports <code>'uniform'</code>, the default.</td>
</tr>
<tr>
<td><code>searchDistance</code></td>
<td><code>number</code></td>
<td>Inclusive radius in native linear grid units. Zero tests the original cell.</td>
</tr>
<tr>
<td><code>accumulation</code></td>
<td><code>GPURasterBufferBand&#x3C;'float32'></code></td>
<td>Packed row-major flow accumulation with optional validity, nodata and calibration.</td>
</tr>
<tr>
<td><code>accumulationConverged</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>One word. A value other than one suppresses all matches.</td>
</tr>
<tr>
<td><code>pourPoints</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Original outlet cells as <code>row * grid.width + column</code>.</td>
</tr>
<tr>
<td><code>pourPointIds</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>One arbitrary caller ID per outlet.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUTerrainPourPointSnapOutput</code></td>
<td>Caller-owned <code>pourPoints</code>, <code>pourPointIds</code>, <code>distance</code>, <code>validity</code> and <code>status.unresolvedCount</code> views.</td>
</tr>
</tbody>
</table>
<p>{/* /constructor-parameters */}</p>
<p>The grid, radius, band metadata, view shapes and presence of optional ports are fixed at construction.
View contents may change between frames. Use one packed view per port. For nonempty submissions,
use separate input and output buffers and disjoint writable storage binding ranges. Device
storage-binding limits also apply.</p>
<p>Searches stay inside a single uniform planar tile. The radius must lie in <code>[0, 2^127]</code> in native
linear units and fit <code>GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS</code> (32 cells per pixel axis)
after clipping to the tile extent. The parameter table holds at most 4,225 offsets. The largest
affine basis coefficient magnitude must be in <code>[2^-110, 2^127]</code> and the magnitude of the determinant
after power-of-two normalization must be at least <code>1/256</code>. Projected grids use their native
linear units for both radius and distance. Without CRS metadata, supply an affine in consistent
linear units. Recognized geographic CRSs, angular axes and latitude-dependent spacing are unsupported.</p>
<h3 id="gputerrainflowfield"><code>GPUTerrainFlowField</code></h3>
<p>Deflects a uniform horizontal wind over an elevation grid onto the terrain tangent plane, giving a wind vector per cell.</p>
<p><a href="/luma-contributors/fn/terrain-flow-field">View Terrain-following wind field (result)</a></p>
<p>Terrain-following wind for the flow contributors. A uniform horizontal wind is projected onto the
terrain tangent plane, <code>v = w − (w·g) g / (1 + |g|²)</code>, using central-difference gradients in ground
meters (uniform, Web Mercator, or geographic cells, one-sided at the border). Wind across a slope
is unchanged; wind into a slope slows, so flow bends around ridges. The output is the <code>velocities</code>
format of <code>GPUParticleAdvection</code>, <code>GPUStreamlines</code>, and <code>GPULineIntegralConvolution</code>, written in the
raster frame (u along columns, v along rows) to <code>output.velocities</code>. Cells next to nodata are NaN.
Wind and vertical exaggeration are per-frame settings; the cell size and latitude band come from
the <code>grid</code>, which the packer takes as its second argument.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTerrainFlowField,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTerrainFlowFieldParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParticleAdvection} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> windParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> advectionParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> velocities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One float32x2 row per particle.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One word per particle (positions.length).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> generations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One word per particle (positions.length).</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> advectionWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTerrainFlowField</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elevation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: windParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {velocities}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">windParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTerrainFlowFieldParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({wind: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParticleAdvection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    velocities,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldWidth: width,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldHeight: height,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: advectionParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    uint32Parameters: advectionWords.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    state: {positions, ages, generations}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<h4 id="how-it-computes-39">How it computes</h4>
<p>{/* lens:GPUTerrainFlowField */}</p>
<p><a href="/luma-contributors/fn/terrain-flow-field">View Terrain-following wind field (datum)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow-field">View Terrain-following wind field (formula)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow-field">View Terrain-following wind field (kernel)</a></p>
<p><a href="/luma-contributors/fn/terrain-flow-field">View Terrain-following wind field (graph)</a></p>
<p>{/* parameters: GPUTerrainFlowField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerrainflowfield-parameters"><code>GPUTerrainFlowField</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainFlowField</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainFlowFieldParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_FLOW_FIELD_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainFlowFieldParameterValues</code>:</p>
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
<td><code>wind</code></td>
<td><code>readonly [number, number]</code></td>
<td>Horizontal wind <code>[x, y]</code> in the raster frame: x along increasing columns, y along increasing rows (south for a north-up raster whose row 0 is the northern edge). Any speed unit; the output velocities share it.</td>
</tr>
<tr>
<td><code>verticalExaggeration</code> (optional)</td>
<td><code>number</code></td>
<td>Factor applied to the elevation gradient before deflection. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputerraintraversabilitycost"><code>GPUTerrainTraversabilityCost</code></h3>
<p><code>GPUTerrainTraversabilityCost</code> builds travel friction and directed edge costs for a DEM
calibrated to metres. Add it to a graph with <code>graph.add(new GPUTerrainTraversabilityCost(props))</code>.
Pass an orthogonal raster grid, a buffer or sampled texture DEM, and optionally a co-registered
<code>uint32</code> surface class band with identity calibration. The affine defines the raster order and
spacing. Uniform spacing uses affine lengths in ground metres. Axis-aligned geographic and
Web Mercator grids use latitude-dependent ground spacing.</p>
<p>Initialize a 266-float <code>GPUParameterBuffer</code> with
<code>getGPUTerrainTraversabilityCostParameterValues({profile, classMultipliers}, grid)</code>. Replay with
new packed values to change the profile, class multipliers, or affine-derived spacing while
retaining the dimensions and axes permitted by the compiled cell-size mode. Short geographic
or Web Mercator extents whose row edges coincide after float32 rounding use the common latitude
scale with the packed spacing. To change dimensions, cell-size mode, window, band metadata, or
attached views, declare a new graph. Band contents and their validity masks can change between
submissions.</p>
<p>The pedestrian preset uses Tobler speed, <code>6 exp(-3.5 abs(grade + 0.05))</code> km/h. The wheelchair
preset uses 4 km/h with an absolute grade limit of 0.0833 and a 0.02 m step limit. The vehicle
preset uses 12 km/h with a 0.3 grade limit. The robot preset uses 3 km/h with a 0.15 m step limit.
These presets illustrate the model. A custom profile can set its speed, preferred grade,
grade sensitivity, slope and step limits, and roughness weight for the intended agent and DEM.
Surface class multipliers start at class 0. Use <code>null</code> for closed classes. Invalid, missing
and unlisted classes also block travel.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Format and length</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.isotropicCost</code></td>
<td>float32, one per cell</td>
<td>Seconds per ground metre. Mean of uphill and downhill paces at the local gradient magnitude, after surface and roughness factors. NaN for barriers or unrepresentable scalar costs.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>uint32, one per cell</td>
<td>One where scalar friction is usable.</td>
</tr>
<tr>
<td><code>output.directionalCosts</code></td>
<td>float32, eight planes of one row per cell</td>
<td>Outgoing move time in seconds, in <code>GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS</code> order. Off-grid, blocked and unrepresentable moves are positive infinity.</td>
</tr>
<tr>
<td><code>output.impassableMask</code></td>
<td>uint32, one per cell</td>
<td>One for a physical barrier or unusable input. Individual directed moves can still be finite when scalar friction overflows.</td>
</tr>
<tr>
<td><code>output.status.invalidCount</code></td>
<td>optional uint32, one row</td>
<td>One when the GPU rejects the packed parameter header and blocks every cell. Zero otherwise.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>optional uint32, one row</td>
<td>One for a valid header because scalar friction approximates directed routing. Zero for an invalid header.</td>
</tr>
</tbody>
</table>
<p>Each outgoing move uses signed elevation rise divided by horizontal ground distance at the
edge midpoint. Its pace is multiplied by that distance and the average of the endpoint
surface and roughness factors. A move must pass the profile's edge grade and step limits.
A diagonal needs two passable endpoints. All output views are caller-owned. Disjoint
aligned slices of one buffer can hold outputs written by separate passes.</p>
<p>The window is <code>'3x3'</code> by default, with <code>'5x5'</code> and <code>'7x7'</code> alternatives. It is centered on each
cell, clipped to the grid and skips missing DEM samples. Roughness is the RMS residual from
the local tangent plane. It multiplies pace by <code>1 + roughnessWeight * RMS</code>. The step proxy is
the greatest absolute rise between adjacent samples, including diagonals, in the window.
Its result depends on DEM resolution and can classify a coarse ramp as a barrier.</p>
<p>Nodata and validity are resolved in raw DEM units. The kernel subtracts raw heights before
scaling, so the calibration offset cancels and native integer codes retain their differences.
With nonzero scale, raw float32 differences must fit float32 before scaling. If the sum of
squared roughness residuals overflows float32, the cell is unusable even when the final
weighted RMS would fit. The surface table takes at most 256 classes. Packed plane indexing
limits the grid to 536,870,911 cells. The directional stack occupies 32 bytes per cell in one
binding, which further limits usable dimensions according to device storage limits.</p>
<p>Use <code>output.isotropicCost</code> and <code>output.validity</code> as a float32 friction band for
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucostdistance"><code>GPUCostDistance</code></a> on the same grid.
Scalar friction can admit a profile-forbidden move when the local gradient differs from the
edge grade. For example, the two interior cells of a unit-spaced DEM row <code>[0, 1, 0, 1]</code> have
zero central grade even though the connecting edge exceeds the vehicle limit. Use the directed
stack for routing that enforces each move limit. <code>GPURasterWalkingCost</code> already provides
directed Tobler relaxation and computes its transitions internally.</p>
<p>{/* lens:GPUTerrainTraversabilityCost */}</p>
<p>{/* parameters: GPUTerrainTraversabilityCost generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputerraintraversabilitycost-parameters"><code>GPUTerrainTraversabilityCost</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainTraversabilityCost</code>.</p>
<ul>
<li>Packer: <code>getGPUTerrainTraversabilityCostParameterValues(settings, grid)</code>, writes <code>GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTerrainTraversabilityCostParameterValues</code>:</p>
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
<td><code>profile</code> (optional)</td>
<td><code>GPUTerrainTraversabilityProfile | 'pedestrian' | 'wheelchair' | 'vehicle' | 'robot'</code></td>
<td>Named preset or custom profile. Default pedestrian.</td>
</tr>
<tr>
<td><code>classMultipliers</code> (optional)</td>
<td><code>readonly (number | null)[]</code></td>
<td>Positive float32 multipliers indexed by unsigned class. Null entries and unlisted classes are impassable. Required for any class to pass when a surface-class band is attached.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="parameter-packers">Parameter packers</h3>
<p>Every contributor reads its per-frame settings from a packed <code>float32</code> view, <code>parameters</code>; the
packer writes it and its <code>*_PARAMETER_LENGTH</code> constant sizes it. Each contributor section ends with a
generated "parameters" subsection listing its packer, length constant and settings fields. Packers
with a <code>grid</code> argument take the frame's <code>GPURasterMetadata</code> and write its cell size and row edges, so
those never appear in the settings object.</p>
<p>Helpers that derive packer inputs or kernel tables:</p>
<ul>
<li>point horizon: <code>getGPUPointHorizonDistanceLattice</code>, <code>getGPUPointHorizonSegments</code>;</li>
<li>horizon: <code>getGPUTerrainHorizonDirection</code>, <code>getGPUTerrainHorizonStepDistances</code>;</li>
<li>solar: <code>getGPUSolarIrradianceSunTable</code>, <code>getGPUSolarDirectNormalIrradiance</code>,
<code>getSolarRefractionDegrees</code>, <code>getSolarTimeParameter</code>;</li>
<li>texture shading: <code>getGPUTextureShadingKernel</code>, <code>getGPUTextureShadingCascadeSigmas</code>;</li>
<li>relief: <code>getGPUMultiScaleReliefRadii</code>, <code>getGPULocalDominanceShifts</code>.</li>
</ul>
<h3 id="capped-loops-and-compile-cost">Capped loops and compile cost</h3>
<ul>
<li>A loop stopped by its iteration limit never writes a value that reads as converged (library
rule 9): unresolved cells carry NaN or a <code>*_UNRESOLVED</code> constant, see each contributor's TSDoc.</li>
<li>A loop index never reaches WGSL text: gated rounds, horizon sectors, cumulative-viewshed
batches, point-horizon chunks and jump-flood steps read their position from a GPU word, so
every iteration of a kernel shares one pipeline (default <code>GPUTerrainFlow</code> with fill and flats
compiles 15 relaxation pipelines, not about 60).</li>
<li><code>GPUTerrainCumulativeViewshed</code> sizes each dispatch to about 2^28 sight-line samples
(<code>GPU_TERRAIN_CUMULATIVE_VIEWSHED_SAMPLES_PER_DISPATCH</code>); a large grid splits one observer
across dispatches.</li>
<li><code>GPUPointHorizonVisibility</code> stops the occlusion test one ground pixel before the target by
default; mt-image's 150 m is <code>GPU_POINT_HORIZON_MT_IMAGE_TARGET_IGNORE_DISTANCE</code>.</li>
<li><code>GPUSimpleLocalRelief</code> and <code>GPUTerrainVectorRuggedness</code> compile for <code>maximumRadius</code> and read
the window <code>radius</code> per frame from <code>parameters</code>, so changing the radius does not recompile.</li>
<li>D-infinity and MFD accumulation compute each cell's routing once (<code>routing-prepare</code>) instead of
re-deriving every donor's facets in every round.</li>
</ul>`};export{e as default};