var e={slug:`api/gpu-raster`,title:`Raster analysis`,html:`<h1 id="raster-analysis">Raster analysis</h1>
<h2 id="check-alignment-before-extracting-bands">Check alignment before extracting bands</h2>
<p>Retain the upstream <code>GPURaster({metadata, bands})</code> until alignment has been checked. A bare band
or extracted view does not carry enough grid metadata to detect a shifted acquisition.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURaster} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterBand, makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createAlignedRaster</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">redView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">second</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURaster</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> metadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">200</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], rowDirection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'south'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> first</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURaster</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    metadata, bands: [</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(redView, metadata, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'red'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">assertCompatibleWith</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(second); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Reject before extracting any views.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> red</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'red'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstCenter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getPixelWorldPosition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [115, 185]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {first, red, firstCenter};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Here <code>second</code> comes from the same graph and a separately loaded acquisition. Identical grids
pass. A one-column shift to affine <code>[30,0,130,0,-30,200]</code> has first center <code>[145,185]</code> and
<code>assertCompatibleWith</code> throws. Check masks and every required band on the same aligned grid;
this check never resamples.</p>
<p><code>makeGPURasterBand(values, grid, {verticalDatum})</code> returns a buffer band with optional typed <code>verticalDatum</code> metadata. Raster construction snapshots preserve the declaration. Operators that compare vertical datums use it to check compatibility.</p>
<p>GDAL's <code>[GT0,GT1,GT2,GT3,GT4,GT5]</code> maps to library affine
<code>[GT1,GT2,GT0,GT4,GT5,GT3]</code>. In the axis-aligned factory, supply <strong>cell-size magnitudes</strong>
<code>[30,30]</code> and choose <code>rowDirection: 'south'</code> (default, negative row step) or <code>'north'</code>
(positive row step). Passing <code>[30,-30]</code> with the default reverses rows.</p>
<h3 id="crs-and-cost-units">CRS and cost units</h3>
<p>A CRS declaration does not select a ground-distance model. For a grid declared
<code>coordinateReferenceSystem: {authority: 'EPSG:4326'}</code> with one-degree cells centered on the
equator, set <code>cellSizeMode: 'geographic'</code> explicitly on <code>GPUCostDistance</code> (or its CPU/operation
form). Unit friction and source cell 0 produce <code>[0,111319.4921875]</code> across two east-west cells;
omitting <code>cellSizeMode</code> uses <code>'uniform'</code> and produces <code>[0,1]</code> in coordinate units instead.
With a projected meter CRS, 10 m cells, <code>cellSizeMode: 'uniform'</code>, friction <code>[1,3,1]</code> and
source 0 produce <code>[0,20,40]</code>: each transition costs distance times the mean endpoint friction.
Friction is cost per selected distance unit; costs use that distance unit times friction.
See <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucostdistance">cost-distance contracts</a>.</p>
<h2 id="overview">Overview</h2>
<p><code>@luma-contributors/analysis/raster-analysis</code> provides nodata-aware raster analysis contributors that
compose through <code>GPUCommandGraph</code>: zonal statistics, stretches, isolines, distance and cost
surfaces, polygon rasterization, change detection, flow textures, fill nodata, tile reprojection,
fractional coverage and spectral indices. Storage, overviews, pixel operations, statistics, filters,
morphology, connected components and contours are owned by
<a href="https://luma.gl/docs/api-reference/experimental/gpu-raster">luma.gl GPU Raster</a>.</p>
<h2 id="when-to-use-it">When to use it</h2>
<p>Use these contributors for analytical raster pipelines whose intermediate bands, masks, labels or
statistics should remain on the GPU. Image-only presentation effects that do not need analytical
values usually belong in a renderer or shader module instead.</p>
<h2 id="choose-a-task">Choose a task</h2>
<h3 id="raster-analysis-start-and-choose">Raster analysis: Start and choose</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/operations">Raster analysis operations</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis">GPURaster analysis contributors</a></p>
</li>
</ul>
<h3 id="raster-analysis-prepare-surfaces-and-geometry">Raster analysis: Prepare surfaces and geometry</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion">Raster, terrain and geometry expansion</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/contrast-equalization">Raster contrast equalization</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Nodata filling</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">GPURasterTileReprojection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterexporttiles">Stream raster and overview tiles</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets">Label surface nets</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses">Raster operation recordings</a></p>
</li>
</ul>
<h3 id="raster-analysis-summarize-zones-and-local-structure">Raster analysis: Summarize zones and local structure</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">GPURasterFractionalZonalDistribution</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">GPURasterFractionalCategoricalStatistics</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">Focal cross-band statistics</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-patches">Raster patch metrics and sieving</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">GPUIsolines: seam-safe tiles and vector overlays</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/spectral-filter">Spectral raster filtering</a></p>
</li>
</ul>
<h3 id="raster-analysis-compare-spectra-and-embeddings">Raster analysis: Compare spectra and embeddings</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">Calibrated spectral indices</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-embedding-codecs">Embedding raster codecs</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings">Embedding rasters</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/training-samples">Spatially blocked raster training samples</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/neural-field">Raster neural fields</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/representation-error">Raster reconstruction error</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing">Bounded remote-sensing contributors</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastercloudmask">Raster cloud masking</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/monocular-depth">Monocular depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/multiview-depth">Multiview depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/plane-sweep-depth">Calibrated plane-sweep depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything">Promptable image segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2">SAM 2.1 promptable image segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2#gpuvideosegmentanything2">SAM 2.1 promptable video segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gpuvideosegmentanything">Promptable video segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addinstancesegmentationrecipe">Tiled instance segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gputinyclipencoder">TinyCLIP text and image embeddings</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addtinyclippromptextractionrecipe">Text-grounded instance extraction</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match">Sparse image feature matching</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/depth-odometry">Depth-assisted frame odometry</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match#gpukeyframeselection">Camera keyframe selection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-geometry">Monocular metric image geometry</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-geometry#gpuimageheightsurface">Image height above ground</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-geometry#gpurasterspatialsuperresolution">Raster spatial super-resolution</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-dense-features">Dense image features</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/model-tensor">Raster model tensor I/O</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-skyline">Image skyline detection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/sky-segmentation">Sky segmentation and guided filtering</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-haze-fit">Depth-guided image dehazing</a></p>
</li>
</ul>
<h3 id="raster-analysis-analyze-time-and-transport">Raster analysis: Analyze time and transport</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series">Raster time series</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring">Raster change monitoring</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-eof-analysis">Raster EOF analysis and lagged correlation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-diffusion">Raster diffusion</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/acoustic-wave-field">Acoustic wave propagation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/wave-refraction">Wave refraction</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/nearshore-waves">Phase-resolving nearshore waves</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/spectral-poisson">Spectral raster Poisson solve</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/terrain-wind">Terrain wind projection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/view-factor-radiosity">View-factor radiosity</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/physarum-network">Physarum transport network</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/optical-flow">Raster optical flow</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/video-point-tracking">BootsTAPIR video point tracking</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics">Flow-map and particle diagnostics</a></p>
</li>
</ul>
<h2 id="quick-start">Quick start</h2>
<p>Use the <a href="/luma-contributors/docs/api#first-run-exact-distance-field">complete exact-distance-field walkthrough</a>
for allocation, graph imports, submission, typed readback and cleanup. For an exact distance field:</p>
<p>Import <code>Float32Array.of(1.5, 1.5)</code> as a one-row <code>float32x2</code> seed view and allocate
the output views below. This checked function adds an exact distance field for that seed at the
center of a north-up 3 × 3 grid with 1 m cells.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUDistanceField, makeGPURasterMetadata, getGPUDistanceFieldParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_DISTANCE_FIELD_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addDistanceFieldExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">seedPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">allocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  withinDistance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distance-field-example-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_DISTANCE_FIELD_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUDistanceFieldParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDistanceField</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid, seedPositions, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'exact'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {distances, allocation, withinDistance}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameters;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Omitting <code>seedCount</code>, <code>seedIds</code> and <code>seedMask</code> makes the single position active with ID 0.
Keep the returned parameter buffer until the compiled graph has been destroyed.</p>
<table>
<thead>
<tr>
<th>Output port</th>
<th>Format and rows</th>
<th>Expected readback</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>distances</code></td>
<td><code>float32</code>, width × height (9 here)</td>
<td><code>[sqrt(2), 1, sqrt(2), 1, 0, 1, sqrt(2), 1, sqrt(2)]</code> within float32 tolerance</td>
</tr>
<tr>
<td><code>allocation</code></td>
<td><code>uint32</code>, width × height</td>
<td>Nine zero IDs</td>
</tr>
<tr>
<td><code>withinDistance</code></td>
<td><code>uint32</code>, width × height</td>
<td>Nine ones</td>
</tr>
</tbody>
</table>
<p>All output views have separate buffers. Compile, encode, submit and read them with the
walkthrough's sequence, then destroy the compiled graph, parameter buffer and caller-owned buffers.
No-seed or beyond-limit distances are <code>Infinity</code>; <code>withinDistance</code> then becomes 0.
The default exact mode is exact for this isotropic fixture; jump-flood mode is an approximate
preview. See the <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpudistancefield">distance-field reference</a> for limits.</p>
<p>The <a href="/luma-contributors/docs/api/gpu-raster/operations">operations reference</a> indexes the pages.</p>
<h2 id="catalog">Catalog</h2>
<p>The catalog below filters operations by raster input or output data type across families.
Cards provide API details and examples; recorded runs are available where linked by each operation.</p>
<p><a href="/luma-contributors/explore/?data=raster">Browse the raster analysis computation catalog</a>.</p>
<h2 id="limits-and-compatibility">Limits and compatibility</h2>
<ul>
<li>Raster analysis is experimental and WebGPU-only.</li>
<li>Tile sources, decoded arrays, GPU residency and submission remain application-owned.</li>
<li>Capacity-dependent labels, geometry and statistics report overflow or incomplete work.</li>
<li>Same-CRS reprojection composes the destination-to-source sample transform in float64 before
packing and anchors evaluation near source support to preserve scale/translation cancellation.
Manual buffers must use <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterreprojection">reprojection parameter layout version 3</a>.</li>
<li>Tiled reprojection accepts at most 16,382 source tiles under its 32,768-command-node budget;
<a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection#resources-and-reuse">the tile reference</a> explains the construction estimate.</li>
</ul>
<h2 id="wiring-uint32-planes-and-compact-status">Wiring uint32 planes and compact status</h2>
<p>Match codes at each producer and consumer; sharing a uint32 format does not make planes
interchangeable.</p>
<table>
<thead>
<tr>
<th>Plane</th>
<th>Meaning and conversion</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUProfilePeaks.validity</code> and ordinary validity inputs</td>
<td>0 is missing; every nonzero word is usable, subject to finite values. A Boolean bad/outlier producer (<code>0</code> good, nonzero bad) has the opposite polarity: convert <code>flag == 0</code> to validity 1.</td>
</tr>
<tr>
<td><code>GPUProfilePeaks.output.peakMask</code></td>
<td>0 is absent, 1 is kept, 0xffffffff is undecided. Test <code>word == 1</code> for kept membership; a nonzero test incorrectly accepts undecided peaks.</td>
</tr>
<tr>
<td><code>GPUDistanceField.seedMask</code></td>
<td>0 is background; a word <code>v > 0</code> makes a seed with ID <code>v - 1</code>. Plain membership 1 makes ID 0. The word 0xffffffff makes ID 0xfffffffe, so it cannot carry an undecided state.</td>
</tr>
<tr>
<td><code>GPUDistanceField.output.allocation</code></td>
<td>ID of the seed found by the selected algorithm, including valid ID 0; 0xffffffff (<code>GPU_DISTANCE_FIELD_NONE</code>) means it found no seed within the distance limit. Approximate jump flooding can miss a nearer seed. This is not a validity plane.</td>
</tr>
<tr>
<td><code>GPUDistanceField.output.nearestCells</code> / <code>withinDistance</code></td>
<td>Selected seed cell index or 0xffffffff; separately, membership is 1 when that selected seed is within the distance limit and 0 otherwise. In approximate jump-flood mode, 0 does not prove that no seed lies inside the limit.</td>
</tr>
</tbody>
</table>
<p>For example, peak mask <code>[0, 1, 0xffffffff]</code> converts to seed membership <code>[0, 1, 0]</code>, while
<code>candidateOverflow = 1</code> remains attached to the frame. Suppress the distance result until
suppression completes (<code>candidateOverflow == 0</code>, <code>converged == 1</code>, or
<code>iterationLimitReached == 0</code>), then submit the converted mask to <code>GPUDistanceField</code>. Do not
discard the undecided evidence or publish a distance result from the incomplete prefix.
The distance contributor has no candidate-status input, so that submission gate belongs to the
caller. A complete peak mask <code>[0, 1, 0]</code> supplies one seed with ID 0 at the middle cell.</p>
<p>For compact <code>GPUProfilePeaks</code> and <code>GPUStreamlines</code> outputs, <code>overflow</code> reports only capacity
loss; zero does not imply all candidates were decided. Existing overflow readers must request
<code>candidateOverflow</code> or a convergence/iteration-limit status too, including through the GPU and
CPU operation forms. A complete compact frame requires <code>overflow == 0</code> <strong>and</strong> either
<code>candidateOverflow == 0</code> or equivalent candidate convergence evidence (<code>converged == 1</code> or
<code>iterationLimitReached == 0</code>). Convergence does not replace the capacity check:
two separated kept peaks with one output slot can report <code>[count, overflow, candidateOverflow, converged] = [1, 1, 0, 1]</code>. <code>requiredCount == count</code> alone proves only
that the decided results fit. For <code>[0,1,0]</code>, zero peak suppression rounds give
<code>[count, overflow, candidateOverflow] = [0,0,1]</code> even with ample compact capacity.</p>
<p>LIC likewise accumulates noise only at supported RK2 landings. A one-cell eastward field,
two noise pixels <code>[0,1]</code>, centre x=0.5 and step length 0.75 leave the first output at centre
noise 0: the forward landing x=1.25 has no velocity support. With two supported field cells,
the Hann-weighted first output is 1/3. Output and field placements keep their signed cell sizes.</p>
<p>Streamlines retain a terminal RK2 landing with field data even when its speed falls below
<code>minimumSpeed</code> (including zero); no following step starts there. LIC excludes the noise sample
at such a landing. The CPU streamline twin checks field support again at the published float32
seed/landing coordinates, so rounding cannot publish a point on an excluded field edge.</p>
<h2 id="related-modules">Related modules</h2>
<ul>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-core">luma.gl GPU Core</a> provides scheduling and generic aggregation and indexing.</li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-raster">luma.gl GPU Raster</a> owns raster storage, overviews, statistics, filters and contours.</li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-project">luma.gl GPU Project</a> handles coordinate projection.</li>
</ul>
<p>See <a href="/luma-contributors/docs/api/gpu-raster/expansion">Raster, terrain and geometry expansion</a> for fractional zonal statistics,
continuous-surface preparation, reprojection, directed walking cost and bounded topology operations.</p>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses">Raster operation recordings</a> provide executable bounded synthetic
examples for the added contributors, including validity, convergence and capacity evidence.</p>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Four-quadrant nodata filling</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">Explicit tile reprojection</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/raster-patches">Patch metrics and sieving</a></li>
</ul>
<p>Fractional coverage also feeds <a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">weighted distributions</a> and
<a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">categorical composition</a>, keeping observed support and
missing area separate. <a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">Focal band pairs</a> provide paired-valid covariance,
correlation and local regression; <a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">calibrated spectral indices</a> provide
explicit NDWI conventions, NBR, EVI and SAVI.</p>`};export{e as default};