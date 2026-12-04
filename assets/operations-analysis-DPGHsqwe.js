var e={slug:`api/gpu-raster/operations-analysis`,title:`GPURaster analysis contributors`,html:`<h1 id="gpuraster-analysis-contributors">GPURaster analysis contributors</h1>
<h2 id="overview">Overview</h2>
<p>The <code>@luma-contributors/analysis/raster-analysis</code> entry point exports analysis contributors that build on the
operations in the other families: zonal statistics, contrast stretch, isolines, isobands and volume isosurfaces,
Euclidean distance fields, cost distance, polygon rasterization, raster joins, reclassification,
sampling and profiles, change detection, particle advection, streamlines, and line integral
convolution, and exact min/max pyramids. Each is an algorithm or workflow that declares resources and command nodes into a
caller-owned <code>GPUCommandGraph</code> through <code>getCommandNodes(graph)</code> (<code>GPUCommandNodeProducer</code>). It never
compiles, submits, encodes, or reads back.</p>
<p>Optional output views select which results are published. A reclassification can request just
<code>classCounts</code>, just <code>classes</code>, or just <code>reclassified</code>; raster joins can request <code>pointZones</code>
without counts, and cell statistics can request minimum without mean. These independent routes
use the same classification, join and statistics definitions as requests containing every output.</p>
<h2 id="when-to-use-it">When to use it</h2>
<p>Use these contributors when a map analysis needs a finished, bounded result rather than a
building block, and when its per-frame inputs (levels, seeds, windows, thresholds) change without
recompiling.</p>
<ul>
<li><code>GPUIsolines</code> and <code>GPUIsobands</code> extract several levels at once, order segments
deterministically, and can stitch polylines or filled bands. Use <code>GPURasterContours</code> for a single
level of raw marching-squares segments, and <code>GPUTerrainContours</code> (see
<a href="/luma-contributors/docs/api/gpu-terrain">GPU Terrain</a>) for elevation levels with one overflow flag.</li>
<li><code>GPUVolumeIsosurface</code> extracts an indexed triangle mesh at one level of a regular 3D scalar grid.</li>
<li><code>GPUVolumeGradient</code> computes signed metric derivatives and validity on a regular 3D scalar grid.</li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsigneddistancefield"><code>GPUMeshSignedDistanceField</code></a>
samples distance and winding from an indexed triangle mesh on a regular 3D grid.</li>
<li><code>GPUVolumeVoxelization</code> builds packed occupancy and density volumes from extruded polygons,
triangle meshes or points.</li>
<li><a href="#gpuvolumeoccupancyfusion"><code>GPUVolumeOccupancyFusion</code></a> integrates depth or range rays into
a persistent grid of free, occupied, and unobserved cells.</li>
<li><a href="#gpusemanticvoxelfusion"><code>GPUSemanticVoxelFusion</code></a> integrates features from calibrated depth
frames into a persistent dense semantic volume.</li>
<li><code>GPUTensorFieldStreetTracing</code> turns a designed tensor field into separated street centerlines and a
routable street network, with optional slope and water constraints.</li>
<li><a href="#gpurastermaskpolygons"><code>GPURasterMaskPolygons</code></a> traces cell-edge polygons from a categorical mask.</li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpurastermaskpolygonsimplification"><code>GPURasterMaskPolygonSimplification</code></a>
simplifies shared boundaries in the polygonizer's live output.</li>
<li><code>GPURasterPredictionConfidence</code> maps classification confidence and ensemble disagreement and measures
calibration against reference labels.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets"><code>GPULabelSurfaceNets</code></a> extracts shared triangle interfaces between labels in a 3D categorical grid.</li>
<li><code>GPURasterStretch</code> computes linear, percentile, and equalization stretches together with a colormap
lookup and statistics row, using integer atomics only. Use <code>GPURasterContrast</code> for a
calibrated, nodata-aware contrast or gamma that keeps the scalar domain, and <code>GPURasterHistogram</code>
when you only need the histogram.</li>
<li><code>GPURasterWaveletTransform</code> separates approximation and detail bands and reconstructs a selected
resolution of a dense integer raster.</li>
<li><a href="#gpurastertemporalwavelettransform"><code>GPURasterTemporalWaveletTransform</code></a> separates temporal
approximation and detail frames and reconstructs a dense integer raster sequence.</li>
<li><code>GPURasterZonalStatistics</code> reduces a raster band over a pre-rasterized grid of zone IDs. Use
<code>GPUZonalStatistics</code> from <a href="/luma-contributors/docs/api/gpu-spatial-analysis">GPU Spatial Analysis</a> when the input
is points and polygon features instead of a raster.</li>
<li><a href="#gpurasterzonaldistribution"><code>GPURasterZonalDistribution</code></a> counts whole cells in per-zone
histograms and computes the median and most frequent value for each dense zone ID.</li>
<li><code>GPUDistanceField</code> and <code>GPUCostDistance</code> are the Euclidean and friction-weighted surfaces. Use
<a href="/luma-contributors/docs/api/gpu-network">GPU Network</a> reachability when travel follows a
road network rather than a grid.</li>
</ul>
<h2 id="keep-the-georeference-through-composition">Keep the georeference through composition</h2>
<p>Keep the upstream raster container until alignment and units have been checked. A band wrapper
bounds storage but does not carry the entire grid into a bare-view consumer.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURaster} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterBand, makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> allocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> second</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURaster</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">200</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> first</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURaster</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({metadata: grid, bands: [</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(allocation, grid, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'red'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})]});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">assertCompatibleWith</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(second); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Reject shifted or reversed grids before extracting bands.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> red</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'red'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstCenter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> first.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getPixelWorldPosition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [115, 185]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> logicalValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(allocation, grid).storage.values;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Nonzero-offset example: allocation must cover at least eight float32 rows.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsetAllocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(allocation.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteOffset: allocation.byteOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsetValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(offsetAllocation, grid).storage.values;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both logical views have four rows; offsetValues retains the nonzero byteOffset, without copying.</span></span></code></pre>
<p>Feed <code>logicalValues</code>, rather than spare allocation rows, to class breaks or other bare-view
consumers. With GDAL coefficients, the affine mapping is <code>[GT1, GT2, GT0, GT4, GT5, GT3]</code>.
With <code>makeGPURasterMetadata</code>, pass positive cell-size magnitudes and use <code>rowDirection</code> for Y.
Two 30 m grids shifted by one column have first centers <code>[115,185]</code> and <code>[145,185]</code>;
matching width and height alone does not establish alignment.</p>
<h2 id="quick-start">Quick start</h2>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUDistanceField,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUDistanceFieldParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedPositions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedMask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> allocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'allocation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> withinDistance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'withinDistance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Use the graph that already owns every supplied input and output view.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'df-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// \`grid\` is a \`GPURasterMetadata\` (see \`makeGPURasterMetadata\`). \`seedPositions\`, \`seedCount\`,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// \`seedMask\`, and the output views are graph views created on \`graph\`.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDistanceField</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  seedPositions, seedCount, seedMask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {distances, allocation, withinDistance}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// once</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUDistanceFieldParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device.commandEncoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p><code>encode()</code> only records; submit with <code>device.submit()</code>. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Running contributors</a>
covers <code>compileAsync()</code>, rebuilding without a stall, submission and why <code>parameters</code> is <code>undefined</code>.</p>
<h2 id="conventions">Conventions</h2>
<ul>
<li><strong>One grid.</strong> Grid contributors take <code>grid: GPURasterMetadata</code>; <code>makeGPURasterMetadata({width, height, cellSize, origin, rowDirection})</code> builds an axis-aligned area grid. Packers whose layout
holds a cell size, extent or latitude band take the frame's grid as their second argument and
read it from <code>grid.affine</code>, so it is never typed twice. <code>makeGPURasterBand(view, grid)</code> wraps an
output view as the input band of the next contributor. Values and optional <code>validity</code> may have
spare capacity: the helper borrows exactly <code>grid.width * grid.height</code> entries at each view's
existing byte offset, without copying. Both views must be packed, cover the grid and belong to
the same graph.</li>
<li><strong><code>parameters</code> in, <code>output</code> out.</strong> The packed per-frame view is <code>parameters</code> (a second view of
another format is <code>uint32Parameters</code>); outputs live in one <code>output</code> bag, the validity output is
<code>validity</code> (an input row filter is <code>mask</code>), and one-row status words are in <code>output.status</code>.</li>
<li><strong>Graph views in, graph views out.</strong> Inputs and outputs are <code>GraphDataView</code>, <code>GraphVectorView</code>, or
<code>GraphTextureView</code> objects created on the target graph. Outputs are always caller-owned; scratch
storage is graph transients that die with <code>compiled.destroy()</code>. Contributors never compile, encode,
submit, or read back.</li>
<li><strong>Per-frame values never recompile.</strong> Viewports, thresholds, radii, observer positions, budgets,
and region shapes are read from storage views, usually a <code>GPUParameterBuffer</code> that the
application rewrites with <code>write()</code>. Lengths, capacities, grid sizes, and which optional views
exist are compile-time topology; each prop's TSDoc says which category it belongs to.</li>
<li><strong>Bounded results report overflow on the GPU.</strong> Compact ID lists use <code>GPUCompactOutput</code>
(<code>ids</code> and a <code>status</code> with <code>count</code>, <code>overflow</code> and optional <code>requiredCount</code>). <code>status.count</code> is clamped
to <code>ids.length</code> and can be an indirect draw instance count; <code>status.overflow</code> is rewritten every
encoding.</li>
<li><strong>Stable IDs.</strong> Result IDs are the caller's <code>sourceIds[row]</code> (or tile IDs) when given and zero-based
rows otherwise. Node and transient IDs are <code>\${id}-&#x3C;step></code>, so two instances in one graph need
different <code>id</code> props.</li>
<li><strong>Shared contracts.</strong> Four shapes mean the same on every analysis page:
<ul>
<li><strong>Status.</strong> Every GPU-written status word sits in the <code>status</code> member of the bag that owns it:
<code>output.status.overflow</code>, <code>output.status.converged</code>, and <code>output.status.code</code> for model fits.</li>
<li><strong>Grid.</strong> Raster and terrain contributors take <code>grid: GPURasterMetadata</code>, and their packers read
the cell size from it (see <a href="/luma-contributors/docs/api/gpu-terrain/concepts#conventions">GPU Terrain conventions</a>).</li>
<li><strong>Network.</strong> Network contributors take <code>topology: GPUNetworkTopology</code> (<code>offsets</code>, <code>neighbors</code>,
<code>weights</code>, optional <code>nodePositions</code>). Its CSR part can be passed as <code>GPUSpatialWeights</code> (see
<a href="/luma-contributors/docs/api/gpu-network/concepts#conventions">GPU Network conventions</a>).</li>
<li><strong>Polygons.</strong> Polygons use the four-level <code>GPUPolygonGeometryPort</code>: <code>kind: 'polygons'</code>,
<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code> and <code>ringOffsets</code>. Contributors with a single
geometry take the same fields flat, without <code>kind</code> (<code>GPUPolygonGeometryFields</code>). See
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Shared ports</a>.</li>
</ul>
</li>
<li><strong>Extent-local coordinates.</strong> Positions, extents, seeds, sample points, and output vertices are
float32, whose ulp is 0.5 m at a UTM northing of 4.6e6 m and 2 m at 2e7 m in EPSG:3857. The
parameter packers of <code>GPUDistanceField</code>, <code>GPUIsolines</code>, <code>GPUIsobands</code> (and <code>GPUIsobandRings</code>),
<code>GPURasterSampling</code>, and <code>GPURasterProfile</code> take an optional float64 <code>localOrigin</code>: they subtract
it from the extent or grid origin in float64, seeds, points, and line vertices are uploaded
relative to it, and contour, band, and sample-position outputs come back relative to it. Add it
back on the CPU or as the layer's coordinate origin. With the raster or tile corner as origin,
positions keep about <code>1.2e-7</code> of their distance from it (a 2.5 m UTM raster places contour
vertices within 0.02 mm of a float64 reference, against 0.34 m with absolute coordinates). The
default <code>[0, 0]</code> keeps absolute coordinates. <code>GPUPolygonRasterization</code> follows the same rule
with caller-subtracted coordinates.</li>
<li><strong>Row direction.</strong> Grid-based sampling, profiles, distance, cost, rasterization,
reprojection, contours and fractional coverage follow <code>grid.affine</code>. Flow placements are outer-corner
origins plus signed cell steps, not bounds. A north-up FlowMap preserves row order with
a top-edge origin, passed as <code>fieldPlacement: {origin: [100, 220], cellSize: [10, -10]}</code>. A positive Y step instead needs
reversed rows and the bottom-edge origin <code>[100, 200]</code> for this two-row grid. In both cases <code>v</code>
means velocity toward larger world y.</li>
<li><strong>Missing samples.</strong> Calibrated <code>GPURasterBand</code> inputs compare raw nodata and the raw validity
mask before scale/offset, then reject nonfinite calibrated values. Legacy bare-view contracts
must be checked separately: sampling and profiles reject both infinities and NaN; stretch's
bare-view path excludes NaN and its sentinel but can retain infinities under an explicit
finite domain in application (statistics still exclude them). Isolines/isobands reject
infinities; legacy map-algebra views use NaN/sentinel rules and can retain infinities.
Do not infer that every legacy view has the calibrated band's missingness rule.</li>
<li><strong>One import per buffer.</strong> Import a buffer once (for example with <code>graph.importGPUData()</code> or
<code>GPUParameterBuffer.importToGraph()</code>) and pass the returned view to every contributor that reads
it, so the graph tracks hazards on one logical handle.</li>
</ul>
<h2 id="gpucostdistance-and-gpucostdistancepath"><code>GPUCostDistance</code> and <code>GPUCostDistancePath</code></h2>
<p><code>GPUCostDistance</code>: With continuation, settledAt stores cumulative last-decrease rounds across
resumed submissions. Explicit or automatic restart clears it together with costs/state; removing all
sources restarts the result.</p>
<p>Completed cost surfaces are deterministic. <code>iterationCount</code> and <code>settledAt</code> are scheduling
diagnostics: a workgroup can read a neighboring tile's writes during the same round. Equal inputs
can therefore take different numbers of rounds, and a fixed budget can converge on one execution
but truncate another. <code>iterationCount</code> includes the first unchanged round and is bounded by
<code>maximumIterations</code> per submission (cumulatively by submissions × <code>maximumIterations</code> with
continuation). Poll <code>converged</code>; do not use count equality or a recorded settling stamp to certify
completion. Directional sweeps accelerate many corridors but do not guarantee fewer rounds than
every possible plain-pass schedule.</p>
<p><code>CPUCostDistanceOperation</code> and <code>computeCostDistanceOnCPU</code> honor explicit cost and tie budgets using
16×16 tiled rounds, 32 synchronous inner updates per tile, round-start snapshots across tiles,
and ordered writes within each directional sweep line. The unchanged certification round consumes
budget. Cost exhaustion publishes NaN on every passable cell and unresolved links/bands/counts;
tie exhaustion leaves certified costs intact and reports convergence 0, with unresolved links where
tie levels were not reached. The operation runs the tie phase only when back-links are requested.
Without an explicit cost budget, CPU costs still use float64 Dijkstra and its diagnostics remain
minimum path hops; with an explicit cost budget, count/stamps describe its tiled rounds. CPU and GPU
round counts need not match, since their visibility choices differ. Float64 CPU costs are rounded
once at output; the existing relative cost tolerance remains 3e-5.</p>
<p>Cost units are distance units times friction units. CRS metadata alone does not select ground
conversion: for an EPSG:4326 grid, explicitly select <code>cellSizeMode: 'geographic'</code> on the
contributor, and pass the same geographic grid to its packer. Two adjacent one-degree equatorial cells with unit friction and
source cell 0 give <code>[0,1]</code> in default uniform mode versus <code>[0,111319.4921875]</code> in geographic
mode (float32 meters). A projected 10 m row with friction <code>[1,3,1]</code> gives <code>[0,20,40]</code>, since
each step costs 10 times the mean endpoint friction. Metres times seconds/metre yields seconds.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCostDistance, getGPUCostDistanceParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> friction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'friction'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sources</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sources'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> geographicGrid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, affine: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pixelInterpretation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, coordinateReferenceSystem: {authority: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'EPSG:4326'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geographic-cost-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUCostDistanceParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({}, geographicGrid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCostDistance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: geographicGrid, cellSizeMode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geographic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  friction, sources, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output: {costs}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Unit friction [1,1], source row [0] gives float32 costs [0,111319.4921875].</span></span></code></pre>
<p><code>cellSizeMode</code> selects the contributor's kernel; it is not a setting accepted by
<code>getGPUCostDistanceParameterValues</code>. The grid argument supplies its cell sizes and latitude band.</p>
<p>Accumulated cost surface over a friction raster from per-frame source cells, a source mask, or
both: 8-connected moves cost ground distance times mean friction, invalid or negative friction is
a barrier, and a per-frame cost limit, isoline-ready bands with counts, and D8 back-links are
optional. Relaxation runs in 16x16 workgroup tiles with workgroup-memory repeats and per-tile
activity, gated on the GPU like <code>GPUNetworkReachability</code>. <code>GPUCostDistancePath</code> walks the
back-links from a per-frame target into a compact cell list. The cost surface feeds
<code>GPUTerrainContours</code> directly for isolines. Both take a <code>grid</code> and write into an <code>output</code> bag
(<code>costs</code>, <code>backLinks</code>, <code>bands</code>, <code>bandCounts</code> and <code>status</code> for <code>GPUCostDistance</code>; <code>path</code> and
<code>status</code> for <code>GPUCostDistancePath</code>). The grid supplies the width, height, cell size and latitude
band, and the packer takes it as its second argument. The move lengths are <code>hypot(a, d)</code> along a
row, <code>hypot(b, e)</code> along a column and the root of the sum of their squares on a diagonal, which
needs perpendicular pixel axes: axis-aligned and rotated grids are accepted, and a sheared affine
(<code>a * b + d * e</code> not zero) throws at construction and in the packer, because its two diagonals
have different lengths.</p>
<p>When <code>maximumIterations</code> stops the relaxation before a fixpoint, passable costs are NaN and bands
and band counts are <code>GPU_COST_DISTANCE_UNRESOLVED</code>, so a truncated surface never reads as a
converged one. Every relaxation round shares one pipeline per pass variant: its gate-group position is a GPU
word, not WGSL text.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPURasterMetadata, GPUCostDistance, GPUCostDistancePath, getGPUCostDistanceParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> friction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'friction'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sources</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'costs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> backLinks</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'backLinks'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistance>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'converged'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCostDistancePath>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'path'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({width, height, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCostDistance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, friction, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sources: sources.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {costs, backLinks, status: {converged}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCostDistancePath</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, backLinks, target: target.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output: {path: output}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUCostDistanceParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({costLimit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p><code>frictionParameters</code> (a <code>GraphDataView</code> of <code>[scale, offset]</code>, per frame; its presence is compile-time)
applies <code>friction = value * scale + offset</code> on top of the band's own calibration, so a friction slider is a
buffer write. Results that are negative or non-finite are impassable. Relaxation uses one gate node per four
rounds, so the unrolled loop has about a third fewer nodes (271 to 189 in the explorer, converging after 43
of 128 iterations).</p>
<p>Back-links across zero-friction plateaus come from a second, tie-level relaxation. It now defaults to
<code>maximumTieIterations = maximumIterations</code> (it was 8) and uses the cost phase's schedule, with directional tile
sweeps after <code>sweepAfterIteration</code>, so long or winding plateaus resolve. A link that a budget cut short
is <code>GPU_COST_DISTANCE_UNRESOLVED</code> (<code>0xfffffffe</code>), never 0, because 0 would claim a source. That covers
every passable cell when the cost relaxation stops at <code>maximumIterations</code>, and plateau cells whose tie
level did not converge. <code>GPUCostDistancePath</code> returns an empty path when the walk meets an unresolved
link, and sets its optional one-row <code>output.status.iterationLimitReached</code>. It also returns an empty path for
links that do not form a valid forest (an invalid code, a link off the grid or into an unreached
cell, a cycle), so every nonempty result follows a validated target-to-source walk. When path
capacity is short, it publishes the prefix that fits and sets <code>output.path.status.overflow</code>.
The inherited optional compact <code>output.path.status.candidateOverflow</code> is always zero: path
extraction has no bounded candidate search. It is independent of final path-capacity overflow
and of <code>output.status.iterationLimitReached</code>, and is rewritten when supplied, including when
<code>requiredCount</code> is omitted. It must be a packed one-row <code>uint32</code> view belonging to the target
graph, with no writable overlap with the path IDs, other outputs or inputs.
Disjoint ranges may share a buffer across separate nodes: for example, back-links at bytes
<code>[0,12)</code> and candidate overflow at <code>[256,260)</code> are legal because the walk reads the former and
the publisher writes the latter. Read-only and writable views sharing a physical buffer in the
same dispatch remain invalid.
The contributor captures its view bindings and grid metadata at construction. Replacing a nested
path/status property afterward does not redirect the walk or publisher; buffer contents remain
the per-frame inputs.
<code>GPUCostDistancePathOperation</code> and <code>CPUCostDistancePathOperation</code> accept independent optional
<code>output.path.status.requiredCount</code> and <code>candidateOverflow</code> graph value names. The first reports
the full validated walk length, even when capacity truncates its prefix; the second reports zero
because path extraction does not search candidates. Omitting either name omits that output from
the operation contract. <code>computeCostDistancePathOnCPU</code> also returns <code>candidateOverflow: [0]</code>.</p>
<p><code>maximumIterations</code> defaults to 512. After <code>sweepAfterIteration</code> iterations (default 96) relaxation adds
directional tile sweeps that carry a front along a whole row or column of tiles, so long corridors and
spirals converge in far fewer iterations; open terrain converges before the switch. Pass
<code>sweepAfterIteration >= maximumIterations</code> for plain tiled passes only.</p>
<p><code>continuation: {state, values}</code> (opt-in) spreads one relaxation over several submissions instead of
unrolling every round: <code>maximumIterations</code> then defaults to 64 and is the budget of one execution.
<code>state</code> is a zero-filled imported <code>uint32</code> buffer of <code>getGPURasterRelaxationContinuationStateLength(grid)</code>
words and <code>values</code> an imported <code>float32</code> per-cell buffer (neither can be a graph transient, which the
planner may alias). An execution resumes the previous one when that stopped unconverged, skipping
initialization and seeding; after a converged run, or after the caller writes a nonzero value at
element <code>GPU_RASTER_RELAXATION_RESTART_WORD</code> of <code>state</code> (the GPU clears it), it starts from scratch.
Set the restart word whenever an input changes. <code>output.status</code> is cumulative, the sweep schedule
follows the cumulative count, and <code>output.costs</code> stays NaN for passable cells until the converging
execution. Poll <code>converged</code> and submit again until it is 1. Not supported with <code>output.backLinks</code>.</p>
<p><code>maximumIterations</code> accepts 1 to 1,024 rounds per execution. Cost relaxation uses
256-invocation workgroups and checks the shared gate after groups of up to four rounds. Rounds
remaining in the group can still dispatch after the first unchanged round. Closing the gate
suppresses all later relaxation groups in that execution.</p>
<p>With continuation, the gate compares the cumulative count against the absolute limit for the
current submission, computed by adding <code>maximumIterations</code> to the starting count. Construction
rejects graph transients for <code>continuation.state</code>, <code>continuation.values</code> and <code>output.settledAt</code>
when supplied.</p>
<p>Back-links are cycle-safe across zero-cost plateaus: a cell links to its strictly cheaper tight
neighbor or, when it was reached only across zero-cost moves, to the equal-cost neighbor one tie
level closer to a strict entry or a source. The tie phase runs only when <code>output.backLinks</code> is
requested and takes up to <code>maximumTieIterations</code> (default <code>maximumIterations</code>) extra gated
iterations; <code>output.status.converged</code> is 0 if either phase was truncated. The isochrone breaks are
the per-frame <code>costBreaks</code> input, required exactly when <code>output.bands</code> or <code>output.bandCounts</code> is given.</p>
<p>Generated transient IDs are prefixed with the contributor <code>id</code>, for example <code>&#x3C;id>-total</code>. If one
collides with a caller resource, the error names the contributor and the generated ID.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.settledAt</code> (optional)</td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Packed, one value per cell: the 1-based gated relaxation round in which its cost last decreased; 0 for sources and cells whose cost never decreased. Visualizes a run's propagation wavefront; stamps depend on scheduling. Adds one store per improved cell; omit in production. Must be distinct from inputs and other outputs. With <code>continuation</code>, import it from a caller-owned buffer; stamps are cumulative and clear on restart.</td>
</tr>
</tbody>
</table>
<h4 id="gpucostdistance"><code>GPUCostDistance</code></h4>
<p>With continuation, settledAt stores cumulative last-decrease rounds across resumed submissions.
Explicit or automatic restart clears it together with costs/state; removing all sources restarts the
result.</p>
<p>Relaxes accumulated travel cost outward from a source cell over a friction raster until no cell improves.</p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (result)</a></p>
<h5 id="incremental-repair">Incremental repair</h5>
<p>Pass <code>repair</code> to <code>GPUCostDistance</code> to reuse a converged D8 cost field after a bounded edit to
friction or validity. The optional input takes three packed graph views.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>previousCosts</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>One previously published cost per cell.</td>
</tr>
<tr>
<td><code>previousConverged</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>The preceding solve's one-word <code>output.status.converged</code> certificate. Reuse requires <code>1</code>.</td>
</tr>
<tr>
<td><code>editBounds</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Four words <code>[column, row, width, height]</code> describing a half-open rectangle in native raster order. An in-bounds rectangle with either extent zero represents an unchanged field.</td>
</tr>
</tbody>
</table>
<p>Keep the device, grid, <code>cellSizeMode</code>, source inputs and cost settings the same. Enclose every
change to effective friction or validity in <code>editBounds</code>, including changes from calibration.
Use separate buffers for the repair inputs and <code>output.costs</code>, and keep the repair views disjoint
from writable outputs. To chain submissions, publish <code>output.costs</code> and <code>output.status.converged</code>
to persistent caller-owned buffers and import them as the next repair's prior inputs. To replay a
compiled graph, update the contents of its bound input buffers between submissions. Supply at most
one of <code>repair</code> and <code>continuation</code>.</p>
<p>Repair conservatively clears potential dependents by propagating from edited cells across finite,
nondecreasing previous cost labels. This includes equal labels when positive moves round back to
the previous float32 cost. The regular cost relaxation starts at edited and cleared tiles and
seeds sources that the edit made passable. Unchanged, reused labels have <code>settledAt = 0</code>.
<code>iterationCount</code> counts the new cost relaxation rounds. The regular back-link and band stages
consume the new field. Full and repaired GPU solves use the same legacy four-ULP relative
tightness tolerance for back-links. A tight move from a lower-cost neighbor takes precedence
over a source root, even if the recomputed move exceeds the surviving seed by one float32 word.</p>
<p>Invalidation and the new cost relaxation each have their own <code>maximumIterations</code> budget
(1–1024, default 512). When back-links are requested, tie relaxation has a separate
<code>maximumTieIterations</code> budget (1–1024, defaulting to <code>maximumIterations</code>). An uncertified prior
field, out-of-grid bounds, nonpositive or nonfinite cell sizes, or an exhausted invalidation
budget triggers a full solve within the cost budget. In <code>geographic</code> mode, reuse also requires
both packed latitude edges to be finite and within ±89.95°. This leaves a margin for float32
interpolation and cosine error. If the new cost solve exhausts its budget, passable cells publish
NaN costs and requested back-links publish <code>GPU_COST_DISTANCE_UNRESOLVED</code> for those cells.
Check <code>output.status.converged</code> before consuming the result as a completed field.</p>
<p>The repair graph adds one float32 scratch word per cell and tile activity and gate state.
Device binding limits and the shared per-contributor budget of 32,768 command nodes still apply.</p>
<p>{/* parameters: GPUCostDistance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpucostdistance-parameters"><code>GPUCostDistance</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUCostDistance</code>.</p>
<ul>
<li>Packer: <code>getGPUCostDistanceParameterValues(settings, grid)</code>, writes <code>GPU_COST_DISTANCE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUCostDistanceParameterValues</code>:</p>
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
<td><code>costLimit</code> (optional)</td>
<td><code>number</code></td>
<td>Candidate costs above this value stay unreached. Defaults to <code>Infinity</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUCostDistance */}</p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (datum)</a></p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (formula)</a></p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (iterations)</a></p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (kernel)</a></p>
<p><a href="/luma-contributors/fn/cost-distance">View Cost distance (graph)</a></p>
<h4 id="gpucostdistancepath"><code>GPUCostDistancePath</code></h4>
<p>Walks D8 back-links from each target cell to the source and lists the least-cost route cell by cell.
Only grids with at most 256 total grid cells use the reference walk
(<code>MAXIMUM_COST_DISTANCE_PATH_REFERENCE_CELLS = 256</code>). Larger grids use parallel pointer doubling
and prefix expansion, with six uint32 scratch planes: 24 bytes per cell total (4 bytes per cell
in each plane).
On either route, read only <code>output.path.ids[0..count)</code>, where <code>count</code> is the word in
<code>output.path.status.count</code> and is the exclusive upper bound. Allocation tails are unspecified.
Both cost-path operation forms capture inherited declared path/status names at construction and
reject colliding destinations. With capacity 2 and a full path <code>2 → 1 → 0</code>, named outputs receive
IDs <code>[2, 1]</code>, count 2, overflow 1, optional requiredCount 3 and optional candidateOverflow 0.
The separate <code>output.status</code> carries optional <code>iterationLimitReached</code>.</p>
<p><a href="/luma-contributors/fn/cost-distance-path">View Least-cost path (result)</a></p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUCostDistancePath */}</p>
<p>The linked recording archive records an earlier implementation with serial <code>walk-0-walk</code>,
<code>walk-1-walk</code> and <code>walk-2-walk</code> nodes. Its kernel capture predates the parallel route described
above; the scenario needs recapture to show the current larger-grid extraction.</p>
<p><a href="/luma-contributors/fn/cost-distance-path">View Least-cost path (datum)</a></p>
<p><a href="/luma-contributors/fn/cost-distance-path">View Least-cost path (iterations)</a></p>
<p><a href="/luma-contributors/fn/cost-distance-path">View Least-cost path (kernel)</a></p>
<p><a href="/luma-contributors/fn/cost-distance-path">View Least-cost path (graph)</a></p>
<h2 id="gpusplinetrajectoryfit"><code>GPUSplineTrajectoryFit</code></h2>
<p>Import <code>GPUSplineTrajectoryFit</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it with
<code>graph.add(new GPUSplineTrajectoryFit(props))</code>. It refines the interior controls of one clamped,
open-uniform cubic B-spline. The first and last caller-supplied controls give the fixed endpoints
and must lie inside the cell-center rectangle. Interior controls are projected into that rectangle
at initialization and after each update.</p>
<p>Supply a planar, axis-aligned affine grid with uniform cell size mode and at least two cells per
axis. The raster can contain at most 4,194,304 cells. Grid placement, controls, clearance and
tolerance use the same native linear units. If you supply <code>localOrigin</code>, express the controls in
that local frame. The packed cell-center coordinates must have magnitude at most 65,536. On each
axis the absolute derived cell step must be between <code>max(2^-8, maxAbsCenter * 2^-20)</code> and 65,536,
where <code>maxAbsCenter</code> is the larger magnitude of that axis's two packed cell-center bounds.</p>
<p>Wrap the row-major clearance values as an identity-calibrated packed <code>float32</code> buffer band. A
<code>GPUDistanceField</code> distances output can be borrowed directly. For <code>GPUSignedDistanceField</code>, carry
through <code>output.validity</code> as band validity and <code>output.status.complete</code> as
<code>clearanceStatus.complete</code>. A cell lookup requires four valid, finite corners with magnitudes at
most 65,536. Use the validity mask or nonfinite values for no-data and omit the band's
<code>noDataValue</code>. The fitter reads its input views and writes disjoint, caller-owned outputs.</p>
<p>Use <code>getGPUSplineTrajectoryFitParameterValues(settings, grid)</code> to fill the eight-word
<code>GPUParameterBuffer&#x3C;'float32'></code>. The first four words are the first and last cell centers,
each calculated independently in float64 before rounding to float32. The shader derives signed
steps from these bounds and the declared dimensions. The last four words are <code>minimumClearance</code>
(<code>2^-20</code> through 65,536), <code>smoothnessWeight</code> (0 through 4096), <code>stepSize</code> (<code>2^-20</code> through 16)
and <code>tolerance</code> (0 through 65,536). Use the packer on replay to change affine placement or
objective settings while keeping dimensions, pixel interpretation, control count, view layouts,
sampling budget and iteration budget fixed. Repack buffers created with the earlier layout.</p>
<p>Use 4–32 packed <code>float32x2</code> controls, 1–16 equal sample intervals per knot span and 0–128
projected-gradient updates. The defaults are 8 intervals and 64 updates. A four-control fit
with a positive update budget requires at least two intervals to observe an interior point.
For <code>N</code> controls, the fit writes <code>(N - 3) * samplesPerSpan + 1</code> sample rows, including both
endpoints, at equal steps in normalized <code>t</code> from 0 to 1. Outputs are the fitted controls,
sampled positions, first and second derivatives with respect to <code>t</code>, nonnegative clearance
deficits and per-sample validity. A sample without clearance has validity 0 and a NaN deficit.</p>
<p>The solver minimizes the sampled mean of
<code>(max(0, minimumClearance - clearance(P))² + smoothnessWeight * |d²P/ds²|²) / 2</code>,
where <code>s = (N - 3) * t</code>. No-data samples contribute only the smoothness term. The step is fixed
and the local result depends on the starting curve and settings. A zero update budget publishes
the projected seed. Malformed parameter words, unusable controls or endpoints, and an incomplete
supplied clearance field make the fit unusable, clear sample validity and write NaN curve outputs.</p>
<p>Allocate six one-row <code>uint32</code> status views. <code>iterationCount</code> counts updates. <code>converged</code> reports
projected movement within tolerance, and <code>iterationLimitReached</code> reports a usable fit that spent
its budget without meeting that test. For each sample interval, a cubic Bézier control hull
bounds a raster rectangle. The interval is unresolved if its rectangle spans more than 4 by 4
bilinear cells, if support is missing or if a clearance lower bound fails. A tile whose four
valid stored corners meet the threshold passes directly. Other tiles require the minimum of
the bilinear interpolant over the intersected rectangle to pass after subtracting a float32
arithmetic allowance. An interval can therefore count toward <code>unresolvedCount</code> even when
all its sampled deficits round to zero.</p>
<p><code>complete = 1</code> means every interval passed the raster check, independently of optimizer
convergence. <code>approximation = 1</code> describes the float32 and raster-model limits. Physical
clearance depends on the supplied raster, its construction and its resolution.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUSplineTrajectoryFit */}</p>
<p>Computation lens coverage is pending (PP-MP-02).</p>
<p>{/* parameters: GPUSplineTrajectoryFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusplinetrajectoryfit-parameters"><code>GPUSplineTrajectoryFit</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUSplineTrajectoryFit</code>.</p>
<ul>
<li>Packer: <code>getGPUSplineTrajectoryFitParameterValues(settings, grid)</code>, writes <code>GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterContextOptions['grid']</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSplineTrajectoryFitParameterValues</code>:</p>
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
<td>-</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 world origin subtracted before georeference words are rounded to float32.</td>
</tr>
<tr>
<td><code>minimumClearance</code></td>
<td><code>number</code></td>
<td>Positive required clearance, in the grid's native linear units.</td>
</tr>
<tr>
<td><code>smoothnessWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Weight on squared acceleration in knot-span parameter units. Defaults to 0.1.</td>
</tr>
<tr>
<td><code>stepSize</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed projected-gradient step size. Defaults to 0.125.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum movement of any control for convergence, in native units. Defaults to 1e-4.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastertraveltime"><code>GPURasterTravelTime</code></h2>
<p>Use <code>GPURasterTravelTime</code> from <code>@luma-contributors/analysis/raster-analysis</code> to estimate arrival
times from one or more seed cell centers.
Set <code>mediumKind: 'speed'</code> (default) for distance per time, or <code>'slowness'</code> for time per
distance. In <code>geographic</code> and <code>web-mercator</code> modes the ground distance unit is meters.
In <code>uniform</code> mode use the distance unit of the grid. The raster medium honors band validity,
raw no-data, scale and offset. A nonzero seed mask is used where the calibrated medium and the
cell's axial time steps are positive and finite.</p>
<p>Pack the parameters with <code>getGPURasterTravelTimeParameterValues({cellSizeMode, convergenceTolerance}, grid)</code>
and upload them through a <code>GPUParameterBuffer&#x3C;'float32'></code> of length
<code>GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH</code>. The layout is
<code>[cellSizeX, cellSizeY, northEdge, southEdge, convergenceTolerance, cellSizeModeCode]</code>.
Use the graph's mode on every repack. The packer checks each replacement affine for
orthogonal axes and requires axis alignment in <code>geographic</code> and <code>web-mercator</code> modes.
The encoded code is 0 for uniform, 1 for geographic, and 2 for Web Mercator. A code mismatch
leaves all cells invalid. Update the same buffer to change spacing or tolerance. Changing
the grid shape, band metadata, mode, or iteration budget requires a new graph.</p>
<p>Pass the contributor to <code>graph.add</code> with the packed <code>seedMask</code>, parameter view and output
views. Each submission starts from the current seed mask and medium. With a nonzero sweep
budget on a uniform grid, initialization gives a seed's first diagonal neighbor its straight-line
travel time when the four cells in that 2 × 2 block share the same valid, passable medium.
Sweeps use four axial neighbors. If both axis minima are causally usable, their upwind gradients
enter a quadratic update. This gives a grid approximation of the isotropic Eikonal equation without D8 diagonal
edge costs. <code>GPUCostDistance</code> instead accumulates edge costs on an eight-neighbor graph. The
Eikonal solver can better approximate oblique straight-line arrivals at constant speed, with
first-order grid error near a point seed and at medium discontinuities.</p>
<p>A sweep updates both checkerboard colors. <code>converged</code> is 1 after a sweep discovers no cells
and no time decreases by more than the absolute tolerance. Zero tolerance (the default) targets
a float32 fixed point. A positive tolerance bounds the observed decrease per update, with no
guarantee on global error. Use a finite, nonnegative tolerance. Invalid values written directly
to the parameter buffer are treated as zero. Later sweeps are suppressed by indirect dispatch
on the GPU. Use <code>iterationLimitReached</code> to distinguish a tentative budget exit. A zero budget
publishes only seeds and sets the limit flag. <code>iterationCount</code> includes the convergence-checking
sweep when supplied.</p>
<p>The sweep budget defaults to 128 and accepts 0 through
<code>GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS</code> (1024). Each scratch view uses four bytes per cell
and must fit in one storage binding and backing buffer. A medium that needs conversion also
requires 8 × 8 workgroups. Each grid dimension must be at most eight times the device's
maximum number of compute workgroups per dimension. A packed float32 medium with validity
and no calibration or no-data value can be used directly. A nonzero budget requires 256
invocations per workgroup along X. The graph declares at most
<code>5 + maximumIterations * (4 + levels)</code> commands, where <code>levels</code> is the number of 256-way
reduction levels.</p>
<p><code>travelTimes</code> is zero at usable seeds and NaN at barriers and still-unreached cells, with
corresponding <code>validity</code> of 1 and 0. Finite tentative times still have validity 1. Inputs or
cell steps outside usable float32 range are barriers. Speed conversion uses scaled division for
extreme speed values to preserve representable axial time steps. The two-axis solve scales
extreme step ratios before division so that a representable update survives even when a one-axis
update exceeds float32. Overflowed arrivals remain unreached.
An update rounds its arrival to float32. Small increments can vanish repeatedly when they
are below the rounding threshold at a large accumulated time. For example, 1024 steps of 0.75
added individually after a time of 16,777,216 can all round away, even though 16,777,984 is a
representable final answer. The convergence flag indicates a fixed point of the rounded
updates at zero tolerance.</p>
<p>Inputs and outputs use separate physical buffers with storage usage. Use one graph handle
per writable physical buffer. Writable views must have disjoint logical ranges, and views
written in the same dispatch must have disjoint aligned binding ranges.
The solver works on a single raster and assumes scalar isotropic speed. Direction-dependent
anisotropy is outside the API.</p>
<p>{/* lens:GPURasterTravelTime */}</p>
<h3 id="gpurastertraveltimeoperation"><code>GPURasterTravelTimeOperation</code></h3>
<p>Use <code>GPURasterTravelTimeOperation</code> with logical graph values. Bind the buffer raster as
<code>medium.storage.values</code>, and optionally bind <code>medium.validity</code>. Supply value names for
<code>seedMask</code>, <code>parameters</code>, <code>output.travelTimes</code>, <code>output.validity</code> and the requested status
fields. The adapter lowers to <code>GPURasterTravelTime</code> and uses the same parameter layout,
output lengths and sweep budget.</p>
<p>{/* parameters: GPURasterTravelTime generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastertraveltime-parameters"><code>GPURasterTravelTime</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterTravelTime</code>.</p>
<ul>
<li>Packer: <code>getGPURasterTravelTimeParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterTravelTimeParameterValues</code>:</p>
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
<td>Absolute time decrease allowed in a converged sweep. Defaults to zero (float32 fixed point).</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>Must match the contributor's compiled cellSizeMode. Defaults to uniform.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpucrowdsimulation"><code>GPUCrowdSimulation</code></h2>
<p>Import <code>GPUCrowdSimulation</code> from <code>@luma-contributors/analysis/raster-analysis</code> and call
<code>graph.add(new GPUCrowdSimulation(props))</code>. Supply one packed <code>float32x2</code> row per agent
in <code>positions</code>, <code>velocities</code> and <code>goals</code>. Use the same planar native coordinate frame for
the agents and the axis-aligned square raster grid. The affine supplies signed cell spacing and
raster order. Both area and point pixel interpretations are supported. Explicit WKT and PROJJSON
must describe planar coordinates. When the agent frame and raster both name a CRS, the normalized
identifiers must agree. A bare unrecognized CRS identifier relies on the caller's planar
declaration. Use a nearby origin to retain float32 subcell precision.</p>
<p>Supply a packed uint32 <code>passability</code> band with nonzero open values. For one shared field,
supply a packed float32 <code>navigation</code> band with nonnegative costs. Both bands use identity
calibration. A zero validity flag in either band, zero passability, or a negative or nonfinite
cost closes the cell. To use <a href="#gpurastertraveltime"><code>GPURasterTravelTime</code></a>, assess its convergence
and wrap its <code>output.travelTimes</code> and <code>output.validity</code> as the navigation band on the same grid.
Supply costs that steer the agents toward their goals.</p>
<p>Pack eleven float32 words into a <code>GPUParameterBuffer</code> with
<code>getGPUCrowdSimulationParameterValues(options, grid)</code>. Use the same construction grid for every
pack. The GPU checks the packed affine on replay. <code>timeStep</code> is in seconds and <code>freeSpeed</code> in
native distance units per second. Their product may move an agent at most half a cell per step.
<code>interactionRadius</code> and <code>arrivalTolerance</code> are each bounded by one cell width. Update the uploaded
agent rows, bands or parameter record between encodings. View bindings and shapes, band metadata,
the grid and <code>maximumSteps</code> are fixed at construction. Each encoding starts from the supplied
initial state.</p>
<p>Steering uses the steepest downhill difference on each raster axis, favoring the smaller raster
index along that axis on a tie. In the goal cell, the agent steers directly toward its goal.
Preferred speed is <code>freeSpeed × max(0, 1 − density/jamDensity)</code>. Density is live occupancy divided
by native cell area. Nearby agents add an outward speed correction that decays linearly to zero
at the interaction radius. Coincident agents use opposite column directions by row order. The
velocity relaxes toward the combined steering velocity and is capped at free speed. At a wall,
movement follows its reachable prefix and can slide along an open axis. Arrivals along either
portion of the move stop immediately and leave subsequent density and neighbor calculations.</p>
<p>The GPU counts all live agents for density. Its published grid index gathers neighbors from up to
nine buckets. For forces it visits the lowest 32 agent row IDs in each bucket in ascending order.
Agent row ordering and integer occupancy are deterministic. Float32 trajectories can vary across
GPU implementations. The representable position used for publication also serves wall checks and
occupancy, and a bounded refinement keeps a rounded endpoint on the reachable side of a wall.</p>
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
<td><code>output.positions</code>, <code>output.velocities</code></td>
<td><code>float32x2</code>, one per agent</td>
<td>Final position and velocity in input row order. Invalid rows contain NaNs.</td>
</tr>
<tr>
<td><code>output.validity</code>, <code>output.arrived</code></td>
<td><code>uint32</code>, one per agent</td>
<td>Valid and arrived flags. Invalid rows clear both.</td>
</tr>
<tr>
<td><code>output.arrivalCount</code></td>
<td><code>uint32</code>, one row</td>
<td>Total arrivals, including agents already within tolerance before stepping.</td>
</tr>
<tr>
<td><code>output.density.values</code>, <code>output.density.validity</code></td>
<td><code>float32</code> and <code>uint32</code>, one per raster cell</td>
<td>Live agents per square native unit in affine order. Closed cells have NaN density and zero validity.</td>
</tr>
<tr>
<td><code>output.status.stepCount</code></td>
<td><code>uint32</code>, one row</td>
<td>Time steps executed. Work stops early when no live agents remain.</td>
</tr>
<tr>
<td><code>output.status.invalidCount</code>, <code>output.status.unresolvedCount</code></td>
<td><code>uint32</code>, one row each</td>
<td>Counts of rejected agents and of valid agents still waiting or moving.</td>
</tr>
<tr>
<td><code>output.status.candidateOverflow</code></td>
<td><code>uint32</code>, one row</td>
<td>A visited bucket exceeded the force gather budget.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td><code>uint32</code>, one row</td>
<td>The fixed-horizon result had valid controls and no rejected agents or candidate loss. Valid agents can remain en route.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td><code>uint32</code>, one row</td>
<td>One when the control record is valid, reflecting the approximate force model.</td>
</tr>
</tbody>
</table>
<p>Use separate caller-owned buffers for the outputs. Zero steps classify and count the initial
positions. A rejected parameter record clears <code>stepCount</code>, <code>arrivalCount</code> and <code>complete</code> and
invalidates agent and density outputs. The supported horizon is 0–16 steps for up to 65,535
agents and at most 1,048,576 grid cells. Each axis supports up to 4,096 cells, with cell widths
from 2⁻¹² to 2²⁰ native units and device storage limits also applying. The local force model
can stall on a flat or inconsistent field. Walls constrain agent centers, and the model can
leave agents overlapping.</p>
<h3 id="navigation-fields-by-destination">Navigation fields by destination</h3>
<p>For per-agent field selection, supply
<code>navigation: {kind: 'destination-stack', count, agentDestinationRows, values, validity}</code>.
Pack one zero-based <code>uint32</code> field row per agent in <code>agentDestinationRows</code>. Pack each
complete grid in affine cell order in <code>values</code> (unscaled <code>float32</code> costs) and optional
<code>validity</code> (<code>uint32</code> flags). With <code>cellCount = grid.width * grid.height</code>, both views use
<code>destinationRow * cellCount + cell</code> and contain exactly <code>count * cellCount</code> samples.
The shared passability views each contain <code>cellCount</code> samples. Zero validity, zero
passability, or a negative or nonfinite cost closes the corresponding cell for that field.</p>
<p>The selected field and shared passability determine whether start and goal cells are valid
and where the agent can steer or cross. A mapping row outside <code>[0, count)</code> rejects the
agent. Its output position and velocity are NaNs, its validity and arrival flags are zero,
it contributes to <code>output.status.invalidCount</code>, and <code>output.status.complete</code> is zero.
All moving agents share density and neighbor queries across destinations. A cell has valid
density when the controls are valid, the shared passability band permits travel, and at least
one field is open there. The density counts live agents across all destinations, and the
32-neighbor budget per visited bucket applies to those agents together.</p>
<p>The stack count is fixed at construction. You can update mapping contents between graph
encodings. An explicit one-field stack uses row <code>0</code> for every agent. <code>count</code> ranges from 1
to <code>GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT</code> (16). The product <code>count * cellCount</code>
is capped at <code>GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT</code> (4,194,304), a 16 MiB
ceiling for each packed cost, validity, or normalized field binding. Grid and device storage
limits also apply.</p>
<p>{/* lens:GPUCrowdSimulation */}</p>
<h3 id="gpucrowdsimulationoperation"><code>GPUCrowdSimulationOperation</code></h3>
<p>Use <code>GPUCrowdSimulationOperation</code> with logical graph value names for the inputs and outputs.
Supply <code>agentCount</code> for the agent output shape. Shared raster bands use <code>navigation.storage.values</code>
and <code>passability.storage.values</code>, with optional named validity views. For a destination stack,
supply the same <code>kind</code> and <code>count</code> as in the direct form and use graph value names for
<code>navigation.values</code>, <code>navigation.agentDestinationRows</code>, and optional <code>navigation.validity</code>.
Each port uses one packed chunk. The adapter lowers to the same contributor with the same
parameter record and step budget.</p>
<p>{/* parameters: GPUCrowdSimulation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucrowdsimulation-parameters"><code>GPUCrowdSimulation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUCrowdSimulation</code>.</p>
<ul>
<li>Packer: <code>getGPUCrowdSimulationParameterValues(options, grid)</code>, writes <code>GPU_CROWD_SIMULATION_PARAMETER_LENGTH</code> (11) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUCrowdSimulationParameterValues</code>:</p>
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
<td>Duration of a step in seconds.</td>
</tr>
<tr>
<td><code>freeSpeed</code></td>
<td><code>number</code></td>
<td>Free walking speed and hard velocity cap, in native distance units per second.</td>
</tr>
<tr>
<td><code>relaxationTime</code> (optional)</td>
<td><code>number</code></td>
<td>Time constant for adapting velocity to steering, in seconds. Defaults to timeStep.</td>
</tr>
<tr>
<td><code>interactionRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Repulsion radius, at most one cell width. Defaults to one cell width. Zero disables it.</td>
</tr>
<tr>
<td><code>avoidanceStrength</code> (optional)</td>
<td><code>number</code></td>
<td>Desired-speed correction at zero separation, per neighbor. Defaults to freeSpeed.</td>
</tr>
<tr>
<td><code>jamDensity</code> (optional)</td>
<td><code>number</code></td>
<td>Density at which preferred walking speed is zero. Defaults to four agents per cell area.</td>
</tr>
<tr>
<td><code>arrivalTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Goal arrival radius, at most one cell width. Defaults to a quarter cell.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpumppicontroller"><code>GPUMPPIController</code></h2>
<p>Import <code>GPUMPPIController</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it to a
<code>GPUCommandGraph</code> for one model predictive path integral (MPPI) update. Supply a nominal
<code>float32x2</code> velocity per step and an area-pixel raster in the same local planar frame as
<code>initialPosition</code> and <code>goalPosition</code>. The units may be native linear units or metres. CRS
metadata must agree with the declared planar spatial context and frame. Supply the packed band
in affine row order, including for rotated, reflected or sheared grids. Subtract the same large
world origin from the affine and positions when a local origin is needed for float32 precision.</p>
<p>In <code>fieldMode: 'cost'</code>, calibrated nonnegative cell costs contribute at simulated step endpoints,
scaled by the time step and <code>fieldWeight</code>. In <code>fieldMode: 'distance'</code>, the running penalty is the
squared shortfall below <code>preferredClearance</code>, and a sweep that touches a cell at or below
<code>minimumClearance</code> is rejected. Both modes reject a touched cell with zero validity, raw no-data,
a negative calibrated value, or a nonfinite raw or calibrated value.</p>
<p>The controller clamps the nominal velocity per component, adds isotropic Philox normal noise and
clamps the applied velocity again before integrating. The sweep tracks a cell-local offset and
includes affine and arithmetic error. It rejects steps that could touch a blocked face or corner
or leave the raster. It also rejects represented displacement above four pixels or positional
uncertainty above 1/8 pixel on either raster axis. Construction caps the inverse-affine packing
residual norm at 0.25. Reported float32 positions can round across a cell face while the internal
position stays on one side.</p>
<p>Rollout scores combine raster running cost and squared terminal goal distance divided by temperature
with a Gaussian likelihood correction. The correction uses <code>dot(nominal, standardNoise) / noiseStandardDeviation</code> per step after removing a term common to all rollouts. Zero noise disables
perturbations and the likelihood correction. The registered <code>counterRandomStream</code> uses <code>(seed, scenario)</code> as the key, the rollout index as the cell, the step index as the step, and draw tags
<code>0x4d505000</code> and <code>0x4d505001</code>.</p>
<p>Running cost is relative to the shared initial cell cost. The controller centers the running and
terminal costs separately before adding the likelihood correction, then subtracts the minimum
combined score in the weight exponent. Published <code>GPUSegmentedReduction</code> and <code>GPUReduction</code>
compute these minima and the fixed-order sums for weights, squared weights, valid rollouts and
weighted proposals. Each output velocity is the mean of the raw, weighted proposals clamped
to the component bound.</p>
<p>Use <code>getGPUMPPIControllerParameterValues</code> with a caller-owned <code>GPUParameterBuffer&#x3C;'uint32'></code>.
The first twelve words are float32 bits for the initial and goal coordinates, time step,
velocity bound, noise scale, temperature, the two cost weights and the two clearance values.
The final words hold the full-width uint32 seed and scenario. The settings, field contents and
nominal controls can change on replay. The velocity bound and nonzero noise scale are at most
10⁶. Positive time steps, temperatures, bounds and nonzero noise scales are at least 2⁻²⁰.
The unscaled products <code>timeStep * fieldWeight</code>, its product with an endpoint cost, and
<code>goalWeight * squaredTerminalDistance</code> must fit finite float32 when the corresponding terms
are enabled. Overflow rejects the rollout even if the temperature-scaled quotient would fit.
The centered score must also be finite.</p>
<p>The limits are 1–8,192 rollouts, 1–128 steps, up to 2²⁰ cells on each axis and up to 2³²−1
packed cells. Device binding limits also apply. Reductions require 256 invocations per workgroup
in X and the contributor uses up to eight storage bindings per stage. The estimated maximum is
12 command nodes, and the largest internal binding is <code>4 * rolloutCount * (2 * stepCount + 3)</code> bytes.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Packed shape and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>controls</code></td>
<td><code>float32x2[stepCount]</code>. One updated velocity per step.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td><code>float32[rolloutCount]</code>. Normalized weights, with zero for rejected or underflowed contributions.</td>
</tr>
<tr>
<td><code>effectiveSupport</code></td>
<td>One float32 equal to <code>1 / sum(normalizedWeight²)</code> when an update exists.</td>
</tr>
<tr>
<td><code>trajectories</code></td>
<td>Optional rollout-major <code>float32x2[rolloutCount * (stepCount + 1)]</code>. An admissible start is followed by its simulated prefix. An inadmissible start, rejected steps and subsequent positions are NaN pairs. A nonfinite terminal score can preserve all positions with zero weight.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>One uint32 row per field. <code>complete</code> is 1 when an update exists, <code>invalidCount</code> counts inadmissible or nonfinite-energy rollouts, and <code>approximation</code> is 1 for a published finite-sample update.</td>
</tr>
</tbody>
</table>
<p>An all-inadmissible batch writes NaN controls, zero weights and support, and clears <code>complete</code>
and <code>approximation</code>. The weighted mean can cross obstacles even when the contributing sampled
trajectories pass the sweep. The caller validates the new mean before applying it and controls
warm-start shifting and resubmission. Check completion of an upstream distance or cost solver
before passing its output band to the controller.</p>
<p>See <a href="https://arxiv.org/pdf/1509.01149#page=5">Williams, Aldrich and Theodorou, Eq. 56</a> and
<a href="https://arxiv.org/pdf/1707.02342#page=7">Williams et al., §III-D.3</a>.</p>
<h3 id="how-it-computes-3">How it computes</h3>
<p>{/* lens:GPUMPPIController */}</p>
<h3 id="gpumppicontrolleroperation"><code>GPUMPPIControllerOperation</code></h3>
<p>Supply graph value names for the nominal velocities, the settings, the field values and optional
field validity. Give distinct names to the updated controls, weights, effective support, optional
trajectories and all three status fields. The adapter allocates the same packed output shapes
shown above and lowers to the same GPU contributor.</p>
<p>{/* parameters: GPUMPPIController generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpumppicontroller-parameters"><code>GPUMPPIController</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUMPPIController</code>.</p>
<ul>
<li>Packer: <code>getGPUMPPIControllerParameterValues(settings)</code>, writes <code>GPU_MPPI_CONTROLLER_PARAMETER_LENGTH</code> (14) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMPPIControllerParameterValues</code>:</p>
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
<td><code>initialPosition</code></td>
<td><code>readonly [number, number]</code></td>
<td>Initial planar position in the same local coordinates and units as the raster affine.</td>
</tr>
<tr>
<td><code>goalPosition</code></td>
<td><code>readonly [number, number]</code></td>
<td>Terminal goal in those coordinates.</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Positive integration step.</td>
</tr>
<tr>
<td><code>maximumVelocity</code></td>
<td><code>number</code></td>
<td>Positive bound on the absolute value of each velocity component.</td>
</tr>
<tr>
<td><code>noiseStandardDeviation</code></td>
<td><code>number</code></td>
<td>Isotropic velocity perturbation scale. Zero disables perturbation and the likelihood term.</td>
</tr>
<tr>
<td><code>temperature</code></td>
<td><code>number</code></td>
<td>Positive path-integral temperature in cost units.</td>
</tr>
<tr>
<td><code>fieldWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Running raster cost multiplier, default 1. The unscaled time-step and cell-cost products must be finite in float32.</td>
</tr>
<tr>
<td><code>goalWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Squared terminal distance multiplier, default 1. Its product must be finite in float32 before temperature scaling.</td>
</tr>
<tr>
<td><code>minimumClearance</code> (optional)</td>
<td><code>number</code></td>
<td>Distance grid only. Cells at or below this clearance are forbidden. Default 0.</td>
</tr>
<tr>
<td><code>preferredClearance</code> (optional)</td>
<td><code>number</code></td>
<td>Distance grid only. Shortfall below this clearance is penalized quadratically. Defaults to the minimum.</td>
</tr>
<tr>
<td><code>seed</code></td>
<td><code>number</code></td>
<td>Philox seed, the full uint32 range.</td>
</tr>
<tr>
<td><code>scenario</code> (optional)</td>
<td><code>number</code></td>
<td>Philox scenario, the full uint32 range. Defaults to zero. Change it for a fresh ensemble.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterfirespread"><code>GPURasterFireSpread</code></h2>
<p>Add <code>GPURasterFireSpread</code> from <code>@luma-contributors/analysis/raster-analysis</code> to a
<code>GPUCommandGraph</code> to estimate elapsed wildfire arrival times and incoming spread directions
from one or more ignition cells. Supply head-fire spread rates in ground meters per second
and ellipse shapes for static fuel and weather. Each graph encoding solves the field from
the current inputs.</p>
<p>Supply an orthogonal raster grid and a <code>GPURasterBand</code> for <code>headRate</code>. The operator applies band
calibration, no-data and validity before checking the rate. Nonpositive or nonfinite rates,
nonzero <code>barrierMask</code> values and invalid ellipse values block spread. A nonzero
<code>ignitionMask</code> value starts a passable cell at time zero. Every per-cell view has exactly
<code>grid.width * grid.height</code> packed rows. Each cell output and status field needs a separate
buffer disjoint from the inputs.</p>
<p>Pack six float32 words with <code>getGPURasterFireSpreadParameterValues(settings, grid)</code> into a
<code>GPUParameterBuffer</code>. The scalar <code>lengthToBreadth</code> defaults to 1, which gives isotropic spread,
and accepts values through 16. Measure <code>headDirectionRadians</code> from the positive column axis
toward the positive row axis, within one signed turn. On a north-up raster this is clockwise
from east. Either per-cell shape view overrides its corresponding scalar. Uniform mode uses
the orthogonal affine's axis lengths in meters. Geographic and Web Mercator modes require an
axis-aligned affine and evaluate ground scale at the edge midpoint row. Grid dimensions,
ground mode, stencil, round budget, band metadata and port layouts are fixed at construction.</p>
<p>The stencil uses an ellipse with ignition at its rear focus. For eccentricity
<code>e = sqrt(1 - 1 / lengthToBreadth²)</code> and angle <code>θ</code> relative to the head, the radial rate is
<code>headRate * (1 - e) / (1 - e * cos(θ))</code>. The edge time sums each crossed cell's segment length
divided by its directional rate. Cardinal and diagonal moves charge both endpoints, and
diagonal corner contacts require both side cells to be passable. The default 16-neighbor
stencil adds knight moves, charging one quarter of the ground length to each of the four
crossed cells. Set <code>stencil: 8</code> to use only cardinal and diagonal moves.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>arrivalTime</code></td>
<td>Float32 elapsed seconds. Zero at valid ignitions, positive infinity at blocked or unreached cells.</td>
</tr>
<tr>
<td><code>spreadDirection</code></td>
<td>Float32x2 ground-unit vector <code>[column, row]</code> of the incoming move. Ignition, blocked and unreached cells receive <code>[0, 0]</code>. Equal-cost routes keep the first discovery. Within a round, cardinal and diagonal moves take precedence in order from +column toward +row, followed by knight moves in the same rotation.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Required uint32 count of executed rounds, including the final unchanged round on convergence.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>Required uint32 flag. One when the numerical arrival labels reach a fixed point on the stencil.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>Required uint32 flag. One when the budget ends before an unchanged round. At a budget exit, finite values are the lowest numerical times found so far. Infinity can include cells still to be reached.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>Optional uint32 flag set to one on every encoding, since the stencil samples a continuous front.</td>
</tr>
<tr>
<td><code>status.candidateOverflow</code></td>
<td>Uint32 flag for seed or candidate loss in active-set mode. Required when <code>frontierCapacity</code> is below the cell count. Whole-grid mode writes zero when supplied.</td>
</tr>
</tbody>
</table>
<p><code>maximumIterations</code> ranges from 0 to 1024 and defaults to 128. A zero budget publishes only
ignitions. It sets <code>iterationLimitReached</code> unless active-set seed admission overflows. The
whole-grid addressing limit is 1,073,741,824 cells. Device storage, allocation and dispatch
limits can reduce that count. The largest scratch binding uses 16 bytes per cell.</p>
<p>The solver compares arrivals using a float32 value and a second word for the rounding residual,
then publishes the rounded value. Segment times still depend on float32 geometry and rates.
Steps that round to zero or are nonfinite and candidate sums that overflow cannot relax the
field. Directional error can be large even at convergence. With unit cells and a head rate of
one meter per second, an ellipse ratio of 16 aimed from <code>(0, 0)</code> toward <code>(4, 1)</code> yields about
61.9 seconds on the 16-neighbor stencil versus 4.12 seconds for the continuous ellipse.</p>
<h3 id="compacted-frontier">Compacted frontier</h3>
<p>Choose the construction option <code>dispatchMode: 'active-set'</code> to seed a compact frontier with
<code>GPUActiveSet</code>. The default is <code>'whole-grid'</code>. Each round deduplicates passable destination
cells reached from changed labels. Each destination gathers its incoming edges in the
whole-grid order using the previous round's labels. A separate dispatch commits improvements.
A cell may re-enter the frontier when its arrival improves.</p>
<p><code>frontierCapacity</code> applies only in active-set mode. It ranges from 1 to the cell count and
defaults to the cell count. It bounds both the valid seeds and the distinct candidate
destinations in each round. Active-set mode supports up to 1,048,576 grid cells. The capacity
must also fit <code>64 × device.limits.maxComputeWorkgroupsPerDimension</code> and the device's storage and
allocation limits.</p>
<p>The solver discards an overflowing round and publishes the last complete round. On seed
overflow it publishes just the ignitions, including at a zero iteration budget. Both
overflows report <code>candidateOverflow = 1</code>, <code>converged = 0</code> and <code>iterationLimitReached = 0</code>.
Check the status fields before using the arrivals.</p>
<p>{/* lens:GPURasterFireSpread */}</p>
<p>{/* parameters: GPURasterFireSpread generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterfirespread-parameters"><code>GPURasterFireSpread</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFireSpread</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFireSpreadParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFireSpreadParameterValues</code>:</p>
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
<td><code>lengthToBreadth</code> (optional)</td>
<td><code>number</code></td>
<td>Ellipse major-to-minor axis ratio, between 1 and 16. Defaults to 1.</td>
</tr>
<tr>
<td><code>headDirectionRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Radians from the positive column axis toward the positive row axis. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterfirespreadensemble"><code>GPURasterFireSpreadEnsemble</code></h2>
<p>Import <code>GPURasterFireSpreadEnsemble</code> from <code>@luma-contributors/analysis/raster-analysis</code>. The
Parallel Worlds adapter uses <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuscenarioensemble"><code>GPUScenarioEnsemble</code></a>
to rebind one compiled fire model to caller-supplied worlds. The worlds share an orthogonal
raster grid, calibrated float32 head rates in meters per second, uint32 head-rate validity,
and optional barrier and ellipse maps. The solver uses the same rear-focus ellipse, crossed-cell
integration and discrete stencil as <a href="#gpurasterfirespread">single-world fire spread</a>.</p>
<p>Each world supplies a packed uint32 ignition mask and six float32 settings words. World
parameter buffers must have distinct physical storage across worlds and from shared inputs.
Each world owns its packed arrival-time, incoming direction, binary sample, validity and four
uint32 status buffers. The status fields are <code>iterationCount</code>, <code>converged</code>,
<code>iterationLimitReached</code> and <code>candidateOverflow</code>. Construction rejects additional GPU status
destinations. Pass the required one-word uint32 <code>seed</code> buffer to the ensemble. The
deterministic fire model does not consume it.</p>
<p>Add the ensemble to a <code>GPUCommandGraph</code> or call <code>ensemble.submit()</code>. Every encoding initializes
the fire workspace, including frontier stamps, counts and labels, for each world. Buffer
identities, layouts, world count and solver options are fixed at construction. Update buffer
contents before replay. Destroy any caller-compiled graph before destroying the ensemble,
then release the borrowed buffers.</p>
<h3 id="arrival-by-a-shared-deadline">Arrival by a shared deadline</h3>
<p>Set <code>shared.arrivalDeadline</code> to a one-word float32 buffer with a finite, nonnegative time in
seconds. A converged world supplies a valid sample of 1 at cells it reaches by the deadline
and 0 elsewhere, including blocked and unreached cells. Frontier loss and budget exhaustion
exclude the entire world. An invalid deadline clears validity for every world.</p>
<p>Supply caller-owned fold workspace and summary buffers for
<a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuensemblefold"><code>GPUEnsembleFold</code></a>.
With <code>momentOrigin: 0</code> and <code>momentUnitExponent: 0</code>, the fold represents the binary samples
exactly. Read <code>summary.mean</code> for the fraction of valid worlds reaching each cell by the
deadline and <code>summary.validCount</code> for its denominator. A strict exceedance threshold of
<code>0.5</code> counts the same arrivals, and <code>summary.exceedanceProbability</code> divides that count by
all accepted worlds, including worlds whose samples are masked. Cells with no valid worlds
publish NaN for both fractions. The fractions describe the supplied scenarios and are
uncalibrated. <code>summary.status.complete</code> describes completion of the fold.</p>
<p>The ensemble runs one world per batch. It defaults to <code>dispatchMode: 'active-set'</code> and accepts
<code>'whole-grid'</code> with no <code>frontierCapacity</code>. It inherits the single-world stencil, 1,024-round and
ellipse-ratio-16 limits, plus the active-set grid cap of 1,048,576 cells and the device
workgroup and storage limits. The ensemble allows up to 65,535 worlds subject to the 32,768
command-node budget across all worlds and the fold. The fold layout allows up to 64 bins and
16 strict thresholds and must fit the available device bindings.</p>
<p>The headless Parallel Worlds fixture uses a five-cell strip with a barrier and a world that
overflows at seed admission. It compares the per-world outputs and folded fractions against
independent runs and includes reversed world order, an isolated parameter edit, and replay
with updated ignitions and deadline.</p>
<p>{/* lens:GPURasterFireSpreadEnsemble */}</p>
<p>{/* parameters: GPURasterFireSpreadEnsemble generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterfirespreadensemble-parameters"><code>GPURasterFireSpreadEnsemble</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFireSpreadEnsemble</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFireSpreadParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li>Input port: <code>worlds</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFireSpreadParameterValues</code>:</p>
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
<td><code>lengthToBreadth</code> (optional)</td>
<td><code>number</code></td>
<td>Ellipse major-to-minor axis ratio, between 1 and 16. Defaults to 1.</td>
</tr>
<tr>
<td><code>headDirectionRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Radians from the positive column axis toward the positive row axis. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterfirefuel"><code>GPURasterFireFuel</code></h2>
<p>Add <code>GPURasterFireFuel</code> from <code>@luma-contributors/analysis/raster-analysis</code> to a
<code>GPUCommandGraph</code> before <code>GPURasterFireSpread</code> to derive head-fire rate, ellipse ratio and
heading from a single class of dead surface fuel. Use a common orthogonal affine grid. Each cell
view must have exactly <code>grid.width * grid.height</code> packed rows in raster order. Each output needs
its own physical buffer, separate from the other outputs and all inputs. Separate imports of one
native buffer still alias.</p>
<table>
<thead>
<tr>
<th>Input</th>
<th>Units and accepted range</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>fuelLoad</code></td>
<td>Oven-dry kg/m². Zero for a bare bed, otherwise [1e-6, 10].</td>
</tr>
<tr>
<td><code>fuelMoisture</code></td>
<td>kg water per kg oven-dry fuel, [0, 1].</td>
</tr>
<tr>
<td><code>windVelocity</code></td>
<td>Downwind midflame <code>float32x2</code> vector <code>[column, row]</code> in m/s, with magnitude at most 20. Zero is calm. In a nonzero wind, the largest absolute component must be at least 2⁻⁶³ m/s.</td>
</tr>
<tr>
<td><code>slopeGradient</code></td>
<td>Upslope <code>float32x2</code> vector <code>[column, row]</code>, in meters of vertical rise per horizontal meter, with magnitude at most 1.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional <code>uint32</code> inclusion flags. Nonzero includes the cell.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Exactly three <code>float32</code> values for bed depth, particle surface area per unit volume and extinction moisture. Pack them with <code>getGPURasterFireFuelParameterValues</code>.</td>
</tr>
</tbody>
</table>
<p>Wind and slope components follow the unit vectors of the positive column and row axes. Convert
meteorological wind-from bearings, above-canopy wind, percent grade and compass aspect to the
required units and axes before binding. Both fuel bands use packed <code>float32</code> storage in physical
units, with identity scale and offset and optional <code>uint32</code> band validity. Omit <code>noDataValue</code>.
Mark missing data using flags or nonfinite samples. The grid, optional inputs and view layouts
are fixed at construction. Input contents, including packed parameter values, can change between
submissions.</p>
<p>The adapter evaluates Rothermel's basic dead-fuel model with the Albini refinements. It uses
32 lb/ft³ particle density, 8,000 Btu/lb heat content and 0.0555 total and 0.01 effective mineral
fractions. The calm rate divides reaction intensity times propagating flux by bulk density,
effective heating and preignition heat. The moisture damping polynomial uses the difference
<code>(extinction − moisture) / extinction</code> to retain small positive values near extinction. The wind
and slope factors add as vectors to give the heading and the effective factor. The adapter limits
effective wind to <code>0.9 × reactionIntensity</code> in the empirical equations' imperial units and
multiplies the calm rate by one plus the limited factor. It inverts the wind power law with
exponent <code>1/B</code> to recover effective wind speed. The ellipse uses <code>1 + 0.25 × effectiveWindMph</code>,
capped at 16, in the raster plane. Weather and fuel are fixed for each downstream arrival solve.
Continuous fronts and regional calibration remain open.
<a href="https://research.fs.usda.gov/treesearch/32533">Rothermel (1972), INT-115</a> ·
<a href="https://research.fs.usda.gov/treesearch/55928">Andrews (2018), RMRS-GTR-371, Tables 2, 3 and 26</a></p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>headRate</code></td>
<td><code>float32</code> head-fire rate in m/s.</td>
</tr>
<tr>
<td><code>lengthToBreadth</code></td>
<td><code>float32</code> ellipse major-to-minor axis ratio in [1, 16].</td>
</tr>
<tr>
<td><code>headDirectionRadians</code></td>
<td><code>float32</code> angle from +column toward +row in [−π, π] with float32 endpoints.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code> flag. Zero for excluded or unusable cells, one for valid cells, including bare or moisture-extinguished cells.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>Required one-row <code>uint32</code> view. Set to one on each submission for the empirical model and planar ellipse.</td>
</tr>
</tbody>
</table>
<p>Missing or out-of-domain data, packing fractions at or above one, and positive base rates or
reaction intensities outside the normal float32 range produce <code>validity = 0</code>, rate zero, ratio
one and angle zero. Out-of-domain data includes a nonzero wind below the component floor, whose
squared magnitude could underflow. Valid bare beds and fuel at or above extinction moisture yield
the same neutral fields with <code>validity = 1</code>. Both cases block the arrival solver. In calm, level
valid fuel the adapter produces the base rate and a circular ellipse at angle zero.</p>
<p>The addressing limit is 1,073,741,824 cells before device storage, allocation and dispatch
limits. The largest individual scratch binding uses 16 bytes per cell. The first cell-parallel
pass uses up to seven storage bindings and the second uses eight. A scalar fill writes status.
The contributor performs no readback.</p>
<p>To pass the outputs to <code>GPURasterFireSpread</code>, wrap the rate view with
<code>makeGPURasterBand(output.headRate, grid, {validity: output.validity})</code> and supply
<code>output.lengthToBreadth</code> and <code>output.headDirectionRadians</code> as the per-cell ellipse views. The
arrival solver takes its own parameter buffer, ignition mask and iteration budget.</p>
<p>{/* lens:GPURasterFireFuel */}</p>
<p>{/* parameters: GPURasterFireFuel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterfirefuel-parameters"><code>GPURasterFireFuel</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFireFuel</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFireFuelParameterValues(settings)</code>, writes <code>GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFireFuelParameterValues</code>:</p>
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
<td><code>fuelBedDepthMeters</code></td>
<td><code>number</code></td>
<td>Depth in meters, in [0.015625, 2].</td>
</tr>
<tr>
<td><code>surfaceAreaToVolumePerMeter</code></td>
<td><code>number</code></td>
<td>Particle surface area divided by volume in inverse meters, in [100, 10000].</td>
</tr>
<tr>
<td><code>moistureOfExtinction</code></td>
<td><code>number</code></td>
<td>Moisture of extinction in kg water/kg oven-dry fuel, in [0.0625, 1].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpureactiondiffusion"><code>GPUReactionDiffusion</code></h2>
<p>Import <code>GPUReactionDiffusion</code> from <code>@luma-contributors/analysis/raster-analysis</code> and attach it
with <code>graph.add(new GPUReactionDiffusion(props))</code>. The Gray–Scott model advances concentrations
<code>U</code> and <code>V</code> using forward Euler and a five-point diffusion stencil. The grid's affine supplies
the spacing along each pixel axis. Rotated and rectangular orthogonal planar cells are supported.
Diffusivities are in squared affine units per unit of model time.
A declared CRS must establish a shared linear unit for its horizontal axes, consistent with
the planar spatial context. Project geographic rasters before use.</p>
<p>Supply two distinct packed <code>float32x2</code> views of <code>grid.width * grid.height</code> rows as <code>state</code>
and <code>output.alternate</code>. Each row stores <code>[U, V]</code> in the grid's raster order. To initialize
<code>state</code>, upload the result of <code>createGPUReactionDiffusionInitialState(width, height, seeds)</code>.
Each <code>{column, row, radius}</code> seed sets a disk clipped to the grid to <code>[0.5, 0.25]</code>.
The remaining cells start at the homogeneous equilibrium <code>[1, 0]</code>.</p>
<p>Pack the live settings with <code>getGPUReactionDiffusionParameterValues(settings, frameGrid, spatialContext)</code>
and pass the contributor's spatial context when one was declared. Write the packed settings to
a caller-owned <code>GPUParameterBuffer</code> bound as <code>parameters</code>. Its seven
float32 values are <code>timeStep</code>, <code>diffusionU</code>, <code>diffusionV</code>, <code>feed</code>, <code>kill</code>,
<code>inverseColumnSpacingSquared</code> and <code>inverseRowSpacingSquared</code>, in that order.
Scalar feed and kill default to 0.02 and 0.059. Omit the frame grid for unit cells.
On replay the frame grid must have the same dimensions and coordinate units, with axis
spacings at least as large as their construction values.</p>
<p>The default <code>boundary: 'no-flux'</code> closes raster edges. <code>'periodic'</code> wraps both axes.
Zero in the optional <code>mask</code> closes all faces incident to the cell and preserves its state.
Provide both <code>rateRaster.feed</code> and <code>rateRaster.kill</code> to replace the scalar rates with
co-registered float32 buffer bands. Calibrated rates use each band's scale, offset, validity
and no-data settings. A missing rate or a rate outside [0, 1] at an unmasked cell refuses the
run. The state, mask, rate samples and packed settings can change between submissions.</p>
<p>Choose <code>maximumTimeStep</code> and <code>maximumDiffusivity</code> so
<code>maximumTimeStep * maximumDiffusivity * (1/dx² + 1/dy²) &#x3C;= 0.5</code> at float32 precision for
the construction grid's axis spacings. This bound controls diffusion. The nonlinear reaction
can require a smaller step. The GPU checks the live settings and affine metrics against this
envelope before advancing. <code>timeStep</code> must be positive normal float32 and at most 1.
Diffusivities must be finite and nonnegative, and active concentrations must be within
[0, 2^120]. Reaction products use exponent scaling to preserve normal results that would
otherwise be lost to intermediate underflow. Subnormal products can flush to zero.</p>
<p>After submission, the primary <code>state</code> holds the last accepted state for either step parity.
<code>output.alternate</code> holds scratch. A trial that produces an unsupported concentration is
discarded and subsequent steps are disarmed. Repeated submissions continue from the primary
state. Use separate buffers for all writable views and keep them disjoint from the other inputs.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Number of accepted Euler steps in this submission.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Unmasked cells with unusable initial concentrations or raster rates, counted once per cell.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when inputs and controls are usable and all requested steps finish.</td>
</tr>
</tbody>
</table>
<p>Each status view holds one <code>uint32</code>. A zero <code>stepCount</code> validates inputs and preserves the
primary state. The maximum is 2,048 time steps per submission and 16,777,216 cells, subject
to device storage binding limits and raster dispatch limits when rate bands are used.</p>
<p>See <a href="https://arxiv.org/abs/patt-sol/9304003">Pearson, <em>Complex Patterns in a Simple System</em> (1993)</a>.</p>
<p>{/* lens:GPUReactionDiffusion */}</p>
<p>{/* parameters: GPUReactionDiffusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpureactiondiffusion-parameters"><code>GPUReactionDiffusion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUReactionDiffusion</code>.</p>
<ul>
<li>Packer: <code>getGPUReactionDiffusionParameterValues(settings, grid?, spatialContext?)</code>, writes <code>GPU_REACTION_DIFFUSION_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>spatialContext</code> (<code>GPUSpatialContext</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUReactionDiffusionParameterValues</code>:</p>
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
<td>-</td>
</tr>
<tr>
<td><code>diffusionU</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>diffusionV</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>feed</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar feed rate. Defaults to 0.02.</td>
</tr>
<tr>
<td><code>kill</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar kill rate. Defaults to 0.059.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastercellularautomaton"><code>GPURasterCellularAutomaton</code></h2>
<p>Import <code>GPURasterCellularAutomaton</code> from <code>@luma-contributors/analysis/raster-analysis</code>
and add it to a <code>GPUCommandGraph</code>. Supply a full row-major raster with an initial
<code>uint32</code> state band, a second <code>uint32</code> plane in <code>scratch</code>, and a one-word <code>uint32</code>
<code>generation</code> buffer initialized by the caller. Each plane holds <code>width * height</code> cells.
The final state is always in the original state band, and later submissions continue
from that band and the current generation. Use separate buffers for all writable views
and keep them disjoint from the other inputs.</p>
<p>The rule samples the eight surrounding pixels for <code>'moore'</code> or the four orthogonal
pixels for <code>'von-neumann'</code>. The center is excluded from the offsets. With
<code>boundaryMode: 'fixed'</code>, out-of-grid offsets sample <code>fixedState</code>. With <code>'wrap'</code> or
<code>'clamp'</code>, each remapped offset contributes separately, including repeated samples.
Neighborhoods use pixel offsets. The output keeps the input raster's affine and cell order.</p>
<p>Use <code>getGPURasterCellularAutomatonParameterValues</code> to pack the transition table,
<code>stepCount</code>, <code>seed</code>, <code>countedState</code>, and <code>fixedState</code> into a caller-owned <code>uint32</code>
<code>GPUParameterBuffer</code>. The state count, neighborhood and aggregation must match
the contributor's construction settings. Write new packed values before submitting
the same compiled graph to change the rule or run settings.</p>
<p>The table has one row per current state. With the default <code>'count'</code> aggregation,
index a row by the number of offsets that sample <code>countedState</code>. Supply nine columns
for Moore or five for von Neumann. With <code>'sum'</code>, index the row by the sum of the
neighbor states and supply <code>1 + neighborCount * (stateCount - 1)</code> columns. Each
entry supplies <code>nextState</code> and an optional <code>probability</code> that defaults to one.
If the transition is rejected, the cell keeps its state. Probabilities round up to
a multiple of 2⁻²⁴. Philox uses the seed, row-major cell index and absolute
generation, so splitting a run with the same rule and seed preserves the result.
The generation advances modulo 2³².</p>
<p>Zero validity marks inactive cells. Inactive cells and active cells with out-of-range
states keep their words and are excluded from neighbor aggregation. The operation writes
one <code>uint32</code> per output scalar.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>changeCount</code></td>
<td>Total cell transitions in the run. A cell can contribute on multiple steps.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Number of executed steps.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Active cells whose initial state is out of range, counted once per run.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when the requested steps execute and every active initial state is in range.</td>
</tr>
</tbody>
</table>
<p>A malformed parameter buffer or a <code>stepCount</code> above <code>maximumSteps</code> preserves state
and generation, reports zero steps and changes, and clears <code>status.complete</code>.
A valid zero-step run still checks initial states. The graph supports up to 16 states
and 128 time steps per submission. Dimensions must fit signed 32-bit integers and
<code>width * height * max(1, maximumSteps)</code> must fit <code>uint32</code>. Device storage limits also apply.</p>
<p>{/* lens:GPURasterCellularAutomaton */}</p>
<p>{/* parameters: GPURasterCellularAutomaton generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastercellularautomaton-parameters"><code>GPURasterCellularAutomaton</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterCellularAutomaton</code>.</p>
<ul>
<li>Packer: <code>getGPURasterCellularAutomatonParameterValues(options)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterCellularAutomatonParameterValues</code>:</p>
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
<td><code>stateCount</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>neighborhood</code> (optional)</td>
<td><code>GPURasterCellularAutomatonNeighborhood</code></td>
<td>-</td>
</tr>
<tr>
<td><code>neighborAggregation</code> (optional)</td>
<td><code>GPURasterCellularAutomatonNeighborAggregation</code></td>
<td>Matches the contributor's aggregation. Defaults to 'count'.</td>
</tr>
<tr>
<td><code>stepCount</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit Philox seed. Defaults to zero.</td>
</tr>
<tr>
<td><code>countedState</code> (optional)</td>
<td><code>number</code></td>
<td>State counted by the 'count' aggregation. Defaults to one, or zero in a one-state automaton.</td>
</tr>
<tr>
<td><code>fixedState</code> (optional)</td>
<td><code>number</code></td>
<td>State of out-of-grid samples under the fixed boundary. Defaults to zero.</td>
</tr>
<tr>
<td><code>transitions</code></td>
<td><code>readonly (readonly GPURasterCellularAutomatonTransition[])[]</code></td>
<td>State-major rows with one entry per neighbor aggregate, starting at zero.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuwavefunctioncollapse"><code>GPUWaveFunctionCollapse</code></h2>
<p>Import <code>GPUWaveFunctionCollapse</code> and <code>getGPUWaveFunctionCollapseParameterValues</code> from
<code>@luma-contributors/analysis/raster-analysis</code> and add the contributor with
<code>graph.add(new GPUWaveFunctionCollapse(props))</code>. Supply a raster <code>grid</code> and <code>tileCount</code>
from 1 to 32. The affine determines the order and placement of the output cells, including
when the row scale is negative.</p>
<p>Pack <code>[seed, east(0), south(0), east(1), south(1), ...]</code> with
<code>getGPUWaveFunctionCollapseParameterValues({tileCount, seed, east, south})</code>. Upload the
<code>1 + 2 * tileCount</code> words in a packed <code>uint32</code> <code>parameters</code> view. Bit <code>neighbor</code> in <code>east[tile]</code>
permits tile ID <code>neighbor</code> one column to the right of <code>tile</code>. In <code>south[tile]</code> it permits that
neighbor one row later. The reverse arc uses the transposed relation. Grid edges have no
outside neighbors.</p>
<p>Use optional <code>initialDomains</code> to pin or restrict cells with one <code>uint32</code> mask per grid cell.
A zero mask means the cell has no allowed tile. Omit the view to start each cell with all tiles.
The packer rejects rule bits outside the tile set. The GPU ignores those bits in directly
supplied words. Rule, seed and initial-domain contents can change between submissions.
Grid shape, tile count, budgets and view layouts are fixed at construction. Supply
packed, distinct output views disjoint from the inputs.</p>
<p>Each Jacobi sweep revises cells in parallel from the prior domains. At a fixed point with
ambiguous cells, a deterministic integer reduction selects one observation by minimum
domain size, full 32-bit Philox tie priority, then row-major cell index. Domain size orders
Shannon entropy for equal tile weights. A separate Philox word selects a tile in that cell.
Observations are sequential because the next choice depends on the resulting propagation.</p>
<p><code>maximumIterations</code> defaults to 128 and includes sweeps that confirm stability. It spans all
attempts. <code>maximumRestarts</code> defaults to zero and counts additional attempts. After a
contradiction an eligible restart restores the original domains with a new Philox scenario.
A bounded solver can fail on a satisfiable tile set.</p>
<p><code>output.tileIds</code> contains one zero-based tile ID per cell. Empty and ambiguous domains
publish <code>WAVE_FUNCTION_COLLAPSE_MISSING_TILE_ID</code> (<code>0xffffffff</code>). Singleton IDs from an
incomplete attempt may still have unresolved adjacency. Read the status before using
the IDs as a solved raster. Each <code>output.status</code> field is a caller-owned one-word <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when a sweep confirms a fixed point with every domain singleton.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Same certification as <code>complete</code>.</td>
</tr>
<tr>
<td><code>contradiction</code></td>
<td>One when the final sweep found an empty domain.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of sweeps executed across all attempts.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when the sweep budget ends before unfinished work can continue, including an otherwise eligible restart.</td>
</tr>
<tr>
<td><code>restartCount</code></td>
<td>Additional attempts actually started.</td>
</tr>
</tbody>
</table>
<p>A contradiction with no restarts remaining terminates without setting <code>iterationLimitReached</code>.
With zero sweeps the solver publishes initially singleton IDs and sets the iteration-limit
flag without checking adjacency. The grid supports up to 65,536 cells, 1,024 sweeps and 32
additional attempts. Each domain or key plane occupies four bytes per cell. Nonzero budgets
require 256 invocations per reduction workgroup and up to 256 workgroups along the dispatch axis.
Indirect dispatches stop active propagation and reduction at a terminal sweep. The graph
still declares the bounded sequence of commands. The contributor performs no CPU readback.</p>
<p>{/* lens:GPUWaveFunctionCollapse */}</p>
<p>{/* parameters: GPUWaveFunctionCollapse generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuwavefunctioncollapse-parameters"><code>GPUWaveFunctionCollapse</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWaveFunctionCollapse</code>.</p>
<ul>
<li>Packer: <code>getGPUWaveFunctionCollapseParameterValues(options)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWaveFunctionCollapseParameterValues</code>:</p>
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
<td><code>tileCount</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit Philox seed. Defaults to zero.</td>
</tr>
<tr>
<td><code>east</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>east[tile] contains the allowed tiles in the next column.</td>
</tr>
<tr>
<td><code>south</code></td>
<td><code>ArrayLike&#x3C;number></code></td>
<td>south[tile] contains the allowed tiles in the next row.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuwavefunctioncollapsepropagation"><code>GPUWaveFunctionCollapsePropagation</code></h2>
<p>Import <code>GPUWaveFunctionCollapsePropagation</code> from <code>@luma-contributors/analysis/raster-analysis</code>
and add it with <code>graph.add(new GPUWaveFunctionCollapsePropagation(props))</code>. Supply the
grid, tile count, optional initial masks and packed rule view described for
<a href="#gpuwavefunctioncollapse">GPUWaveFunctionCollapse</a>. The packed seed is ignored.</p>
<p>This producer runs only arc-consistency propagation. <code>output.domains</code> publishes the latest
allowed-tile bitmask per cell, including multiple allowed tiles or zero. A fixed point can
contain nonsingleton domains. To observe externally, choose a tile, pin it in the next
<code>initialDomains</code> mask and resubmit. The grid, sweep and device limits are the same as for
the solver.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when the domains are stable and none is empty.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>Same certification as <code>complete</code>.</td>
</tr>
<tr>
<td><code>contradiction</code></td>
<td>One when a sweep finds an empty domain.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Number of sweeps executed, including a final stability check.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when the sweep budget ends before either stability or contradiction is established.</td>
</tr>
</tbody>
</table>
<p><code>maximumIterations</code> defaults to 128. A zero-sweep submission republishes the initial
masks and sets <code>iterationLimitReached</code>. The latest masks and status stay GPU-resident.</p>
<p>{/* lens:GPUWaveFunctionCollapsePropagation */}</p>
<h2 id="gpuneuralcellularautomaton"><code>GPUNeuralCellularAutomaton</code></h2>
<p>Import <code>GPUNeuralCellularAutomaton</code> from <code>@luma-contributors/analysis/raster-analysis</code>
and add it to a <code>GPUCommandGraph</code> to run Growing NCA inference with supplied weights.
Import a persistent <code>float32</code> state of length <code>grid.width * grid.height * channelCount</code>
in row, column and channel order, plus a persistent one-word <code>uint32</code> generation buffer,
usually initialized to zero. The contributor advances both views in place. Reuse them to
continue a simulation, or reset both to replay from the initial state. Generation wraps
modulo 2³².</p>
<p>Each channel supplies three consecutive features in order: identity, Sobel-x and Sobel-y.
Both Sobel stencils divide by eight, with positive x to the right and positive y down.
They use zero extension at the grid boundary and operate in pixel coordinates. State
retains the input raster's affine and cell order. The first dense layer has <code>hiddenWidth</code>
ReLU units (default 128), and the second has <code>channelCount</code> linear residual outputs.
Use <code>getGPUNeuralCellularAutomatonNetworkLayout(channels, hiddenWidth)</code> for the packed weight
and bias offsets and the immutable channel names. Pass a count for positional names or an
array of unique names. A 16-channel model with hidden width 128 uses 8,336 float32 parameters.</p>
<p>Use <code>getGPUNeuralCellularAutomatonParameterValues(layout, settings)</code> to write five
<code>uint32</code> words to a graph-imported <code>GPUParameterBuffer</code>. The controls are <code>stepCount</code>
(zero through <code>maximumSteps</code>), <code>seed</code> (default zero), <code>updateProbability</code> (default 0.5),
<code>aliveThreshold</code> (default 0.1), and <code>alphaChannel</code> (index or exact channel name). Alpha
defaults to the channel named <code>alpha</code>, then index 3, or the last channel if there are
fewer than four channels. Update probability rounds up to a multiple of 2⁻²⁴. One
Philox draw per cell and generation selects whether to add the full residual. A cell
retains its candidate vector only if its 3 × 3 neighborhood contains an alpha strictly
above the threshold both before and after the update. All other vectors are zeroed.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Number of committed simulation steps in this submission.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the packed request is valid and every requested step commits, including a valid zero-step request.</td>
</tr>
</tbody>
</table>
<p>Each status is a one-word <code>uint32</code> view. Give all writable views distinct ranges.
A malformed packed request commits zero steps. A failed dense evaluation or a residual sum
that overflows float32 discards the affected step. State and generation retain the committed
prefix. The masks replay exactly from the same seed and generation. Float32 arithmetic near
ReLU or alpha thresholds can change long trajectories across devices.</p>
<p>Grid dimensions, view layouts, <code>channelCount</code> (1–32), <code>hiddenWidth</code> (1–256) and
<code>maximumSteps</code> (1–64, default one) are fixed at construction. Update model or control
bytes between submissions to reuse the compiled graph. Construction allows up to
5 billion planned dense multiply-accumulates and stencil taps and 256 MiB of logical
scratch before lifetime reuse. Device limits also apply.</p>
<p>See <a href="https://distill.pub/2020/growing-ca/">Growing Neural Cellular Automata</a>.</p>
<p>{/* lens:GPUNeuralCellularAutomaton */}</p>
<p>{/* parameters: GPUNeuralCellularAutomaton generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuneuralcellularautomaton-parameters"><code>GPUNeuralCellularAutomaton</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUNeuralCellularAutomaton</code>.</p>
<ul>
<li>Packer: <code>getGPUNeuralCellularAutomatonParameterValues(layout, settings)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>layout</code> (<code>GPUNeuralCellularAutomatonNetworkLayout</code>): The same network layout used to pack model weights.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNeuralCellularAutomatonParameterValues</code>:</p>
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
<td>Number of steps requested this submission, at most the contributor's maximumSteps.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit seed for the cell update mask. Defaults to zero.</td>
</tr>
<tr>
<td><code>updateProbability</code> (optional)</td>
<td><code>number</code></td>
<td>Probability of adding the full residual vector to a cell. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>aliveThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>A cell is mature when its alpha strictly exceeds this value. Defaults to 0.1.</td>
</tr>
<tr>
<td><code>alphaChannel</code> (optional)</td>
<td><code>string | number</code></td>
<td>Channel name or index. Defaults to the channel named 'alpha', then index 3 or the last channel.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="physarum-transport-networks">Physarum transport networks</h2>
<p>Advance raster-cell agents and their shared trail concentrations with
<a href="/luma-contributors/docs/api/gpu-raster/physarum-network#gpuphysarumnetwork"><code>GPUPhysarumNetwork</code></a>. The same compiled graph can advance
the caller's positions, headings, trail and time counter again on the next submission.</p>
<h2 id="gpurasterzonalstatistics"><code>GPURasterZonalStatistics</code></h2>
<p>Optional zoneDictionary maps sorted native uint32 IDs to dense rows. sourceZoneIds and denseZoneRows
make row association explicit; invalidCount reports IDs missing from the dictionary. Omitting the
dictionary retains dense IDs. Strings and automatic dictionary construction are not supported.
For example, sourceZoneIds <code>[100, 900]</code> corresponds to denseZoneRows <code>[0, 1]</code>: the former preserves
caller identities and the latter publishes physical output rows (or <code>0xffffffff</code> for an invalid dictionary).</p>
<p>Counts cells and computes the mean, lowest and highest elevation of each land-cover zone from a zone raster.</p>
<p><a href="/luma-contributors/fn/raster-zonal-statistics">View Raster zonal statistics (result)</a></p>
<p>Per-zone cell count, valid-value count, sum, mean, minimum, and maximum of a value band over a
dense <code>uint32</code> zone raster (for example rasterized administrative areas). Calibration, nodata,
validity, and non-finite samples are honored; one ignored zone ID is skipped silently, and zone IDs
at or above the compile-time capacity raise a GPU overflow flag. Composes <code>GPUGroupAggregation</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterZonalStatistics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zones</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zones'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zoneCapacity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'producerOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minimum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'minimum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maximum</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'maximum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incomplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterZonalStatistics>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'incomplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterZonalStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, zones, values: {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ndvi'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, storage: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'buffer'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zoneCapacity: featureCount, producerOverflow: polygonOverflow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {validCount, mean, minimum, maximum, status: {overflow, incomplete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p><code>sumOrder</code> defaults to <code>'sorted'</code>. Cells are stably sorted by zone ID and each zone is reduced in a
fixed tree. The <code>'atomic'</code> option uses grouped partial sums and combines them in a fixed order.
Both routes are repeatable on the same device.
<code>cellCount</code>, <code>validCount</code>, <code>minimum</code>, and <code>maximum</code> are exact in both routes.</p>
<p>Longitude/latitude rasters set <code>cellSizeMode: 'geographic'</code>, <code>parameterLayoutVersion: 2</code>, and a
per-frame <code>parameters</code> view <code>[cellSizeX, cellSizeY, northEdge, southEdge, signedRowStep, originPoleDistance, poleSign]</code> (version 2),
packed from the grid with <code>getGPURasterZonalStatisticsParameterValues(grid)</code>.
The signed row step preserves thin-cell area when the float32 latitude edges round equal.
<code>originPoleDistance = 90 - abs(firstRowEdgeLatitude)</code> is packed before float32 rounding;
<code>poleSign</code> is -1 south of the equator and +1 otherwise. Evaluating the midpoint relative to that
pole preserves shifted thin polar windows. Geographic weighting requires an axis-aligned grid.
Omitting <code>parameterLayoutVersion</code> selects v2 and requires exactly seven words. Explicit
<code>parameterLayoutVersion: 1</code> accepts at least four words and ignores padding; explicit version 2
accepts at least seven words and permits padding. Length never selects the consumer layout.
A four-to-six-word packer target requests the legacy four-word prefix: set version 1 explicitly
at its consumer. Legacy edge differencing can lose thin-cell area.
Each geographic cell uses the authalic latitude-strip area
<code>R² * abs(deltaLongitudeRadians) * abs(sin(northLatitude) - sin(southLatitude))</code>,
with <code>R = 6371007.180918475 m</code> and latitudes in radians: <code>sum</code> is <code>sum(a * v)</code> in
value times square meters, <code>mean</code> is <code>sum(a * v) / sum(a)</code>, and the optional <code>weightSum</code> column is
the valid area of each zone. <code>cellCount</code>, <code>validCount</code>, <code>minimum</code>, and <code>maximum</code> are unweighted
in both modes. Optional <code>sampleVariance</code> and <code>standardDeviation</code> are unbiased two-pass
estimates with the <code>GPUZonalStatistics</code> convention: <code>sum (v - mean)^2 / (n - 1)</code>, or with cell areas
as reliability weights <code>sum a (v - m)^2 / (V1 - V2 / V1)</code> (<code>numpy.cov(v, aweights=a, ddof=1)</code>).
For a zone where the sample divisor risks cancellation or the squared weights fall outside the
normal range, the GPU uses the scaled sum of distinct weight products <code>2 * sum(i&#x3C;j, a[i]*a[j]) / V1</code>.
With <code>'sorted'</code>, the geographic sample statistics share one zone ordering across the moment passes
and reuse it for flagged zones. With <code>'atomic'</code>, only flagged zones scan cell blocks for matching
positive weights and combine their partials in a fixed tree. The cell-block partial buffer is capped
at 4 MiB and by the device binding limit. The construction-time <code>estimatedCommandNodeCount</code>
includes the commands for the gated path. With ordinary divisors in every zone, the pair-reduction
dispatches do no work. Variance and standard deviation add passes over the cells. In uniform mode the divisor
is <code>n - 1</code> (sample form): two cells with values 1 and 3 give a standard deviation of 1.414. ArcGIS Zonal Statistics,
rasterstats and <code>GPURasterCellStatistics</code> divide by <code>n</code> (1 for the same cells); multiply a variance
by <code>(n - 1) / n</code> <strong>only for equal weights</strong> to convert. For reliability weights the
factor is <code>1 - sum(w²) / sum(w)²</code>. Apply either conversion only when the sample variance
is defined (positive sample divisor). For a singleton, sample variance is NaN but population
variance is zero: <code>NaN * 0</code> does not recover it. An empty zone has no population variance.
<code>weightSum</code> gives only <code>sum(w)</code>, so it cannot supply
this factor alone. For values <code>[1, 3]</code>, weights <code>[1, 3]</code>, the weighted mean is 2.5,
weighted squared deviations total 3, sample variance is 2, and population variance is 0.75:
the correct factor is 0.375, while the count-only factor incorrectly gives 1.
The fractional distribution sibling exposes <code>squaredWeightSum</code> and <code>populationVariance</code>.
Whole-cell zonal statistics also writes an optional <code>output.populationVariance</code> destination,
as shown below. Both sample <code>sampleVariance</code> and <code>populationVariance</code> have squared band-value units;
<code>standardDeviation</code> has band-value units. For an empty zone, both variance outputs are NaN;
for one positive-weight value, population variance is zero and sample variance is undefined (NaN).</p>
<p><code>cellCount</code> counts assigned cells and <code>validCount</code> counts cells with accepted values.
<code>weightSum</code> has mode-dependent units:
in uniform mode it is a count of valid cells, and in geographic mode it is valid area in
square meters. Two valid 2 m by 2 m cells therefore give uniform <code>weightSum = 2</code>, not 8.
Geographic <code>sum</code> is value times area; uniform <code>sum</code> is a sum of values. Fractional geographic area instead uses the absolute affine determinant
in degrees squared times WGS84 longitude/latitude meters-per-degree scales at the row center.
For a <code>.001°</code> square the fractional/whole-cell area ratio is about <code>0.995530</code> at 0° and
<code>1.008584</code> at 80°. Full fractional coverage therefore need not equal whole-cell geographic area.
Explicit fractional <code>cellAreas</code> defines caller-declared area units; totals for density/intensive
quantities multiply values by those units, while extensive totals multiply only by coverage.</p>
<p>Polygon-derived zones are feature rows: retain row zero with <code>zoneCapacity: featureCount</code>
and omit <code>ignoredZone</code>. Use <code>ignoredZone: 0</code> only for a source whose zero means background.
Pass rasterizer <code>producerOverflow</code> and allocate/read <code>output.status.incomplete</code>; a nonzero
word suppresses aggregates. A clean overflow word without the producer evidence is insufficient.
For cost-plus-polygon composition, include cost nonconvergence as well as polygon loss:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterZonalStatistics, makeGPURasterBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zones</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costIterationLimitReached</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> publishZoneStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  populationVariance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zone-incomplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zone-means'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: featureCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populationVarianceStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zone-population-variances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: featureCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incomplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> incompleteStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mean</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> meanStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populationVariance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> populationVarianceStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterZonalStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, zones, zoneCapacity: featureCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  producerOverflow: polygonOverflow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  incompleteSources: [costIterationLimitReached],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">makeGPURasterBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(costs, grid),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {mean, populationVariance, status: {incomplete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Await this submission's output.status.incomplete before reading either result column.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> incompleteStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(incompleteBytes.buffer, incompleteBytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (incompleteWords[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> meanStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> populationVarianceBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> populationVarianceStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  publishZoneStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mean: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(meanBytes.buffer, meanBytes.byteOffset, featureCount),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    populationVariance: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      populationVarianceBytes.buffer, populationVarianceBytes.byteOffset, featureCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">else</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  publishZoneStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Hide both columns for incomplete input.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Finish these reads before submitting another frame that writes the same buffers.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Release compiled and caller-owned buffers when this graph is no longer needed.</span></span></code></pre>
<p>Each input flag is one uint32 loss word. <code>producerOverflow</code> and <code>incompleteSources</code> are ORed;
any nonzero source writes <code>output.status.incomplete = 1</code> and suppresses primary results (NaN
floats and <code>0xffffffff</code> integers). Check this combined loss word before publishing zone values,
including empty/unreachable zones. Complete unreachable costs and unfinished costs can both
have no usable values, so the aggregates alone cannot establish completeness.
When supplying producer loss flags, request <code>output.status.incomplete</code> as above.
If using <code>converged</code> instead, first convert it to a loss flag (<code>converged == 0</code>).</p>
<p>Alternatively, combine the flags with a single <code>GPUMask</code> OR node and pass its result as
<code>producerOverflow</code> to a reducer with <code>output.status.incomplete</code>. This retains the same combined
loss check for consumers that accept one status word:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUMask} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> costIterationLimitReached</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteInput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cost-zone-loss'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'or'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  inputs: [costIterationLimitReached, polygonOverflow], output: incompleteInput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Use producerOverflow: incompleteInput instead of the two separate reducer inputs above.</span></span></code></pre>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPURasterZonalStatistics */}</p>
<p><a href="/luma-contributors/fn/raster-zonal-statistics">View Raster zonal statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-zonal-statistics">View Raster zonal statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-zonal-statistics">View Raster zonal statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-zonal-statistics">View Raster zonal statistics (graph)</a></p>
<p>{/* parameters: GPURasterZonalStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterzonalstatistics-parameters"><code>GPURasterZonalStatistics</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterZonalStatistics</code>.</p>
<ul>
<li>Packer: <code>getGPURasterZonalStatisticsParameterValues(grid)</code>, writes <code>GPU_RASTER_ZONAL_STATISTICS_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterzonaldistribution"><code>GPURasterZonalDistribution</code></h2>
<p>Import <code>GPURasterZonalDistribution</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it
with <code>graph.add(new GPURasterZonalDistribution(props))</code>. Supply a shared <code>grid</code>, a packed uint32
<code>zones</code> view and a buffer- or texture-backed <code>values</code> band. Both inputs follow the grid's affine
and row-major cell order. Whole cells contribute equal weight. Zone IDs in <code>[0, zoneCapacity)</code>
index the output rows directly. Convert sparse IDs to dense rows upstream. Use
<a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">GPURasterFractionalZonalDistribution</a> for coverage-weighted
quantiles.</p>
<p>The optional packed uint32 <code>parameters</code> view holds the single ignored zone ID, defaulting to
<code>0xffffffff</code> when the view is omitted. <code>getGPURasterZonalDistributionParameterValues(ignoredZone)</code>
packs the word for replay. The GPU reports any other out-of-range ID through <code>output.status.overflow</code>
when supplied. Band validity and raw no-data values exclude samples before calibration, and
nonfinite calibrated samples are excluded. For majority, integer class codes must remain distinct
as calibrated float32 values.</p>
<p>Supply at least one of <code>output.histogram</code>, <code>output.median</code> and <code>output.majority</code>. Use distinct
storage for the inputs and output destinations. The graph rewrites the destinations on each
submission and performs no readback.</p>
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
<td><code>histogram</code></td>
<td><code>uint32</code></td>
<td><code>zoneCapacity * binCount</code> counts in zone-major order at <code>zone * binCount + bin</code>.</td>
</tr>
<tr>
<td><code>median</code></td>
<td><code>float32</code></td>
<td>Middle rank for odd counts and midpoint of the two middle values for even counts.</td>
</tr>
<tr>
<td><code>majority</code></td>
<td><code>float32</code></td>
<td>Most frequent calibrated value. The smallest value wins a tie, and signed zeros publish as positive zero.</td>
</tr>
<tr>
<td><code>validCount</code></td>
<td><code>uint32</code></td>
<td>Accepted samples per zone, including samples beyond the histogram edges.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One per zone with an accepted sample and no supplied upstream loss.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td><code>uint32</code></td>
<td>One when all requested outputs are complete. Empty zones are allowed.</td>
</tr>
<tr>
<td><code>status.overflow</code></td>
<td><code>uint32</code></td>
<td>One when any zone ID other than the ignored ID falls outside the dense range.</td>
</tr>
<tr>
<td><code>status.invalidInput</code></td>
<td><code>uint32</code></td>
<td>One when the histogram edges are nonfinite or fail to increase strictly. Required with a histogram.</td>
</tr>
<tr>
<td><code>status.inputIncomplete</code></td>
<td><code>uint32</code></td>
<td>One when any supplied producer loss flag is nonzero. Required with producer loss inputs.</td>
</tr>
</tbody>
</table>
<p>Each per-zone statistic, count or validity view has <code>zoneCapacity</code> rows. Each supplied status view
has one row. Empty zones publish NaN for median and majority and zero counts and validity. An
even-sample midpoint or intermediate in the subnormal range may flush to zero in WGSL.</p>
<p>For a histogram, supply a packed float32 <code>histogramEdges</code> view with <code>binCount + 1</code> entries and
<code>output.status.invalidInput</code>. Each bin includes its left edge. Only the final bin includes its
right edge. Values beyond the outer edges enter no bin. Edges are validated on the GPU on each
submission. Invalid edges write <code>0xffffffff</code> throughout the histogram while median and majority
remain available for zones with accepted samples.</p>
<p>Optional <code>producerOverflow</code> and <code>incompleteSources</code> carry one-row uint32 flags from upstream
producers. A nonzero flag makes the input incomplete. In that case median and majority publish NaN,
validity publishes zero, and histogram and accepted counts publish <code>0xffffffff</code>. An out-of-range
zone ID or invalid histogram edges also clears <code>status.complete</code> when supplied.</p>
<p>The portable limits are 33,554,432 cells and histogram words, and 33,554,431 zone rows and bins.
The edge list and zone boundary list each need one extra word. Device storage binding, allocation
and raster conversion dispatch limits may be lower. Majority uses grouped statistics within its device
capacity and a segmented reduction when the grouped route is unavailable. The segmented route
is qualified up to 16,776,960 zones at the core WebGPU dispatch limits. Larger majority workloads
need smaller zone batches to stay within the uint32 invocation budget.</p>
<p>{/* lens:GPURasterZonalDistribution */}</p>
<p>{/* parameters: GPURasterZonalDistribution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterzonaldistribution-parameters"><code>GPURasterZonalDistribution</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterZonalDistribution</code>.</p>
<ul>
<li>Packer: <code>getGPURasterZonalDistributionParameterValues(ignoredZone?)</code>, writes <code>GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.
<ul>
<li><code>ignoredZone</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterblockcompressedstatistics"><code>GPURasterBlockCompressedStatistics</code></h2>
<p>Import <code>GPURasterBlockCompressedStatistics</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it to the command graph with <code>graph.add(new GPURasterBlockCompressedStatistics(props))</code>.
Supply the original <code>grid</code> and the <code>compressed</code> and <code>maximumError</code> views from the same
<a href="/luma-contributors/docs/api/gpu-raster/operations#gpurasterblockcodec"><code>GPURasterBlockCodec</code></a> encode. Supply distinct caller-owned
output views. The contributor writes only the result prefix of each view.</p>
<table>
<thead>
<tr>
<th>Mode</th>
<th>Input and row count</th>
<th>Result</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'zonal'</code></td>
<td><code>zoneOffsets.length - 1</code> rows. Each adjacent offset pair selects a half-open range of packed row-major <code>cellIndices</code>.</td>
<td>Decoded minimum, maximum, arithmetic mean and valid count. Out-of-grid indices and NoData cells are skipped. Repeated indices count repeatedly. Reversed or out-of-range offset pairs invalidate the row.</td>
</tr>
<tr>
<td><code>'focal'</code></td>
<td>One row per raster cell. <code>radius</code> is an integer from 0 to 8.</td>
<td>The same summaries over a square window clipped to the grid. For a tile interior, supply a halo of <code>radius</code> cells and retain the core outputs in the original raster order.</td>
</tr>
<tr>
<td><code>'bilinear'</code></td>
<td>One row per packed <code>float32x2</code> planar position.</td>
<td>Interpolation on the center lattice using the full grid affine. Area pixel centers use a half-cell shift. Point pixel extents reach half a cell past the outermost centers. Taps clamp to the edge inside the closed footprint. Outside or nonfinite positions, or a NoData tap with positive weight, invalidate the row.</td>
</tr>
</tbody>
</table>
<p>Summary modes write <code>output.minimum</code>, <code>output.maximum</code>, <code>output.mean</code> and <code>output.maximumError</code>
as float32 and <code>output.validCount</code> and <code>output.validity</code> as uint32. Bilinear writes float32
<code>output.values</code> and <code>output.maximumError</code> and uint32 <code>output.validity</code>. Undefined rows write NaN
for float outputs and zero for integer outputs. Optional <code>output.status.approximation</code> is a
separate one-row uint32 set to one each submission.</p>
<p>The direct sampler reads the same decoded cell bits as full codec decode. Comparison with
dense operators also needs the same edge and NoData rules and an allowance for float32 roundoff.</p>
<p><code>output.maximumError</code> is the largest codec bound among the contributing cells. If each source
cell lies within that bound of its decoded value, the exact minimum and maximum remain within the
same bound. Arithmetic means and bilinear values have nonnegative weights that sum to one, so the
same bound applies when validity, footprints and weights agree. Float32 accumulation,
interpolation and affine inversion contribute separate roundoff. Means merge a power-of-two
scale, sum and correction in fixed order and divide at publication. Near a footprint edge,
coordinate rounding can affect which taps contribute.</p>
<p>For bilinear replay, write the eight words from
<code>getGPURasterBlockCompressedStatisticsParameterValues(grid, spatialContext?)</code> into a float32
<code>GPUParameterBuffer</code> and pass the view as <code>parameters</code>. The words hold relative origin X and Y,
the affine column X, row X, column Y and row Y coefficients, the packed determinant and one
reserved word. Omit <code>parameters</code> to use the affine captured at construction. Keep dimensions,
pixel interpretation and spatial context fixed on replay. Positions must already be planar in the
grid's coordinate frame, with origin rebasing when the context calls for it. Declared grid and
point-frame CRS identities must agree. Packing bounds the absolute world deltas and inverse
affine numerator magnitudes by <code>2^127</code> over the grid footprint.</p>
<p>The grid supports up to 1,073,741,823 cells. Memberships, zones and query positions each have a
16,777,216 cap, as does each bilinear grid axis. Device binding and allocation limits can be
lower. The zonal hierarchy stores 28 bytes per complete 16-membership leaf and each complete-pair
parent, fewer than twice the leaf count overall, plus 28 bytes of staging per zone. A range query
decodes at most 30 edge memberships and reads up to two summaries per level. Focal reads up to
289 cells per output. Bilinear reads up to four taps. All routes decode on demand from ordinary
GPU storage buffers.</p>
<h3 id="gpurasterblockcompressedstatisticsoperation"><code>GPURasterBlockCompressedStatisticsOperation</code></h3>
<p>For a <code>GPUGraph</code>, connect the named block words and errors produced by
<code>GPURasterBlockCodecOperation</code> to <code>GPURasterBlockCompressedStatisticsOperation</code>. Zonal mode
requires <code>zoneCount</code> result rows and <code>zoneCount + 1</code> offsets. Bilinear requires exactly
<code>pointCount</code> positions. Focal derives its output length from the grid. Each graph value resolves
to one packed chunk.</p>
<p>{/* lens:GPURasterBlockCompressedStatistics */}</p>
<p>{/* parameters: GPURasterBlockCompressedStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterblockcompressedstatistics-parameters"><code>GPURasterBlockCompressedStatistics</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterBlockCompressedStatistics</code>.</p>
<ul>
<li>Packer: <code>getGPURasterBlockCompressedStatisticsParameterValues(grid, spatialContext?)</code>, writes <code>GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>spatialContext</code> (<code>GPUSpatialContext</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpudistancefield"><code>GPUDistanceField</code></h2>
<p>Turns a seed mask into the exact Euclidean distance in metres from every cell to its nearest seed.</p>
<p><a href="/luma-contributors/fn/distance-field">View Distance field (result)</a></p>
<p>Euclidean distance transform and nearest-seed allocation (Voronoi zones) on a raster grid, from
seed points snapped to cells, a labeled seed raster, or both. <code>distances</code> holds the grid distance
from each cell center to the nearest seed cell center (<code>+Infinity</code> when unreached), <code>allocation</code>
the nearest seed's ID, and <code>nearestCells</code> its cell; ties break on the smallest seed ID. A
per-frame <code>maximumDistance</code> clears cells beyond the distance to the seed found and fills an optional <code>withinDistance</code> mask, and an
optional <code>r32float</code> texture receives a copy of <code>distances</code>. Cell sizes may differ in x and y.
The texture can be requested without allocation or nearest-cell outputs. For a unit-spaced
three-cell row with the only seed in its middle cell, both distance outputs are <code>[1,0,1]</code>;
the texture's values are distances, not seed IDs or cell indices.</p>
<p>Supply <code>seedPositions</code> with an optional <code>seedMask</code>, or supply <code>seedMask</code> alone. Include
<code>seedIds</code> or <code>seedCount</code> only when supplying <code>seedPositions</code>.</p>
<p>Seed-mask zero is background, whereas allocation ID zero is a valid seed ID.
<code>GPU_DISTANCE_FIELD_NONE</code> (<code>0xffffffff</code>) is the missing allocation sentinel. A labeled seed
word encodes ID + 1, so raw <code>0xffffffff</code> decodes to ID <code>0xfffffffe</code>. Convert a terrain peak mask
to a binary seed mask by <strong>equality to 1</strong>, never by nonzero: <code>0xffffffff</code> means undecided there.
Carry <code>candidateOverflow</code> through this conversion and suppress the downstream result if nonzero.
For zero-budget peaks on <code>[0, 1, 0]</code>, <code>[count, overflow, candidateOverflow]</code> is <code>[0, 0, 1]</code>.
Check both final capacity and candidate evidence before using compact peaks or streamlines.
Jump-flood cutoffs apply to the real seed found; a different nearer seed can still lie inside
that cutoff even when the approximation rejects the cell.</p>
<p>Distances use grid units (world units of the affine), so degree grids yield degree distances, not
meters; ground-meter conversion is a non-goal of <code>GPUDistanceField</code>—use <code>GPUCostDistance</code> with
<code>cellSizeMode: 'geographic' | 'web-mercator'</code> and unit friction for ground-meter distances.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUDistanceField, getGPUDistanceFieldParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedPositions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> seedMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'seedMask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> allocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'allocation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> withinDistance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDistanceField>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'withinDistance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'df-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDistanceField</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  seedPositions, seedCount, seedMask,  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// capacity is seedPositions.length</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {distances, allocation, withinDistance}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUDistanceFieldParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({maximumDistance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p><code>mode: 'exact'</code> (default) is the separable Felzenszwalb-Huttenlocher transform, banded as in the
Parallel Banding Algorithm (Cao et al. 2010): banded column scans find the nearest seed row, then
32-column band envelopes of those candidates merge pairwise in <code>ceil(log2(width / 32))</code> rounds and
a banded running maximum colors each row. Every pass runs about <code>width * height / 32</code> invocations
instead of one per row or column, and the result is bit-identical to the sequential envelope.
Candidates compare by exact integer squared offsets when the cell is square
and by f32 squared ground distance otherwise, so allocation matches a brute-force oracle exactly
on square cells. <code>'exact'</code> is exact on isotropic grids only: with unequal cell width and height the
f32 keys can misorder near-ties, and envelope crossings can be off by a cell. A correctly rounded square root keeps distances within 1 ULP of an f64 reference
(0 ULP when the cell size is a power of two). <code>mode: 'jump-flood'</code> is a cheaper preview for
dragging seeds: <code>ceil(log2(max(width, height)))</code> full-grid passes plus
<code>jumpFloodRefinementIterationCount</code> extra passes (exactly 0, 1, or 2; default 1). It always reports the distance to a real seed, so it can only overestimate; on random
256x256 scenes JFA+1 misallocated at most 0.009% of cells with errors up to 1.24 cells, and JFA+2
was exact in the measured scenes (not guaranteed).</p>
<p>A seed mask value <code>v</code> is the seed ID <code>v - 1</code>: write <code>1</code> for a plain mask or <code>label + 1</code> for
per-zone allocation. Seed point IDs default to the row index or come from <code>seedIds</code>. Rewriting
seeds, the count, the mask, or parameters never recompiles the graph. The grid origin and cell size
come from <code>grid</code> (axis-aligned, north-up or north-down), not from the settings.</p>
<p>For projected grids pass <code>localOrigin</code> (for example the raster corner) to
<code>getGPUDistanceFieldParameterValues</code> and upload <code>seedPositions</code> relative to it, so seeds near a
cell edge snap to the same cell as in float64. The grid origin stays absolute.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUDistanceField */}</p>
<p><a href="/luma-contributors/fn/distance-field">View Distance field (datum)</a></p>
<p><a href="/luma-contributors/fn/distance-field">View Distance field (formula)</a></p>
<p><a href="/luma-contributors/fn/distance-field">View Distance field (kernel)</a></p>
<p><a href="/luma-contributors/fn/distance-field">View Distance field (graph)</a></p>
<p>{/* parameters: GPUDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudistancefield-parameters"><code>GPUDistanceField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUDistanceField</code>.</p>
<ul>
<li>Packer: <code>getGPUDistanceFieldParameterValues(settings, grid)</code>, writes <code>GPU_DISTANCE_FIELD_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUDistanceFieldParameterValues</code>:</p>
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
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Cells farther than this ground distance from every seed get distance <code>+Infinity</code>, allocation <code>GPU_DISTANCE_FIELD_NONE</code>, and a <code>0</code> in the within-distance mask. Defaults to <code>Infinity</code>.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that seed positions are uploaded relative to. The packer subtracts it from the grid origin in float64, so seeds snap to cells from origin-relative float32 values. Defaults to <code>[0, 0]</code> (absolute seeds). Pass the raster or tile corner for projected grids: absolute float32 seeds and origins are quantized to 0.5 m at a UTM northing of 4.6e6 m, so seeds within that of a cell edge snap to the wrong cell; origin-relative ones keep about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuweightedvoronoifield"><code>GPUWeightedVoronoiField</code></h2>
<p><code>GPUWeightedVoronoiField</code> from <code>@luma-contributors/analysis/raster-analysis</code> assigns each enabled
raster cell to the seed with the lowest weighted planar distance. If computed scores tie, the
lowest input seed row wins. Seeds outside the raster are evaluated at their original positions.
Add the contributor with <code>graph.add(new GPUWeightedVoronoiField(props))</code>.</p>
<table>
<thead>
<tr>
<th><code>metric</code></th>
<th>Score at Euclidean distance <code>d</code> with seed weight <code>w</code></th>
<th>Weight units</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>additive</code> (default)</td>
<td><code>d - w</code></td>
<td>World units</td>
</tr>
<tr>
<td><code>multiplicative</code></td>
<td><code>d / w</code></td>
<td>Dimensionless</td>
</tr>
<tr>
<td><code>power</code></td>
<td><code>d² - w</code></td>
<td>Squared world units</td>
</tr>
</tbody>
</table>
<p>Pass packed <code>float32x2</code> <code>seedPositions</code> and one packed <code>float32</code> <code>seedWeights</code> value per seed.
Seed rows with nonfinite coordinates or coordinate magnitudes above 2⁴⁰ are ignored. Additive and
power weights can be signed and have a maximum magnitude of 2⁸⁰. Multiplicative weights can be
any positive finite float32, including subnormals. The multiplicative route compares scores by
significand and exponent before conversion to float32. A score that rounds to zero or infinity
retains its winning seed and validity. Additive norms below 2⁻¹²⁶ become zero before applying
the weight and can tie with coincident seeds. Subnormal additive scores can round or flush to zero.</p>
<p>Place the raster and seeds in the same projected planar frame. Area pixels sample at half-integer
pixel coordinates and point pixels at integer coordinates. The affine controls placement and row
order, including rotation and shear. Its linear part must remain invertible and retain its
orientation when packed to float32. The packed local axis and origin contributions must fit
within 2⁴⁰ per world coordinate. For large coordinates, pass <code>localOrigin</code> to the packer and
subtract the same origin from seed positions before rounding them to float32.</p>
<p>The optional packed <code>uint32</code> <code>mask</code> excludes zero-valued cells from allocation and counting.
Distances are straight-line scores across the plane, including across masked cells. Provide
separate caller-owned output views for <code>allocation</code> (<code>uint32</code>), <code>distances</code> (<code>float32</code>) and
<code>validity</code> (<code>uint32</code>), each with <code>grid.width * grid.height</code> rows. Missing cells contain
<code>GPU_WEIGHTED_VORONOI_NONE</code>, NaN and validity 0 respectively. <code>output.cellCount</code> has one <code>uint32</code>
row per seed, clears on every submission and includes zeros for seeds that win no cells.
<code>output.status.approximation</code> has one <code>uint32</code> row, with 0 for exact and 1 for jump flooding.</p>
<p><code>mode: 'exact'</code> is the default. Each 8 × 8 tile bounds its evaluated cell centers. A seed is
skipped only when its conservatively rounded lower score bound exceeds another seed's upper
bound for the entire tile. The allocation matches exhaustive evaluation with the same shader
scores. Near ties can differ from float64 evaluation. <code>mode: 'jump-flood'</code> starts at rounded,
clamped seed anchors and propagates one label per cell. It can miss disconnected regions or
seeds that lose at shared anchors, and it has no guaranteed error bound. The jump-flood affine
packer also requires inverse axis entries with magnitudes at most 2⁷⁰.</p>
<p>The grid supports up to 16,384 cells per side and 16,777,216 cells total. The seed table supports
1,024 rows. Exact mode permits at most 268,435,456 cell–seed pairs, and jump flooding uses at most
14 halving passes. Device binding limits also apply. Both modes pack ten parameter words. The
first six are the forward affine. The last four contain the inverse axes for jump flooding and
are zero in exact mode. Repack the affine with the chosen <code>mode</code> and rewrite seed and mask
contents between runs. Grid dimensions, pixel interpretation, metric, mode, seed count and
port layouts are fixed at construction.</p>
<p>{/* lens:GPUWeightedVoronoiField */}</p>
<p>{/* parameters: GPUWeightedVoronoiField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuweightedvoronoifield-parameters"><code>GPUWeightedVoronoiField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWeightedVoronoiField</code>.</p>
<ul>
<li>Packer: <code>getGPUWeightedVoronoiFieldParameterValues(settings, grid)</code>, writes <code>GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWeightedVoronoiFieldParameterValues</code>:</p>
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
<td>Offset subtracted in float64 from the raster world origin and seed positions.</td>
</tr>
<tr>
<td><code>mode</code> (optional)</td>
<td><code>GPUWeightedVoronoiFieldMode</code></td>
<td>Match the contributor's mode. Defaults to 'exact'.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpusigneddistancefield"><code>GPUSignedDistanceField</code></h2>
<p><code>GPUSignedDistanceField</code> from <code>@luma-contributors/analysis/raster-analysis</code> samples the Euclidean
distance to the nearest original polygon ring segment at each raster sample. Distances are
negative inside the even-odd fill, positive outside, and positive zero on a segment. Ring
orientation has no effect. Flatten shells, holes and disjoint polygon parts into one ring list.
Overlapping shells toggle coverage by parity, and their original edges still contribute to distance.</p>
<p>Supply packed <code>float32x2</code> vertices and <code>uint32</code> ring offsets. Start the offsets at zero, add an
offset after each ring, and end at the vertex count. Each ring has at least three vertices
and closes implicitly. An explicitly repeated closing vertex also works.</p>
<p>Pack the affine and optional <code>maximumDistance</code> with
<code>getGPUSignedDistanceFieldParameterValues(settings, grid)</code>. The clamp accepts zero, a positive
normal float32, or infinity (the default). Use the same <code>localOrigin</code> for the affine and vertices to
preserve precision at large world coordinates.
Area pixels sample at half-integer pixel coordinates and point pixels at integer coordinates.
The affine supports anisotropic spacing, rotation, shear and either row direction. Distances use
linear grid units in <code>uniform</code> mode. Project geographic geometry and its grid into a common
planar frame before computing ground distances. Replay validates the packed affine axes for
invertibility and evaluates mixed affine sums using integer significands. A mixed sum with a
product exponent span greater than 200 is uncertifiable.</p>
<p>Provide separate packed output buffers for <code>distances</code> (<code>float32</code>) and <code>validity</code> (<code>uint32</code>) with
<code>grid.width * grid.height</code> rows each, and one <code>uint32</code> row for <code>status.complete</code>. A usable distance
has validity 1, and <code>maximumDistance</code> clamps its magnitude while preserving its sign. Edges outside the
grid still contribute. Empty geometry with offsets <code>[0]</code> produces NaN distances and validity
zero with <code>complete = 1</code>. A malformed frame produces the same no-data values with
<code>complete = 0</code>. A numerically unresolved sample is no-data and also clears completeness.</p>
<p>The grid supports up to 4,194,304 cells and the polygon input up to 65,536 vertices. Coordinates
relative to <code>localOrigin</code> have a maximum magnitude of 2⁶⁰. Nonzero packed coordinates must
be normal float32 values. The distance search walks the ring-segment hierarchy nearest-first.
Parity skips complete rings in subtrees wholly to the right of the sample. When many edge boxes
overlap, a sample can traverse nearly the entire hierarchy.</p>
<p>Repack parameters or rewrite geometry between encodings with the same view layouts.
For another raster operator, borrow a distance band with
<code>makeGPURasterBand(output.distances, grid, {validity: output.validity})</code> using the affine from
the same encoding.</p>
<p>{/* lens:GPUSignedDistanceField */}</p>
<h3 id="gpusigneddistancefieldoperation"><code>GPUSignedDistanceFieldOperation</code></h3>
<p>For logical graphs, <code>GPUSignedDistanceFieldOperation</code> binds the packed parameters, vertices and
ring offsets by graph value name. Bind the distance surface, validity surface and
<code>status.complete</code> to separate output values. The wrapper lowers to <code>GPUSignedDistanceField</code>
with the same grid and output shapes.</p>
<p>{/* parameters: GPUSignedDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusigneddistancefield-parameters"><code>GPUSignedDistanceField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUSignedDistanceField</code>.</p>
<ul>
<li>Packer: <code>getGPUSignedDistanceFieldParameterValues(settings, grid)</code>, writes <code>GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterContextOptions['grid']</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSignedDistanceFieldParameterValues</code>:</p>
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
<td>-</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 world origin subtracted before georeference words are rounded to float32.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Distance clamp in grid units. Accepts zero, a positive normal float32, or Infinity (default).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpupolygonrasterization-and-gpurasterjoin"><code>GPUPolygonRasterization</code> and <code>GPURasterJoin</code></h2>
<p><code>GPUPolygonRasterization</code> scan-converts polygon features (the GeoArrow layout of
<code>GPUPointInPolygonJoin</code>: <code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>) into
a dense <code>uint32</code> zone raster on the GPU, plus optional boundary-cell flags. <code>GPURasterJoin</code> then
aggregates points by looking up their cell: O(1) per point, independent of polygon complexity.
The raster placement (origin, cell size, and row direction, north-up or north-down) comes from the
<code>grid</code>, packed by <code>getGPUPolygonRasterizationParameterValues(grid)</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUPolygonRasterizationParameterValues, GPUPolygonRasterization, GPURasterJoin} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'featureOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygonOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zones</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zones'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> boundary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'boundary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> crossingCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPolygonRasterization>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'crossingCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> points</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'points'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zoneCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> publishCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> countStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'join-counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: featureCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> countStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sums</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sums'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> boundaryCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'boundaryCounts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unassignedBoundaryCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'unassignedBoundaryCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outsideCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'outsideCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pointBoundaryMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterJoin>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pointBoundaryMask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteStorage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'join-incomplete'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incomplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> incompleteStorage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nextGrid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'raster-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUPolygonRasterizationParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(grid));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parametersView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPolygonRasterization</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, parameters: parametersView,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, featureOffsets, polygonOffsets, ringOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  crossingCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x3C;&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {zones, boundary, status: {overflow, crossingCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterJoin</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, parameters: parametersView, points, values, zones, boundary, zoneCount: featureCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  producerOverflow: overflow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {counts, sums, boundaryCounts, unassignedBoundaryCount, outsideCount, pointBoundaryMask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {incomplete}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUPolygonRasterizationParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(nextGrid)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> incompleteStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> incompleteWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(incompleteBytes.buffer, incompleteBytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (incompleteWords[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  publishCounts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Incomplete: hide counts and assignments rather than showing an empty join.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">else</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> countBytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> countStorage.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  publishCounts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(countBytes.buffer, countBytes.byteOffset, featureCount));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Release compiled and caller-owned buffers when this graph is no longer needed.</span></span></code></pre>
<p><strong>Longitude/latitude polygons — rasterization.</strong> Pass <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}</code> for linear edges in degrees; omitted contexts remain planar.
The resolved context is exposed as <code>spatialContext</code>. Great-circle metrics and great-circle edges
are rejected. Prepare polygons crossing ±180 or enclosing a pole with
<code>GPULonLatPolygonPreparation</code>. Rasterization uses longitude copies shifted by -360, 0, and +360
degrees, selected on the GPU from the per-frame grid extent, so a split Fiji polygon covers both
sides of a 170..190-degree grid. Crossings outside the grid remain clamped to its border to preserve
fill parity. Grids inside [-180, 180] retain their existing output. A grid straddling ±180 can count
each edge twice; size <code>crossingCapacity</code> accordingly and inspect <code>status.crossingCount</code>.
Empty rings contribute no crossings.</p>
<p><strong>Longitude/latitude polygons — raster join.</strong> <code>GPURasterJoin</code> accepts and exposes the same optional
<code>spatialContext</code>, with linear edges and metric <code>'none'</code>. Give the rasterization and join the same
context. The join consumes caller-provided <code>zones</code> and <code>boundary</code>; it does not rasterize polygons
itself or shift point coordinates. Points must use the grid's longitude branch. Prepare crossing
or pole rings with <code>GPULonLatPolygonPreparation</code> before producing the zone raster; rasterization's
±180 seam handling supplies the shifted polygon copies.</p>
<h4 id="gpupolygonrasterization"><code>GPUPolygonRasterization</code></h4>
<p>Scan-converts polygon rings into a zone raster whose cells hold the feature covering their centre.</p>
<p><code>intersectionCoordinates: 'world'</code> is the default. For projected grids, choose
<code>intersectionCoordinates: 'raster-local'</code> to interpolate crossings relative to the grid origin
and retain the half-cell displacement. Raster-local grids allow at most 2²³ cells per axis.
Both modes check the saturated crossing count before emission and report insufficient crossing
capacity in <code>output.status.overflow</code>.</p>
<p><a href="/luma-contributors/fn/polygon-rasterization">View Polygon rasterization (result)</a></p>
<p>{/* parameters: GPUPolygonRasterization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpupolygonrasterization-parameters"><code>GPUPolygonRasterization</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUPolygonRasterization</code>.</p>
<ul>
<li>Packer: <code>getGPUPolygonRasterizationParameterValues(grid)</code>, writes <code>GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid: axis-aligned; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUPolygonRasterization */}</p>
<p><a href="/luma-contributors/fn/polygon-rasterization">View Polygon rasterization (datum)</a></p>
<p><a href="/luma-contributors/fn/polygon-rasterization">View Polygon rasterization (kernel)</a></p>
<p><a href="/luma-contributors/fn/polygon-rasterization">View Polygon rasterization (graph)</a></p>
<h4 id="gpurasterjoin"><code>GPURasterJoin</code></h4>
<p>Assigns each point the zone stored in its raster cell, counting points per zone in O(1) per point.</p>
<p><a href="/luma-contributors/fn/raster-join">View Raster join (result)</a></p>
<p>The stored recording predates the <code>joinIncomplete</code> certificate. Its assignment colours do not
certify current output; the scenario and its result/datum views need recapture from the current
producer before using them as completeness evidence.</p>
<p>{/* parameters: GPURasterJoin generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterjoin-parameters"><code>GPURasterJoin</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterJoin</code>.</p>
<ul>
<li>Packer: <code>getGPUPolygonRasterizationParameterValues(grid)</code>, writes <code>GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid: axis-aligned; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPURasterJoin */}</p>
<p><a href="/luma-contributors/fn/raster-join">View Raster join (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-join">View Raster join (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-join">View Raster join (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-join">View Raster join (graph)</a></p>
<h2 id="gpupolygonattributeburn"><code>GPUPolygonAttributeBurn</code></h2>
<p>Burn one packed float32 attribute per original feature row onto a declared raster grid. Add the
contributor with <code>graph.add(burn)</code> and pass <code>burn.band</code> and <code>burn.grid</code> to the next stage. The
band borrows the caller-owned <code>output.values</code> and <code>output.validity</code> views. Both have exactly
<code>grid.width * grid.height</code> rows in the grid's affine order. Supply one packed uint32 row each
for <code>output.status.complete</code> and <code>output.status.candidateOverflow</code>. An optional packed uint32
<code>mask</code> has one word per attribute row. Zero marks an excluded feature.</p>
<ul>
<li><code>source: {overlapPolicy: 'lowest-feature-row', rasterization}</code> takes the zone raster and crossing
overflow from an upstream <code>GPUPolygonRasterization</code> for the same grid. It gathers the winning
feature row once. A masked or nonfinite winner leaves the cell invalid. A non-sentinel zone
outside the attribute column, nonzero upstream overflow or a supplied upstream completeness
certificate other than 1 withholds the entire band.</li>
<li><code>source: {overlapPolicy: 'maximum', polygons, parameters, crossingCapacity}</code> takes packed
float32x2 positions and terminal uint32 feature, polygon and ring offsets in original feature
order. A stable GPU sort ranks polygons by the numeric attribute and places missing values last.
Prefix scans repack the polygons, then the rasterizer picks the highest-ranked covering polygon.
The maximum considers every covering polygon with a finite, unmasked attribute. Ties, including
signed zeros, use the lowest original feature row. Publication gathers the original value bits.</li>
</ul>
<p>Both routes use cell-center coverage with even-odd holes and left/bottom-inclusive,
right/top-exclusive edges. Invalid cells store +0 with validity 0. An eligible zero has validity 1.
An incomplete submission clears both planes and sets <code>complete = 0</code>. Crossing overflow also sets
<code>candidateOverflow = 1</code>. Nonfinite positions, invalid packed placement and malformed terminal or
nonmonotone offsets withhold a maximum burn. An empty maximum tile with valid placement and offsets
is complete, with every cell invalid.</p>
<p>Maximum uses raster-local crossings. It needs an axis-aligned grid, positive x step, nonzero y step,
and at most 2²³ cells on either axis. Keep placement parameters consistent with the declared grid.
The crossing capacity is an integer from 2 through 2³¹, subject to device storage limits on each
packed binding. Longitude/latitude follows the polygon rasterizer's linear-edge, metric-none
contract and requires prepared geometry at the antimeridian or poles. Grid metadata and the
borrowed band satisfy the public <code>GPURaster</code> contract.</p>
<p>The maximum route uses scratch proportional to cells, geometry rows and crossing capacity. It uses
the published <code>GPUSort</code>, <code>GPUScan</code>, <code>GPUUint32Gather</code> and <code>GPUGather</code>. The sort and scan repack
geometry for the same center-coverage rule, with no cell-by-feature matrix. The fractional
coverage operation measures area intersections, while the dense zone plane retains one winner.
The contributor has no internal readback. The in-repo oracle enumerates overlapping rectangles and
holes with the documented boundary rule. The off-boundary comparison procedure follows
<a href="https://gdal.org/en/stable/programs/gdal_rasterize.html">GDAL rasterize</a>.</p>
<p>{/* lens:GPUPolygonAttributeBurn */}</p>
<p>{/* parameters: GPUPolygonAttributeBurn generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupolygonattributeburn-parameters"><code>GPUPolygonAttributeBurn</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUPolygonAttributeBurn</code>.</p>
<ul>
<li>Packer: <code>getGPUPolygonRasterizationParameterValues(grid)</code>, writes <code>GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>source.parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid: axis-aligned; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterreclassify-gpuweightedoverlay-and-local-raster-operations"><code>GPURasterReclassify</code>, <code>GPUWeightedOverlay</code>, and local raster operations</h2>
<p>Per-cell map algebra over float32 rasters or plain columns, with every table, weight, threshold,
and operation code in a per-frame parameter view, so sliders never recompile. Rasters are packed
row-major float32; NaN is always nodata, and an optional finite <code>noDataValue</code> sentinel is
compared exactly. The sentinel marks raster cells only: a per-frame constant operand that equals it is a
value, so <code>GPURasterConditional</code> with <code>noDataValue: 0</code> and <code>constantB: 0</code> writes 0 where the condition
fails, and <code>GPURasterArithmetic</code> <code>maximum(a, 0)</code> with <code>noDataValue: 0</code> is defined wherever <code>a</code> is. Stacks are band-sequential: layer <code>i</code> occupies rows <code>[i * cellCount, (i + 1) * cellCount)</code>.</p>
<p><code>GPURasterReclassify.values</code> and <code>GPURasterConditional.conditionValues</code>, <code>a</code>, and <code>b</code> also accept
published <code>GPURasterBand</code> inputs. Supply <code>grid</code> when any input is a band. Buffer bands may be
float32, uint32 or sint32; texture bands use the published scalar/channel storage contract.
The published raster conversion resolves native no-data and band validity before applying scale
and offset. Non-finite band samples are missing. Legacy float views keep the NaN/sentinel rules
above, including infinity handling. The contributor-level <code>noDataValue</code> applies only to legacy
views; each band owns its native sentinel. In a conditional, only the chosen operand must be valid,
and an invalid condition always produces NaN. An additional reclassify <code>mask</code> still filters cells.
Band storage and validity may have padding after the grid; only the grid prefix is read. Reclassify
uses the grid cell count by default for a band and can classify a smaller <code>rowCount</code> prefix.
Band metadata and grid dimensions are compile-time; input contents and masks can change each frame.</p>
<p><code>GPURasterCellStatistics.stack</code> and <code>GPUWeightedOverlay.stack</code> also accept an ordered array of
published bands: <code>stack: [elevationBand, moistureBand, ...]</code>. Supply exactly <code>layerCount</code> bands and
<code>grid</code> with exactly <code>cellCount</code> cells; every band must already occupy that complete grid. Buffer
and texture storage and native scalar formats can be mixed. Each band's validity, native nodata,
scale and offset are resolved independently. The top-level <code>noDataValue</code> applies only to the legacy
packed stack, so a calibrated band value equal to it stays valid. The existing <code>mask</code>, nodata
policy, minimum valid count, frequency tie rules and remapping operate on calibrated observations.</p>
<p>Band arrays are converted and packed on the GPU into one float32 stack, so the analytical kernels
keep one input binding even at 64 statistics layers or 16 overlay layers. The extra stack occupies
<code>4 * cellCount * layerCount</code> bytes, plus published band-conversion scratch. Its binding must fit
the device's storage limit; reduce the grid or layer count if construction of the command nodes
rejects it. <code>estimatedCommandNodeCount</code> bounds conversion, packing and analysis nodes and is
checked at construction. Compiled graphs own the scratch; these contributors need no <code>destroy()</code>.
Legacy packed stacks retain their existing path and results.</p>
<p>Band metadata is validated at construction. Calibration and non-NaN float sentinels must round to
finite float32; integer sentinels must be integers within the native uint32 or sint32 range.
Textures must select one 2D mip, one array layer and one sample, preserve the declared band scalar
format, and select an existing channel. Validity must belong to the same graph as the band storage.</p>
<ul>
<li><code>GPURasterReclassify</code> maps values through <code>n</code> ascending per-frame breaks: the class is the number
of breaks <code>&#x3C;= value</code> (left-closed <code>[b[k - 1], b[k])</code>, default) or <code>&#x3C; value</code> (right-closed), found
by binary search. Outputs: <code>classes</code> (<code>0xffffffff</code> for nodata), <code>reclassified</code>
(<code>classValues[class]</code>), and deterministic <code>classCounts</code> (integer atomics).
<code>closed</code> accepts only <code>'left'</code> (default) or <code>'right'</code>; unknown values reject in the packer.
The compact float32 parameter <code>breakCount</code> must be a nonnegative uint32-domain integer that
is exactly representable in float32: all integers through <code>2^24 = 16,777,216</code> qualify, but
<code>16,777,217</code> does not (some larger even counts do). For an exact larger count, supply the
one-word uint32 <code>activeBreakCount</code> input, which overrides the float header; pack <code>breakCount: 0</code>.
Each submission packs that exact count and current closure into an internal two-word view.
The active count is clamped to <code>breaks.length</code>; it is distinct from allocated class capacity
<code>breaks.length + 1</code> and from published class IDs <code>0..activeCount</code> (or <code>0xffffffff</code> for nodata).
<code>classValues</code> and <code>classCounts</code>, when requested, need the full allocated class capacity.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterReclassify, getGPURasterReclassifyParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Compact route: three active breaks, exactly representable, default left closure.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compactParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPURasterReclassifyParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({breakCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Exact-count route: breaks must have at least breakCount allocated rows.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> breakCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 16_777_217</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> breaks</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'classify'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> activeBreakCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'classify-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterReclassifyParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({breakCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, closed: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'left'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">activeBreakCount.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(breakCount));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterReclassify</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, breaks, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  activeBreakCount: activeBreakCount.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output: {classes}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Both packers accept <code>'ignore'</code> and <code>'propagate'</code>. Cell statistics defaults to <code>'ignore'</code> and uses
the valid layers. Weighted overlay defaults to <code>'propagate'</code>, which invalidates a cell if any
participating layer is missing.</p>
<ul>
<li><code>GPUWeightedOverlay</code> (suitability) scores up to 16 layers: each value is remapped linearly from
<code>[inputMinimum, inputMaximum]</code> to <code>[0, 1]</code> (clamped, optionally inverted) or through a per-layer break
table, then <code>score = sum(weight * remapped)</code> in fixed layer order. A NaN table value marks a
restricted class (ArcGIS "Restricted"). Options: normalize by the sum of absolute weights,
nodata <code>'propagate'</code> or <code>'ignore'</code>. <code>scoreRange</code> is the exact min/max of the defined scores
(order-preserving integer atomics) and <code>validity</code> flags the defined scores. An optional <code>mask</code>
input (nonzero keeps the cell) marks whole cells nodata.
Layer <code>mode</code> accepts <code>'linear'</code> (default) or <code>'table'</code>; table interval <code>closed</code> accepts <code>'left'</code>
(default, number of breaks <code>&#x3C;= value</code>) or <code>'right'</code> (number of breaks <code>&#x3C; value</code>). Unknown mode,
closure or policy strings reject even when that option is inactive. Packing a table layer with
<code>{hasTables: false}</code> rejects; provide tables or select linear mode.
Active linear ramps require finite float32 endpoints that retain the requested endpoint order.
Unequal endpoints such as <code>[99.999999, 100.000001]</code> that both encode as 100 reject rather than
silently becoming a step. Their reciprocal scale must be finite and normal in float32
(<code>abs(scale) >= 2^-126</code>); use table mode for a wider domain. Deliberately equal endpoints encode
a step: score 1 for <code>value >= inputMinimum</code>, else 0, before optional inversion.
Table mode ignores retained linear endpoint/scale settings, so those ramp constraints do not
apply there. The packer validates the entire candidate before publication: a failed pack leaves
the previous target intact, including when a later layer rejects.</li>
<li><code>GPURasterCellStatistics</code> (ArcGIS "Cell Statistics") reduces up to 64 layers per cell:
minimum, maximum, range, sum, mean, population standard deviation (divisor <code>n</code>, centred second
pass; <code>GPURasterZonalStatistics</code> uses <code>n - 1</code> for uniform sample variance, or
<code>sum(w) - sum(w²)/sum(w)</code> for geographic reliability weights),
majority, minority (ties pick the smallest value), variety, and <code>validCount</code>. Frequencies are an
<code>O(layerCount^2)</code> scan per cell using equality after float32 calibration. Every integer in
<code>[-2^24, 2^24]</code> is exactly representable; adjacent integers outside that range can merge,
including labels preserved by a preceding native integer warp. For example, 16,777,216 and
16,777,217 compare equal after conversion to float32. An optional <code>mask</code> input (nonzero keeps the cell)
marks the whole cell nodata: float outputs NaN, <code>variety</code> and <code>validCount</code> 0.</li>
<li><code>GPURasterConditional</code> is <code>where(condition, a, b)</code>: a <code>uint32</code> mask, or a float raster compared
per frame (<code>&#x3C;</code>, <code>&#x3C;=</code>, <code>></code>, <code>>=</code>, <code>==</code>, <code>!=</code>, inclusive <code>between</code>); <code>a</code> and <code>b</code> are rasters or
per-frame constants. The optional condition result is <code>output.conditionResult</code> (<code>1</code> where the condition holds, else
<code>0</code>; it is a condition flag, not a no-data flag).</li>
<li><code>GPURasterArithmetic</code> evaluates <code>op(a * scaleA + offsetA, b * scaleB + offsetB)</code> with a per-frame
operation: add, subtract, multiply, divide, minimum, maximum, power, absolute difference,
normalized difference (NDVI), or a unary absolute/square root/log/exp/floor/ceil/round
(half to even) on <code>a</code>, then an optional clamp (<code>clampMinimum</code>, <code>clampMaximum</code>). Domain errors give NaN.
An optional <code>mask</code> input (nonzero keeps the cell) marks a cell nodata: the result is NaN.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUWeightedOverlayParameterLength, GPUWeightedOverlay, getGPUWeightedOverlayParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stack</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'stack'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cellCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cellCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> remapBreaks</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'remapBreaks'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> remapValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'remapValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> score</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'score'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> scoreRange</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUWeightedOverlay>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'scoreRange'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overlayParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overlay'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUWeightedOverlayParameterLength</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUWeightedOverlay</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  stack, layerCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCount: width </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> height,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: overlayParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  remapBreaks, remapValues, maximumBreakCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional per-layer tables</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {score, scoreRange}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">overlayParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUWeightedOverlayParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  layers: [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {weight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputMinimum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputMaximum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, invert: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// slope: flatter is better</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {weight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'table'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, breakCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},            </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// land cover classes</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {weight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputMinimum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputMaximum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}            </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// distance to roads</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  normalizeWeights: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<p>Every contributor is one invocation per cell reading inputs in fixed order, so results are
deterministic per device. Backends may contract <code>a * b + c</code> into an FMA (Metal does), so scores
and scaled operands can differ from an unfused CPU evaluation by a few roundings; reclassify,
conditional, extremes, sums, frequencies, and counts match a CPU oracle bit for bit.</p>
<h4 id="gpurasterarithmetic"><code>GPURasterArithmetic</code></h4>
<p>Operands <code>a</code> and <code>b</code> accept published buffer or texture raster bands alongside legacy float32
views. Supply <code>grid</code> for a band; validity and the native sentinel are applied before band calibration.
The operation's per-frame scale and offset then apply to those calibrated values. The top-level
<code>noDataValue</code> applies only to legacy operands. An absent <code>b</code> still uses <code>constantB</code>, including when
that constant equals the legacy sentinel. All band metadata is compile-time; buffer contents and
validity are borrowed and reread on every encoding.</p>
<p>Scales two rasters and combines them per cell; here near-infrared reflectance after the fire minus before it.</p>
<p><a href="/luma-contributors/fn/raster-arithmetic">View Raster arithmetic (result)</a></p>
<p><code>getGPURasterArithmeticParameterValues</code> throws for an unsupported <code>operation</code> before writing to the destination array.</p>
<p>{/* parameters: GPURasterArithmetic generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterarithmetic-parameters"><code>GPURasterArithmetic</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterArithmetic</code>.</p>
<ul>
<li>Packer: <code>getGPURasterArithmeticParameterValues(settings)</code>, writes <code>GPU_RASTER_ARITHMETIC_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterArithmeticParameterValues</code>:</p>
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
<td><code>operation</code></td>
<td><code>GPURasterBinaryOperation | GPURasterUnaryOperation</code></td>
<td>Operation applied to the scaled operands.</td>
</tr>
<tr>
<td><code>scaleA</code> (optional)</td>
<td><code>number</code></td>
<td><code>a' = a * scaleA + offsetA</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>offsetA</code> (optional)</td>
<td><code>number</code></td>
<td>Defaults to 0.</td>
</tr>
<tr>
<td><code>scaleB</code> (optional)</td>
<td><code>number</code></td>
<td><code>b' = b * scaleB + offsetB</code>. Defaults to 1.</td>
</tr>
<tr>
<td><code>offsetB</code> (optional)</td>
<td><code>number</code></td>
<td>Defaults to 0.</td>
</tr>
<tr>
<td><code>constantB</code> (optional)</td>
<td><code>number</code></td>
<td><code>b</code> when no <code>b</code> view is bound. Defaults to 0.</td>
</tr>
<tr>
<td><code>clampMinimum</code> (optional)</td>
<td><code>number</code></td>
<td>Optional output clamp lower bound. Defaults to <code>-Infinity</code>.</td>
</tr>
<tr>
<td><code>clampMaximum</code> (optional)</td>
<td><code>number</code></td>
<td>Optional output clamp upper bound. Defaults to <code>+Infinity</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPURasterArithmetic */}</p>
<p><a href="/luma-contributors/fn/raster-arithmetic">View Raster arithmetic (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-arithmetic">View Raster arithmetic (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-arithmetic">View Raster arithmetic (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-arithmetic">View Raster arithmetic (graph)</a></p>
<h4 id="gpurastercellstatistics"><code>GPURasterCellStatistics</code></h4>
<p>Reduces a stack of aligned rasters to one statistic per cell; here the mean of near-infrared before and after.</p>
<p><a href="/luma-contributors/fn/cell-statistics">View Cell statistics (result)</a></p>
<p>{/* parameters: GPURasterCellStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurastercellstatistics-parameters"><code>GPURasterCellStatistics</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterCellStatistics</code>.</p>
<ul>
<li>Packer: <code>getGPURasterCellStatisticsParameterValues(settings?)</code>, writes <code>GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterCellStatisticsParameterValues</code>:</p>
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
<td><code>noDataPolicy</code> (optional)</td>
<td><code>'propagate' | 'ignore'</code></td>
<td><code>'ignore'</code> (default, ArcGIS "DATA"): statistics use the valid layers of each cell. <code>'propagate'</code>: any nodata layer makes the cell nodata.</td>
</tr>
<tr>
<td><code>minimumValidCount</code> (optional)</td>
<td><code>number</code></td>
<td>Cells with fewer valid layers are nodata. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPURasterCellStatistics */}</p>
<p><a href="/luma-contributors/fn/cell-statistics">View Cell statistics (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-statistics">View Cell statistics (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-statistics">View Cell statistics (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-statistics">View Cell statistics (graph)</a></p>
<h4 id="gpurasterconditional"><code>GPURasterConditional</code></h4>
<p>Chooses one of two values per cell by comparing a raster with a threshold; here friction from built-up land.</p>
<p><a href="/luma-contributors/fn/raster-conditional">View Raster conditional (result)</a></p>
<p><code>getGPURasterConditionalParameterValues</code> throws for an unsupported <code>comparison</code> before writing to the destination array.</p>
<p>{/* parameters: GPURasterConditional generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterconditional-parameters"><code>GPURasterConditional</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterConditional</code>.</p>
<ul>
<li>Packer: <code>getGPURasterConditionalParameterValues(settings?)</code>, writes <code>GPU_RASTER_CONDITIONAL_PARAMETER_LENGTH</code> (8) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterConditionalParameterValues</code>:</p>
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
<td><code>comparison</code> (optional)</td>
<td><code>GPURasterComparison</code></td>
<td>Comparison of <code>conditionValues</code> against <code>threshold</code>. Ignored with a <code>mask</code>. Defaults to <code>'>'</code>.</td>
</tr>
<tr>
<td><code>threshold</code> (optional)</td>
<td><code>number</code></td>
<td>Threshold, or the inclusive lower bound for <code>'between'</code>. Defaults to 0.</td>
</tr>
<tr>
<td><code>upperThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive upper bound for <code>'between'</code>. Defaults to <code>threshold</code>.</td>
</tr>
<tr>
<td><code>constantA</code> (optional)</td>
<td><code>number</code></td>
<td>Value used where the condition holds when no <code>a</code> view is bound. Defaults to 1.</td>
</tr>
<tr>
<td><code>constantB</code> (optional)</td>
<td><code>number</code></td>
<td>Value used where the condition fails when no <code>b</code> view is bound. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPURasterConditional */}</p>
<p><a href="/luma-contributors/fn/raster-conditional">View Raster conditional (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-conditional">View Raster conditional (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-conditional">View Raster conditional (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-conditional">View Raster conditional (graph)</a></p>
<h4 id="gpurasterreclassify"><code>GPURasterReclassify</code></h4>
<p>Maps raster values through ascending breaks to class values; here land cover codes to suitability ranks.</p>
<p><a href="/luma-contributors/fn/raster-reclassify">View Reclassify (result)</a></p>
<p>{/* parameters: GPURasterReclassify generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterreclassify-parameters"><code>GPURasterReclassify</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterReclassify</code>.</p>
<ul>
<li>Packer: <code>getGPURasterReclassifyParameterValues(settings)</code>, writes <code>GPU_RASTER_RECLASSIFY_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterReclassifyParameterValues</code>:</p>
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
<td><code>breakCount</code></td>
<td><code>number</code></td>
<td>Number of active ascending breaks, at most the contributor's <code>maximumBreakCount</code>.</td>
</tr>
<tr>
<td><code>closed</code> (optional)</td>
<td><code>'left' | 'right'</code></td>
<td>Which side of each interval is closed. <code>'left'</code> (default) gives intervals <code>[b[k - 1], b[k])</code>, so the class is the number of breaks <code>&#x3C;= value</code>; <code>'right'</code> gives <code>(b[k - 1], b[k]]</code>, so the class is the number of breaks <code>&#x3C; value</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPURasterReclassify */}</p>
<p><a href="/luma-contributors/fn/raster-reclassify">View Reclassify (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-reclassify">View Reclassify (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-reclassify">View Reclassify (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-reclassify">View Reclassify (graph)</a></p>
<h4 id="gpuweightedoverlay"><code>GPUWeightedOverlay</code></h4>
<p>Scores each cell as a weighted sum of remapped layers; here land cover and elevation suitability.</p>
<p><a href="/luma-contributors/fn/weighted-overlay">View Weighted overlay (result)</a></p>
<p>{/* parameters: GPUWeightedOverlay generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuweightedoverlay-parameters"><code>GPUWeightedOverlay</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUWeightedOverlay</code>.</p>
<ul>
<li>Packer: <code>getGPUWeightedOverlayParameterValues(settings, target?, options?)</code>, writes <code>getGPUWeightedOverlayParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>target</code> (<code>Float32Array</code>): Optional destination of at least <code>getGPUWeightedOverlayParameterLength(layers)</code>.</li>
<li><code>options</code> (<code>{hasTables?: boolean}</code>): <code>hasTables: false</code> declares that the overlay was built without remap tables, so a <code>'table'</code> layer throws here instead of scoring NaN (nodata) on every cell. Defaults to true.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUWeightedOverlayParameterValues</code>:</p>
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
<td><code>layers</code></td>
<td><code>readonly GPUWeightedOverlayLayerSettings[]</code></td>
<td>One record per input layer, in stack order.</td>
</tr>
<tr>
<td><code>normalizeWeights</code> (optional)</td>
<td><code>boolean</code></td>
<td>Divide the weighted sum by the sum of absolute weights of the contributing layers.</td>
</tr>
<tr>
<td><code>noDataPolicy</code> (optional)</td>
<td><code>'propagate' | 'ignore'</code></td>
<td><code>'propagate'</code> (default): a nodata input makes the cell nodata. <code>'ignore'</code>: nodata layers are skipped (and excluded from weight normalization); a cell with no valid layer is nodata.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUWeightedOverlay */}</p>
<p><a href="/luma-contributors/fn/weighted-overlay">View Weighted overlay (datum)</a></p>
<p><a href="/luma-contributors/fn/weighted-overlay">View Weighted overlay (formula)</a></p>
<p><a href="/luma-contributors/fn/weighted-overlay">View Weighted overlay (kernel)</a></p>
<p><a href="/luma-contributors/fn/weighted-overlay">View Weighted overlay (graph)</a></p>
<h2 id="gpurasterstretch"><code>GPURasterStretch</code></h2>
<p>Optional output.validCount carries the exact uint32 valid population. The legacy float32 statistics
row remains rounded above 2^24.</p>
<p>Rescales a raster to 0–1 between its smallest and largest valid values, with optional percentile, equalize, gamma and sigmoid.</p>
<p><a href="/luma-contributors/fn/contrast-stretch">View Contrast stretch (result)</a></p>
<p>Contrast stretches and colormap lookups for a float32 raster, computed on the GPU every frame with
no readback: a linear min/max stretch, a percentile stretch (for example 2%/98%), and histogram
equalization, with optional display gamma (<code>t^(1/gamma)</code>, so <code>gamma > 1</code> brightens, as in rio-color
and GIMP levels) and sigmoidal contrast (normalized so 0 and 1 are fixed). GDAL has no gamma; its
<code>-exponent e</code> (<code>gdal_translate</code>, VRT) is <code>t^e</code>, so it equals <code>gamma: 1 / e</code>. Outputs (any subset): per-cell <code>stretched</code> values in <code>[0, 1]</code>, packed rgba8 <code>colors</code>
(<code>r | g &#x3C;&#x3C; 8 | b &#x3C;&#x3C; 16 | a &#x3C;&#x3C; 24</code>) through a per-frame <code>palette</code> (nearest or linear), a <code>lut</code> of
<code>lutSize</code> normalized values with optional <code>lutColors</code>, the <code>histogram</code>, and an 8-row <code>statistics</code>
row <code>[domainMinimum, domainMaximum, lo, hi, validCount, binWidth, 0, 0]</code> (<code>GPU_RASTER_STRETCH_STATISTICS_INDEX</code>).</p>
<p><code>values</code> accepts a published <code>GPURasterBand</code> as well as a legacy float view. Band validity,
native no-data and calibration are resolved through the published raster primitives before both
statistics and application. Band samples must be finite; legacy infinities retain their documented
clamping behavior. <code>noDataValue</code> applies only to legacy views. <code>mask</code> remains an additional cell
filter, while <code>regionMask</code> filters statistics only. Only the grid prefix of padded band views is
used; band metadata is compile-time and band contents/validity are per-frame. Construction validates
the same band metadata limits as reclassify and conditional above.</p>
<p>Statistics (exact min/max, a <code>binCount</code> histogram, its CDF) come from the valid, finite cells inside a
per-frame window <code>[column0, row0, column1, row1)</code> and an optional per-frame <code>regionMask</code>; the apply
step always covers every cell. A viewport mask (for example from <code>GPURegionMask</code>) gives QGIS-style
"stretch to visible extent" per frame. Percentile settings are percentages in <code>[0,100]</code>, not fractions:</p>
<table>
<thead>
<tr>
<th>Fraction used in other APIs</th>
<th>Stretch percentage</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>.95</code></td>
<td><code>95</code></td>
</tr>
<tr>
<td><code>[.02, .98]</code></td>
<td><code>[2, 98]</code></td>
</tr>
</tbody>
</table>
<p><code>getGPURasterStretchParameterValues({percentiles: [2, 98]})</code> packs <code>[.02, .98]</code>
into its two percentile slots (within float32 rounding). The domain is <code>'auto'</code> (exact min/max) or an explicit
<code>[min, max]</code>. Percentile bounds use the rank rule of the published <code>GPURasterGlobalPercentile</code>: the bin
that holds order statistic <code>floor((N - 1) * p)</code> of the <code>N</code> counted cells, reported at its centre, so they
are within half a <code>binWidth</code> of that order statistic; with an automatic domain <code>p = 0</code> and <code>p = 1</code> are the
exact minimum and maximum. (Ten values 0, 10, ..., 90 at <code>p = 0.98</code> give 80.02; NumPy's default linear
rule gives 88.2.) Equalization uses the rule of the published <code>GPURasterContrast</code> and OpenCV
<code>equalizeHist</code>, <code>(cdf[bin] - cdfFirst) / (total - cdfFirst)</code> with <code>cdfFirst</code> the cumulative count of the
first occupied bin: it depends only on ranks, so the smallest value maps to 0, the largest to 1 and three
equally frequent values map to 0, 0.5 and 1. NaN, the applicable no-data sentinel, and cells
rejected by band validity or <code>mask</code> are nodata (<code>stretched</code> NaN, <code>colors</code> 0). A constant raster (<code>lo == hi</code>) maps values below to 0,
equal to 0.5, above to 1; with an automatic domain and no included cell, <code>statistics</code> is NaN and
<code>validCount</code> 0.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterStretch, getGPURasterStretchParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stretchParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> viewportMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'regionMask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> palette</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'palette'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> colors</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'colors'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lut</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lut'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> histogram</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'histogram'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statistics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterStretch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'statistics'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stretch</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterStretch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, grid, noDataValue: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9999</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  binCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, lutSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// topology</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: stretchParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  regionMask: viewportMask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, contents per frame</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  palette, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32 rgba8, contents per frame</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {colors, lut, histogram, statistics}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(stretch);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">stretchParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterStretchParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'percentile'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, percentiles: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">98</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], gamma: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sigmoidContrast: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, paletteInterpolation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'linear'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<p>Pipeline: order-preserving integer min/max keys, integer-atomic histogram, <code>GPUScan</code> CDF, finalize,
lookup table, apply; every step is deterministic. Mode, domain, percentiles, window, gamma,
sigmoid, palette interpolation, mask, and palette contents never recompile.</p>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPURasterStretch */}</p>
<p><a href="/luma-contributors/fn/contrast-stretch">View Contrast stretch (datum)</a></p>
<p><a href="/luma-contributors/fn/contrast-stretch">View Contrast stretch (formula)</a></p>
<p><a href="/luma-contributors/fn/contrast-stretch">View Contrast stretch (kernel)</a></p>
<p><a href="/luma-contributors/fn/contrast-stretch">View Contrast stretch (graph)</a></p>
<p>{/* parameters: GPURasterStretch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterstretch-parameters"><code>GPURasterStretch</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterStretch</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStretchParameterValues(settings?)</code>, writes <code>GPU_RASTER_STRETCH_PARAMETER_LENGTH</code> (16) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStretchParameterValues</code>:</p>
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
<td><code>window</code> (optional)</td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Statistics window <code>[column0, row0, column1, row1)</code> in cells; clamped to the raster. Defaults to the whole raster. Only statistics (min/max, histogram) use it: the apply step runs on all cells.</td>
</tr>
<tr>
<td><code>domain</code> (optional)</td>
<td><code>readonly [number, number] | 'auto'</code></td>
<td><code>'auto'</code> (default) takes the exact minimum and maximum of the included valid cells, or an explicit <code>[min, max]</code> with <code>min &#x3C;= max</code>. Cells outside an explicit domain are not counted in the histogram and clamp to 0 or 1 when applied.</td>
</tr>
<tr>
<td><code>mode</code> (optional)</td>
<td><code>GPURasterStretchMode</code></td>
<td><code>'linear'</code> (default) maps the domain to <code>[0, 1]</code>. <code>'percentile'</code> maps the <code>percentiles</code> of the histogram, each taken as the centre of the bin that holds order statistic <code>floor((N - 1) * p)</code> (the rule of the published <code>GPURasterGlobalPercentile</code>). <code>'equalize'</code> maps through the histogram CDF as <code>(cdf[bin] - cdfFirst) / (total - cdfFirst)</code> (the rule of the published <code>GPURasterContrast</code>).</td>
</tr>
<tr>
<td><code>percentiles</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Percentile mode: <code>[low, high]</code> in percent, <code>0 &#x3C;= low &#x3C;= high &#x3C;= 100</code>. Defaults to <code>[2, 98]</code>.</td>
</tr>
<tr>
<td><code>gamma</code> (optional)</td>
<td><code>number</code></td>
<td>Display gamma: applies <code>t' = t ** (1 / gamma)</code> after the mode, as rio-color and GIMP levels do, so <code>gamma > 1</code> brightens and <code>gamma &#x3C; 1</code> darkens. Finite and positive, defaults to 1. GDAL has no gamma; its <code>-exponent e</code> (<code>gdal_translate</code>, VRT) is <code>t ** e</code>, so it equals <code>gamma: 1 / e</code>.</td>
</tr>
<tr>
<td><code>sigmoidContrast</code> (optional)</td>
<td><code>number</code></td>
<td>Sigmoidal contrast (rio-color / ImageMagick style) applied after gamma, normalised so 0 maps to 0 and 1 to 1. Zero or undefined disables it; otherwise <code>(0, 80]</code>.</td>
</tr>
<tr>
<td><code>sigmoidMidpoint</code> (optional)</td>
<td><code>number</code></td>
<td>Sigmoid midpoint in <code>(0, 1)</code>. Defaults to 0.5.</td>
</tr>
<tr>
<td><code>paletteInterpolation</code> (optional)</td>
<td><code>'linear' | 'nearest'</code></td>
<td>Palette lookup: <code>'nearest'</code> (default) or <code>'linear'</code> channel interpolation.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuscalarfieldpersistence"><code>GPUScalarFieldPersistence</code></h2>
<p><code>GPUScalarFieldPersistence</code> from <code>@luma-contributors/analysis/raster-analysis</code> computes
zero-dimensional persistence on a raster. Use <code>'sublevel'</code> (the default) to track minima
as regions grow upward, or <code>'superlevel'</code> to track maxima as regions grow downward. When
regions merge, the elder rule pairs the younger birth with the merge cell. Each connected
valid island has one essential birth.</p>
<p>Pass <code>grid</code>, a buffer- or texture-backed <code>scalarField</code>, and a one-row <code>float32</code> parameters
view. Pack the cutoff with <code>getGPUScalarFieldPersistenceParameterValues(persistenceThreshold)</code>
and write it before submission. The cutoff defaults to zero in the packer. Connectivity
defaults to four edge neighbors. Set <code>connectivity: 8</code> to include diagonals. Distances and
the affine do not enter the topology. Missing and nonfinite samples are barriers. Equal
calibrated float32 values, including signed zeros, activate in row-major cell order.
Calibration and persistence subtraction follow the device's float32 handling of subnormals.</p>
<table>
<thead>
<tr>
<th>Caller-owned view</th>
<th>Format and length</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.pairs.ids</code></td>
<td><code>uint32</code>, pair capacity</td>
<td>Birth cell IDs in ascending row-major order.</td>
</tr>
<tr>
<td><code>output.pairs.deathCells</code></td>
<td><code>uint32</code>, pair capacity</td>
<td>Merge cell ID, or <code>0xffffffff</code> for an essential birth.</td>
</tr>
<tr>
<td><code>output.pairs.values</code></td>
<td><code>float32x2</code>, pair capacity</td>
<td>Calibrated birth and death values. Essential deaths use <code>+Infinity</code> for sublevel or <code>-Infinity</code> for superlevel.</td>
</tr>
<tr>
<td><code>output.labels</code></td>
<td><code>uint32</code>, one row per cell</td>
<td>Retained birth cell ID, or <code>0xffffffff</code> for a missing cell.</td>
</tr>
<tr>
<td><code>output.pairs.status</code></td>
<td>Four one-row <code>uint32</code> views</td>
<td><code>count</code>, <code>requiredCount</code>, <code>overflow</code>, and <code>complete</code>.</td>
</tr>
</tbody>
</table>
<p>Finite pairs whose float32 persistence is strictly below the cutoff are canceled. A pair
with persistence equal to the cutoff is retained. Zero keeps all births, including
zero-persistence pairs. Essential births and differences larger than the largest finite
float32 survive every usable cutoff.</p>
<p>Retained births seed a rooted minimum spanning forest over raster adjacencies. An edge
enters at the later endpoint's activation rank. Ties use the row-major source cell, followed
by east, southwest, south, and southeast, skipping diagonals for four-connectivity. An edge
can join two regions when at most one contains a retained birth. Every labeled cell can reach
its birth along cells with the same label.</p>
<p>Only pair rows below <code>count</code> are live. <code>requiredCount</code> is the exact filtered pair count.
<code>overflow</code> is one when that count exceeds capacity. A pair capacity of zero still reports
the required count and produces the same labels. Empty pair columns may share backing
storage. <code>complete</code> is one when the cutoff is usable, the label forest converged, and
the pair list fits. An invalid cutoff written directly to the GPU view produces zero pairs,
missing labels, and <code>complete = 0</code>.</p>
<p>The grid and pair capacity are each limited to 262,144 rows, subject to the device's storage
binding limit. Add the contributor with <code>graph.add(contributor)</code>. The band contents and
cutoff can change between submissions. Grid and band metadata, view layouts, capacity,
connectivity, and filtration are fixed at construction.</p>
<p>{/* lens:GPUScalarFieldPersistence */}</p>
<h3 id="gpuscalarfieldpersistenceoperation"><code>GPUScalarFieldPersistenceOperation</code></h3>
<p>Use the graph operation form for a buffer-backed band. Pass logical graph value names for
the band storage, optional validity, packed cutoff, and every output. The operation declares
one label per grid cell, three pair columns of <code>pairCapacity</code> rows each, and four scalar
status views. Its filtration, connectivity, and replay semantics match the contributor.</p>
<p>{/* parameters: GPUScalarFieldPersistence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuscalarfieldpersistence-parameters"><code>GPUScalarFieldPersistence</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUScalarFieldPersistence</code>.</p>
<ul>
<li>Packer: <code>getGPUScalarFieldPersistenceParameterValues(persistenceThreshold?)</code>, writes <code>GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li><code>persistenceThreshold</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpusegmentationtopologycleanup"><code>GPUSegmentationTopologyCleanup</code></h2>
<p>Import <code>GPUSegmentationTopologyCleanup</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPUSegmentationTopologyCleanup(props))</code>. Pass a buffer-backed
<code>float32</code> probability band with identity calibration and optional validity and nodata. Supply
packed <code>uint32</code> class and instance proposals in the native row order of a grid with a finite,
invertible affine. Samples at or above the probability threshold require class IDs in
[1, 0xfffffffe] and instance IDs in [1, instanceCount]. Below the threshold, proposal values
are ignored. Unusable probabilities,
nodata samples, zero validity and malformed foreground proposals become missing cells.</p>
<p>Pack <code>[probabilityThreshold, persistenceThreshold]</code> with
<code>getGPUSegmentationTopologyCleanupParameterValues</code> and write it to a <code>GPUParameterBuffer</code>.
Thresholds default to 0.5 and 0. Probabilities and thresholds accept signed zero and positive
normal float32 values up to 1. Subnormal samples become missing, and subnormal thresholds
are invalid. The band and proposal contents and the packed thresholds can change between
submissions. The affine, band metadata, view layouts, rule table and budget are fixed at
construction. Outputs retain the input affine and row order.</p>
<p>At the inclusive probability cut, four-neighbor foreground components use superlevel H0
persistence. Finite lifetimes strictly below the persistence threshold remove components.
Each <code>forbiddenAdjacencies</code> record has a unique nonempty <code>name</code> and a unique unordered pair
of foreground IDs, <code>firstClass</code> and <code>secondClass</code>. The lower-probability side of each forbidden
four-edge contact becomes background. Ties clear the later row-major cell. Contacts use the
same label snapshot. Each instance then keeps its largest four-connected piece, breaking
size ties by the earliest row-major root.</p>
<p>The pruned mask defines the background cut. Demoted foreground cells enter at the greatest
supported level below the probability threshold, or at the negative minimum normal float32
at a zero cut. The background uses eight-neighbor sublevel H0 persistence and a one-cell
exterior halo. Holes touching missing data are preserved. Each four-connected piece of an
eligible short-lived hole inherits both labels from its earliest surviving four-edge donor
whose class is compatible along the whole piece boundary. A piece without a compatible
donor remains background and clears <code>complete</code>.</p>
<p>Pass caller-owned <code>uint32</code> <code>output.classes</code>, <code>output.instanceIds</code> and <code>output.validity</code> views
with one row per cell. Both label planes use 0 for background and 0xffffffff for missing.
Validity is one for usable cells, including valid background. Status fields are one-row
<code>uint32</code> views in <code>output.status</code>.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Greatest executed round count among the four component solvers.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when the component solvers converge. A hole without a compatible donor can still clear <code>complete</code>.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a component solver exhausts its round budget.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when all stages complete and every eligible hole piece is repaired.</td>
</tr>
</tbody>
</table>
<p>If foreground persistence or the foreground solve is incomplete, the original cut feeds
adjacency and instance cleanup. Instance solver exhaustion leaves the adjacency result.
Incomplete background or repair stages retain the pruned mask. Invalid packed parameters
publish missing labels and zero validity and status. Logically disjoint output views can
share a buffer across separate dispatches. Co-bound outputs require disjoint aligned binding
ranges.</p>
<p>Use one raster per operation. The bound <code>(width + 2) * (height + 2) &#x3C;= 262144</code> includes the
halo. <code>instanceCount</code> ranges from one through the unpadded cell count, at most 32 named
adjacency pairs are supported, and <code>maximumIterations</code> ranges from 1 through 64 with a
default of 32. The device must support WebGPU, eight storage bindings, a 256-thread
linear workgroup, and the grid's storage and dispatch requirements.</p>
<p>{/* lens:GPUSegmentationTopologyCleanup */}</p>
<h3 id="gpusegmentationtopologycleanupoperation"><code>GPUSegmentationTopologyCleanupOperation</code></h3>
<p>Use logical graph value names for probability storage, optional validity, both label
proposals, packed thresholds and every destination. The operation declares one class,
instance and validity row per cell and four one-row status views. It uses the same rules,
limits and replay semantics as the contributor.</p>
<p>{/* parameters: GPUSegmentationTopologyCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusegmentationtopologycleanup-parameters"><code>GPUSegmentationTopologyCleanup</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUSegmentationTopologyCleanup</code>.</p>
<ul>
<li>Packer: <code>getGPUSegmentationTopologyCleanupParameterValues(probabilityThreshold?, persistenceThreshold?)</code>, writes <code>GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>probabilityThreshold</code> (<code>unknown</code>)</li>
<li><code>persistenceThreshold</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gputiledsegmentationtopologycleanup"><code>GPUTiledSegmentationTopologyCleanup</code></h2>
<p>Import <code>GPUTiledSegmentationTopologyCleanup</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPUTiledSegmentationTopologyCleanup(props))</code>. Run
<code>GPUSegmentationTopologyCleanup</code> on each disjoint, halo-free tile core. Pass its three output
planes and four status words in <code>tiles[].cleanup</code>, with <code>pixelBounds</code> in half-open global pixel
coordinates. Supply the common <code>grid</code>, a packed, identity-calibrated <code>float32</code> <code>probability</code> band
with optional nodata and validity, and the packed two-word <code>parameters</code> view. Probability samples
and cutoffs use signed zero or normal float32 values in [0, 1]. Graph declaration leaves submission
and readback to the caller.</p>
<p>With multiple tiles, missing observations and coverage gaps are barriers. The adapter recomputes
four-connected components within each tile instance after masking missing or malformed samples.
One instance can contain several classes. If a local solve exhausts the budget, eligible cells
enter the seam solver as singleton labels and <code>complete</code> clears.</p>
<p>Every tile in a multi-tile submission supplies one packed <code>uint32</code> <code>seamEvidence.values</code> word per
cell in core row order. Use one common <code>seamEvidence.kind</code> across the submission. For
<code>neighbor-mask</code>, a cell's <code>GPU_TILE_SEAM_NEIGHBOR_BITS.east</code> or <code>.south</code> bit approves the next
cell in that direction. Approve a pair only when it represents the same instance. For
<code>watershed-equivalence</code>, two equal global basin keys approve the border pair. Key zero is valid
and <code>0xffffffff</code> means there is no evidence. Both modes require a shared four-edge border and
valid foreground of the same class on both sides. Tile-local instance IDs are scoped to their
own tiles.</p>
<p>The global pass retains original probabilities consistent with the tile masks. For other usable
samples it selects the nearest supported float32 on the correct side of the cutoff. At a zero
cutoff the multi-tile pass uses the smallest positive normal float32 so background is
representable. The global cleanup evaluates persistence, forbidden contacts, instance connectivity
and hole repair after local decisions. Prior local removals and fills can change the result
relative to cleanup of the original monolithic proposals.</p>
<p>Supply caller-owned packed <code>uint32</code> <code>output.classes</code>, <code>output.instanceIds</code> and <code>output.validity</code>
views with one row per global cell, in input affine order. Background uses zero and missing labels
use <code>0xffffffff</code> with validity zero. A surviving multi-tile instance ID is one plus its reconciled
minimum global row-major cell index. A repaired hole takes the donor's instance ID. A single tile
copies its in-core planes and all four status words exactly. Locations outside that core are missing.</p>
<p>Each status view is a packed one-row <code>uint32</code>. In the multi-tile path <code>iterationCount</code> is the
largest round count across stages, <code>converged</code> requires every solve to converge, and
<code>iterationLimitReached</code> records exhaustion in any stage. <code>complete</code> requires complete tile
certificates, reconciliation and global cleanup. Incomplete stages still publish their available
outputs.</p>
<p>Use 1–256 tile cores on a grid with <code>(width + 2) * (height + 2) &#x3C;= 262144</code>, including the
persistence halo. Supply at most 32 named forbidden adjacency pairs and <code>maximumIterations</code> from
1 to 64 (default 32) for each solve in the adapter. The layout and budget together must fit
the 32,768-command graph limit. Multi-tile execution needs eight WebGPU storage bindings, support
for 256-thread linear workgroups, and enough device storage and dispatch capacity. The grid, core
bounds, evidence mode, layouts, band metadata, forbidden pairs and round budget are fixed at
construction. View contents can change between submissions.</p>
<p>{/* lens:GPUTiledSegmentationTopologyCleanup */}</p>
<p>{/* parameters: GPUTiledSegmentationTopologyCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gputiledsegmentationtopologycleanup-parameters"><code>GPUTiledSegmentationTopologyCleanup</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTiledSegmentationTopologyCleanup</code>.</p>
<ul>
<li>Packer: <code>getGPUSegmentationTopologyCleanupParameterValues(probabilityThreshold?, persistenceThreshold?)</code>, writes <code>GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>probabilityThreshold</code> (<code>unknown</code>)</li>
<li><code>persistenceThreshold</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuvolumeisosurface"><code>GPUVolumeIsosurface</code></h2>
<p>Import <code>GPUVolumeIsosurface</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it with
<code>graph.add(new GPUVolumeIsosurface(props))</code>. Supply packed <code>float32</code> scalar samples and
optional packed <code>uint32</code> sample validity, where zero marks missing data. Sample <code>(x, y, z)</code>
uses row <code>x + nx * (y + ny * z)</code> and sits at <code>origin + spacing * (x, y, z)</code>. Origin
locates the first sample in local Cartesian coordinates. Each axis requires at least two
samples and positive normal float32 spacing. The volume may hold up to 8,388,608 samples.</p>
<p>Extraction considers cubes with eight finite, valid samples. Samples equal to the isovalue
belong to the greater side. Grid-edge crossings use linear interpolation with an exact
weighted numerator and a range-scaled division, which preserves small coordinates when
large terms cancel. Crossings round to the nearest float32 value, with ties to even, and
stay between the representable source-edge endpoints. Adjacent cubes share each grid-edge
vertex ID. Grid-edge normals use interpolated finite differences. Private fan normals use
the analytic trilinear gradient at the fan vertex. Both point toward increasing field and
normalize with a common exponent after correcting each component for axis spacing. A zero
gradient uses the increasing-field direction along the crossing axis. A private fan vertex
uses the contour's first crossing edge for this fallback.</p>
<p>The asymptotic face decider compares the products of opposite corners after subtracting the
isovalue. It uses a range-scaled float32 filter for clearly separated products and an exact
signed integer sum of six expanded float32 products near a tie. The A–C connection in
canonical face order wins an exact tie. This gives incident cubes the same face segments
with opposite winding. The default <code>topology: 'face-decider'</code> mode fills each cube contour
independently. When every boundary fan would add a diagonal on a cube face, it bisects the
trilinear field from the contour centroid toward an opposite-sign corner to locate a private
fan vertex to float32 precision. Volume boundaries and missing samples can leave open edges.
Iso-equal corners and float32 position collapse can yield degenerate triangles.</p>
<p>The exact face fallback, GPU affine bounds and coordinates, and edge-crossing numerators and
midpoint comparisons accumulate products in signed 19-word integers in units of <code>2^-298</code>.
The shared exact float32 product routine accepts an integer factor for grid-index terms.
The isosurface operation converts accumulator values to scaled magnitudes for interpolation
and uses exact comparisons with adjacent float32 midpoints before clamping the result to
the source edge.</p>
<p>Pass caller-owned <code>float32x3</code> positions and normals, <code>uint32x3</code> indexed triangles and
<code>uint32</code> source cube rows. The positions and triangles view lengths set independent
capacities. The normals and source rows must match their corresponding capacities. Each
geometry view is capped at 11,184,810 rows and by the device storage binding limit.
Two GPU prefix scans give the exact required totals.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Live triangle and source row count. The prefix ends at triangle capacity or at the first triangle with an unavailable vertex.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Exact number of triangles before truncation.</td>
</tr>
<tr>
<td><code>vertexCount</code></td>
<td>Live position and normal count, clamped to vertex capacity.</td>
</tr>
<tr>
<td><code>requiredVertexCount</code></td>
<td>Exact number of vertices before truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when either capacity dropped rows.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when extraction over eligible cells fits both capacities and the current parameters are valid. In <code>'mc33'</code> mode, every eligible cell must also have resolved topology.</td>
</tr>
</tbody>
</table>
<p>All six status views are one-row <code>uint32</code> buffers. View tails are unspecified, and some
live vertices may be unreferenced after truncation. A count-only submission can use a
shared zero-row placeholder for positions and normals. Read the required counts before
resizing. If either exceeds the row cap or device limit, extract smaller subvolumes with
one shared sample layer at each partition boundary. Each subvolume emits its own indices.
Weld seam vertices when combining the results into one indexed mesh. A 160³ checkerboard
can exceed the vertex cap from grid-edge crossings alone.</p>
<p>Values and validity can change on each submission. For live origin, spacing or isovalue,
write the seven words from <code>getGPUVolumeIsosurfaceParameterValues(grid, isovalue)</code> into
a <code>GPUParameterBuffer</code> view. The isovalue defaults to zero. The extractor checks
unrounded displacement and the positive endpoint limit before affine arithmetic. Invalid
raw parameters yield zero counts, no overflow and <code>complete=0</code>. Dimensions, spatial context,
view identities, capacities and optional view presence are fixed at construction.</p>
<h3 id="interior-topology">Interior topology</h3>
<p>Pass <code>topology: 'mc33'</code> at construction to resolve interior connectivity of the trilinear
interpolant. Both modes use the shared-face asymptotic decider. When a cube has multiple
contour cycles, the interior test uses the extrema of the quadratic slice determinant
<code>A(t) C(t) - B(t) D(t)</code> and the signs of the slice corners. Float32 uncertainty bounds scale
with the operands. An inconclusive sweep retries orthogonal axes from the original boundary
connectivity. Two cycles that separate the same pair of connected regions bound an annulus.
Other cycles retain their individual fills.</p>
<p>The annular strip preserves the directed boundary segments. When a strip diagonal would lie
on a cube face, the extractor splits it with a cell-private bridge vertex displaced toward
the cube center. The bridge normal uses the trilinear gradient there. The MC33 route budgets
at most 36 triangles and 12 cell-private vertices per cube. The sample, geometry-row and
device binding limits above also apply.</p>
<p>An eligible cube with an iso-equal corner, an exact checkerboard face tie or an unresolved
interior test falls back to the face-decider fill and clears <code>complete</code>. An eligible cube
with an iso-equal corner can clear <code>complete</code> even when it emits no triangles. Counts
describe the resulting mesh, and <code>overflow</code> reports capacity loss. The topology status
covers indexed cell connectivity. The planar triangles can still fold or collapse at
float32 precision. Grid and validity boundaries can leave open edges. Smaller volumes
at the same resolution can share a sample layer. Adaptive LOD seams remain open.</p>
<p>{/* lens:GPUVolumeIsosurface */}</p>
<p>{/* parameters: GPUVolumeIsosurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvolumeisosurface-parameters"><code>GPUVolumeIsosurface</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVolumeIsosurface</code>.</p>
<ul>
<li>Packer: <code>getGPUVolumeIsosurfaceParameterValues(grid, isovalue?)</code>, writes <code>GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>isovalue</code> (<code>unknown</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVolumeIsosurfaceParameterValues</code>:</p>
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
<td><code>nx</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>ny</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>nz</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>-</td>
</tr>
<tr>
<td><code>spacing</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvolumegradient"><code>GPUVolumeGradient</code></h2>
<p>Import <code>GPUVolumeGradient</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it
with <code>graph.add(new GPUVolumeGradient(props))</code>. Supply packed <code>float32</code> scalar samples
with <code>grid.dimensions</code> set to <code>[width, height, depth]</code>. <code>GPUVolumeGradientGrid</code> takes the
<code>dimensions</code> and <code>spacing</code> fields of <code>GPURepresentationVolumeGrid</code>. The input, optional validity
and both output bands have one row per sample at <code>x + width * (y + height * z)</code>.
<code>grid.spacing</code> gives three distances between adjacent samples in native linear units.
An optional <code>spatialContext</code> describes a planar frame with a native metric. Recognized
geographic CRSs such as <code>EPSG:4979</code> are rejected even when the frame omits its unit.
A projected linear frame such as <code>EPSG:32633</code> can supply native spacing.</p>
<p>Interior derivatives use centered differences. On an axis of at least three samples,
<code>boundary: 'one-sided'</code> differentiates the quadratic through the nearest three samples
at each edge. The edge stencil subtracts the center value before applying weights,
so a constant field gives zero. A two-sample one-sided axis uses the secant at both
ends. <code>boundary: 'periodic'</code> wraps the centered neighbors. On a two-sample periodic
axis the two neighbors are the same opposite sample, so the derivative is zero when
that sample is usable. A singleton axis contributes zero.</p>
<p>The center and every required stencil sample must be finite. Optional source validity
uses nonzero <code>uint32</code> flags for usable samples. The caller-owned <code>float32x3</code> gradient
stores signed x, y and z derivatives in scalar units per native distance. A missing
stencil sample or a nonfinite derivative gives three NaNs and an output validity word of
zero. A valid gradient has validity one. The one-row <code>uint32</code> <code>output.status.complete</code>
view certifies that the dense gradient and per-row validity were written with usable
spacing. Invalid runtime spacing clears <code>complete</code> and invalidates every row. Each
replay overwrites both output bands and status while preserving the input bands.</p>
<p>Write the three words <code>[spacingX, spacingY, spacingZ]</code> from
<code>getGPUVolumeGradientParameterValues(spacing)</code> into an optional <code>parameters</code> view to
change spacing between submissions. Without that view the contributor uses
<code>grid.spacing</code>. Dimensions, boundary, spatial context, view identities, layouts and
optional ports are fixed at construction. Use separate physical buffers for inputs and
outputs. Outputs may share a physical buffer through one graph handle with disjoint,
aligned binding ranges.</p>
<p>Every spacing must be positive and normal in float32. Stencil differences must fit
finite float32 before division by spacing. For example, the secant between −2^127
and +2^127 over distance 2 needs an intermediate subtraction of 2^128, even though
the exact derivative is 2^127. Large offsets can lose precision and tiny values can
flush to zero.</p>
<p>Each original axis is positive and bounded by <code>maximumVolumeAxis</code>, taken from the
device's <code>maxTextureDimension3D</code>. The original and padded sample counts are each
bounded by <code>GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES</code> (8,388,608). If any axis has at
least four samples, the preparation pass pads every short axis to four and uses
the published <code>GPUFiniteDifference3D</code> for centered differences on the long axes.
That route uses four bytes of scalar scratch and sixteen bytes of gradient scratch
per padded sample. Publication uses up to seven storage bindings. Device buffer,
binding and dispatch limits apply.</p>
<h3 id="optional-scalar-brick-bounds">Optional scalar brick bounds</h3>
<p>Supply <code>output.brickBounds</code> as a <code>GPUVolumeGradientBrickBoundsOutput</code>, with
<code>brickSize: [brickWidth, brickHeight, brickDepth]</code>, packed <code>float32</code> views <code>minimum</code>
and <code>maximum</code>, and a packed <code>uint32</code> view <code>validity</code>. The brick size and view layouts
are fixed at construction. Each brick axis is an integer from 1 through
<code>GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS</code> (8). Divide each grid axis length by the
corresponding brick length and round up to obtain <code>brickColumns</code>, <code>brickRows</code> and
<code>brickLayers</code>. Each of the three output bands must have exactly
<code>brickColumns * brickRows * brickLayers</code> rows. Brick <code>(x, y, z)</code> occupies row
<code>x + brickColumns * (y + brickRows * z)</code>.</p>
<p>Bricks partition the original grid starting at sample <code>(0, 0, 0)</code> and clip at its high
edges. They use finite original samples with nonzero source validity, or all finite
samples when the source validity view is omitted. A brick with at least one eligible
sample has validity 1 and inclusive minimum and maximum bounds in source scalar units.
A brick with no eligible sample has NaN bounds and validity 0. The kernel preserves
the stored <code>float32</code> words for finite extrema, including subnormals and signed zeros.
When both zero signs are present, negative zero sorts before positive zero. A valid
brick can be rejected for a requested scalar below its minimum or above its maximum.
A sampling footprint that crosses a brick edge also needs the bounds of every
adjacent brick it reads.</p>
<p>The brick pass rewrites all three bands on each submission, including when runtime
spacing is unusable. <code>boundary</code> controls the gradient stencils and
<code>output.status.complete</code> certifies the gradient stage. Omitting <code>output.brickBounds</code>
uses the ordinary gradient path. The optional pass adds one command node and uses
caller-owned views, with at most five storage
bindings. It reduces up to 512 samples per brick with one workgroup of 2 to 64 lanes
and up to 512 bytes of workgroup storage. The volume and device limits above apply.
Keep inputs on separate physical buffers from outputs. Writable bands sharing a buffer
must use one graph handle and disjoint, aligned binding ranges.</p>
<p>{/* lens:GPUVolumeGradient */}</p>
<p>{/* parameters: GPUVolumeGradient generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvolumegradient-parameters"><code>GPUVolumeGradient</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVolumeGradient</code>.</p>
<ul>
<li>Packer: <code>getGPUVolumeGradientParameterValues(spacing)</code>, writes <code>GPU_VOLUME_GRADIENT_PARAMETER_LENGTH</code> (3) <code>float32</code> values.
<ul>
<li><code>spacing</code> (<code>GPUVolumeGradientGrid['spacing']</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpuvolumevoxelization"><code>GPUVolumeVoxelization</code></h2>
<p>Import <code>GPUVolumeVoxelization</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it
with <code>graph.add(new GPUVolumeVoxelization(props))</code>. Use a local Cartesian frame for positions,
feature heights, grid origin and voxel size. The grid is axis-aligned with cubic cells. Its
origin is the minimum corner of cell <code>(0, 0, 0)</code>. Supply <code>grid.dimensions</code> as
<code>[width, height, depth]</code> and a four-row <code>float32</code> view in <code>grid.parameters</code> packed by
<code>getGPUVolumeVoxelizationParameterValues({origin, voxelSize})</code>.</p>
<p>The voxel at <code>(x, y, z)</code> has index <code>x + width * (y + height * z)</code>. Density has one
<code>uint32</code> per voxel. Occupancy has <code>ceil(width * height * depth / 32)</code> words, with the
least significant bit first and zero padding in the final word. Both outputs are rewritten
on each submission. Use one imported graph handle per physical writable buffer. Disjoint
writable views may share a handle. Use separate backing buffers for point density and
occupancy.</p>
<table>
<thead>
<tr>
<th>Input</th>
<th>Required views and budget</th>
<th>Voxel rule</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>extruded-polygons</code></td>
<td>Packed <code>float32x2</code> XY positions, three zero-based GeoArrow offset tables, a packed <code>float32x2</code> height interval per feature and <code>crossingCapacity</code> per feature.</td>
<td>Polygon rasterization determines half-open even-odd coverage at each XY center, including holes. Fill where the Z center belongs to the scene-space interval <code>[base, top)</code>. Overlapping features form a union. Density is binary.</td>
</tr>
<tr>
<td><code>mesh</code> with <code>mode: 'surface'</code></td>
<td>Packed <code>float32x3</code> positions, optional <code>uint32x3</code> indices and <code>candidateCapacity</code>. With no indices, consecutive triples form triangles.</td>
<td>Tests closed triangle-box overlap against the original float32 vertices and scene-space grid planes. Includes face, edge and vertex contact. Density is binary.</td>
</tr>
<tr>
<td><code>mesh</code> with <code>mode: 'solid'</code></td>
<td>The same mesh views and budget.</td>
<td>Classifies voxel centers by odd parity of +Z crossings strictly above the center, including faces above the grid. Projected edges use a half-open rule. Density is binary.</td>
</tr>
<tr>
<td><code>points</code></td>
<td>Packed <code>float32x3</code> positions.</td>
<td>Counts points in half-open cells. Near grid planes the original coordinate determines the side. Finite points outside the grid contribute nothing. A positive count sets the occupancy bit.</td>
</tr>
</tbody>
</table>
<p>Each polygon feature must contain a polygon, each polygon must contain a ring, and each ring
must contain at least three positions. Rings close implicitly. Empty point clouds and meshes
produce empty volumes. Mesh candidate capacity bounds the sum over triangles of clipped voxel
AABBs in surface mode or clipped XY column AABBs for nonvertical triangles in solid mode.
Voxelization clears both volumes if the applicable crossing or candidate budget is exceeded.</p>
<p>Each status field is a caller-owned one-row <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>invalidCount</code></td>
<td>Number of rejected points, triangles, height intervals, offset rows or XY positions, as applicable. Bad polygon offsets or XY positions suppress the entire extrusion volume.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>One when a mesh candidate budget or a per-feature polygon crossing budget is exceeded.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when placement is valid and there is no detected invalid input or overflow, subject to the geometry assumptions below. Invalid placement clears both volumes and this flag.</td>
</tr>
</tbody>
</table>
<p>Grid dimensions, geometry route, budgets, view identities and spatial context are fixed for a
compiled graph. Rewrite the view contents, including origin and voxel size, between submissions.
Voxel size must be a positive normal float32 value. Each axis has 1 to 8,192 cells, and the two
outputs together may use at most 32 MiB. Inputs permit up to 32 extruded features, 1,048,576
geometry rows per plane plus terminal offset rows, and 1,048,576 crossings per footprint.
Meshes permit up to 33,554,432 candidates. Mesh XYZ and footprint XY are limited to
±1,048,576 in normalized voxel units. Device binding limits also apply.</p>
<p>Solid parity assumes a watertight mesh without duplicated faces. An open mesh returns literal
ray parity and can fill exterior cells. Solid mode classifies normalized float32 vertices, so
use tile-local coordinates to preserve thin features. Completeness assumes valid ring nesting.
Translated or rescaled XY grids can revisit all of the active feature's edges at each
rasterizer boundary cell during footprint refinement.</p>
<p>{/* lens:GPUVolumeVoxelization */}</p>
<p>{/* parameters: GPUVolumeVoxelization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvolumevoxelization-parameters"><code>GPUVolumeVoxelization</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVolumeVoxelization</code>.</p>
<ul>
<li>Packer: <code>getGPUVolumeVoxelizationParameterValues(placement)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVolumeVoxelizationParameterValues</code>:</p>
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
<td><code>origin</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>Minimum corner of cell (0, 0, 0), in local Cartesian coordinates.</td>
</tr>
<tr>
<td><code>voxelSize</code></td>
<td><code>number</code></td>
<td>Cubic voxel edge length in the same units as the input positions.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuvolumeoccupancyfusion"><code>GPUVolumeOccupancyFusion</code></h2>
<p>Import <code>GPUVolumeOccupancyFusion</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add
it with <code>graph.add(new GPUVolumeOccupancyFusion(props))</code>. Unproject depth or range measurements
into ray origins and endpoints in a common local Cartesian frame before fusion. Supply the dense
voxelization grid's <code>dimensions</code> and a four-word <code>float32</code> view from
<code>getGPUVolumeVoxelizationParameterValues({origin, voxelSize})</code>. The origin must be finite and
voxel size must be a positive normal float32 value. Supply a separate three-word <code>uint32</code> view
from <code>getGPUVolumeOccupancyFusionParameterValues</code> for the inverse-sensor settings.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origins</code>, <code>endpoints</code></td>
<td>Packed <code>float32x3</code> with one row per ray in each view.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional <code>uint32</code> ray filter. Zero skips a ray. Omission includes every row.</td>
</tr>
<tr>
<td><code>hits</code></td>
<td>Optional <code>uint32</code> flag. Nonzero means surface return and zero means free-space traversal only. Omission treats every endpoint as a surface return.</td>
</tr>
<tr>
<td><code>output.logOdds</code></td>
<td>Imported <code>sint32</code> buffer with one word per cell. Divide by <code>GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE</code> (1024) for natural-log odds.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Imported <code>uint32</code> buffer with one word per cell. Zero means unobserved. Among observed cells, negative log odds means free and zero or positive means occupied.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>Separate one-row <code>uint32</code> views named <code>invalidCount</code>, <code>invalidParameters</code>, and <code>complete</code>.</td>
</tr>
</tbody>
</table>
<p>Cells are half-open along each axis, with flat index <code>x + width * (y + height * z)</code>. A surface
return gives occupied evidence to the cell that owns the endpoint. Other cells crossed for a
positive length receive free evidence. The ray ends at the endpoint, so it supplies no evidence
behind it. An endpoint outside the grid gives free evidence along the in-grid portion. Rays
running along an interior voxel face belong to the higher-index side. Tied crossings advance
together, so edge and corner contacts of zero length receive no free evidence.</p>
<p>Import both caller-owned state buffers. Start from zero-initialized state or use <code>reset: true</code>
to clear state before each submission with valid settings and placement. Use <code>reset: false</code> (the
default) and keep the same buffers and placement across accumulated submissions. Reset before
changing placement. Accumulation preserves both words of untouched cells. For a touched observed
cell, the prior is clamped to ±32 log-odds units before adding signed frame evidence. Each
updated cell saturates once per submission, so the grouping of rays into submissions can
affect the result.</p>
<p><code>invalidCount</code> counts unmasked nonfinite or zero-length rays when placement and settings are
valid. A ray that misses the grid is valid. Invalid placement or settings sets
<code>invalidParameters</code> to one and suppresses ray evaluation, leaving <code>invalidCount</code> at zero and
preserving both state buffers even in reset mode. <code>complete</code> is one when both diagnostics are
zero and certifies the current submission. Prior submissions need their own status checks.
The contributor performs no readback.</p>
<p>Each axis has 1 to 8,192 cells, with at most 4,194,304 cells per volume and 1,048,576 ray rows
per submission. The worst-case traversal budget is
<code>rayCount * (width + height + depth - 2) &#x3C;= 33_554_432</code>. Actual device buffer and binding
limits also apply. Inverse-sensor settings round to the nearest 1/1024 log-odds unit. The magnitude
of each per-ray increment is 1/1024 through 1, and the symmetric saturation bound is 1/1024
through 32. Dimensions, reset and the view identities and shapes are fixed at construction.
Rewrite view contents, including grid placement and inverse-sensor settings, between submissions.</p>
<p>{/* lens:GPUVolumeOccupancyFusion */}</p>
<p>To extract exploration frontiers, bind one contiguous horizontal slice of <code>output.logOdds</code> and
its matching validity slice as a signed raster band for <code>GPURasterOccupancyFrontiers</code>.</p>
<p>{/* parameters: GPUVolumeOccupancyFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuvolumeoccupancyfusion-parameters"><code>GPUVolumeOccupancyFusion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUVolumeOccupancyFusion</code>.</p>
<ul>
<li>Packer: <code>getGPUVolumeOccupancyFusionParameterValues(settings?)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUVolumeOccupancyFusionParameterValues</code>:</p>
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
<td><code>freeLogOdds</code> (optional)</td>
<td><code>number</code></td>
<td>Negative inverse-sensor increment for each traversed free cell. Defaults to -0.5.</td>
</tr>
<tr>
<td><code>occupiedLogOdds</code> (optional)</td>
<td><code>number</code></td>
<td>Positive inverse-sensor increment for the cell containing a hit. Defaults to 1.</td>
</tr>
<tr>
<td><code>maximumLogOdds</code> (optional)</td>
<td><code>number</code></td>
<td>Symmetric saturation bound applied once per updated cell per submission. Defaults to 4.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpusemanticvoxelfusion"><code>GPUSemanticVoxelFusion</code></h2>
<p>Import <code>GPUSemanticVoxelFusion</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it to a
command graph with <code>graph.add(new GPUSemanticVoxelFusion(props))</code>. Set <code>grid</code> to a local Cartesian
grid with cubic voxels. Pack its minimum corner and positive normal float32 voxel size with
<code>getGPUVolumeVoxelizationParameterValues</code>. Voxel order is x fastest, then y, then z.</p>
<p>Set <code>imageGrid</code> to <code>{width, height}</code> for the aligned depth and feature rasters.
Supply a packed top-left row-major <code>float32</code> buffer band containing the first-visible axial
depth in scene units. Use <code>depth.validity</code> for no-data, with identity scale and offset. For
<code>splatCameraParameters</code>, pack perspective or orthographic intrinsics and a column-major rigid
scene-to-camera pose with <code>getGPUSplatCameraParameterValues</code> from <code>@luma-contributors/analysis/splat-analysis</code>. Camera x
points right, y down and z forward. Unprojection samples pixel centers at column and row plus
0.5. For row-major, integer-centered pinholes, convert the intrinsics and extrinsics with
<code>getGPUSplatPerspectiveCameraFromCalibration</code> before packing. Each accepted hit contributes
to the unique half-open voxel that contains it. The camera
clip range includes both endpoints. Nadir hits must also reach the encoded bottom elevation or
higher after unprojection.</p>
<p>Supply <code>values</code> as one contiguous vector per pixel, with a common component order across views.
Probabilities should be normalized by the caller. Embeddings retain their scale and signs.
The optional <code>mask</code> admits nonzero pixels. Optional <code>pixelWeights</code> supplies observation
confidence and defaults to unit weights. Both signed zeros exclude a pixel before depth
validation. An optional packed occupancy mask restricts the hits to occupied voxels. Pass
<code>GPUVolumeVoxelization</code>'s <code>status.complete</code> as <code>occupancyComplete</code> when available. The mask is
read-only and semantic evidence is deposited only at the visible surface.</p>
<p>Import nontransient buffers for the voxel-major <code>mean</code> and the per-voxel <code>weightSum</code> and <code>validity</code>.
Pack <code>{reset: true}</code> for the first submission. After reset an unseen voxel has NaN means and
zero weight and validity. Set <code>reset: false</code> for subsequent frames, update the bound frame views
and submit the same compiled graph in order. Keep the grid affine and component basis fixed until
the next reset. Dimensions, camera kind, optional port selection and view layouts are fixed at
construction. The first singleton observation of an empty voxel copies each feature word verbatim.</p>
<p>Within a frame, order-independent 96-bit sums accumulate weights and quantized weighted features.
Each float32 product and its recovered multiplication residual are quantized separately. For
<code>n</code> observations in a voxel, these conversions can introduce up to <code>n</code> feature units of error,
plus error outside the residual helper's range and rounding during decode and division. With
<code>h</code> the bit length of the frame pixel count, the fixed-point weight unit is
<code>2^(16 + 1 + h - 95)</code> and the feature unit is <code>2^(32 + 1 + h - 95)</code>. Accepted weights are exactly
representable in the weight unit. Across submissions, the stored mean and weight are float32 and
updates follow submission order. Positive weight rounded away on an update is lost. Use local
scene coordinates to reduce unprojection error relative to the voxel size.</p>
<p>Each status field is a one-row <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>invalidCount</code></td>
<td>Number of admitted pixels with malformed depth or unrepresentable position, or with an invalid weight or feature vector at an eligible hit.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>One if either supplied completeness scalar differs from one.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One on detected quantization loss in a multi-hit voxel or when a positive update leaves the stored weight unchanged.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>Certifies this submission's integration, including a usable frame with zero accepted hits.</td>
</tr>
</tbody>
</table>
<p>Invalid live grid, pose, camera or reset settings and failed upstream certificates suppress both
reset and fusion. Per-pixel errors and detected approximation clear <code>complete</code> and preserve
usable results.</p>
<p>Each image or grid axis is limited to 8,192. One frame may contain at most 4,194,304 pixels
and each pixel or voxel at most 1,024 components. The packed input feature binding and the
dense accumulation binding each have a 32 MiB cap. Device binding and buffer limits also apply.
Positive weights range from <code>2^-16</code> through <code>2^16</code>, and the absolute value of every feature
component is at most <code>2^16</code>. Fusion declares at most 12 command nodes when <code>pointQuery</code> is
omitted or empty. The accumulation dispatch uses eight storage bindings with both occupancy
and weights wired.</p>
<h3 id="sampling-fused-attributes-onto-point-rows">Sampling fused attributes onto point rows</h3>
<p>Set <code>pointQuery</code> on <code>GPUSemanticVoxelFusionProps</code> to sample the persistent volume during the
same graph submission. Use <code>GPUSemanticVoxelFusionPointQuery</code> and
<code>GPUSemanticVoxelFusionPointQueryOutput</code> from <code>@luma-contributors/analysis/raster-analysis</code>.
Supply packed, graph-owned views. The number of position rows defines <code>pointCount</code>.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>pointQuery.positions</code></td>
<td><code>float32x3</code></td>
<td><code>pointCount</code> XYZ rows in the same local Cartesian frame and units as the voxel grid.</td>
</tr>
<tr>
<td><code>pointQuery.sourceIds</code></td>
<td><code>uint32</code></td>
<td><code>pointCount</code> caller-supplied IDs in position row order.</td>
</tr>
<tr>
<td><code>pointQuery.output.attributes</code></td>
<td><code>float32</code></td>
<td><code>pointCount * featureCount</code> words, with all components of each point stored contiguously.</td>
</tr>
<tr>
<td><code>pointQuery.output.sourceIds</code></td>
<td><code>uint32</code></td>
<td><code>pointCount</code> copied IDs in input row order, including duplicate IDs and invalid rows.</td>
</tr>
<tr>
<td><code>pointQuery.output.validity</code></td>
<td><code>uint32</code></td>
<td><code>pointCount</code> flags. One marks a supported sample and zero marks an invalid row.</td>
</tr>
</tbody>
</table>
<p>The query reads the resident means after the current submission's reset and integration steps.
It samples the single containing voxel in the x-fastest grid. Minimum faces are included and
maximum faces are excluded. An exact internal face belongs to the voxel on its positive side.
A finite position in an observed voxel copies the mean words verbatim if the voxel is occupied
or the occupancy mask is omitted. Nonfinite, out-of-grid, unobserved and occupancy-excluded
positions receive canonical float32 NaN (<code>0x7fc00000</code>) in every component.</p>
<p>Invalid global settings or a failed upstream completeness certificate invalidate every query row.
A usable frame with per-pixel errors or approximation can still return supported rows. The
existing fusion status describes integration. You can change and reorder position and ID contents
together between submissions while keeping the view shapes and layouts fixed. Zero-row views
retain the packed format and graph ownership requirements and may start at the end of their
backing buffers.</p>
<p>Back the nonempty query outputs with caller-owned storage. Keep writable output buffers separate
from input buffers, and keep writable logical ranges disjoint. The attributes and point-validity
views also require disjoint aligned binding ranges and buffers distinct from the dense mean and
dense validity buffers.</p>
<p>The logical position and attribute ranges are each capped at 32 MiB. For <code>F = featureCount</code>,
<code>pointCount</code> is at most the smaller of <code>floor(33554432 / 12)</code> and <code>floor(33554432 / (4 * F))</code>.
Device limits apply to the aligned binding ranges. A nonempty query adds two dispatches for a
total bound of 14 command nodes. Sampling uses seven storage bindings plus one if occupancy is
supplied. Copying IDs uses two bindings. The query allocates no additional scratch.</p>
<p>{/* lens:GPUSemanticVoxelFusion */}</p>
<p>{/* parameters: GPUSemanticVoxelFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpusemanticvoxelfusion-parameters"><code>GPUSemanticVoxelFusion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUSemanticVoxelFusion</code>.</p>
<ul>
<li>Packer: <code>getGPUSemanticVoxelFusionParameterValues(settings?)</code>, writes <code>GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSemanticVoxelFusionParameterValues</code>:</p>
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
<td><code>reset</code> (optional)</td>
<td><code>boolean</code></td>
<td>Start a new semantic volume on this submission, if global inputs pass. Defaults to false.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuemptyspaceskipfield"><code>GPUEmptySpaceSkipField</code></h2>
<p>Import <code>GPUEmptySpaceSkipField</code> and <code>getGPUEmptySpaceSkipTraversalWGSL</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Add the field with
<code>graph.add(new GPUEmptySpaceSkipField({input, output}))</code> before a GPU consumer queries
the same views. The field computes distances on dense raster and voxel grids.</p>
<p>For <code>input.kind: 'raster'</code>, supply the width and height and a packed <code>uint32</code> buffer band.
Zero denotes an empty cell. A nonzero value or zero validity word blocks traversal.
Omit <code>input.band.noDataValue</code> and use <code>input.band.validity</code> for no-data. Scale and offset
must be omitted or equal to 1 and 0, respectively. Field rows follow the input affine's
storage order.</p>
<p>For <code>input.kind: 'volume'</code>, supply dimensions <code>[width, height, depth]</code> and a packed
occupancy bitmap with <code>ceil(cellCount / 32)</code> words. The index is
<code>x + width * (y + height * z)</code>, with the lowest-indexed voxel in bit zero of each word.
This is the word order used by <code>GPUVolumeVoxelization</code>. Forward <code>input.status.complete</code>
from the producer, or set <code>input.authoritative: true</code> and omit <code>input.status</code> when the caller
can certify the bitmap independently. The authority declaration is fixed at construction.</p>
<p>Allocate caller-owned packed <code>uint32</code> output views on physically distinct buffers disjoint
from the inputs.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Rows</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>directionalDistances</code></td>
<td>Four per raster cell or six per voxel</td>
<td>Cell-major lanes −x, +x, −y, +y and, for volumes, −z, +z. Each lane is the exact whole-cell distance to the nearest occupied cell in that direction.</td>
</tr>
<tr>
<td><code>chebyshevDistance</code> (optional)</td>
<td>One per cell</td>
<td>Minimum Chebyshev distance to any occupied cell. A finite positive value <code>d</code> certifies a centered equal-radius box of radius <code>d - 1</code>, clipped to the grid.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One</td>
<td>One for complete occupancy, zero for a volume without authority or with a supplied certificate other than one.</td>
</tr>
</tbody>
</table>
<p>Distance zero marks occupancy. The sentinel <code>GPU_EMPTY_SPACE_SKIP_MISSING</code> (<code>0xffffffff</code>)
means no occupied cell along the directional lane or anywhere in the grid for Chebyshev
distance. An uncertified volume writes zero to every distance and to <code>status.complete</code>.
A directional corridor can extend beyond the centered box. Directional scans and
separable line-tree passes compute the fields from current buffer contents each submission.
Dimensions, view layouts and optional view presence are fixed at construction.</p>
<p>Include the string from <code>getGPUEmptySpaceSkipTraversalWGSL()</code> once in a consumer shader.
Provide <code>emptySpaceSkipReadDirection(word: u32) -> u32</code> and, if the first argument is
<code>true</code>, also provide <code>emptySpaceSkipReadChebyshev(cell: u32) -> u32</code>. Load relative to the
view's word offset and pass the current status word. The optional second argument can disable
the included wide integer functions when the shader already defines them.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> hit </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> traceEmptySpaceSkipField</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(startTicks, endTicks, dimensions, directionCount, completeWord, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>Endpoints are <code>vec3i</code> coordinates at 256 ticks per cell, within ±4,194,304 ticks on every
axis. For rasters, apply the inverse input affine, add half a cell per axis for point
pixels, and quantize the result in corner-based coordinates. Use z = 0 at both endpoints,
depth 1 and four directions. For volumes, convert world positions using the volume
origin and voxel size and use six directions. First-hit semantics apply to the quantized
segment. The traversal includes the start-side cell, excludes entry at the endpoint alone
and advances all tied axes together. A stationary in-grid segment inspects one cell.</p>
<p>The helper returns <code>cellIndex</code>, <code>iterationCount</code> and <code>complete</code>. A certified miss returns
<code>cellIndex = 0xffffffff</code> and <code>complete = 1</code>. An uncertified field or out-of-range endpoint
returns <code>complete = 0</code>. Pass <code>false</code> as the last argument to use plain digital differential
analyzer (DDA) traversal with the same crossing rules. Each continuing iteration advances
at least one axis, bounding the number of inspected cells by width + height + depth.</p>
<p>Axes may hold up to 8,192 cells, and the grid may hold up to 4,194,304 cells, subject
to device binding and backing-buffer limits. The optional Chebyshev pass uses fewer than
four line-tree words per cell per processed axis. The <a href="https://doi.org/10.1111/cgf.70413">NAADF paper</a>
describes the directional-field idea.</p>
<p>{/* lens:GPUEmptySpaceSkipField */}</p>
<h2 id="gpunestedemptyspaceskiptraversal"><code>GPUNestedEmptySpaceSkipTraversal</code></h2>
<p>Import <code>GPUNestedEmptySpaceSkipTraversal</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPUNestedEmptySpaceSkipTraversal({input, rayStarts, rayEnds, output}))</code>.
The contributor skips certified empty bricks and descends through branches. Each quantized segment
stops at its first occupied cell or at the first brick or cell with unknown occupancy.</p>
<h3 id="gpunestedemptyspaceskiptraversal-parameters"><code>GPUNestedEmptySpaceSkipTraversal</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>input.dimensions</code></td>
<td>Logical <code>[width, height, depth]</code> of the grid. Use depth 1 for a raster.</td>
</tr>
<tr>
<td><code>input.bricks</code></td>
<td>Packed <code>uint32x2</code> table of <code>[kind, address]</code> rows. Provide one root row plus whole octets of child rows.</td>
</tr>
<tr>
<td><code>input.brickCells</code></td>
<td>Optional packed <code>uint32</code> atlas for dense bricks. Omitting it makes every <code>cells</code> brick unknown.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Defaults to <code>{coordinateSpace: 'discrete-grid', metric: 'none', gridFamily: 'cartesian'}</code>. An explicit context uses the same Cartesian lattice and native units if units are supplied.</td>
</tr>
<tr>
<td><code>rayStarts</code>, <code>rayEnds</code></td>
<td>Packed <code>sint32x3</code> endpoints in matching row order. Convert world positions to corner-based lattice ticks at 256 ticks per cell. For rasters, set z to zero.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>Terminal-interval budget per ray, from zero through <code>width + height + depth</code>. Defaults to that sum.</td>
</tr>
<tr>
<td><code>output.hits</code></td>
<td>Packed <code>uint32x4</code> view with one row per ray, on a caller-owned buffer disjoint from all inputs.</td>
</tr>
</tbody>
</table>
<p>Omit <code>input.status</code>. Construction rejects supplied producer status, including a loss flag such as
<code>candidateOverflow</code> alone. Account for upstream loss before constructing the hierarchy and encode any
region whose occupancy you cannot certify as unknown, through its brick tag or its cell states.</p>
<p>Row zero is a root cube at the origin. Its side is the smallest power of two that covers the
logical dimensions. The grid clips the root and its descendants. Branches split each axis in half
and point forward to an octet at row <code>1 + 8n</code>. Child order is <code>x + 2y + 4z</code>, with zero for the lower
half and one for the upper half of each axis.</p>
<table>
<thead>
<tr>
<th>Brick kind</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>unknown</code> (0)</td>
<td>Occupancy is unavailable. The traversal withholds certification if it visits the brick.</td>
</tr>
<tr>
<td><code>empty</code> (1)</td>
<td>The caller certifies all in-grid cells in the brick are empty.</td>
</tr>
<tr>
<td><code>branch</code> (2)</td>
<td>Descend to the child containing the current cell.</td>
</tr>
<tr>
<td><code>cells</code> (3)</td>
<td>The address is the first word for this brick in <code>input.brickCells</code>.</td>
</tr>
</tbody>
</table>
<p>Dense bricks start on a word boundary and pack sixteen two-bit cell states per word, low bits
first. Cell order is x-fastest within the clipped brick bounds. Cell state 0 is unknown, 1 is empty
and 2 is occupied. Reserved state 3, a missing atlas and malformed visited records also withhold
certification. For <code>[2, 2, 2]</code> with only <code>[1, 0, 0]</code> occupied, use root <code>[3, 0]</code> and atlas word <code>0x5559</code>.</p>
<p>Traversal includes the start-side cell and excludes entry at the endpoint alone. Tied crossings
advance all tied axes together, including entries through brick corners. A stationary in-grid
segment inspects its cell if the budget permits.</p>
<p>Each hit row contains <code>[cellIndex, iterationCount, complete, iterationLimitReached]</code>. <code>cellIndex</code>
is <code>x + width * (y + height * z)</code>, or <code>0xffffffff</code> for a miss or an unresolved ray. <code>iterationCount</code>
counts visited terminal intervals. A certified empty brick, one dense voxel or a terminal unknown
region each count once. Branch lookups are excluded. <code>complete = 1</code> certifies the prefix through a
hit or the entire in-grid segment for a miss. An unknown or malformed visited record, out-of-range
endpoint or budget exit yields <code>complete = 0</code>. Only a budget exit sets <code>iterationLimitReached = 1</code>.</p>
<p>Each logical axis holds 1 to 8,192 cells, with at most 4,194,304 total cells. Endpoint components
must be within ±4,194,304 ticks. The tree has at most 14 levels including the root. The brick
table, cell atlas and ray batch are capped at 8,388,601 rows, 4,194,304 words and 1,048,576 rays,
respectively, subject to device binding and backing-buffer limits. A zero-ray batch uses zero-row
start, end and hit views and dispatches zero graph nodes. All supplied views belong to the graph.</p>
<p>Dimensions, spatial context, iteration budget and view layouts are fixed at construction. Keep
child and atlas addresses fixed across submissions. The caller can update ray words, brick tags
and cell states in that layout, including changes in residency.</p>
<p>{/* lens:GPUNestedEmptySpaceSkipTraversal */}</p>
<h2 id="gpuisolines-and-gpuisobands"><code>GPUIsolines</code> and <code>GPUIsobands</code></h2>
<p>For cell ownership, shared sample anchors, halo layout and cross-tile edge IDs, use the
<a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">isoline tiling guide</a>, covering the contributor and GPU/CPU operation forms.</p>
<p>Isoband triangle and boundary-edge scans saturate their totals at <code>0xffffffff</code>. Offsets stay
monotonic even when the requirement exceeds uint32, so capacity overflow keeps the output prefix
and sets the existing <code>overflow</code> or <code>edgeOverflow</code> status.</p>
<p>Marching-squares contours of any float32 raster (terrain, density, interpolation output) with
per-frame levels. Both contributors share one definition, so filled bands and lines drawn together
coincide bit for bit on a device. The frame grid affine maps area-pixel centres or point samples
in their native row order. It supports rotation and reflection, including north-up rasters with
rows advancing south. Geometry requires finite packed placement and an invertible affine that
preserves its determinant sign in float32. For <code>bandClasses</code> alone, set <code>geometry: false</code> when
packing parameters to allow a singular affine. A cell with a nodata corner (NaN or an infinity,
optional <code>noDataValue</code>, optional <code>validity</code>) emits nothing. Corners with
<code>value >= level</code> are high; saddles are resolved by the bilinear (asymptotic) decider of the published
<code>GPURasterContours</code>: the two high corners are joined when the saddle value of the bilinear surface
through the four corners, <code>(v0 * v2 - v1 * v3) / (v0 + v2 - v1 - v3)</code>, is at or above the level
(a tie joins). Before 2026-11-10 the rule was the corner mean <code>((v0 + v1) + (v2 + v3)) / 4</code>; the two
differ only on saddles whose corners are far from symmetric, such as <code>10, 0, 1.1, 0</code> at level 1
(mean 2.775 joined them, saddle value 0.991 separates them). Crossings are computed once per
canonical edge (increasing column or row index), so neighbouring cells produce identical vertices.</p>
<p><code>GPUIsolines.values</code> and <code>GPUIsobands.values</code> also accept a published <code>GPURasterBand</code> on <code>grid</code>.
Buffer bands support float32, uint32 and sint32; texture bands use the published scalar/channel
storage contract. Conversion honors native nodata and nonzero band validity before applying scale
and offset. Non-finite samples become missing. The contributor-level <code>noDataValue</code> applies only to
legacy float views, so a calibrated band value equal to that sentinel remains valid. An additional
<code>mask</code> still filters samples, and any missing corner excludes its marching cell from all geometry.
Classes, segments, stitched polylines, triangles and boundary edges use the same calibrated values.</p>
<p>Band metadata and grid dimensions are compile-time; sample values, band validity and masks can
change between encodings. Buffer storage and validity may have byte offsets and padding after the
grid; only the grid prefix is converted. Canonicalization allocates graph-owned float32 values and
uint32 validity, each <code>4 * grid.width * grid.height</code> bytes, and checks the device binding limit before
allocation. For tiled isolines the band covers the local grid including its halo, while parameters
still describe the shared domain.</p>
<p><strong>Isoline tiles.</strong> Optional compile-time <code>GPUIsolines.tile</code> partitions the domain into owned
marching cells with halo samples. The <a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">tiling guide</a> is the canonical contract
for ownership, shared placement parameters, per-tile status, fragment joining and composition
with external vector boundaries. The existing Dixie Fire lens uses one resident grid without <code>tile</code>.</p>
<p><strong>Placement.</strong> Pass native raster rows and the frame's grid to the parameter packers. For
<code>grid.affine = [a, b, c, d, e, f]</code>, a sample maps to
<code>(a * u + b * v + c, d * u + e * v + f)</code>. Area pixels use <code>u = column + 0.5</code> and
<code>v = row + 0.5</code>; point pixels use the indices directly. The affine must be finite and invertible.
It can rotate or reflect the raster. In world coordinates, high values stay on the left of
isolines, isoband triangles and exterior rings wind counterclockwise, and hole rings wind
clockwise. Band boundary edges keep the band on their left. Band classes retain source index order.</p>
<p>A corner exactly on a level gives a zero-length <code>GPUIsolines</code> segment. The raw segment output
keeps it, because the edge-based stitching needs it as the bridge between the neighbouring cells'
chains; a contour through a sample stays one polyline. Stitched polyline vertex lists collapse
bit-identical consecutive vertices (a polyline made only of such segments keeps one vertex), and
the vertex capacity is checked before that collapse.</p>
<p><code>GPUIsolines</code> writes proper two-endpoint segments <code>[x0, y0, x1, y1]</code> (high side on the left),
their level index, and optionally the global edge ids <code>[startEdge, endEdge]</code>, ordered by
(cell, level, slot). Unlike <code>GPUTerrainContours</code>, a record is one segment, not a vertex pair to
reassemble. Passing <code>output.polylines</code> stitches segments of the same level into deterministic polylines
by pointer jumping in a fixed <code>ceil(log2(capacity)) + 1</code> rounds: open chains start at the segment
with no predecessor, closed rings at their smallest segment index and repeat the first vertex;
polylines are ordered by head segment. Publishing the longest prefix that fits the vertex capacity
uses binary search over at most <code>segmentCapacity</code> offsets, taking at most
<code>ceil(log2(segmentCapacity + 1))</code> steps in one invocation.</p>
<p><code>GPUIsobands</code> writes <code>bandClasses</code> (number of breaks <code>&#x3C;=</code> each sample, <code>0xffffffff</code> for nodata) for
fragment-side shading, and band geometry as counter-clockwise triangles with a band index:
each cell's fragment of band <code>[b[k - 1], b[k])</code> is <code>Above(b[k - 1]) ∩ Below(b[k])</code>, built
combinatorially from the cell boundary walk (no float clipping), at most two convex pieces per
band and cell. An optional <code>status.vertexCount</code> (<code>3 * status.count</code>) feeds a non-indexed indirect draw, and
<code>firstBand</code>/<code>lastBand</code> limit the emitted bands per frame.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPU_ISOLINES_PARAMETER_LENGTH, makeGPURasterMetadata, GPUIsolines, GPUIsobands, getGPUIsolinesParameterValues, getGPUIsobandsParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> width</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> height</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> levels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'levels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segments</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segments'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentLevels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segmentLevels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polylineOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylineOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polylineLevels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylineLevels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polylineClosed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylineClosed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polylineCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylineCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> vertexCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertexCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'requiredCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polylineOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsolines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polylineOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bandParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bandClasses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bandClasses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> triangles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'triangles'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> triangleBands</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'triangleBands'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> triangleCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> drawVertexCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertexCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> triangleOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUIsobands>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> extent</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'isolines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_ISOLINES_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">minX</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">minY</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxX</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">maxY</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> extent;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width, height, origin: [minX, maxY],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellSize: [(maxX </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> minX) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> width, (maxY </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> minY) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> height]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUIsolines</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, values, levels, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// levels: maximumLevelCount rows, contents per frame</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: lineParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    segments, segmentLevels,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    polylines: {vertices, polylineOffsets, polylineLevels, polylineClosed, polylineCount, vertexCount},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {count, requiredCount, overflow, polylineOverflow}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUIsobands</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, values, breaks: levels,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: bandParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    bandClasses, triangles, triangleBands,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {count: triangleCount, vertexCount: drawVertexCount, overflow: triangleOverflow}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">lineParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUIsolinesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({levelCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bandParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUIsobandsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({breakCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// no recompile</span></span></code></pre>
<p>The frame grid dimensions must match the contributor's, or the domain dimensions for tiled
isolines. On projected rasters, set <code>localOrigin</code> near the displayed geometry and use it as the
layer's coordinate origin. The packers subtract it in float64 before rounding. The shaders
subtract integer sample anchors before applying the affine's linear part in float32. It also keeps <code>GPUIsobandRings</code> vertex hashes within their i32 range,
which saturates beyond <code>2^31 * vertexTolerance</code> (214,748 units at the default tolerance).</p>
<p><code>GPUIsobands</code> can also write the band boundary as edges: <code>output.edges</code> (<code>float32x4</code>), <code>edgeBands</code>,
<code>status.edgeCount</code>, <code>status.edgeOverflow</code> and an optional <code>status.edgeRequiredCount</code>. Edges are counter-clockwise with the band on
the left; an edge shared by two cells cancels, and a zero-area cell (one or two samples exactly on the
lower break) writes none, so edges lying on a break leave no slits.</p>
<p><code>GPUIsobandRings</code> chains those edges into closed rings with <code>GPUSegmentRingAssembly</code>, grouped by band, so
every band comes as shells and holes (holes attach within a band) and, optionally, GeoArrow polygons that can carry each shell’s band index in
<code>shellGroups</code>. Props: <code>grid</code>, <code>values</code>, <code>breaks</code>, <code>parameters</code> (same packing as
<code>GPUIsobands</code>), a compile-time <code>edgeCapacity</code>, <code>vertexTolerance</code>, <code>splitTouchingRings</code> and <code>output</code> (the
<code>GPUSegmentRingAssembly</code> outputs plus optional <code>status.edgeCount</code> and required <code>status.edgeOverflow</code>).
Check both <code>status.edgeOverflow</code> (intermediate boundary-edge truncation) and <code>status.overflow</code>
(final ring/vertex capacity) before using geometry. Each edge status view is packed uint32 with at least one word; the edge
publisher writes only its first logical word and leaves padding untouched, including at nonzero
byte offsets. Intermediate edge status ranges must not overlap final ring output ranges; construction
rejects these aliases before allocating scratch. Props and output/status bindings are captured once.
A zero final overflow word alone does not establish complete rings.
Construction refuses an omitted edge-loss word; both flags are overwritten each encoding.
The optional segment diagnostics and packed <code>polygons</code> layout can be requested independently.
<code>segmentRings</code> identifies each edge's written ring; <code>segmentVertices</code> identifies its start vertex
in the closed-ring position buffer. Packed polygon rings omit the repeated closing vertex, and
unused offset entries repeat the final offset. <code>polygons.shellGroups</code> contains each shell's band
index, with <code>0xffffffff</code> in unused feature rows. The ring count and <code>status.requiredCount</code> count
rings, while <code>status.touchingSegmentCount</code> counts segments ending at a shared vertex.
Maximum: <code>edgeCapacity</code> and the ring capacity (<code>output.ringOffsets.length - 1</code>) are each at most <code>getGPUIsobandRingsMaximumEdgeCapacity(device)</code> and <code>getGPUIsobandRingsMaximumRingCapacity(device)</code> (8388608 on a default device). Unlike the triangle fill it
gives true boundary geometry, but filling it for display needs polygon triangulation or rasterization
(<code>GPUPolygonRasterization</code> gives an exact even-odd fill at raster resolution).</p>
<p>Outputs are ordered by count, <code>GPUScan</code>, and scatter, so they are deterministic; capacities are
<code>segments.length</code> and <code>triangleBands.length</code>, with clamped <code>status.count</code>, <code>status.overflow</code>, and <code>status.requiredCount</code>
rewritten every encoding. If segments overflow, stitching produces no polylines and sets its own
<code>status.polylineOverflow</code>; a short <code>vertices</code> buffer keeps only the complete polylines that fit (the worst case is
<code>2 * segmentCapacity</code> vertices). For a two-column 0-to-2 ramp at level 1 on a south-first 2 by 3 area grid with unit cells and origin <code>[0, 0]</code>,
the stitched open chain is <code>(1,2.5), (1,1.5), (1,0.5)</code>, with offsets <code>[0,3]</code>, level 0 and
<code>polylineClosed = 0</code>. A two-vertex capacity drops this entire chain and reports
<code>polylineCount = vertexCount = 0</code> and <code>polylineOverflow = 1</code>, including in the operation forms.
Coordinates match an f32 CPU oracle within a few ULP (GPU
division and FMA contraction); topology, ordering, and band indices match exactly.</p>
<h4 id="gpuisolines"><code>GPUIsolines</code></h4>
<p>Traces marching-squares contour lines of an elevation raster at several levels and stitches them into polylines.</p>
<p><a href="/luma-contributors/fn/isolines">View Isolines (result)</a></p>
<p>{/* parameters: GPUIsolines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuisolines-parameters"><code>GPUIsolines</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUIsolines</code>.</p>
<ul>
<li>Packer: <code>getGPUIsolinesParameterValues(settings, grid)</code>, writes <code>GPU_ISOLINES_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): Frame raster grid. With tiles, pass the DOMAIN grid and reuse identical parameters (including localOrigin) for every tile. Tile offsets are applied in domain sample coordinates.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUIsolinesParameterValues</code>:</p>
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
<td><code>levelCount</code></td>
<td><code>number</code></td>
<td>Number of active leading rows of the <code>levels</code> view. Clamped by the contributor to its maximum.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that segment and polyline vertices are written relative to; add it back on the CPU or as the layer's coordinate origin. Defaults to <code>[0, 0]</code> (absolute vertices). Pass the raster or tile corner <code>[minX, minY]</code> for projected rasters: absolute float32 vertices are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUIsolines */}</p>
<p><a href="/luma-contributors/fn/isolines">View Isolines (datum)</a></p>
<p><a href="/luma-contributors/fn/isolines">View Isolines (formula)</a></p>
<p><a href="/luma-contributors/fn/isolines">View Isolines (kernel)</a></p>
<p><a href="/luma-contributors/fn/isolines">View Isolines (graph)</a></p>
<h4 id="gpuisobands"><code>GPUIsobands</code></h4>
<p>Fills the elevation bands between consecutive breaks with counter-clockwise triangles tagged by band.</p>
<p><a href="/luma-contributors/fn/isobands">View Isobands (result)</a></p>
<p>{/* parameters: GPUIsobands generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuisobands-parameters"><code>GPUIsobands</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUIsobands</code>.</p>
<ul>
<li>Packer: <code>getGPUIsobandsParameterValues(settings, grid)</code>, writes <code>GPU_ISOBANDS_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): Frame raster grid. Its dimensions must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUIsobandsParameterValues</code>:</p>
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
<td><code>breakCount</code></td>
<td><code>number</code></td>
<td>Number of active ascending breaks, at most the contributor's <code>maximumBreakCount</code> (larger values clamp on the GPU). <code>breakCount + 1</code> bands exist: band <code>k</code> covers <code>[b[k - 1], b[k])</code>.</td>
</tr>
<tr>
<td><code>firstBand</code> (optional)</td>
<td><code>number</code></td>
<td>First band emitted as geometry. Defaults to 0. Does not affect <code>bandClasses</code>.</td>
</tr>
<tr>
<td><code>lastBand</code> (optional)</td>
<td><code>number</code></td>
<td>Last band (inclusive) emitted as geometry. Defaults to <code>breakCount</code> (every band).</td>
</tr>
<tr>
<td><code>geometry</code> (optional)</td>
<td><code>boolean</code></td>
<td>Pack affine placement for triangles, edges or rings. Set false only for bandClasses alone.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that triangle vertices (and <code>GPUIsobandRings</code> ring vertices) are written relative to; add it back on the CPU or as the layer's coordinate origin. Defaults to <code>[0, 0]</code> (absolute vertices). Pass the raster or tile corner <code>[minX, minY]</code> for projected rasters: absolute float32 vertices are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-15">How it computes</h4>
<p>{/* lens:GPUIsobands */}</p>
<p><a href="/luma-contributors/fn/isobands">View Isobands (datum)</a></p>
<p><a href="/luma-contributors/fn/isobands">View Isobands (kernel)</a></p>
<p><a href="/luma-contributors/fn/isobands">View Isobands (graph)</a></p>
<h4 id="gpuisobandrings"><code>GPUIsobandRings</code></h4>
<p>Chains the band boundary edges of an elevation raster into closed shell and hole rings grouped by band.</p>
<p><a href="/luma-contributors/fn/isoband-rings">View Isoband polygon rings (result)</a></p>
<h4 id="how-it-computes-16">How it computes</h4>
<p>{/* lens:GPUIsobandRings */}</p>
<p><a href="/luma-contributors/fn/isoband-rings">View Isoband polygon rings (datum)</a></p>
<p><a href="/luma-contributors/fn/isoband-rings">View Isoband polygon rings (kernel)</a></p>
<p><a href="/luma-contributors/fn/isoband-rings">View Isoband polygon rings (graph)</a></p>
<h2 id="gpucontourboxplot"><code>GPUContourBoxplot</code></h2>
<p>Import <code>GPUContourBoxplot</code> from <code>@luma-contributors/analysis/raster-analysis</code> and call
<code>graph.add(new GPUContourBoxplot({grid, members, parameters, output}))</code>. Supply 3–16 packed
<code>float32</code> buffer bands on the same affine grid, with at most 65,536 cells. All result rasters
retain the grid's affine and native row order. Pack <code>[isovalue, epsilon]</code> with
<code>getGPUContourBoxplotParameterValues({isovalue, epsilon})</code> and upload it through a
<code>float32</code> <code>GPUParameterBuffer</code>. Member values, validity contents and settings can change
on replay. Grid, member order, band metadata, view shapes and the topology budget are fixed
at construction.</p>
<p>The iso-region includes cells strictly above the calibrated isovalue. The two signed zeros
compare equal. A raw nonfinite sample, a raw nodata match or a zero input validity flag
excludes the cell. A nonzero scale must pack as normal float32. Identity calibration
preserves the raw value. Other bands use the high
float32 word of the integer-backed double-single product plus offset. A nonfinite product
or calibrated high word also excludes the cell. The common domain contains cells observed
in every member.</p>
<p>For each candidate region S and pair of other members, let I and U be the pair's
intersection and union. The pair contributes when both directional mismatch fractions
<code>|I minus S| / |I|</code> and <code>|S minus U| / |S|</code> are strictly below the packed <code>epsilon</code> in
[0, 1], with zero mismatch always accepted, including an empty denominator. Integer
cross-products compare against the exact binary32 epsilon. Zero epsilon gives exact
containment. Depth divides the accepted pairs by choose(memberCount − 1, 2). Lower input
indices win depth ties, and zero depth marks an outlier. This follows the epsilon-subset
set band depth with j = 2, with epsilon chosen by the caller.
<a href="https://publications.sci.utah.edu/publications/whitaker13/Whitaker_TVCG2013.pdf">Whitaker, Mirzargar and Kirby (2013), equations 6–7 and section 4</a></p>
<p>The median raster is the deepest member's binary region. Its cell boundary is the median
contour. The central bounds are the intersection and union of the deepest
<code>ceil(retainedCount / 2)</code> non-outliers. The outer bounds use every non-outlier. The band
between any pair of bounds is the upper region minus the lower region. An empty selection
yields two zero masks. When every member is an outlier, the median still follows the tie rule.</p>
<table>
<thead>
<tr>
<th>Caller-owned view</th>
<th>Format and length</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.depth</code></td>
<td><code>float32</code>, one row per member</td>
<td>Fraction of accepted pairs, in input order.</td>
</tr>
<tr>
<td><code>output.rank</code>, <code>output.outliers</code></td>
<td><code>uint32</code>, one row per member</td>
<td>Zero-based depth rank and zero-depth outlier flag.</td>
</tr>
<tr>
<td><code>output.medianMember</code></td>
<td><code>uint32</code>, one row</td>
<td>Index of the deepest member.</td>
</tr>
<tr>
<td><code>output.median</code>, <code>output.centralLower</code>, <code>output.centralUpper</code>, <code>output.nonOutlierLower</code>, <code>output.nonOutlierUpper</code>, <code>output.validity</code></td>
<td><code>uint32</code>, one row per cell in each view</td>
<td>Binary region masks and their common observation mask.</td>
</tr>
<tr>
<td><code>output.topology.componentCounts</code>, <code>output.topology.holeCounts</code>, <code>output.topology.validity</code></td>
<td><code>uint32</code>, one row per member in each view</td>
<td>Counts of four-connected foreground components and eight-connected background holes, with an exactness flag.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>Five one-row <code>uint32</code> views</td>
<td><code>complete</code>, <code>converged</code>, <code>iterationCount</code>, <code>iterationLimitReached</code> and <code>validCount</code>.</td>
</tr>
</tbody>
</table>
<p>Background groups touching the grid edge or an unobserved cell are exterior. Each member
uses two connected-component solves, with <code>maximumIterations</code> from 1 to 64 per solve
(default 16). <code>iterationCount</code> is the greatest executed round count across the solves.
An exhausted solve leaves counts for its current partitions and clears that member's
topology validity. Boxplot depth and masks remain usable on a nonempty domain. Both
<code>complete</code> and <code>converged</code> require a nonempty domain and all solves to settle.
<code>validCount</code> counts common observed cells with usable settings. Empty common support or
invalid packed settings give NaN depths, <code>CONTOUR_BOXPLOT_MISSING_MEMBER</code> ranks and median
member, and <code>iterationCount = 1</code> for the empty solves' stabilization round. Other outputs are zero.</p>
<p>Output binding ranges must be disjoint after alignment and use separate buffers from
the inputs. The largest pair-indicator binding is 241 × 65,536 float32 values. Actual
binding and dispatch limits depend on the WebGPU device. The contributor uses published
<code>GPUMatMul</code> for binary overlap and accepted-pair totals, <code>GPURasterConnectedComponents</code>
for the two partitions per member, and published <code>GPUReduction</code> for topology counts.</p>
<p>{/* lens:GPUContourBoxplot */}</p>
<h3 id="addcontourboxplotvectorrecipe"><code>addContourBoxplotVectorRecipe</code></h3>
<p>{/* lens:addContourBoxplotVectorRecipe */}</p>
<p>Import <code>addContourBoxplotVectorRecipe</code> from <code>@luma-contributors/analysis/raster-analysis</code>.
Add a <code>GPUContourBoxplot</code> to the graph, then call
<code>addContourBoxplotVectorRecipe(graph, {input: boxplot, output})</code> before compiling. The
recipe uses the producer's construction-time lattice in both ESM and CommonJS. If
supplied with a producer, <code>grid</code> must match its dimensions, affine, pixel interpretation
and declared CRS. To use <code>GPUContourBoxplotOutput</code> views directly, provide their <code>grid</code> and
keep vector destinations in buffers separate from upstream inputs that produce the masks
on replay. Vector destinations must have disjoint writable binding ranges. With a
producer, the recipe also checks them against its member values, member validity and
parameter views. Both input forms check them against the boxplot's raster output views.</p>
<p>Supply a caller-owned <code>GPURasterMaskPolygonsOutput</code> for each of <code>median</code>, <code>centralLower</code>,
<code>centralUpper</code>, <code>nonOutlierLower</code> and <code>nonOutlierUpper</code>. The optional <code>centralRegion</code> and
<code>nonOutlierEnvelope</code> ports polygonize their upper mask minus their lower mask. The recipe
supports up to 65,536 cells. Four-connected foreground on common observed support yields
closed cell-edge polygons with counter-clockwise shells and clockwise holes. Area and
point pixels use their original lattice placement. The key in <code>result.outputs.polygons</code>
identifies the source band. <code>polygonClassValue</code> is one and <code>sourceFeatureRows</code> gives each
polygon's first occupied row-major cell index. Only the median represents a single member.</p>
<p>The recipe returns <code>grid</code> and origin-relative <code>float32</code> positions in the planar affine
frame. <code>result.localOrigin</code> defaults to the affine translation. The affine and origin
must satisfy the <a href="#gpurastermaskpolygons">mask polygonizer's placement limits</a>, including
resolving edges within 1/16 cell. Pass <code>result.localOrigin</code> with the live geometry readback
to <code>materializeGPURasterMaskPolygonsGeoArrow</code> to recover absolute XY. The helper rejects
nonfinite coordinates or restored edges whose endpoints collapse in <code>float64</code>. Omit the
origin when materializing to retain local XY.</p>
<p>Each polygon port reports written and required counts for polygons, rings and vertices,
plus <code>overflow</code> and <code>complete</code>. Read the live prefixes and terminal offsets. When capacity
is insufficient the polygonizer drops a suffix of whole polygons. An empty stage publishes
zero counts and terminal offsets with <code>complete = 1</code>. Read <code>result.outputs.validCount</code> to
distinguish empty foreground from unavailable common support, including invalid boxplot
settings. <code>result.outputs.validity</code> is the borrowed observation mask in raster row order.
An enclosed missing cell can form a polygon hole even when the boxplot topology counts it
as exterior. <code>result.outputs.medianMember</code> borrows the median source row, or
<code>CONTOUR_BOXPLOT_MISSING_MEMBER</code> when the boxplot is unavailable. The named <code>boxplot</code> stage
borrows <code>complete</code>, <code>converged</code>, <code>iterationCount</code> and <code>iterationLimitReached</code> from the
producer. Its topology certificate can be zero while polygon stages are complete.</p>
<p>{/* parameters: GPUContourBoxplot generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpucontourboxplot-parameters"><code>GPUContourBoxplot</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUContourBoxplot</code>.</p>
<ul>
<li>Packer: <code>getGPUContourBoxplotParameterValues(parameters)</code>, writes <code>GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUContourBoxplotParameterValues</code>:</p>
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
<td><code>isovalue</code></td>
<td><code>number</code></td>
<td>Calibrated finite float32 threshold. Cells strictly above it belong to the iso-region.</td>
</tr>
<tr>
<td><code>epsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Strict upper bound on either directional mismatch fraction. Zero means exact containment.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastermaskpolygons"><code>GPURasterMaskPolygons</code></h2>
<p>Import <code>GPURasterMaskPolygons</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it with
<code>graph.add(new GPURasterMaskPolygons({grid, input, parameters, output}))</code>. Supply a packed raw
<code>uint32</code> buffer band in raster row order with identity calibration. Class zero is valid.
The reserved class <code>0xffffffff</code>, an optional packed <code>noDataValue</code> match, and a zero in
<code>input.validity</code> each exclude a cell.</p>
<p>The default four-connectivity joins cells along shared edges. For alternating diagonals, the
boundary walker switches cells only if they belong to the same region, so holes of a region that
touch at one corner have separate rings. Eight-connectivity also joins cells across corners and can
emit a ring that revisits a vertex. Handle those contacts before using the output as simple-feature
geometry.</p>
<p>The raster affine places area pixels at integer grid corners and point pixels at half-cell offsets
from their sample centers. In the output coordinate frame, shells are counter-clockwise and holes
clockwise. Each ring starts at the lexicographically smallest emitted XY, breaking ties by incoming
grid edge ID, and repeats the start to close. Polygons follow their first occupied row-major cell.
The shell precedes the holes, which are ordered by canonical edge ID. Collinear vertices are removed
along unbroken boundaries. Junction vertices are retained so neighboring polygons share the same
edge coordinates.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Live range</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x2</code></td>
<td><code>[0, vertexCount)</code> in the parameter frame</td>
</tr>
<tr>
<td><code>ringOffsets</code></td>
<td><code>uint32</code></td>
<td><code>[0, ringCount]</code>, indexing position rows</td>
</tr>
<tr>
<td><code>polygonOffsets</code></td>
<td><code>uint32</code></td>
<td><code>[0, count]</code>, indexing ring rows</td>
</tr>
<tr>
<td><code>polygonClassValue</code></td>
<td><code>uint32</code></td>
<td><code>[0, count)</code>, raw class per polygon</td>
</tr>
<tr>
<td><code>polygonArea</code></td>
<td><code>float32</code></td>
<td><code>[0, count)</code>, net area in square CRS units</td>
</tr>
<tr>
<td><code>sourceFeatureRows</code></td>
<td><code>uint32</code></td>
<td><code>[0, count)</code>, first occupied row-major cell index</td>
</tr>
</tbody>
</table>
<p>Positions have capacity <code>positions.length</code>. Ring and polygon capacities are their offset lengths
minus one for the terminal entry. The three polygon attributes need at least polygon capacity rows.
The raster may have up to 262,144 cells. For an N-cell mask, N polygon rows, N ring rows and 5N
positions suffice. The GPU writes the longest prefix of whole polygons that fits all three
capacities. Required counts are exact before capacity is applied and include closing vertices.
Use zero geometry capacities to query sizes. Supply one terminal entry in each offset view.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code>, <code>ringCount</code>, <code>vertexCount</code></td>
<td>Written polygons, rings and vertices.</td>
</tr>
<tr>
<td><code>requiredCount</code>, <code>requiredRingCount</code>, <code>requiredVertexCount</code></td>
<td>Totals before capacity truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when any polygon was dropped.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when all eligible regions were retained.</td>
</tr>
</tbody>
</table>
<p>Each status view is one <code>uint32</code> row. Empty frames have zero counts, zero terminal offsets,
<code>overflow = 0</code> and <code>complete = 1</code>. Status views can occupy distinct words in one buffer. Outputs
bound in the same dispatch require disjoint aligned binding ranges. Full geometry needs eight
storage bindings per shader stage.</p>
<p>Supply a 12-word float32 parameter buffer packed for the same grid with
<code>getGPURasterMaskPolygonsParameterValues({localOrigin, noDataValue}, grid)</code>. Use the packer for
nodata changes. It writes the final word as an exact uint32, including values above 2^24.
Input data and packed settings can change on each submission. The grid, connectivity, view shapes
and validity port presence are fixed at construction. The trace uses a fixed pointer-doubling
schedule derived from four side slots per cell. Four-connectivity retraces boundaries after
identifying their regions.</p>
<p>Only uniform affine cell area is supported. The lattice cell count is exact. <code>polygonArea</code>
multiplies that count by the absolute affine determinant packed as float32, with float32 rounding.
The packer requires normal float32 nonzero affine coefficients and cell area, a finite total
raster area, and unchanged orientation after packing. It rejects placement that is nonfinite or
cannot resolve cell edges within 1/16 cell. For a raster far from zero, use a nearby <code>localOrigin</code>
to preserve precision.</p>
<p>After reading the geometry and written counts, pass
<code>{positions, ringOffsets, polygonOffsets, count, ringCount, vertexCount}</code> to
<code>materializeGPURasterMaskPolygonsGeoArrow(readback, {localOrigin})</code>. The result has one native
<code>geoarrow.polygon</code> field named <code>geometry</code>. The live offsets become signed int32 lists and the
interleaved XY widens to float64. Keep class, area and provenance readbacks as separate attributes.
Pass the same origin as the packer to restore absolute coordinates. The helper rejects a restored
edge whose distinct endpoints collapse in float64. Omit the origin to retain local coordinates.</p>
<p>The polygonizer removes exactly collinear vertices. Add
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpurastermaskpolygonsimplification"><code>GPURasterMaskPolygonSimplification</code></a> to the same graph to
simplify shared boundaries at a distance tolerance.</p>
<p>{/* lens:GPURasterMaskPolygons */}</p>
<p>{/* parameters: GPURasterMaskPolygons generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastermaskpolygons-parameters"><code>GPURasterMaskPolygons</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterMaskPolygons</code>.</p>
<ul>
<li>Packer: <code>getGPURasterMaskPolygonsParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterMaskPolygonsParameterValues</code>:</p>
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
<td>Float64 origin subtracted from the affine before packing positions. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>noDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>Additional raw uint32 class to exclude. The reserved class 0xffffffff is always excluded.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastertopoints"><code>GPURasterToPoints</code></h2>
<p><code>GPURasterToPoints</code> emits one XY point per valid raster cell, in ascending raster row order. Pass
a <code>GPURasterMetadata</code> grid and a published <code>GPURasterBand</code> in <code>values</code>. The band may use a packed
buffer or a scalar texture with 32-bit channels and <code>Texture.SAMPLE</code>. The band can carry a
validity mask, native nodata sentinel, scale and offset. Zero validity, raw nodata, nonfinite raw
values and nonfinite calibrated values exclude a cell. The float32 sentinel is rounded to the
stored format. Integer nodata is compared in the native integer format. Retained integer samples
are converted to float32 before calibration, which may round large integers.</p>
<p>Allocate equal-capacity packed columns for <code>output.positions</code> (float32x2), <code>output.values</code>
(float32) and <code>output.ids</code> (uint32). The length of <code>output.ids</code> sets capacity. Each ID is
the original <code>row * grid.width + column</code> relative
to the supplied grid or tile. The tile affine already places it. Supply three distinct one-row
uint32 status views. <code>requiredCount</code> is the exact eligible count, <code>count</code> is the number of rows
written, and <code>overflow</code> is 1 when capacity omits eligible rows. Only the stable prefix
<code>[0, count)</code> is live. Tail bytes keep their prior contents. Three zero-length destinations
request counts only. Their views and the placement view still belong to the graph.</p>
<p>Allocate a six-word float32 <code>GPUParameterBuffer</code> and write
<code>getGPURasterToPointsParameterValues(grid, spatialContext)</code>. Import its view into the graph
and supply it as <code>parameters</code> when adding <code>new GPURasterToPoints({grid, values, spatialContext, parameters, output})</code> with <code>graph.add</code>. The packed order is
<code>[columnX, rowX, firstCenterX, columnY, rowY, firstCenterY]</code>. Area pixels use half-integer
indices and point pixels use integer indices. The affine may rotate, shear or reflect the grid.</p>
<p>Carry the contributor's resolved <code>spatialContext</code> and <code>coordinateReferenceSystem</code> with the
point columns. A planar relative storage origin is subtracted in binary64 before packing.
Add <code>localOrigin</code> in binary64 to recover full grid coordinates from the stored float32 XY.
A supplied planar frame inherits the grid CRS if it omits one. Explicit declarations must
agree with the normalized grid identifier or supplied definition. Root WKT identifiers must
agree and PROJJSON key order has no effect on identity. Distinct opaque definitions require
a shared authority to identify the same CRS. Geographic WKT and PROJJSON must establish
degrees on both horizontal axes. A recognized degree-based authority can fill in omitted
units. The frame inherits recognized WGS84, NAD83, NAD27 or ETRS89 datum identities and
refuses a conflicting datum. With only an unfamiliar authority, an explicit longitude-latitude
context declares already-degree coordinates. Placement applies the native affine without
CRS transformation or longitude wrapping.</p>
<p>Replay with updated band data, validity or packed placement while keeping the dimensions,
band metadata and coordinate frame fixed. Retain the frame grid used for each submission.
For axis-aligned grids, pass the full <code>output.positions</code> view and <code>output.status.count</code> to
<code>GPURasterSampling</code> as <code>positions</code> and <code>pointCount</code>. Pack sampling parameters separately using
the same grid and local origin.</p>
<p>The grid must have positive dimensions of at most 16,777,217 cells per axis, with at most
1,073,741,824 grid cells and point capacity rows. Device buffer, storage binding and dispatch
limits can be smaller. The packed axes must preserve a nonzero determinant and its sign.
On each axis the packer bounds the absolute sum of placement terms by 2^127. Nearby centers
can still round to the same float32 XY. An optional overview level must be a nonnegative safe
integer, and an optional <code>levelZeroOrigin</code> must contain two finite coordinates.</p>
<p>The shared band converter delegates native conversion to the published <code>GPURasterNeighborhood</code>
and <code>GPURasterTextureToBuffer</code>. A local exponent-bit check refines validity in place before
the published <code>GPUScan</code> assigns exclusive ranks. The scatter writes the bounded prefix
using those ranks. Scratch includes two full-grid canonicalization views, one full-grid rank
view and smaller scan hierarchy buffers. Declaration preflights seven storage bindings for
scatter, or five for the count-only status path.</p>
<p>{/* lens:GPURasterToPoints */}</p>
<p>{/* parameters: GPURasterToPoints generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastertopoints-parameters"><code>GPURasterToPoints</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterToPoints</code>.</p>
<ul>
<li>Packer: <code>getGPURasterToPointsParameterValues(grid, spatialContext?)</code>, writes <code>GPU_RASTER_TO_POINTS_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterToPointsParameterValues</code>:</p>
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
<td><code>coordinateSpace</code></td>
<td><code>GPUSpatialCoordinateSpace</code></td>
<td>-</td>
</tr>
<tr>
<td><code>metric</code></td>
<td><code>GPUSpatialMetric</code></td>
<td>-</td>
</tr>
<tr>
<td><code>units</code> (optional)</td>
<td><code>GPUSpatialUnit</code></td>
<td>-</td>
</tr>
<tr>
<td><code>sphereRadius</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>ellipsoid</code> (optional)</td>
<td><code>GPUSpatialEllipsoid</code></td>
<td>-</td>
</tr>
<tr>
<td><code>edgeModel</code> (optional)</td>
<td><code>GPUSpatialEdgeModel</code></td>
<td>Longitude/latitude only. Omitted means 'linear' (straight in degrees, RFC 7946). 'great-circle' means minor great-circle arcs on the context sphere.</td>
</tr>
<tr>
<td><code>datum</code> (optional)</td>
<td><code>string</code></td>
<td>Geodetic datum of longitude/latitude positions or of a planar frame's source. Recommended EPSG geographic codes: 'EPSG:4326' (WGS84), 'EPSG:4269' (NAD83), 'EPSG:4267' (NAD27), 'EPSG:4258' (ETRS89). Free ids such as 'GCJ-02' and 'BD-09' are allowed. Absent means undeclared, never defaulted. The library checks declarations where two contexts meet and never converts; two-input operators check their second side through an optional <code>&#x3C;side>SpatialContext</code> prop (see <code>resolveGPUSecondarySpatialContext</code>).</td>
</tr>
<tr>
<td><code>gridFamily</code> (optional)</td>
<td><code>string</code></td>
<td>Grid family when <code>coordinateSpace</code> is <code>discrete-grid</code>, for example <code>h3</code> or <code>quadbin</code>.</td>
</tr>
<tr>
<td><code>gridResolution</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed grid resolution when required by an operation.</td>
</tr>
<tr>
<td><code>frame</code> (optional)</td>
<td><code>GPUSpatialFrame</code></td>
<td>Identity of the planar frame positions were projected into, for example by <code>createGPULocalFrame</code>. Contexts whose frames have different ids are incompatible, so data projected around different origins is never mixed. Planar coordinate spaces only.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastersampling-and-gpurasterprofile"><code>GPURasterSampling</code> and <code>GPURasterProfile</code></h2>
<p>Both contributors accept a published <code>GPURasterBand</code> in <code>values</code>, including buffer and texture
storage. Band validity, native nodata and calibration are resolved by published raster primitives
before interpolation. <code>mask</code> filters additional cells; the legacy <code>noDataValue</code> applies only to a
bare value view, so a calibrated band value equal to that sentinel remains valid. Padded buffer
views are bounded to the grid, and borrowed validity is reread on every encoding.</p>
<p>Writable sampling and profile outputs must use buffers separate from inputs, including separate
imports of the same physical buffer. Construction errors name both conflicting ports: for example,
<code>output.values conflicts with values.storage.values</code>, or
<code>output.status.count conflicts with values.validity</code>. Bare raster views are named <code>values</code>; a
band's buffer and validity are named <code>values.storage.values</code> and <code>values.validity</code>. Optional masks,
point counts, polyline offsets, positions and parameters retain their own prop names in errors.
The same physical-buffer rules apply to raster algebra, isolines and isobands: separate graph
imports do not make a shared allocation independent. Writable outputs also require distinct physical
allocations. Algebra diagnostics preserve operand names (for example <code>output.values conflicts with a</code>),
band validity (<code>a.validity</code>), and stack indices (<code>stack[1].validity</code>) instead of private binding indices.</p>
<p><code>GPURasterSampling</code> samples a float32 raster at points ("extract raster values to points", draping,
tooltips). The pixel coordinate is <code>u = (x - minX) * (1 / cellWidth) - 0.5</code>, so integer <code>u</code> is a cell
centre; the extent, cell size, and row direction (row 0 at <code>maxY</code> for a north-up grid) come from the
<code>grid</code>. Points outside the closed extent (or with NaN coordinates) give NaN;
inside it, indices beyond the outermost centres clamp to the edge cell. <code>nearest</code> is the cell
containing the point (the <code>maxX</code>/<code>maxY</code> edge belongs to the last cell), <code>bilinear</code> uses the four
surrounding centres, <code>bicubic</code> is Catmull-Rom (<code>a = -0.5</code>) over the 4x4 support. A neighbour
participates only when both axis weights are nonzero, so a point on a cell centre returns that cell.
<code>noDataPolicy: 'propagate'</code> gives NaN when a participating neighbour is nodata; <code>'renormalize'</code> divides
the valid bilinear weights by their sum; bicubic with nodata in its support falls back to the bilinear
rule of the same policy. Nodata is NaN or an infinity, an optional finite <code>noDataValue</code>, or a zero <code>validity</code> flag.
<code>method</code>, <code>noDataPolicy</code>, and the packed grid placement are per-frame; <code>pointCount</code> is an optional per-frame active
count (rows beyond it are NaN and 0).</p>
<p><code>GPURasterProfile</code> builds elevation profiles along polylines (<code>positions</code> plus CSR <code>lineOffsets</code>)
at a per-frame <code>spacing</code> (planar distances in grid world units). Each line emits samples at
<code>0, s, 2s, ...</code> below its length plus the final vertex at exactly the length; a zero-length line emits
one sample, an empty line none. Outputs (any subset): sample positions, distances, values, line IDs,
cumulative gain and loss; per line: sample offsets (clamped to capacity), length, gain, loss, minimum,
and maximum over finite samples (gain and loss sum positive and negative differences between
consecutive finite samples); plus <code>status.count</code>, <code>status.overflow</code>, and <code>status.requiredCount</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPU_RASTER_SAMPLING_PARAMETER_LENGTH, GPURasterSampling, GPURasterProfile, getGPURasterSamplingParameterValues, getGPURasterProfileParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSampling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSampling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSampling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pointElevations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSampling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSampling>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineVertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lineOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> profileParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sampleValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampleValues'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sampleDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampleDistances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineGains</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lineGains'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineLosses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterProfile>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lineLosses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> samplingParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sampling'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_RASTER_SAMPLING_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterSampling</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, values: elevation, positions, parameters: samplingParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values: pointElevations, validity}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterProfile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid, values: elevation, positions: lineVertices, lineOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: profileParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sampleCapacity: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(sampleDistances.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sampleValues.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {status: {count, overflow}, sampleValues, sampleDistances, lineGains, lineLosses}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">samplingParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterSamplingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bicubic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">profileParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterProfileParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'bilinear'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, spacing: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span></code></pre>
<p>On projected rasters pass <code>localOrigin</code> (for example the raster corner) to either packer and
upload point <code>positions</code> and line <code>positions</code> relative to it; <code>samplePositions</code> come back relative to it.
Distances are unaffected.</p>
<p>Profile <code>sampleCapacity</code> must be a positive integer, at least 1, even for empty lines. When no
sample column is requested, supply it explicitly. With differently sized supplied sample columns,
set capacity to their minimum length as above (include every supplied sample column in the
minimum). The constructor automatically infers the minimum length across every supplied sample column. Four distance rows and two value rows require capacity 2.
After submission, slice the host values using the returned count:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sampleValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Readback of output.sampleValues.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Readback of output.status.count.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> readableValues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sampleValues.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, count);</span></span></code></pre>
<p><code>status.count</code> bounds the readable sample
prefix; offsets are clamped to capacity. Inside the capacity, unused position/distance/value
rows are NaN and line IDs are <code>GPU_RASTER_PROFILE_NO_LINE_ID</code>; cumulative gain/loss tails
are unwritten. Storage beyond <code>sampleCapacity</code> is untouched, even in oversized output views.</p>
<p>Sampling and profiles default to <code>noDataPolicy: 'propagate'</code>. A missing participating cell invalidates
the interpolated result.
<code>'renormalize'</code> instead redistributes surviving interpolation weights. Unknown policy or method
values are rejected by either parameter packer.</p>
<p>Nearest sampling and distance-field seeding use the same canonical float32 signed grid step.
The reciprocal supplies a candidate cell, corrected by comparing the original position with
cell edges in that position's coordinate frame. Interior ties belong to the next column/row in
the signed-step direction, including a negative row step. Sampling/profile keep their included
outermost extent edge by clamping to the last cell; distance-field seeding excludes it.</p>
<p>The profile pipeline uses parallel segmented scans over vertex distances and optional cumulative
gain/loss, plus a count scan and per-sample binary searches. Its tree summation order is fixed and
deterministic. When only status words are requested, it retains geometric length/count work and
omits locate/sample dispatches, raster staging and all sample-sized scratch. Counts therefore do
not depend on whether raster elevations are finite or NaN. <code>requiredCount</code> is before total output
capacity clamping but after the per-line limit; it is a lower bound on geometric demand when
<code>overflow</code> reports per-line truncation. Sample capacity must fit uint32 (at most 4,294,967,295).</p>
<h4 id="gpurastersampling"><code>GPURasterSampling</code></h4>
<p>Reads a raster at point positions with nearest, bilinear or bicubic interpolation, giving one value per point.</p>
<p><a href="/luma-contributors/fn/raster-sampling">View Raster sampling (result)</a></p>
<p>{/* parameters: GPURasterSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurastersampling-parameters"><code>GPURasterSampling</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSampling</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSamplingParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_SAMPLING_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSamplingParameterValues</code>:</p>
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
<td><code>method</code> (optional)</td>
<td><code>GPURasterSamplingMethod</code></td>
<td>Interpolation method. Defaults to <code>'bilinear'</code>.</td>
</tr>
<tr>
<td><code>noDataPolicy</code> (optional)</td>
<td><code>GPURasterSamplingNoDataPolicy</code></td>
<td>Nodata handling for bilinear and bicubic. Defaults to <code>'propagate'</code>.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to <code>[0, 0]</code> (absolute positions). Pass the raster or tile corner <code>[minX, minY]</code> for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-17">How it computes</h4>
<p>{/* lens:GPURasterSampling */}</p>
<p><a href="/luma-contributors/fn/raster-sampling">View Raster sampling (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-sampling">View Raster sampling (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-sampling">View Raster sampling (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-sampling">View Raster sampling (graph)</a></p>
<h4 id="gpurasterprofile"><code>GPURasterProfile</code></h4>
<p>Samples a raster along a polyline at a fixed spacing, giving elevation and distance per sample and total ascent per line.</p>
<p><a href="/luma-contributors/fn/raster-profile">View Raster profile (result)</a></p>
<p>{/* parameters: GPURasterProfile generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterprofile-parameters"><code>GPURasterProfile</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterProfile</code>.</p>
<ul>
<li>Packer: <code>getGPURasterProfileParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_PROFILE_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): The frame's grid; its width and height must match the contributor's.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterProfileParameterValues</code>:</p>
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
<td><code>method</code> (optional)</td>
<td><code>GPURasterSamplingMethod</code></td>
<td>Interpolation method. Defaults to <code>'bilinear'</code>.</td>
</tr>
<tr>
<td><code>noDataPolicy</code> (optional)</td>
<td><code>GPURasterSamplingNoDataPolicy</code></td>
<td>Nodata handling for bilinear and bicubic. Defaults to <code>'propagate'</code>.</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to <code>[0, 0]</code> (absolute positions). Pass the raster or tile corner <code>[minX, minY]</code> for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about <code>1.2e-7</code> of their distance from the origin (1.2 cm at 100 km).</td>
</tr>
<tr>
<td><code>spacing</code></td>
<td><code>number</code></td>
<td>Distance between samples along a line, in grid world units. Must be finite and positive.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-18">How it computes</h4>
<p>{/* lens:GPURasterProfile */}</p>
<p><a href="/luma-contributors/fn/raster-profile">View Raster profile (datum)</a></p>
<p><a href="/luma-contributors/fn/raster-profile">View Raster profile (formula)</a></p>
<p><a href="/luma-contributors/fn/raster-profile">View Raster profile (kernel)</a></p>
<p><a href="/luma-contributors/fn/raster-profile">View Raster profile (graph)</a></p>
<h2 id="gpuparticleadvection"><code>GPUParticleAdvection</code></h2>
<p>Moves particles through a vector field with midpoint steps and records each position in a trail ring buffer.</p>
<p><a href="/luma-contributors/fn/particle-advection">View Particle advection (result)</a></p>
<p>Advects particles through a 2D vector field (wind, ocean currents, flow directions) one frame per
encoding, with an optional trail ring buffer that a <code>PathLayer</code> or <code>LineLayer</code> can draw without CPU
readback. Unlike screen-space fading trails, the trails are in data space, so they survive panning
and zooming.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParticleAdvection, getGPUParticleAdvectionParameterValues, getGPUParticleAdvectionUint32ParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> velocities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'velocities'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'state'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'state'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ages'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> generations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'state'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'generations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> previousPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'previousPositions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> speeds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'speeds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> trailPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUParticleAdvection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'trails'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> frame</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'wind'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'wind-words'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParticleAdvection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    velocities, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x2'>, (u, v) per cell, row 0 = smallest y</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">360</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    uint32Parameters: words.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    state: {positions, ages, generations}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// particleCount rows each, updated in place</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      previousPositions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional: segment start for a LineLayer</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      speeds, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional: colour by speed</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      trails: {positions: trailPositions, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional ring, particleCount * 16 rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Every frame, no recompile:</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUParticleAdvectionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {fieldPlacement: {origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}, timeStep: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 60</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, speedScale: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, dropRate: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.003</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">360</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  )</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">words.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUParticleAdvectionUint32ParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, frame, maximumAge: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">120</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, reset: frame </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<ul>
<li>Each frame takes one RK2 (midpoint) step with <code>h = timeStep * speedScale</code>, sampling the field by
manual bilinear interpolation between cell centres (no filterable float texture needed).</li>
<li>A particle respawns inside <code>spawnBounds</code> (default: the field bounds) when <code>reset</code> is set, its age
reaches <code>maximumAge</code> (0 disables ageing), any sample leaves the field or touches a NaN cell, it is
slower than <code>minimumSpeed</code>, or a per-frame drop test fires with probability <code>dropRate</code>. On <code>reset</code>
ages are staggered so particles do not all expire together.</li>
<li>Exact replays: random numbers come from a Philox 4x32-10 counter generator, keyed
<code>(seed, particle, generation)</code> for spawn positions and <code>(seed, particle, frame)</code> for drop tests,
with no persistent RNG state. The same parameter sequence replays bit for bit.</li>
<li>Trails: particle <code>i</code> owns rows <code>i * L</code> to <code>i * L + L - 1</code>; frame <code>f</code> writes slot <code>f % L</code> (newest),
the oldest is <code>(f + 1) % L</code>. A respawn fills the whole ring with the spawn position.</li>
<li>State is updated in place: every invocation touches only its own particle, so no ping-pong copy is
needed.</li>
</ul>
<h4 id="how-it-computes-19">How it computes</h4>
<p>{/* lens:GPUParticleAdvection */}</p>
<p><a href="/luma-contributors/fn/particle-advection">View Particle advection (datum)</a></p>
<p><a href="/luma-contributors/fn/particle-advection">View Particle advection (formula)</a></p>
<p><a href="/luma-contributors/fn/particle-advection">View Particle advection (kernel)</a></p>
<p><a href="/luma-contributors/fn/particle-advection">View Particle advection (graph)</a></p>
<p>{/* parameters: GPUParticleAdvection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuparticleadvection-parameters"><code>GPUParticleAdvection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUParticleAdvection</code>.</p>
<ul>
<li>Packer: <code>getGPUParticleAdvectionParameterValues(settings, fieldSize)</code>, writes <code>GPU_PARTICLE_ADVECTION_PARAMETER_LENGTH</code> (12) <code>float32</code> values.
<ul>
<li><code>fieldSize</code> (<code>readonly [number, number]</code>): <code>[width, height]</code> of the field in cells, used for the default spawn bounds.</li>
</ul>
</li>
<li>Packer: <code>getGPUParticleAdvectionUint32ParameterValues(settings)</code>, writes <code>GPU_PARTICLE_ADVECTION_UINT32_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUParticleAdvectionParameterValues</code>:</p>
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
<td>Planar origin subtracted in binary64 before packing. State, previous positions and trails stay local across frames; upload initial positions as world minus this origin before narrowing. Add it back in binary64 on readback. Keep it fixed until reset. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Field raster placement with an outer-corner <code>origin</code> and <code>cellSize</code>. Positive cellHeight puts row zero on the smallest-y side; signed sizes set index direction. Cell <code>(i, j)</code> is centered at <code>origin + (i + 0.5, j + 0.5) * cellSize</code>. A cell size that is zero or not finite throws.</td>
</tr>
<tr>
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Time step of this frame, in the time unit of the field velocities.</td>
</tr>
<tr>
<td><code>speedScale</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier on the time step, for example a playback speed. Defaults to 1.</td>
</tr>
<tr>
<td><code>dropRate</code> (optional)</td>
<td><code>number</code></td>
<td>Probability in <code>[0, 1]</code> that a particle respawns this frame regardless of age. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumSpeed</code> (optional)</td>
<td><code>number</code></td>
<td>Particles slower than this (world units per time unit, after <code>speedScale</code>) respawn. Defaults to 0.</td>
</tr>
<tr>
<td><code>spawnBounds</code> (optional)</td>
<td><code>readonly [number, number, number, number]</code></td>
<td>Respawn rectangle <code>[minX, minY, maxX, maxY]</code>. Defaults to the field bounds. Particles spawned outside the field respawn again on the next frame.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUParticleAdvectionUint32ParameterValues</code>:</p>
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
<td><code>seed</code></td>
<td><code>number</code></td>
<td>Random seed. Every random decision is a pure function of the seed and particle counters.</td>
</tr>
<tr>
<td><code>frame</code></td>
<td><code>number</code></td>
<td>Frame counter. Keys the per-frame drop test and selects the trail ring slot <code>frame % L</code>.</td>
</tr>
<tr>
<td><code>maximumAge</code></td>
<td><code>number</code></td>
<td>Particles respawn when their age reaches this many frames. <code>0</code> disables ageing.</td>
</tr>
<tr>
<td><code>reset</code> (optional)</td>
<td><code>boolean</code></td>
<td>When true, every particle respawns with generation 0 and a staggered age, which initialises the state buffers. Pass it on the first frame and whenever the scene is reset.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpulineintegralconvolution"><code>GPULineIntegralConvolution</code></h2>
<p>Smears seeded white noise along the streamlines of a vector field, giving a 0 to 1 texture that shows flow direction.</p>
<p><a href="/luma-contributors/fn/line-integral-convolution">View Line integral convolution (result)</a></p>
<p>Line integral convolution: smears white noise along the streamlines of a vector field so the flow
direction is visible everywhere. Output is a float raster in <code>[0, 1]</code> (plus an optional <code>r32float</code>
texture and a speed raster) for a <code>BitmapLayer</code>, typically modulated by a speed colour ramp.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPULineIntegralConvolution, makeGPURasterMetadata, getGPULineIntegralConvolutionParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> velocities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULineIntegralConvolution>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'velocities'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULineIntegralConvolution>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> speeds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULineIntegralConvolution>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'speeds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> texture</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPULineIntegralConvolution>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'texture'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> frame</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">360</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 512</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], rowDirection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'north'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPULineIntegralConvolution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    velocities, fieldWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">360</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, fieldHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    stepCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// steps per direction</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32, 16</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    uint32Parameters: words.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32, 4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {values, speeds, texture}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fieldPlacement</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPULineIntegralConvolutionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldPlacement,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    stepLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// output pixels</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    period: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// animated ripple, in steps; 0 = static LIC</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    phase: frame </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 30</span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"> // advance every frame to make the texture flow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>LIC checks the RK2 midpoint <strong>and landing velocity</strong> before accumulating landing noise.
For noise <code>[0, 1]</code>, step <code>.75</code>, one step per direction and a static Hann kernel (center weight 1, landing weight 0.5), the first
pixel is 0 with only one supported field cell, versus <code>1/3</code> with two supported field cells.
The landing outside field support contributes neither a sample nor a weight.
By default, the packer retains world-frame origins (<code>localOrigin: [0, 0]</code>). Supply
<code>localOrigin: [grid.affine[2], grid.affine[5]]</code> to subtract a common origin in binary64
before float32 upload. For example:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPULineIntegralConvolutionParameterValues, makeGPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fieldPlacement</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_000.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9_999_999.875</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10_000_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> worldPacket</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPULineIntegralConvolutionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({fieldPlacement}, grid);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// First eight words: [10000000, 10000000, 1, -1, 10000000, 10000000, 0.5, -0.5].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localPacket</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPULineIntegralConvolutionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  fieldPlacement, localOrigin: [grid.affine[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], grid.affine[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// First eight words: [0.25, -0.125, 1, -1, 0, 0, 0.5, -0.5].</span></span></code></pre>
<p>The output grid's affine maps <code>(column + 0.5, row + 0.5)</code> for area pixels or <code>(column, row)</code>
for point pixels to world coordinates. Rotation, reflection and shear follow the affine. Values
and speeds use row-major grid order. Texture texel <code>(column, row)</code> receives the corresponding
buffer value. Noise is indexed by output column and row, so changing grid orientation changes
where a given seeded noise pixel lands in world space.</p>
<p>The constructor and frame parameter packer reject <code>grid.affine</code> when its packed float32
linear coefficients have a normalized determinant below
<code>GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT</code> (2⁻¹², or 0.000244140625).
For affine <code>[a, b, c, d, e, f]</code>, the ratio is <code>|a*e - b*d| / (|a*e| + |b*d|)</code>.
A zero denominator is treated as zero. Orthogonal axes have a ratio of 1. The limit bounds
cancellation in the determinant. For near-cancelling velocity terms, LIC subtracts the adjugate
products as aligned integer significands before rounding. This can recover a lost pixel-axis
component or replace a spurious component with exact zero. When both computations give zero on
every suspect axis, LIC keeps the ordinary normalization. The step is normalized to <code>stepLength</code>
in output pixel units, with up to 256 RK2 steps in each direction.</p>
<p>LIC scales the sampled velocity by a power of two before computing its norm when squaring
risks underflow or overflow. The threshold and optional float32 centre speeds use world units.
On the scaled path, the inverse affine uses the original signed velocity components so a small
component can still influence the pixel step on an anisotropic grid. A speed that clearly exceeds
the float32 range is written as positive infinity, and tracing can continue with the finite
sampled components. At the float32 overflow rounding boundary, the scaled norm can produce a
nearby finite speed or positive infinity. The speed threshold uses the result of that computation.</p>
<p>The speed guard runs after bilinear interpolation. On devices that flush subnormal products,
sampling midway between two cells with velocity <code>(2^-126, 0)</code> can yield zero because each
half-weighted component is <code>2^-127</code>. Subnormal sampled components or speeds can also flush to
zero. Zero speed stops tracing.</p>
<p>Field and output grid axes each admit 1–65,535 cells, subject to storage binding limits.</p>
<p>The source field still uses signed cell sizes and an outer-corner origin. Its velocity components
use world axes. Repack a changed output affine without recompiling when the grid dimensions and
pixel interpretation stay fixed. Scalar LIC values need no coordinate reconstruction.
For particle and streamline positions, subtract the captured common <code>localOrigin</code> from binary64
world coordinates <strong>before</strong> creating float32 upload arrays. Retain particle state, previous
positions and trail history in that local frame across submissions. Restore world positions in
binary64 after readback, e.g. <code>worldX = Number(localX) + localOrigin[0]</code>; adding the origin to a
float32 history between steps loses the precision this frame preserves.</p>
<ul>
<li>Noise is Philox white noise per output pixel keyed by <code>(seed, column, row)</code>; the kernel is a Hann
window, optionally times an animated ripple <code>0.5 * (1 + cos(2 * pi * (s / period - phase)))</code>.</li>
<li>Streamlines step along the normalised field (RK2) and stop at the field or output edge, NaN data,
or zero speed or speeds strictly below <code>minimumSpeed</code>. A positive landing speed equal to
the threshold still contributes noise. Pixels whose centre has no data are NaN. LIC transforms
world velocity by the inverse linear affine and normalizes it to <code>stepLength</code> measured along
the output grid's pixel axes.</li>
<li>The output extent is independent of the field, so a viewport renders at screen resolution from a
coarse field.</li>
</ul>
<h4 id="how-it-computes-20">How it computes</h4>
<p>{/* lens:GPULineIntegralConvolution */}</p>
<p><a href="/luma-contributors/fn/line-integral-convolution">View Line integral convolution (datum)</a></p>
<p><a href="/luma-contributors/fn/line-integral-convolution">View Line integral convolution (formula)</a></p>
<p><a href="/luma-contributors/fn/line-integral-convolution">View Line integral convolution (kernel)</a></p>
<p><a href="/luma-contributors/fn/line-integral-convolution">View Line integral convolution (graph)</a></p>
<p>{/* parameters: GPULineIntegralConvolution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulineintegralconvolution-parameters"><code>GPULineIntegralConvolution</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPULineIntegralConvolution</code>.</p>
<ul>
<li>Packer: <code>getGPULineIntegralConvolutionParameterValues(settings, grid)</code>, writes <code>GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH</code> (16) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>RasterGridAffine</code>): Output grid. Repack to change its affine, keeping dimensions and pixel interpretation fixed.</li>
</ul>
</li>
<li>Packer: <code>getGPULineIntegralConvolutionUint32ParameterValues(settings?)</code>, writes <code>GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULineIntegralConvolutionParameterValues</code>:</p>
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
<td>Common origin subtracted from the field and grid origins in binary64 before packing. Defaults to [0, 0]. Use [grid.affine[2], grid.affine[5]] for precise relative placement.</td>
</tr>
<tr>
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Field placement uses an outer-corner <code>origin</code> and signed <code>cellSize</code>. Sample <code>(column, row)</code> is at origin + <code>(column + 0.5, row + 0.5)</code> times cell size. Positive cellHeight places row zero at the smallest y; signed cell sizes set the direction of increasing indices. Zero or non-finite sizes throw. The field is sampled bilinearly between centers, with edge clamping inside its half-open outer bounds.</td>
</tr>
<tr>
<td><code>stepLength</code> (optional)</td>
<td><code>number</code></td>
<td>Streamline step in output pixel units measured along the output grid's axes. Defaults to 0.5. The step follows the field in world space.</td>
</tr>
<tr>
<td><code>minimumSpeed</code> (optional)</td>
<td><code>number</code></td>
<td>A streamline stops where the field is slower than this. Defaults to 0.</td>
</tr>
<tr>
<td><code>phase</code> (optional)</td>
<td><code>number</code></td>
<td>Animation phase in kernel periods; advance it every frame to make the texture flow. Defaults to 0.</td>
</tr>
<tr>
<td><code>period</code> (optional)</td>
<td><code>number</code></td>
<td>Ripple period in steps. <code>0</code> disables the animated ripple (static LIC). Defaults to 0.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the white noise. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPULineIntegralConvolutionUint32ParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the white noise. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpustreamlines"><code>GPUStreamlines</code></h2>
<p>Traces evenly spaced streamlines from jittered seeds of a vector field and prunes them to a separation distance.</p>
<p><a href="/luma-contributors/fn/streamlines">View Evenly spaced streamlines (result)</a></p>
<p>Evenly spaced streamlines (after Jobard and Lefer) whose pruning is resolved by a random priority
per seed instead of processing order, so the result is deterministic. Output is CSR polylines for a
<code>PathLayer</code>.
<code>GPUStreamlinesOperation</code> and <code>CPUStreamlinesOperation</code> publish accepted seed-row IDs in ascending
order and use the same CSR layout: <code>lineOffsets</code> delimit the lines in <code>positions</code>, with counts
and status words describing the published result. The CPU form integrates in float64 and rounds
positions once to float32. Compare positions with absolute tolerance <code>3e-5</code> times placement
magnitude; near field or occupancy-grid boundaries, integer selections can differ between forms,
including accepted IDs, offsets and counts. The horizontal-flow oracle fixture is a numerical
regression for its specified scene with absolute coordinate tolerance <code>5e-4</code>.
Optional <code>candidates</code> exposes the traced
positions before compaction and four span words per seed: backward/forward traced counts,
then backward/forward kept counts. Kept spans for rejected seeds are not a portable CPU/GPU
comparison; accepted seeds and the full traced coordinates have independent reference checks.
Omitting the candidate diagnostics preserves the compact output.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUStreamlines, getGPUStreamlinesParameterValues, getGPUStreamlinesUint32ParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> velocities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'velocities'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ids</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ids'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'requiredCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lines'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'candidateOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lineOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'lineOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positionCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positionCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> iterationLimitReached</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUStreamlines>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'iterationLimitReached'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUStreamlines</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    velocities, fieldWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">360</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, fieldHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    gridWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gridHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// occupancy grid; its cell is the separation distance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    seedColumns: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, seedRows: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">45</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, stepsPerDirection: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">60</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32, 12</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    uint32Parameters: words.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32, 4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      lines: {ids, status: {count, overflow, requiredCount, candidateOverflow}}, lineOffsets, positions, positionCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {iterationLimitReached}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUStreamlinesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    fieldPlacement: {origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    gridPlacement: {origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">180</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">90</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    stepLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">words.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUStreamlinesUint32ParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, minimumPoints: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<ul>
<li>Seeds form a Philox-jittered lattice over the grid extent; each is traced <code>L</code> RK2 steps backward and
forward. Priorities are Philox keys with ties toward the lower seed index.</li>
<li>The result equals a greedy pass in descending priority: reject a line whose seed cell is occupied,
cut each direction before its first occupied cell, accept it if it keeps <code>minimumPoints</code> points,
and occupy its cells. The GPU reaches it in at most <code>maximumIterations</code> GPU-gated rounds of claim (<code>atomicMax</code> of
keys over the cells a line can still keep) and decide (accept lines that win all their cells);
<code>status.iterationLimitReached</code> is 1 if rounds ran out (undecided lines are dropped).</li>
<li>Published lines are in ascending seed order: line <code>i</code> is <code>positions[lineOffsets[i] .. lineOffsets[i + 1])</code>.
<code>lines.status.overflow</code> is 1 when lines were dropped because the line or point capacity was full.</li>
<li>Optional <code>lines.status.candidateOverflow</code> is 1 when the pruning budget leaves undecided seeds;
it is independent of final capacity. <code>requiredCount</code> counts decided accepted lines and is then
a lower bound. The CPU twin and both operation forms honor <code>maximumIterations</code> (default 32)
and expose the same flags. <code>GPU_STREAMLINES_CANDIDATE_UNCONVERGED</code> (1) replaces the old
overflow bit-2 constant; a zero final-capacity flag alone does not establish completeness.</li>
<li>In the 16×1 constant eastward-field fixture (three seed columns, seed 3, two steps,
capacity three lines/15 positions), <code>[count, overflow, candidateOverflow]</code> is <code>[2, 0, 1]</code>
at budget 1 and <code>[3, 0, 0]</code> at budget 32. Read <code>candidateOverflow</code> even when capacity fits.
<code>count</code> bounds the active lines; every remaining offset repeats <code>positionCount</code>.
For one line with three positions and five line slots, offsets are <code>[0,3,3,3,3,3]</code>.
Only <code>positions[0..positionCount)</code> is the readable position prefix; its tail is unspecified.</li>
<li>Optional <code>candidates</code> outputs expose the traced lines before pruning, for diagnostics.</li>
</ul>
<p>Both operation forms capture iteration budgets and nested output bindings once at construction,
including inherited getters. Mutating the original JavaScript maps later does not change the
operation; changes to bound buffer contents still apply on each execution.</p>
<h4 id="how-it-computes-21">How it computes</h4>
<p>{/* lens:GPUStreamlines */}</p>
<p><a href="/luma-contributors/fn/streamlines">View Evenly spaced streamlines (datum)</a></p>
<p><a href="/luma-contributors/fn/streamlines">View Evenly spaced streamlines (kernel)</a></p>
<p><a href="/luma-contributors/fn/streamlines">View Evenly spaced streamlines (graph)</a></p>
<p>{/* parameters: GPUStreamlines generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpustreamlines-parameters"><code>GPUStreamlines</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUStreamlines</code>.</p>
<ul>
<li>Packer: <code>getGPUStreamlinesParameterValues(settings)</code>, writes <code>GPU_STREAMLINES_PARAMETER_LENGTH</code> (12) <code>float32</code> values.</li>
<li>Packer: <code>getGPUStreamlinesUint32ParameterValues(settings?)</code>, writes <code>GPU_STREAMLINES_UINT32_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUStreamlinesParameterValues</code>:</p>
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
<td>Planar origin subtracted before packing both placements. All returned positions, including candidates, are local; add this origin in binary64 on readback. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>fieldPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Field placement uses an outer-corner <code>origin</code> and signed <code>cellSize</code>. Sample <code>(column, row)</code> is at origin + <code>(column + 0.5, row + 0.5)</code> times cell size. Positive cellHeight puts row zero at the smallest y; signed cell sizes determine the direction of increasing indices. Zero or non-finite sizes throw. Sampling is bilinear between centers, clamped inside the outer bounds. No grid affine changes this placement.</td>
</tr>
<tr>
<td><code>gridPlacement</code></td>
<td><code>FlowRasterPlacement</code></td>
<td>Occupancy grid placement. The cell size is the separation distance between streamlines; seeds and traced points stay inside the grid. Cell <code>(column, row)</code> is the half-open rectangle from origin + <code>(column, row)</code> times cell size to origin + <code>(column + 1, row + 1)</code> times cell size. Both cell sizes must be positive. Both cell sizes must also have finite float32 reciprocals.</td>
</tr>
<tr>
<td><code>stepLength</code></td>
<td><code>number</code></td>
<td>Integration step in world units.</td>
</tr>
<tr>
<td><code>minimumSpeed</code> (optional)</td>
<td><code>number</code></td>
<td>A streamline stops where the field is slower than this. Defaults to 0.</td>
</tr>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the jittered seed lattice and the line priorities. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumPoints</code> (optional)</td>
<td><code>number</code></td>
<td>Streamlines with fewer points after trimming are rejected. Defaults to 2.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUStreamlinesUint32ParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the jittered seed lattice and the line priorities. Defaults to 0.</td>
</tr>
<tr>
<td><code>minimumPoints</code> (optional)</td>
<td><code>number</code></td>
<td>Streamlines with fewer points after trimming are rejected. Defaults to 2.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuchangedetection"><code>GPUChangeDetection</code></h2>
<p>Subtracts the before slice from the after slice for each band; here near-infrared and shortwave-infrared reflectance around the fire.</p>
<p><a href="/luma-contributors/fn/change-detection">View Change detection (result)</a></p>
<p><code>GPUChangeDetection</code> computes per-cell change statistics over a dense float32 stack of time slices
indexed <code>(cell * sliceCount + slice) * bandCount + band</code> (cell-major, like <code>GPUTemporalReduction</code>).
A sample is missing when it is not finite (NaN or an infinity) or when the optional per-observation
<code>observationMask</code> view (<code>cell * sliceCount + slice</code>, for example a per-date cloud mask) is zero for it, the
rule of the raster time-series contributors. The modes are selected at compile time by which outputs are present; each
present output group adds one compute node (<code>two-slice</code>, <code>multiband</code>, <code>t-test</code>, <code>sen-slope</code>,
<code>mann-kendall</code>), and one thread handles one cell with fixed-order loops, so results are
deterministic and no atomics are used.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPU_CHANGE_DETECTION_PARAMETER_LENGTH, GPUChangeDetection, getGPUChangeDetectionParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> stack</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'slices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cellCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sliceCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> difference</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'difference'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> logRatio</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'logRatio'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tStatistic</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'tStatistic'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tPValue</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'tPValue'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> senSlope</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'senSlope'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mannKendallS</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mannKendallS'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> significance</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChangeDetection>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'significance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'change-parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_CHANGE_DETECTION_PARAMETER_LENGTH</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChangeDetection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    slices: stack, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// cellCount * sliceCount float32 rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sliceCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {difference, logRatio, tStatistic, tPValue, senSlope, mannKendallS, significance}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  getGPUChangeDetectionParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({beforeSlice: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, afterSlice: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, splitSlice: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, alpha: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<ul>
<li><code>compile-time</code>: <code>cellCount</code>, <code>sliceCount</code> (2 to 256, at most 64 with <code>senSlope</code>), <code>bandCount</code>
(default 1), the optional cell <code>mask</code>, <code>significanceSource</code>, and which outputs exist.</li>
<li><code>per frame</code> (parameter buffer, no rebuild): <code>beforeSlice</code>, <code>afterSlice</code>, <code>epsilon</code>, <code>alpha</code>,
<code>splitSlice</code>.</li>
<li>Two-slice outputs (any <code>bandCount</code>, <code>cellCount * bandCount</code> rows): <code>difference</code> (after minus
before), <code>logRatio</code> (<code>ln((after + epsilon) / (before + epsilon))</code>, NaN when either side is
<code>&#x3C;= -epsilon</code>) and <code>percentChange</code> (<code>100 * (after - before) / |before|</code>, NaN when before is 0).
When either value reaches 2^100 the kernel scales both by the same power of two before the
subtraction, so intermediate overflow cannot occur and the result equals the direct expression
whenever that is finite.</li>
<li>Welch t-test between slices <code>[0, splitSlice)</code> and <code>[splitSlice, sliceCount)</code>: <code>tStatistic</code>,
<code>tDegreesOfFreedom</code> (Welch-Satterthwaite) and two-sided <code>tPValue</code>. Missing slices are dropped; each
group needs 2 valid slices and a positive standard error. Variance is two-pass in the ordinary
range. For extreme within-group spreads, the kernel recomputes the centered means and squares
the residuals in common power-of-two units. It also normalizes extreme squared standard-error
contributions by their maximum before calculating degrees of freedom. The p-value is the
regularized incomplete beta <code>I_x(df / 2, 1 / 2)</code>, <code>x = df / (df + t^2)</code>, by continued
fraction (at most 64 iterations) with a Stirling log-gamma, in float32 (about 1e-4 absolute for
<code>df</code> up to 254).</li>
<li><code>senSlope</code>: exact Theil-Sen median of the pairwise slopes over valid slices, by in-thread bounded
max-heap selection. <code>O(T^2 log T)</code> per cell, so <code>sliceCount &#x3C;= 64</code>.</li>
<li><code>mannKendallS</code> (<code>sint32</code>, integer exact), <code>mannKendallZ</code> and <code>mannKendallP</code>: tie-corrected
variance, <code>Z = (S - sign(S)) / sqrt(var)</code>, <code>p = erfc(|Z| / sqrt(2))</code> (Numerical Recipes <code>erfcc</code>,
relative error below 1.2e-7). Fewer than 2 valid slices give NaN; all values tied give Z 0, p 1.</li>
<li>Multiband (<code>bandCount >= 2</code>, at most 16): <code>changeMagnitude</code> (Euclidean norm of the band
difference vector, scaled before squaring for extreme differences) and <code>changeDirection</code>
(float32 <code>atan2(d1, d0)</code> for 2 bands). With 3 to 16 bands, direction is a uint32 sign code
with bit <code>b</code> set for an increase and bit <code>16 + b</code> for a decrease. If any band is missing,
the direction is NaN or <code>0xffffffff</code>, depending on its format.</li>
<li><code>significance</code> (uint32): 1 significant increase, 2 significant decrease, 0 otherwise, from the
t-test p-value (default) or Mann-Kendall p-value (<code>significanceSource: 'mann-kendall'</code>) below
<code>alpha</code>; the sign follows the t statistic or S.</li>
<li>Masked cells write NaN (float), 0 (<code>mannKendallS</code>, <code>significance</code>) or <code>0xffffffff</code> (multiband
direction code).</li>
</ul>
<h4 id="how-it-computes-22">How it computes</h4>
<p>{/* lens:GPUChangeDetection */}</p>
<p><a href="/luma-contributors/fn/change-detection">View Change detection (datum)</a></p>
<p><a href="/luma-contributors/fn/change-detection">View Change detection (formula)</a></p>
<p><a href="/luma-contributors/fn/change-detection">View Change detection (kernel)</a></p>
<p><a href="/luma-contributors/fn/change-detection">View Change detection (graph)</a></p>
<p>{/* parameters: GPUChangeDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuchangedetection-parameters"><code>GPUChangeDetection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUChangeDetection</code>.</p>
<ul>
<li>Packer: <code>getGPUChangeDetectionParameterValues(settings)</code>, writes <code>GPU_CHANGE_DETECTION_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUChangeDetectionParameterValues</code>:</p>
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
<td><code>beforeSlice</code></td>
<td><code>number</code></td>
<td>Slice index of the "before" slice for two-slice comparisons. Out of range makes them NaN.</td>
</tr>
<tr>
<td><code>afterSlice</code></td>
<td><code>number</code></td>
<td>Slice index of the "after" slice for two-slice comparisons. Out of range makes them NaN.</td>
</tr>
<tr>
<td><code>epsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Denominator guard of the log ratio. Defaults to <code>1e-6</code>.</td>
</tr>
<tr>
<td><code>alpha</code> (optional)</td>
<td><code>number</code></td>
<td>Two-sided significance level for the <code>significance</code> class. Defaults to <code>0.05</code>.</td>
</tr>
<tr>
<td><code>splitSlice</code> (optional)</td>
<td><code>number</code></td>
<td>First slice of the "after" group of the Welch t-test: slices <code>[0, splitSlice)</code> are "before" and <code>[splitSlice, sliceCount)</code> are "after". Must be in <code>[1, sliceCount - 1]</code>. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterextremapyramid"><code>GPURasterExtremaPyramid</code></h2>
<p>Builds a min and max mip chain of a raster band, each cell holding the extremes of its pixel block.</p>
<p><a href="/luma-contributors/fn/extrema-pyramid">View Extrema pyramid (result)</a></p>
<p>An exact min/max mip chain (Tevs et al. 2008 maximum mipmaps) for conservative ray skipping. The
<a href="/luma-contributors/docs/api/gpu-terrain">GPU Terrain</a> sight-line and point-horizon contributors use it for
<code>traversal: 'pyramid'</code>.</p>
<ul>
<li><strong>Grid and outputs.</strong> The raster is <code>grid</code> (a <code>GPURasterMetadata</code>; its width and height size the
pyramid, cells live in pixel index space so no cell size applies). The caller-owned views go in
<code>output</code> (<code>GPURasterExtremaPyramidViews</code>): <code>maximum</code>, <code>minimum</code>, or one <code>combined</code> view of
<code>2 * layout.length</code> floats. With <code>combined</code>, <code>pyramid.output</code> (a <code>GPURasterExtremaPyramidOutput</code>,
<code>{layout, combined}</code>) is what the consumers take as their <code>pyramid</code> prop.</li>
<li><strong>Levels.</strong> Level <code>L</code> has blocks of <code>firstBlockSize·2^L</code> pixels (default 4), down to 1×1 or
<code>levelCount</code>. Levels are packed into one float32 view per extremum, with offsets from
<code>getGPURasterExtremaPyramidLayout(grid, options)</code>.</li>
<li><strong>Footprint.</strong> With <code>footprint: 'bilinear'</code> (the default), each cell also covers one extra
pixel column and row. Every bilinear sample whose base pixel lies in the block is then bounded by
that one cell. <code>'cell'</code> gives the plain block extrema.</li>
<li><strong>Validity.</strong> Invalid pixels are excluded. Cells with no valid pixel hold ∓FLT_MAX
(<code>GPU_RASTER_EXTREMA_PYRAMID_EMPTY_*</code>).</li>
<li><strong>Exactness.</strong> The GPU output is bit-identical to a CPU build. Level 0 reduces from pixels and
each higher level reduces the 2×2 cells below in a fixed order.</li>
</ul>
<h4 id="how-it-computes-23">How it computes</h4>
<p>{/* lens:GPURasterExtremaPyramid */}</p>
<p><a href="/luma-contributors/fn/extrema-pyramid">View Extrema pyramid (datum)</a></p>
<p><a href="/luma-contributors/fn/extrema-pyramid">View Extrema pyramid (formula)</a></p>
<p><a href="/luma-contributors/fn/extrema-pyramid">View Extrema pyramid (kernel)</a></p>
<p><a href="/luma-contributors/fn/extrema-pyramid">View Extrema pyramid (graph)</a></p>
<h2 id="gpurasterwavelettransform"><code>GPURasterWaveletTransform</code></h2>
<p>Import <code>GPURasterWaveletTransform</code> and <code>getGPURasterWaveletLayout</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Add the producer with
<code>graph.add(new GPURasterWaveletTransform(props))</code>. Supply the original full-resolution <code>grid</code> and
the same <code>levelCount</code> in both directions. The level count can range from zero through
<code>ceil(log2(max(width, height)))</code>, when the approximation reaches 1 × 1.</p>
<table>
<thead>
<tr>
<th>Direction</th>
<th>Input</th>
<th><code>output.values</code></th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'forward'</code></td>
<td>Dense packed <code>sint32</code> samples</td>
<td>Packed <code>sint32</code> coefficient atlas of <code>width * height</code> values</td>
</tr>
<tr>
<td><code>'inverse'</code></td>
<td>The full packed <code>sint32</code> atlas</td>
<td>Dense raster with dimensions from <code>layout.levels[reconstructionLevel]</code></td>
</tr>
</tbody>
</table>
<p>The inverse restores full resolution at <code>reconstructionLevel: 0</code> (the default). An intermediate
level reverses the coarser decompositions and omits the finer detail bands. At
<code>reconstructionLevel: levelCount</code>, it extracts the coarsest low-low rectangle. Use
<code>reconstructionGrid</code> on the inverse producer to pair the samples with their affine. At level
<code>k</code> both affine axes scale by <code>2**k</code>, with the first pixel center anchored to the first source
pixel center.</p>
<p><code>getGPURasterWaveletLayout(grid, levelCount)</code> returns the atlas length, row stride in elements and
dimensions of all low-low rectangles, starting with the full grid at level zero. At each level
<code>L</code>, the top-left rectangle of size <code>layout.levels[L - 1]</code> splits at the column and row counts
in <code>layout.levels[L]</code>. The quadrants are LL (top left), HL (top right), LH (bottom left) and HH
(bottom right), with the horizontal band named first. Only LL is split again. The row stride stays
equal to the original width. An axis of length one is copied and has an empty high band.</p>
<p>The CDF 5/3 lifting predicts odd samples from neighboring even samples and updates even samples
from neighboring detail coefficients using integer floor rounding. Whole-sample symmetric
extension uses the nearest available same-parity neighbor at the boundary. Forward lifts columns
before rows. Inverse undoes rows before columns and visits levels in reverse order. The even phase
starts at local index zero, including when the band represents a tile. The source affine determines
orientation.</p>
<p>Pass the forward <code>output.status</code> as <code>inputStatus</code> on a composed inverse. Each run writes one
<code>uint32</code> word to each of <code>output.status.complete</code> and <code>output.status.overflow</code>. Completeness is one
when no lifting result overflows and the supplied input certificate, if any, has completeness one
and overflow zero. A result outside the <code>sint32</code> range or a nonzero upstream overflow word sets
overflow to one and clears completeness. Output values can be wrapped when overflow is set.</p>
<p>The input must be an uncalibrated buffer band with no validity view or no-data sentinel. The grid
must have positive dimensions and at most 4,294,967,295 cells, subject to the device's storage
binding, buffer and dispatch limits. Source and reconstructed affines require six finite coefficients
and a finite nonzero determinant. An optional <code>levelZeroOrigin</code> has two finite coordinates.
Overview levels must be nonnegative safe integers. Use disjoint backing buffers for the output
and input views. Each transform uses at most one scratch raster and one internal overflow word.
This implementation covers two-dimensional integer CDF 5/3.</p>
<p>{/* lens:GPURasterWaveletTransform */}</p>
<h2 id="gpurastertemporalwavelettransform"><code>GPURasterTemporalWaveletTransform</code></h2>
<p>Import <code>GPURasterTemporalWaveletTransform</code> from <code>@luma-contributors/analysis/raster-analysis</code>
and add it with <code>graph.add(new GPURasterTemporalWaveletTransform(props))</code>. Supply consecutive,
equally spaced frames on the same grid. The transform applies reversible integer CDF 5/3 lifting
along time at each cell, with the same spatial coordinates and affine for every frame.</p>
<p>Each packed view contains exactly <code>frameCount * grid.width * grid.height</code> signed 32-bit words.
Word <code>frame * layout.frameStride + row * layout.rowStride + column</code> holds the value at that
coordinate. For three frames on a 2 × 2 grid, pass a 12-word view with four row-major words per
frame.</p>
<p>At each level with <code>N</code> input frames, forward lifting writes <code>ceil(N / 2)</code> approximation frames
followed by <code>floor(N / 2)</code> detail frames. Each further level splits the preceding approximation
prefix. Forward output packs the coarsest approximation followed by detail bands from coarse to
fine. <code>transform.levels</code> is an immutable list of the splits from finest to coarsest. A level's
detail band occupies the half-open frame interval <code>[lowFrameCount, frameCount)</code> from its split.
<code>transform.layout.lowFrameCount</code> describes the first split. For five frames and three levels,
the input extents are <code>5, 3, 2</code>. The coarsest approximation occupies frame <code>0</code> and the packed
detail bands occupy <code>[1, 2)</code>, <code>[2, 3)</code> and <code>[3, 5)</code>. Inverse lifting visits those splits in reverse
to recover the original frame order. A single frame is copied exactly.</p>
<p>The even phase starts at local frame zero. Prediction subtracts the floored mean of the two
adjacent even samples from each odd sample. Update adds <code>floor((leftDetail + rightDetail + 2) / 4)</code>
to each even sample. Whole-sample symmetric extension reflects a missing neighbor to its available
same-parity neighbor. The rightmost odd sample of an even-length sequence uses the last even
sample twice. The first even sample and the last even sample of an odd-length sequence with a
nonempty detail band use the nearest detail twice. Inverse undoes the update, then the prediction.</p>
<h3 id="gpurastertemporalwavelettransform-parameters"><code>GPURasterTemporalWaveletTransform</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td>Optional graph ID prefix. Defaults to <code>raster-temporal-wavelet-transform</code>.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>Common <code>GPURasterMetadata</code> in both directions. Supply positive dimensions and six finite affine coefficients with a finite nonzero determinant. An optional <code>levelZeroOrigin</code> has two finite coordinates. An optional overview <code>level</code> is a nonnegative safe integer.</td>
</tr>
<tr>
<td><code>frameCount</code></td>
<td>Integer from 1 through <code>floor(4,294,967,295 / layout.frameStride)</code>. Use the same value in both directions.</td>
</tr>
<tr>
<td><code>levelCount</code></td>
<td>Integer from 1 through <code>max(1, ceil(log2(frameCount)))</code>, at most 32 under the stack word limit. Defaults to 1. Use the same value in both directions.</td>
</tr>
<tr>
<td><code>direction</code></td>
<td><code>'forward'</code> for decomposition or <code>'inverse'</code> for reconstruction.</td>
</tr>
<tr>
<td><code>input</code></td>
<td>Packed <code>GraphDataView&#x3C;'sint32'></code>. Handle calibration and missing data before packing dense sample words.</td>
</tr>
<tr>
<td><code>inputStatus</code></td>
<td>Optional <code>complete</code> and <code>overflow</code> views from the input producer. Pass the forward <code>output.status</code> to the inverse.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Packed <code>GraphDataView&#x3C;'sint32'></code> in <code>values</code> and two one-word <code>uint32</code> views in <code>status</code>. Use backing buffers disjoint from the inputs and separate storage bindings for the two status words.</td>
</tr>
</tbody>
</table>
<p>Props and view identities are fixed at construction. Buffer contents can change between
submissions. <code>complete = 1</code> certifies that all requested lifting levels completed exactly and
requires any upstream status to have <code>complete = 1</code> and <code>overflow = 0</code>. A lifting result outside
the signed 32-bit range at any level or a nonzero upstream <code>overflow</code> sets <code>overflow = 1</code> and
clears completeness. An upstream <code>complete</code> other than one clears completeness. Overflow can
leave wrapped words in the destination.</p>
<p>The full stack and each aligned value binding, including any alignment prefix, are limited to
4,294,967,295 words. Device buffer, storage-binding and dispatch limits apply at graph declaration.
The status node needs three storage bindings, or five with <code>inputStatus</code>. The workgroup size is
rounded down to a supported power of two.</p>
<p>Each lifting pass reads and writes samples in separate buffers. Multilevel forward lifting uses
<code>layout.lowFrameCount * layout.frameStride</code> signed scratch words. Multilevel inverse lifting stages
the full stack in scratch with one invocation per word and uses the caller's destination as
workspace when restoring prefixes. The graph allocates the one-word arithmetic overflow flag in a
separate buffer from sample scratch. Both buffers use the first free numbered suffix when
their preferred ID is occupied. A single level needs only the four-byte flag.
<code>estimatedCommandNodeCount</code> is three for a single level, <code>2 * levelCount + 1</code> for multilevel
forward and <code>2 * levelCount + 2</code> for multilevel inverse. Floating-point CDF 9/7 and network
streaming remain open.</p>
<p>{/* lens:GPURasterTemporalWaveletTransform */}</p>
<h2 id="gpurasterpredictionconfidence"><code>GPURasterPredictionConfidence</code></h2>
<p>Import <code>GPURasterPredictionConfidence</code> from <code>@luma-contributors/analysis/raster-analysis</code> and add it
with <code>graph.add(new GPURasterPredictionConfidence(props))</code>. Supply an invertible grid affine and
aligned float32 <code>input[member][class]</code> bands in grid order. Each inner array has the same number
of classes. Buffer-backed and sampled texture-backed bands follow the raster scale, offset and
validity rules. Texture inputs need <code>Texture.SAMPLE</code>. The grid affine defines pixel locations.</p>
<p>In <code>probability</code> mode, each member supplies finite class probabilities in [0, 1] with a sum
within 0.0001 of one. Accepted vectors are normalized. In <code>logit</code> mode, the producer applies
a separate max-shifted softmax to each member. It ranks a single member by its input scores and
ranks an ensemble by its summed probabilities with retained rounding corrections. Ties go to the
lowest class index. Maximum probability, top-two margin and normalized entropy use the mean
distribution. A missing class or an invalid distribution in any member yields <code>validity = 0</code>,
class <code>0xffffffff</code> and NaN floating outputs for that cell.</p>
<p>Supply distinct packed destination buffers. Surface views have one row per cell, except
<code>ensemble.meanProbability</code>, which packs one complete raster plane per class in class order.
Normalized entropy divides predictive entropy by the natural log of the class count. For two
or more members, also supply the ensemble destinations. Predictive entropy is the entropy of the
mean distribution, and expected entropy is the mean of the member entropies. Both use nats and
give zero contribution to a zero probability. Mutual information (BALD) is their difference.
Variation ratio is the fraction of member argmax votes outside the modal class.
See <a href="https://proceedings.mlr.press/v70/gal17a.html">Gal et al.</a>.</p>
<p><strong>Calibration.</strong> Supply both <code>calibration</code> and <code>output.calibration</code>, with a zero-based uint32
<code>calibration.reference</code> band that has scale 1 and offset 0. Masked and out-of-range labels leave the
prediction surfaces intact and are excluded from calibration. The stored float32 maximum determines
membership in <code>binCount</code> equal-width bins on [0, 1]. The left edge is inclusive and the right edge
is exclusive, with 1 included in the final bin. Each bin publishes its count, mean confidence and
top-class accuracy. Empty bins have count zero and NaN averages. Expected calibration error is
the count-weighted mean absolute confidence–accuracy gap. Maximum calibration error is the
largest gap. The Brier score is the mean sum of squared class probability errors against one-hot
labels, on a [0, 2] scale. Zero eligible pairs give <code>validCount = 0</code> and NaN scalar scores.
See <a href="https://github.com/EFS-OpenSource/calibration-framework#confidence-calibration-metrics">netcal</a>
and <a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html">scikit-learn</a>.</p>
<p><strong>Temperature scaling.</strong> For logits, supply <code>calibration.temperatureScaling</code> and its matching
output. Pack the bounds and absolute bracket tolerance with
<code>getGPURasterPredictionConfidenceParameterValues</code> into a three-word float32 <code>GPUParameterBuffer</code>.
The ordered bounds default to [1/16, 16] and must stay inside that interval. The tolerance
defaults to 0.001 and accepts [2⁻¹⁶, 1]. The fixed-order objective is the mean negative log
probability of the reference class under the predictive mixture. The fit compares the bounds,
temperature 1 if admissible, golden-section probes and the final midpoint. A zero iteration budget
compares the initial midpoint and admissible endpoints and temperature 1. Exact objective ties
keep the first candidate, starting with the admissible temperature closest to 1. An ensemble can
have several minima. The selected temperature is applied to each member before surfaces and
calibration scores are written. Use independent labels to assess calibration on unseen data.
See <a href="https://proceedings.mlr.press/v70/guo17a.html">Guo et al.</a>.</p>
<p>The status reports <code>validity</code>, <code>iterationCount</code>, <code>converged</code> when the final bracket meets the
tolerance, and <code>iterationLimitReached</code> when a valid fit exhausts its budget first. With invalid
parameters or no eligible labels, fit scalars are NaN, status fields are zero, and surfaces use
temperature 1. A fitted NLL above the float32 range is published as positive infinity. With
extreme logits and sparse labels, raster-wide loss scaling can underflow even when the mean NLL
over eligible labels is representable. When the fit detects that a positive loss reduced to zero,
<code>negativeLogLikelihood</code> is NaN and the temperature and fit status are still published.</p>
<p><strong>Limits and replay.</strong> Use 2–32 classes, 1–16 members, at most 4,194,304 cells and at most
33,554,432 packed class values. Calibration supports 1–64 bins. Temperature fitting defaults
to 24 bracket updates and supports 0–32. Device storage, allocation and dispatch limits apply,
including 8 × 8 raster conversions on both grid axes. Grid and band metadata, view layouts,
bin count and iteration budget are fixed at construction. Values, validity flags, labels and
packed temperature parameters can change per submission. The producer uses graph-owned scratch
and performs no readback.</p>
<p>{/* lens:GPURasterPredictionConfidence */}</p>
<p>{/* parameters: GPURasterPredictionConfidence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterpredictionconfidence-parameters"><code>GPURasterPredictionConfidence</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterPredictionConfidence</code>.</p>
<ul>
<li>Packer: <code>getGPURasterPredictionConfidenceParameterValues(options?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterPredictionConfidenceParameterValues</code>:</p>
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
<td><code>minimumTemperature</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive lower temperature bound. Defaults to 1/16.</td>
</tr>
<tr>
<td><code>maximumTemperature</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive upper temperature bound. Defaults to 16.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute bracket-width stopping tolerance. Defaults to 0.001.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastergaussianexceedance"><code>GPURasterGaussianExceedance</code></h2>
<p>Import <code>GPURasterGaussianExceedance</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPURasterGaussianExceedance({grid, input, parameters, output}))</code>.
Pack the live threshold in the calibrated mean's units with
<code>getGPURasterGaussianExceedanceParameterValues(threshold)</code>. Supply packed <code>float32</code> probability
and <code>uint32</code> validity destinations and both one-word status destinations.</p>
<p>For positive variance <code>v</code>, the probability is the Gaussian upper tail at
<code>(threshold - mean) / sqrt(v)</code>. A threshold equal to the mean gives 0.5. With zero variance,
including signed zero, the distribution is a point mass and strict exceedance gives one only
when the mean exceeds the threshold. The shader evaluates the smaller tail directly with the
complementary error function. Float32 can round probabilities near one to one and far tails
to zero. Nonfinite thresholds invalidate every cell independently of whole-source status.</p>
<p>{/* lens:GPURasterGaussianExceedance */}</p>
<p>{/* parameters: GPURasterGaussianExceedance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastergaussianexceedance-parameters"><code>GPURasterGaussianExceedance</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterGaussianExceedance</code>.</p>
<ul>
<li>Packer: <code>getGPURasterGaussianExceedanceParameterValues(threshold)</code>, writes <code>GPU_RASTER_GAUSSIAN_EXCEEDANCE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li><code>threshold</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterchangesignificance"><code>GPURasterChangeSignificance</code></h2>
<p>Import <code>GPURasterChangeSignificance</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPURasterChangeSignificance({grid, before, after, dependence, output}))</code>.
Use <code>dependence: {kind: 'independent'}</code> to set covariance to zero or
<code>{kind: 'covariance', covariance}</code> to supply an aligned cross-epoch covariance band in squared
mean units. The covariance is between the two epochs at the same cell. The band can carry its
own validity, raw NoData and calibration.</p>
<p>The <code>float32</code> destinations hold <code>difference = after.mean - before.mean</code>,
<code>variance = before.variance + after.variance - 2 * covariance</code>, and
<code>pValue = erfc(abs(difference) / sqrt(2 * variance))</code> for positive difference variance.
Covariance must satisfy <code>covariance² &#x3C;= before.variance * after.variance</code> for the calibrated
float32 inputs. Equality is allowed, including unequal marginal variances. With zero difference
variance, equal means give a p-value of one and unequal means give zero. The shader evaluates
the two-sided tail directly. Devices may flush subnormal tails to zero. Subnormal difference
variance and difference variance rounded to the largest finite float32 word invalidate the cell.
The latter word can conceal overflow. P-values are per-cell and unadjusted. The caller chooses
the significance level and any multiple-testing adjustment.</p>
<p>Expected splat depth and its weighted population variance describe depth spread. To interpret
these p-values as inference about a change in an estimated mean, supply a variance model for
the estimator. Spatially correlated zonal uncertainty requires a separate propagation model.</p>
<p>{/* lens:GPURasterChangeSignificance */}</p>
<h3 id="shared-input-layout-and-limits">Shared input layout and limits</h3>
<ul>
<li><strong>Bands.</strong> <code>{kind: 'bands', mean, variance, calibration?, status?}</code> accepts packed float32
buffer bands with optional uint32 validity, a raw NoData sentinel and band scale and offset.
The caller co-registers cells and matches support and units. Variance uses squared mean units.
Change significance rejects conflicting vertical datum declarations on the mean bands.</li>
<li><strong>Live calibration.</strong> <code>getGPUVarianceBandCalibrationParameterValues(mean, variance)</code> packs
<code>[scale, offset, noDataValue]</code> for the mean and then the variance into the six-word
<code>calibration</code> view. <code>getGPUVarianceBandCalibrationParameterValues(covariance)</code> packs three
words for <code>dependence.calibration</code>. These views replace the construction-time metadata.
The packer defaults to scale one, offset zero and NaN NoData. NaN disables finite raw
sentinel matching. A live block with infinite NoData or nonfinite scale or offset invalidates
the affected cells. The construction-time fallback rejects such metadata.</li>
<li><strong>Local kriging.</strong> <code>{kind: 'local-kriging', queryCount: kriging.queryCount, output: kriging.props.output}</code>
borrows packed <code>float32x4</code> predictions and <code>uint32</code> status. Lanes zero and one give the
prediction and latent point or block variance. The bound query count must match the number
of cells. Views can have spare capacity and a borrowed tile can provide its own raster-ordered
prefix and cell count. A nonzero prediction status invalidates that cell.</li>
<li><strong>Splat depth.</strong> <code>{kind: 'splat-depth', mean: depth.port.expected, variance: depthVariance.port}</code>
borrows the expected depth and weighted depth variance. Request both products. They must
agree on the camera parameter view, camera kind, depth kind and depth sample mode, including
across two typed splat epochs. Use the same depth support and matching opacity and alpha
settings. Exceedance approximates the distribution of sampled depth with Gaussian moments.</li>
<li><strong>Missing values and status.</strong> Zero validity, raw NoData, nonfinite values and negative
calibrated marginal variances invalidate a cell. A stored subnormal marginal variance
word is rejected before float arithmetic. The smallest usable positive variance is <code>2 ** -126</code>.
Invalid cells write NaN to every float destination and zero to validity. Valid cells set
validity to one. <code>output.status.approximation</code> is always one.
<code>output.status.inputIncomplete</code> is one when source-wide loss suppresses all dependent
cells. A supplied raw-band <code>complete</code> word must equal one, and <code>candidateOverflow</code> and
<code>overflow</code> must equal zero when supplied. Typed splat inputs supply depth candidate
overflow, projection precision culls and variance candidate overflow.</li>
<li><strong>Capacity and replay.</strong> Use an invertible affine and at most 8,388,608 index-aligned cells.
Device storage, alignment, allocation and dispatch limits can lower the bound. Exceedance
reserves eight scratch bytes per cell. Change reserves two aligned eight-byte epoch
slices per cell. Its covariance route adds four bytes per cell and a word for stable
subtraction order, with up to 504 alignment bytes. Each output needs a distinct backing
buffer disjoint from all input buffers. Extra raster output rows are left untouched. Grid
shape, input and dependence kinds, fallback metadata and bound views are fixed at construction.
Estimates, masks, thresholds, calibration, covariance and loss flags can change on replay.</li>
</ul>
<h2 id="rasterwindowexecution"><code>RasterWindowExecution</code></h2>
<p>Import <code>RasterWindowExecution</code> and <code>planRasterWindowExecution</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Construct the executor with a byte-budgeted plan,
then call <code>await execution.run(signal)</code>. Each slot stays reserved through decoding, processing,
readback and cleanup. The executor folds completed partials in row-major plan order, even when
callbacks settle out of order. One instance accepts one active run and can be reused after settlement.</p>
<p>{/* lens:RasterWindowExecution */}</p>
<h3 id="rasterwindowexecution-parameters"><code>RasterWindowExecution</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>plan</code></td>
<td>A <code>planRasterWindowExecution</code> or compatible <code>planRasterWindows</code> result for one affine level. Reserve 1–64 slots and keep the source cell count within <code>Number.MAX_SAFE_INTEGER</code>.</td>
</tr>
<tr>
<td><code>decodedBandCount</code></td>
<td>The 1–256 bands returned by the decoder before optional selection.</td>
</tr>
<tr>
<td><code>format</code></td>
<td>The statistic band's <code>float32</code>, <code>sint32</code> or <code>uint32</code> representation.</td>
</tr>
<tr>
<td><code>histogramEdges</code></td>
<td>2–257 literal edges, strictly increasing in the sample representation. Float edges are rounded to float32, and the final bin includes its upper edge.</td>
</tr>
<tr>
<td><code>windowOptions</code></td>
<td>Optional <code>bands</code> and <code>alphaBand</code> selection as in <code>GPURasterWindow</code>.</td>
</tr>
<tr>
<td><code>readWindow</code></td>
<td>Returns the decoded raster for <code>window.availablePixelBounds</code> with the planned dimensions and declared band count.</td>
</tr>
<tr>
<td><code>executeWindow</code></td>
<td>Processes the owned core and returns a settled, certified <code>RasterWindowReduction</code>.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned <code>Float64Array</code> destinations for sum, minimum, maximum, count and histogram, plus a one-word <code>Uint32Array</code> completion flag. Each statistic has one slot except the histogram.</td>
</tr>
</tbody>
</table>
<p>Pass the selected band count to <code>planRasterWindowExecution</code>. This sizes the core against the byte
budget and decoded-window upload limits. The executor checks the largest actual clipped input,
including interior halos, before any payload reads. The adapter allows up to 16,000,000 decoded
cells and 128 MiB of staging per window. That upload includes one value and one validity word per
selected band per cell, plus a four-byte completion word. Include decoded and staged copies, core
scratch, graph storage and readback in the planner's byte rates.</p>
<p>The read callback receives the descriptor, slot index, abort signal and <code>deferRelease</code>. Read the
available bounds from the same level and source revision in planner pixel order with correct
georeferencing. The execution callback receives the decoded raster, <code>GPURasterWindow</code> options
and description, plus the statistic format and edges. The upload options express the padded
request and core in the decoded payload's pixel lattice. The upload clips to the available samples.
For a padded plan, the read remains clipped. Materialize any virtual padding with a caller-defined
border policy and pass actual storage and core bounds to the reducer in the same pixel lattice.</p>
<p>Allocate or reuse slot-local buffers, upload native-format edges, submit processing and read back
a completed core partial in the callback. Its sum is a <code>bigint</code> in units of 2⁻¹⁴⁹ for float32 or
one for integer bands. Register each temporary resource with <code>deferRelease</code> as it is acquired.
Settle both callbacks only when their resources can be released, including work already submitted
when cancellation arrives. The executor snapshots the histogram, attempts disposers once in reverse
order, and on failure or cancellation stops scheduling, signals peers and drains active callbacks
and cleanup before rejecting. Cleanup failures can be aggregated with the primary error. The
caller owns teardown of resources retained across windows or runs.</p>
<p>Keep the destinations live and unmodified during the run. The executor sets
<code>output.status.complete[0]</code> to one only after publishing every destination. Failure or
cancellation clears completion and preserves prior statistics. An empty result publishes zero
count, sum and histogram bins, with NaN extrema. The executor adds exact sum coefficients and
rounds to binary64 once. Partitioning the same samples into different cores preserves the sum and
exact counts when the per-window callbacks implement the same sample, validity and edge rules.</p>
<h2 id="gpurasterwindowreduction"><code>GPURasterWindowReduction</code></h2>
<p>Import <code>GPURasterWindowReduction</code> from <code>@luma-contributors/analysis/raster-analysis</code>.
Add it to the graph after the band producer. The owned core contributes raw sample values,
excluding zero-validity cells, native nodata and nonfinite float32 samples. Values outside the
histogram range still contribute to count, sum and extrema. Bins are left-closed and right-open
with the final endpoint included.</p>
<p>{/* lens:GPURasterWindowReduction */}</p>
<h3 id="gpurasterwindowreduction-parameters"><code>GPURasterWindowReduction</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>band</code></td>
<td>Packed buffer-backed <code>float32</code>, <code>sint32</code> or <code>uint32</code> values with optional uint32 validity and a native nodata sentinel.</td>
</tr>
<tr>
<td><code>availablePixelBounds</code></td>
<td>Nonempty half-open rectangle of actual resident storage.</td>
</tr>
<tr>
<td><code>corePixelBounds</code></td>
<td>Nonempty half-open owned rectangle, contained in the resident bounds and in the same pixel lattice.</td>
</tr>
<tr>
<td><code>histogramEdges</code></td>
<td>Packed native-format view with one more row than the 1–256 histogram bins. Edge contents can change on replay.</td>
</tr>
<tr>
<td><code>inputComplete</code></td>
<td>Optional one-word uint32 upstream certificate. A value other than one clears final completion.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Disjoint packed destinations for sum words, two native-format extent words, a uint32 histogram, a uint32 count and uint32 <code>status.complete</code>.</td>
</tr>
</tbody>
</table>
<p>Read outputs with a complete certificate. Nonfinite or non-increasing edges clear completion.
Float histogram comparisons use ordered integer keys with a single zero key. Extrema preserve the
native float32 bits, including subnormals and the two signs of zero. Read the extrema only when
<code>validCount</code> is positive. An all-invalid core publishes zero count, sum and histogram.</p>
<p>Allocate <code>RASTER_WINDOW_FLOAT_SUM_WORD_COUNT</code> (40) signed words for a float32 sum and use
<code>decodeRasterWindowFloatSum</code> on the readback. Each word holds a signed base-128 subtotal and the
reconstructed coefficient is in units of <code>RASTER_WINDOW_FLOAT_SUM_UNIT</code> (2⁻¹⁴⁹). Integer bands use
four uint32 byte totals. Call <code>decodeRasterWindowIntegerSum(words, validCount, format)</code> to recover
the exact coefficient, including signed bias.</p>
<p>Read-only inputs may alias. Writable byte ranges must be disjoint from all inputs and from one
another. Use one graph handle per physical buffer with an active writable view. Adjacent count and
completion words may share that handle. Layouts, bounds and formats are fixed when constructed.
The reducer supports at most 16,000,000 owned cells and 4,294,967,295 resident cells, subject to
device allocation, binding and dispatch limits. The preparation stage uses six storage bindings
for float32 and seven for integers. The core extractor uses 8 × 8 workgroups and the reduction
and histogram use 256 lanes. The contributor estimates at most 31 command nodes.</p>
<h2 id="related-pages">Related pages</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations">GPURaster operations reference</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain">GPU Terrain</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-core">GPU Core</a></li>
</ul>`};export{e as default};